"""Stages S0-S5: Minimal PDB/mmCIF parser, catalytic triad geometry, and cleft exposure.

Implements dependency-light (NumPy/SciPy-only) macromolecular coordinate parsing,
deterministic ``PCG64`` synthetic hydrolase ensemble generation (seeded at ``1729``),
Stage S4 unsupervised catalytic Ser-His-Asp/Glu triad + oxyanion-hole + Kabsch RMSD
scoring (``score_catalytic_triad``), and Stage S5 Shrake-Rupley SASA + scale-invariant
peripherality + electrostatics/hydrophobicity cleft gating (``score_cleft_exposure``).
"""
from __future__ import annotations

import math
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .controls import (
    DEFAULT_PROTEUS_SEED,
    PINNED_COMPOSITE_THRESHOLD,
    POSITIVE_CLEFT_ANCHOR,
    REFERENCE_ACTIVE_SITE_TEMPLATES,
)

STANDARD_AA = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

KYTE_DOOLITTLE: dict[str, float] = {
    "ILE": 4.5,
    "VAL": 4.2,
    "LEU": 3.8,
    "PHE": 2.8,
    "CYS": 2.5,
    "MET": 1.9,
    "ALA": 1.8,
    "GLY": -0.4,
    "THR": -0.7,
    "SER": -0.8,
    "TRP": -0.9,
    "TYR": -1.3,
    "PRO": -1.6,
    "HIS": -3.2,
    "GLU": -3.5,
    "GLN": -3.5,
    "ASP": -3.5,
    "ASN": -3.5,
    "LYS": -3.9,
    "ARG": -4.5,
}

FORMAL_CHARGE: dict[str, float] = {
    "ARG": 1.0,
    "LYS": 1.0,
    "HIS": 0.25,
    "ASP": -1.0,
    "GLU": -1.0,
}

VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "H": 1.20,
}

ACID_OXYGENS: dict[str, tuple[str, str]] = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
}


def make_pcg64_rng(seed: int = DEFAULT_PROTEUS_SEED) -> np.random.Generator:
    """Return a strictly deterministic PCG64 random generator."""
    return np.random.Generator(np.random.PCG64(int(seed)))


def _fibonacci_sphere(n_points: int = 160) -> np.ndarray:
    """Deterministic uniform unit vectors on S^2 (no RNG consumption)."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    y = 1.0 - 2.0 * idx / n_points
    r = np.sqrt(np.clip(1.0 - y * y, 0.0, None))
    phi = math.pi * (3.0 - math.sqrt(5.0)) * np.arange(n_points, dtype=np.float64)
    return np.column_stack((np.cos(phi) * r, y, np.sin(phi) * r))


_UNIT_SPHERE_160 = _fibonacci_sphere(160)
_UNIT_SPHERE_96 = _fibonacci_sphere(96)


# ---------------------------------------------------------------------------
# Minimal 3D Coordinate Data Structures & PDB / mmCIF Parsers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StructureModel:
    """Lightweight 3D protein coordinate container."""

    model_id: str
    atom_name: np.ndarray      # (M,) <U4
    res_name: np.ndarray       # (M,) <U3
    chain_id: np.ndarray       # (M,) <U2
    res_id: np.ndarray         # (M,) int64
    coords: np.ndarray         # (M, 3) float64
    b_factor: np.ndarray       # (M,) float64 (normalized pLDDT in [0, 1] if predicted)
    cohort: str = "external"
    seq_identity: float | None = None
    foldseek_bits: float | None = None
    sequence: str = ""
    ins_code: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="<U4"))

    def __post_init__(self) -> None:
        if self.ins_code.size == 0 and len(self.res_id) > 0:
            object.__setattr__(self, "ins_code", np.full(len(self.res_id), "", dtype="<U4"))

    @property
    def mean_plddt(self) -> float:
        """Mean CA B-factor / pLDDT normalized to [0, 1]."""
        ca = self.b_factor[self.atom_name == "CA"]
        vals = ca if len(ca) > 0 else self.b_factor
        if len(vals) == 0:
            return 0.0
        m = float(np.mean(vals))
        return m / 100.0 if m > 1.5 else m


def parse_pdb_string(pdb_text: str, *, model_id: str = "pdb_model") -> StructureModel:
    """Parse Model 1 standard amino-acid ATOM records from PDB text."""
    atom_names: list[str] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    res_ids: list[int] = []
    ins_codes: list[str] = []
    coords: list[tuple[float, float, float]] = []
    bfacs: list[float] = []

    in_first_model = False
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec == "MODEL":
            if in_first_model:
                break
            in_first_model = True
            continue
        if rec == "ENDMDL":
            break
        if rec != "ATOM" or len(line) < 54:
            continue
        alt = line[16] if len(line) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue
        rname = line[17:20].strip().upper()
        if rname not in STANDARD_AA:
            continue
        aname = line[12:16].strip().upper()
        if not aname:
            continue
        chain = (line[21].strip() if len(line) > 21 else "") or "A"
        icode = line[26].strip() if len(line) > 26 else ""
        try:
            rid = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            bf = float(line[60:66].strip()) if len(line) > 60 and line[60:66].strip() else 0.85
        except ValueError:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(bf)):
            continue
        atom_names.append(aname)
        res_names.append(rname)
        chain_ids.append(chain)
        res_ids.append(rid)
        ins_codes.append(icode)
        coords.append((x, y, z))
        bfacs.append(bf)

    if not coords:
        raise ValueError(f"No standard amino-acid ATOM records found in PDB {model_id!r}.")

    bf_arr = np.asarray(bfacs, dtype=np.float64)
    if float(np.max(bf_arr)) > 1.5:
        bf_arr = np.clip(bf_arr / 100.0, 0.0, 1.0)

    return StructureModel(
        model_id=model_id,
        atom_name=np.asarray(atom_names, dtype="<U4"),
        res_name=np.asarray(res_names, dtype="<U3"),
        chain_id=np.asarray(chain_ids, dtype="<U2"),
        res_id=np.asarray(res_ids, dtype=np.int64),
        coords=np.asarray(coords, dtype=np.float64),
        b_factor=bf_arr,
        ins_code=np.asarray(ins_codes, dtype="<U4"),
    )


def _tokenize_cif_line(line: str) -> list[str]:
    """Tokenize a single mmCIF data row while treating internal primes (e.g. O5') literally."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
                    break
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_mmcif_string(cif_text: str, *, model_id: str = "mmcif_model") -> StructureModel:
    """Parse Model 1 standard amino-acid `_atom_site` records from minimal mmCIF text."""
    lines = [ln.strip() for ln in cif_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    atom_names: list[str] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    res_ids: list[int] = []
    ins_codes: list[str] = []
    coords: list[tuple[float, float, float]] = []
    bfacs: list[float] = []

    i = 0
    n = len(lines)
    while i < n:
        if lines[i] == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].startswith("_"):
                cols.append(lines[i].split()[0])
                i += 1
            if any(c.startswith("_atom_site.") for c in cols):
                col_idx = {c.split(".", 1)[1]: k for k, c in enumerate(cols) if "." in c}
                while i < n and not lines[i].startswith(("_", "loop_", "data_")):
                    tokens = _tokenize_cif_line(lines[i])
                    i += 1
                    if len(tokens) < len(cols):
                        continue
                    group = tokens[col_idx["group_PDB"]] if "group_PDB" in col_idx else "ATOM"
                    if group != "ATOM":
                        continue
                    if "pdbx_PDB_model_num" in col_idx and tokens[col_idx["pdbx_PDB_model_num"]] not in ("1", ".", "?"):
                        continue
                    if "label_alt_id" in col_idx and tokens[col_idx["label_alt_id"]] not in (".", "?", "A", "1"):
                        continue
                    rname_key = "auth_comp_id" if "auth_comp_id" in col_idx else "label_comp_id"
                    aname_key = "auth_atom_id" if "auth_atom_id" in col_idx else "label_atom_id"
                    chain_key = "auth_asym_id" if "auth_asym_id" in col_idx else "label_asym_id"
                    seq_key = "auth_seq_id" if "auth_seq_id" in col_idx else "label_seq_id"
                    try:
                        rname = tokens[col_idx[rname_key]].upper()
                        if rname not in STANDARD_AA:
                            continue
                        aname = tokens[col_idx[aname_key]].upper()
                        chain_raw = tokens[col_idx[chain_key]].strip()
                        if chain_raw in ("", ".", "?"):
                            alt_chain = (
                                tokens[col_idx["label_asym_id"]].strip()
                                if "label_asym_id" in col_idx
                                else ""
                            )
                            chain = "A" if alt_chain in ("", ".", "?") else alt_chain
                        else:
                            chain = chain_raw
                        rid = int(tokens[col_idx[seq_key]])
                        icode_raw = (
                            tokens[col_idx["pdbx_PDB_ins_code"]].strip()
                            if "pdbx_PDB_ins_code" in col_idx
                            else ""
                        )
                        icode = "" if icode_raw in (".", "?") else icode_raw
                        x = float(tokens[col_idx["Cartn_x"]])
                        y = float(tokens[col_idx["Cartn_y"]])
                        z = float(tokens[col_idx["Cartn_z"]])
                        if "B_iso_or_equiv" in col_idx:
                            bf_raw = tokens[col_idx["B_iso_or_equiv"]].strip()
                            bf = 0.85 if bf_raw in ("", ".", "?") else float(bf_raw)
                        else:
                            bf = 0.85
                    except (KeyError, ValueError):
                        continue
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(bf)):
                        continue
                    atom_names.append(aname)
                    res_names.append(rname)
                    chain_ids.append(chain)
                    res_ids.append(rid)
                    ins_codes.append(icode)
                    coords.append((x, y, z))
                    bfacs.append(bf)
                break
        else:
            i += 1

    if not coords:
        raise ValueError(f"No standard amino-acid _atom_site records found in mmCIF {model_id!r}.")

    bf_arr = np.asarray(bfacs, dtype=np.float64)
    if float(np.max(bf_arr)) > 1.5:
        bf_arr = np.clip(bf_arr / 100.0, 0.0, 1.0)

    return StructureModel(
        model_id=model_id,
        atom_name=np.asarray(atom_names, dtype="<U4"),
        res_name=np.asarray(res_names, dtype="<U3"),
        chain_id=np.asarray(chain_ids, dtype=str),
        res_id=np.asarray(res_ids, dtype=np.int64),
        coords=np.asarray(coords, dtype=np.float64),
        b_factor=bf_arr,
        ins_code=np.asarray(ins_codes, dtype="<U4"),
    )


def parse_structure_file(path: str | os.PathLike[str]) -> StructureModel:
    """Parse either a `.pdb` or `.cif`/`.mmcif` file without external C dependencies."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stem = p.stem
    suffix = p.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        return parse_mmcif_string(text, model_id=stem)
    if suffix in (".pdb", ".ent"):
        return parse_pdb_string(text, model_id=stem)
    if "_atom_site." in text:
        return parse_mmcif_string(text, model_id=stem)
    return parse_pdb_string(text, model_id=stem)


def _infer_element_symbol(atom_name: str) -> str:
    """Infer a 1-character element symbol from a PDB atom name (handling digit-prefixed hydrogens)."""
    stripped = atom_name.strip().lstrip("0123456789")
    return stripped[:1].upper() or "C"


def write_minimal_pdb(model: StructureModel) -> str:
    """Serialize a ``StructureModel`` into standard fixed-column PDB text."""
    lines = [f"HEADER    PROTEUS-MINE SYNTHETIC OR PARSED MODEL  {model.model_id}"]
    for idx in range(len(model.res_id)):
        aname = str(model.atom_name[idx])
        aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
        rname = str(model.res_name[idx])
        chain = (str(model.chain_id[idx]) or "A")[0]
        serial = (idx % 99999) + 1
        rid = int(model.res_id[idx])
        if rid < -999:
            raise ValueError(f"Residue ID {rid} cannot fit in 4-column PDB resSeq field.")
        rid_pdb = rid % 10000 if rid > 9999 else rid
        icode = (str(model.ins_code[idx])[:1] if idx < len(model.ins_code) else "") or " "
        x, y, z = model.coords[idx]
        bf = float(model.b_factor[idx])
        elem = _infer_element_symbol(aname)
        lines.append(
            f"ATOM  {serial:5d} {aname_fmt} {rname:>3s} {chain:1s}{rid_pdb:4d}{icode:1s}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}          {elem:>2s}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage S0: Sequence Dereplication (dereplicate != homology-gate)
# ---------------------------------------------------------------------------
def s0_dereplicate_sequences(
    sequences: Sequence[tuple[str, str]],
    *,
    min_seq_id: float = 0.95,
    kmer_size: int = 4,
) -> list[tuple[str, str]]:
    """Collapse near-identical sequences at ``>= min_seq_id`` without homology gating."""
    representatives: list[tuple[str, str, set[str]]] = []
    for seq_id, seq in sorted(sequences, key=lambda item: (-len(item[1]), item[0])):
        s = seq.strip().upper()
        kmers = {s[i : i + kmer_size] for i in range(max(1, len(s) - kmer_size + 1))}
        redundant = False
        for _rep_id, rep_s, rep_kmers in representatives:
            if min(len(s), len(rep_s)) / max(len(s), len(rep_s), 1) < 0.85:
                continue
            if len(s) == len(rep_s):
                ident = sum(a == b for a, b in zip(s, rep_s)) / max(len(s), 1)
            else:
                union = len(kmers | rep_kmers)
                ident = len(kmers & rep_kmers) / max(union, 1)
            if ident >= min_seq_id:
                redundant = True
                break
        if not redundant:
            representatives.append((seq_id, s, kmers))
    return [(rid, rs) for rid, rs, _ in representatives]


# ---------------------------------------------------------------------------
# Stage S4: Catalytic Ser-His-Asp Triad, Angles, Oxyanion Hole & Kabsch RMSD
# ---------------------------------------------------------------------------
def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Compute optimal rigid-body Kabsch SVD RMSD (Angstrom) between `(K, 3)` point sets."""
    m = np.asarray(mobile, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if m.ndim != 2 or t.ndim != 2 or m.shape != t.shape or m.shape[1] != 3 or m.shape[0] == 0:
        raise ValueError(
            f"kabsch_rmsd requires non-empty matching (K, 3) arrays; got {m.shape} and {t.shape}."
        )
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(t))):
        raise ValueError("kabsch_rmsd received non-finite coordinates.")
    p = m - np.mean(m, axis=0)
    q = t - np.mean(t, axis=0)
    h = p.T @ q
    u, _s, vt = np.linalg.svd(h)
    det = float(np.linalg.det(u @ vt))
    d_mat = np.diag([1.0, 1.0, -1.0 if det < 0.0 else 1.0])
    rot = u @ d_mat @ vt
    diff = (p @ rot) - q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _bond_angle_deg(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    v1 = a - vertex
    v2 = c - vertex
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_theta = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return math.degrees(math.acos(cos_theta))


@dataclass(frozen=True)
class TriadScoreResult:
    """Stage S4 catalytic triad + oxyanion hole geometric evaluation."""

    model_id: str
    passes: bool
    triad_found: bool
    chain_id: str | None
    ser_res_id: int | None
    his_res_id: int | None
    acid_res_id: int | None
    acid_res_name: str | None
    ser_og_his_ne2_dist: float | None
    his_nd1_acid_dist: float | None
    ser_cb_og_ne2_angle_deg: float | None
    proton_relay_angle_deg: float | None
    oxyanion_donor_count: int
    oxyanion_min_dist: float | None
    active_site_rmsd: float | None
    best_reference_template: str | None
    n_candidate_triads: int


def _scan_oxyanion_hole(
    og: np.ndarray,
    ne2: np.ndarray,
    donor_res_ids: np.ndarray,
    donor_coords: np.ndarray,
    *,
    ser_res_id: int,
    his_res_id: int,
    donor_ins_codes: np.ndarray | None = None,
    ser_ins_code: str = "",
    his_ins_code: str = "",
    probe_min: float = 2.5,
    probe_max: float = 3.5,
    donor_cutoff: float = 3.6,
    min_donors: int = 2,
) -> tuple[bool, int, float | None, np.ndarray | None]:
    away = og - ne2
    norm = float(np.linalg.norm(away))
    if norm < 1e-9 or len(donor_coords) == 0:
        return False, 0, None, None
    away = away / norm
    if donor_ins_codes is None:
        valid_mask = (donor_res_ids != ser_res_id) & (donor_res_ids != his_res_id)
    else:
        is_ser = (donor_res_ids == ser_res_id) & (donor_ins_codes == ser_ins_code)
        is_his = (donor_res_ids == his_res_id) & (donor_ins_codes == his_ins_code)
        valid_mask = ~(is_ser | is_his)
    if not np.any(valid_mask):
        return False, 0, None, None
    d_coords = donor_coords[valid_mask]

    best_count = 0
    best_min_dist: float | None = None
    best_two: np.ndarray | None = None

    radii = np.linspace(probe_min, probe_max, 5)
    hemi_vecs = _UNIT_SPHERE_160[(_UNIT_SPHERE_160 @ away) >= 0.0]
    for u in hemi_vecs:
        for r in radii:
            probe = og + u * float(r)
            dists = np.linalg.norm(d_coords - probe, axis=1)
            hit = np.nonzero(dists <= donor_cutoff)[0]
            cnt = len(hit)
            if cnt > best_count or (
                cnt == best_count
                and cnt > 0
                and best_min_dist is not None
                and float(np.min(dists[hit])) < best_min_dist
            ):
                order = hit[np.argsort(dists[hit])]
                best_count = cnt
                best_min_dist = float(dists[order[0]])
                best_two = d_coords[order[:2]] if cnt >= 2 else d_coords[order[:1]]
    return best_count >= min_donors, best_count, best_min_dist, best_two


def score_catalytic_triad(
    model: StructureModel,
    *,
    ser_his_max: float = 3.5,
    his_acid_max: float = 3.6,
    min_cb_og_ne2_angle_deg: float = 80.0,
    min_relay_angle_deg: float = 95.0,
    oxyanion_cutoff: float = 3.6,
    oxyanion_min_donors: int = 2,
    max_template_rmsd: float = 2.5,
) -> TriadScoreResult:
    """Stage S4: Score Ser-His-Asp/Glu catalytic triad distances, angles, oxyanion
    hole convergence, and Kabsch RMSD against locked PETase reference templates.
    """
    # Group residues by (chain_id, res_id, ins_code)
    residues: dict[tuple[str, int, str], tuple[str, dict[str, np.ndarray]]] = {}
    for idx in range(len(model.res_id)):
        icode = str(model.ins_code[idx]) if idx < len(model.ins_code) else ""
        key = (str(model.chain_id[idx]), int(model.res_id[idx]), icode)
        aname = str(model.atom_name[idx])
        rname = str(model.res_name[idx])
        if key not in residues:
            residues[key] = (rname, {})
        residues[key][1][aname] = model.coords[idx]

    sers: list[tuple[str, int, str, dict[str, np.ndarray]]] = []
    hiss: list[tuple[str, int, str, dict[str, np.ndarray]]] = []
    acids: list[tuple[str, int, str, str, dict[str, np.ndarray]]] = []
    donors_by_chain: dict[str, list[tuple[int, str, np.ndarray]]] = {}

    for (chain, rid, icode), (rname, amap) in residues.items():
        if "N" in amap and rname != "PRO":
            donors_by_chain.setdefault(chain, []).append((rid, icode, amap["N"]))
        if rname == "SER" and "OG" in amap:
            sers.append((chain, rid, icode, amap))
        elif rname == "HIS" and "NE2" in amap and "ND1" in amap:
            hiss.append((chain, rid, icode, amap))
        elif rname in ACID_OXYGENS:
            ox_names = ACID_OXYGENS[rname]
            if any(o in amap for o in ox_names):
                acids.append((chain, rid, icode, rname, amap))

    ref_6_sets: dict[str, np.ndarray] = {}
    for tpl_name, tpl in REFERENCE_ACTIVE_SITE_TEMPLATES.items():
        at = tpl["atoms"]
        ref_6_sets[tpl_name] = np.asarray(
            [
                at["SER_CA"],
                at["SER_CB"],
                at["SER_OG"],
                at["HIS_NE2"],
                at["HIS_ND1"],
                at["ASP_OD2"],
            ],
            dtype=np.float64,
        )

    candidates: list[dict[str, Any]] = []
    for chain, s_rid, s_icode, s_map in sers:
        og = s_map["OG"]
        s_ca = s_map.get("CA", og + np.array([-1.42, -0.45, 0.28]))
        s_cb = s_map.get("CB", og + np.array([-0.42, -0.98, 0.94]))
        ch_donors = donors_by_chain.get(chain, [])
        d_rids = np.asarray([d[0] for d in ch_donors], dtype=np.int64)
        d_icodes = np.asarray([d[1] for d in ch_donors], dtype="<U4")
        d_xyz = (
            np.asarray([d[2] for d in ch_donors], dtype=np.float64)
            if ch_donors
            else np.zeros((0, 3), dtype=np.float64)
        )

        for h_chain, h_rid, h_icode, h_map in hiss:
            if h_chain != chain or (h_rid, h_icode) == (s_rid, s_icode):
                continue
            ne2 = h_map["NE2"]
            nd1 = h_map["ND1"]
            d_sh = float(np.linalg.norm(og - ne2))
            if d_sh > ser_his_max:
                continue

            acid_hits: list[tuple[int, str, np.ndarray, float]] = []
            for a_chain, a_rid, a_icode, a_rname, a_map in acids:
                if a_chain != chain or (a_rid, a_icode) in ((s_rid, s_icode), (h_rid, h_icode)):
                    continue
                for oname in ACID_OXYGENS[a_rname]:
                    if oname in a_map:
                        d_ha = float(np.linalg.norm(nd1 - a_map[oname]))
                        if d_ha <= his_acid_max:
                            acid_hits.append((a_rid, a_rname, a_map[oname], d_ha))
            if not acid_hits:
                continue

            ang_cb_og_ne2 = _bond_angle_deg(s_cb, og, ne2)
            hole_ok, donor_cnt, ox_min_d, _ = _scan_oxyanion_hole(
                og,
                ne2,
                d_rids,
                d_xyz,
                ser_res_id=s_rid,
                his_res_id=h_rid,
                donor_ins_codes=d_icodes,
                ser_ins_code=s_icode,
                his_ins_code=h_icode,
                donor_cutoff=oxyanion_cutoff,
                min_donors=oxyanion_min_donors,
            )

            best_pair_cand: dict[str, Any] | None = None
            best_pair_key: tuple[bool, float] | None = None
            for a_rid, a_rname, a_ox, d_ha in acid_hits:
                ang_relay = _bond_angle_deg(og, ne2, a_ox)
                angles_ok = (ang_cb_og_ne2 >= min_cb_og_ne2_angle_deg) and (
                    ang_relay >= min_relay_angle_deg
                )

                cand_6 = np.vstack([s_ca, s_cb, og, ne2, nd1, a_ox])
                best_rmsd = math.inf
                best_tpl = None
                for tpl_name, target_6 in ref_6_sets.items():
                    rmsd_val = kabsch_rmsd(cand_6, target_6)
                    if rmsd_val < best_rmsd:
                        best_rmsd = rmsd_val
                        best_tpl = tpl_name

                passes = bool(angles_ok and hole_ok and best_rmsd <= max_template_rmsd)
                cand_key = (not passes, d_sh + d_ha + 0.5 * best_rmsd)
                if best_pair_key is None or cand_key < best_pair_key:
                    best_pair_key = cand_key
                    best_pair_cand = {
                        "passes": passes,
                        "chain_id": chain,
                        "ser_res_id": s_rid,
                        "his_res_id": h_rid,
                        "acid_res_id": a_rid,
                        "acid_res_name": a_rname,
                        "d_sh": d_sh,
                        "d_ha": d_ha,
                        "ang_cb": ang_cb_og_ne2,
                        "ang_relay": ang_relay,
                        "donor_cnt": donor_cnt,
                        "ox_min_d": ox_min_d,
                        "rmsd": best_rmsd,
                        "best_tpl": best_tpl,
                    }
            if best_pair_cand is not None:
                candidates.append(best_pair_cand)

    if not candidates:
        return TriadScoreResult(
            model_id=model.model_id,
            passes=False,
            triad_found=False,
            chain_id=None,
            ser_res_id=None,
            his_res_id=None,
            acid_res_id=None,
            acid_res_name=None,
            ser_og_his_ne2_dist=None,
            his_nd1_acid_dist=None,
            ser_cb_og_ne2_angle_deg=None,
            proton_relay_angle_deg=None,
            oxyanion_donor_count=0,
            oxyanion_min_dist=None,
            active_site_rmsd=None,
            best_reference_template=None,
            n_candidate_triads=0,
        )

    candidates.sort(key=lambda c: (not c["passes"], c["d_sh"] + c["d_ha"] + 0.5 * c["rmsd"]))
    best = candidates[0]
    return TriadScoreResult(
        model_id=model.model_id,
        passes=bool(best["passes"]),
        triad_found=bool(best["passes"]),
        chain_id=str(best["chain_id"]),
        ser_res_id=int(best["ser_res_id"]),
        his_res_id=int(best["his_res_id"]),
        acid_res_id=int(best["acid_res_id"]),
        acid_res_name=str(best["acid_res_name"]),
        ser_og_his_ne2_dist=round(float(best["d_sh"]), 4),
        his_nd1_acid_dist=round(float(best["d_ha"]), 4),
        ser_cb_og_ne2_angle_deg=round(float(best["ang_cb"]), 2),
        proton_relay_angle_deg=round(float(best["ang_relay"]), 2),
        oxyanion_donor_count=int(best["donor_cnt"]),
        oxyanion_min_dist=round(float(best["ox_min_d"]), 4) if best["ox_min_d"] is not None else None,
        active_site_rmsd=round(float(best["rmsd"]), 4),
        best_reference_template=str(best["best_tpl"]),
        n_candidate_triads=len(candidates),
    )


# ---------------------------------------------------------------------------
# Stage S5: Active-Site Cleft SASA, Peripherality & Electrostatics/Hydrophobicity
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CleftExposureResult:
    """Stage S5 active-site cleft exposure and physicochemical gating result."""

    model_id: str
    ser_res_id: int
    exposure_percentile: float
    exposure_rg_norm: float
    exposure_abs_angstrom: float
    og_sasa: float
    cleft_depth: float
    shell_hydrophobicity: float
    net_shell_charge: float
    aromatic_clamp_count: int
    composite_score: float
    passes_cleft_gate: bool
    threshold: float


def _atom_shrake_rupley_sasa(
    atom_idx: int,
    coords: np.ndarray,
    atom_names: np.ndarray,
    *,
    probe_radius: float = 1.4,
) -> float:
    center = coords[atom_idx]
    elem = _infer_element_symbol(str(atom_names[atom_idx]))
    r_i = VDW_RADII.get(elem, 1.70) + probe_radius
    pts = center + r_i * _UNIT_SPHERE_96

    dists_center = np.linalg.norm(coords - center, axis=1)
    nbr_idx = np.nonzero((dists_center > 1e-6) & (dists_center < (r_i + 1.80 + probe_radius)))[0]
    if len(nbr_idx) == 0:
        return float(4.0 * math.pi * r_i * r_i)

    nbr_coords = coords[nbr_idx]
    nbr_radii = np.asarray(
        [
            VDW_RADII.get(_infer_element_symbol(str(atom_names[j])), 1.70) + probe_radius
            for j in nbr_idx
        ],
        dtype=np.float64,
    )
    # Test which sphere points are outside all neighbor spheres
    d2 = np.sum((pts[:, None, :] - nbr_coords[None, :, :]) ** 2, axis=2)
    buried = np.any(d2 < (nbr_radii[None, :] ** 2), axis=1)
    frac_exposed = float(np.mean(~buried))
    return float(4.0 * math.pi * r_i * r_i * frac_exposed)


def score_cleft_exposure(
    model: StructureModel,
    ser_res_id: int,
    *,
    chain_id: str | None = None,
    ser_ins_code: str | None = None,
    threshold: float = PINNED_COMPOSITE_THRESHOLD,
) -> CleftExposureResult:
    """Stage S5: Compute active-site Shrake-Rupley SASA, scale-invariant Ser
    peripherality, steric lid-burial depth, shell electrostatics/hydrophobicity,
    and control-anchored composite cleft score.
    """
    all_icodes = model.ins_code if len(model.ins_code) == len(model.res_id) else np.full(len(model.res_id), "", dtype="<U4")
    ch_mask = np.ones(len(model.res_id), dtype=bool)
    if chain_id is not None:
        ch_mask = model.chain_id == chain_id
    else:
        og_cond = (model.res_id == ser_res_id) & (model.atom_name == "OG")
        if ser_ins_code is not None:
            og_cond &= all_icodes == ser_ins_code
        og_all = np.nonzero(og_cond)[0]
        if len(og_all) == 0:
            raise ValueError(f"Catalytic SER {ser_res_id} OG atom not found in model {model.model_id!r}.")
        ch_mask = model.chain_id == model.chain_id[int(og_all[0])]
    coords = model.coords[ch_mask]
    anames = model.atom_name[ch_mask]
    rnames = model.res_name[ch_mask]
    rids = model.res_id[ch_mask]
    icodes = all_icodes[ch_mask]

    og_sel = (rids == ser_res_id) & (anames == "OG")
    if ser_ins_code is not None:
        og_sel &= icodes == ser_ins_code
    og_matches = np.nonzero(og_sel)[0]
    if len(og_matches) == 0:
        raise ValueError(f"Catalytic SER {ser_res_id} OG atom not found in model {model.model_id!r}.")
    og_idx = int(og_matches[0])
    ser_ic = str(icodes[og_idx])
    og = coords[og_idx]

    ca_mask = anames == "CA"
    ca_coords = coords[ca_mask]
    ca_rids = rids[ca_mask]
    ca_icodes = icodes[ca_mask]
    if len(ca_coords) == 0:
        raise ValueError(f"No CA atoms found in model {model.model_id!r}.")
    centroid = np.mean(ca_coords, axis=0)
    d_ca = np.linalg.norm(ca_coords - centroid, axis=1)
    rg = max(float(np.sqrt(np.mean(d_ca * d_ca))), 1e-6)
    d_og = float(np.linalg.norm(og - centroid))

    ser_ca_idx = np.nonzero((ca_rids == ser_res_id) & (ca_icodes == ser_ic))[0]
    d_ser_ca = float(np.linalg.norm(ca_coords[ser_ca_idx[0]] - centroid)) if len(ser_ca_idx) > 0 else d_og
    exposure_pct = float(np.mean(d_ca < d_ser_ca))
    exposure_rgn = d_og / rg

    og_sasa = _atom_shrake_rupley_sasa(og_idx, coords, anames, probe_radius=1.4)

    # Outward hemisphere lid-occlusion fraction (cleft_depth in [0, 1])
    outward = og - centroid
    out_norm = float(np.linalg.norm(outward))
    outward = outward / out_norm if out_norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    hemi_rays = _UNIT_SPHERE_96[(_UNIT_SPHERE_96 @ outward) >= 0.15]
    non_ser = coords[(rids != ser_res_id) | (icodes != ser_ic)]
    rel = non_ser - og
    rel_d = np.linalg.norm(rel, axis=1)
    cap_mask = (rel_d >= 3.8) & (rel_d <= 11.5)
    cap_atoms = non_ser[cap_mask]
    occluded = 0
    if len(cap_atoms) > 0 and len(hemi_rays) > 0:
        for ray in hemi_rays:
            # Check cylinder of radius 2.2 A along outward ray [3.8, 11.5] A
            proj = (cap_atoms - og) @ ray
            along = (proj >= 3.5) & (proj <= 11.5)
            if np.any(along):
                perp2 = np.sum(((cap_atoms[along] - og) - proj[along, None] * ray[None, :]) ** 2, axis=1)
                if np.any(perp2 <= 2.2 * 2.2):
                    occluded += 1
    cleft_depth = float(occluded / max(len(hemi_rays), 1))

    # Active-site shell (<= 10.0 A of Ser OG) electrostatics, hydrophobicity & aromatics
    ca_dists_og = np.linalg.norm(ca_coords - og, axis=1)
    ca_rnames = rnames[ca_mask]
    shell_sel = (ca_dists_og > 0.1) & (ca_dists_og <= 10.5)
    shell_resnames = [str(rn) for rn in ca_rnames[shell_sel]]
    if shell_resnames:
        hydro = float(np.mean([KYTE_DOOLITTLE.get(rn, 0.0) for rn in shell_resnames]))
        net_q = float(sum(FORMAL_CHARGE.get(rn, 0.0) for rn in shell_resnames))
    else:
        hydro = 0.0
        net_q = 0.0

    # Aromatic sidechain centroids in [4.5, 10.0] A clamping shell
    arom_count = 0
    unique_res_keys: list[tuple[int, str]] = list(
        dict.fromkeys((int(rids[k]), str(icodes[k])) for k in range(len(rids)))
    )
    for rid, ic in unique_res_keys:
        rmask = (rids == rid) & (icodes == ic)
        rn = str(rnames[rmask][0])
        if rn not in ("TRP", "TYR", "PHE"):
            continue
        side_mask = rmask & (~np.isin(anames, ["N", "CA", "C", "O"]))
        pts = coords[side_mask] if np.any(side_mask) else coords[rmask]
        d_ring = float(np.linalg.norm(np.mean(pts, axis=0) - og))
        if 4.5 <= d_ring <= 10.0:
            arom_count += 1

    raw_metrics = {
        "exposure_percentile": exposure_pct,
        "og_sasa": og_sasa,
        "cleft_depth": cleft_depth,
        "hydrophobicity": hydro,
        "electrostatic_balance": net_q,
        "aromatic_clamp": float(arom_count),
    }

    composite = 0.0
    for key, spec in POSITIVE_CLEFT_ANCHOR.items():
        z_val = (raw_metrics[key] - spec["center"]) / spec["scale"]
        orient = spec["orientation"]
        contrib = (orient * z_val) if orient != 0.0 else (-abs(z_val))
        composite += spec["weight"] * contrib

    return CleftExposureResult(
        model_id=model.model_id,
        ser_res_id=int(ser_res_id),
        exposure_percentile=round(exposure_pct, 4),
        exposure_rg_norm=round(exposure_rgn, 4),
        exposure_abs_angstrom=round(d_og, 4),
        og_sasa=round(og_sasa, 4),
        cleft_depth=round(cleft_depth, 4),
        shell_hydrophobicity=round(hydro, 4),
        net_shell_charge=round(net_q, 4),
        aromatic_clamp_count=arom_count,
        composite_score=round(float(composite), 4),
        passes_cleft_gate=bool(composite >= threshold),
        threshold=float(threshold),
    )


# ---------------------------------------------------------------------------
# Seeded Synthetic Hydrolase Ensemble Generator (seed = 1729, PCG64)
# ---------------------------------------------------------------------------
def _build_synthetic_hydrolase(
    rng: np.random.Generator,
    *,
    model_id: str,
    cohort: str,
    has_triad: bool,
    surface_exposed: bool,
    mean_plddt: float,
    seq_identity: float,
    foldseek_bits: float,
    n_residues: int = 84,
) -> StructureModel:
    """Construct a realistic 3D alpha/beta-hydrolase scaffold with controllable
    catalytic triad integrity and surface-groove vs lid-buried cleft geometry.
    """
    tpl_key = "IsPETase_6EQE" if float(rng.random()) < 0.5 else "LCC_4EB0"
    tpl = REFERENCE_ACTIVE_SITE_TEMPLATES[tpl_key]["atoms"]

    # Place catalytic Ser OG either on an open peripheral surface groove (+x rim)
    # or deep inside the globular core with an overhanging lid (+x cap).
    if surface_exposed:
        active_origin = np.array([12.8 + rng.normal(0.0, 0.5), 0.0, 0.0], dtype=np.float64)
    else:
        active_origin = np.array([2.2 + rng.normal(0.0, 0.5), 0.0, 0.0], dtype=np.float64)

    jitter_sd = 0.07
    atom_names: list[str] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    res_ids: list[int] = []
    coords: list[np.ndarray] = []
    bfacs: list[float] = []

    def _add(rid: int, rname: str, aname: str, xyz: np.ndarray, bf: float) -> None:
        atom_names.append(aname)
        res_names.append(rname)
        chain_ids.append("A")
        res_ids.append(rid)
        coords.append(xyz)
        bfacs.append(float(np.clip(bf, 0.45, 0.99)))

    # Orient local active-site frame so outward (-HIS) points along +x away from core
    away_tpl = np.asarray(tpl["SER_OG"]) - np.asarray(tpl["HIS_NE2"])
    away_tpl = away_tpl / np.linalg.norm(away_tpl)
    target_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v = np.cross(away_tpl, target_dir)
    s_norm = float(np.linalg.norm(v))
    c_dot = float(np.dot(away_tpl, target_dir))
    if s_norm > 1e-8:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        rot = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_dot) / (s_norm * s_norm))
    else:
        rot = np.eye(3)

    def _place_tpl(key: str) -> np.ndarray:
        base = np.asarray(tpl[key], dtype=np.float64) @ rot.T
        return active_origin + base + rng.normal(0.0, jitter_sd, size=3)

    # Scaffold non-catalytic core residues inside an ellipsoid centered at (0, 0, 0)
    aa_pool = ["ALA", "VAL", "LEU", "ILE", "GLY", "THR", "PRO", "ASN", "GLN", "ASP", "LYS"]
    reserved = {28, 29, 40, 41, 56, 68, 72, 74}

    idx_sphere = 0
    for rid in range(1, n_residues + 1):
        res_bf = float(rng.normal(mean_plddt, 0.025))
        if rid == 40:
            # Catalytic position (SER or ALA trap)
            if has_triad:
                _add(40, "SER", "N", _place_tpl("SER_N"), res_bf)
                _add(40, "SER", "CA", _place_tpl("SER_CA"), res_bf)
                _add(40, "SER", "C", _place_tpl("SER_C"), res_bf)
                _add(40, "SER", "O", _place_tpl("SER_O"), res_bf)
                _add(40, "SER", "CB", _place_tpl("SER_CB"), res_bf)
                _add(40, "SER", "OG", active_origin.copy(), res_bf)
            else:
                _add(40, "ALA", "N", _place_tpl("SER_N"), res_bf)
                _add(40, "ALA", "CA", _place_tpl("SER_CA"), res_bf)
                _add(40, "ALA", "C", _place_tpl("SER_C"), res_bf)
                _add(40, "ALA", "O", _place_tpl("SER_O"), res_bf)
                _add(40, "ALA", "CB", _place_tpl("SER_CB"), res_bf)
        elif rid == 41:
            # Oxyanion donor 1
            ox1 = _place_tpl("OX1_N")
            _add(41, "MET", "N", ox1, res_bf)
            _add(41, "MET", "CA", ox1 + np.array([-0.6, 1.2, 0.4]), res_bf)
            _add(41, "MET", "C", ox1 + np.array([-1.5, 1.8, -0.3]), res_bf)
            _add(41, "MET", "O", ox1 + np.array([-1.9, 1.3, -1.3]), res_bf)
        elif rid == 28:
            # Oxyanion donor 2 + Subsite aromatic Tyr
            ox2 = _place_tpl("OX2_N")
            _add(28, "TYR", "N", ox2, res_bf)
            _add(28, "TYR", "CA", ox2 + np.array([-0.5, -1.2, 0.5]), res_bf)
            _add(28, "TYR", "C", ox2 + np.array([-1.4, -1.8, -0.2]), res_bf)
            _add(28, "TYR", "O", ox2 + np.array([-1.8, -1.4, -1.2]), res_bf)
            ring_c = active_origin + np.array([0.8, -5.8, 1.4])
            _add(28, "TYR", "CG", ring_c, res_bf)
            _add(28, "TYR", "CZ", ring_c + np.array([0.3, -0.9, 0.2]), res_bf)
        elif rid == 29:
            ox3 = _place_tpl("OX3_N")
            _add(29, "ALA", "N", ox3, res_bf)
            _add(29, "ALA", "CA", ox3 + np.array([-0.9, 0.3, -1.1]), res_bf)
            _add(29, "ALA", "C", ox3 + np.array([-1.8, 0.9, -1.6]), res_bf)
            _add(29, "ALA", "O", ox3 + np.array([-2.2, 1.9, -1.1]), res_bf)
        elif rid == 56:
            # Catalytic Asp
            _add(56, "ASP", "N", _place_tpl("ASP_CA") + np.array([-1.2, 0.4, 0.3]), res_bf)
            _add(56, "ASP", "CA", _place_tpl("ASP_CA"), res_bf)
            _add(56, "ASP", "C", _place_tpl("ASP_CA") + np.array([0.6, 1.1, -0.6]), res_bf)
            _add(56, "ASP", "O", _place_tpl("ASP_CA") + np.array([1.2, 1.9, -0.1]), res_bf)
            _add(56, "ASP", "CB", _place_tpl("ASP_CB"), res_bf)
            _add(56, "ASP", "CG", _place_tpl("ASP_CG"), res_bf)
            _add(56, "ASP", "OD1", _place_tpl("ASP_OD1"), res_bf)
            _add(56, "ASP", "OD2", _place_tpl("ASP_OD2"), res_bf)
        elif rid == 68:
            # Catalytic His
            _add(68, "HIS", "N", _place_tpl("HIS_CA") + np.array([-1.1, -0.6, 0.4]), res_bf)
            _add(68, "HIS", "CA", _place_tpl("HIS_CA"), res_bf)
            _add(68, "HIS", "C", _place_tpl("HIS_CA") + np.array([0.8, -1.1, -0.5]), res_bf)
            _add(68, "HIS", "O", _place_tpl("HIS_CA") + np.array([1.5, -1.8, 0.1]), res_bf)
            _add(68, "HIS", "CB", _place_tpl("HIS_CB"), res_bf)
            _add(68, "HIS", "CG", _place_tpl("HIS_CG"), res_bf)
            _add(68, "HIS", "ND1", _place_tpl("HIS_ND1"), res_bf)
            _add(68, "HIS", "CE1", _place_tpl("HIS_CE1"), res_bf)
            _add(68, "HIS", "NE2", _place_tpl("HIS_NE2"), res_bf)
            _add(68, "HIS", "CD2", _place_tpl("HIS_CD2"), res_bf)
        elif rid in (72, 74):
            # Subsite Trp/Phe in PETases or steric overhanging lid in buried hydrolases
            if surface_exposed:
                offset = np.array([-0.5, 5.9 if rid == 72 else -3.5, 3.8 if rid == 72 else -5.2])
                c_pos = active_origin + offset + rng.normal(0.0, 0.25, size=3)
                _add(rid, "TRP", "N", c_pos + np.array([-1.2, 0.3, 0.2]), res_bf)
                _add(rid, "TRP", "CA", c_pos + np.array([-0.4, 0.8, 0.6]), res_bf)
                _add(rid, "TRP", "C", c_pos + np.array([-0.9, 1.9, 1.1]), res_bf)
                _add(rid, "TRP", "O", c_pos + np.array([-1.8, 2.3, 0.7]), res_bf)
                _add(rid, "TRP", "CG", c_pos, res_bf)
                _add(rid, "TRP", "CZ2", c_pos + np.array([0.5, -0.6, 0.4]), res_bf)
            else:
                # Overhanging steric lid directly occluding outward +x rays from Ser OG
                lid_pos = active_origin + np.array([3.6 if rid == 72 else 5.2, 0.4 if rid == 72 else -0.5, 0.2])
                _add(rid, "LEU", "N", lid_pos + np.array([0.2, 1.1, 0.0]), res_bf)
                _add(rid, "LEU", "CA", lid_pos, res_bf)
                _add(rid, "LEU", "C", lid_pos + np.array([0.4, -1.0, 0.5]), res_bf)
                _add(rid, "LEU", "O", lid_pos + np.array([0.1, -1.2, -0.8]), res_bf)
                _add(rid, "LEU", "CB", lid_pos + np.array([-0.6, 0.1, 0.6]), res_bf)
        elif rid not in reserved:
            u = _UNIT_SPHERE_160[idx_sphere % len(_UNIT_SPHERE_160)]
            idx_sphere += 1
            if surface_exposed:
                # Core sits strictly behind active_origin (-x side) so Ser is peripheral and open
                rad = float(rng.uniform(4.5, 11.2))
                ca_xyz = np.array([-abs(u[0]) * rad - 1.5, u[1] * rad, u[2] * rad])
            else:
                # Globular shell wraps around the buried active_origin (radius 8..15 A)
                rad = float(rng.uniform(8.5, 14.8))
                ca_xyz = u * rad + np.array([2.0, 0.0, 0.0])
            rname = aa_pool[int(rng.integers(0, len(aa_pool)))]
            _add(rid, rname, "N", ca_xyz + np.array([-0.85, 0.45, 0.20]), res_bf)
            _add(rid, rname, "CA", ca_xyz, res_bf)
            _add(rid, rname, "C", ca_xyz + np.array([0.82, 0.52, -0.35]), res_bf)
            _add(rid, rname, "O", ca_xyz + np.array([1.15, 1.58, -0.55]), res_bf)

    # Deterministic 1-letter synthetic sequence reflecting seq_identity
    aa1 = "ACDEFGHIKLMNPQRSTVWY"
    base_seq = "MGSYTQTASGPATNSHVLVIGHSGGAMATYLAGQDPALRGHISVAPTDLGSWFAKLNPGQ"
    seq_chars = list(base_seq)
    n_mut = int(round((1.0 - seq_identity / 100.0) * len(seq_chars)))
    mut_indices = rng.choice(len(seq_chars), size=min(len(seq_chars), max(0, n_mut)), replace=False)
    for mi in mut_indices:
        seq_chars[int(mi)] = aa1[int(rng.integers(0, len(aa1)))]

    return StructureModel(
        model_id=model_id,
        atom_name=np.asarray(atom_names, dtype="<U4"),
        res_name=np.asarray(res_names, dtype="<U3"),
        chain_id=np.asarray(chain_ids, dtype="<U2"),
        res_id=np.asarray(res_ids, dtype=np.int64),
        coords=np.asarray(coords, dtype=np.float64),
        b_factor=np.asarray(bfacs, dtype=np.float64),
        cohort=cohort,
        seq_identity=round(float(seq_identity), 2),
        foldseek_bits=round(float(foldseek_bits), 1),
        sequence="".join(seq_chars),
    )


def generate_synthetic_hydrolase_ensemble(
    *,
    seed: int = DEFAULT_PROTEUS_SEED,
    n_positive_controls: int = 8,
    n_negative_controls: int = 12,
    n_traps: int = 3,
    n_near_homologs: int = 24,
    n_dark_tail: int = 22,
    n_random_floor: int = 60,
) -> dict[str, list[StructureModel]]:
    """Generate a deterministic PCG64 (seed=1729) 3D hydrolase benchmark & audit ensemble.

    Reproduces all structural cohorts of the Proteus dark-proteome investigation:
    - ``positive_controls``: Verified PETase-like surface-groove catalytic clefts.
    - ``negative_controls``: Lid-buried / deep-gorge non-PET serine hydrolases.
    - ``inactivated_traps``: S165A-like catalytic-serine mutant traps (no S4 triad).
    - ``near_homologs_ge30``: Metagenomic hits at ``>= 30%`` sequence identity.
    - ``dark_tail_lt20``: Metagenomic dark-tail decoys at ``< 20%`` sequence identity.
    - ``random_floor``: Uniform triad-bearing hydrolase background (~50% exposed clefts).
    """
    rng = make_pcg64_rng(seed)

    pos = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"POS_PETASE_{i + 1:02d}",
            cohort="positive_controls",
            has_triad=True,
            surface_exposed=True,
            mean_plddt=float(rng.uniform(0.88, 0.96)),
            seq_identity=float(rng.uniform(45.0, 100.0)),
            foldseek_bits=float(rng.uniform(1180.0, 1480.0)),
        )
        for i in range(n_positive_controls)
    ]

    neg = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"NEG_HYDROLASE_{i + 1:02d}",
            cohort="negative_controls",
            has_triad=True,
            surface_exposed=False,
            mean_plddt=float(rng.uniform(0.86, 0.95)),
            seq_identity=float(rng.uniform(14.0, 26.0)),
            foldseek_bits=float(rng.uniform(220.0, 620.0)),
        )
        for i in range(n_negative_controls)
    ]

    traps = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"TRAP_S165A_{i + 1:02d}",
            cohort="inactivated_traps",
            has_triad=False,
            surface_exposed=True,
            mean_plddt=float(rng.uniform(0.90, 0.96)),
            seq_identity=99.0,
            foldseek_bits=1420.0,
        )
        for i in range(n_traps)
    ]

    # >=30% near-homologs: enriched for surface-exposed PETase-like clefts (~75%)
    near_hom = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"MGYP_HOMOLOG_{i + 1:03d}",
            cohort="near_homologs_ge30",
            has_triad=True,
            surface_exposed=(i < int(round(0.75 * n_near_homologs))),
            mean_plddt=float(rng.uniform(0.82, 0.94)),
            seq_identity=float(rng.uniform(32.0, 68.0)),
            foldseek_bits=float(rng.uniform(1120.0, 1380.0)),
        )
        for i in range(n_near_homologs)
    ]

    # <20% dark-tail candidates: fold search finds generic buried hydrolases (0% exposed)
    dark_tail = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"MGYP_DARK_{i + 1:03d}",
            cohort="dark_tail_lt20",
            has_triad=True,
            surface_exposed=False,
            mean_plddt=float(rng.uniform(0.80, 0.93)),
            seq_identity=float(rng.uniform(11.0, 19.6)),
            foldseek_bits=float(rng.uniform(95.0, 340.0)),
        )
        for i in range(n_dark_tail)
    ]

    # Powered random triad-bearing floor (~50% exposed cleft rate matching 105/209 = 50.2%)
    n_floor_exposed = n_random_floor // 2
    floor_flags = [i < n_floor_exposed for i in range(n_random_floor)]
    rng.shuffle(floor_flags)
    random_floor = [
        _build_synthetic_hydrolase(
            rng,
            model_id=f"MGYP_FLOOR_{i + 1:03d}",
            cohort="random_floor",
            has_triad=True,
            surface_exposed=bool(floor_flags[i]),
            mean_plddt=float(rng.uniform(0.80, 0.93)),
            seq_identity=float(rng.uniform(10.0, 24.0)),
            foldseek_bits=float(rng.uniform(60.0, 420.0)),
        )
        for i in range(n_random_floor)
    ]

    return {
        "positive_controls": pos,
        "negative_controls": neg,
        "inactivated_traps": traps,
        "near_homologs_ge30": near_hom,
        "dark_tail_lt20": dark_tail,
        "random_floor": random_floor,
    }
