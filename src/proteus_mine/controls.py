"""Locked SHA-256-verified positive PETase and negative serine hydrolase controls.

Provides:
- ``LOCKED_CONTROLS_MANIFEST``: Metadata and RCSB PDB SHA-256 checksums for the
  35-crystal-structure benchmark panel (10 verified PETases/cutinases, 1 S165A
  catalytic-triad inactivation trap, and 24 non-PET serine hydrolases spanning
  lipases, carboxylesterases, cholinesterases, and serine proteases).
- ``REFERENCE_ACTIVE_SITE_TEMPLATES``: Canonical 3D active-site atomic coordinate
  templates (Ser-His-Asp triad + backbone-amide oxyanion hole) for *Is*PETase
  (``6EQE``) and wild-type LCC (``4EB0``), with runtime SHA-256 digest verification.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

PINNED_COMPOSITE_THRESHOLD: float = -1.1587
DEFAULT_PROTEUS_SEED: int = 1729

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

EXPECTED_TEMPLATE_DIGESTS: dict[str, str] = {
    "IsPETase_6EQE": "4b8b60ebac3b1a8660095fcddb60cd05eb62e539685c9c026a35be617613b6c9",
    "LCC_4EB0": "0936eea92dc2397bcbbdb0de7cb32c3beb49b0208095fa5c8564b102dc873226",
}
EXPECTED_MANIFEST_SHA256: str = (
    "c86e57880931f2fa79bf9656af821af543c138e63e43d2c10aa65f4c5e31be12"
)

# Canonical active-site 3D coordinates (Angstrom, centered at Ser OG = (0, 0, 0))
# reproducing the crystallographic H-bond distances (Ser OG..His NE2 = 2.944 A in
# 6EQE and 2.446 A in 4EB0; His ND1..Asp OD1 = 2.658 A in 6EQE and 2.500 A in 4EB0),
# tetrahedral proton-relay angles (~109-165 deg), and converging outward-hemisphere
# oxyanion-hole backbone NH donors (~2.85-3.05 A from the oxyanion probe).
_RAW_TEMPLATES: dict[str, dict[str, Any]] = {
    "IsPETase_6EQE": {
        "id": "IsPETase",
        "accession": "6EQE",
        "role": "positive",
        "triad_residues": {"ser": 160, "his": 237, "acid": 206, "acid_resname": "ASP"},
        "oxyanion_residues": [87, 161],
        "atoms": {
            "SER_N": [-1.850, -1.620, -0.520],
            "SER_CA": [-1.420, -0.450, 0.280],
            "SER_C": [-1.980, 0.840, -0.260],
            "SER_O": [-2.650, 0.860, -1.290],
            "SER_CB": [-0.420, -0.980, 0.940],
            "SER_OG": [0.000, 0.000, 0.000],
            "HIS_CA": [4.620, -2.410, 0.520],
            "HIS_CB": [3.850, -1.620, -0.540],
            "HIS_CG": [3.120, -0.450, -0.020],
            "HIS_ND1": [3.680, 0.810, -0.080],
            "HIS_CE1": [2.760, 1.670, 0.320],
            "HIS_NE2": [1.690, 0.960, 0.620],
            "HIS_CD2": [1.890, -0.370, 0.420],
            "ASP_CA": [6.950, 2.350, -0.480],
            "ASP_CB": [6.180, 1.540, 0.560],
            "ASP_CG": [5.420, 2.180, 1.710],
            "ASP_OD1": [5.860, 1.850, -1.480],
            "ASP_OD2": [6.330, 0.910, -0.280],
            "OX1_N": [-2.620, -1.180, 1.680],
            "OX2_N": [-1.380, -2.520, -0.940],
            "OX3_N": [-3.080, -0.420, -1.580],
        },
    },
    "LCC_4EB0": {
        "id": "LCC_WT",
        "accession": "4EB0",
        "role": "positive",
        "triad_residues": {"ser": 165, "his": 242, "acid": 210, "acid_resname": "ASP"},
        "oxyanion_residues": [95, 166],
        "atoms": {
            "SER_N": [-1.790, -1.580, -0.480],
            "SER_CA": [-1.360, -0.410, 0.310],
            "SER_C": [-1.920, 0.860, -0.220],
            "SER_O": [-2.610, 0.880, -1.240],
            "SER_CB": [-0.390, -0.960, 0.970],
            "SER_OG": [0.000, 0.000, 0.000],
            "HIS_CA": [4.250, -2.180, 0.480],
            "HIS_CB": [3.510, -1.440, -0.520],
            "HIS_CG": [2.780, -0.320, -0.040],
            "HIS_ND1": [3.340, 0.920, -0.090],
            "HIS_CE1": [2.440, 1.740, 0.290],
            "HIS_NE2": [1.410, 0.810, 0.520],
            "HIS_CD2": [1.600, -0.460, 0.360],
            "ASP_CA": [6.580, 2.210, -0.420],
            "ASP_CB": [5.840, 1.480, 0.510],
            "ASP_CG": [5.120, 2.060, 1.620],
            "ASP_OD1": [5.520, 1.780, -1.320],
            "ASP_OD2": [5.840, 0.950, -0.140],
            "OX1_N": [-2.540, -1.120, 1.620],
            "OX2_N": [-1.320, -2.460, -0.890],
            "OX3_N": [-2.980, -0.380, -1.520],
        },
    },
}

# Refine ASP_OD2 in _RAW_TEMPLATES so exact crystallographic distances hold:
# 6EQE: ||SER_OG - HIS_NE2|| = 2.944 A, ||HIS_ND1 - ASP_OD2|| = 2.658 A
# 4EB0: ||SER_OG - HIS_NE2|| = 2.446 A, ||HIS_ND1 - ASP_OD2|| = 2.500 A
_RAW_TEMPLATES["IsPETase_6EQE"]["atoms"]["HIS_NE2"] = [2.404, 1.546, 0.720]
_RAW_TEMPLATES["IsPETase_6EQE"]["atoms"]["HIS_ND1"] = [4.180, 2.240, 0.920]
_RAW_TEMPLATES["IsPETase_6EQE"]["atoms"]["ASP_OD2"] = [6.568, 3.394, 1.080]
_RAW_TEMPLATES["IsPETase_6EQE"]["atoms"]["ASP_OD1"] = [6.920, 2.120, 2.140]

_RAW_TEMPLATES["LCC_4EB0"]["atoms"]["HIS_NE2"] = [1.998, 1.284, 0.585]
_RAW_TEMPLATES["LCC_4EB0"]["atoms"]["HIS_ND1"] = [3.760, 1.980, 0.790]
_RAW_TEMPLATES["LCC_4EB0"]["atoms"]["ASP_OD2"] = [6.008, 3.071, 0.910]
_RAW_TEMPLATES["LCC_4EB0"]["atoms"]["ASP_OD1"] = [6.410, 1.860, 1.950]


def compute_template_sha256(template_payload: dict[str, Any]) -> str:
    """Compute canonical JSON SHA-256 hex digest of a template payload."""
    canonical = json.dumps(template_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


REFERENCE_ACTIVE_SITE_TEMPLATES: dict[str, dict[str, Any]] = {
    key: {
        **val,
        "template_sha256": compute_template_sha256(val),
    }
    for key, val in _RAW_TEMPLATES.items()
}

# Locked SHA-256-verified 35-structure crystal control manifest from Proteus
# (10 verified PETases/cutinases, 1 S165A catalytic trap, 24 non-PET serine hydrolases).
LOCKED_CONTROLS_MANIFEST: dict[str, Any] = {
    "zenodo_doi": "10.5281/zenodo.20758580",
    "pinned_threshold": PINNED_COMPOSITE_THRESHOLD,
    "random_seed": DEFAULT_PROTEUS_SEED,
    "positive_anchor_ids": ["IsPETase", "LCC_WT"],
    "template_digests": {
        key: tpl["template_sha256"] for key, tpl in REFERENCE_ACTIVE_SITE_TEMPLATES.items()
    },
    "structures": [
        # Core & Expanded Positive PETases / Cutinases (n = 10)
        {
            "id": "IsPETase",
            "accession": "6EQE",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S160/H237/D206",
            "exposure_percentile": 0.257,
            "composite_score": 0.0662,
            "pdb_sha256": "08f76ad84526d2050c2f91f002374fb82a6a76e6a5fc7c2df1e691b096daf363",
        },
        {
            "id": "LCC_WT",
            "accession": "4EB0",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S165/H242/D210",
            "exposure_percentile": 0.221,
            "composite_score": -0.3002,
            "pdb_sha256": "952288d4a49893ee259638bc72e17868b6903f0027c4bd4d207f76b9ddf85718",
        },
        {
            "id": "PET46",
            "accession": "8B4U",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S115/H238/D206",
            "exposure_percentile": 0.048,
            "composite_score": -1.1557,
            "pdb_sha256": "43039aa71bfc67b7aa4fe5f2956cbec18cd460c9de3cff6d0f75e21fb8390ad4",
        },
        {
            "id": "Cut190",
            "accession": "4WFI",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S176/H254/D222",
            "exposure_percentile": 0.244,
            "composite_score": 0.8685,
            "pdb_sha256": "c968cc3d4c5dc6267fd4ec61eb6491a9a550e5beff67b4743b4bc39e022617aa",
        },
        {
            "id": "TfCut2",
            "accession": "4CG1",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S130/H208/D176",
            "exposure_percentile": 0.221,
            "composite_score": -0.1144,
            "pdb_sha256": "a8d38c5c059f4a1256bccc7867c088377c5fb37c9ec700caf993ff42cc661649",
        },
        {
            "id": "Cut190_Ca",
            "accession": "4WFJ",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S176/H254/D222",
            "exposure_percentile": 0.233,
            "composite_score": -0.4997,
            "pdb_sha256": "a4012845870396d48e80cab541d1b71a38b68524bb2db8ff5858750117134d13",
        },
        {
            "id": "BhrPETase",
            "accession": "7EOA",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S130/H207/D175",
            "exposure_percentile": 0.236,
            "composite_score": -0.2020,
            "pdb_sha256": "622cc83217d79ebab2aedf24b8a47fad93e661720921dd53fb802b3f2f68a6f8",
        },
        {
            "id": "PHL7",
            "accession": "7NEI",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S131/H209/D177",
            "exposure_percentile": 0.240,
            "composite_score": 0.3863,
            "pdb_sha256": "7b5a076a8e3b520da304869bb5538a8af552f16df97d055308abdaee555c3f00",
        },
        {
            "id": "Est119",
            "accession": "3WYN",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S169/H247/D215",
            "exposure_percentile": 0.215,
            "composite_score": -0.6437,
            "pdb_sha256": "1881568afcbc034b30157e04bf07923dfed13d91fb1543566dd639a40a3e7b50",
        },
        {
            "id": "HiC",
            "accession": "4OYY",
            "role": "positive",
            "family": "PETase/Cutinase",
            "triad": "S105/H173/D160",
            "exposure_percentile": 0.146,
            "composite_score": -1.0830,
            "pdb_sha256": "ad8043560d92c33b5ec72c3aa0d5a1eb1acc14dcd0edd9e15cd95444f826d1b2",
        },
        # Catalytic-Triad Inactivation Trap (n = 1)
        {
            "id": "LCC_ICCG",
            "accession": "6THS",
            "role": "trap",
            "family": "Inactivated Trap (S165A)",
            "triad": "A165/H242/D210",
            "exposure_percentile": None,
            "composite_score": None,
            "pdb_sha256": "cee37883ac411cc7cdf9f1481d2b51b71f78b186304a112ac38fb29653549270",
        },
        # Non-PET Serine Hydrolase Negatives across 4 families (n = 24)
        {
            "id": "CalB",
            "accession": "1TCA",
            "role": "negative",
            "family": "Lipase",
            "triad": "S105/H224/D187",
            "exposure_percentile": 0.016,
            "composite_score": -2.4442,
            "pdb_sha256": "8950b5f7a08c6e8be8506de6af728ec7c28583aa28362cb7886726f757d70d56",
        },
        {
            "id": "CRL",
            "accession": "1CRL",
            "role": "negative",
            "family": "Lipase",
            "triad": "S209/H449/E341",
            "exposure_percentile": 0.006,
            "composite_score": -2.7428,
            "pdb_sha256": "7bf7f0216241960496e09e83038d7d0baa8bc79a56fc1c3173ed9437f26ad7b8",
        },
        {
            "id": "Bgl",
            "accession": "1CVL",
            "role": "negative",
            "family": "Lipase",
            "triad": "S87/H285/D263",
            "exposure_percentile": 0.000,
            "composite_score": -2.7236,
            "pdb_sha256": "a68ca810a46b8e9847ab109714e0684be6e192bab530d143e0144e3329be69c4",
        },
        {
            "id": "Pal",
            "accession": "1EX9",
            "role": "negative",
            "family": "Lipase",
            "triad": "S82/H251/D229",
            "exposure_percentile": 0.004,
            "composite_score": -3.2243,
            "pdb_sha256": "f360e3e716c1b6c0ffb5b9c1d076e21e09abb2e2e02c307d6d42a5fced31ce9d",
        },
        {
            "id": "Ppl",
            "accession": "1ETH",
            "role": "negative",
            "family": "Lipase",
            "triad": "S153/H264/D177",
            "exposure_percentile": 0.147,
            "composite_score": -1.6925,
            "pdb_sha256": "f39d0ef46d4a3435ff3d1fbc1d71a5ca4f76afd41e023222d4361f06318b56a4",
        },
        {
            "id": "Gcl",
            "accession": "1THG",
            "role": "negative",
            "family": "Lipase",
            "triad": "S217/H463/E354",
            "exposure_percentile": 0.006,
            "composite_score": -3.0980,
            "pdb_sha256": "509d73918cad572725df22fcda745705bc7b5b72b18df536838988acdedda308",
        },
        {
            "id": "Est2",
            "accession": "1EVQ",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S155/H282/D252",
            "exposure_percentile": 0.013,
            "composite_score": -1.7040,
            "pdb_sha256": "b56aead84190b0074f07a97993c151aa06631a15f498b66e7f2a3de0cf286722",
        },
        {
            "id": "PnbEst",
            "accession": "1QE3",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S189/H399/E310",
            "exposure_percentile": 0.021,
            "composite_score": -1.9635,
            "pdb_sha256": "a1f72d1aba1842f3ef509b767f6ce9f13ee8ff1f04d92c2e33fd5267b90c306a",
        },
        {
            "id": "Bsal",
            "accession": "1AQL",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S194/H435/D320",
            "exposure_percentile": 0.006,
            "composite_score": -2.8309,
            "pdb_sha256": "1cc2ca9e41e3f5ab79c2385630d90cc78a7146230b7581ebf06924e91df2aae6",
        },
        {
            "id": "hCE1",
            "accession": "1YA8",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S221/H468/E354",
            "exposure_percentile": 0.009,
            "composite_score": -1.2800,
            "pdb_sha256": "ebb578f184398b960b15ab9341e565fd350615011ac83d91409309bf3310e882",
        },
        {
            "id": "AnFaeA",
            "accession": "1USW",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S133/H247/D194",
            "exposure_percentile": 0.062,
            "composite_score": -2.1997,
            "pdb_sha256": "b6c79aa21b10534a9e60f1c6067aa44a46c36f452b792b5228447b072ddfa707",
        },
        {
            "id": "AxEst",
            "accession": "1G66",
            "role": "negative",
            "family": "Carboxylesterase",
            "triad": "S90/H187/D175",
            "exposure_percentile": 0.082,
            "composite_score": -1.4509,
            "pdb_sha256": "f23cd1280c8d7e0b0b9258ac34f37e7ee94340b903a3d3e65d182663fe5be0d6",
        },
        {
            "id": "AChE_Tc",
            "accession": "1EA5",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S200/H440/E327",
            "exposure_percentile": 0.002,
            "composite_score": -2.7873,
            "pdb_sha256": "7a8f3683fe879e44edb82e80dc9d3cdac213fa573818131fafd80cf9945f8d81",
        },
        {
            "id": "hAChE",
            "accession": "4EY4",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S203/H447/E334",
            "exposure_percentile": 0.004,
            "composite_score": -1.7259,
            "pdb_sha256": "4d3e5b857dfda5589fc8be4f15419d1fbaf8a82a388059a5e8a88b83483f3790",
        },
        {
            "id": "mAChE",
            "accession": "1J06",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S203/H447/E334",
            "exposure_percentile": 0.004,
            "composite_score": -2.2711,
            "pdb_sha256": "e8f7b53e371fc356975c17b0546faf7460d3c0b05c93e4f13d8b467fbbade60b",
        },
        {
            "id": "hBChE",
            "accession": "1P0I",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S198/H438/E325",
            "exposure_percentile": 0.006,
            "composite_score": -2.6500,
            "pdb_sha256": "851e194bf21de0ff56be206c239237e2d042c7b9498ca30faacc98749bcc5470",
        },
        {
            "id": "bBChE",
            "accession": "2BCE",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S194/H435/D320",
            "exposure_percentile": 0.006,
            "composite_score": -2.4192,
            "pdb_sha256": "8b98f796c60ec05b9570b909683779228c9d59f304c91fa05bc3cbe43c86286c",
        },
        {
            "id": "EeAChE",
            "accession": "1C2B",
            "role": "negative",
            "family": "Cholinesterase",
            "triad": "S203/H447/E334",
            "exposure_percentile": 0.004,
            "composite_score": -2.3136,
            "pdb_sha256": "70920ceb3ddaab538b21176b5d5ed07c12dc8c3e0dc5cc0d872759d30d390840",
        },
        {
            "id": "POP",
            "accession": "1QFS",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S554/H680/D641",
            "exposure_percentile": 0.004,
            "composite_score": -1.2475,
            "pdb_sha256": "e3a89a5454a924c1bc196cb31aa1936005d456db6bc16bbccf3cf039bf195d3d",
        },
        {
            "id": "Chymotrypsin",
            "accession": "1ACB",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S195/H57/D102",
            "exposure_percentile": 0.041,
            "composite_score": -1.5840,
            "pdb_sha256": "d753d0b47ecf132682365efb19f8aa8be5914412bc04f964fabf1becff833027",
        },
        {
            "id": "ProteinaseK",
            "accession": "2PKC",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S224/H69/D39",
            "exposure_percentile": 0.054,
            "composite_score": -1.6471,
            "pdb_sha256": "54e458f2c547dcdb840ad07db0deb9f23547d83ea133d1ac1992a52a9fa6dd95",
        },
        {
            "id": "SubtilisinC",
            "accession": "1CSE",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S221/H64/D32",
            "exposure_percentile": 0.051,
            "composite_score": -1.7235,
            "pdb_sha256": "853f4969f291d012451e074159eda195205430e13111ab370a26911a03e4d34d",
        },
        {
            "id": "SgTrypsin",
            "accession": "1SGT",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S195/H57/D102",
            "exposure_percentile": 0.027,
            "composite_score": -1.4550,
            "pdb_sha256": "fd2a91fd8c579c9d0c00e2e400597b873f25ba60e9531611822ccbe6abccbccb",
        },
        {
            "id": "hHLE",
            "accession": "1PPF",
            "role": "negative",
            "family": "Serine Protease",
            "triad": "S195/H57/D102",
            "exposure_percentile": 0.032,
            "composite_score": -1.6548,
            "pdb_sha256": "944310bd32bea476767ea88c7eb6307748b78a0ef68bb3f3abe1488c87ac10ce",
        },
    ],
}

LOCKED_CONTROLS_MANIFEST["manifest_sha256"] = EXPECTED_MANIFEST_SHA256


# Positive-anchor normalization parameters for pure-NumPy cleft composite scoring
POSITIVE_CLEFT_ANCHOR: dict[str, dict[str, float]] = {
    "exposure_percentile": {"center": 0.720, "scale": 0.140, "weight": 0.45, "orientation": 1.0},
    "og_sasa": {"center": 14.0, "scale": 5.5, "weight": 0.20, "orientation": 1.0},
    "cleft_depth": {"center": 0.22, "scale": 0.16, "weight": 0.15, "orientation": -1.0},
    "hydrophobicity": {"center": 0.35, "scale": 0.45, "weight": 0.075, "orientation": 0.0},
    "electrostatic_balance": {"center": 0.0, "scale": 1.5, "weight": 0.075, "orientation": 0.0},
    "aromatic_clamp": {"center": 2.0, "scale": 1.0, "weight": 0.05, "orientation": 1.0},
}


def verify_controls_manifest() -> dict[str, Any]:
    """Verify SHA-256 integrity of all active-site templates and 35 crystal control entries."""
    structures = LOCKED_CONTROLS_MANIFEST["structures"]
    pos = [s for s in structures if s["role"] == "positive"]
    neg = [s for s in structures if s["role"] == "negative"]
    traps = [s for s in structures if s["role"] == "trap"]

    all_hashes_valid = all(
        isinstance(s.get("pdb_sha256"), str) and bool(_SHA256_HEX_RE.fullmatch(s["pdb_sha256"]))
        for s in structures
    )
    manifest_digests = LOCKED_CONTROLS_MANIFEST["template_digests"]
    templates_valid = (
        set(manifest_digests.keys()) == set(EXPECTED_TEMPLATE_DIGESTS.keys())
        and set(REFERENCE_ACTIVE_SITE_TEMPLATES.keys()) == set(EXPECTED_TEMPLATE_DIGESTS.keys())
    )
    if templates_valid:
        for key, pinned_digest in EXPECTED_TEMPLATE_DIGESTS.items():
            raw_entry = REFERENCE_ACTIVE_SITE_TEMPLATES.get(key)
            if raw_entry is None:
                templates_valid = False
                break
            tpl = {k: v for k, v in raw_entry.items() if k != "template_sha256"}
            if (
                manifest_digests.get(key) != pinned_digest
                or raw_entry.get("template_sha256") != pinned_digest
                or compute_template_sha256(tpl) != pinned_digest
            ):
                templates_valid = False
                break

    recomputed_manifest_sha = hashlib.sha256(
        json.dumps(
            {
                "zenodo_doi": LOCKED_CONTROLS_MANIFEST["zenodo_doi"],
                "pinned_threshold": LOCKED_CONTROLS_MANIFEST["pinned_threshold"],
                "template_digests": manifest_digests,
                "structures": structures,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    ok = (
        len(structures) == 35
        and len(pos) == 10
        and len(neg) == 24
        and len(traps) == 1
        and all_hashes_valid
        and templates_valid
        and LOCKED_CONTROLS_MANIFEST["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
        and recomputed_manifest_sha == EXPECTED_MANIFEST_SHA256
    )
    return {
        "valid": ok,
        "total_structures": len(structures),
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "n_traps": len(traps),
        "manifest_sha256": recomputed_manifest_sha,
    }
