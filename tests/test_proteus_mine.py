"""Deterministic test suite for proteusMine (proteus-mine v1.0.0, seed=1729)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from proteus_mine import (
    DEFAULT_PROTEUS_SEED,
    LOCKED_CONTROLS_MANIFEST,
    PINNED_COMPOSITE_THRESHOLD,
    REFERENCE_ACTIVE_SITE_TEMPLATES,
    __version__,
    clopper_pearson_one_sided_upper,
    evaluate_plddt_confound_and_powered_floor,
    generate_synthetic_hydrolase_ensemble,
    make_pcg64_rng,
    min_powered_sample_size,
    parse_mmcif_string,
    parse_pdb_string,
    parse_structure_file,
    run_tost_non_superiority,
    s0_dereplicate_sequences,
    score_catalytic_triad,
    score_cleft_exposure,
    verify_controls_manifest,
    write_minimal_pdb,
)
from proteus_mine.cli import main as cli_main


def test_version_manifest_sha256_and_pcg64_seed_1729() -> None:
    assert __version__ == "1.0.0"
    assert DEFAULT_PROTEUS_SEED == 1729
    assert math.isclose(PINNED_COMPOSITE_THRESHOLD, -1.1587, rel_tol=1e-9)

    check = verify_controls_manifest()
    assert check["valid"] is True
    assert check["total_structures"] == 35
    assert check["n_positives"] == 10
    assert check["n_negatives"] == 24
    assert check["n_traps"] == 1
    assert LOCKED_CONTROLS_MANIFEST["zenodo_doi"] == "10.5281/zenodo.20758580"
    assert set(REFERENCE_ACTIVE_SITE_TEMPLATES.keys()) == {"IsPETase_6EQE", "LCC_4EB0"}

    rng1 = make_pcg64_rng(1729)
    rng2 = make_pcg64_rng(1729)
    assert isinstance(rng1.bit_generator, np.random.PCG64)
    np.testing.assert_array_equal(rng1.normal(size=24), rng2.normal(size=24))


def test_pdb_and_mmcif_parsers_and_s0_dereplication(tmp_path: Path) -> None:
    ens = generate_synthetic_hydrolase_ensemble(seed=1729, n_positive_controls=2, n_negative_controls=2)
    model = ens["positive_controls"][0]

    pdb_text = write_minimal_pdb(model)
    pdb_file = tmp_path / "pos_test.pdb"
    pdb_file.write_text(pdb_text, encoding="utf-8")

    parsed_pdb = parse_structure_file(pdb_file)
    assert len(parsed_pdb.coords) == len(model.coords)
    np.testing.assert_allclose(parsed_pdb.coords, model.coords, atol=2e-3)

    # Construct equivalent minimal mmCIF and verify identical triad geometry recovery
    cif_lines = [
        "data_pos_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for i in range(len(model.res_id)):
        cif_lines.append(
            f"ATOM {i + 1} {model.atom_name[i]} {model.res_name[i]} {model.chain_id[i]} "
            f"{int(model.res_id[i])} {model.coords[i, 0]:.3f} {model.coords[i, 1]:.3f} "
            f"{model.coords[i, 2]:.3f} {float(model.b_factor[i]):.2f} 1"
        )
    cif_file = tmp_path / "pos_test.cif"
    cif_file.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")
    parsed_cif = parse_mmcif_string(cif_file.read_text(encoding="utf-8"), model_id="pos_test")
    np.testing.assert_allclose(parsed_cif.coords, model.coords, atol=2e-3)

    seqs = [
        ("seq_a", "MGSYTQTASGPATNSHVLVIGHSGGAMATYLAGQDPALRGHISVAPTDLGSWFAKLNPGQ"),
        ("seq_a_dup", "MGSYTQTASGPATNSHVLVIGHSGGAMATYLAGQDPALRGHISVAPTDLGSWFAKLNPGQ"),
        ("seq_divergent", "MKVLLIGYSGGALAAWLAERDPGLRGHVTIAATDLGNYFAKLNPGRSTVVQPLK"),
    ]
    derep = s0_dereplicate_sequences(seqs, min_seq_id=0.95)
    assert len(derep) == 2


def test_catalytic_triad_gating_and_positive_vs_negative_cleft_separation() -> None:
    ens_a = generate_synthetic_hydrolase_ensemble(seed=1729)
    ens_b = generate_synthetic_hydrolase_ensemble(seed=1729)
    np.testing.assert_array_equal(
        ens_a["positive_controls"][0].coords, ens_b["positive_controls"][0].coords
    )

    # 1. All positive PETase controls pass both S4 triad and S5 surface cleft gate
    pos_scores: list[float] = []
    for m in ens_a["positive_controls"]:
        s4 = score_catalytic_triad(m)
        assert s4.passes is True
        assert s4.ser_res_id == 40 and s4.his_res_id == 68 and s4.acid_res_id == 56
        assert s4.oxyanion_donor_count >= 2
        assert s4.active_site_rmsd is not None and s4.active_site_rmsd < 1.0
        s5 = score_cleft_exposure(m, s4.ser_res_id, chain_id=s4.chain_id)
        assert s5.passes_cleft_gate is True
        pos_scores.append(s5.composite_score)

    # 2. All negative lid-buried serine hydrolases pass S4 triad (intact Ser-His-Asp)
    #    but FAIL Stage S5 cleft exposure (< -1.1587)
    neg_scores: list[float] = []
    for m in ens_a["negative_controls"]:
        s4 = score_catalytic_triad(m)
        assert s4.passes is True
        assert s4.ser_res_id is not None
        s5 = score_cleft_exposure(m, s4.ser_res_id, chain_id=s4.chain_id)
        assert s5.passes_cleft_gate is False
        neg_scores.append(s5.composite_score)

    assert min(pos_scores) > PINNED_COMPOSITE_THRESHOLD > max(neg_scores)

    # 3. All S165A catalytic traps are rejected immediately at Stage S4
    for m in ens_a["inactivated_traps"]:
        s4 = score_catalytic_triad(m)
        assert s4.passes is False
        assert s4.triad_found is False


def test_tost_non_superiority_empirical_and_stratified_math() -> None:
    # Reproduce empirical Proteus revision benchmark: PET branch 96/294 (32.65%) vs
    # enlarged random triad-bearing floor 105/209 (50.24%), plus <20% dark tail 0/22.
    res = run_tost_non_superiority(
        96,
        294,
        105,
        209,
        delta=0.10,
        alpha=0.05,
        strata={
            "near_homologs_ge30": (44, 65),
            "dark_tail_lt20": (0, 22),
        },
    )
    assert math.isclose(res.rate_candidate, 96 / 294, rel_tol=1e-9)
    assert math.isclose(res.rate_baseline, 105 / 209, rel_tol=1e-9)
    assert res.p_upper_non_superiority < 1e-9
    assert res.non_superior_established is True
    assert res.depleted_below_delta is True
    assert res.equivalent_within_delta is False
    assert res.one_sided_95_upper_bound < -0.10

    assert res.strata_results is not None
    dark = res.strata_results["dark_tail_lt20"]
    assert dark["rate"] == 0.0
    assert dark["non_superior_established"] is True
    assert math.isclose(
        dark["clopper_pearson_95_upper"],
        clopper_pearson_one_sided_upper(0, 22, alpha=0.05),
        rel_tol=1e-9,
    )
    assert 0.12 < dark["clopper_pearson_95_upper"] < 0.13

    # Verify strict two-sided TOST equivalence when candidate ~ baseline on large N
    eq = run_tost_non_superiority(252, 500, 250, 500, delta=0.10, alpha=0.05)
    assert eq.equivalent_within_delta is True
    assert -0.10 < eq.ci90_difference[0] < eq.ci90_difference[1] < 0.10


def test_plddt_confound_and_powered_floor_audit() -> None:
    rng = make_pcg64_rng(1729)
    div_recs = [
        {
            "plddt": float(rng.uniform(0.78, 0.92)),
            "passes_cleft": False,
            "composite_score": float(rng.uniform(-3.1, -1.5)),
            "foldseek_bits": float(rng.uniform(110.0, 320.0)),
            "n_residues": 260,
        }
        for _ in range(40)
    ]
    base_recs = [
        {
            "plddt": float(rng.uniform(0.80, 0.94)),
            "passes_cleft": (i % 2 == 0),
            "composite_score": float(rng.uniform(-0.8, 0.4) if i % 2 == 0 else rng.uniform(-2.8, -1.4)),
            "foldseek_bits": float(rng.uniform(180.0, 480.0)),
            "n_residues": 260,
        }
        for i in range(80)
    ]
    hom_recs = [
        {
            "plddt": float(rng.uniform(0.84, 0.96)),
            "passes_cleft": (i % 4 != 0),
            "composite_score": float(rng.uniform(-0.5, 0.8) if i % 4 != 0 else rng.uniform(-2.2, -1.3)),
            "foldseek_bits": float(rng.uniform(1150.0, 1450.0)),
            "n_residues": 260,
        }
        for i in range(40)
    ]

    audit = evaluate_plddt_confound_and_powered_floor(
        div_recs, base_recs, hom_recs, delta=0.10, alpha=0.05, seed=1729
    )
    assert audit.matched_plddt_rescreen["matched_rate"] == 0.0
    assert audit.matched_plddt_rescreen["depletion_persists_after_plddt_matching"] is True
    assert audit.bits_per_residue_gradient["spearman_rho_bits_per_res"] > 0.35
    assert audit.bits_per_residue_gradient["high_bits_tier_pass_rate"] > audit.bits_per_residue_gradient["low_bits_tier_pass_rate"]

    n80 = min_powered_sample_size(0.50, delta=0.10, alpha=0.05, power=0.80)
    assert 300 <= n80 <= 320
    assert audit.powered_discovery_floor["min_n_power_80"] == n80


def test_cli_demo_and_screen_pdb(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    demo_json = tmp_path / "demo_summary.json"
    rc_demo = cli_main(["demo", "--seed", "1729", "--json-out", str(demo_json)])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "proteus-mine v1.0.0" in out_demo
    assert "10.5281/zenodo.20758580" in out_demo
    summary = json.loads(demo_json.read_text(encoding="utf-8"))
    assert summary["manifest_check"]["valid"] is True
    assert summary["cohorts"]["positive_controls"]["n_s5_cleft"] == summary["cohorts"]["positive_controls"]["n_total"]
    assert summary["cohorts"]["negative_controls"]["n_s5_cleft"] == 0
    assert summary["cohorts"]["inactivated_traps"]["n_s4_triad"] == 0
    assert summary["cohorts"]["dark_tail_lt20"]["n_s5_cleft"] == 0

    # Test screen-pdb on a written positive control PDB
    ens = generate_synthetic_hydrolase_ensemble(seed=1729, n_positive_controls=1, n_negative_controls=1)
    pdb_pos = tmp_path / "candidate_petase.pdb"
    pdb_pos.write_text(write_minimal_pdb(ens["positive_controls"][0]), encoding="utf-8")
    rc_scr = cli_main(["screen-pdb", str(pdb_pos), "--json"])
    assert rc_scr == 0
    scr_payload = json.loads(capsys.readouterr().out)
    assert scr_payload["s4_triad"]["passes"] is True
    assert scr_payload["s5_cleft"]["passes_cleft_gate"] is True
    assert scr_payload["petase_like_candidate"] is True


def test_score_cleft_exposure_default_chain_homodimer() -> None:
    from proteus_mine.geometry import StructureModel

    ens = generate_synthetic_hydrolase_ensemble(seed=1729, n_positive_controls=1, n_negative_controls=0)
    chain_a = ens["positive_controls"][0]
    n_atoms = len(chain_a.res_id)
    coords_b = chain_a.coords + np.array([40.0, 0.0, 0.0])
    dimer = StructureModel(
        model_id="homodimer_test",
        coords=np.vstack([chain_a.coords, coords_b]),
        atom_name=np.concatenate([chain_a.atom_name, chain_a.atom_name]),
        res_name=np.concatenate([chain_a.res_name, chain_a.res_name]),
        res_id=np.concatenate([chain_a.res_id, chain_a.res_id]),
        chain_id=np.concatenate([np.full(n_atoms, "A"), np.full(n_atoms, "B")]),
        b_factor=np.concatenate([chain_a.b_factor, chain_a.b_factor]),
    )
    res_none = score_cleft_exposure(dimer, ser_res_id=40, chain_id=None)
    res_a = score_cleft_exposure(dimer, ser_res_id=40, chain_id="A")
    assert res_none.aromatic_clamp_count == res_a.aromatic_clamp_count
    assert res_none.exposure_percentile == res_a.exposure_percentile
    assert res_none.cleft_depth == res_a.cleft_depth
    assert res_none.composite_score == res_a.composite_score


def test_hydrogen_element_inference_and_pdb_column_widths() -> None:
    """Verify issue #10: digit-prefixed hydrogens infer H and write_minimal_pdb preserves columns."""
    from proteus_mine.geometry import StructureModel, _atom_shrake_rupley_sasa

    coords = np.array([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]], dtype=np.float64)
    sasa_h = _atom_shrake_rupley_sasa(0, coords, np.asarray(["OG", "H"]))
    sasa_1hb = _atom_shrake_rupley_sasa(0, coords, np.asarray(["OG", "1HB"]))
    sasa_c = _atom_shrake_rupley_sasa(0, coords, np.asarray(["OG", "CB"]))
    assert math.isclose(sasa_1hb, sasa_h, rel_tol=1e-12)
    assert sasa_1hb > sasa_c

    large_model = StructureModel(
        model_id="col_test",
        coords=np.array([[1.234, 5.678, 9.012], [2.0, 3.0, 4.0]], dtype=np.float64),
        atom_name=np.asarray(["1HB", "2HG"], dtype="<U4"),
        res_name=np.asarray(["SER", "SER"], dtype="<U3"),
        res_id=np.asarray([10000, 10001], dtype=np.int64),
        chain_id=np.asarray(["A", "A"], dtype="<U2"),
        b_factor=np.asarray([0.85, 0.85], dtype=np.float64),
    )
    atom_lines = [ln for ln in write_minimal_pdb(large_model).splitlines() if ln.startswith("ATOM")]
    assert len(atom_lines) == 2
    assert atom_lines[0][22:26] == "   0"
    assert atom_lines[0][30:38].strip() == "1.234"
    assert atom_lines[0][76:78] == " H"
    assert atom_lines[1][22:26] == "   1"
    assert atom_lines[1][76:78] == " H"

    # Verify atom serial wraps cleanly past 99999 without shifting coordinates
    n_big = 100000
    big_coords = np.zeros((n_big, 3), dtype=np.float64)
    big_coords[-1] = [1.5, 2.5, 3.5]
    big_model = StructureModel(
        model_id="serial_wrap",
        coords=big_coords,
        atom_name=np.full(n_big, "CA", dtype="<U4"),
        res_name=np.full(n_big, "ALA", dtype="<U3"),
        res_id=np.full(n_big, 1, dtype=np.int64),
        chain_id=np.full(n_big, "A", dtype="<U2"),
        b_factor=np.full(n_big, 0.5, dtype=np.float64),
    )
    last_atom = [ln for ln in write_minimal_pdb(big_model).splitlines() if ln.startswith("ATOM")][-1]
    assert last_atom[6:11] == "    1"
    assert last_atom[30:38].strip() == "1.500"


def test_verify_controls_manifest_detects_drift_and_non_hex_hashes(monkeypatch) -> None:
    import copy
    import hashlib

    from proteus_mine import controls as ctrl

    def _recompute_sha(manifest: dict) -> str:
        body = {
            "zenodo_doi": manifest["zenodo_doi"],
            "pinned_threshold": manifest["pinned_threshold"],
            "template_digests": manifest["template_digests"],
            "structures": manifest["structures"],
        }
        return hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    # 1. Threshold drift fails even if manifest_sha256 is rewritten to match
    m_drift = copy.deepcopy(LOCKED_CONTROLS_MANIFEST)
    m_drift["pinned_threshold"] = -999.0
    m_drift["manifest_sha256"] = _recompute_sha(m_drift)
    monkeypatch.setattr(ctrl, "LOCKED_CONTROLS_MANIFEST", m_drift)
    assert verify_controls_manifest()["valid"] is False

    # 2. Non-hex 64-character pdb_sha256 fails even if manifest_sha256 matches
    m_bad_hex = copy.deepcopy(LOCKED_CONTROLS_MANIFEST)
    m_bad_hex["structures"][0]["pdb_sha256"] = "Z" * 64
    m_bad_hex["manifest_sha256"] = _recompute_sha(m_bad_hex)
    monkeypatch.setattr(ctrl, "LOCKED_CONTROLS_MANIFEST", m_bad_hex)
    assert verify_controls_manifest()["valid"] is False

    # 3. Template coordinate tampering fails even if template_sha256 and manifest_sha256 match
    t_drift = copy.deepcopy(REFERENCE_ACTIVE_SITE_TEMPLATES)
    t_drift["IsPETase_6EQE"]["atoms"]["SER_OG"] = [1.0, 0.0, 0.0]
    raw = {k: v for k, v in t_drift["IsPETase_6EQE"].items() if k != "template_sha256"}
    new_digest = ctrl.compute_template_sha256(raw)
    t_drift["IsPETase_6EQE"]["template_sha256"] = new_digest
    m_tpl = copy.deepcopy(LOCKED_CONTROLS_MANIFEST)
    m_tpl["template_digests"]["IsPETase_6EQE"] = new_digest
    m_tpl["manifest_sha256"] = _recompute_sha(m_tpl)
    monkeypatch.setattr(ctrl, "REFERENCE_ACTIVE_SITE_TEMPLATES", t_drift)
    monkeypatch.setattr(ctrl, "LOCKED_CONTROLS_MANIFEST", m_tpl)
    assert verify_controls_manifest()["valid"] is False


def test_plddt_matching_excludes_low_confidence_and_enforces_caliper() -> None:
    """Verify issue #1: pLDDT matching excludes <0.70 folds, uses shared support, and enforces caliper."""
    # 1. Disjoint disordered divergent cohort (<0.70) vs high-confidence baseline (0.95)
    div_low = [{"plddt": 0.50, "passes_cleft": False} for _ in range(22)]
    base_hi = [{"plddt": 0.95, "passes_cleft": (i % 2 == 0)} for i in range(60)]
    audit_low = evaluate_plddt_confound_and_powered_floor(div_low, base_hi)
    res_low = audit_low.matched_plddt_rescreen
    assert res_low["n_matched"] == 0
    assert np.isnan(res_low["matched_rate"])
    assert res_low["depletion_persists_after_plddt_matching"] is False

    # 2. Disjoint >=0.70 cohorts separated beyond caliper (0.72 vs 0.95 > 0.05)
    div_disjoint = [{"plddt": 0.72, "passes_cleft": False} for _ in range(20)]
    audit_disjoint = evaluate_plddt_confound_and_powered_floor(div_disjoint, base_hi)
    res_disjoint = audit_disjoint.matched_plddt_rescreen
    assert res_disjoint["n_matched"] == 0
    assert np.isnan(res_disjoint["matched_rate"])
    assert res_disjoint["depletion_persists_after_plddt_matching"] is False

    # 3. Overlapping support with single baseline outlier in empty top bin [0.95, 1.00]
    div_ov = [
        {"plddt": float(val), "passes_cleft": False}
        for val in np.linspace(0.76, 0.91, 30)
    ]
    base_ov = [
        {"plddt": float(val), "passes_cleft": (i % 2 == 0)}
        for i, val in enumerate(np.linspace(0.76, 0.91, 59))
    ]
    base_ov.append({"plddt": 0.96, "passes_cleft": True})
    audit_ov = evaluate_plddt_confound_and_powered_floor(div_ov, base_ov)
    res_ov = audit_ov.matched_plddt_rescreen
    assert res_ov["n_matched"] >= 4
    assert res_ov["matched_rate"] == 0.0
    assert res_ov["depletion_persists_after_plddt_matching"] is True


def test_oxyanion_hole_excludes_proline_backbone_n() -> None:
    """Verify issue #9: PRO cyclic backbone N lacks an amide NH proton and cannot donate."""
    ens = generate_synthetic_hydrolase_ensemble(seed=1729, n_positive_controls=1, n_negative_controls=0)
    pos = ens["positive_controls"][0]
    assert score_catalytic_triad(pos).passes is True

    res_name_pro = pos.res_name.copy()
    for i, rid in enumerate(pos.res_id):
        if int(rid) not in {40, 56, 68}:
            res_name_pro[i] = "PRO"
    from proteus_mine.geometry import StructureModel

    pos_pro = StructureModel(
        model_id="pro_oxyanion_test",
        coords=pos.coords,
        atom_name=pos.atom_name,
        res_name=res_name_pro,
        res_id=pos.res_id,
        chain_id=pos.chain_id,
        b_factor=pos.b_factor,
        ins_code=pos.ins_code,
    )
    res = score_catalytic_triad(pos_pro)
    assert res.oxyanion_donor_count == 0
    assert res.passes is False


def test_triad_search_skips_failing_closer_bystander_acid() -> None:
    """Verify issue #8: closer failing bystander Asp/Glu oxygen must not shadow intact triad."""
    from proteus_mine.geometry import StructureModel, _bond_angle_deg

    ens = generate_synthetic_hydrolase_ensemble(seed=1729, n_positive_controls=1, n_negative_controls=0)
    pos = ens["positive_controls"][0]
    baseline = score_catalytic_triad(pos)
    assert baseline.passes is True
    assert baseline.ser_res_id == 40 and baseline.his_res_id == 68 and baseline.acid_res_id == 56
    assert baseline.his_nd1_acid_dist is not None

    ser_og = pos.coords[(pos.res_id == 40) & (pos.atom_name == "OG")][0]
    his_ne2 = pos.coords[(pos.res_id == 68) & (pos.atom_name == "NE2")][0]
    his_nd1 = pos.coords[(pos.res_id == 68) & (pos.atom_name == "ND1")][0]
    # Place bystander ASP 99 OD1 strictly closer to HIS 68 ND1 than ASP 56 with acute relay angle
    bystander_od1 = his_nd1 + 0.45 * (ser_og - his_nd1)
    assert float(np.linalg.norm(his_nd1 - bystander_od1)) < baseline.his_nd1_acid_dist
    assert _bond_angle_deg(ser_og, his_ne2, bystander_od1) < 95.0

    aug = StructureModel(
        model_id="bystander_acid_test",
        coords=np.vstack([pos.coords, bystander_od1[None, :]]),
        atom_name=np.concatenate([pos.atom_name, np.array(["OD1"], dtype=pos.atom_name.dtype)]),
        res_name=np.concatenate([pos.res_name, np.array(["ASP"], dtype=pos.res_name.dtype)]),
        res_id=np.concatenate([pos.res_id, np.array([99], dtype=pos.res_id.dtype)]),
        chain_id=np.concatenate([pos.chain_id, np.array([pos.chain_id[0]], dtype=pos.chain_id.dtype)]),
        b_factor=np.concatenate([pos.b_factor, np.array([0.90], dtype=pos.b_factor.dtype)]),
        ins_code=np.concatenate([pos.ins_code, np.array([""], dtype=pos.ins_code.dtype)]),
    )
    res = score_catalytic_triad(aug)
    assert res.passes is True
    assert res.acid_res_id == 56


