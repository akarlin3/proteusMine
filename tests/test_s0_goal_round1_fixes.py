"""Regression tests for Round 1 S0/P0 audit fixes in proteusMine."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus_mine.geometry import (
    StructureModel,
    kabsch_rmsd,
    parse_mmcif_string,
    parse_pdb_string,
    score_cleft_exposure,
)


def test_pm_01_mmcif_primed_atom_names_do_not_crash() -> None:
    cif = "\n".join(
        [
            "data_test",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.B_iso_or_equiv",
            "HETATM O5' ATP A 500 1.0 2.0 3.0 20.0",
            "ATOM CA SER A 1 0.0 0.0 0.0 90.0",
            "ATOM OG SER A 1 1.0 0.0 0.0 90.0",
        ]
    )
    model = parse_mmcif_string(cif, model_id="primed")
    assert len(model.coords) == 2


def test_pm_02_nonfinite_coords_filtered_and_kabsch_guarded() -> None:
    pdb = "\n".join(
        [
            "ATOM      1  CA  SER A   1       nan   0.000   0.000  1.00 90.00           C",
            "ATOM      2  CA  SER A   2     1.000   2.000   3.000  1.00 90.00           C",
        ]
    )
    model = parse_pdb_string(pdb, model_id="nan_test")
    assert len(model.coords) == 1
    assert np.all(np.isfinite(model.coords))

    with pytest.raises(ValueError):
        kabsch_rmsd(np.zeros((0, 3)), np.zeros((0, 3)))
    with pytest.raises(ValueError):
        kabsch_rmsd(np.array([[np.nan, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]))


def test_pm_03_score_cleft_exposure_rejects_no_ca_atoms() -> None:
    model = StructureModel(
        model_id="no_ca",
        atom_name=np.asarray(["OG", "NE2", "OD2"], dtype="<U4"),
        res_name=np.asarray(["SER", "HIS", "ASP"], dtype="<U3"),
        chain_id=np.asarray(["A", "A", "A"], dtype="<U2"),
        res_id=np.asarray([1, 2, 3], dtype=np.int64),
        coords=np.asarray([[0.0, 0.0, 0.0], [2.8, 0.0, 0.0], [5.5, 0.0, 0.0]], dtype=np.float64),
        b_factor=np.asarray([0.9, 0.9, 0.9], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="No CA atoms"):
        score_cleft_exposure(model, ser_res_id=1)


def test_pm_04_insertion_codes_preserved_across_parsers_and_scoring() -> None:
    """Verify issue #3: PDB iCode and mmCIF pdbx_PDB_ins_code prevent residue collisions."""
    from proteus_mine.controls import REFERENCE_ACTIVE_SITE_TEMPLATES
    from proteus_mine.geometry import score_catalytic_triad, write_minimal_pdb

    tpl = REFERENCE_ACTIVE_SITE_TEMPLATES["IsPETase_6EQE"]["atoms"]
    pdb = "\n".join(
        [
            "ATOM      1  N   ALA A 184       0.000   0.000   0.000  1.00 90.00           N",
            "ATOM      2  CA  ALA A 184       1.450   0.000   0.000  1.00 90.00           C",
            f"ATOM      3  N   SER A 184A  {tpl['SER_N'][0]:8.3f}{tpl['SER_N'][1]:8.3f}{tpl['SER_N'][2]:8.3f}  1.00 90.00           N",
            f"ATOM      4  CA  SER A 184A  {tpl['SER_CA'][0]:8.3f}{tpl['SER_CA'][1]:8.3f}{tpl['SER_CA'][2]:8.3f}  1.00 90.00           C",
            f"ATOM      5  CB  SER A 184A  {tpl['SER_CB'][0]:8.3f}{tpl['SER_CB'][1]:8.3f}{tpl['SER_CB'][2]:8.3f}  1.00 90.00           C",
            f"ATOM      6  OG  SER A 184A  {tpl['SER_OG'][0]:8.3f}{tpl['SER_OG'][1]:8.3f}{tpl['SER_OG'][2]:8.3f}  1.00 90.00           O",
            f"ATOM      7  NE2 HIS A 200   {tpl['HIS_NE2'][0]:8.3f}{tpl['HIS_NE2'][1]:8.3f}{tpl['HIS_NE2'][2]:8.3f}  1.00 90.00           N",
            f"ATOM      8  ND1 HIS A 200   {tpl['HIS_ND1'][0]:8.3f}{tpl['HIS_ND1'][1]:8.3f}{tpl['HIS_ND1'][2]:8.3f}  1.00 90.00           N",
            f"ATOM      9  OD2 ASP A 220   {tpl['ASP_OD2'][0]:8.3f}{tpl['ASP_OD2'][1]:8.3f}{tpl['ASP_OD2'][2]:8.3f}  1.00 90.00           O",
            f"ATOM     10  N   MET A 221   {tpl['OX1_N'][0]:8.3f}{tpl['OX1_N'][1]:8.3f}{tpl['OX1_N'][2]:8.3f}  1.00 90.00           N",
            f"ATOM     11  N   TYR A 222   {tpl['OX2_N'][0]:8.3f}{tpl['OX2_N'][1]:8.3f}{tpl['OX2_N'][2]:8.3f}  1.00 90.00           N",
        ]
    )
    model_pdb = parse_pdb_string(pdb, model_id="icode_pdb")
    assert list(model_pdb.ins_code) == ["", "", "A", "A", "A", "A", "", "", "", "", ""]
    triad = score_catalytic_triad(model_pdb)
    assert triad.passes is True
    assert triad.ser_res_id == 184

    reparsed = parse_pdb_string(write_minimal_pdb(model_pdb), model_id="icode_rt")
    assert list(reparsed.ins_code) == list(model_pdb.ins_code)

    cif = "\n".join(
        [
            "data_icode_cif",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.B_iso_or_equiv",
            "ATOM CA ALA A 184 . 0.0 0.0 0.0 90.0",
            "ATOM OG SER A 184 A 1.0 0.0 0.0 90.0",
            "ATOM CA SER A 184 A 2.0 0.0 0.0 90.0",
            "ATOM CG PHE A 190 ? 7.0 0.0 0.0 90.0",
            "ATOM CG TRP A 190 A 1.0 7.0 0.0 90.0",
        ]
    )
    model_cif = parse_mmcif_string(cif, model_id="icode_cif")
    assert list(model_cif.ins_code) == ["", "A", "A", "", "A"]
    cleft = score_cleft_exposure(model_cif, ser_res_id=184, ser_ins_code="A")
    assert cleft.aromatic_clamp_count == 2


def test_pm_05_mmcif_missing_bfac_comp_id_and_long_chains() -> None:
    """Verify issue #6: ?/. B-factors default to 0.85, missing comp_id fails cleanly, chain fallback & long IDs work."""
    cif_missing_b = "\n".join(
        [
            "data_missing_b",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.label_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.B_iso_or_equiv",
            "ATOM CA SER AAA A 1 0.0 0.0 0.0 ?",
            "ATOM OG SER AAB B 1 1.0 0.0 0.0 .",
            "ATOM CA ALA ? B 2 2.0 0.0 0.0 80.0",
            "ATOM CA GLY . ? 3 3.0 0.0 0.0 0.70",
        ]
    )
    model = parse_mmcif_string(cif_missing_b, model_id="missing_b")
    assert len(model.coords) == 4
    assert list(model.chain_id) == ["AAA", "AAB", "B", "A"]
    np.testing.assert_allclose(model.b_factor[:2], [0.0085, 0.0085])

    cif_missing_b_only = "\n".join(
        [
            "data_missing_b_only",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.B_iso_or_equiv",
            "ATOM CA SER A 1 0.0 0.0 0.0 ?",
        ]
    )
    model_def_b = parse_mmcif_string(cif_missing_b_only, model_id="def_b")
    assert list(model_def_b.b_factor) == [0.85]

    cif_no_comp = "\n".join(
        [
            "data_no_comp",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "ATOM CA A 1 0.0 0.0 0.0",
        ]
    )
    with pytest.raises(ValueError, match="No standard amino-acid"):
        parse_mmcif_string(cif_no_comp, model_id="no_comp")


def test_pm_06_pdb_parser_trimmed_bfac_blank_atom_and_routing(tmp_path: Path) -> None:
    """Verify issue #7: 61-65 char B-factors, blank atom name skip, and .pdb suffix routing."""
    from proteus_mine.geometry import parse_structure_file

    trimmed_line = "ATOM      1  CA  SER A   1       1.000   2.000   3.000  1.00 92.3"
    assert len(trimmed_line) == 65
    blank_atom = "ATOM      2      SER A   2       4.000   5.000   6.000  1.00 88.00           C"
    pdb_text = "\n".join(
        [
            "REMARK   1 converted from mmCIF _atom_site. loop",
            trimmed_line,
            blank_atom,
        ]
    )
    model = parse_pdb_string(pdb_text, model_id="trimmed")
    assert len(model.coords) == 1
    assert str(model.atom_name[0]) == "CA"
    assert model.b_factor[0] == pytest.approx(0.923, abs=1e-6)

    pdb_path = tmp_path / "converted.pdb"
    pdb_path.write_text(pdb_text, encoding="utf-8")
    routed = parse_structure_file(pdb_path)
    assert len(routed.coords) == 1
    assert routed.b_factor[0] == pytest.approx(0.923, abs=1e-6)

