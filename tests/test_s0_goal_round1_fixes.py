"""Regression tests for Round 1 S0/P0 audit fixes in proteusMine."""
from __future__ import annotations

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
