"""Unit tests for submissions/sheaf_quantum_allostery/constants.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from .constants import (
    BURIAL_ASYM_CORE_PERCENTILE,
    CAV_MASS_R_A,
    CAV_WALL_R_MAX_A,
    CAV_WALL_R_MIN_A,
    CB_MOD_MAX,
    CB_MOD_MIN,
    DREIDING_K_BB,
    HB_CROSS_BETA_BOOST,
    HB_K0,
    HB_R0,
    HINGE_N_BANDS,
    MJ96_E_MATRIX,
    MJ96_MODULATION_MATRIX,
    POCKET_WALL_SHELL_A,
    PSL_Q_MAX,
    PSL_Q_MIN,
    Q1_GAMMA_FLOOR_FACTOR,
    Q1_TAU_CORE,
    RSASA_EXPOSED_MIN,
    RSASA_WALL_ANCHOR_MIN,
    SS_K_COV,
    THETA_MIN_DEG,
    WIMLEY_WHITE_WOCT_KCAL,
    compute_positive_ww_stalk,
    normalize_aa3,
)


def test_calibrated_physical_constants() -> None:
    assert math.isclose(DREIDING_K_BB, 262.50)
    assert math.isclose(HB_K0, 2.0)
    assert math.isclose(HB_R0, 2.95)
    assert math.isclose(HB_CROSS_BETA_BOOST, 1.5)
    assert math.isclose(THETA_MIN_DEG, 15.0)
    assert math.isclose(SS_K_COV, 10.0)
    assert math.isclose(CB_MOD_MIN, 0.75)
    assert math.isclose(CB_MOD_MAX, 1.5)
    assert math.isclose(Q1_TAU_CORE, 0.10)
    assert math.isclose(Q1_GAMMA_FLOOR_FACTOR, 1e-4)
    assert math.isclose(PSL_Q_MIN, 0.25)
    assert math.isclose(PSL_Q_MAX, 2.00)
    assert HINGE_N_BANDS == 4
    assert math.isclose(CAV_MASS_R_A, 12.0)
    assert math.isclose(CAV_WALL_R_MIN_A, 6.0)
    assert math.isclose(CAV_WALL_R_MAX_A, 14.0)
    assert math.isclose(POCKET_WALL_SHELL_A, 6.0)
    assert math.isclose(RSASA_EXPOSED_MIN, 0.01)
    assert math.isclose(RSASA_WALL_ANCHOR_MIN, 0.05)
    assert math.isclose(BURIAL_ASYM_CORE_PERCENTILE, 25.0)


def test_positive_ww_stalk_bounds_and_ordering() -> None:
    aa_all = sorted(WIMLEY_WHITE_WOCT_KCAL.keys())
    q = compute_positive_ww_stalk(aa_all)
    assert np.all(np.isfinite(q))
    assert float(np.min(q)) == pytest.approx(PSL_Q_MIN, abs=1e-12)
    assert float(np.max(q)) == pytest.approx(PSL_Q_MAX, abs=1e-12)

    q_probe = compute_positive_ww_stalk(["TRP", "PHE", "LEU", "GLY", "ASP"])
    assert q_probe[0] > q_probe[1] > q_probe[2] > q_probe[3] > q_probe[4] > 0.0

    # PTM fallback and unknown residue fallback
    assert normalize_aa3("mse") == "MET"
    assert normalize_aa3("SEP") == "SER"
    q_ptm = compute_positive_ww_stalk(["MSE", "MET", "UNK"])
    assert q_ptm[0] == pytest.approx(q_ptm[1], abs=1e-15)
    assert PSL_Q_MIN < q_ptm[2] < PSL_Q_MAX

    with pytest.raises(ValueError):
        compute_positive_ww_stalk(["ALA"], q_min=0.0, q_max=1.0)


def test_mj96_matrices_symmetry_and_mean_normalization() -> None:
    assert MJ96_E_MATRIX.shape == (20, 20)
    assert MJ96_MODULATION_MATRIX.shape == (20, 20)
    assert np.allclose(MJ96_E_MATRIX, MJ96_E_MATRIX.T, atol=1e-15)
    assert np.allclose(MJ96_MODULATION_MATRIX, MJ96_MODULATION_MATRIX.T, atol=1e-15)
    iu, ju = np.triu_indices(20)
    assert math.isclose(float(np.mean(MJ96_MODULATION_MATRIX[iu, ju])), 1.0, rel_tol=1e-12)
    assert np.all(MJ96_MODULATION_MATRIX > 0.0)
