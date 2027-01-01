"""Unit tests for the unsupervised AI-1 MPNN Meta-QW schedule controller (`meta_qw.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from .meta_qw import (
    MPNNMetaQWController,
    analytical_linear_schedule_np,
    build_spin_graph_features_np,
    default_linear_schedule_np,
    predict_ai1_meta_schedule,
    predict_ai1_meta_schedule_with_status,
    resolve_ai1_checkpoint_path,
)


def test_spin_graph_features_and_schedule_deterministic(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    k_bits = 4
    rng = np.random.default_rng(12)
    e_all = rng.normal(size=1 << k_bits)
    x1, e1, u1 = build_spin_graph_features_np(e_all, k_bits)
    x2, e2, u2 = build_spin_graph_features_np(e_all, k_bits)
    assert x1.shape == (k_bits, 4)
    assert e1.shape == (k_bits, k_bits, 3)
    assert u1.shape == (3,)
    assert np.allclose(x1, x2)
    assert np.allclose(e1, e2)
    assert np.allclose(u1, u2)

    g_def, b_def = default_linear_schedule_np(8)
    assert g_def.shape == (8,) and b_def.shape == (8,)
    assert np.all(g_def > 0.0) and np.all(b_def > 0.0)

    monkeypatch.setenv("QCA_AI1_CHECKPOINT", str(tmp_path / "missing_ai1.pt"))
    with pytest.warns(UserWarning, match="analytical linear ramp"):
        g_pred, b_pred, loaded = predict_ai1_meta_schedule_with_status(e_all, k_bits, p_steps=8)
    assert loaded is False
    g_ana, b_ana = analytical_linear_schedule_np(8)
    assert np.allclose(g_pred, g_ana)
    assert np.allclose(b_pred, b_ana)

    with pytest.warns(UserWarning):
        g_compat, b_compat = predict_ai1_meta_schedule(e_all, k_bits, p_steps=8)
    assert np.allclose(g_compat, g_ana) and np.allclose(b_compat, b_ana)
    assert resolve_ai1_checkpoint_path().name == "missing_ai1.pt"


def test_mpnn_controller_forward_and_permutation_invariance() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    k_bits = 6
    rng = np.random.default_rng(42)
    e_all = rng.normal(size=1 << k_bits)
    x_np, e_np, u_np = build_spin_graph_features_np(e_all, k_bits)

    model = MPNNMetaQWController().to(dtype=torch.float64).eval()
    with torch.no_grad():
        g1, b1 = model(
            torch.tensor(x_np, dtype=torch.float64),
            torch.tensor(e_np, dtype=torch.float64),
            torch.tensor(u_np, dtype=torch.float64),
            p_steps=8,
        )
        perm = np.array([3, 0, 5, 1, 4, 2], dtype=np.int64)
        g2, b2 = model(
            torch.tensor(x_np[perm], dtype=torch.float64),
            torch.tensor(e_np[np.ix_(perm, perm)], dtype=torch.float64),
            torch.tensor(u_np, dtype=torch.float64),
            p_steps=8,
        )
    assert g1.shape == (8,) and b1.shape == (8,)
    assert torch.all(g1 > 0.0) and torch.all(b1 > 0.0)
    assert float(torch.max(torch.abs(g1 - g2))) <= 1e-12
    assert float(torch.max(torch.abs(b1 - b2))) <= 1e-12
