"""Unit tests for the unsupervised AI-1 MPNN Meta-QW schedule controller (`meta_qw.py`)."""

from __future__ import annotations

import numpy as np

from .meta_qw import (
    build_spin_graph_features_np,
    default_linear_schedule_np,
    predict_ai1_meta_schedule,
    resolve_ai1_checkpoint_path,
)


def test_spin_graph_features_and_schedule_deterministic() -> None:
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

    g_pred, b_pred = predict_ai1_meta_schedule(e_all, k_bits, p_steps=8)
    assert g_pred.shape == (8,) and b_pred.shape == (8,)
    assert np.all(np.isfinite(g_pred)) and np.all(np.isfinite(b_pred))
    assert resolve_ai1_checkpoint_path().name == "ai1_meta_qw.pt"
