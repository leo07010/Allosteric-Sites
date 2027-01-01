"""Unit tests for resolution-native local frames and checkpoint resolution (`multires_gnn.py`)."""

from __future__ import annotations

import numpy as np

from .multires_gnn import (
    AA3_TO_IDX,
    compute_ca_only_local_vectors,
    resolve_ai3_checkpoint_path,
)


def test_compute_ca_only_local_vectors_so3_equivariant() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 4.0, 12)
    ca = np.stack([3.8 * t, 2.0 * np.sin(t), 2.0 * np.cos(t)], axis=1)
    chains = ["A"] * 6 + ["B"] * 6
    v_bis, v_prev, v_next, v_tan = compute_ca_only_local_vectors(ca, chains=chains)
    assert v_bis.shape == (12, 3)
    assert np.allclose(v_next[5], 0.0)
    assert np.allclose(v_prev[6], 0.0)

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    ca_rot = ca @ q.T + np.array([15.0, -7.0, 4.2])
    v_bis_r, v_prev_r, v_next_r, v_tan_r = compute_ca_only_local_vectors(ca_rot, chains=chains)
    assert np.allclose(v_bis @ q.T, v_bis_r, atol=1e-12)
    assert np.allclose(v_prev @ q.T, v_prev_r, atol=1e-12)
    assert np.allclose(v_next @ q.T, v_next_r, atol=1e-12)
    assert np.allclose(v_tan @ q.T, v_tan_r, atol=1e-12)


def test_checkpoint_resolution_and_aa_vocab() -> None:
    assert len(AA3_TO_IDX) == 20
    ckpt = resolve_ai3_checkpoint_path()
    assert ckpt.name == "ai3_multires_strict_l0.pt"
