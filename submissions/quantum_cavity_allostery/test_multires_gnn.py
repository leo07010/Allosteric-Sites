"""Unit tests for resolution-native local frames, GVP-GNN equivariance, and checkpoint resolution (`multires_gnn.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from .multires_gnn import (
    AA3_TO_IDX,
    GVPAlloMultiResNet,
    compute_ca_only_local_vectors,
    extract_multires_blind_features,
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


def test_gvp_gnn_forward_se3_invariance_and_modified_aa() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(11)
    rng = np.random.default_rng(13)
    n = 14
    t = np.linspace(0.0, 5.0, n)
    ca = np.stack([3.8 * t, 2.5 * np.sin(t), 2.5 * np.cos(t)], axis=1)
    cb = ca + np.array([0.0, 0.9, 1.2])
    chains = ["A"] * n
    res_names = ["MSE", "PTR", "SEP", "TPO", "ALA", "TRP", "TYR"] * 2

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    shift = np.array([-12.5, 8.3, 4.1])
    ca_r = ca @ q.T + shift
    cb_r = cb @ q.T + shift

    model = GVPAlloMultiResNet().to(dtype=torch.float64).eval()
    with torch.no_grad():
        for use_cb in (True, False):
            f1 = extract_multires_blind_features(
                ca, res_names, chains=chains, cb_coords=cb if use_cb else None, dtype=torch.float64
            )
            f2 = extract_multires_blind_features(
                ca_r, res_names, chains=chains, cb_coords=cb_r if use_cb else None, dtype=torch.float64
            )
            out1 = model(f1)
            out2 = model(f2)
            assert out1.shape == (n,)
            assert torch.all(torch.isfinite(out1))
            assert float(torch.max(torch.abs(out1 - out2))) <= 1e-11
