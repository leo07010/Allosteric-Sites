"""Unit tests for submissions/sheaf_quantum_allostery/elastic_backbone.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import eigh

from evalpipe.models import ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .constants import DREIDING_K_BB, DREIDING_K_THETA_EFF
from .elastic_backbone import (
    ElasticModalDecomposition,
    backbone_hop_distances,
    build_analytic_rigid_basis,
    build_canonical_backbone_mask,
    build_h_aniso_from_coords,
    build_h_aniso_protein,
    compute_hingelog_scores,
    compute_k13_half_angle,
    compute_spectral_band_weights,
    decompose_elastic_modes,
    project_zero_force_zero_torque_multipole,
)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q_mat, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    q_mat = q_mat * signs[None, :]
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    return q_mat


def test_k13_half_angle_limits_and_bounds() -> None:
    k_pi, clamped_pi = compute_k13_half_angle(3.8, 3.8, -1.0)
    assert clamped_pi is True
    assert 0.0 < k_pi < DREIDING_K_BB

    k_zero_eq, _ = compute_k13_half_angle(3.8, 3.8, math.cos(math.radians(0.1)))
    k_exact_lim = DREIDING_K_THETA_EFF / (3.8 * 3.8)
    assert abs(k_zero_eq - k_exact_lim) / k_exact_lim < 1e-5

    k_zero_neq, clamped_neq = compute_k13_half_angle(3.8, 4.2, math.cos(math.radians(0.1)))
    assert clamped_neq is True
    assert math.isfinite(k_zero_neq) and k_zero_neq > 0.0


def test_canonical_backbone_hop_permutation_invariance() -> None:
    rng = np.random.default_rng(101)
    n = 14
    ca = np.column_stack([3.8 * np.arange(n), np.sin(np.arange(n)), np.cos(np.arange(n))])
    keys = [("A", i + 1, "", f"A:{i + 1}") for i in range(n)]
    chains = ["A"] * n

    bb1 = build_canonical_backbone_mask(ca, keys)
    dbb1 = backbone_hop_distances(n, bb1, chains)

    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    bb2 = build_canonical_backbone_mask(ca[perm], [keys[i] for i in perm])
    dbb2 = backbone_hop_distances(n, bb2, [chains[i] for i in perm])

    assert np.array_equal(bb1, bb2[np.ix_(inv_perm, inv_perm)])
    assert np.allclose(dbb1, dbb2[np.ix_(inv_perm, inv_perm)], atol=0.0)


def test_multicomponent_rigid_basis_and_multipole_guard() -> None:
    # Single atom -> 3 rigid modes
    u0_1 = build_analytic_rigid_basis(np.array([[1.0, 2.0, 3.0]]), np.array([0]))
    assert u0_1.shape == (3, 3)

    # Collinear 3 atoms -> 5 rigid modes
    pts_col = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0]])
    u0_col = build_analytic_rigid_basis(pts_col, np.array([0, 0, 0]))
    assert u0_col.shape == (9, 5)

    # Disconnected non-coplanar dimer (2 tetrahedra -> 12 rigid modes)
    tet = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.464, 0.0], [2.0, 1.155, 3.266]])
    pts_dim = np.vstack([tet, tet + np.array([30.0, 0.0, 0.0])])
    eu = np.array([0, 1, 2, 3, 0, 1, 4, 5, 6, 7, 4, 5])
    ev = np.array([1, 2, 3, 0, 2, 3, 5, 6, 7, 4, 6, 7])
    sys_dim = build_h_aniso_from_coords(pts_dim, eu, ev, np.full(12, 10.0))
    u0_dim = build_analytic_rigid_basis(pts_dim, sys_dim.comp_labels)
    assert sys_dim.n_components == 2
    assert u0_dim.shape == (24, 12)
    resid = float(np.linalg.norm(sys_dim.H_aniso @ u0_dim) / np.linalg.norm(sys_dim.H_aniso))
    assert resid <= 1e-13

    # Multipole zero-force / zero-torque + |L| < 2 guard
    b_sing, info_sing = project_zero_force_zero_torque_multipole(tet, [0])
    assert info_sing["internal_dof"] == 0.0
    assert float(np.linalg.norm(b_sing)) == 0.0

    b_tri, info_tri = project_zero_force_zero_torque_multipole(tet, [0, 1, 2])
    assert info_tri["internal_dof"] == 3.0
    assert info_tri["net_force_norm"] <= 1e-13
    assert info_tri["torque_local_norm"] <= 1e-13
    assert info_tri["torque_global_norm"] <= 1e-13
    assert abs(float(np.linalg.norm(b_tri)) - 1.0) <= 1e-13


def test_h_aniso_r1_r2_r3_consistency_and_disulfide() -> None:
    s_r1, g_r1, _ = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R1)
    s_r3, g_r3, _ = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R3)

    sys_r1 = build_h_aniso_protein(s_r1, g_r1)
    sys_r3 = build_h_aniso_protein(s_r3, g_r3)
    assert sys_r1.diagnostics["k13_all_med"] == pytest.approx(sys_r3.diagnostics["k13_all_med"], abs=1e-12)
    assert sys_r3.diagnostics["n_hb_total"] == 0
    assert sys_r3.diagnostics["n_ss_bridges"] == 0
    assert sys_r1.diagnostics["max_cb_mod_factor"] <= 1.5 + 1e-12

    ev_r1 = eigh(sys_r1.H_aniso, eigvals_only=True)
    assert float(ev_r1[0]) >= -1e-10
    assert int(np.sum(ev_r1 <= 1e-10 * ev_r1[-1])) == 6

    # Inject a covalent CYS SG-SG disulfide bridge (2.05 A) at R1 and confirm detection
    s_ss = s_r1
    s_ss.residues[0] = s_ss.residues[0].model_copy(update={"comp": "CYS"})
    s_ss.residues[8] = s_ss.residues[8].model_copy(update={"comp": "CYS"})
    s_ss.heavy_atoms_by_idx[0].append(("SG", "S", np.array([10.0, 0.0, 0.0], dtype=np.float64)))
    s_ss.heavy_atoms_by_idx[8].append(("SG", "S", np.array([12.05, 0.0, 0.0], dtype=np.float64)))
    sys_ss = build_h_aniso_protein(s_ss, g_r1)
    assert sys_ss.diagnostics["n_ss_bridges"] == 1


def test_hinge_global_threshold_free_and_se3_invariant() -> None:
    rng = np.random.default_rng(202)
    angles = np.arange(8) * (2.0 * math.pi / 8.0)
    r_ring = 7.0
    low = np.column_stack([r_ring * np.cos(angles), r_ring * np.sin(angles), np.full(8, -2.5)])
    high = np.column_stack(
        [r_ring * np.cos(angles + math.pi / 8.0), r_ring * np.sin(angles + math.pi / 8.0), np.full(8, 2.5)]
    )
    coords = np.vstack([low, high])
    keys = [("A", k + 1, "", f"A:{k + 1}") for k in range(8)] + [("B", k + 1, "", f"B:{k + 1}") for k in range(8)]
    chains = ["A"] * 8 + ["B"] * 8
    bb = build_canonical_backbone_mask(coords, keys)
    d_bb = backbone_hop_distances(16, bb, chains)

    eu, ev, ek = [], [], []
    for i in range(16):
        for j in range(i + 1, 16):
            r = float(np.linalg.norm(coords[j] - coords[i]))
            if r <= 12.0:
                eu.append(i)
                ev.append(j)
                ek.append(10.0 / max(r, 3.0))
    sys_ring = build_h_aniso_from_coords(coords, np.array(eu), np.array(ev), np.array(ek), d_bb=d_bb)

    h_base = compute_hingelog_scores(coords, sys_ring, compute_logdet=True)
    h_hi = compute_hingelog_scores(coords, sys_ring, degen_rel_tol=1e-2, compute_logdet=True)
    h_lo = compute_hingelog_scores(coords, sys_ring, degen_rel_tol=1e-12, compute_logdet=True)
    assert float(np.max(np.abs(h_hi["global_log"] - h_lo["global_log"]))) == 0.0

    # SE(3) x S_N invariance
    R_mat = _random_so3(rng)
    shift = rng.uniform(-50.0, 50.0, size=(1, 3))
    perm = rng.permutation(16)
    inv_perm = np.argsort(perm)
    coords_t = (coords @ R_mat.T + shift)[perm]
    sys_t = build_h_aniso_from_coords(
        coords_t,
        np.array([inv_perm[u] for u in eu]),
        np.array([inv_perm[v] for v in ev]),
        np.array(ek),
        d_bb=d_bb[np.ix_(perm, perm)],
    )
    h_t = compute_hingelog_scores(coords_t, sys_t, compute_logdet=True)
    assert float(np.max(np.abs(h_base["global_log"] - h_t["global_log"][inv_perm]))) <= 1e-10
    assert float(np.max(np.abs(h_base["repaired_logdet"] - h_t["repaired_logdet"][inv_perm]))) <= 1e-10


def test_sparse_shift_invert_decomposition_matches_dense_and_is_se3_invariant() -> None:
    rng = np.random.default_rng(303)
    n = 48
    t = np.linspace(0.0, 4.0 * math.pi, n)
    coords = np.column_stack([6.0 * np.cos(t), 6.0 * np.sin(t), np.linspace(-12.0, 12.0, n)])
    keys = [("A", i + 1, "", f"A:{i + 1}") for i in range(n)]
    bb = build_canonical_backbone_mask(coords, keys)
    d_bb = backbone_hop_distances(n, bb, ["A"] * n)

    eu, ev, ek = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            r = float(np.linalg.norm(coords[j] - coords[i]))
            if r <= 12.0:
                eu.append(i)
                ev.append(j)
                ek.append(DREIDING_K_BB if bb[i, j] else 12.0 / (max(r, 4.0) ** 2))
    sys_obj = build_h_aniso_from_coords(coords, np.array(eu), np.array(ev), np.array(ek), d_bb=d_bb)

    dec_dense = decompose_elastic_modes(sys_obj, coords, dense_max_n=100)
    dec_sparse = decompose_elastic_modes(sys_obj, coords, dense_max_n=10, sparse_k_modes=30)

    assert dec_dense.is_exact_full is True
    assert dec_sparse.is_exact_full is False
    assert dec_sparse.n_zero == dec_dense.n_zero == 6
    assert float(np.linalg.norm(dec_sparse.U_0.T @ dec_sparse.U_nz)) <= 1e-12
    assert float(np.max(np.abs(dec_sparse.ev_nz[:25] - dec_dense.ev_nz[:25]))) <= 1e-8

    # Check SE(3) invariance of sparse shift-invert path
    R_mat = _random_so3(rng)
    coords_rot = coords @ R_mat.T + np.array([15.0, -7.0, 3.0])
    sys_rot = build_h_aniso_from_coords(coords_rot, np.array(eu), np.array(ev), np.array(ek), d_bb=d_bb)
    dec_rot = decompose_elastic_modes(sys_rot, coords_rot, dense_max_n=10, sparse_k_modes=30)
    assert float(np.max(np.abs(dec_sparse.ev_nz[:25] - dec_rot.ev_nz[:25]))) <= 1e-8


def test_spectral_band_weights_and_odg_multiplet_invariance() -> None:
    ev_probe = np.geomspace(1e-3, 100.0, 50)
    w_bands = compute_spectral_band_weights(ev_probe, n_bands=4)
    assert w_bands.shape == (4, 50)
    assert np.all(w_bands >= 0.0)
    assert float(np.max(np.abs(np.sum(w_bands, axis=0) - 1.0))) <= 1e-14

    # Single-mode and degenerate-spectrum partition of unity
    w_one = compute_spectral_band_weights(np.array([2.5]), n_bands=4)
    assert float(np.sum(w_one[:, 0])) == pytest.approx(1.0, abs=1e-14)
    w_flat = compute_spectral_band_weights(np.full(6, 4.0), n_bands=4)
    assert float(np.max(np.abs(np.sum(w_flat, axis=0) - 1.0))) <= 1e-14

    # Exact O(d_g) multiplet-basis rotation invariance on C_4 symmetric double ring
    angles = np.arange(4) * (2.0 * math.pi / 4.0)
    r_ring = 6.5
    low = np.column_stack([r_ring * np.cos(angles), r_ring * np.sin(angles), np.full(4, -2.5)])
    high = np.column_stack(
        [r_ring * np.cos(angles + math.pi / 4.0), r_ring * np.sin(angles + math.pi / 4.0), np.full(4, 2.5)]
    )
    coords = np.vstack([low, high])
    eu, ev, ek = [], [], []
    for i in range(8):
        for j in range(i + 1, 8):
            r = float(np.linalg.norm(coords[j] - coords[i]))
            if r <= 12.0:
                eu.append(i)
                ev.append(j)
                ek.append(12.0 / max(r, 3.0))
    sys_c4 = build_h_aniso_from_coords(coords, np.array(eu), np.array(ev), np.array(ek))
    dec = decompose_elastic_modes(sys_c4, coords)

    # Rotate every degenerate eigenspace by an arbitrary orthogonal matrix
    rng = np.random.default_rng(909)
    U_rot = dec.U_nz.copy()
    ev_nz = dec.ev_nz
    idx = 0
    n_deg_blocks = 0
    while idx < ev_nz.size:
        end = idx + 1
        while end < ev_nz.size and abs(ev_nz[end] - ev_nz[idx]) <= 1e-10 * max(abs(ev_nz[idx]), 1.0):
            end += 1
        dg = end - idx
        if dg > 1:
            n_deg_blocks += 1
            q_orth, _ = np.linalg.qr(rng.normal(size=(dg, dg)))
            U_rot[:, idx:end] = U_rot[:, idx:end] @ q_orth
        idx = end
    assert n_deg_blocks >= 1

    dec_rot = ElasticModalDecomposition(
        n_residues=dec.n_residues,
        n_zero=dec.n_zero,
        lam_max=dec.lam_max,
        U_0=dec.U_0,
        ev_nz=dec.ev_nz,
        omega_nz=dec.omega_nz,
        U_nz=U_rot,
        is_exact_full=dec.is_exact_full,
    )
    h_orig = compute_hingelog_scores(coords, sys_c4, dec, compute_logdet=False)
    h_rot = compute_hingelog_scores(coords, sys_c4, dec_rot, compute_logdet=False)
    assert float(np.max(np.abs(h_orig["global_log"] - h_rot["global_log"]))) <= 1e-12
    assert h_orig["n_bands"] == 1
    assert float(np.mean(h_orig["global_log"] > 0.0)) == 1.0
