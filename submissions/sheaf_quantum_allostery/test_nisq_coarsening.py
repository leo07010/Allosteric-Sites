"""Structure-free unit tests for Track III 5A_NISQ coarsening, RTB reference, and chiral phases."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from evalpipe.connectivity import compare_connectivity_matrices
from evalpipe.testing import build_synthetic_test_structure

from .nisq_coarsening import (
    build_6dof_rtb_projector,
    build_anm_hessian_3d,
    build_chiral_edge_phases,
    build_global_rigid_modes,
    coarsen_structure_to_nisq,
    coarsen_to_nisq_graph,
    compare_rtb_vs_3dof_mantel,
    se3_invariant_ward_blocks,
)


def _build_synthetic_hinged_protein(seed: int = 42) -> np.ndarray:
    """Build a 3D 2-lobe hinged elastic protein (N=48) with pronounced bending modes."""
    rng = np.random.default_rng(seed)
    coords: list[list[float]] = []
    for k in range(21):
        theta = 2.0 * math.pi * k / 7.0
        z = -4.5 + 4.5 * (k // 7)
        r = 3.8 + 0.4 * ((k % 3) - 1)
        coords.append(
            [
                -9.0 + r * math.cos(theta) + 0.25 * float(rng.standard_normal()),
                r * math.sin(theta) + 0.25 * float(rng.standard_normal()),
                z + 0.25 * float(rng.standard_normal()),
            ]
        )
    for k in range(6):
        x = -3.8 + 1.52 * k
        y = 0.8 * math.sin(k * 0.9)
        z = 0.7 * math.cos(k * 0.9)
        coords.append([x, y, z])
    for k in range(21):
        theta = 2.0 * math.pi * k / 7.0 + 0.4
        z = -4.5 + 4.5 * (k // 7)
        r = 3.8 + 0.4 * ((k % 3) - 1)
        coords.append(
            [
                9.0 + r * math.cos(theta) + 0.25 * float(rng.standard_normal()),
                r * math.sin(theta) + 0.25 * float(rng.standard_normal()),
                z + 0.25 * float(rng.standard_normal()),
            ]
        )
    return np.asarray(coords, dtype=np.float64)


def test_stage_b_multi_k_degree_bounded_cycles_and_mantel() -> None:
    """Verify K in {8, 12, 16} coarsening preserves Delta_c <= 4, beta_1 >= 6, and Axis-5 Mantel >= 0.75."""
    coords = _build_synthetic_hinged_protein(42)
    sids = np.arange(coords.shape[0], dtype=np.int64)
    from scipy.spatial.distance import pdist, squareform

    dmat = squareform(pdist(coords))

    for k in (8, 12, 16):
        coarse = coarsen_to_nisq_graph(coords, k_blocks=k, delta_max=4, seq_ids=sids)
        assert coarse.k_blocks == k
        assert coarse.n_comp_coarse == 1
        assert coarse.max_deg_sp <= 4
        assert coarse.beta1_sp >= 6
        assert coarse.row_sum_nullspace_err <= 1e-12
        assert abs(coarse.leverage_sum - float(k - 1)) <= 1e-9

        a5 = compare_connectivity_matrices(coarse.g_fine, coarse.c_sp_lift, ca_dmat=dmat)
        assert bool(a5["coarsening_fidelity_passed"])
        assert float(a5["mantel_spearman_rho"]) >= 0.75


def test_external_h_aniso_parity() -> None:
    """Verify passing an explicit H_aniso matrix reproduces the self-contained Stage A/B graph."""
    coords = _build_synthetic_hinged_protein(7)
    sids = np.arange(coords.shape[0], dtype=np.int64)
    h_3d, w_fine = build_anm_hessian_3d(coords, cutoff=12.0, seq_ids=sids)
    c_auto = coarsen_to_nisq_graph(coords, k_blocks=8, seq_ids=sids)
    c_ext = coarsen_to_nisq_graph(coords, k_blocks=8, h_aniso=h_3d, w_fine=w_fine, seq_ids=sids)
    assert float(np.max(np.abs(c_auto.l_sp_norm - c_ext.l_sp_norm))) <= 1e-12
    assert float(np.max(np.abs(c_auto.phases - c_ext.phases))) <= 1e-12
    assert c_auto.block_assignments == c_ext.block_assignments


def test_disconnected_two_chain_dimer_guard() -> None:
    """Verify disconnected 2-chain dimer (n_comp=2) preserves leverage_sum == K-2 and finite distortion."""
    c1 = _build_synthetic_hinged_protein(42)[:24]
    c2 = _build_synthetic_hinged_protein(99)[:24] + np.array([60.0, 0.0, 0.0])
    coords = np.vstack([c1, c2])
    chains = np.array(["A"] * 24 + ["B"] * 24, dtype=object)
    sids = np.concatenate([np.arange(24), np.arange(24)])

    coarse = coarsen_to_nisq_graph(coords, k_blocks=8, delta_max=4, chains=chains, seq_ids=sids)
    assert coarse.n_comp_coarse == 2
    assert abs(coarse.leverage_sum - 6.0) <= 1e-9
    assert math.isfinite(coarse.spectral_cond_sp)
    assert coarse.spectral_cond_sp < 1e4
    assert coarse.max_deg_sp <= 4
    assert coarse.beta1_sp >= 1


def test_se3_permutation_invariance_and_mirror_chirality() -> None:
    """Verify SE(3)+permutation invariance (<= 1e-6) and mirror-odd chiral phase sign flip."""
    coords = _build_synthetic_hinged_protein(42)
    n = coords.shape[0]
    sids = np.arange(n, dtype=np.int64)
    keys = [f"A:{i + 1}" for i in range(n)]
    coarse_orig = coarsen_to_nisq_graph(coords, k_blocks=8, seq_ids=sids, residue_keys=keys)

    # Proper SO(3) rotation + translation + random residue permutation.
    rng = np.random.default_rng(123)
    q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_rot) < 0:
        q_rot[:, 0] *= -1.0
    t_vec = np.array([17.3, -24.1, 8.9])
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    coords_xf = coords[perm] @ q_rot.T + t_vec[None, :]
    sids_xf = sids[perm]
    keys_xf = [keys[int(i)] for i in perm]
    coarse_xf = coarsen_to_nisq_graph(coords_xf, k_blocks=8, seq_ids=sids_xf, residue_keys=keys_xf)

    assert float(np.max(np.abs(coarse_orig.l_sp_norm - coarse_xf.l_sp_norm))) <= 1e-9
    assert float(np.max(np.abs(coarse_orig.phases - coarse_xf.phases))) <= 1e-9
    blocks_xf_unperm = [coarse_xf.block_assignments[int(inv_perm[i])] for i in range(n)]
    assert blocks_xf_unperm == coarse_orig.block_assignments

    # Improper mirror reflection (det = -1) flips chiral phases exactly while keeping L_sp_norm invariant.
    coords_mirror = coords.copy()
    coords_mirror[:, 0] *= -1.0
    coarse_mirror = coarsen_to_nisq_graph(coords_mirror, k_blocks=8, seq_ids=sids, residue_keys=keys)
    assert float(np.max(np.abs(coarse_orig.l_sp_norm - coarse_mirror.l_sp_norm))) <= 1e-9
    assert float(np.max(np.abs(coarse_orig.phases + coarse_mirror.phases))) <= 1e-9

    # Chiral phases must break time-reversal symmetry on the cycle-augmented K=8 graph.
    h_chiral = np.diag(coarse_orig.onsite.astype(np.complex128))
    for u, v, j_val, phi_val in coarse_orig.edges_with_phases:
        h_chiral[u, v] = j_val * np.exp(1j * phi_val)
        h_chiral[v, u] = j_val * np.exp(-1j * phi_val)
    p_mat = np.abs(expm(-1j * h_chiral * 1.5)) ** 2
    max_asym = float(np.max(np.abs(p_mat - p_mat.T)))
    assert max_asym > 1e-3, f"Expected non-trivial chiral CTQW asymmetry, got {max_asym:.3e}"


def test_rtb_6dof_vs_3dof_shear_locking_and_degenerate_blocks() -> None:
    """Verify 6-DOF RTB exact block DOFs [3, 5, 6, 6] and Axis-5 Mantel superiority over 3-DOF."""
    edge_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [2.0, 5.0, 0.0],
            [1.0, 7.0, 0.0],
            [5.0, 5.0, 0.0],
            [7.0, 5.0, 0.0],
            [5.0, 7.0, 0.0],
            [5.0, 5.0, 2.0],
        ],
        dtype=np.float64,
    )
    edge_blocks = [[0], [1, 2, 3], [4, 5, 6], [7, 8, 9, 10]]
    p_rtb, dofs = build_6dof_rtb_projector(edge_coords, edge_blocks)
    assert dofs == [3, 5, 6, 6]
    assert float(np.max(np.abs(p_rtb.T @ p_rtb - np.eye(p_rtb.shape[1])))) <= 1e-13
    q6 = build_global_rigid_modes(edge_coords)
    assert float(np.linalg.norm(q6 - p_rtb @ (p_rtb.T @ q6), ord="fro")) <= 1e-13

    coords = _build_synthetic_hinged_protein(42)
    cmp = compare_rtb_vs_3dof_mantel(coords, k_blocks=8, seq_ids=np.arange(coords.shape[0]))
    assert cmp["rtb_n_zero_modes"] == 6
    assert cmp["trans_n_zero_modes"] == 3
    assert cmp["axis5_rtb_passed"] is True
    assert cmp["axis5_mantel_rtb"] >= 0.90
    assert cmp["axis5_mantel_rtb"] > cmp["axis5_mantel_trans_drop3"] + 0.30


def test_coarsen_structure_wrapper_and_ward_clamping() -> None:
    """Verify coarsen_structure_to_nisq handles CleanedStructure and clamps K > N gracefully."""
    structure, _graph, _ortho = build_synthetic_test_structure(n_residues=8)
    coarse, order, inv_order = coarsen_structure_to_nisq(structure, k_blocks=16)
    assert coarse.k_blocks == 8
    assert order.shape == (8,)
    assert inv_order.shape == (8,)
    assert len(coarse.block_unit_keys) == 8
    assert len(set(coarse.block_unit_keys)) == 8

    # Verify build_chiral_edge_phases returns antisymmetric matrix on Ward blocks.
    blocks = se3_invariant_ward_blocks(structure.ca_coords, 4)
    w_dummy = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    phases = build_chiral_edge_phases(structure.ca_coords, blocks, w_dummy)
    assert float(np.max(np.abs(phases + phases.T))) <= 1e-15


def test_symmetric_ideal_helix_and_c2_homodimer_se3_exact_partition() -> None:
    """Regression test: exact symmetric ideal helix (N=80) and C2 homodimer keep exact SE(3) x S_N partition."""
    # 1. Ideal 3D helix with exact end-to-end distance-spectrum symmetry (i <-> N-1-i).
    n_helix = 80
    theta = np.arange(n_helix, dtype=np.float64) * (2.0 * math.pi / 3.6)
    coords_h = np.column_stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * np.arange(n_helix, dtype=np.float64)])
    keys_h = [f"A:{i + 1:03d}" for i in range(n_helix)]
    sids_h = np.arange(1, n_helix + 1, dtype=np.int64)
    base_h = coarsen_to_nisq_graph(coords_h, k_blocks=16, seq_ids=sids_h, residue_keys=keys_h)

    rng = np.random.default_rng(2026)
    for _ in range(3):
        q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q_rot) < 0:
            q_rot[:, 0] *= -1.0
        shift = rng.uniform(-50.0, 50.0, size=3)
        perm = rng.permutation(n_helix)
        inv_perm = np.empty(n_helix, dtype=np.int64)
        inv_perm[perm] = np.arange(n_helix, dtype=np.int64)

        xf_h = coarsen_to_nisq_graph(
            coords_h[perm] @ q_rot.T + shift[None, :],
            k_blocks=16,
            seq_ids=sids_h[perm],
            residue_keys=[keys_h[int(i)] for i in perm],
        )
        unperm_assign = [xf_h.block_assignments[int(inv_perm[i])] for i in range(n_helix)]
        assert unperm_assign == base_h.block_assignments
        assert float(np.max(np.abs(xf_h.l_sp_norm - base_h.l_sp_norm))) <= 1e-9
        assert float(np.max(np.abs(xf_h.phases - base_h.phases))) <= 1e-9

    # 2. Exact C2 symmetric homodimer (30 + 30 residues).
    n_mono = 30
    th_m = np.arange(n_mono, dtype=np.float64) * 0.65
    mono = np.column_stack([6.0 + 3.0 * np.cos(th_m), 3.0 * np.sin(th_m), 1.4 * np.arange(n_mono, dtype=np.float64)])
    rot_c2 = np.diag([-1.0, -1.0, 1.0])
    dimer = np.vstack([mono, mono @ rot_c2.T])
    chains_d = ["A"] * n_mono + ["B"] * n_mono
    sids_d = np.concatenate([np.arange(1, n_mono + 1), np.arange(1, n_mono + 1)])
    keys_d = [f"A:{i + 1:03d}" for i in range(n_mono)] + [f"B:{i + 1:03d}" for i in range(n_mono)]
    base_d = coarsen_to_nisq_graph(dimer, k_blocks=8, chains=chains_d, seq_ids=sids_d, residue_keys=keys_d)

    q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_rot) < 0:
        q_rot[:, 0] *= -1.0
    perm_d = rng.permutation(2 * n_mono)
    inv_d = np.empty(2 * n_mono, dtype=np.int64)
    inv_d[perm_d] = np.arange(2 * n_mono, dtype=np.int64)
    xf_d = coarsen_to_nisq_graph(
        dimer[perm_d] @ q_rot.T + np.array([12.0, -7.5, 4.2]),
        k_blocks=8,
        chains=[chains_d[int(i)] for i in perm_d],
        seq_ids=sids_d[perm_d],
        residue_keys=[keys_d[int(i)] for i in perm_d],
    )
    unperm_d = [xf_d.block_assignments[int(inv_d[i])] for i in range(2 * n_mono)]
    assert unperm_d == base_d.block_assignments
    assert float(np.max(np.abs(xf_d.l_sp_norm - base_d.l_sp_norm))) <= 1e-9
    assert float(np.max(np.abs(xf_d.phases - base_d.phases))) <= 1e-9
