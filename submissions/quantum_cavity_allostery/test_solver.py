"""Contract, SE(3)+permutation invariance, covalent topology, gate-budget, and fallback tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from evalpipe.contract import AllostericSolver
from evalpipe.invariance import make_se3_permuted_bundle
from evalpipe.models import ResolutionTier
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
    build_synthetic_test_structure,
)

from . import solver as qca_solver

_SOLVER_FILE = (Path(__file__).resolve().parent / "solver.py").as_posix()

_SPECS: tuple[tuple[str, str, str], ...] = (
    ("QuantumCavityBackboneSolver", "qca_qw_backbone", "H-CQ"),
    ("QuantumCavityCoupledSolver", "qca_qw_coupled", "H-CQ"),
    ("QuantumCavityAI3CoupledSolver", "qca_qw_ai3_coupled", "H-CDQ"),
    ("QuantumCavityStaticAI3Solver", "qca_static_ai3", "H-CD"),
    ("QuantumCavityAI1BackboneSolver", "qca_ai1_qw_backbone", "H-CDQ"),
    ("QuantumCavityAI1CoupledSolver", "qca_ai1_qw_coupled", "H-CDQ"),
    ("QuantumCavityAI1AI3CoupledSolver", "qca_ai1_ai3_coupled", "H-CDQ"),
)


class _ForbiddenHeavyAtomList(list):
    def __getitem__(self, index: object) -> object:
        raise AssertionError("Solver must never read heavy_atoms_by_idx on this resolution tier.")

    def __iter__(self) -> object:
        raise AssertionError("Solver must never iterate over heavy_atoms_by_idx on this resolution tier.")


@pytest.mark.parametrize(("cls_name", "expected_name", "expected_sub"), _SPECS)
def test_qca_contract(cls_name: str, expected_name: str, expected_sub: str) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.solver_name == expected_name
    assert solver.metadata.hybrid_subtype == expected_sub
    assert solver.metadata.r3_policy == "native_ca"
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
        n_residues=16,
    )


@pytest.mark.parametrize("cls_name", [s[0] for s in _SPECS])
def test_qca_se3_permutation_invariance(cls_name: str) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        require_connectivity_matrix=True,
        n_residues=16,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6


@pytest.mark.parametrize("cls_name", [s[0] for s in _SPECS])
def test_qca_r3_zero_heavy_atom_touch(cls_name: str) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    struct_r3, graph_r3, ortho = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R3)

    out_ref = solver.solve(struct_r3, graph_r3, ortho, seed=42)
    poisoned_canon = dataclasses.replace(
        struct_r3,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(struct_r3.heavy_atoms_by_idx),
        cb_coords=struct_r3.cb_coords + 777.0,
        rsasa_array=np.full_like(struct_r3.rsasa_array, 1.9),
    )
    out_canon = solver.solve(poisoned_canon, graph_r3, ortho, seed=42)
    assert float(np.max(np.abs(np.asarray(out_ref.residue_scores) - np.asarray(out_canon.residue_scores)))) == 0.0
    assert out_canon.compute_breakdown is not None
    assert out_canon.compute_breakdown["heavy_atom_edge_count"] == 0

    s_perm, g_perm, *_ = make_se3_permuted_bundle(struct_r3, graph_r3, rot_idx=0, seed=88)
    poisoned_perm = dataclasses.replace(
        s_perm,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(s_perm.heavy_atoms_by_idx),
        cb_coords=s_perm.cb_coords + 777.0,
        rsasa_array=np.full_like(s_perm.rsasa_array, 1.9),
    )
    out_perm = solver.solve(poisoned_perm, g_perm, ortho, seed=42)
    perm_map = dict(zip(out_perm.residue_keys, out_perm.residue_scores, strict=True))
    aligned = np.asarray([perm_map[k] for k in out_ref.residue_keys], dtype=np.float64)
    assert float(np.max(np.abs(np.asarray(out_ref.residue_scores) - aligned))) <= 1e-6


def test_qca_r2_invariance_and_zero_heavy_atom_touch() -> None:
    solver = qca_solver.QuantumCavityBackboneSolver()
    struct_r2, graph_r2, ortho = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R2)
    out_ref = solver.solve(struct_r2, graph_r2, ortho, seed=42)

    s_perm, g_perm, *_ = make_se3_permuted_bundle(struct_r2, graph_r2, rot_idx=1, seed=91)
    poisoned_perm = dataclasses.replace(
        s_perm,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(s_perm.heavy_atoms_by_idx),
    )
    out_perm = solver.solve(poisoned_perm, g_perm, ortho, seed=42)
    perm_map = dict(zip(out_perm.residue_keys, out_perm.residue_scores, strict=True))
    aligned = np.asarray([perm_map[k] for k in out_ref.residue_keys], dtype=np.float64)
    assert float(np.max(np.abs(np.asarray(out_ref.residue_scores) - aligned))) <= 1e-6


def test_covalent_relax_distance_sorted_patch_preserves_true_bonds() -> None:
    """P0-1 regression: distance-sorted loc_idx must preserve true 1-2 peptide bonds (< 0.05 A)."""
    n = 30
    # Non-self-intersecting 3D helix + turn where radial distance order differs from sequence order.
    t = np.linspace(0.0, 2.4 * np.pi, n)
    ca = np.zeros((n, 3), dtype=np.float64)
    for i in range(1, n):
        step = np.array([2.4 * np.cos(0.55 * i), 2.4 * np.sin(0.55 * i), 2.95])
        step *= 3.8 / float(np.linalg.norm(step))
        ca[i] = ca[i - 1] + step
    chains = ["A"] * n
    auth_seq = np.arange(1, n + 1, dtype=np.int64)
    # Insert a missing loop gap between residue 14 and 15.
    auth_seq[15:] += 8
    dmat_all = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)

    center = 12
    loc_idx = np.asarray(sorted(range(n), key=lambda i: (round(float(dmat_all[center, i]), 8), i)), dtype=np.int64)
    assert not np.array_equal(loc_idx, np.arange(n))

    ca_loc = ca[loc_idx]
    # Smooth low-frequency displacement (~1.0 A) mimicking ANM push-open.
    push = np.stack([0.8 * np.sin(t[loc_idx]), 0.8 * np.cos(t[loc_idx]), 0.4 * np.sin(0.5 * t[loc_idx])], axis=1)
    ca_pushed = ca_loc + push

    ca_rel = qca_solver._covalent_relax_local(ca_loc, ca_pushed, loc_idx, chains, auth_seq, dmat_all, n_iters=15)

    # Check every true 1-2 peptide bond is preserved within < 0.05 A.
    canon_to_loc = {int(g): li for li, g in enumerate(loc_idx.tolist())}
    max_bond_err = 0.0
    for g in range(n - 1):
        if abs(int(auth_seq[g + 1]) - int(auth_seq[g])) <= 1:
            li, lj = canon_to_loc[g], canon_to_loc[g + 1]
            l0 = float(np.linalg.norm(ca_loc[lj] - ca_loc[li]))
            l1 = float(np.linalg.norm(ca_rel[lj] - ca_rel[li]))
            max_bond_err = max(max_bond_err, abs(l1 - l0))
    assert max_bond_err < 0.05

    # Verify missing loop (14, 15) is NOT treated as a covalent 1-2 bond.
    d0_loc = np.linalg.norm(ca_loc[:, None, :] - ca_loc[None, :, :], axis=-1)
    pairs_12, pairs_13, nb_mask = qca_solver._local_covalent_topology(
        loc_idx, chains, auth_seq, dmat_all, d0_loc, d12_range=(2.5, 4.6), d13_range=(4.2, 8.0)
    )
    li14, li15 = canon_to_loc[14], canon_to_loc[15]
    assert (li14, li15) not in {(a, b) for a, b, _ in pairs_12}
    assert (li15, li14) not in {(a, b) for a, b, _ in pairs_12}
    assert bool(nb_mask[li14, li15]) is True
    # True bonded pair (10, 11) must be excluded from nb_mask.
    li10, li11 = canon_to_loc[10], canon_to_loc[11]
    assert bool(nb_mask[li10, li11]) is False
    assert len(pairs_13) > 0


def test_global_kirchhoff_respects_missing_loop_auth_seq_gap() -> None:
    """P1-2 regression: missing crystal loops with d_ca <= 4.8 A must not receive covalent springs."""
    ca = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [15.2, 0.0, 0.0],
            [19.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    chains = ["A"] * 6
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    seq_contig = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    seq_gapped = np.array([1, 2, 3, 14, 15, 16], dtype=np.int64)

    _, c_contig = qca_solver._compute_global_mechanical_coupling(ca, chains, seq_contig, dmat, [])
    _, c_gapped = qca_solver._compute_global_mechanical_coupling(ca, chains, seq_gapped, dmat, [])
    # Breaking the covalent 1-2/1-3 springs across the missing loop (2, 3) alters the hinge mode coupling.
    assert not np.allclose(c_contig, c_gapped, atol=1e-2)
    # Two-chain control (chain break between 2 and 3) must match the missing-loop gap identically.
    _, c_two_chain = qca_solver._compute_global_mechanical_coupling(ca, ["A"] * 3 + ["B"] * 3, seq_contig, dmat, [])
    assert np.allclose(c_gapped, c_two_chain, atol=1e-12)


def test_sparse_2local_gate_budget_and_metadata_adherence() -> None:
    """P0-2 regression: actual 2q edges & qubit degree strictly obey declared sparse budgets."""
    struct, graph, ortho = build_synthetic_test_structure(n_residues=32, resolution_tier=ResolutionTier.R1)
    s_bb = qca_solver.QuantumCavityAI1BackboneSolver()
    out_bb = s_bb.solve(struct, graph, ortho, seed=42)
    assert out_bb.compute_breakdown is not None
    assert s_bb.metadata.hardware_tier == "5A_NISQ"
    assert out_bb.compute_breakdown["max_2q_edges_used"] <= 24
    assert out_bb.compute_breakdown["max_qubit_degree_used"] <= 4

    s_cp = qca_solver.QuantumCavityCoupledSolver()
    out_cp = s_cp.solve(struct, graph, ortho, seed=42)
    assert out_cp.compute_breakdown is not None
    assert out_cp.compute_breakdown["max_2q_edges_used"] <= 36
    assert out_cp.compute_breakdown["max_qubit_degree_used"] <= 6


def test_fallback_telemetry_userwarning_and_small_patch(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """P0-3 regression: missing checkpoints emit UserWarning and populate compute_breakdown booleans."""
    monkeypatch.setenv("QCA_AI1_CHECKPOINT", str(tmp_path / "no_ai1.pt"))
    monkeypatch.setenv("QCA_AI3_CHECKPOINT", str(tmp_path / "no_ai3.pt"))
    struct, graph, ortho = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R1)
    solver = qca_solver.QuantumCavityAI1AI3CoupledSolver()
    with pytest.warns(UserWarning):
        out = solver.solve(struct, graph, ortho, seed=42)
    assert out.compute_breakdown is not None
    assert out.compute_breakdown["ai1_checkpoint_loaded"] is False
    assert out.compute_breakdown["ai1_fallback_used"] is True
    assert out.compute_breakdown["ai3_checkpoint_loaded"] is False
    assert out.compute_breakdown["ai3_fallback_used"] is True


def test_liveness_mode_and_small_n_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3 & P1-7 regressions: static solver uses cpu_progress; N=0 raises ValueError; N=1..4 valid."""
    assert qca_solver.QuantumCavityStaticAI3Solver().metadata.liveness_mode == "cpu_progress"
    monkeypatch.setattr(qca_solver, "torch", None)
    assert qca_solver.QuantumCavityBackboneSolver().metadata.liveness_mode == "cpu_progress"
    assert qca_solver.QuantumCavityAI1BackboneSolver().metadata.liveness_mode == "cpu_progress"

    solver = qca_solver.QuantumCavityBackboneSolver()
    struct_4, graph_4, ortho_4 = build_synthetic_test_structure(n_residues=4, resolution_tier=ResolutionTier.R1)
    for n_res in (1, 2, 3, 4):
        sub = dataclasses.replace(
            struct_4,
            residues=struct_4.residues[:n_res],
            ca_coords=struct_4.ca_coords[:n_res],
            cb_coords=struct_4.cb_coords[:n_res],
            rsasa_array=struct_4.rsasa_array[:n_res],
            ca_neighbors_10a_array=struct_4.ca_neighbors_10a_array[:n_res],
            z_b_array=struct_4.z_b_array[:n_res],
            ca_dmat=struct_4.ca_dmat[:n_res, :n_res],
            key_to_idx={r.key: i for i, r in enumerate(struct_4.residues[:n_res])},
            heavy_atoms_by_idx=struct_4.heavy_atoms_by_idx[:n_res],
        )
        out = solver.solve(sub, graph_4, ortho_4[:n_res], seed=42)
        assert len(out.residue_scores) == n_res
        assert np.all(np.isfinite(out.residue_scores))
        assert out.connectivity_matrix is not None
        cmat = np.asarray(out.connectivity_matrix, dtype=np.float64)
        assert cmat.shape == (n_res, n_res)
        assert np.allclose(cmat, cmat.T, atol=1e-12)
        assert np.allclose(np.diag(cmat), 0.0, atol=1e-12)

    empty_struct = dataclasses.replace(
        struct_4,
        residues=[],
        ca_coords=np.zeros((0, 3), dtype=np.float64),
        cb_coords=np.zeros((0, 3), dtype=np.float64),
        rsasa_array=np.zeros(0, dtype=np.float64),
        ca_neighbors_10a_array=np.zeros(0, dtype=np.int32),
        z_b_array=np.zeros(0, dtype=np.float64),
        ca_dmat=np.zeros((0, 0), dtype=np.float64),
        key_to_idx={},
        heavy_atoms_by_idx=[],
    )
    with pytest.raises(ValueError, match="Empty structure"):
        solver.solve(empty_struct, graph_4, [], seed=42)
