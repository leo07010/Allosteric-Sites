"""Contract, SE(3)+permutation invariance, and strict Tier-R3 zero-heavy-atom tests."""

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

_SOLVER_FILE = (Path(__file__).resolve().parent / "solver.py").as_posix()

_SPECS: tuple[tuple[str, str, str], ...] = (
    ("QuantumCavityBackboneSolver", "qca_qw_backbone", "H-CQ"),
    ("QuantumCavityCoupledSolver", "qca_qw_coupled", "H-CQ"),
    ("QuantumCavityAI3CoupledSolver", "qca_qw_ai3_coupled", "H-CDQ"),
    ("QuantumCavityStaticAI3Solver", "qca_static_ai3", "H-CD"),
    ("QuantumCavityAI1BackboneSolver", "qca_ai1_qw_backbone", "H-CDQ"),
    ("QuantumCavityAI1BackboneDeepSolver", "qca_ai1_p12_qw_backbone", "H-CDQ"),
    ("QuantumCavityAI1CoupledSolver", "qca_ai1_qw_coupled", "H-CDQ"),
    ("QuantumCavityAI1AI3CoupledSolver", "qca_ai1_ai3_coupled", "H-CDQ"),
)


class _ForbiddenHeavyAtomList(list):
    def __getitem__(self, index: object) -> object:
        raise AssertionError("Tier R3 solver must never read heavy_atoms_by_idx.")

    def __iter__(self) -> object:
        raise AssertionError("Tier R3 solver must never iterate over heavy_atoms_by_idx.")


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
