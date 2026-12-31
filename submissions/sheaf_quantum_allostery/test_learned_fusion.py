"""Offline unit and contract tests for ``submissions.sheaf_quantum_allostery.learned_fusion``.

Mirrors ``submissions/sheaf_quantum_allostery/learned_fusion.py`` 1-to-1.
100% offline-testable in local CI (uses synthetic structures and injected/temporary
JSON prior caches; never requires gitignored ``outputs/`` or mmCIF files):

- Verifies ``evalpipe.runner.load_solver`` loading for all 5 Track II ``H-CDQ`` classes
  and ``QuantumPreMeasurementAuditable`` protocol compliance for ``AF2BindNISQK8BlindSolver``.
- Verifies exact ``SolverMetadata`` provenance (``24/27`` ``L2/L3`` & ``14/27`` ``Strict-L0``
  for ``AF2BIND``; ``1/27`` conservative ``L2/L3`` ``["6Y2E_7AGA_LZE"]`` & ``0/27`` ``Strict-L0``
  for ``ESM-IF1``; ``opaque_multi_qubit_unitary == False``; ``r3_policy == "native_ca"``).
- Verifies ``evalpipe.testing.assert_solver_contract`` and ``assert_se3_permutation_invariance``
  (``<= 1e-6`` score AND ``connectivity_matrix`` drift) both with synthetic priors and in
  graceful cache-miss fallback mode.
- Verifies exact ``Tier R3`` graceful fallback (``0.0`` score and ``connectivity_matrix``
  drift vs standalone Track I/III core even when a valid prior exists).
- Verifies multi-assembly disambiguation by ``(pdb_id, frozenset(residue_keys))`` and
  Stage-1 ``PreMeasurementArtifact`` invariance for ``AF2BindNISQK8BlindSolver``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from allostery.registry import get_tier1_leakage_clean_targets
from evalpipe.contract import AllostericSolver, QuantumPreMeasurementAuditable
from evalpipe.hygiene import (
    CleanedStructure,
    build_structural_graph,
    degrade_structure_to_r2,
    degrade_structure_to_r3,
)
from evalpipe.invariance import make_se3_permuted_bundle, verify_premeasurement_artifact_invariance
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
    build_synthetic_test_structure,
)

from .learned_fusion import (
    AF2BIND_TRAINING_SOURCE,
    ALL_TRACK2_SOLVER_CLASSES,
    ESMIF1_CONSERVATIVE_L2L3_TARGETS,
    ESMIF1_TRAINING_SOURCE,
    AF2BindNISQK8BlindSolver,
    AF2BindQ1BlindSolver,
    AF2BindQ1SeededSolver,
    AF2BindQ4BlindSolver,
    ESMIF1Q1BlindSolver,
    lookup_frozen_prior_scores,
)
from .nisq_circuits import NISQHybridChiralK8Solver
from .solver import Q1RoqamBlindSolver, Q1RoqamSeededSolver, Q4DiracHodgeBlindSolver

_MODULE_PATH = Path(__file__).resolve().parent / "learned_fusion.py"


def _make_offline_protein(n_residues: int = 44, *, pdb_id: str = "SYN2", seed: int = 19) -> CleanedStructure:
    """Create a deterministic offline R1 protein structure for Track II fusion tests."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_residues, dtype=np.float64)
    ca = np.column_stack(
        [
            7.5 * np.cos(0.45 * t) + 1.2 * np.sin(1.3 * t) + 0.15 * rng.standard_normal(n_residues),
            7.5 * np.sin(0.45 * t) + 1.2 * np.cos(1.1 * t) + 0.15 * rng.standard_normal(n_residues),
            0.75 * t + 0.15 * rng.standard_normal(n_residues),
        ]
    )
    comps = ("ALA", "LEU", "VAL", "PHE", "ARG", "GLU", "SER", "TYR")
    dmat = squareform(pdist(ca))
    nbr10 = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int64)
    rsasa = np.clip(0.08 + 0.60 * (1.0 - nbr10 / max(float(np.max(nbr10)), 1.0)), 0.0, 1.0)

    residues: list[ResidueInfo] = []
    heavy: list[list[tuple[str, str, np.ndarray]]] = []
    k2i: dict[str, int] = {}
    for i in range(n_residues):
        ch = "A" if i < n_residues // 2 else "B"
        seq_id = (i + 1) if ch == "A" else (i - n_residues // 2 + 1)
        key = f"{ch}:{seq_id}"
        c_xyz = ca[i]
        n_xyz = c_xyz + np.array([-0.8, 0.5, -0.4])
        o_xyz = c_xyz + np.array([0.8, -0.4, 0.5])
        cb_xyz = c_xyz + np.array([0.2, 1.1, 0.3])
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code="",
                comp=comps[i % len(comps)],
                ca_xyz=(float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])),
                cb_or_centroid_xyz=(float(cb_xyz[0]), float(cb_xyz[1]), float(cb_xyz[2])),
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(nbr10[i]),
            )
        )
        heavy.append(
            [
                ("N", "N", n_xyz),
                ("CA", "C", c_xyz.copy()),
                ("C", "C", o_xyz),
                ("CB", "C", cb_xyz),
            ]
        )
        k2i[key] = i

    return CleanedStructure(
        pdb_id=pdb_id,
        cif_path="<synthetic>",
        chains=["A", "B"],
        method="SYNTHETIC",
        resolution_A=1.8,
        title="Synthetic Track II test structure",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=False,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=np.asarray([r.cb_or_centroid_xyz for r in residues], dtype=np.float64),
        rsasa_array=rsasa,
        ca_neighbors_10a_array=nbr10,
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=k2i,
        heavy_atoms_by_idx=heavy,
    )


def _synthetic_prior_map(structure: CleanedStructure, *, seed: int = 123) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0.02, 0.95, size=len(structure.residues))
    return {res.key: float(vals[i]) for i, res in enumerate(structure.residues)}


@pytest.mark.parametrize(
    ("cls_name", "expected_name", "expected_track", "expected_tier", "expected_seeded", "expected_clean_n"),
    [
        ("AF2BindQ1BlindSolver", "sqa_af2bind_q1_blind", "B", "5B_Early_FTQC", False, 24),
        ("AF2BindQ4BlindSolver", "sqa_af2bind_q4_blind", "B", "5B_Early_FTQC", False, 24),
        ("AF2BindNISQK8BlindSolver", "sqa_af2bind_nisq_k8_blind", "C", "5A_NISQ", False, 24),
        ("AF2BindQ1SeededSolver", "sqa_af2bind_q1_seeded", "B", "5B_Early_FTQC", True, 24),
        ("ESMIF1Q1BlindSolver", "sqa_esmif1_q1_blind", "B", "5B_Early_FTQC", False, 1),
    ],
)
def test_load_solver_and_metadata_compliance(
    cls_name: str,
    expected_name: str,
    expected_track: str,
    expected_tier: str,
    expected_seeded: bool,
    expected_clean_n: int,
) -> None:
    """Verify all 5 Track II H-CDQ solvers load cleanly via evalpipe.runner.load_solver."""
    spec = f"{_MODULE_PATH.as_posix()}:{cls_name}"
    solver, _ = load_solver(spec)
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.taxonomy_group == "hybrid"
    assert meta.hybrid_subtype == "H-CDQ"
    assert meta.track == expected_track
    assert meta.hardware_tier == expected_tier
    assert meta.uses_orthosteric_seed is expected_seeded
    assert meta.uses_external_ml is True
    assert meta.r3_policy == "native_ca"
    assert meta.invariance_mode == "strict_deterministic"
    assert meta.hardware_provenance is not None
    assert meta.hardware_provenance.get("opaque_multi_qubit_unitary") is False
    assert len(meta.leakage_clean_targets) == expected_clean_n

    if cls_name == "ESMIF1Q1BlindSolver":
        assert meta.training_source == ESMIF1_TRAINING_SOURCE
        assert meta.leakage_clean_targets == list(ESMIF1_CONSERVATIVE_L2L3_TARGETS)
        assert meta.hyperparameters["n_strict_l0_clean_targets"] == 0
    else:
        assert meta.training_source == AF2BIND_TRAINING_SOURCE
        assert meta.leakage_clean_targets == list(get_tier1_leakage_clean_targets()["af2bind"])
        assert meta.hyperparameters["n_strict_l0_clean_targets"] == 14

    if cls_name == "AF2BindNISQK8BlindSolver":
        assert isinstance(solver, QuantumPreMeasurementAuditable)
        assert meta.quantum_execution_mode == "density_matrix"
        assert meta.coarsening_regime == "custom_coarse"
        assert meta.coarsening_k_blocks == 8


@pytest.mark.parametrize("solver_cls", ALL_TRACK2_SOLVER_CLASSES)
def test_solver_contract_and_se3_invariance_with_injected_prior(solver_cls: type) -> None:
    """Verify assert_solver_contract and <= 1e-6 SE(3) x S_N invariance with synthetic priors."""
    st_syn, g_syn, ortho_syn = build_synthetic_test_structure(n_residues=24)
    # Populate A:1..A:64 so both default assert_solver_contract (n=8) and st_syn (n=24) hit the prior!
    rng = np.random.default_rng(55)
    prior_map = {f"A:{i + 1}": float(v) for i, v in enumerate(rng.uniform(0.02, 0.95, size=64))}
    solver = solver_cls(prior_scores_override=prior_map)

    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
    )
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        require_connectivity_matrix=True,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6

    # Confirm the prior actually fused on R1 (not silently ignored!)
    out_r1 = solver.solve(st_syn, g_syn, ortho_syn, seed=42)
    assert out_r1.compute_breakdown is not None
    assert out_r1.compute_breakdown["fusion_applied"] is True
    assert out_r1.compute_breakdown["prior_status"] == "override_hit"


@pytest.mark.parametrize(
    ("fusion_cls", "core_cls"),
    [
        (AF2BindQ1BlindSolver, Q1RoqamBlindSolver),
        (AF2BindQ4BlindSolver, Q4DiracHodgeBlindSolver),
        (AF2BindNISQK8BlindSolver, NISQHybridChiralK8Solver),
        (AF2BindQ1SeededSolver, Q1RoqamSeededSolver),
        (ESMIF1Q1BlindSolver, Q1RoqamBlindSolver),
    ],
)
def test_r3_graceful_fallback_exact_zero_drift(fusion_cls: type, core_cls: type) -> None:
    """Verify Tier R3 forces exact 0.0-drift fallback to the quantum-biophysical core even when prior is provided."""
    st_r1 = _make_offline_protein(n_residues=36, seed=31)
    g_r1 = build_structural_graph(st_r1)
    ortho = [st_r1.residues[0].key, st_r1.residues[1].key, st_r1.residues[2].key]
    prior_map = _synthetic_prior_map(st_r1, seed=99)

    fusion_solver = fusion_cls(prior_scores_override=prior_map)
    core_solver = core_cls()

    # On R1, prior actively modifies scores away from standalone core
    out_r1_fus = fusion_solver.solve(st_r1, g_r1, ortho, seed=42)
    out_r1_core = core_solver.solve(st_r1, g_r1, ortho, seed=42)
    assert out_r1_fus.compute_breakdown is not None
    assert out_r1_fus.compute_breakdown["fusion_applied"] is True
    r1_diff = float(np.max(np.abs(np.asarray(out_r1_fus.residue_scores) - np.asarray(out_r1_core.residue_scores))))
    assert r1_diff > 1e-2

    # On Tier R3, solver MUST ignore the prior and match standalone R3 core identically (0.0 drift)
    st_r3 = degrade_structure_to_r3(st_r1)
    g_r3 = build_structural_graph(st_r3)
    out_r3_fus = fusion_solver.solve(st_r3, g_r3, ortho, seed=42)
    out_r3_core = core_solver.solve(st_r3, g_r3, ortho, seed=42)
    assert out_r3_fus.compute_breakdown is not None
    assert out_r3_fus.compute_breakdown["fusion_applied"] is False
    assert out_r3_fus.compute_breakdown["prior_status"] == "r3_graceful_physics_fallback"
    r3_score_drift = float(
        np.max(np.abs(np.asarray(out_r3_fus.residue_scores) - np.asarray(out_r3_core.residue_scores)))
    )
    r3_cmat_drift = float(
        np.max(np.abs(np.asarray(out_r3_fus.connectivity_matrix) - np.asarray(out_r3_core.connectivity_matrix)))
    )
    assert r3_score_drift == 0.0
    assert r3_cmat_drift == 0.0


def test_json_cache_multi_assembly_disambiguation_and_cache_miss_fallback(tmp_path: Path) -> None:
    """Verify (pdb_id, frozenset(residue_keys)) disambiguates multi-assembly caches and falls back on miss."""
    st_small = _make_offline_protein(n_residues=28, pdb_id="1NKP", seed=41)
    st_large = _make_offline_protein(n_residues=40, pdb_id="1NKP", seed=42)

    p_small = [float(0.1 + 0.02 * i) for i in range(len(st_small.residues))]
    p_large = [float(0.9 - 0.015 * i) for i in range(len(st_large.residues))]

    cache_file = tmp_path / "synthetic_af2bind_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "model_id": "af2bind",
                "panels": {
                    "blind_1nkp": {
                        "1NKP_small": {
                            "n_residues": len(st_small.residues),
                            "residue_keys": [r.key for r in st_small.residues],
                            "af2bind_prob": p_small,
                        },
                        "1NKP_large": {
                            "n_residues": len(st_large.residues),
                            "residue_keys": [r.key for r in st_large.residues],
                            "af2bind_prob": p_large,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Exact lookup on both assemblies sharing pdb_id="1NKP"
    arr_s, info_s = lookup_frozen_prior_scores(st_small, prior_cache_path=cache_file, score_field="af2bind_prob")
    arr_l, info_l = lookup_frozen_prior_scores(st_large, prior_cache_path=cache_file, score_field="af2bind_prob")
    assert arr_s is not None and np.allclose(arr_s, p_small)
    assert arr_l is not None and np.allclose(arr_l, p_large)
    assert info_s["prior_target_id"] == "1NKP_small"
    assert info_l["prior_target_id"] == "1NKP_large"

    # Permuted & rotated copy of st_small resolves to exact permuted prior array
    g_small = build_structural_graph(st_small)
    xf_st, xf_g, _, inv_perm = make_se3_permuted_bundle(st_small, g_small, seed=42, rot_idx=0)
    solver = AF2BindQ1BlindSolver(prior_cache_path=cache_file)
    out0 = solver.solve(st_small, g_small, [], seed=42)
    out1 = solver.solve(xf_st, xf_g, [], seed=42)
    assert float(np.max(np.abs(np.asarray(out0.residue_scores) - np.asarray(out1.residue_scores)[inv_perm]))) <= 1e-12

    # Cache miss falls back cleanly to standalone core with 0.0 drift
    # Use a disjoint keyset so Tier-3 unique-keyset lookup does not match st_small!
    st_other_miss = _make_offline_protein(n_residues=30, pdb_id="MISS", seed=43)
    g_other = build_structural_graph(st_other_miss)
    out_miss = solver.solve(st_other_miss, g_other, [], seed=42)
    out_core = Q1RoqamBlindSolver().solve(st_other_miss, g_other, [], seed=42)
    assert out_miss.compute_breakdown is not None
    assert out_miss.compute_breakdown["prior_status"] == "cache_miss_physics_fallback"
    assert out_miss.compute_breakdown["fusion_applied"] is False
    assert float(np.max(np.abs(np.asarray(out_miss.residue_scores) - np.asarray(out_core.residue_scores)))) == 0.0


def test_xxxx_assembly_pdb_id_hits_frozen_cache_at_r1_and_r2_with_se3_invariance(tmp_path: Path) -> None:
    """Verify RCSB biological assembly structures with pdb_id='XXXX' hit frozen cache at R1 and R2."""
    st_base = _make_offline_protein(n_residues=32, pdb_id="XXXX", seed=61)
    # Emulate RCSB *_asm1.cif header where _entry.id == "XXXX"
    st_asm = CleanedStructure(
        pdb_id="XXXX",
        cif_path="data/benchmarks/structures/pdb_00002hig_asm1.cif",
        chains=st_base.chains,
        method=st_base.method,
        resolution_A=st_base.resolution_A,
        title=st_base.title,
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=st_base.b_factor_valid,
        b_factor_reason=st_base.b_factor_reason,
        stripped_het_counts=st_base.stripped_het_counts,
        residues=st_base.residues,
        ca_coords=st_base.ca_coords,
        cb_coords=st_base.cb_coords,
        rsasa_array=st_base.rsasa_array,
        ca_neighbors_10a_array=st_base.ca_neighbors_10a_array,
        z_b_array=st_base.z_b_array,
        ca_dmat=st_base.ca_dmat,
        key_to_idx=st_base.key_to_idx,
        heavy_atoms_by_idx=st_base.heavy_atoms_by_idx,
    )
    probs = [float(0.05 + 0.025 * i) for i in range(len(st_asm.residues))]
    cache_file = tmp_path / "asm_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "model_id": "af2bind",
                "panels": {
                    "tier1_dev": {
                        "2HIG_6QU3_JJ5": {
                            "apo_pdb": "2HIG",
                            "n_residues": len(st_asm.residues),
                            "residue_keys": [r.key for r in st_asm.residues],
                            "af2bind_prob": probs,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    solver = AF2BindQ1BlindSolver(prior_cache_path=cache_file)
    g_asm = build_structural_graph(st_asm)
    out_r1 = solver.solve(st_asm, g_asm, [], seed=42)
    assert out_r1.compute_breakdown is not None
    assert out_r1.compute_breakdown["prior_status"] == "frozen_cache_hit"
    assert out_r1.compute_breakdown["fusion_applied"] is True
    assert out_r1.compute_breakdown["prior_target_id"] == "2HIG_6QU3_JJ5"

    # R2 synthetic downgrade sets cif_path="<in-memory-r2>" while preserving pdb_id="XXXX" and keyset!
    st_r2 = degrade_structure_to_r2(st_asm)
    g_r2 = build_structural_graph(st_r2)
    out_r2 = solver.solve(st_r2, g_r2, [], seed=42)
    assert out_r2.compute_breakdown is not None
    assert out_r2.compute_breakdown["prior_status"] == "frozen_cache_hit"
    assert out_r2.compute_breakdown["fusion_applied"] is True

    # SE(3) x S_N invariance on pdb_id="XXXX" R2 in-memory structure
    xf_st, xf_g, _, inv_perm = make_se3_permuted_bundle(st_r2, g_r2, seed=42, rot_idx=0)
    out_xf = solver.solve(xf_st, xf_g, [], seed=42)
    drift = float(np.max(np.abs(np.asarray(out_r2.residue_scores) - np.asarray(out_xf.residue_scores)[inv_perm])))
    assert drift <= 1e-12


def test_nisq_k8_hcdq_premeasurement_artifact_invariance() -> None:
    """Verify Stage-1 PreMeasurementArtifact SE(3) x S_N invariance on AF2BindNISQK8BlindSolver."""
    st = _make_offline_protein(n_residues=36, seed=51)
    g = build_structural_graph(st)
    xf_st, xf_g, _, _ = make_se3_permuted_bundle(st, g, seed=42, rot_idx=0)
    solver = AF2BindNISQK8BlindSolver(prior_scores_override=_synthetic_prior_map(st, seed=88))
    art0 = solver.build_premeasurement_artifact(st, g, [], seed=42)
    art1 = solver.build_premeasurement_artifact(xf_st, xf_g, [], seed=42)
    check = verify_premeasurement_artifact_invariance(art0, art1)
    assert check["passed"] is True
    assert float(check["max_abs_artifact_drift"]) <= 1e-6
