"""Pre-registered Track II Zero-Leakage Quantum+AI (``H-CDQ``) Solvers.

Implements five zero-free-parameter equal-weight ``(0.5, 0.5)`` unit-variance
rank-probit free-energy fusions pairing the frozen Track I / Track III
quantum-biophysical cores with frozen deep-learning priors (``AF2BIND`` primary
zero-leakage prior; ``ESM-IF1`` auxiliary self-supervised frustration ablation):

1. ``AF2BindQ1BlindSolver`` (``sqa_af2bind_q1_blind``, Track B, ``H-CDQ``, ``5B_Early_FTQC``)
2. ``AF2BindQ4BlindSolver`` (``sqa_af2bind_q4_blind``, Track B, ``H-CDQ``, ``5B_Early_FTQC``)
3. ``AF2BindNISQK8BlindSolver`` (``sqa_af2bind_nisq_k8_blind``, Track C, ``H-CDQ``, ``5A_NISQ``)
4. ``AF2BindQ1SeededSolver`` (``sqa_af2bind_q1_seeded``, Track B, ``H-CDQ``, ``5B_Early_FTQC``)
5. ``ESMIF1Q1BlindSolver`` (``sqa_esmif1_q1_blind``, Track B, ``H-CDQ``, ``5B_Early_FTQC``;
   auxiliary self-supervised frustration ablation ONLY — ``1/27`` conservative ``L2/L3``,
   ``0/27`` ``Strict-L0``)

Key Governance & Scientific Guarantees:
- Zero ``tier1_dev`` weight fitting: exact equal-weight ``(0.5, 0.5)`` unit-variance
  rank-probit fusion over the accessible surface mask.
- Strictly ``SE(3) x S_N`` invariant (``<= 1e-6``): frozen priors are matched by
  canonical ``(pdb_id, frozenset(residue_keys))`` and fused in canonical biological
  residue order.
- Graceful ``Tier R3`` (C-alpha-only) and cache-miss fallback (``r3_policy="native_ca"``):
  returns the frozen Track I/III quantum-biophysical core output identically (``0.0`` drift)
  whenever ``structure.resolution_tier == ResolutionTier.R3`` or no valid prior is available.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery.registry import (
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    get_verified_checkpoint_sha256,
)
from evalpipe.contract import PreMeasurementArtifact, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from sheaf_quantum_allostery.elastic_backbone import canonical_residue_order
    from sheaf_quantum_allostery.local_sheaf import (
        compute_accessible_surface_mask,
        compute_ca_directional_asymmetry,
        fuse_channels_rank_probit,
    )
    from sheaf_quantum_allostery.nisq_circuits import NISQHybridChiralK8Solver
    from sheaf_quantum_allostery.solver import (
        Q1RoqamBlindSolver,
        Q1RoqamSeededSolver,
        Q4DiracHodgeBlindSolver,
    )
else:
    from .elastic_backbone import canonical_residue_order
    from .local_sheaf import (
        compute_accessible_surface_mask,
        compute_ca_directional_asymmetry,
        fuse_channels_rank_probit,
    )
    from .nisq_circuits import NISQHybridChiralK8Solver
    from .solver import (
        Q1RoqamBlindSolver,
        Q1RoqamSeededSolver,
        Q4DiracHodgeBlindSolver,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AF2BIND_PRIOR_CACHE = (
    REPO_ROOT / "outputs" / "runs" / "sheaf_quantum_allostery" / "priors" / "af2bind_scores.json"
)
DEFAULT_ESMIF1_PRIOR_CACHE = (
    REPO_ROOT / "outputs" / "runs" / "sheaf_quantum_allostery" / "priors" / "esmif1_scores.json"
)

AF2BIND_TRAINING_SOURCE = "AF2_model_1_ptm_PDB_2018-04-30_plus_AF2Bind_20bait_10fold_linear"
ESMIF1_TRAINING_SOURCE = "ESM-IF1_GVP_Transformer_CATH4.3_plus_12M_AFDB"
ESMIF1_CONSERVATIVE_L2L3_TARGETS: tuple[str, ...] = ("6Y2E_7AGA_LZE",)

# Process-local cache of parsed prior JSON files keyed by (path_str, mtime_ns, score_field)
_PRIOR_INDEX_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}


_CIF_PDB_STEM_RE = re.compile(r"^(?:pdb_0000)?([0-9][a-z0-9]{3})(?:[_-]|$)", re.IGNORECASE)


def _infer_pdb_id_from_cif_path(cif_path: str) -> str | None:
    """Extract canonical 4-char PDB ID from an mmCIF filename when ``_entry.id`` is ``XXXX``."""
    raw = str(cif_path or "").strip()
    if not raw or raw.startswith("<"):
        return None
    stem = Path(raw).name
    if stem.lower().endswith(".gz"):
        stem = stem[:-3]
    stem = Path(stem).stem
    match = _CIF_PDB_STEM_RE.match(stem)
    return match.group(1).upper() if match else None


def _build_prior_index_from_json(cache_path: Path, score_field: str) -> dict[str, Any]:
    """Load and index a frozen prior JSON file by ``(pdb_id, frozenset(residue_keys))`` and ``frozenset``."""
    resolved = cache_path.resolve()
    if not resolved.exists():
        return {
            "by_pdb_keyset": {},
            "by_pdb": {},
            "by_keyset": {},
            "checkpoint_sha256": None,
            "path": str(resolved),
        }

    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns, score_field)
    cached = _PRIOR_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    by_pdb_keyset: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    by_pdb: dict[str, list[dict[str, Any]]] = {}
    by_keyset: dict[frozenset[str], list[dict[str, Any]]] = {}

    panels = raw.get("panels")
    if isinstance(panels, dict):
        for panel_name, panel_entries in panels.items():
            if not isinstance(panel_entries, dict):
                continue
            for target_id, rec in panel_entries.items():
                if not isinstance(rec, dict):
                    continue
                keys = rec.get("residue_keys")
                vals = rec.get(score_field)
                if not isinstance(keys, list) or not isinstance(vals, list) or len(keys) != len(vals):
                    continue
                pdb_id = str(rec.get("apo_pdb") or str(target_id).split("_", 1)[0]).strip().upper()
                key_to_score = {str(k): float(v) for k, v in zip(keys, vals, strict=True)}
                kset = frozenset(key_to_score.keys())
                entry_obj = {
                    "panel": str(panel_name),
                    "target_id": str(target_id),
                    "pdb_id": pdb_id,
                    "key_to_score": key_to_score,
                }
                by_pdb_keyset[(pdb_id, kset)] = entry_obj
                by_pdb.setdefault(pdb_id, []).append(entry_obj)
                by_keyset.setdefault(kset, []).append(entry_obj)

    index = {
        "by_pdb_keyset": by_pdb_keyset,
        "by_pdb": by_pdb,
        "by_keyset": by_keyset,
        "checkpoint_sha256": raw.get("checkpoint_sha256"),
        "model_id": raw.get("model_id"),
        "path": str(resolved),
    }
    _PRIOR_INDEX_CACHE[cache_key] = index
    return index


def _extract_prior_from_override(
    structure: CleanedStructure,
    override: Mapping[str, Any],
) -> tuple[np.ndarray | None, str]:
    """Resolve per-residue prior array from an explicit in-memory override dict."""
    if not override:
        return None, "override_empty"

    res_keys = [r.key for r in structure.residues]
    # Case 1: flat mapping {residue_key: score}
    sample_val = next(iter(override.values()))
    if isinstance(sample_val, (int, float, np.number)) and not isinstance(sample_val, (bool, np.bool_)):
        key_map = {str(k): float(v) for k, v in override.items()}
    else:
        # Case 2: nested mapping {pdb_id_or_target_id: {residue_key: score}}
        pdb_u = structure.pdb_id.strip().upper()
        key_map = None
        for k_outer, sub in override.items():
            if not isinstance(sub, Mapping):
                continue
            if str(k_outer).strip().upper() == pdb_u:
                key_map = {str(k): float(v) for k, v in sub.items()}
                break
        if key_map is None:
            return None, "override_target_miss"

    if not all(rk in key_map for rk in res_keys):
        return None, "override_incomplete_keys"

    arr = np.asarray([key_map[rk] for rk in res_keys], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None, "override_nonfinite"
    return arr, "override_hit"


def lookup_frozen_prior_scores(
    structure: CleanedStructure,
    *,
    prior_cache_path: Path,
    score_field: str,
    prior_scores_override: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Deterministically look up frozen prior scores in ``structure.residues`` order.

    Matches by canonical ``(pdb_id, frozenset(residue_keys))`` so arbitrary residue
    permutations and multiple assemblies sharing the same PDB ID (such as the three
    pre-registered ``1NKP`` assemblies) resolve uniquely with zero ambiguity.
    """
    n = len(structure.residues)
    if n == 0:
        return None, {"prior_status": "empty_structure"}

    if structure.resolution_tier == ResolutionTier.R3:
        return None, {"prior_status": "r3_graceful_physics_fallback"}

    if prior_scores_override is not None:
        arr, status = _extract_prior_from_override(structure, prior_scores_override)
        return arr, {"prior_status": status, "prior_source": "override"}

    index = _build_prior_index_from_json(prior_cache_path, score_field)
    pdb_u = structure.pdb_id.strip().upper()
    res_keys = [r.key for r in structure.residues]
    keyset = frozenset(res_keys)

    # Tier 1: exact (pdb_id, frozenset(residue_keys)) match
    matched = index["by_pdb_keyset"].get((pdb_u, keyset))

    # Tier 2: biological assembly mmCIFs (*_asm1.cif) set _entry.id = "XXXX"; infer PDB ID from cif_path
    if matched is None:
        inferred_pdb = _infer_pdb_id_from_cif_path(structure.cif_path)
        if inferred_pdb is not None:
            matched = index["by_pdb_keyset"].get((inferred_pdb, keyset))
            if matched is None:
                cands_inf = [
                    entry for entry in index["by_pdb"].get(inferred_pdb, []) if keyset.issubset(entry["key_to_score"])
                ]
                if len(cands_inf) == 1:
                    matched = cands_inf[0]

    # Tier 3: unique exact keyset match (SE(3) x S_N & R2 in-memory safe even when pdb_id == "XXXX")
    if matched is None:
        keyset_cands = index["by_keyset"].get(keyset, [])
        if len(keyset_cands) == 1:
            matched = keyset_cands[0]

    # Tier 4: unique subset match within the same explicit PDB ID
    if matched is None:
        candidates = [
            entry for entry in index["by_pdb"].get(pdb_u, []) if keyset.issubset(entry["key_to_score"].keys())
        ]
        if len(candidates) == 1:
            matched = candidates[0]

    if matched is None:
        return None, {"prior_status": "cache_miss_physics_fallback", "prior_source": index["path"]}

    key_map = matched["key_to_score"]
    arr = np.asarray([key_map[rk] for rk in res_keys], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None, {"prior_status": "cache_nonfinite_physics_fallback", "prior_source": index["path"]}

    return arr, {
        "prior_status": "frozen_cache_hit",
        "prior_source": index["path"],
        "prior_panel": matched["panel"],
        "prior_target_id": matched["target_id"],
    }


def _surface_mask_canonical(structure: CleanedStructure, order: np.ndarray) -> np.ndarray:
    """Compute the accessible surface mask in canonical residue order (matching Track I/III)."""
    ca_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]
    nbr10, alpha_asym, _ = compute_ca_directional_asymmetry(ca_c)
    rsasa_c = (
        np.zeros(len(order), dtype=np.float64)
        if structure.resolution_tier == ResolutionTier.R3
        else np.asarray(structure.rsasa_array, dtype=np.float64)[order]
    )
    return compute_accessible_surface_mask(
        nbr10,
        ca_coords=ca_c,
        rsasa=rsasa_c,
        resolution_tier=structure.resolution_tier,
        alpha_asym=alpha_asym,
    )


class _BaseLearnedQuantumFusionSolver:
    """Shared Track II ``H-CDQ`` equal-weight ``(0.5, 0.5)`` rank-probit fusion solver."""

    def __init__(
        self,
        *,
        core_solver: Any,
        prior_name: str,
        score_field: str,
        default_cache_path: Path,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
    ) -> None:
        self._core = core_solver
        self._prior_name = str(prior_name)
        self._score_field = str(score_field)
        self._prior_cache_path = Path(prior_cache_path) if prior_cache_path is not None else default_cache_path
        self._prior_scores_override = prior_scores_override
        self.metadata = self._build_metadata()

    def _build_metadata(self) -> SolverMetadata:
        raise NotImplementedError

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        t0 = time.perf_counter()
        core_out: SolverOutput = self._core.solve(structure, graph, orthosteric_keys, seed=seed)
        n = len(structure.residues)
        breakdown = dict(core_out.compute_breakdown or {})
        breakdown["core_solver"] = self._core.metadata.solver_name
        breakdown["prior_name"] = self._prior_name

        if n == 0:
            elapsed = max(0.0, time.perf_counter() - t0)
            breakdown["prior_status"] = "empty_structure"
            breakdown["runtime_sec"] = round(elapsed, 6)
            return SolverOutput(
                target_id=core_out.target_id,
                residue_keys=[],
                residue_scores=[],
                connectivity_matrix=core_out.connectivity_matrix,
                block_assignments=core_out.block_assignments,
                compute_breakdown=breakdown,
                metadata=self.metadata,
                runtime_sec=elapsed,
            )

        prior_arr, prior_info = lookup_frozen_prior_scores(
            structure,
            prior_cache_path=self._prior_cache_path,
            score_field=self._score_field,
            prior_scores_override=self._prior_scores_override,
        )
        breakdown.update(prior_info)

        # Graceful R3 / cache-miss / degenerate-prior fallback: exact core scores (0.0 drift!)
        if prior_arr is None or float(np.nanmax(prior_arr) - np.nanmin(prior_arr)) <= 1e-12:
            if prior_arr is not None:
                breakdown["prior_status"] = "constant_prior_physics_fallback"
            elapsed = max(0.0, time.perf_counter() - t0)
            breakdown["fusion_applied"] = False
            breakdown["runtime_sec"] = round(elapsed, 6)
            return SolverOutput(
                target_id=core_out.target_id,
                residue_keys=list(core_out.residue_keys),
                residue_scores=list(core_out.residue_scores),
                connectivity_matrix=core_out.connectivity_matrix,
                block_assignments=core_out.block_assignments,
                compute_breakdown=breakdown,
                metadata=self.metadata,
                runtime_sec=elapsed,
            )

        # Canonical biological ordering guarantees exact SE(3) x S_N invariance (<= 1e-12)
        order = canonical_residue_order(structure)
        inv_order = np.empty(n, dtype=np.int64)
        inv_order[order] = np.arange(n, dtype=np.int64)

        core_c = np.asarray(core_out.residue_scores, dtype=np.float64)[order]
        prior_c = np.asarray(prior_arr, dtype=np.float64)[order]
        surf_mask = _surface_mask_canonical(structure, order)

        fused_c = fuse_channels_rank_probit(
            [core_c, prior_c],
            weights=(0.5, 0.5),
            active_mask=surf_mask,
        )
        fused = np.nan_to_num(fused_c[inv_order], nan=0.0, posinf=0.0, neginf=0.0)

        elapsed = max(0.0, time.perf_counter() - t0)
        breakdown["fusion_applied"] = True
        breakdown["fusion_weights"] = [0.5, 0.5]
        breakdown["prior_mean"] = round(float(np.mean(prior_arr)), 6)
        breakdown["prior_max"] = round(float(np.max(prior_arr)), 6)
        breakdown["runtime_sec"] = round(elapsed, 6)

        return SolverOutput(
            target_id=core_out.target_id,
            residue_keys=list(core_out.residue_keys),
            residue_scores=[float(v) for v in fused.tolist()],
            connectivity_matrix=core_out.connectivity_matrix,
            block_assignments=core_out.block_assignments,
            compute_breakdown=breakdown,
            metadata=self.metadata,
            runtime_sec=elapsed,
        )


def _af2bind_clean_targets() -> tuple[list[str], list[str]]:
    l2l3 = list(get_tier1_leakage_clean_targets().get("af2bind", []))
    strict_l0 = list(get_tier1_strict_l0_clean_targets().get("af2bind", []))
    return l2l3, strict_l0


def _af2bind_checkpoint_sha() -> dict[str, str]:
    return dict(get_verified_checkpoint_sha256().get("af2bind", {}))


def _esmif1_checkpoint_sha() -> dict[str, str]:
    ifsite_sha = get_verified_checkpoint_sha256().get("ifsite", {})
    val = ifsite_sha.get(
        "esm_if1_gvp4_t16_142M_UR50.pt",
        "be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4",
    )
    return {"esm_if1_gvp4_t16_142M_UR50.pt": str(val)}


# ===========================================================================
# PRE-REGISTERED TRACK II H-CDQ SOLVERS (5)
# ===========================================================================


class AF2BindQ1BlindSolver(_BaseLearnedQuantumFusionSolver):
    """Track B ``H-CDQ`` (``5B_Early_FTQC``): equal-weight ``(0.5, 0.5)`` ``AF2BIND`` + ``sqa_q1_roqam_blind``."""

    def __init__(
        self,
        *,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            core_solver=Q1RoqamBlindSolver(),
            prior_name="af2bind",
            score_field="af2bind_prob",
            default_cache_path=DEFAULT_AF2BIND_PRIOR_CACHE,
            prior_cache_path=prior_cache_path,
            prior_scores_override=prior_scores_override,
        )

    def _build_metadata(self) -> SolverMetadata:
        l2l3, strict_l0 = _af2bind_clean_targets()
        return SolverMetadata(
            solver_name="sqa_af2bind_q1_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source=AF2BIND_TRAINING_SOURCE,
            leakage_clean_targets=l2l3,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=dict(self._core.metadata.hardware_provenance or {}),
            hyperparameters={
                "core_solver": "sqa_q1_roqam_blind",
                "prior": "af2bind",
                "fusion": "unit_variance_rank_probit_equal_weight_0p5_0p5",
                "r3_fallback": "exact_quantum_physics_core",
                "n_l2l3_clean_targets": len(l2l3),
                "n_strict_l0_clean_targets": len(strict_l0),
                "checkpoint_sha256": _af2bind_checkpoint_sha(),
            },
            version="1.0.0",
        )


class AF2BindQ4BlindSolver(_BaseLearnedQuantumFusionSolver):
    """Track B ``H-CDQ`` (``5B_Early_FTQC``): equal-weight ``(0.5, 0.5)`` ``AF2BIND`` + ``sqa_q4_dirac_blind``."""

    def __init__(
        self,
        *,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            core_solver=Q4DiracHodgeBlindSolver(),
            prior_name="af2bind",
            score_field="af2bind_prob",
            default_cache_path=DEFAULT_AF2BIND_PRIOR_CACHE,
            prior_cache_path=prior_cache_path,
            prior_scores_override=prior_scores_override,
        )

    def _build_metadata(self) -> SolverMetadata:
        l2l3, strict_l0 = _af2bind_clean_targets()
        return SolverMetadata(
            solver_name="sqa_af2bind_q4_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source=AF2BIND_TRAINING_SOURCE,
            leakage_clean_targets=l2l3,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=dict(self._core.metadata.hardware_provenance or {}),
            hyperparameters={
                "core_solver": "sqa_q4_dirac_blind",
                "prior": "af2bind",
                "fusion": "unit_variance_rank_probit_equal_weight_0p5_0p5",
                "r3_fallback": "exact_quantum_physics_core",
                "n_l2l3_clean_targets": len(l2l3),
                "n_strict_l0_clean_targets": len(strict_l0),
                "checkpoint_sha256": _af2bind_checkpoint_sha(),
            },
            version="1.0.0",
        )


class AF2BindNISQK8BlindSolver(_BaseLearnedQuantumFusionSolver):
    """Track C ``H-CDQ`` (``5A_NISQ``): equal-weight ``(0.5, 0.5)`` ``AF2BIND`` + ``sqa_nisq_hybrid_k8``."""

    def __init__(
        self,
        *,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
        shots_per_circuit: int = 4096,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
    ) -> None:
        core = NISQHybridChiralK8Solver(
            shots_per_circuit=shots_per_circuit,
            p2_error=p2_error,
            p_ro=p_ro,
            trotter_steps=trotter_steps,
        )
        super().__init__(
            core_solver=core,
            prior_name="af2bind",
            score_field="af2bind_prob",
            default_cache_path=DEFAULT_AF2BIND_PRIOR_CACHE,
            prior_cache_path=prior_cache_path,
            prior_scores_override=prior_scores_override,
        )

    def _build_metadata(self) -> SolverMetadata:
        l2l3, strict_l0 = _af2bind_clean_targets()
        return SolverMetadata(
            solver_name="sqa_af2bind_nisq_k8_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source=AF2BIND_TRAINING_SOURCE,
            leakage_clean_targets=l2l3,
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="density_matrix",
            coarsening_regime="custom_coarse",
            coarsening_k_blocks=8,
            hardware_tier="5A_NISQ",
            hardware_provenance=dict(self._core.metadata.hardware_provenance or {}),
            hyperparameters={
                "core_solver": "sqa_nisq_hybrid_k8",
                "prior": "af2bind",
                "k_blocks": 8,
                "fusion": "unit_variance_rank_probit_equal_weight_0p5_0p5",
                "r3_fallback": "exact_nisq_hybrid_physics_core",
                "n_l2l3_clean_targets": len(l2l3),
                "n_strict_l0_clean_targets": len(strict_l0),
                "checkpoint_sha256": _af2bind_checkpoint_sha(),
            },
            version="1.0.0",
        )

    def build_premeasurement_artifact(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> PreMeasurementArtifact:
        """Delegate Stage-1 deterministic ``5A_NISQ`` compiled-circuit artifact to ``NISQHybridChiralK8Solver``."""
        return self._core.build_premeasurement_artifact(structure, graph, orthosteric_keys, seed=seed)


class AF2BindQ1SeededSolver(_BaseLearnedQuantumFusionSolver):
    """Track B ``H-CDQ`` (``5B_Early_FTQC``): equal-weight ``(0.5, 0.5)`` ``AF2BIND`` + ``sqa_q1_roqam_seeded``."""

    def __init__(
        self,
        *,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            core_solver=Q1RoqamSeededSolver(),
            prior_name="af2bind",
            score_field="af2bind_prob",
            default_cache_path=DEFAULT_AF2BIND_PRIOR_CACHE,
            prior_cache_path=prior_cache_path,
            prior_scores_override=prior_scores_override,
        )

    def _build_metadata(self) -> SolverMetadata:
        l2l3, strict_l0 = _af2bind_clean_targets()
        return SolverMetadata(
            solver_name="sqa_af2bind_q1_seeded",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source=AF2BIND_TRAINING_SOURCE,
            leakage_clean_targets=l2l3,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=dict(self._core.metadata.hardware_provenance or {}),
            hyperparameters={
                "core_solver": "sqa_q1_roqam_seeded",
                "prior": "af2bind",
                "fusion": "unit_variance_rank_probit_equal_weight_0p5_0p5",
                "homomer_symmetry_union": True,
                "r3_fallback": "exact_quantum_physics_core",
                "n_l2l3_clean_targets": len(l2l3),
                "n_strict_l0_clean_targets": len(strict_l0),
                "checkpoint_sha256": _af2bind_checkpoint_sha(),
            },
            version="1.0.0",
        )


class ESMIF1Q1BlindSolver(_BaseLearnedQuantumFusionSolver):
    """Track B ``H-CDQ`` auxiliary self-supervised frustration ablation: ``ESM-IF1`` + ``sqa_q1_roqam_blind``.

    Mandatory leakage disclosure: under conservative CATH v4.3.0 + 12M AlphaFoldDB/UniRef50
    auditing, ``L2/L3-clean = 1/27`` (``6Y2E_7AGA_LZE``) and ``Strict-L0 = 0/27`` (``3/27``
    CATH-4.3 full experimental; ``10/27`` CATH-4.3 S40 only). Co-report strictly as an
    auxiliary self-supervised inverse-folding frustration ablation, never as a ``Strict-L0`` claim.
    """

    def __init__(
        self,
        *,
        prior_cache_path: str | Path | None = None,
        prior_scores_override: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            core_solver=Q1RoqamBlindSolver(),
            prior_name="esmif1",
            score_field="nll_frustration",
            default_cache_path=DEFAULT_ESMIF1_PRIOR_CACHE,
            prior_cache_path=prior_cache_path,
            prior_scores_override=prior_scores_override,
        )

    def _build_metadata(self) -> SolverMetadata:
        return SolverMetadata(
            solver_name="sqa_esmif1_q1_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source=ESMIF1_TRAINING_SOURCE,
            leakage_clean_targets=list(ESMIF1_CONSERVATIVE_L2L3_TARGETS),
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=dict(self._core.metadata.hardware_provenance or {}),
            hyperparameters={
                "core_solver": "sqa_q1_roqam_blind",
                "prior": "esmif1_nll_frustration",
                "ablation_role": "auxiliary_self_supervised_frustration_ablation_only",
                "fusion": "unit_variance_rank_probit_equal_weight_0p5_0p5",
                "r3_fallback": "exact_quantum_physics_core",
                "n_l2l3_clean_conservative": 1,
                "n_l2l3_clean_cath43_full": 3,
                "n_l2l3_clean_cath43_s40": 10,
                "n_strict_l0_clean_targets": 0,
                "checkpoint_sha256": _esmif1_checkpoint_sha(),
            },
            version="1.0.0",
        )


ALL_TRACK2_SOLVER_CLASSES: tuple[type[Any], ...] = (
    AF2BindQ1BlindSolver,
    AF2BindQ4BlindSolver,
    AF2BindNISQK8BlindSolver,
    AF2BindQ1SeededSolver,
    ESMIF1Q1BlindSolver,
)

__all__ = [
    "AF2BIND_TRAINING_SOURCE",
    "ALL_TRACK2_SOLVER_CLASSES",
    "DEFAULT_AF2BIND_PRIOR_CACHE",
    "DEFAULT_ESMIF1_PRIOR_CACHE",
    "ESMIF1_CONSERVATIVE_L2L3_TARGETS",
    "ESMIF1_TRAINING_SOURCE",
    "AF2BindNISQK8BlindSolver",
    "AF2BindQ1BlindSolver",
    "AF2BindQ1SeededSolver",
    "AF2BindQ4BlindSolver",
    "ESMIF1Q1BlindSolver",
    "lookup_frozen_prior_scores",
]
