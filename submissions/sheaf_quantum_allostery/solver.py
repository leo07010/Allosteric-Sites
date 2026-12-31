"""Pre-registered Track I pure-physics and quantum AllostericSolver implementations.

Implements all 19 zero-free-parameter solvers adhering strictly to
``evalpipe.contract.AllostericSolver`` (``evalpipe 0.6.1`` / Protocol v3.5):

Isolated Components (9):
  1. ``PSLCavityOnlySolver`` (``sqa_psl_cavity``, ``classical``)
  2. ``CavityEnclosureOnlySolver`` (``sqa_cav_enclosure``, ``classical``)
  3. ``HingeGlobalOnlySolver`` (``sqa_hinge_global``, ``classical``, smooth single-band ``C_th`` ``H_global``)
  4. ``HingeLogdetOnlySolver`` (``sqa_hinge_logdet``, ``classical``)
  5. ``VosselDynOnlyBlindSolver`` (``sqa_vossel_dyn_only``, ``classical``, CGF selective leverage)
  6. ``Q1RoqamDynOnlyBlindSolver`` (``sqa_q1_dyn_only``, ``quantum``, ``5B_Early_FTQC``)
  7. ``Q2ChiralDynOnlyBlindSolver`` (``sqa_q2_dyn_only``, ``quantum``, ``5B_Early_FTQC``, Const. B)
  8. ``Q2ChiralConstADynOnlyBlindSolver`` (``sqa_q2a_dyn_only``, ``quantum``, ``5B_Early_FTQC``, Const. A)
  9. ``Q4DiracDynOnlyBlindSolver`` (``sqa_q4_dyn_only``, ``quantum``, ``5B_Early_FTQC``)

Zero-Free-Parameter Unit-Variance Rank-Probit Fusions (10):
  10. ``LocalSheafCavitySolver`` (``sqa_local_sheaf_cav``, ``H-CC``)
  11. ``PSLHingeBlindSolver`` (``sqa_psl_hinge_blind``, ``H-CC``)
  12. ``LocalHingeBlindSolver`` (``sqa_local_hinge_blind``, ``H-CC``)
  13. ``VosselLeverBlindSolver`` (``sqa_vossel_blind``, ``H-CC``, Bayesian active-site marginalization)
  14. ``VosselLeverSeededSolver`` (``sqa_vossel_seeded``, ``H-CC``)
  15. ``Q1RoqamBlindSolver`` (``sqa_q1_roqam_blind``, ``H-CQ``, ``5B_Early_FTQC``)
  16. ``Q1RoqamSeededSolver`` (``sqa_q1_roqam_seeded``, ``H-CQ``, ``5B_Early_FTQC``)
  17. ``Q2ChiralQiiBlindSolver`` (``sqa_q2_chiral_blind``, ``H-CQ``, ``5B_Early_FTQC``)
  18. ``Q2ChiralQiiSeededSolver`` (``sqa_q2_chiral_seeded``, ``H-CQ``, ``5B_Early_FTQC``)
  19. ``Q4DiracHodgeBlindSolver`` (``sqa_q4_dirac_blind``, ``H-CQ``, ``5B_Early_FTQC``)
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from sheaf_quantum_allostery.constants import compute_positive_ww_stalk
    from sheaf_quantum_allostery.elastic_backbone import (
        build_h_aniso_protein,
        canonical_residue_order,
        compute_hingelog_scores,
        decompose_elastic_modes,
    )
    from sheaf_quantum_allostery.local_sheaf import (
        blind_bayesian_cavity_leverage,
        blind_cgf_selective_leverage,
        compute_accessible_surface_mask,
        compute_ca_directional_asymmetry,
        compute_cavity_enclosure,
        compute_psl_cavity_features,
        expand_homomeric_orthosteric_union,
        fuse_channels_rank_probit,
        rank_probit_unit_var,
        residualize_psl_by_burial,
        seeded_heteroscedastic_readout,
    )
    from sheaf_quantum_allostery.propagators import (
        build_weighted_dirac_hodge_2complex,
        compute_q1_roqam_propagator,
        compute_q2_chiral_propagator,
        compute_vossel_lever_propagator,
        estimate_q1_ftqc_provenance,
        estimate_q2_ftqc_provenance,
        estimate_q4_ftqc_provenance,
    )
else:
    from .constants import compute_positive_ww_stalk
    from .elastic_backbone import (
        build_h_aniso_protein,
        canonical_residue_order,
        compute_hingelog_scores,
        decompose_elastic_modes,
    )
    from .local_sheaf import (
        blind_bayesian_cavity_leverage,
        blind_cgf_selective_leverage,
        compute_accessible_surface_mask,
        compute_ca_directional_asymmetry,
        compute_cavity_enclosure,
        compute_psl_cavity_features,
        expand_homomeric_orthosteric_union,
        fuse_channels_rank_probit,
        rank_probit_unit_var,
        residualize_psl_by_burial,
        seeded_heteroscedastic_readout,
    )
    from .propagators import (
        build_weighted_dirac_hodge_2complex,
        compute_q1_roqam_propagator,
        compute_q2_chiral_propagator,
        compute_vossel_lever_propagator,
        estimate_q1_ftqc_provenance,
        estimate_q2_ftqc_provenance,
        estimate_q4_ftqc_provenance,
    )


def _canonicalize_inputs(
    structure: CleanedStructure,
    graph: GraphBundle,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray, np.ndarray]:
    """Reorder ``structure`` and ``graph`` into canonical biological residue order.

    Guarantees strict permutation invariance across LAPACK/ARPACK routines and
    enforces zero access to side-chain heavy atoms, C-beta, or rSASA at Tier R3.
    """
    n = len(structure.residues)
    order = canonical_residue_order(structure)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)

    if n <= 1:
        return structure, graph, order, inv_order

    idx_list = order.tolist()
    residues_c = [structure.residues[i] for i in idx_list]
    key_to_idx_c = {res.key: new_i for new_i, res in enumerate(residues_c)}
    ca_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]

    if structure.resolution_tier == ResolutionTier.R3:
        heavy_c: list[list[tuple[str, str, np.ndarray]]] = [[] for _ in range(n)]
        cb_c = ca_c.copy()
        rsasa_c = np.zeros(n, dtype=np.float64)
    else:
        heavy_c = [structure.heavy_atoms_by_idx[i] for i in idx_list]
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        rsasa_c = np.asarray(structure.rsasa_array, dtype=np.float64)[order]

    ix = np.ix_(order, order)
    struct_c = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=residues_c,
        ca_coords=ca_c,
        cb_coords=cb_c,
        rsasa_array=rsasa_c,
        ca_neighbors_10a_array=np.asarray(structure.ca_neighbors_10a_array, dtype=np.int32)[order],
        z_b_array=np.asarray(structure.z_b_array, dtype=np.float64)[order],
        ca_dmat=np.asarray(structure.ca_dmat, dtype=np.float64)[ix],
        key_to_idx=key_to_idx_c,
        heavy_atoms_by_idx=heavy_c,
    )
    graph_c = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=np.asarray(graph.backbone_mask, dtype=bool)[ix],
        noncovalent_mask=np.asarray(graph.noncovalent_mask, dtype=bool)[ix],
        eps_matrix=np.asarray(graph.eps_matrix, dtype=np.float64)[ix],
        weight_matrix=np.asarray(graph.weight_matrix, dtype=np.float64)[ix],
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )
    return struct_c, graph_c, order, inv_order


def _resolve_ortho_indices(structure: CleanedStructure, orthosteric_keys: Sequence[str]) -> list[int]:
    n = len(structure.residues)
    out: list[int] = []
    for key in orthosteric_keys:
        idx = structure.key_to_idx.get(key)
        if idx is not None and 0 <= idx < n:
            out.append(int(idx))
    return sorted(set(out))


def _compute_burial_and_mask(
    structure: CleanedStructure,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(nbr10, alpha_asym, b_iso, surf_mask)`` with tier-aware pocket-wall protection."""
    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    nbr10, alpha_asym, b_iso = compute_ca_directional_asymmetry(ca)
    surf_mask = compute_accessible_surface_mask(
        nbr10,
        ca_coords=ca,
        rsasa=structure.rsasa_array,
        resolution_tier=structure.resolution_tier,
        alpha_asym=alpha_asym,
    )
    return nbr10, alpha_asym, b_iso, surf_mask


def _compute_local_sheaf_cavity_channels(structure: CleanedStructure) -> dict[str, Any]:
    """Compute Module A1 channels: ``b_iso``-residualized PSL-Cavity, HSE-Overhang ``S_cav``, and fusion."""
    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    nbr10, alpha_asym, b_iso, surf_mask = _compute_burial_and_mask(structure)
    comps = [r.comp for r in structure.residues]
    q_stalk = compute_positive_ww_stalk(comps)
    psl_feats = compute_psl_cavity_features(ca, q_stalk)
    psl_resid = residualize_psl_by_burial(psl_feats["psl_score"], b_iso, active_mask=surf_mask)
    cav_feats = compute_cavity_enclosure(ca)
    s_cav = cav_feats["S_cav"]
    local_sheaf_cav = fuse_channels_rank_probit([psl_resid, s_cav], active_mask=surf_mask)
    z_local_unit, _ = rank_probit_unit_var(local_sheaf_cav, active_mask=surf_mask)
    info = {
        "psl_zero_frac": float(np.mean(psl_feats["psl_score"] <= 0.0)) if psl_feats["psl_score"].size > 0 else 0.0,
        "n_surface_active": int(np.sum(surf_mask)),
        "mean_s_cav": float(np.mean(s_cav)) if s_cav.size > 0 else 0.0,
    }
    return {
        "psl_resid": psl_resid,
        "S_cav": s_cav,
        "local_sheaf_cav": local_sheaf_cav,
        "z_local_unit": z_local_unit,
        "nbr10": nbr10,
        "alpha_asym": alpha_asym,
        "b_iso": b_iso,
        "surf_mask": surf_mask,
        "info": info,
    }


def compute_local_cavity_and_hinge_bundle(
    structure: CleanedStructure,
    graph: GraphBundle,
) -> dict[str, Any]:
    """Compute canonicalized Module A1 (Local Sheaf-Cavity) + Module B1 (smooth single-band ``C_th`` ``H_global``) bundle.

    Shared by Track I fusions and NISQ-hybrid solvers so zero local/hinge code is duplicated.
    """
    struct_c, graph_c, order, inv_order = _canonicalize_inputs(structure, graph)
    loc = _compute_local_sheaf_cavity_channels(struct_c)
    system = build_h_aniso_protein(struct_c, graph_c)
    decomp = decompose_elastic_modes(system, struct_c.ca_coords)
    hinge = compute_hingelog_scores(struct_c.ca_coords, system, decomp, compute_logdet=False)
    return {
        "struct_c": struct_c,
        "graph_c": graph_c,
        "order": order,
        "inv_order": inv_order,
        "system": system,
        "decomp": decomp,
        "hinge": hinge,
        "hinge_band": hinge["global_log"],
        **loc,
    }


def _finalize_output(
    structure: CleanedStructure,
    scores_c: np.ndarray,
    cmat_c: np.ndarray | None,
    inv_order: np.ndarray,
    metadata: SolverMetadata,
    t0: float,
    breakdown: dict[str, Any],
) -> SolverOutput:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        elapsed = max(0.0, time.perf_counter() - t0)
        breakdown["runtime_sec"] = round(elapsed, 6)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[],
            residue_scores=[],
            connectivity_matrix=[] if cmat_c is not None else None,
            compute_breakdown=breakdown,
            metadata=metadata,
            runtime_sec=elapsed,
        )

    scores = np.nan_to_num(scores_c[inv_order], nan=0.0, posinf=0.0, neginf=0.0)
    cmat_list: list[list[float]] | None = None
    if cmat_c is not None:
        cmat = np.nan_to_num(cmat_c[np.ix_(inv_order, inv_order)], nan=0.0, posinf=0.0, neginf=0.0)
        cmat = 0.5 * (cmat + cmat.T)
        np.fill_diagonal(cmat, 0.0)
        cmat_list = [[float(v) for v in row] for row in cmat.tolist()]

    elapsed = max(0.0, time.perf_counter() - t0)
    breakdown["runtime_sec"] = round(elapsed, 6)
    return SolverOutput(
        target_id=structure.pdb_id,
        residue_keys=keys,
        residue_scores=[float(x) for x in scores.tolist()],
        connectivity_matrix=cmat_list,
        compute_breakdown=breakdown,
        metadata=metadata,
        runtime_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# Representative 5B_Early_FTQC Hardware Provenance Builders (N = 700, |E| = 2790)
# ---------------------------------------------------------------------------
def _rep_q1_provenance() -> dict[str, Any]:
    return estimate_q1_ftqc_provenance(700, 2790)


def _rep_q2_provenance() -> dict[str, Any]:
    return estimate_q2_ftqc_provenance(700, 2790)


def _rep_q4_provenance() -> dict[str, Any]:
    return estimate_q4_ftqc_provenance(700, 2790, 4200)


# ===========================================================================
# ISOLATED COMPONENT SOLVERS (9)
# ===========================================================================
class PSLCavityOnlySolver:
    """Isolated C-alpha-native isotropic-burial-residualized PSL-Cavity solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_psl_cavity",
            family="sheaf_quantum_allostery",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "component": "psl_cavity_only",
                "radii_A": [6.0, 9.0, 12.0],
                "stalk_range": [0.25, 2.00],
                "burial_residualization": "nw_1d_b_iso",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, _, _, inv_order = _canonicalize_inputs(structure, graph)
        loc = _compute_local_sheaf_cavity_channels(struct_c)
        scores_c, _ = rank_probit_unit_var(loc["psl_resid"], active_mask=loc["surf_mask"])
        breakdown = {"resolution_tier": struct_c.resolution_tier.value, **loc["info"]}
        return _finalize_output(structure, scores_c, None, inv_order, self.metadata, t0, breakdown)


class CavityEnclosureOnlySolver:
    """Isolated analytical ``O(3) x S_N`` HSE-Overhang directional cavity enclosure solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_cav_enclosure",
            family="sheaf_quantum_allostery",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "component": "hse_overhang_cavity_enclosure_only",
                "wall_shell_A": [6.0, 14.0],
                "mass_radius_A": 12.0,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, _, _, inv_order = _canonicalize_inputs(structure, graph)
        _, _, _, surf_mask = _compute_burial_and_mask(struct_c)
        cav = compute_cavity_enclosure(struct_c.ca_coords)
        scores_c, _ = rank_probit_unit_var(cav["S_cav"], active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n_surface_active": int(np.sum(surf_mask)),
            "mean_s_cav": float(np.mean(cav["S_cav"])) if cav["S_cav"].size > 0 else 0.0,
        }
        return _finalize_output(structure, scores_c, None, inv_order, self.metadata, t0, breakdown)


class HingeGlobalOnlySolver:
    """Isolated ``O(d_g)``-invariant smooth single-band ``C_th`` hinge susceptibility solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_hinge_global",
            family="sheaf_quantum_allostery",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "component": "hinge_global_smooth_c_th",
                "n_bands": 1,
                "anti_parallel_power": 4,
                "thermal_frac": 0.99,
                "mode_direct_c0": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        decomp = decompose_elastic_modes(system, struct_c.ca_coords)
        hinge = compute_hingelog_scores(struct_c.ca_coords, system, decomp, compute_logdet=False)
        _, _, _, surf_mask = _compute_burial_and_mask(struct_c)
        scores_c, _ = rank_probit_unit_var(hinge["global_log"], active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n_edges": system.n_edges,
            "n_zero_modes": hinge["n_zero_modes"],
            "n_eff_modes_global": hinge["n_eff_modes_global"],
            "n_bands": hinge["n_bands"],
            "captured_weight_global": hinge["captured_weight_global"],
        }
        return _finalize_output(structure, scores_c, None, inv_order, self.metadata, t0, breakdown)


class HingeLogdetOnlySolver:
    """Isolated mode-resolved multiplet ``H_logdet`` ablation solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_hinge_logdet",
            family="sheaf_quantum_allostery",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "component": "hinge_logdet_ablation",
                "thermal_frac": 0.99,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        decomp = decompose_elastic_modes(system, struct_c.ca_coords)
        hinge = compute_hingelog_scores(struct_c.ca_coords, system, decomp, compute_logdet=True)
        _, _, _, surf_mask = _compute_burial_and_mask(struct_c)
        scores_c, _ = rank_probit_unit_var(hinge["repaired_logdet"], active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n_edges": system.n_edges,
            "n_zero_modes": hinge["n_zero_modes"],
            "n_eff_modes_logdet": hinge["n_eff_modes_logdet"],
        }
        return _finalize_output(structure, scores_c, None, inv_order, self.metadata, t0, breakdown)


class VosselDynOnlyBlindSolver:
    """Isolated free-protein Vossel Eq. (2.4) KKT Schur Lever blind dynamics solver (CGF selective leverage)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_vossel_dyn_only",
            family="sheaf_quantum_allostery",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "component": "vossel_free_kkt_dyn_only",
                "readout": "blind_cgf_selective_leverage",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        decomp = decompose_elastic_modes(system, struct_c.ca_coords)
        vos = compute_vossel_lever_propagator(system, struct_c.ca_coords, decomp=decomp)
        _, _, b_iso, surf_mask = _compute_burial_and_mask(struct_c)
        dyn_raw = blind_cgf_selective_leverage(vos["C_vossel"], struct_c.ca_dmat, b_iso)
        scores_c, _ = rank_probit_unit_var(dyn_raw, active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n_edges": system.n_edges,
            "n_modes_used": vos["n_modes_used"],
            "nonreciprocity_ratio": vos["nonreciprocity_ratio"],
        }
        return _finalize_output(structure, scores_c, vos["C_vossel"], inv_order, self.metadata, t0, breakdown)


class Q1RoqamDynOnlyBlindSolver:
    """Isolated ``U_nz``-projected underdamped bimodal 12-frequency ``Q1`` ROQAM blind solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_q1_dyn_only",
            family="sheaf_quantum_allostery",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q1_provenance(),
            hyperparameters={
                "component": "q1_roqam_dyn_only",
                "n_freqs": 12,
                "gamma_floor_factor": 1e-4,
                "readout": "blind_cgf_selective_leverage",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        decomp = decompose_elastic_modes(system, struct_c.ca_coords)
        q1 = compute_q1_roqam_propagator(system, struct_c, decomp=decomp)
        _, _, b_iso, surf_mask = _compute_burial_and_mask(struct_c)
        dyn_raw = blind_cgf_selective_leverage(q1["C_q1"], struct_c.ca_dmat, b_iso)
        scores_c, _ = rank_probit_unit_var(dyn_raw, active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n_edges": system.n_edges,
            "Q_mode_7": q1["Q_mode_7"],
            "max_u0_leak": q1["max_u0_leak"],
            "hardware_provenance": q1["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q1["C_q1"], inv_order, self.metadata, t0, breakdown)


class Q2ChiralDynOnlyBlindSolver:
    """Isolated Hermitian Chiral 1-Cochain CTQW + ``QII``/``QII_asym`` blind solver (Construction B default)."""

    def __init__(self, *, construction: str = "B", solver_name: str | None = None) -> None:
        self.construction = construction
        resolved_name = solver_name or ("sqa_q2_dyn_only" if construction == "B" else "sqa_q2a_dyn_only")
        self.metadata = SolverMetadata(
            solver_name=resolved_name,
            family="sheaf_quantum_allostery",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q2_provenance(),
            hyperparameters={
                "component": "q2_chiral_ctqw_dyn_only",
                "construction": construction,
                "t_eval": 1.5,
                "readout": "blind_cgf_selective_leverage",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        q2 = compute_q2_chiral_propagator(system, struct_c, construction=self.construction)
        _, _, b_iso, surf_mask = _compute_burial_and_mask(struct_c)
        dyn_raw = blind_cgf_selective_leverage(q2["C_q2"], struct_c.ca_dmat, b_iso)
        scores_c, _ = rank_probit_unit_var(dyn_raw, active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "construction": self.construction,
            "max_reciprocity_asymmetry": q2["max_reciprocity_asymmetry"],
            "qii_asym_max": q2["qii_asym_max"],
            "hardware_provenance": q2["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q2["C_q2"], inv_order, self.metadata, t0, breakdown)


class Q2ChiralConstADynOnlyBlindSolver(Q2ChiralDynOnlyBlindSolver):
    """Isolated ``O(3) x S_N`` Construction A chiral 1-cochain CTQW blind solver."""

    def __init__(self) -> None:
        super().__init__(construction="A", solver_name="sqa_q2a_dyn_only")


class Q4DiracDynOnlyBlindSolver:
    """Isolated dimensionless 2-complex Dirac-Hodge harmonic + Calmon curl bandpass blind solver."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_q4_dyn_only",
            family="sheaf_quantum_allostery",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q4_provenance(),
            hyperparameters={
                "component": "q4_dirac_hodge_dyn_only",
                "max_edge_dist_A": 7.0,
                "calmon_curl_bandpass": True,
                "readout": "blind_cgf_selective_leverage",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_h_aniso_protein(struct_c, graph_c)
        q4 = build_weighted_dirac_hodge_2complex(struct_c.ca_coords, system.edge_u, system.edge_v, system.edge_k)
        _, _, b_iso, surf_mask = _compute_burial_and_mask(struct_c)
        dist_lev = blind_cgf_selective_leverage(q4["C_q4"], struct_c.ca_dmat, b_iso)
        scores_c = fuse_channels_rank_probit([q4["vertex_score"], dist_lev], active_mask=surf_mask)
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            "n1_edges": q4["n1_edges"],
            "n2_triangles": q4["n2_triangles"],
            "beta_1_harmonic_dim": q4["beta_1_harmonic_dim"],
            "scalar_B1_B2_fro_norm": q4["scalar_B1_B2_fro_norm"],
            "hardware_provenance": q4["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q4["C_q4"], inv_order, self.metadata, t0, breakdown)


# ===========================================================================
# ZERO-FREE-PARAMETER RANK-PROBIT FUSION SOLVERS (10)
# ===========================================================================
class LocalSheafCavitySolver:
    """Module A1 ``H-CC`` equal-weight fusion: ``PSL-Cavity`` (``b_iso``-resid) + HSE-Overhang ``S_cav``."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_local_sheaf_cav",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "channels": ["psl_cavity_b_iso", "hse_overhang_s_cav"],
                "fusion": "unit_variance_rank_probit_equal_weight",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, _, _, inv_order = _canonicalize_inputs(structure, graph)
        loc = _compute_local_sheaf_cavity_channels(struct_c)
        breakdown = {"resolution_tier": struct_c.resolution_tier.value, **loc["info"]}
        return _finalize_output(structure, loc["local_sheaf_cav"], None, inv_order, self.metadata, t0, breakdown)


class PSLHingeBlindSolver:
    """Two-channel ``H-CC`` equal-weight rank-probit fusion of ``PSL-Cavity`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_psl_hinge_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "channels": ["psl_cavity", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        scores_c = fuse_channels_rank_probit(
            [bundle["psl_resid"], bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": bundle["struct_c"].resolution_tier.value,
            **bundle["info"],
            "n_eff_modes_global": bundle["hinge"]["n_eff_modes_global"],
        }
        return _finalize_output(structure, scores_c, None, bundle["inv_order"], self.metadata, t0, breakdown)


class LocalHingeBlindSolver:
    """Two-channel ``H-CC`` equal-weight fusion: ``Local Sheaf-Cavity`` (A1) + ``H_global`` (``C_th``, B1)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_local_hinge_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "channels": ["local_sheaf_cav", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": bundle["struct_c"].resolution_tier.value,
            **bundle["info"],
            "n_eff_modes_global": bundle["hinge"]["n_eff_modes_global"],
        }
        return _finalize_output(structure, scores_c, None, bundle["inv_order"], self.metadata, t0, breakdown)


class VosselLeverBlindSolver:
    """Three-channel ``H-CC`` fusion: ``Local Sheaf-Cavity`` + ``Vossel Bayesian Blind`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_vossel_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "channels": ["local_sheaf_cav", "vossel_free_kkt_bayesian_blind", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        vos = compute_vossel_lever_propagator(bundle["system"], struct_c.ca_coords, decomp=bundle["decomp"])
        dyn_raw = blind_bayesian_cavity_leverage(
            vos["C_vossel"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"]
        )
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "n_eff_modes_global": bundle["hinge"]["n_eff_modes_global"],
            "nonreciprocity_ratio": vos["nonreciprocity_ratio"],
        }
        return _finalize_output(structure, scores_c, vos["C_vossel"], bundle["inv_order"], self.metadata, t0, breakdown)


class VosselLeverSeededSolver:
    """Three-channel ``H-CC`` fusion: ``Local Sheaf-Cavity`` + ``Vossel Seeded`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_vossel_seeded",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            hyperparameters={
                "channels": ["local_sheaf_cav", "vossel_free_kkt_seeded", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
                "homomer_symmetry_union": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        ortho_base = _resolve_ortho_indices(struct_c, orthosteric_keys)
        ortho_sym = expand_homomeric_orthosteric_union(struct_c, ortho_base)

        vos = compute_vossel_lever_propagator(
            bundle["system"], struct_c.ca_coords, decomp=bundle["decomp"], ortho_indices=ortho_sym
        )
        if ortho_sym:
            dyn_raw = seeded_heteroscedastic_readout(vos["seeded_raw"], struct_c.ca_dmat, bundle["b_iso"], ortho_sym)
        else:
            dyn_raw = blind_bayesian_cavity_leverage(
                vos["C_vossel"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"]
            )
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "n_ortho_input": len(ortho_base),
            "n_ortho_sym_union": len(ortho_sym),
            "nonreciprocity_ratio": vos["nonreciprocity_ratio"],
        }
        return _finalize_output(structure, scores_c, vos["C_vossel"], bundle["inv_order"], self.metadata, t0, breakdown)


class Q1RoqamBlindSolver:
    """Three-channel ``H-CQ`` fusion: ``Local Sheaf-Cavity`` + ``Q1 ROQAM Bayesian Blind`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_q1_roqam_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q1_provenance(),
            hyperparameters={
                "channels": ["local_sheaf_cav", "q1_roqam_bayesian_blind", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
                "n_freqs": 12,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        q1 = compute_q1_roqam_propagator(bundle["system"], struct_c, decomp=bundle["decomp"])
        dyn_raw = blind_bayesian_cavity_leverage(q1["C_q1"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"])
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "Q_mode_7": q1["Q_mode_7"],
            "max_u0_leak": q1["max_u0_leak"],
            "hardware_provenance": q1["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q1["C_q1"], bundle["inv_order"], self.metadata, t0, breakdown)


class Q1RoqamSeededSolver:
    """Three-channel ``H-CQ`` fusion: ``Local Sheaf-Cavity`` + ``Q1 ROQAM Seeded`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_q1_roqam_seeded",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q1_provenance(),
            hyperparameters={
                "channels": ["local_sheaf_cav", "q1_roqam_seeded", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
                "homomer_symmetry_union": True,
                "n_freqs": 12,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        ortho_base = _resolve_ortho_indices(struct_c, orthosteric_keys)
        ortho_sym = expand_homomeric_orthosteric_union(struct_c, ortho_base)

        q1 = compute_q1_roqam_propagator(bundle["system"], struct_c, decomp=bundle["decomp"])
        if ortho_sym:
            raw_seed = np.mean(q1["C_q1"][:, ortho_sym], axis=1)
            dyn_raw = seeded_heteroscedastic_readout(raw_seed, struct_c.ca_dmat, bundle["b_iso"], ortho_sym)
        else:
            dyn_raw = blind_bayesian_cavity_leverage(
                q1["C_q1"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"]
            )
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "n_ortho_input": len(ortho_base),
            "n_ortho_sym_union": len(ortho_sym),
            "Q_mode_7": q1["Q_mode_7"],
            "max_u0_leak": q1["max_u0_leak"],
            "hardware_provenance": q1["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q1["C_q1"], bundle["inv_order"], self.metadata, t0, breakdown)


class Q2ChiralQiiBlindSolver:
    """Three-channel ``H-CQ`` fusion: ``Local Sheaf-Cavity`` + ``Q2 Chiral Bayesian Blind`` + ``H_global`` (``C_th``)."""

    def __init__(self, *, construction: str = "B") -> None:
        self.construction = construction
        self.metadata = SolverMetadata(
            solver_name="sqa_q2_chiral_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q2_provenance(),
            hyperparameters={
                "channels": ["local_sheaf_cav", "q2_chiral_qii_bayesian_blind", "hinge_band"],
                "construction": construction,
                "fusion": "unit_variance_rank_probit_equal_weight",
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        q2 = compute_q2_chiral_propagator(bundle["system"], struct_c, construction=self.construction)
        dyn_raw = blind_bayesian_cavity_leverage(q2["C_q2"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"])
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "construction": self.construction,
            "max_reciprocity_asymmetry": q2["max_reciprocity_asymmetry"],
            "qii_asym_max": q2["qii_asym_max"],
            "hardware_provenance": q2["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q2["C_q2"], bundle["inv_order"], self.metadata, t0, breakdown)


class Q2ChiralQiiSeededSolver:
    """Three-channel ``H-CQ`` fusion: ``Local Sheaf-Cavity`` + ``Q2 Chiral Seeded`` + ``H_global`` (``C_th``)."""

    def __init__(self, *, construction: str = "B") -> None:
        self.construction = construction
        self.metadata = SolverMetadata(
            solver_name="sqa_q2_chiral_seeded",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q2_provenance(),
            hyperparameters={
                "channels": ["local_sheaf_cav", "q2_chiral_qii_seeded", "hinge_band"],
                "construction": construction,
                "fusion": "unit_variance_rank_probit_equal_weight",
                "homomer_symmetry_union": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        ortho_base = _resolve_ortho_indices(struct_c, orthosteric_keys)
        ortho_sym = expand_homomeric_orthosteric_union(struct_c, ortho_base)

        q2 = compute_q2_chiral_propagator(
            bundle["system"], struct_c, construction=self.construction, ortho_indices=ortho_sym
        )
        if ortho_sym:
            dyn_raw = seeded_heteroscedastic_readout(q2["seeded_raw"], struct_c.ca_dmat, bundle["b_iso"], ortho_sym)
        else:
            dyn_raw = blind_bayesian_cavity_leverage(
                q2["C_q2"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"]
            )
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_raw, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "n_ortho_input": len(ortho_base),
            "n_ortho_sym_union": len(ortho_sym),
            "construction": self.construction,
            "max_reciprocity_asymmetry": q2["max_reciprocity_asymmetry"],
            "qii_asym_max": q2["qii_asym_max"],
            "hardware_provenance": q2["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q2["C_q2"], bundle["inv_order"], self.metadata, t0, breakdown)


class Q4DiracHodgeBlindSolver:
    """Three-channel ``H-CQ`` fusion: ``Local Sheaf-Cavity`` + ``Q4 Dirac-Hodge Bayesian Blind`` + ``H_global`` (``C_th``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="sqa_q4_dirac_blind",
            family="sheaf_quantum_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            hardware_tier="5B_Early_FTQC",
            hardware_provenance=_rep_q4_provenance(),
            hyperparameters={
                "channels": ["local_sheaf_cav", "q4_dirac_hodge_bayesian_blind", "hinge_band"],
                "fusion": "unit_variance_rank_probit_equal_weight",
                "calmon_curl_bandpass": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        system = bundle["system"]
        q4 = build_weighted_dirac_hodge_2complex(struct_c.ca_coords, system.edge_u, system.edge_v, system.edge_k)
        dist_lev = blind_bayesian_cavity_leverage(q4["C_q4"], struct_c.ca_dmat, bundle["b_iso"], bundle["z_local_unit"])
        q4_dyn = fuse_channels_rank_probit([q4["vertex_score"], dist_lev], active_mask=bundle["surf_mask"])
        scores_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], q4_dyn, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        breakdown = {
            "resolution_tier": struct_c.resolution_tier.value,
            **bundle["info"],
            "n1_edges": q4["n1_edges"],
            "n2_triangles": q4["n2_triangles"],
            "beta_1_harmonic_dim": q4["beta_1_harmonic_dim"],
            "scalar_B1_B2_fro_norm": q4["scalar_B1_B2_fro_norm"],
            "hardware_provenance": q4["hardware_provenance"],
        }
        return _finalize_output(structure, scores_c, q4["C_q4"], bundle["inv_order"], self.metadata, t0, breakdown)


ALL_TRACK1_SOLVER_CLASSES: tuple[type[Any], ...] = (
    PSLCavityOnlySolver,
    CavityEnclosureOnlySolver,
    HingeGlobalOnlySolver,
    HingeLogdetOnlySolver,
    VosselDynOnlyBlindSolver,
    Q1RoqamDynOnlyBlindSolver,
    Q2ChiralDynOnlyBlindSolver,
    Q2ChiralConstADynOnlyBlindSolver,
    Q4DiracDynOnlyBlindSolver,
    LocalSheafCavitySolver,
    PSLHingeBlindSolver,
    LocalHingeBlindSolver,
    VosselLeverBlindSolver,
    VosselLeverSeededSolver,
    Q1RoqamBlindSolver,
    Q1RoqamSeededSolver,
    Q2ChiralQiiBlindSolver,
    Q2ChiralQiiSeededSolver,
    Q4DiracHodgeBlindSolver,
)

__all__ = [
    "ALL_TRACK1_SOLVER_CLASSES",
    "CavityEnclosureOnlySolver",
    "HingeGlobalOnlySolver",
    "HingeLogdetOnlySolver",
    "LocalHingeBlindSolver",
    "LocalSheafCavitySolver",
    "PSLCavityOnlySolver",
    "PSLHingeBlindSolver",
    "Q1RoqamBlindSolver",
    "Q1RoqamDynOnlyBlindSolver",
    "Q1RoqamSeededSolver",
    "Q2ChiralConstADynOnlyBlindSolver",
    "Q2ChiralDynOnlyBlindSolver",
    "Q2ChiralQiiBlindSolver",
    "Q2ChiralQiiSeededSolver",
    "Q4DiracDynOnlyBlindSolver",
    "Q4DiracHodgeBlindSolver",
    "VosselDynOnlyBlindSolver",
    "VosselLeverBlindSolver",
    "VosselLeverSeededSolver",
    "compute_local_cavity_and_hinge_bundle",
]
