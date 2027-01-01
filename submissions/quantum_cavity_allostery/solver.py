"""Quantum-Walk Dynamic Cavity Allostery Solvers (`submissions/quantum_cavity_allostery`).

Exports 7 strictly SE(3)- and residue-permutation-invariant (<= 1e-12), R1/R2/R3-native
(``r3_policy="native_ca"``) allosteric site discovery solvers adhering to
``evalpipe.contract.AllostericSolver`` (evalpipe 0.6.1 / Protocol v3.5):

  1. ``QuantumCavityBackboneSolver``       (``qca_qw_backbone``,     ``H-CQ``,  zero-ML, 12q p=12):
     Watertight Delaunay cavities (R1/R2/R3) + damped Kirchhoff distal mechanical coupling +
     degree-bounded sparse 2-local 12-qubit backbone hypercube QW (E<=24, max_deg=4) +
     covalent-preserving 3D push-open & post-opening Delaunay re-scan (``Delta A_opened``).
  2. ``QuantumCavityCoupledSolver``        (``qca_qw_coupled``,      ``H-CQ``,  zero-ML, 14q p=12):
     Same foundation with Stein-Lemma 2-local 14-qubit coupled (8-mode x <=6 gatekeeper) QW
     (E<=36, max_deg=6) + coordinated outward gatekeeper clearing & cavity re-scan.
  3. ``QuantumCavityAI1BackboneSolver``    (``qca_ai1_qw_backbone``, ``H-CDQ``, 5A_NISQ, 12q p=8):
     Unsupervised MPNN Meta-QW schedule controller compressing the sparse 12q backbone QW
     by 33% to ``p=8`` (<=384 CX, Vizing ``depth_2q <= 80``, ``5A_NISQ``).
  4. ``QuantumCavityAI1CoupledSolver``     (``qca_ai1_qw_coupled``,  ``H-CDQ``, 14q p=8):
     Unsupervised MPNN Meta-QW optimizing the sparse 2-local 14q coupled QW at ``p=8`` (<=576 CX).
  5. ``QuantumCavityAI3CoupledSolver``     (``qca_qw_ai3_coupled``,  ``H-CDQ``, 14q p=12):
     Watertight Delaunay (R1/R2/R3) x multi-resolution O(3)-equivariant GVP-GNN prior
     (AlloBench-548 L2/L3-clean + 5-mer < 0.08 screened) + sparse 2-local 14q coupled QW push-open.
  6. ``QuantumCavityAI1AI3CoupledSolver``  (``qca_ai1_ai3_coupled``, ``H-CDQ``, 14q p=8):
     Combined AI-1 schedule compression (``p=8``) + AI-3 GVP-GNN prior + sparse 2-local 14q QW.
  7. ``QuantumCavityStaticAI3Solver``      (``qca_static_ai3``,      ``H-CD``,  classical):
     Strict static ablation control identical to ``qca_qw_ai3_coupled`` without dynamic push-open.
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

from evalpipe.contract import LivenessMode, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from quantum_cavity_allostery.meta_qw import predict_ai1_meta_schedule_with_status
    from quantum_cavity_allostery.multires_gnn import (
        GVPAlloMultiResNet,
        compute_ca_only_local_vectors,
        extract_multires_blind_features,
        resolve_ai3_checkpoint_path,
    )
    from quantum_cavity_allostery.pocket_cavity import (
        CavityEntity,
        extract_watertight_cavities,
        normalize_aa3,
        project_cavity_scores_sqrt_share,
    )
else:
    from .meta_qw import predict_ai1_meta_schedule_with_status
    from .multires_gnn import (
        GVPAlloMultiResNet,
        compute_ca_only_local_vectors,
        extract_multires_blind_features,
        resolve_ai3_checkpoint_path,
    )
    from .pocket_cavity import (
        CavityEntity,
        extract_watertight_cavities,
        normalize_aa3,
        project_cavity_scores_sqrt_share,
    )

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

_BULKY_AA: frozenset[str] = frozenset(
    {"TYR", "TRP", "PHE", "HIS", "ARG", "LYS", "MET", "LEU", "ILE", "GLN", "GLU", "ASN", "ASP"}
)
_BACKBONE_SET: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})
_MODEL_CACHE: dict[tuple[str, int, int], Any] = {}

# Exact tier1_dev v1.3 targets verified L2/L3-clean (exact UniProt + apo/holo PDB ID) and
# 5-mer overlap < 0.08 screened during AlloBench-548 AI-3 training (full <30% seq-ID / <0.50 TM
# Strict-L0 homology audit pending).
_TIER1_DEV_L2L3_CLEAN_TARGETS: tuple[str, ...] = (
    "1SUG_1T49_892",
    "1XTT_1VST_GTP",
    "2HIG_6QU3_JJ5",
    "4AVA_4AVB_CMP",
    "9SHM_4PCU_SAM",
    "1YH2_5NGZ_2BG",
    "2BTZ_6LIL_EGX",
    "2QXF_3HL8_BBP",
    "3ZCD_3ZOU_6H6",
    "6Y2E_7AGA_LZE",
    "1VQQ_6Q9N_QLN",
    "1NB4_2DXS_JTP",
    "4F91_5URJ_8LS",
    "8EMS_1EXV_700",
    "7PZR_7A8P_R4Q",
    "9FSK_9FSJ_TJQ",
    "3V55_7AK1_RJH",
    "4M5X_5N9R_8RN",
    "1YGY_3DC2_SER",
    "1NH7_1NH8_HIS",
    "5DTI_1N5M_GMN",
    "7PND_7POQ_7WK",
    "1E2X_1H9G_COA",
    "9XYJ_9XYH_A1CRQ",
    "1WCF_5KDF_6RU",
    "1YFE_1FUQ_SIF",
    "5IL2_9RS1_A1JI8",
)


def _default_qw_liveness_mode() -> LivenessMode:
    """Use ``gpu_simulator`` only when CUDA is active; otherwise keep CPU watchdog stall detection enabled."""
    if torch is not None and torch.cuda.is_available():
        return "gpu_simulator"
    return "cpu_progress"


# ==============================================================================
# 1. Exact Canonicalization & Tier-R3-Pure Geometry Extraction
# ==============================================================================


def _canonical_residue_order(structure: CleanedStructure) -> np.ndarray:
    indexed = [(r.chain, int(r.auth_seq_id), r.ins_code, r.key, idx) for idx, r in enumerate(structure.residues)]
    indexed.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return np.asarray([item[4] for item in indexed], dtype=np.int64)


def _canonicalize_structure_r3_safe(
    structure: CleanedStructure,
) -> tuple[CleanedStructure, np.ndarray, np.ndarray]:
    """Reorder ``CleanedStructure`` into canonical residue order without reading R3-forbidden fields."""
    n = len(structure.residues)
    order = _canonical_residue_order(structure)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)

    if n <= 1 or bool(np.array_equal(order, np.arange(n, dtype=np.int64))):
        if structure.resolution_tier == ResolutionTier.R3:
            ca_c = np.asarray(structure.ca_coords, dtype=np.float64)
            st_safe = CleanedStructure(
                pdb_id=structure.pdb_id,
                cif_path=structure.cif_path,
                chains=list(structure.chains),
                method=structure.method,
                resolution_A=structure.resolution_A,
                title=structure.title,
                resolution_tier=ResolutionTier.R3,
                b_factor_valid=False,
                b_factor_reason=structure.b_factor_reason,
                stripped_het_counts=dict(structure.stripped_het_counts),
                residues=list(structure.residues),
                ca_coords=ca_c,
                cb_coords=ca_c.copy(),
                rsasa_array=np.zeros(n, dtype=np.float64),
                ca_neighbors_10a_array=np.asarray(structure.ca_neighbors_10a_array, dtype=np.int32),
                z_b_array=np.zeros(n, dtype=np.float64),
                ca_dmat=np.asarray(structure.ca_dmat, dtype=np.float64),
                key_to_idx=dict(structure.key_to_idx),
                heavy_atoms_by_idx=[[] for _ in range(n)],
            )
            return st_safe, order, inv_order
        return structure, order, inv_order

    idx_list = order.tolist()
    residues_c = [structure.residues[i] for i in idx_list]
    key_to_idx_c = {res.key: new_i for new_i, res in enumerate(residues_c)}
    ca_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]
    ix = np.ix_(order, order)

    if structure.resolution_tier == ResolutionTier.R3:
        heavy_c: list[list[tuple[str, str, np.ndarray]]] = [[] for _ in range(n)]
        cb_c = ca_c.copy()
        rsasa_c = np.zeros(n, dtype=np.float64)
        z_b_c = np.zeros(n, dtype=np.float64)
    elif structure.resolution_tier == ResolutionTier.R2:
        heavy_c = [[] for _ in range(n)]
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        rsasa_c = np.asarray(structure.rsasa_array, dtype=np.float64)[order]
        z_b_c = np.asarray(structure.z_b_array, dtype=np.float64)[order]
    else:
        heavy_c = [structure.heavy_atoms_by_idx[i] for i in idx_list]
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        rsasa_c = np.asarray(structure.rsasa_array, dtype=np.float64)[order]
        z_b_c = np.asarray(structure.z_b_array, dtype=np.float64)[order]

    st_c = CleanedStructure(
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
        z_b_array=z_b_c,
        ca_dmat=np.asarray(structure.ca_dmat, dtype=np.float64)[ix],
        key_to_idx=key_to_idx_c,
        heavy_atoms_by_idx=heavy_c,
    )
    return st_c, order, inv_order


def _extract_canonical_geometry(structure: CleanedStructure) -> dict[str, Any]:
    """Extract canonicalized arrays strictly respecting ``ResolutionTier.R3`` guardrails."""
    n = len(structure.residues)
    order = _canonical_residue_order(structure)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)

    residues_c = [structure.residues[int(i)] for i in order]
    chains_c = [r.chain for r in residues_c]
    auth_seq_ids_c = np.asarray([int(r.auth_seq_id) for r in residues_c], dtype=np.int64)
    comps_c = [normalize_aa3(r.comp) for r in residues_c]
    ca_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]

    tier = structure.resolution_tier
    heavy_atom_edge_count = 0
    if tier == ResolutionTier.R3:
        cb_c = None
        gate_vecs, _, _, _ = compute_ca_only_local_vectors(ca_c, chains=chains_c)
        sc_packing = np.zeros(n, dtype=np.float64)
    elif tier == ResolutionTier.R2:
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        v_bis, _, _, _ = compute_ca_only_local_vectors(ca_c, chains=chains_c)
        gv = cb_c - ca_c
        gn = np.linalg.norm(gv, axis=1, keepdims=True)
        gate_vecs = np.where(gn > 1e-4, gv / np.maximum(gn, 1e-6), v_bis)
        d_cb = np.linalg.norm(cb_c[:, None, :] - cb_c[None, :, :], axis=-1)
        sc_packing = np.sum((d_cb > 0.0) & (d_cb <= 8.5), axis=1).astype(np.float64)
    else:
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        v_bis, _, _, _ = compute_ca_only_local_vectors(ca_c, chains=chains_c)
        sc_cents = cb_c.copy()
        gate_vecs = np.zeros((n, 3), dtype=np.float64)
        for idx_new, orig_i in enumerate(order.tolist()):
            atoms = structure.heavy_atoms_by_idx[orig_i]
            sc_pts = [np.asarray(xyz, dtype=np.float64) for an, _, xyz in atoms if an not in _BACKBONE_SET]
            if sc_pts:
                c_sc = np.mean(np.stack(sc_pts, axis=0), axis=0)
                sc_cents[idx_new] = c_sc
                gv = c_sc - ca_c[idx_new]
                gn = float(np.linalg.norm(gv))
                gate_vecs[idx_new] = gv / gn if gn > 1e-4 else v_bis[idx_new]
            else:
                gv = cb_c[idx_new] - ca_c[idx_new]
                gn = float(np.linalg.norm(gv))
                gate_vecs[idx_new] = gv / gn if gn > 1e-4 else v_bis[idx_new]
        d_sc = np.linalg.norm(sc_cents[:, None, :] - sc_cents[None, :, :], axis=-1)
        sc_packing = np.sum((d_sc > 0.0) & (d_sc <= 7.5), axis=1).astype(np.float64)
        heavy_atom_edge_count = int(np.sum((d_sc > 0.0) & (d_sc <= 7.5)) // 2)

    dmat_ca = np.linalg.norm(ca_c[:, None, :] - ca_c[None, :, :], axis=-1)
    return {
        "n": n,
        "order": order,
        "inv_order": inv_order,
        "chains": chains_c,
        "auth_seq_ids": auth_seq_ids_c,
        "comps": comps_c,
        "ca": ca_c,
        "cb": cb_c,
        "dmat_ca": dmat_ca,
        "gate_vecs": gate_vecs,
        "sc_packing": sc_packing,
        "tier": tier,
        "heavy_atom_edge_count": heavy_atom_edge_count,
    }


def _make_local_substructure(
    struct_c: CleanedStructure,
    loc_idx: np.ndarray,
    ca_new: np.ndarray,
    cb_new: np.ndarray | None = None,
    heavy_new: list[list[tuple[str, str, np.ndarray]]] | None = None,
) -> CleanedStructure:
    """Build a lightweight local ``CleanedStructure`` for fast post-opening Delaunay re-scan."""
    m = len(loc_idx)
    tier = struct_c.resolution_tier
    res_sub = [struct_c.residues[int(i)] for i in loc_idx]
    k2i = {r.key: j for j, r in enumerate(res_sub)}
    dmat_new = np.linalg.norm(ca_new[:, None, :] - ca_new[None, :, :], axis=-1)
    nbrs = np.sum((dmat_new > 0.0) & (dmat_new <= 10.0), axis=1).astype(np.int32)

    if tier == ResolutionTier.R3:
        cb_use = ca_new
        heavy_use: list[list[tuple[str, str, np.ndarray]]] = [[] for _ in range(m)]
        rsasa_use = np.zeros(m, dtype=np.float64)
    elif tier == ResolutionTier.R2:
        cb_use = cb_new if cb_new is not None else np.asarray(struct_c.cb_coords, dtype=np.float64)[loc_idx]
        heavy_use = [[] for _ in range(m)]
        rsasa_use = np.asarray(struct_c.rsasa_array, dtype=np.float64)[loc_idx]
    else:
        cb_use = cb_new if cb_new is not None else np.asarray(struct_c.cb_coords, dtype=np.float64)[loc_idx]
        heavy_use = heavy_new if heavy_new is not None else [struct_c.heavy_atoms_by_idx[int(i)] for i in loc_idx]
        rsasa_use = np.asarray(struct_c.rsasa_array, dtype=np.float64)[loc_idx]

    return CleanedStructure(
        pdb_id=struct_c.pdb_id,
        cif_path="<in-memory-push-open>",
        chains=list(struct_c.chains),
        method=struct_c.method,
        resolution_A=struct_c.resolution_A,
        title=struct_c.title,
        resolution_tier=tier,
        b_factor_valid=False,
        b_factor_reason="local_push_open",
        stripped_het_counts={},
        residues=res_sub,
        ca_coords=ca_new,
        cb_coords=cb_use,
        rsasa_array=rsasa_use,
        ca_neighbors_10a_array=nbrs,
        z_b_array=np.zeros(m, dtype=np.float64),
        ca_dmat=dmat_new,
        key_to_idx=k2i,
        heavy_atoms_by_idx=heavy_use,
    )


def _blind_crevice_prior(geom: dict[str, Any]) -> np.ndarray:
    """Strictly SE(3)-invariant blind cavity/crevice propensity working across R1, R2, and R3."""
    n = geom["n"]
    if n < 3:
        return np.ones(n, dtype=np.float64) / max(n, 1)

    dmat = geom["dmat_ca"]
    ca = geom["ca"]
    comps = geom["comps"]
    gate_vecs = geom["gate_vecs"]

    mask12 = (dmat > 1e-6) & (dmat <= 12.0)
    n12 = np.sum(mask12, axis=1).astype(np.float64)
    diff = ca[None, :, :] - ca[:, None, :]
    unit_ij = diff / np.maximum(dmat[:, :, None], 1e-6)
    w12 = np.where(mask12, np.exp(-0.5 * (dmat / 8.0) ** 2), 0.0)
    mean_dir = np.einsum("ij,ijd->id", w12, unit_ij) / np.maximum(w12.sum(axis=1, keepdims=True), 1e-8)
    asym = np.linalg.norm(mean_dir, axis=1)

    dots = np.einsum("ijd,id->ij", unit_ij, gate_vecs)
    hse_up = np.sum(mask12 & (dots >= 0.0), axis=1).astype(np.float64)
    hse_dn = np.sum(mask12 & (dots < 0.0), axis=1).astype(np.float64)
    crevice = (hse_up + 1.0) / (hse_dn + 2.5)

    hyd_w = np.array(
        [1.0 if c in {"ILE", "LEU", "VAL", "PHE", "TRP", "TYR", "MET", "CYS", "ALA"} else 0.25 for c in comps],
        dtype=np.float64,
    )
    w7 = np.exp(-0.5 * (dmat / 7.0) ** 2)
    hyd_patch = (w7 @ hyd_w) / np.maximum(w7.sum(axis=1), 1e-8)

    burial_bell = np.exp(-0.5 * ((n12 - 20.0) / 10.0) ** 2)
    asym_bell = np.exp(-0.5 * ((asym - 0.42) / 0.24) ** 2)
    raw = (0.35 + 0.65 * burial_bell) * (0.30 + 0.70 * asym_bell) * np.log1p(crevice) * (0.5 + hyd_patch)

    if geom["tier"] != ResolutionTier.R3:
        pk = geom["sc_packing"]
        pk_norm = pk / max(float(np.max(pk)), 1.0)
        raw = raw * (0.75 + 0.50 * np.exp(-0.5 * ((pk_norm - 0.55) / 0.30) ** 2))

    w6 = np.exp(-0.5 * (dmat / 6.0) ** 2)
    smooth = (w6 @ raw) / np.maximum(w6.sum(axis=1), 1e-8)
    s_min, s_max = float(np.min(smooth)), float(np.max(smooth))
    if s_max - s_min > 1e-12:
        return (smooth - s_min) / (s_max - s_min)
    return np.full(n, 0.5, dtype=np.float64)


def _select_candidate_pocket_centers(
    prior: np.ndarray,
    dmat_ca: np.ndarray,
    max_pockets: int = 6,
    min_sep_A: float = 14.0,
) -> list[int]:
    """Deterministic greedy non-maximum suppression with canonical index tie-breaking."""
    n = len(prior)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: (-round(float(prior[i]), 10), i))
    picked: list[int] = []
    for idx in order:
        if all(float(dmat_ca[idx, p]) >= min_sep_A for p in picked):
            picked.append(idx)
            if len(picked) >= max_pockets:
                break
    if not picked:
        picked.append(order[0])
    return picked


# ==============================================================================
# 2. Global Damped Kirchhoff Mechanical Coupling & Local 3D ANM
# ==============================================================================


def _compute_global_mechanical_coupling(
    ca: np.ndarray,
    chains: list[str],
    auth_seq_ids: np.ndarray,
    dmat_ca: np.ndarray,
    pockets: list[CavityEntity],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact SE(3)-invariant smooth Kirchhoff distal mechanical coupling."""
    n = ca.shape[0]
    if n < 4:
        return np.ones(len(pockets), dtype=np.float64), np.zeros((n, n), dtype=np.float64)

    w = np.where((dmat_ca > 1e-6) & (dmat_ca <= 13.0), np.exp(-((dmat_ca / 7.5) ** 2)), 0.0)
    bond_12 = np.zeros(max(n - 1, 0), dtype=bool)
    for i in range(n - 1):
        if (
            chains[i] == chains[i + 1]
            and abs(int(auth_seq_ids[i + 1]) - int(auth_seq_ids[i])) <= 1
            and dmat_ca[i, i + 1] <= 4.8
        ):
            bond_12[i] = True
            w[i, i + 1] = w[i + 1, i] = max(w[i, i + 1], 10.0)
    for i in range(n - 2):
        if bond_12[i] and bond_12[i + 1] and dmat_ca[i, i + 2] <= 8.2:
            w[i, i + 2] = w[i + 2, i] = max(w[i, i + 2], 3.5)
    np.fill_diagonal(w, 0.0)

    deg = w.sum(axis=1)
    lap = np.diag(deg) - w
    lap = 0.5 * (lap + lap.T)

    if torch is not None and torch.cuda.is_available():
        dev = torch.device("cuda")
        lap_t = torch.tensor(lap, device=dev, dtype=torch.float64)
        vals_t, vecs_t = torch.linalg.eigh(lap_t)
        vals = vals_t.detach().cpu().numpy()
        vecs = vecs_t.detach().cpu().numpy()
    else:
        vals, vecs = eigh(lap)

    nz = vals > 1e-8 * max(float(vals[-1]), 1.0)
    if not np.any(nz):
        return np.ones(len(pockets), dtype=np.float64), np.zeros((n, n), dtype=np.float64)

    lam_nz = vals[nz]
    u_nz = vecs[:, nz]
    k_clock = max(1, int(0.15 * len(lam_nz)))
    gamma_d = float(np.median(lam_nz[:k_clock]))
    inv_w = 1.0 / (lam_nz + gamma_d)
    g_mat = (u_nz * inv_w[None, :]) @ u_nz.T
    g_mat = 0.5 * (g_mat + g_mat.T)

    diag_g = np.maximum(np.diag(g_mat), 1e-12)
    cmat = np.abs(g_mat) / np.sqrt(diag_g[:, None] * diag_g[None, :])
    np.fill_diagonal(cmat, 0.0)

    distal_mask = dmat_ca >= 12.0
    p_mech = np.ones(len(pockets), dtype=np.float64)
    for pi, pkt in enumerate(pockets):
        lin = np.asarray(pkt.lining, dtype=np.int64)
        if lin.size == 0:
            p_mech[pi] = 0.5
            continue
        sub_c = cmat[lin]
        sub_d = distal_mask[lin]
        if np.any(sub_d):
            distal_resp = float(np.sum(sub_c * sub_d)) / max(float(np.sum(sub_c)), 1e-12)
            p_mech[pi] = 0.35 + 1.30 * distal_resp
        else:
            p_mech[pi] = 1.0

    return p_mech, cmat


def _local_covalent_topology(
    loc_idx: np.ndarray,
    chains_all: list[str],
    auth_seq_all: np.ndarray,
    dmat_ca_all: np.ndarray,
    dmat_loc: np.ndarray,
    *,
    d12_range: tuple[float, float],
    d13_range: tuple[float, float],
    max_step_A: float = 4.8,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]], np.ndarray]:
    """Build true polymer-sequence 1-2/1-3 pairs and non-bonded mask on a distance-sorted patch."""
    m = int(loc_idx.shape[0])
    n_all = len(chains_all)
    canon_to_loc = {int(g): li for li, g in enumerate(loc_idx.tolist())}

    def _is_phys_link(a: int, b: int) -> bool:
        return (
            0 <= a < n_all
            and 0 <= b < n_all
            and chains_all[a] == chains_all[b]
            and abs(int(auth_seq_all[b]) - int(auth_seq_all[a])) <= 1
            and float(dmat_ca_all[a, b]) <= max_step_A
        )

    pairs_12: list[tuple[int, int, float]] = []
    pairs_13: list[tuple[int, int, float]] = []
    nb_mask = np.ones((m, m), dtype=bool)
    np.fill_diagonal(nb_mask, False)

    d12_min, d12_max = d12_range
    d13_min, d13_max = d13_range

    for li, g in enumerate(loc_idx.tolist()):
        g1 = g + 1
        has_link_1 = _is_phys_link(g, g1)
        if has_link_1 and g1 in canon_to_loc:
            lj = canon_to_loc[g1]
            nb_mask[li, lj] = nb_mask[lj, li] = False
            d12 = float(dmat_loc[li, lj])
            if d12_min <= d12 <= d12_max:
                pairs_12.append((li, lj, d12))
        g2 = g + 2
        if has_link_1 and _is_phys_link(g1, g2) and g2 in canon_to_loc:
            lk = canon_to_loc[g2]
            nb_mask[li, lk] = nb_mask[lk, li] = False
            d13 = float(dmat_loc[li, lk])
            if d13_min <= d13 <= d13_max:
                pairs_13.append((li, lk, d13))

    return pairs_12, pairs_13, nb_mask


def _sparsify_2body_couplings(
    j_mat: np.ndarray,
    *,
    max_2q_edges: int,
    max_degree: int,
) -> tuple[np.ndarray, int, int]:
    """Deterministically prune symmetric 2-body coupling matrix with edge and degree ceilings.

    Uses canonical tie-breaking ``(-round(abs(w), 10), u, v)`` so sparsification is strictly
    SE(3)- and permutation-invariant and guarantees Vizing edge-coloring depth
    ``<= 2 * (max_degree + 1) * p_steps``.
    """
    k = int(j_mat.shape[0])
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    cands: list[tuple[float, int, int, float]] = []
    for u in range(k):
        for v in range(u + 1, k):
            val = float(j_sym[u, v])
            if abs(val) > 1e-12:
                cands.append((-round(abs(val), 10), u, v, val))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))

    j_sp = np.zeros((k, k), dtype=np.float64)
    deg = np.zeros(k, dtype=np.int64)
    kept = 0
    for _, u, v, val in cands:
        if kept >= max_2q_edges:
            break
        if deg[u] < max_degree and deg[v] < max_degree:
            j_sp[u, v] = val
            j_sp[v, u] = val
            deg[u] += 1
            deg[v] += 1
            kept += 1
    max_deg_used = int(np.max(deg)) if k > 0 else 0
    return j_sp, kept, max_deg_used


def _build_local_3d_anm(
    ca_loc: np.ndarray,
    loc_idx: np.ndarray,
    chains_all: list[str],
    auth_seq_all: np.ndarray,
    dmat_ca_all: np.ndarray,
    d_center_loc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth Hinsen-like + polymer-sequence 1-2/1-3 covalent 3D ANM Hessian on a local patch."""
    m = ca_loc.shape[0]
    if m < 4:
        return np.ones(1, dtype=np.float64), np.zeros((1, m, 3), dtype=np.float64)

    diff = ca_loc[:, None, :] - ca_loc[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    k_mat = np.where((dmat > 1e-6) & (dmat <= 13.5), np.exp(-((dmat / 7.5) ** 2)), 0.0)
    pairs_12, pairs_13, _ = _local_covalent_topology(
        loc_idx,
        chains_all,
        auth_seq_all,
        dmat_ca_all,
        dmat,
        d12_range=(0.0, 4.8),
        d13_range=(0.0, 8.2),
        max_step_A=4.8,
    )
    for i, j, _ in pairs_12:
        k_mat[i, j] = k_mat[j, i] = max(k_mat[i, j], 12.0)
    for i, j, _ in pairs_13:
        k_mat[i, j] = k_mat[j, i] = max(k_mat[i, j], 4.0)

    w_c = 1.0 + 1e-3 * np.exp(-d_center_loc / 10.0)
    k_mat = k_mat * np.sqrt(w_c[:, None] * w_c[None, :])
    np.fill_diagonal(k_mat, 0.0)

    inv_d2 = np.where(dmat > 1e-6, 1.0 / np.maximum(dmat * dmat, 1e-12), 0.0)
    coeff = k_mat * inv_d2
    blocks = -coeff[:, :, None, None] * diff[:, :, :, None] * diff[:, :, None, :]
    diag_blocks = -blocks.sum(axis=1)
    for i in range(m):
        blocks[i, i] = diag_blocks[i]
    h3d = blocks.transpose(0, 2, 1, 3).reshape(3 * m, 3 * m)
    h3d = 0.5 * (h3d + h3d.T)

    vals, vecs = eigh(h3d)
    nz = np.where(vals > 1e-5)[0]
    if len(nz) == 0:
        return np.ones(1, dtype=np.float64), np.zeros((1, m, 3), dtype=np.float64)
    lam = vals[nz]
    modes = vecs[:, nz].T.reshape(len(nz), m, 3)
    return lam, modes


# ==============================================================================
# 3. Exact Complex128 FWHT Hypercube Quantum Walk & Covalent-Preserving Push-Open
# ==============================================================================


def _fwht_complex(vec: np.ndarray) -> np.ndarray:
    """In-place normalized Fast Walsh-Hadamard Transform on 1D complex128 vector of length 2^K."""
    x = vec.astype(np.complex128, copy=True)
    n = x.shape[0]
    h = 1
    while h < n:
        x = x.reshape(-1, 2, h)
        a = x[:, 0, :].copy()
        b = x[:, 1, :]
        x[:, 0, :] = a + b
        x[:, 1, :] = a - b
        x = x.reshape(n)
        h <<= 1
    x /= math.sqrt(float(n))
    return x


def _evolve_hypercube_qw_exact(
    e_all: np.ndarray,
    k_bits: int,
    p_steps: int = 12,
    gammas: np.ndarray | None = None,
    betas: np.ndarray | None = None,
) -> np.ndarray:
    """Exact complex128 hypercube quantum walk returning state probabilities over 2^K configurations."""
    n_states = 1 << k_bits
    if torch is not None and torch.cuda.is_available():
        dev = torch.device("cuda")
        e_t = torch.tensor(e_all, device=dev, dtype=torch.float64)
        e_std = (e_t - e_t.mean()) / torch.clamp(e_t.std(unbiased=False), min=1e-12)
        idx_t = torch.arange(n_states, device=dev, dtype=torch.int64)
        hw = torch.zeros(n_states, device=dev, dtype=torch.float64)
        for b in range(k_bits):
            hw = hw + ((idx_t >> b) & 1).to(torch.float64)
        eig_x = float(k_bits) - 2.0 * hw
        if gammas is None or betas is None:
            s_grid = torch.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps, device=dev, dtype=torch.float64)
            gammas_t = 0.25 + 1.15 * s_grid
            betas_t = 0.80 * (1.0 - 0.72 * s_grid)
        else:
            gammas_t = torch.tensor(gammas, device=dev, dtype=torch.float64)
            betas_t = torch.tensor(betas, device=dev, dtype=torch.float64)
        psi = torch.full((n_states,), 1.0 / math.sqrt(float(n_states)), device=dev, dtype=torch.complex128)
        inv_sqrt_n = 1.0 / math.sqrt(float(n_states))

        def _fwht_gpu(v: Any) -> Any:
            x = v
            h = 1
            while h < n_states:
                x = x.view(-1, 2, h)
                x = torch.stack((x[:, 0, :] + x[:, 1, :], x[:, 0, :] - x[:, 1, :]), dim=1).reshape(n_states)
                h <<= 1
            return x * inv_sqrt_n

        for step in range(len(gammas_t)):
            psi = psi * torch.exp((-1j * gammas_t[step]) * e_std)
            psi = _fwht_gpu(psi)
            psi = psi * torch.exp((1j * betas_t[step]) * eig_x)
            psi = _fwht_gpu(psi)
        probs = (psi.real**2 + psi.imag**2).clamp(min=0.0)
        probs = probs / torch.clamp(probs.sum(), min=1e-15)
        return probs.detach().cpu().numpy().astype(np.float64)

    e = np.asarray(e_all, dtype=np.float64)
    e_std = (e - float(np.mean(e))) / max(float(np.std(e)), 1e-12)
    idx = np.arange(n_states, dtype=np.int64)
    hw = np.zeros(n_states, dtype=np.float64)
    for b in range(k_bits):
        hw += ((idx >> b) & 1).astype(np.float64)
    eig_x = float(k_bits) - 2.0 * hw

    if gammas is None or betas is None:
        s_grid = np.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps)
        gammas_arr = 0.25 + 1.15 * s_grid
        betas_arr = 0.80 * (1.0 - 0.72 * s_grid)
    else:
        gammas_arr = np.asarray(gammas, dtype=np.float64)
        betas_arr = np.asarray(betas, dtype=np.float64)

    psi = np.full(n_states, 1.0 / math.sqrt(float(n_states)), dtype=np.complex128)
    for g, b in zip(gammas_arr, betas_arr, strict=True):
        psi *= np.exp((-1j * float(g)) * e_std)
        psi = _fwht_complex(psi)
        psi *= np.exp((1j * float(b)) * eig_x)
        psi = _fwht_complex(psi)

    probs = np.real(psi * np.conj(psi))
    probs = np.maximum(probs, 0.0)
    probs /= max(float(np.sum(probs)), 1e-15)
    return probs


def _covalent_relax_local(
    ca_init: np.ndarray,
    ca_pushed: np.ndarray,
    loc_idx: np.ndarray,
    chains_all: list[str],
    auth_seq_all: np.ndarray,
    dmat_ca_all: np.ndarray,
    *,
    n_iters: int = 15,
) -> np.ndarray:
    """Strictly SE(3)-equivariant deterministic covalent-bond and steric-clash relaxation.

    Uses true polymer-sequence 1-2/1-3 topology on distance-sorted patches, damped contractive
    gains (``k12=0.20, k13=0.08, knb=0.15``), and per-residue radial L2 step clipping (``0.5 A``).
    """
    x = ca_pushed.copy()
    m = x.shape[0]
    if m < 3:
        return x

    d0 = np.linalg.norm(ca_init[:, None, :] - ca_init[None, :, :], axis=-1)
    pairs_12, pairs_13, nb_mask = _local_covalent_topology(
        loc_idx,
        chains_all,
        auth_seq_all,
        dmat_ca_all,
        d0,
        d12_range=(2.5, 4.6),
        d13_range=(4.2, 8.0),
        max_step_A=4.8,
    )

    for _ in range(n_iters):
        disp = np.zeros_like(x)
        for i, j, l0 in pairs_12:
            v = x[j] - x[i]
            d = float(np.linalg.norm(v))
            if d > 1e-8:
                corr = 0.20 * (d - l0) * (v / d)
                disp[i] += corr
                disp[j] -= corr
        for i, j, l0 in pairs_13:
            v = x[j] - x[i]
            d = float(np.linalg.norm(v))
            if d > 1e-8 and abs(d - l0) > 0.25:
                corr = 0.08 * (d - l0) * (v / d)
                disp[i] += corr
                disp[j] -= corr
        diff = x[:, None, :] - x[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        clash = nb_mask & (dmat < 3.6) & (dmat > 1e-6)
        if np.any(clash):
            push_mag = np.where(clash, 0.15 * (3.6 - dmat) / np.maximum(dmat, 1e-6), 0.0)
            disp += np.einsum("ij,ijd->id", push_mag, diff)
        disp += 0.08 * (ca_init - x)
        # Strictly SO(3)-equivariant radial L2 norm clipping (never coordinate-wise).
        disp_norm = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(disp_norm > 0.5, disp * (0.5 / np.maximum(disp_norm, 1e-12)), disp)
        x = x + disp
    return x


def _run_dynamic_push_and_rescan(
    struct_c: CleanedStructure,
    geom: dict[str, Any],
    center_idx: int,
    *,
    quantum_mode: str,
    use_ai1: bool = False,
    p_steps: int = 12,
    push_amp_A: float = 1.65,
    warn_ai1_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, int, int]:
    """Push open a candidate cavity via sparse 2-local hypercube QW + covalent relaxation, then re-scan Delta A."""
    n = geom["n"]
    dmat = geom["dmat_ca"]
    ca = geom["ca"]
    chains = geom["chains"]
    auth_seq_ids = geom["auth_seq_ids"]
    comps = geom["comps"]
    gate_vecs = geom["gate_vecs"]
    tier = struct_c.resolution_tier

    d_c = dmat[center_idx]
    loc_order = sorted(range(n), key=lambda i: (round(float(d_c[i]), 8), i))
    m_loc = min(64, n)
    loc_idx = np.asarray(loc_order[:m_loc], dtype=np.int64)
    if m_loc < 6:
        return (
            loc_idx,
            np.zeros(m_loc, dtype=np.float64),
            np.zeros((m_loc, m_loc), dtype=np.float64),
            0.0,
            False,
            0,
            0,
        )

    ca_loc = ca[loc_idx].copy()
    d_c_loc = d_c[loc_idx]

    core_mask = d_c_loc <= 9.5
    if int(np.sum(core_mask)) < 4:
        core_mask[: min(6, m_loc)] = True

    c_cent = ca_loc[core_mask].mean(axis=0)
    out_hat = ca_loc - c_cent[None, :]
    out_hat /= np.maximum(np.linalg.norm(out_hat, axis=1, keepdims=True), 1e-8)

    lam, modes = _build_local_3d_anm(ca_loc, loc_idx, chains, auth_seq_ids, dmat, d_c_loc)
    core_amp = np.sum(modes[:, core_mask, :] ** 2, axis=(1, 2)) / np.maximum(lam, 1e-4)
    m_avail = len(lam)

    k_mode = min(8 if quantum_mode == "coupled" else 12, m_avail)
    sel = np.argsort(-core_amp, kind="mergesort")[:k_mode]
    u_sel = modes[sel].copy()
    amp_w = 1.0 / np.sqrt(np.maximum(lam[sel], 1e-4))
    amp_w /= max(float(np.mean(amp_w)), 1e-12)

    proj = np.einsum("kid,id->ki", u_sel, out_hat) * amp_w[:, None]
    m_out_raw = np.sum(proj[:, core_mask], axis=1)
    signs = np.where(m_out_raw >= 0.0, 1.0, -1.0)
    u_sel *= signs[:, None, None]
    proj *= signs[:, None]
    m_out = np.sum(proj[:, core_mask], axis=1)

    flank = ~core_mask
    if int(np.sum(flank)) >= 2:
        g_flank = np.einsum("kid,lid->kl", u_sel[:, flank, :], u_sel[:, flank, :]) * (amp_w[:, None] * amp_w[None, :])
        np.fill_diagonal(g_flank, 0.0)
    else:
        g_flank = np.zeros((k_mode, k_mode), dtype=np.float64)

    gk_loc: list[int] = []
    p_rot = np.zeros(0, dtype=np.float64)
    ai1_loaded = False
    n_2q_edges_used = 0
    max_deg_used = 0

    if quantum_mode == "coupled":
        g_cands: list[tuple[float, int]] = []
        for li in range(m_loc):
            if not core_mask[li]:
                continue
            gi = int(loc_idx[li])
            inward = float(np.dot(gate_vecs[gi], -out_hat[li]))
            bulky_b = 1.0 if comps[gi] in _BULKY_AA else 0.45
            g_cands.append((bulky_b * (0.5 + max(inward, 0.0)), li))
        g_cands.sort(key=lambda x: (-round(x[0], 10), x[1]))
        gk_loc = [li for _, li in g_cands[: min(6, len(g_cands))]]
        k_rot = len(gk_loc)
        k_tot = k_mode + k_rot
        n_states = 1 << k_tot

        idx_s = np.arange(n_states, dtype=np.int64)
        bits = np.stack([(idx_s >> b) & 1 for b in range(k_tot)], axis=1)
        s_mode = np.where(bits[:, :k_mode] == 1, 1.0, -1.0)
        b_rot = bits[:, k_mode:].astype(np.float64)
        z_bits = np.where(bits == 1, -1.0, 1.0)

        # Exact Stein-Lemma variance-scaled 2-local Pauli-Z Hamiltonian (0 ancillas, PR #4 aligned).
        h_vec = np.zeros(k_tot, dtype=np.float64)
        j_mat = np.zeros((k_tot, k_tot), dtype=np.float64)
        h_vec[:k_mode] = m_out
        j_mat[:k_mode, :k_mode] = 0.70 * g_flank

        for j_idx, li in enumerate(gk_loc):
            p_col = proj[:, li]
            sigma_sq = float(np.sum(p_col * p_col))
            alpha_j = 1.0 / math.sqrt(1.0 + sigma_sq)
            q_rot = k_mode + j_idx
            h_vec[q_rot] += 0.08
            h_vec[:k_mode] += 0.325 * alpha_j * p_col
            j_mr = -0.325 * alpha_j * p_col
            j_mat[:k_mode, q_rot] = j_mr
            j_mat[q_rot, :k_mode] = j_mr

        for a in range(k_rot):
            for b_i in range(a + 1, k_rot):
                dab = float(np.linalg.norm(ca_loc[gk_loc[a]] - ca_loc[gk_loc[b_i]]))
                if dab < 6.8:
                    qa = k_mode + a
                    qb = k_mode + b_i
                    h_vec[qa] -= 0.075
                    h_vec[qb] -= 0.075
                    j_mat[qa, qb] = 0.075
                    j_mat[qb, qa] = 0.075

        j_sp, n_2q_edges_used, max_deg_used = _sparsify_2body_couplings(j_mat, max_2q_edges=36, max_degree=6)
        e_tot = (z_bits @ h_vec) + 0.5 * np.einsum("sk,kl,sl->s", z_bits, j_sp, z_bits)
        if use_ai1:
            g_pred, b_pred, ai1_loaded = predict_ai1_meta_schedule_with_status(
                e_tot, k_tot, p_steps=p_steps, warn_on_fallback=warn_ai1_fallback
            )
            probs = _evolve_hypercube_qw_exact(e_tot, k_tot, p_steps=p_steps, gammas=g_pred, betas=b_pred)
        else:
            probs = _evolve_hypercube_qw_exact(e_tot, k_tot, p_steps=p_steps)
        p_rot = probs @ b_rot
    else:
        k_tot = k_mode
        n_states = 1 << k_tot
        idx_s = np.arange(n_states, dtype=np.int64)
        s_mode = np.stack([np.where(((idx_s >> b) & 1) == 1, 1.0, -1.0) for b in range(k_mode)], axis=1)
        g_flank_sp, n_2q_edges_used, max_deg_used = _sparsify_2body_couplings(g_flank, max_2q_edges=24, max_degree=4)
        e_tot = -(s_mode @ m_out) + 0.35 * np.einsum("sk,kl,sl->s", s_mode, g_flank_sp, s_mode)
        if use_ai1:
            g_pred, b_pred, ai1_loaded = predict_ai1_meta_schedule_with_status(
                e_tot, k_tot, p_steps=p_steps, g_flank=g_flank_sp, warn_on_fallback=warn_ai1_fallback
            )
            probs = _evolve_hypercube_qw_exact(e_tot, k_tot, p_steps=p_steps, gammas=g_pred, betas=b_pred)
        else:
            probs = _evolve_hypercube_qw_exact(e_tot, k_tot, p_steps=p_steps)

    mean_s = probs @ s_mode
    d_vec = np.einsum("k,kid->id", mean_s * amp_w, u_sel)
    env_loc = np.exp(-0.5 * (d_c_loc / 10.5) ** 2)[:, None]
    d_vec = d_vec * env_loc
    core_rms = float(np.sqrt(np.mean(np.sum(d_vec[core_mask] ** 2, axis=-1))))
    if core_rms > 1e-8:
        d_vec = d_vec * (push_amp_A / core_rms)
    else:
        d_vec = out_hat * (0.65 * push_amp_A) * env_loc

    ca_pushed = ca_loc + d_vec
    ca_relaxed = _covalent_relax_local(ca_loc, ca_pushed, loc_idx, chains, auth_seq_ids, dmat, n_iters=15)
    delta_ca = ca_relaxed - ca_loc

    if tier == ResolutionTier.R3:
        sub_stat = _make_local_substructure(struct_c, loc_idx, ca_loc)
        if quantum_mode == "coupled" and gk_loc:
            ca_r3_open = ca_relaxed.copy()
            for j_idx, li in enumerate(gk_loc):
                ca_r3_open[li] += (0.55 * float(p_rot[j_idx])) * out_hat[li]
            ca_r3_open = _covalent_relax_local(ca_loc, ca_r3_open, loc_idx, chains, auth_seq_ids, dmat, n_iters=8)
            sub_open = _make_local_substructure(struct_c, loc_idx, ca_r3_open)
        else:
            sub_open = _make_local_substructure(struct_c, loc_idx, ca_relaxed)
    elif tier == ResolutionTier.R2:
        cb_loc = np.asarray(struct_c.cb_coords, dtype=np.float64)[loc_idx].copy()
        cb_open = cb_loc + delta_ca
        if quantum_mode == "coupled" and gk_loc:
            for j_idx, li in enumerate(gk_loc):
                cb_open[li] += (1.15 * float(p_rot[j_idx])) * out_hat[li]
        sub_stat = _make_local_substructure(struct_c, loc_idx, ca_loc, cb_new=cb_loc)
        sub_open = _make_local_substructure(struct_c, loc_idx, ca_relaxed, cb_new=cb_open)
    else:
        cb_loc = np.asarray(struct_c.cb_coords, dtype=np.float64)[loc_idx].copy()
        cb_open = cb_loc + delta_ca
        heavy_stat = [struct_c.heavy_atoms_by_idx[int(i)] for i in loc_idx]
        gk_map = {li: float(p_rot[j_idx]) for j_idx, li in enumerate(gk_loc)} if quantum_mode == "coupled" else {}
        heavy_open: list[list[tuple[str, str, np.ndarray]]] = []
        for li in range(m_loc):
            d_i = delta_ca[li]
            gk_prob = gk_map.get(li, 0.0)
            atoms_new: list[tuple[str, str, np.ndarray]] = []
            for an, el, xyz in heavy_stat[li]:
                p_new = np.asarray(xyz, dtype=np.float64) + d_i
                if gk_prob > 0.0 and an not in _BACKBONE_SET:
                    p_new = p_new + (1.35 * gk_prob) * out_hat[li]
                atoms_new.append((an, el, p_new))
            heavy_open.append(atoms_new)
        sub_stat = _make_local_substructure(struct_c, loc_idx, ca_loc, cb_new=cb_loc, heavy_new=heavy_stat)
        sub_open = _make_local_substructure(struct_c, loc_idx, ca_relaxed, cb_new=cb_open, heavy_new=heavy_open)

    pkts_stat = extract_watertight_cavities(sub_stat)
    pkts_open = extract_watertight_cavities(sub_open)
    s_loc_stat = project_cavity_scores_sqrt_share(
        pkts_stat, np.array([p.a_bal for p in pkts_stat], dtype=np.float64), m_loc
    )
    s_loc_open = project_cavity_scores_sqrt_share(
        pkts_open, np.array([p.a_bal for p in pkts_open], dtype=np.float64), m_loc
    )

    core_env = np.exp(-0.5 * (d_c_loc / 10.0) ** 2)
    delta_a = np.maximum(0.0, s_loc_open - s_loc_stat) * core_env

    e_std = (e_tot - float(np.mean(e_tot))) / max(float(np.std(e_tot)), 1e-12)
    coh = float(np.sum(probs[e_std <= float(np.quantile(e_std, 0.05))]))
    spin_cov = (s_mode.T * probs[None, :]) @ s_mode
    u_w = u_sel * amp_w[:, None, None]
    cov_loc = np.einsum("kl,kid,ljd->ij", spin_cov, u_w, u_w)
    return loc_idx, delta_a, cov_loc, coh, ai1_loaded, n_2q_edges_used, max_deg_used


def _predict_ai3_multires_scores(geom: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Run optional multi-resolution GVP-GNN in float64 with explicit fallback warning and status."""
    ckpt_path = resolve_ai3_checkpoint_path()
    if torch is None or not ckpt_path.is_file():
        reason = "PyTorch is unavailable" if torch is None else f"checkpoint not found at {ckpt_path}"
        warnings.warn(
            f"AI-3 GVP-GNN falling back to geometric crevice prior ({reason}).",
            UserWarning,
            stacklevel=2,
        )
        return _blind_crevice_prior(geom), False

    st = ckpt_path.stat()
    key = (str(ckpt_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    if key not in _MODEL_CACHE:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
        cfg = ckpt.get("config", {})
        model = GVPAlloMultiResNet(
            node_s_in=int(cfg.get("node_s_in", 24)),
            node_v_in=int(cfg.get("node_v_in", 4)),
            edge_s_in=int(cfg.get("edge_s_in", 9)),
            hidden_s=int(cfg.get("hidden_s", 64)),
            hidden_v=int(cfg.get("hidden_v", 8)),
            num_layers=int(cfg.get("num_layers", 3)),
        ).to(device=dev, dtype=torch.float64)
        model.load_state_dict({k: v.to(dtype=torch.float64) for k, v in ckpt["state_dict"].items()})
        model.eval()
        _MODEL_CACHE[key] = (model, dev)
    model, dev = _MODEL_CACHE[key]

    with torch.no_grad():
        feat = extract_multires_blind_features(
            geom["ca"],
            geom["comps"],
            chains=geom["chains"],
            cb_coords=geom["cb"],
            device=dev,
            dtype=torch.float64,
        )
        logits = model(feat)
        probs = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
    return probs, True


# ==============================================================================
# 4. Unified Pipeline & 7 Certified Solvers
# ==============================================================================


def _run_pipeline(
    structure: CleanedStructure,
    *,
    metadata: SolverMetadata,
    quantum_mode: str | None,
    use_ai3: bool,
    use_ai1: bool = False,
    p_steps: int = 12,
) -> SolverOutput:
    t0 = time.perf_counter()
    if len(structure.residues) == 0:
        raise ValueError("Empty structure: cannot score 0 residues.")
    struct_c, _, inv_order = _canonicalize_structure_r3_safe(structure)
    geom = _extract_canonical_geometry(struct_c)
    n = geom["n"]
    dmat_ca = geom["dmat_ca"]
    residue_keys = [r.key for r in structure.residues]

    static_pockets = extract_watertight_cavities(struct_c)
    p_mech, cmat_c = _compute_global_mechanical_coupling(
        geom["ca"], geom["chains"], geom["auth_seq_ids"], dmat_ca, static_pockets
    )
    static_p_scores = np.array(
        [pkt.a_bal * float(p_mech[i]) for i, pkt in enumerate(static_pockets)],
        dtype=np.float64,
    )
    s_stat = project_cavity_scores_sqrt_share(static_pockets, static_p_scores, n)

    if use_ai3:
        p_ai3, ai3_loaded = _predict_ai3_multires_scores(geom)
    else:
        p_ai3, ai3_loaded = None, False

    delta_a_all = np.zeros(n, dtype=np.float64)
    n_pushed = 0
    mean_coh = 0.0
    ai1_loaded_any = False
    ai1_fallback_any = False
    max_2q_edges_used = 0
    max_deg_used = 0
    if quantum_mode is not None:
        if p_ai3 is not None:
            aim_field = p_ai3
        else:
            aim_field = 0.55 * _blind_crevice_prior(geom) + 0.45 * (s_stat / max(float(np.max(s_stat)), 1e-8))
        max_p = min(6, max(2, n // 120 + 2))
        centers = _select_candidate_pocket_centers(aim_field, dmat_ca, max_pockets=max_p, min_sep_A=14.0)
        n_pushed = len(centers)
        cohs: list[float] = []
        for cid in centers:
            loc_idx, delta_a_loc, cov_loc, coh, patch_ai1_loaded, n_edges, m_deg = _run_dynamic_push_and_rescan(
                struct_c,
                geom,
                cid,
                quantum_mode=quantum_mode,
                use_ai1=use_ai1,
                p_steps=p_steps,
                push_amp_A=1.65,
                warn_ai1_fallback=(use_ai1 and not ai1_fallback_any),
            )
            if use_ai1 and len(loc_idx) >= 6:
                if patch_ai1_loaded:
                    ai1_loaded_any = True
                else:
                    ai1_fallback_any = True
            max_2q_edges_used = max(max_2q_edges_used, n_edges)
            max_deg_used = max(max_deg_used, m_deg)
            cohs.append(coh)
            delta_a_all[loc_idx] = np.maximum(delta_a_all[loc_idx], delta_a_loc * (0.50 + 0.50 * coh))
            c_abs = np.abs(cov_loc)
            c_sc = max(float(np.max(c_abs)), 1e-8)
            ix_l = np.ix_(loc_idx, loc_idx)
            cmat_c[ix_l] += 0.35 * (c_abs / c_sc)
        mean_coh = float(np.mean(cohs)) if cohs else 0.0

    s_cav_dyn = s_stat + 0.55 * delta_a_all

    if p_ai3 is not None:
        ai_min, ai_max = float(np.min(p_ai3)), float(np.max(p_ai3))
        ai_norm = (p_ai3 - ai_min) / max(ai_max - ai_min, 1e-8)
        cav_scale = max(
            float(np.quantile(s_cav_dyn[s_cav_dyn > 0.0], 0.50)) if np.any(s_cav_dyn > 0.0) else 1.0,
            1e-6,
        )
        scores_c = s_cav_dyn * (0.40 + 1.20 * ai_norm) + (0.08 * cav_scale) * (ai_norm**2)
    else:
        scores_c = s_cav_dyn

    if float(np.max(scores_c) - np.min(scores_c)) <= 1e-12:
        scores_c = _blind_crevice_prior(geom)

    scores = np.nan_to_num(scores_c[inv_order], nan=0.0, posinf=0.0, neginf=0.0)
    cmat_c = 0.5 * (cmat_c + cmat_c.T)
    np.fill_diagonal(cmat_c, 0.0)
    cmat = np.nan_to_num(cmat_c[np.ix_(inv_order, inv_order)], nan=0.0, posinf=0.0, neginf=0.0)

    return SolverOutput(
        target_id=structure.pdb_id,
        residue_keys=residue_keys,
        residue_scores=[float(x) for x in scores.tolist()],
        connectivity_matrix=[[float(v) for v in row] for row in cmat.tolist()],
        metadata=metadata,
        compute_breakdown={
            "resolution_tier": geom["tier"].value,
            "n_residues": n,
            "heavy_atom_edge_count": int(geom["heavy_atom_edge_count"]),
            "n_static_pockets": len(static_pockets),
            "n_pushed_sites": int(n_pushed),
            "max_delta_a_opened": round(float(np.max(delta_a_all)), 4),
            "mean_qw_coherence": round(mean_coh, 4),
            "max_2q_edges_used": int(max_2q_edges_used),
            "max_qubit_degree_used": int(max_deg_used),
            "ai1_checkpoint_loaded": bool(ai1_loaded_any),
            "ai1_fallback_used": bool(ai1_fallback_any),
            "ai3_checkpoint_loaded": bool(ai3_loaded),
            "ai3_fallback_used": bool(use_ai3 and not ai3_loaded),
        },
        runtime_sec=max(0.0, time.perf_counter() - t0),
    )


class QuantumCavityBackboneSolver:
    """Zero-ML dynamic cavity solver with sparse 2-local 12-qubit backbone QW push-open (``H-CQ``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_qw_backbone",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_Mid_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 12,
                "n_1q_gates": 588,
                "n_2q_gates": 576,
                "depth_2q": 120,
                "f_est": 0.1772,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 576,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p12_deg4_e24_sparse_2local_ising_vizing",
            },
            hyperparameters={"k_bits": 12, "p_steps": 12, "max_2q_edges": 24, "max_degree": 4, "push_amp_A": 1.65},
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(structure, metadata=self.metadata, quantum_mode="backbone", use_ai3=False)


class QuantumCavityCoupledSolver:
    """Zero-ML dynamic cavity solver with sparse 2-local 14-qubit coupled QW push-open (``H-CQ``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_qw_coupled",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_Mid_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 14,
                "n_1q_gates": 782,
                "n_2q_gates": 864,
                "depth_2q": 168,
                "f_est": 0.0746,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 864,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p12_stein_2local_deg6_e36_coupled_vizing",
            },
            hyperparameters={
                "k_mode": 8,
                "k_rot_max": 6,
                "p_steps": 12,
                "max_2q_edges": 36,
                "max_degree": 6,
                "push_amp_A": 1.65,
            },
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(structure, metadata=self.metadata, quantum_mode="coupled", use_ai3=False)


class QuantumCavityAI3CoupledSolver:
    """L2/L3-clean ``H-CDQ`` solver combining GVP-GNN prior with sparse 2-local 14q coupled QW."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_qw_ai3_coupled",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source="AlloBench548_L2L3Clean_5merLt0p08_MultiRes_StrictL0PendingAudit",
            leakage_clean_targets=list(_TIER1_DEV_L2L3_CLEAN_TARGETS),
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_Mid_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 14,
                "n_1q_gates": 782,
                "n_2q_gates": 864,
                "depth_2q": 168,
                "f_est": 0.0746,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 864,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p12_stein_2local_deg6_e36_coupled_vizing",
            },
            hyperparameters={
                "k_mode": 8,
                "k_rot_max": 6,
                "p_steps": 12,
                "max_2q_edges": 36,
                "max_degree": 6,
                "push_amp_A": 1.65,
            },
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(structure, metadata=self.metadata, quantum_mode="coupled", use_ai3=True)


class QuantumCavityStaticAI3Solver:
    """Strict static ablation control (``H-CD``): watertight cavity x GVP-GNN without push-open."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_static_ai3",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CD",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source="AlloBench548_L2L3Clean_5merLt0p08_MultiRes_StrictL0PendingAudit",
            leakage_clean_targets=list(_TIER1_DEV_L2L3_CLEAN_TARGETS),
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="strict_deterministic",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={"push_amp_A": 0.0},
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(structure, metadata=self.metadata, quantum_mode=None, use_ai3=True)


class QuantumCavityAI1BackboneSolver:
    """AI-1 unsupervised MPNN Meta-QW optimizing sparse 2-local 12q backbone QW at ``p=8`` (``5A_NISQ``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_ai1_qw_backbone",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source="Unsupervised_Ising_SpinGlass_ZeroAllostericLabels_CorpusAuditPending",
            leakage_clean_targets=None,
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 12,
                "n_1q_gates": 396,
                "n_2q_gates": 384,
                "depth_2q": 80,
                "f_est": 0.3155,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 384,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p8_ai1_mpnn_deg4_e24_sparse_2local_ising_vizing",
            },
            hyperparameters={
                "k_bits": 12,
                "p_steps": 8,
                "max_2q_edges": 24,
                "max_degree": 4,
                "push_amp_A": 1.65,
                "meta_controller": "mpnn_ai1",
            },
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(
            structure, metadata=self.metadata, quantum_mode="backbone", use_ai3=False, use_ai1=True, p_steps=8
        )


class QuantumCavityAI1CoupledSolver:
    """AI-1 unsupervised MPNN Meta-QW optimizing sparse 2-local 14q coupled QW at ``p=8`` (``H-CDQ``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_ai1_qw_coupled",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source="Unsupervised_Ising_SpinGlass_ZeroAllostericLabels_CorpusAuditPending",
            leakage_clean_targets=None,
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_Mid_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 14,
                "n_1q_gates": 526,
                "n_2q_gates": 576,
                "depth_2q": 112,
                "f_est": 0.1772,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 576,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p8_ai1_mpnn_stein_2local_deg6_e36_coupled_vizing",
            },
            hyperparameters={
                "k_mode": 8,
                "k_rot_max": 6,
                "p_steps": 8,
                "max_2q_edges": 36,
                "max_degree": 6,
                "push_amp_A": 1.65,
                "meta_controller": "mpnn_ai1",
            },
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(
            structure, metadata=self.metadata, quantum_mode="coupled", use_ai3=False, use_ai1=True, p_steps=8
        )


class QuantumCavityAI1AI3CoupledSolver:
    """Combined AI-1 Meta-QW (``p=8``) + AI-3 GVP-GNN + sparse 2-local 14q coupled QW (``H-CDQ``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="qca_ai1_ai3_coupled",
            family="quantum_cavity_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CDQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=True,
            training_source="AlloBench548_L2L3Clean_5merLt0p08_Plus_AI1_CorpusAuditPending",
            leakage_clean_targets=None,
            r3_policy="native_ca",
            liveness_mode=_default_qw_liveness_mode(),
            invariance_mode="strict_deterministic",
            quantum_execution_mode="statevector",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5A_Mid_NISQ",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 14,
                "n_1q_gates": 526,
                "n_2q_gates": 576,
                "depth_2q": 112,
                "f_est": 0.1772,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 576,
                "gate_basis": ["h", "rz", "rx", "cx"],
                "opaque_multi_qubit_unitary": False,
                "compilation_method": "p8_ai1_mpnn_stein_2local_deg6_e36_coupled_vizing",
            },
            hyperparameters={
                "k_mode": 8,
                "k_rot_max": 6,
                "p_steps": 8,
                "max_2q_edges": 36,
                "max_degree": 6,
                "push_amp_A": 1.65,
                "meta_controller": "mpnn_ai1",
            },
            version="1.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return _run_pipeline(
            structure, metadata=self.metadata, quantum_mode="coupled", use_ai3=True, use_ai1=True, p_steps=8
        )


__all__ = [
    "QuantumCavityAI1AI3CoupledSolver",
    "QuantumCavityAI1BackboneSolver",
    "QuantumCavityAI1CoupledSolver",
    "QuantumCavityAI3CoupledSolver",
    "QuantumCavityBackboneSolver",
    "QuantumCavityCoupledSolver",
    "QuantumCavityStaticAI3Solver",
]
