"""Track III (5A_NISQ) mechanical coarsening, 6-DOF RTB reference, and chiral phase construction.

Implements the two-stage classical-3D-to-sparse-scalar coarsening pipeline for 5A_NISQ
quantum allostery verification without shear locking:

  1. Stage A (3D Elastic Backbone -> Mechanical Graph):
     Builds a permutation- and SE(3)-invariant 3N x 3N central-force elastic Hessian
     (or accepts an externally supplied ``H_aniso`` matrix), computes its rigid-mode-free
     compliance pseudoinverse ``C_3d = H_3d^+``, 3D distance fluctuations ``R_ij^{3D}``,
     and fine-grain mechanical conductances ``W_mech``.
  2. Stage B (Mass-Orthonormal Loukas Contraction + Degree-Bounded Sparse Cycles):
     Deterministically partitions residues into ``K in {8, 12, 16}`` spatially contiguous
     Ward blocks (invariant under SE(3) + residue permutation), contracts ``W_mech`` via
     mass-orthonormal Loukas (2019) projection ``Q_P``, extracts a degree-bounded
     (``Delta_c <= 4``) Kruskal maximum spanning forest with disconnected-component guard
     (``n_comp >= 1``), and augments it with top Spielman-Srivastava (2011) effective-
     resistance leverage edges preserving ``beta_1 >= 6`` (when ``K >= 8`` and graph
     connectivity permits).
  3. Chiral 1-Cochain Phases:
     Assigns exact SE(3)- and permutation-invariant, mirror-odd antisymmetric edge phases
     ``phi_e`` with non-trivial loop flux on cycles to break time-reversal symmetry in
     1-hot chiral XY continuous-time quantum walks.
  4. 6-DOF RTB (5B_Early_FTQC) Reference & 3-DOF Shear-Locked Control:
     Provides orthonormal 6-DOF Rotations-Translations-of-Blocks (RTB) and 3-DOF
     translational Galerkin projectors for quantitative Axis-5 Mantel comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform

try:
    from evalpipe.connectivity import compare_connectivity_matrices
    from evalpipe.hygiene import CleanedStructure
except ImportError:  # pragma: no cover - standalone Qiskit/GPU runtime without evalpipe
    compare_connectivity_matrices = None  # type: ignore[assignment]
    if TYPE_CHECKING:
        from evalpipe.hygiene import CleanedStructure
    else:
        CleanedStructure = Any  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class StageAMechanicalGraph:
    """Stage A fine-grain 3D elastic compliance and scalar mechanical conductance graph."""

    h_3d: np.ndarray
    w_fine: np.ndarray
    c_3d: np.ndarray
    c_frob: np.ndarray
    r_3d: np.ndarray
    w_mech: np.ndarray
    l_fine: np.ndarray
    g_fine: np.ndarray
    r_eff_fine: np.ndarray
    n_comp_fine: int
    n_zero_3d: int


@dataclass(frozen=True)
class NISQCoarseGraph:
    """Stage B sparse scalar 5A_NISQ coarse graph and chiral 1-hot Hamiltonian inputs."""

    k_blocks: int
    n_residues: int
    blocks: list[list[int]]
    block_assignments: list[int]
    block_unit_keys: list[str]
    n_comp_coarse: int
    l_sp_norm: np.ndarray
    w_sp: np.ndarray
    w_sp_norm: np.ndarray
    w_mst: np.ndarray
    w_loukas: np.ndarray
    phases: np.ndarray
    onsite: np.ndarray
    edges_with_phases: list[tuple[int, int, float, float]]
    c_sp_lift: np.ndarray
    c_mst_lift: np.ndarray
    c_loukas_lift: np.ndarray
    r_eff_sp_lift: np.ndarray
    g_fine: np.ndarray
    r_3d: np.ndarray
    r_eff_fine: np.ndarray
    c_frob: np.ndarray
    block_centroids: np.ndarray
    row_sum_nullspace_err: float
    leverage_sum: float
    n_edges_loukas: int
    n_edges_mst: int
    n_edges_sp: int
    beta1_mst: int
    beta1_sp: int
    max_deg_sp: int
    n_triangles_sp: int
    spectral_cond_sp: float
    spectral_eps_sp_opt: float
    spectral_cond_mst: float


def canonical_residue_order(structure: CleanedStructure) -> np.ndarray:
    """Return permutation indices sorting ``structure.residues`` into canonical biological order."""
    indexed = [
        (r.chain, int(r.auth_seq_id), str(r.ins_code), str(r.key), idx) for idx, r in enumerate(structure.residues)
    ]
    indexed.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return np.asarray([item[4] for item in indexed], dtype=np.int64)


def build_anm_hessian_3d(
    coords: np.ndarray,
    *,
    cutoff: float = 12.0,
    backbone_boost: float = 10.0,
    angle_boost: float = 3.0,
    chains: np.ndarray | list[str] | None = None,
    seq_ids: np.ndarray | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a positive-semidefinite 3N x 3N central-force ANM Hessian and N x N stiffness matrix.

    Operates strictly on C-alpha coordinates and optional chain/sequence indices so outputs
    are identical across R1, R2, and R3 resolution tiers and invariant under SE(3) + permutation.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    sids = np.arange(n, dtype=np.int64) if seq_ids is None else np.asarray(seq_ids, dtype=np.int64)
    ch_arr = None if chains is None else np.asarray(chains, dtype=object)

    dmat = squareform(pdist(pts)) if n > 1 else np.zeros((1, 1), dtype=np.float64)
    h_3d = np.zeros((3 * n, 3 * n), dtype=np.float64)
    w_fine = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if d < 1e-9:
                continue
            k_ij = 0.0
            in_same = True if ch_arr is None else bool(ch_arr[i] == ch_arr[j])
            seq_diff = abs(int(sids[j]) - int(sids[i]))
            if in_same and seq_diff == 1 and d <= 4.5:
                k_ij += float(backbone_boost)
            elif in_same and seq_diff == 2 and d <= 8.0:
                k_ij += float(angle_boost)
            if d <= cutoff:
                k_ij += math.exp(-((d / 6.0) ** 2))
            if k_ij <= 0.0:
                continue
            u = (pts[i] - pts[j]) / d
            blk = k_ij * np.outer(u, u)
            si = slice(3 * i, 3 * i + 3)
            sj = slice(3 * j, 3 * j + 3)
            h_3d[si, si] += blk
            h_3d[sj, sj] += blk
            h_3d[si, sj] -= blk
            h_3d[sj, si] -= blk
            w_fine[i, j] = w_fine[j, i] = k_ij

    return 0.5 * (h_3d + h_3d.T), w_fine


def pseudoinverse_spd(
    matrix: np.ndarray,
    *,
    n_zero: int | None = None,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the symmetric spectral pseudoinverse of a positive-semidefinite matrix."""
    sym = 0.5 * (np.asarray(matrix, dtype=np.float64) + np.asarray(matrix, dtype=np.float64).T)
    if sym.size == 0:
        empty = np.zeros_like(sym)
        return empty, np.zeros(0, dtype=np.float64), empty
    evals, evecs = eigh(sym)
    inv = np.zeros_like(evals)
    start_idx = 0 if n_zero is None else max(0, int(n_zero))
    scale = max(1.0, float(evals[-1])) if evals.size > 0 else 1.0
    eff_tol = tol * scale
    for idx in range(start_idx, len(evals)):
        if float(evals[idx]) > eff_tol:
            inv[idx] = 1.0 / float(evals[idx])
    pinv = (evecs * inv[None, :]) @ evecs.T
    return 0.5 * (pinv + pinv.T), evals, evecs


def scalar_compliance_from_3d(c_3d: np.ndarray, mode: str = "frobenius") -> np.ndarray:
    """Contract a 3N x 3N compliance matrix into an N x N scalar matrix (frobenius or trace)."""
    n = int(c_3d.shape[0]) // 3
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    blocks = np.asarray(c_3d, dtype=np.float64).reshape(n, 3, n, 3)
    if mode == "trace":
        return np.einsum("iaja->ij", blocks)
    if mode == "frobenius":
        return np.sqrt(np.maximum(0.0, np.einsum("iajb,iajb->ij", blocks, blocks)))
    raise ValueError(f"Unsupported scalar compliance mode: {mode!r} (expected 'frobenius' or 'trace').")


def compute_distance_fluctuation_matrix(c_3d: np.ndarray) -> np.ndarray:
    """Compute the 3D isotropic distance-fluctuation matrix R_ij^{3D} from C_3d."""
    c_tr = scalar_compliance_from_3d(c_3d, mode="trace")
    diag_tr = np.diag(c_tr)
    r_3d = np.maximum(0.0, diag_tr[:, None] + diag_tr[None, :] - 2.0 * c_tr)
    np.fill_diagonal(r_3d, 0.0)
    return 0.5 * (r_3d + r_3d.T)


def _extract_scalar_stiffness_from_hessian(h_3d: np.ndarray) -> np.ndarray:
    """Extract an N x N non-negative scalar contact stiffness matrix from a 3N x 3N Hessian."""
    n = int(h_3d.shape[0]) // 3
    blocks = np.asarray(h_3d, dtype=np.float64).reshape(n, 3, n, 3)
    w_mat = np.sqrt(np.maximum(0.0, np.einsum("iajb,iajb->ij", blocks, blocks)))
    np.fill_diagonal(w_mat, 0.0)
    return 0.5 * (w_mat + w_mat.T)


def build_stage_a_mechanical_graph(
    coords: np.ndarray,
    *,
    h_aniso: np.ndarray | None = None,
    w_fine: np.ndarray | None = None,
    chains: np.ndarray | list[str] | None = None,
    seq_ids: np.ndarray | list[int] | None = None,
    cutoff: float = 12.0,
) -> StageAMechanicalGraph:
    """Build the Stage A shear-lock-free 3D mechanical graph and scalar conductance network."""
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if h_aniso is None:
        h_3d, w_f = build_anm_hessian_3d(pts, cutoff=cutoff, chains=chains, seq_ids=seq_ids)
    else:
        h_3d = 0.5 * (np.asarray(h_aniso, dtype=np.float64) + np.asarray(h_aniso, dtype=np.float64).T)
        if h_3d.shape != (3 * n, 3 * n):
            raise ValueError(f"h_aniso shape {h_3d.shape} does not match 3N x 3N ({3 * n}, {3 * n}).")
        w_f = _extract_scalar_stiffness_from_hessian(h_3d) if w_fine is None else np.asarray(w_fine, dtype=np.float64)

    # Detect exact multi-component rigid zero modes automatically from spectrum.
    c_3d, evals_3d, _ = pseudoinverse_spd(h_3d, n_zero=None, tol=1e-9)
    scale_3d = max(1.0, float(evals_3d[-1])) if evals_3d.size > 0 else 1.0
    n_zero_3d = int(np.sum(evals_3d <= 1e-9 * scale_3d))

    c_frob = scalar_compliance_from_3d(c_3d, mode="frobenius")
    r_3d = compute_distance_fluctuation_matrix(c_3d)

    w_mech = np.where(w_f > 0.0, w_f / np.maximum(np.sqrt(r_3d), 1e-6), 0.0)
    np.fill_diagonal(w_mech, 0.0)
    w_mech = 0.5 * (w_mech + w_mech.T)

    g_nx = nx.from_numpy_array(w_mech > 1e-14)
    n_comp_fine = max(1, int(nx.number_connected_components(g_nx))) if n > 0 else 0
    l_fine = np.diag(np.sum(w_mech, axis=1)) - w_mech
    g_fine, _, _ = pseudoinverse_spd(l_fine, n_zero=n_comp_fine, tol=1e-10)
    d_gf = np.diag(g_fine)
    r_eff_fine = np.maximum(0.0, d_gf[:, None] + d_gf[None, :] - 2.0 * g_fine)
    np.fill_diagonal(r_eff_fine, 0.0)

    return StageAMechanicalGraph(
        h_3d=h_3d,
        w_fine=w_f,
        c_3d=c_3d,
        c_frob=c_frob,
        r_3d=r_3d,
        w_mech=w_mech,
        l_fine=l_fine,
        g_fine=g_fine,
        r_eff_fine=r_eff_fine,
        n_comp_fine=n_comp_fine,
        n_zero_3d=n_zero_3d,
    )


def se3_invariant_ward_blocks(
    coords: np.ndarray,
    k_blocks: int,
    *,
    canonical_tie_keys: list[str] | None = None,
) -> list[list[int]]:
    """Deterministic SE(3)- and permutation-invariant Ward spatial clustering into K blocks.

    Orders residues by their sorted Euclidean distance spectrum (strictly SE(3) invariant),
    breaking exact symmetry ties with ``canonical_tie_keys`` when provided, runs Ward linkage,
    and sorts output blocks canonically so both partition membership and block indices
    ``0..K-1`` are invariant under SE(3) transformations and input residue permutations.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return []
    k_eff = max(1, min(int(k_blocks), n))
    if k_eff == 1:
        return [list(range(n))]

    dmat = squareform(pdist(pts))
    if canonical_tie_keys is not None:
        if len(canonical_tie_keys) != n:
            raise ValueError(f"canonical_tie_keys length ({len(canonical_tie_keys)}) != n ({n}).")
        # Biological residue keys are strictly SE(3) x S_N invariant and immune to
        # 1e-15 floating-point rotation jitter on symmetric helices and homo-oligomers.
        order = sorted(range(n), key=lambda i: str(canonical_tie_keys[i]))
    else:
        keys = [tuple(np.round(np.sort(dmat[i]), 6)) for i in range(n)]
        order = sorted(range(n), key=lambda i: keys[i])

    if k_eff == n:
        return [[idx] for idx in order]

    dmat_ord = dmat[np.ix_(order, order)]
    y_cond = squareform(dmat_ord, checks=False)
    # Snap symmetry-equivalent distances within 1e-9 * scale to identical cluster means
    # so Ward linkage breaks exact geometric ties deterministically across SE(3) frames.
    if y_cond.size > 1:
        y_scale = max(float(np.max(y_cond)), 1.0)
        snap_tol = 1e-9 * y_scale
        sort_idx = np.argsort(y_cond, kind="mergesort")
        y_sorted = y_cond[sort_idx]
        breaks = np.flatnonzero(np.diff(y_sorted) > snap_tol) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [y_sorted.size]))
        counts = (ends - starts).astype(np.float64)
        means = np.round(np.add.reduceat(y_sorted, starts) / counts, 6)
        y_snapped_sorted = np.repeat(means, ends - starts)
        y_cond = np.empty_like(y_cond)
        y_cond[sort_idx] = y_snapped_sorted
    z_link = linkage(y_cond, method="ward")
    raw_labels = fcluster(z_link, t=k_eff, criterion="maxclust")
    groups: dict[int, list[int]] = {}
    for pos, lbl in enumerate(raw_labels):
        groups.setdefault(int(lbl), []).append(int(order[pos]))
    rank_of = {idx: pos for pos, idx in enumerate(order)}
    return sorted(
        (sorted(members) for members in groups.values()),
        key=lambda grp: min(rank_of[i] for i in grp),
    )


def block_assignments_from_blocks(blocks: list[list[int]], n_residues: int) -> list[int]:
    """Convert a list of block member index lists into a length-N block assignment vector."""
    assignments = [-1] * int(n_residues)
    for b_idx, members in enumerate(blocks):
        for res_i in members:
            assignments[int(res_i)] = int(b_idx)
    if any(v < 0 for v in assignments):
        raise ValueError("Blocks do not cover all residues.")
    return assignments


def build_chiral_edge_phases(
    coords: np.ndarray,
    blocks: list[list[int]],
    w_sp: np.ndarray,
    *,
    chains: np.ndarray | list[str] | None = None,
    seq_ids: np.ndarray | list[int] | None = None,
    phi_scale: float = math.pi / 2.0,
) -> np.ndarray:
    """Build exact SE(3)- and permutation-invariant, mirror-odd antisymmetric chiral phases.

    Uses each coarse block's centroid relative to the global center of mass ``u_a = r_a - r_bar``
    and its oriented polypeptide backbone dipole ``d_a`` (accumulated along canonical chain
    sequence order) to form the exact antisymmetric SO(3)-invariant pseudoscalar
    ``tau_{ab} = ((u_a x u_b) . (d_a + d_b)) / (||u_a|| ||u_b|| ||d_a + d_b|| + eps)``.

    Properties:
    - Antisymmetric: ``phi[b, a] == -phi[a, b]``, ``phi[a, a] == 0``.
    - Strictly SE(3)-invariant (``<= 1e-12``) and mirror-odd (flips sign under improper
      reflections ``det(R) = -1``, encoding L-amino-acid chirality).
    - Non-exact 1-cochain on generic 3D protein cycles (nonzero gauge-invariant loop flux).
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    k = len(blocks)
    phases = np.zeros((k, k), dtype=np.float64)
    if k <= 1 or n == 0:
        return phases

    sids = np.arange(n, dtype=np.int64) if seq_ids is None else np.asarray(seq_ids, dtype=np.int64)
    ch_arr = np.full(n, "A", dtype=object) if chains is None else np.asarray(chains, dtype=object)

    # Order residues per chain by sequence ID so local backbone tangents are permutation-invariant.
    chain_groups: dict[Any, list[int]] = {}
    for i in range(n):
        chain_groups.setdefault(ch_arr[i], []).append(i)
    r_global = np.mean(pts, axis=0)
    tangents = np.zeros((n, 3), dtype=np.float64)
    for members in chain_groups.values():
        ordered = sorted(members, key=lambda idx: (int(sids[idx]), idx))
        m_len = len(ordered)
        for pos, idx in enumerate(ordered):
            if m_len == 1:
                vec = pts[idx] - r_global
            elif pos == 0:
                vec = pts[ordered[1]] - pts[idx]
            elif pos == m_len - 1:
                vec = pts[idx] - pts[ordered[m_len - 2]]
            else:
                vec = pts[ordered[pos + 1]] - pts[ordered[pos - 1]]
            norm_v = float(np.linalg.norm(vec))
            tangents[idx] = vec / norm_v if norm_v > 1e-12 else np.zeros(3, dtype=np.float64)

    centroids = np.asarray([np.mean(pts[b], axis=0) for b in blocks], dtype=np.float64)
    u_vecs = centroids - r_global[None, :]
    dipoles = np.asarray([np.sum(tangents[b], axis=0) for b in blocks], dtype=np.float64)

    for a in range(k):
        for b in range(a + 1, k):
            if float(w_sp[a, b]) <= 1e-14:
                continue
            d_sum = dipoles[a] + dipoles[b]
            denom = (
                float(np.linalg.norm(u_vecs[a])) * float(np.linalg.norm(u_vecs[b])) * float(np.linalg.norm(d_sum))
                + 1e-12
            )
            cross_ab = np.cross(u_vecs[a], u_vecs[b])
            tau_ab = float(np.dot(cross_ab, d_sum)) / denom
            phi_ab = float(phi_scale * math.tanh(2.5 * tau_ab))
            phases[a, b] = phi_ab
            phases[b, a] = -phi_ab

    return phases


def coarsen_to_nisq_graph(
    coords: np.ndarray,
    *,
    k_blocks: int = 8,
    delta_max: int = 4,
    max_edge_ratio: float = 1.75,
    h_aniso: np.ndarray | None = None,
    w_fine: np.ndarray | None = None,
    chains: np.ndarray | list[str] | None = None,
    seq_ids: np.ndarray | list[int] | None = None,
    residue_keys: list[str] | None = None,
    cutoff: float = 12.0,
) -> NISQCoarseGraph:
    """Run the complete two-stage 5A_NISQ coarsening pipeline to ``K`` sparse chiral blocks.

    Guarantees:
    - Mass-orthonormal Loukas contraction ``Q_P^T L_mech Q_P`` preserving exact zero-sum nullspace.
    - Degree-bounded spanning forest (``Delta_c <= delta_max`` when realizable) with
      disconnected-component safety guard (``n_comp >= 1``).
    - Spielman-Srivastava leverage cycle augmentation preserving ``beta_1 >= 6`` for ``K >= 8``
      whenever the Loukas quotient graph has sufficient edges under ``Delta_c <= delta_max``.
    - SE(3) + permutation invariance (``<= 1e-6``) on ``L_sp_norm``, ``phases``, and blocks.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if n < 2:
        raise ValueError(f"coarsen_to_nisq_graph requires at least 2 residues (got {n}).")

    stage_a = build_stage_a_mechanical_graph(
        pts,
        h_aniso=h_aniso,
        w_fine=w_fine,
        chains=chains,
        seq_ids=seq_ids,
        cutoff=cutoff,
    )

    k_eff = max(2, min(int(k_blocks), n))
    blocks = se3_invariant_ward_blocks(pts, k_eff, canonical_tie_keys=residue_keys)
    k_actual = len(blocks)
    block_assign = block_assignments_from_blocks(blocks, n)
    if residue_keys is not None:
        unit_keys = [min(str(residue_keys[i]) for i in blk) for blk in blocks]
    else:
        unit_keys = [f"blk_{a}" for a in range(k_actual)]

    sizes = np.asarray([len(b) for b in blocks], dtype=np.float64)
    p_lift = np.zeros((n, k_actual), dtype=np.float64)
    for b_idx, members in enumerate(blocks):
        p_lift[members, b_idx] = 1.0
    q_p = p_lift / np.sqrt(sizes)[None, :]

    w_loukas = p_lift.T @ stage_a.w_mech @ p_lift
    np.fill_diagonal(w_loukas, 0.0)
    w_loukas = 0.5 * (w_loukas + w_loukas.T)

    g_lk_nx = nx.from_numpy_array(w_loukas > 1e-14)
    n_comp_lk = max(1, int(nx.number_connected_components(g_lk_nx)))
    l_loukas = np.diag(np.sum(w_loukas, axis=1)) - w_loukas
    l_loukas_pinv, _, _ = pseudoinverse_spd(l_loukas, n_zero=n_comp_lk, tol=1e-10)

    all_edges: list[tuple[int, int, float, float, float]] = []
    for i in range(k_actual):
        for j in range(i + 1, k_actual):
            w_val = float(w_loukas[i, j])
            if w_val > 1e-14:
                r_eff = max(
                    0.0,
                    float(l_loukas_pinv[i, i] + l_loukas_pinv[j, j] - 2.0 * l_loukas_pinv[i, j]),
                )
                all_edges.append((i, j, w_val, r_eff, w_val * r_eff))
    leverage_sum = float(sum(e[4] for e in all_edges))

    # Step 1: Degree-Bounded Kruskal Maximum Spanning Forest (Delta <= delta_max).
    all_edges_by_w = sorted(all_edges, key=lambda e: (-round(e[2], 12), e[0], e[1]))
    parent = list(range(k_actual))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deg = [0] * k_actual
    mst_edges: set[tuple[int, int]] = set()
    target_tree_edges = k_actual - n_comp_lk
    for i, j, _w, _r, _lev in all_edges_by_w:
        ri, rj = _find(i), _find(j)
        if ri != rj and deg[i] < delta_max and deg[j] < delta_max:
            parent[ri] = rj
            mst_edges.add((i, j))
            deg[i] += 1
            deg[j] += 1

    if len(mst_edges) < target_tree_edges:
        for i, j, _w, _r, _lev in all_edges_by_w:
            ri, rj = _find(i), _find(j)
            if ri != rj:
                parent[ri] = rj
                mst_edges.add((i, j))
                deg[i] += 1
                deg[j] += 1

    w_mst = np.zeros((k_actual, k_actual), dtype=np.float64)
    for i, j in mst_edges:
        w_mst[i, j] = w_mst[j, i] = w_loukas[i, j]

    # Step 2: Top Spielman-Srivastava leverage cycle edges under Delta <= delta_max.
    max_edges = min(k_actual * delta_max // 2, math.floor(max_edge_ratio * k_actual))
    rem_edges = [e for e in all_edges if (e[0], e[1]) not in mst_edges]
    rem_edges.sort(key=lambda e: (-round(e[4], 12), -round(e[2], 12), e[0], e[1]))
    sp_edges = set(mst_edges)
    deg_sp = list(deg)
    for i, j, _w, _r, _lev in rem_edges:
        if len(sp_edges) >= max_edges:
            break
        if deg_sp[i] < delta_max and deg_sp[j] < delta_max:
            sp_edges.add((i, j))
            deg_sp[i] += 1
            deg_sp[j] += 1

    w_sp = np.zeros((k_actual, k_actual), dtype=np.float64)
    for i, j in sp_edges:
        w_sp[i, j] = w_sp[j, i] = w_loukas[i, j]

    l_sp_c = np.diag(np.sum(w_sp, axis=1)) - w_sp
    l_mst_c = np.diag(np.sum(w_mst, axis=1)) - w_mst

    # Component-safe spectral distortion on ker(L_loukas)^\perp (handles n_comp >= 1).
    evals_lk, evecs_lk = eigh(l_loukas)
    if k_actual > n_comp_lk:
        u_pos = evecs_lk[:, n_comp_lk:]
        pos_ev = np.maximum(evals_lk[n_comp_lk:], 1e-12)
        inv_sq_lk = np.diag(1.0 / np.sqrt(pos_ev))
        m_sp = inv_sq_lk @ u_pos.T @ l_sp_c @ u_pos @ inv_sq_lk
        re_sp = np.linalg.eigvalsh(0.5 * (m_sp + m_sp.T))
        kappa_sp = float(re_sp[-1] / max(float(re_sp[0]), 1e-12))
        eps_sp_opt = float((kappa_sp - 1.0) / (kappa_sp + 1.0))

        m_mst = inv_sq_lk @ u_pos.T @ l_mst_c @ u_pos @ inv_sq_lk
        re_mst = np.linalg.eigvalsh(0.5 * (m_mst + m_mst.T))
        kappa_mst = float(re_mst[-1] / max(float(re_mst[0]), 1e-12))
    else:
        kappa_sp = 1.0
        eps_sp_opt = 0.0
        kappa_mst = 1.0

    # Mass-orthonormal Loukas operators L_norm = D_S^{-1/2} L_c D_S^{-1/2}.
    inv_s = 1.0 / np.sqrt(sizes)
    l_sp_norm = (inv_s[:, None] * l_sp_c) * inv_s[None, :]
    l_mst_norm = (inv_s[:, None] * l_mst_c) * inv_s[None, :]
    l_lk_norm = (inv_s[:, None] * l_loukas) * inv_s[None, :]
    w_sp_norm = (inv_s[:, None] * w_sp) * inv_s[None, :]

    g_sp_norm, _, _ = pseudoinverse_spd(l_sp_norm, n_zero=n_comp_lk, tol=1e-10)
    g_mst_norm, _, _ = pseudoinverse_spd(l_mst_norm, n_zero=n_comp_lk, tol=1e-10)
    g_lk_norm, _, _ = pseudoinverse_spd(l_lk_norm, n_zero=n_comp_lk, tol=1e-10)

    c_sp_lift = q_p @ g_sp_norm @ q_p.T
    c_mst_lift = q_p @ g_mst_norm @ q_p.T
    c_lk_lift = q_p @ g_lk_norm @ q_p.T
    row_sum_err = float(np.max(np.abs(np.sum(c_sp_lift, axis=1))))

    l_sp_pinv, _, _ = pseudoinverse_spd(l_sp_c, n_zero=n_comp_lk, tol=1e-10)
    d_sp = np.diag(l_sp_pinv)
    r_eff_sp_blk = np.maximum(0.0, d_sp[:, None] + d_sp[None, :] - 2.0 * l_sp_pinv)
    r_eff_sp_lift = p_lift @ r_eff_sp_blk @ p_lift.T

    # Chiral 1-cochain phases & normalized dimensionless 1-hot Hamiltonian parameters.
    phases = build_chiral_edge_phases(pts, blocks, w_sp, chains=chains, seq_ids=seq_ids)
    w_norm_scale = max(float(np.linalg.norm(w_sp_norm, ord=2)), 1e-12)
    w_dimless = w_sp_norm / w_norm_scale
    onsite = np.sum(w_dimless, axis=1)
    edges_with_phases = [
        (i, j, float(w_dimless[i, j]), float(phases[i, j]))
        for i, j in sorted(sp_edges)
        if float(w_dimless[i, j]) > 1e-14
    ]

    g_sp_nx = nx.Graph()
    g_sp_nx.add_nodes_from(range(k_actual))
    g_sp_nx.add_edges_from(sp_edges)
    n_triangles = int(sum(nx.triangles(g_sp_nx).values()) // 3)
    centroids = np.asarray([np.mean(pts[b], axis=0) for b in blocks], dtype=np.float64)

    return NISQCoarseGraph(
        k_blocks=k_actual,
        n_residues=n,
        blocks=blocks,
        block_assignments=block_assign,
        block_unit_keys=unit_keys,
        n_comp_coarse=n_comp_lk,
        l_sp_norm=l_sp_norm,
        w_sp=w_sp,
        w_sp_norm=w_sp_norm,
        w_mst=w_mst,
        w_loukas=w_loukas,
        phases=phases,
        onsite=onsite,
        edges_with_phases=edges_with_phases,
        c_sp_lift=c_sp_lift,
        c_mst_lift=c_mst_lift,
        c_loukas_lift=c_lk_lift,
        r_eff_sp_lift=r_eff_sp_lift,
        g_fine=stage_a.g_fine,
        r_3d=stage_a.r_3d,
        r_eff_fine=stage_a.r_eff_fine,
        c_frob=stage_a.c_frob,
        block_centroids=centroids,
        row_sum_nullspace_err=row_sum_err,
        leverage_sum=leverage_sum,
        n_edges_loukas=len(all_edges),
        n_edges_mst=len(mst_edges),
        n_edges_sp=len(sp_edges),
        beta1_mst=len(mst_edges) - k_actual + n_comp_lk,
        beta1_sp=len(sp_edges) - k_actual + n_comp_lk,
        max_deg_sp=max(deg_sp) if deg_sp else 0,
        n_triangles_sp=n_triangles,
        spectral_cond_sp=kappa_sp,
        spectral_eps_sp_opt=eps_sp_opt,
        spectral_cond_mst=kappa_mst,
    )


def coarsen_structure_to_nisq(
    structure: CleanedStructure,
    *,
    k_blocks: int = 8,
    delta_max: int = 4,
    h_aniso: np.ndarray | None = None,
) -> tuple[NISQCoarseGraph, np.ndarray, np.ndarray]:
    """Canonicalize ``structure`` and coarsen it into a SE(3)+permutation-invariant NISQ graph.

    Returns ``(coarse_graph_in_canonical_order, order, inv_order)``.
    """
    order = canonical_residue_order(structure)
    n = len(structure.residues)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)

    pts_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]
    chains_c = [structure.residues[int(i)].chain for i in order]
    sids_c = [int(structure.residues[int(i)].auth_seq_id) for i in order]
    keys_c = [str(structure.residues[int(i)].key) for i in order]

    h_c = None
    if h_aniso is not None:
        idx_3d = np.empty(3 * n, dtype=np.int64)
        for pos, orig_i in enumerate(order):
            idx_3d[3 * pos : 3 * pos + 3] = [3 * orig_i, 3 * orig_i + 1, 3 * orig_i + 2]
        h_c = np.asarray(h_aniso, dtype=np.float64)[np.ix_(idx_3d, idx_3d)]

    coarse = coarsen_to_nisq_graph(
        pts_c,
        k_blocks=k_blocks,
        delta_max=delta_max,
        h_aniso=h_c,
        chains=chains_c,
        seq_ids=sids_c,
        residue_keys=keys_c,
    )
    return coarse, order, inv_order


# =============================================================================
# 6-DOF RTB (5B_Early_FTQC) Reference & 3-DOF Shear-Locked Control
# =============================================================================


def build_global_rigid_modes(coords: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    """Build an orthonormal 3N x 6 basis of global rigid translations and rotations."""
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    m = np.ones(n, dtype=np.float64) if masses is None else np.asarray(masses, dtype=np.float64)
    r0 = np.sum(m[:, None] * pts, axis=0) / np.sum(m)
    dr = pts - r0[None, :]
    cols: list[np.ndarray] = []
    for alpha in range(3):
        v = np.zeros((n, 3), dtype=np.float64)
        v[:, alpha] = np.sqrt(m)
        cols.append(v.reshape(-1))
    for alpha in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[alpha] = 1.0
        v = np.sqrt(m)[:, None] * np.cross(e[None, :], dr)
        cols.append(v.reshape(-1))
    q_mat, _ = np.linalg.qr(np.column_stack(cols))
    return q_mat


def build_3dof_trans_projector(
    blocks: list[list[int]],
    n: int,
    masses: np.ndarray | None = None,
) -> np.ndarray:
    """Build the shear-locked 3-DOF purely translational Galerkin block projector."""
    m = np.ones(n, dtype=np.float64) if masses is None else np.asarray(masses, dtype=np.float64)
    k = len(blocks)
    p_mat = np.zeros((3 * n, 3 * k), dtype=np.float64)
    for b_idx, idxs in enumerate(blocks):
        m_blk = float(np.sum(m[idxs]))
        for i in idxs:
            w = math.sqrt(float(m[i]) / m_blk)
            for a in range(3):
                p_mat[3 * i + a, 3 * b_idx + a] = w
    return p_mat


def build_6dof_rtb_projector(
    coords: np.ndarray,
    blocks: list[list[int]],
    *,
    masses: np.ndarray | None = None,
    inertia_tol: float = 1e-10,
) -> tuple[np.ndarray, list[int]]:
    """Build the orthonormal 6-DOF Rotations-Translations-of-Blocks (RTB) projector.

    Automatically handles degenerate singleton (3-DOF), collinear (5-DOF), and planar/3D
    (6-DOF) blocks via principal inertia tensor eigendecomposition, guaranteeing exact
    orthonormality ``P^T P = I`` and preservation of all 6 global rigid-body modes.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    m = np.ones(n, dtype=np.float64) if masses is None else np.asarray(masses, dtype=np.float64)
    cols: list[np.ndarray] = []
    block_dofs: list[int] = []

    for idxs in blocks:
        idx_arr = np.asarray(idxs, dtype=np.int64)
        m_blk = m[idx_arr]
        m_tot = float(np.sum(m_blk))
        r_blk = pts[idx_arr]
        r_cm = np.sum(m_blk[:, None] * r_blk, axis=0) / m_tot
        dr = r_blk - r_cm[None, :]

        for alpha in range(3):
            col = np.zeros((n, 3), dtype=np.float64)
            col[idx_arr, alpha] = np.sqrt(m_blk / m_tot)
            cols.append(col.reshape(-1))

        inertia = np.zeros((3, 3), dtype=np.float64)
        for mj, dvec in zip(m_blk, dr, strict=True):
            inertia += float(mj) * (float(np.dot(dvec, dvec)) * np.eye(3) - np.outer(dvec, dvec))
        inertia = 0.5 * (inertia + inertia.T)
        evals, evecs = eigh(inertia)
        rot_count = 0
        for k_idx in (2, 1, 0):
            if float(evals[k_idx]) > inertia_tol:
                q_vec = evecs[:, k_idx]
                rot_disp = np.sqrt(m_blk)[:, None] * np.cross(q_vec[None, :], dr) / math.sqrt(float(evals[k_idx]))
                col = np.zeros((n, 3), dtype=np.float64)
                col[idx_arr, :] = rot_disp
                cols.append(col.reshape(-1))
                rot_count += 1
        block_dofs.append(3 + rot_count)

    return np.column_stack(cols), block_dofs


def compare_rtb_vs_3dof_mantel(
    coords: np.ndarray,
    k_blocks: int,
    *,
    chains: np.ndarray | list[str] | None = None,
    seq_ids: np.ndarray | list[int] | None = None,
    h_3d: np.ndarray | None = None,
    canonical_tie_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Compare 6-DOF RTB (5B_Early_FTQC) vs. 3-DOF shear-locked control via evalpipe Axis-5 Mantel."""
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if h_3d is None:
        h_mat, _ = build_anm_hessian_3d(pts, cutoff=12.0, chains=chains, seq_ids=seq_ids)
    else:
        h_mat = 0.5 * (np.asarray(h_3d, dtype=np.float64) + np.asarray(h_3d, dtype=np.float64).T)

    c_full, evals_full, _ = pseudoinverse_spd(h_mat, n_zero=None, tol=1e-9)
    n_zero_full = int(np.sum(evals_full <= 1e-9 * max(1.0, float(evals_full[-1]))))
    c_full_frob = scalar_compliance_from_3d(c_full, mode="frobenius")
    dmat_ca = squareform(pdist(pts))

    blocks = se3_invariant_ward_blocks(pts, k_blocks, canonical_tie_keys=canonical_tie_keys)
    p_rtb, block_dofs = build_6dof_rtb_projector(pts, blocks)
    h_rtb = 0.5 * (p_rtb.T @ h_mat @ p_rtb + (p_rtb.T @ h_mat @ p_rtb).T)
    c_rtb_sub, evals_rtb, _ = pseudoinverse_spd(h_rtb, n_zero=None, tol=1e-9)
    c_rtb_frob = scalar_compliance_from_3d(p_rtb @ c_rtb_sub @ p_rtb.T, mode="frobenius")

    p_tr = build_3dof_trans_projector(blocks, n)
    h_tr = 0.5 * (p_tr.T @ h_mat @ p_tr + (p_tr.T @ h_mat @ p_tr).T)
    evals_tr, _ = eigh(h_tr)
    c_tr_sub3, _, _ = pseudoinverse_spd(h_tr, n_zero=3, tol=1e-9)
    c_tr_sub6, _, _ = pseudoinverse_spd(h_tr, n_zero=min(6, h_tr.shape[0]), tol=1e-9)
    c_tr_frob3 = scalar_compliance_from_3d(p_tr @ c_tr_sub3 @ p_tr.T, mode="frobenius")
    c_tr_frob6 = scalar_compliance_from_3d(p_tr @ c_tr_sub6 @ p_tr.T, mode="frobenius")

    a5_rtb = compare_connectivity_matrices(c_full_frob, c_rtb_frob, ca_dmat=dmat_ca)
    a5_tr3 = compare_connectivity_matrices(c_full_frob, c_tr_frob3, ca_dmat=dmat_ca)
    a5_tr6 = compare_connectivity_matrices(c_full_frob, c_tr_frob6, ca_dmat=dmat_ca)

    return {
        "n_residues": n,
        "k_blocks": len(blocks),
        "d_rtb": int(p_rtb.shape[1]),
        "d_trans": int(p_tr.shape[1]),
        "block_dofs": block_dofs,
        "orthonormality_max_err": float(np.max(np.abs(p_rtb.T @ p_rtb - np.eye(p_rtb.shape[1])))),
        "full_n_zero_modes": n_zero_full,
        "rtb_n_zero_modes": int(np.sum(evals_rtb <= 1e-8)),
        "trans_n_zero_modes": int(np.sum(evals_tr <= 1e-8)),
        "axis5_mantel_rtb": float(a5_rtb["mantel_spearman_rho"]),
        "axis5_rtb_passed": bool(a5_rtb["coarsening_fidelity_passed"]),
        "axis5_mantel_trans_drop3": float(a5_tr3["mantel_spearman_rho"]),
        "axis5_mantel_trans_drop6": float(a5_tr6["mantel_spearman_rho"]),
        "axis5_trans_drop3_passed": bool(a5_tr3["coarsening_fidelity_passed"]),
        "axis5_trans_drop6_passed": bool(a5_tr6["coarsening_fidelity_passed"]),
    }


__all__ = [
    "NISQCoarseGraph",
    "StageAMechanicalGraph",
    "block_assignments_from_blocks",
    "build_3dof_trans_projector",
    "build_6dof_rtb_projector",
    "build_anm_hessian_3d",
    "build_chiral_edge_phases",
    "build_global_rigid_modes",
    "build_stage_a_mechanical_graph",
    "canonical_residue_order",
    "coarsen_structure_to_nisq",
    "coarsen_to_nisq_graph",
    "compare_rtb_vs_3dof_mantel",
    "compute_distance_fluctuation_matrix",
    "pseudoinverse_spd",
    "scalar_compliance_from_3d",
    "se3_invariant_ward_blocks",
]
