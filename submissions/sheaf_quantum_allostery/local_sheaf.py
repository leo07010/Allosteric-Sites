"""Local Persistent Sheaf Laplacian (PSL-Cavity), HSE-Overhang enclosure, burial residualization,
rank-probit fusion, and dual blind/seeded readouts.

Implements Module A of the unified first-principles framework:
  - C-alpha-native nested Vietoris-Rips 2-skeleton balls ``V_6 <= V_9 <= V_12`` (``eps_cap = 8.0 A``)
    with strictly positive affine-shifted Wimley-White hydrophobic stalk ``q_j in [0.25, 2.00]``.
  - Exact Schur-complement up-Persistent Sheaf Laplacian ``Delta_{0,up}^{X,Y} = A - B C^+ B^T``
    (0% zero-coverage on connected residues, exact ``|V_6| = 1`` singleton boundary).
  - ``O(3) x S_N``-invariant directional asymmetry (``b_iso``, ``compute_ca_directional_asymmetry``)
    and ``C^2``-smooth ``HSE-Overhang`` cavity enclosure (``compute_cavity_enclosure``).
  - Tier-aware pocket-wall accessible surface mask (``compute_accessible_surface_mask``) and 1D
    Gaussian Nadaraya-Watson burial residualization against ``b_iso`` / ``nbr10`` (preserving exact
    ``SE(3) x S_N <= 1e-6`` invariance).
  - Exact finite-N tie-snapping unit-variance rank-probit free-energy fusion
    (``rank_probit_unit_var``, ``fuse_channels_rank_probit``; ``Var_marg == 1`` over active mask).
  - Dual-mode readouts:
      * Blind: cumulant-generating-function selective leverage (``blind_cgf_selective_leverage``),
        Bayesian cavity marginalization (``blind_bayesian_cavity_leverage``), and uniform bivariate
        ``(d, b_bar)`` Gaussian NW distal leverage (``blind_marginalized_distal_leverage``,
        ``d_uv >= min(12.0, 0.5*diam)``; chunked exact NW for ``|E_dist| <= 12,000`` and
        single-pass ``32 x 12`` bilinear-interpolated NW for larger proteins).
      * Seeded: symmetry-complete homomeric chain union ``A = union_c A_c`` + shell ``(d_i, b_i)``
        heteroscedastic (mean + variance) standardization (``seeded_heteroscedastic_readout``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, rankdata

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ResolutionTier

from .constants import (
    BLIND_NW_EXACT_THRESHOLD,
    BLIND_NW_GRID_B,
    BLIND_NW_GRID_D,
    BURIAL_ASYM_CORE_PERCENTILE,
    BURIAL_SURFACE_PERCENTILE,
    CAV_MASS_R_A,
    CAV_MASS_SIGMA_A,
    CAV_WALL_R0_A,
    CAV_WALL_R_MAX_A,
    CAV_WALL_R_MIN_A,
    CAV_WALL_SIGMA_A,
    DISTAL_EUCLIDEAN_CUTOFF_A,
    POCKET_WALL_SHELL_A,
    PSL_EDGE_CAP_Q1_A,
    PSL_R_FLOOR_A,
    PSL_RADII,
    RSASA_EXPOSED_MIN,
    RSASA_WALL_ANCHOR_MIN,
    ZERO_MODE_REL_TOL,
    normalize_aa3,
)


@dataclass(frozen=True)
class LocalSheafComplex:
    """Oriented Vietoris-Rips 2-skeleton on a local vertex subset with scalar sheaf labels ``q``."""

    vertices: np.ndarray
    coords: np.ndarray
    q: np.ndarray
    edges: list[tuple[int, int]]
    edge_lengths: np.ndarray
    triangles: list[tuple[int, int, int]]


def build_vr_2skeleton(
    global_indices: np.ndarray,
    all_coords: np.ndarray,
    all_q: np.ndarray,
    eps_edge: float,
    eps_tri: float | None = None,
) -> LocalSheafComplex:
    """Build deterministic Vietoris-Rips 2-skeleton on given vertices (``SE(3) x S_N`` invariant)."""
    verts = np.asarray(global_indices, dtype=np.int64)
    m = int(verts.size)
    coords = np.asarray(all_coords[verts], dtype=np.float64)
    q = np.asarray(all_q[verts], dtype=np.float64)
    if eps_tri is None:
        eps_tri = eps_edge
    if m <= 1:
        return LocalSheafComplex(verts, coords, q, [], np.zeros(0, dtype=np.float64), [])

    dmat = squareform(pdist(coords))
    iu, ju = np.where(np.triu(dmat <= eps_edge, k=1))
    edges = [(int(u), int(v)) for u, v in zip(iu.tolist(), ju.tolist(), strict=True)]
    edge_lens = np.maximum(dmat[iu, ju], PSL_R_FLOOR_A) if iu.size > 0 else np.zeros(0, dtype=np.float64)

    triangles: list[tuple[int, int, int]] = []
    if eps_tri > 0.0 and len(edges) >= 3:
        adj_tri = (dmat <= eps_tri) & (~np.eye(m, dtype=bool))
        for u in range(m):
            nbrs_u = np.flatnonzero(adj_tri[u, u + 1 :]) + (u + 1)
            k_u = int(nbrs_u.size)
            if k_u < 2:
                continue
            for idx_a in range(k_u):
                v = int(nbrs_u[idx_a])
                for idx_b in range(idx_a + 1, k_u):
                    w = int(nbrs_u[idx_b])
                    if adj_tri[v, w]:
                        triangles.append((u, v, w))

    return LocalSheafComplex(verts, coords, q, edges, edge_lens, triangles)


def sheaf_coboundary_matrices(cpx: LocalSheafComplex) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact Wei & Wei (2024) Ex. 2.5 cellular sheaf coboundaries ``d^0`` and ``d^1``."""
    m = int(cpx.vertices.size)
    ne = len(cpx.edges)
    nt = len(cpx.triangles)
    d0 = np.zeros((ne, m), dtype=np.float64)
    edge_to_idx: dict[tuple[int, int], int] = {}
    for ei, (u, v) in enumerate(cpx.edges):
        edge_to_idx[(u, v)] = ei
        r = float(cpx.edge_lengths[ei])
        d0[ei, u] = -float(cpx.q[v]) / r
        d0[ei, v] = float(cpx.q[u]) / r

    d1 = np.zeros((nt, ne), dtype=np.float64)
    for ti, (u, v, w) in enumerate(cpx.triangles):
        e_uv = edge_to_idx[(u, v)]
        e_uw = edge_to_idx[(u, w)]
        e_vw = edge_to_idx[(v, w)]
        r_uv = float(cpx.edge_lengths[e_uv])
        r_uw = float(cpx.edge_lengths[e_uw])
        r_vw = float(cpx.edge_lengths[e_vw])
        d1[ti, e_vw] = float(cpx.q[u]) / (r_uv * r_uw)
        d1[ti, e_uw] = -float(cpx.q[v]) / (r_uv * r_vw)
        d1[ti, e_uv] = float(cpx.q[w]) / (r_uw * r_vw)

    return d0, d1


def persistent_sheaf_laplacian_up_schur(
    d_Y_q: np.ndarray,
    x_indices: np.ndarray,
    pinv_rcond: float = 1e-12,
) -> np.ndarray:
    """Compute exact up-Persistent Sheaf Laplacian ``Delta_{q,up}^{X,Y} = A - B C^+ B^T``."""
    n_Y = int(d_Y_q.shape[1])
    x_idx = np.asarray(x_indices, dtype=np.int64)
    n_X = int(x_idx.size)
    if n_X == 0 or d_Y_q.shape[0] == 0:
        return np.zeros((n_X, n_X), dtype=np.float64)

    mask_X = np.zeros(n_Y, dtype=bool)
    mask_X[x_idx] = True
    i_idx = np.flatnonzero(~mask_X)

    D_X = d_Y_q[:, x_idx].T
    A = D_X @ D_X.T
    if i_idx.size == 0:
        return 0.5 * (A + A.T)

    D_I = d_Y_q[:, i_idx].T
    B = D_X @ D_I.T
    C = D_I @ D_I.T
    C_pinv = np.linalg.pinv(C, rcond=pinv_rcond)
    L_up = A - B @ C_pinv @ B.T
    return 0.5 * (L_up + L_up.T)


def spectral_summary_psd(L: np.ndarray, zero_rel_tol: float = ZERO_MODE_REL_TOL) -> dict[str, float]:
    """Extract ``SE(3) x S_N``-invariant harmonic and non-harmonic spectral invariants of a PSD matrix."""
    n = int(L.shape[0])
    if n == 0:
        return {"betti": 0.0, "fiedler": 0.0, "mean_nz": 0.0, "lambda_max": 0.0, "trace": 0.0, "n_pos": 0.0}
    evals = np.linalg.eigvalsh(0.5 * (L + L.T))
    evals = np.maximum(evals, 0.0)
    lam_max = float(evals[-1])
    tol = zero_rel_tol * max(1.0, lam_max)
    pos = evals[evals > tol]
    return {
        "betti": float(n - int(pos.size)),
        "fiedler": float(pos[0]) if pos.size > 0 else 0.0,
        "mean_nz": float(np.mean(pos)) if pos.size > 0 else 0.0,
        "lambda_max": lam_max,
        "trace": float(np.sum(evals)),
        "n_pos": float(pos.size),
    }


def _d0_from_dmat(dmat: np.ndarray, q_loc: np.ndarray, eps_edge: float) -> tuple[np.ndarray, float, float]:
    """Fast vectorized assembly of ``d^0``, ``||d^0_sheaf||_F^2``, and ``||d^0_geom||_F^2``."""
    m = int(q_loc.size)
    iu, ju = np.where(np.triu(dmat <= eps_edge, k=1))
    ne = int(iu.size)
    if ne == 0:
        return np.zeros((0, m), dtype=np.float64), 0.0, 0.0
    r = np.maximum(dmat[iu, ju], PSL_R_FLOOR_A)
    inv_r = 1.0 / r
    d0 = np.zeros((ne, m), dtype=np.float64)
    rows = np.arange(ne, dtype=np.int64)
    d0[rows, iu] = -q_loc[ju] * inv_r
    d0[rows, ju] = q_loc[iu] * inv_r
    inv_r2 = inv_r * inv_r
    tr_sheaf = float(np.sum((q_loc[iu] ** 2 + q_loc[ju] ** 2) * inv_r2))
    tr_geom = float(2.0 * np.sum(inv_r2))
    return d0, tr_sheaf, tr_geom


def _mean_up_1_from_dmat(dmat: np.ndarray, q_loc: np.ndarray, eps_cap: float) -> float:
    """Exact algebraic computation of ``||d^1||_F^2 / |E|`` without materializing dense ``d^1``."""
    m = int(q_loc.size)
    if m < 3:
        return 0.0
    adj = (dmat <= eps_cap) & (~np.eye(m, dtype=bool))
    ne = int(np.sum(np.triu(adj, k=1)))
    if ne < 3:
        return 0.0
    r_safe = np.maximum(dmat, PSL_R_FLOOR_A)
    inv_r2 = 1.0 / (r_safe * r_safe)
    q2 = q_loc * q_loc
    total = 0.0
    for u in range(m):
        nbrs_u = np.flatnonzero(adj[u, u + 1 :]) + (u + 1)
        k_u = int(nbrs_u.size)
        if k_u < 2:
            continue
        sub_adj = adj[np.ix_(nbrs_u, nbrs_u)]
        ia, ib = np.where(np.triu(sub_adj, k=1))
        if ia.size == 0:
            continue
        vs = nbrs_u[ia]
        ws = nbrs_u[ib]
        t_uv = inv_r2[u, vs]
        t_uw = inv_r2[u, ws]
        t_vw = inv_r2[vs, ws]
        total += float(np.sum(q2[u] * t_uv * t_uw + q2[vs] * t_uv * t_vw + q2[ws] * t_uw * t_vw))
    return total / float(ne)


def compute_psl_cavity_features(
    ca_coords: np.ndarray,
    q_stalk: np.ndarray,
    *,
    radii: tuple[float, float, float] = PSL_RADII,
    edge_cap_q1: float = PSL_EDGE_CAP_Q1_A,
) -> dict[str, np.ndarray]:
    """Compute C-alpha-native multi-scale PSL-Cavity spectral invariants per residue (``R1/R2/R3`` invariant)."""
    coords = np.asarray(ca_coords, dtype=np.float64)
    q = np.asarray(q_stalk, dtype=np.float64)
    n = int(coords.shape[0])
    r1, r2, r3 = radii

    out = {
        "d_sheaf_6": np.zeros(n, dtype=np.float64),
        "d_sheaf_9": np.zeros(n, dtype=np.float64),
        "d_sheaf_12": np.zeros(n, dtype=np.float64),
        "rho_chem_9": np.zeros(n, dtype=np.float64),
        "rho_chem_12": np.zeros(n, dtype=np.float64),
        "fiedler_0_6": np.zeros(n, dtype=np.float64),
        "fiedler_0_6_9": np.zeros(n, dtype=np.float64),
        "fiedler_0_9_12": np.zeros(n, dtype=np.float64),
        "kron_fill_6_9": np.zeros(n, dtype=np.float64),
        "kron_fill_9_12": np.zeros(n, dtype=np.float64),
        "mean_up_1_9": np.zeros(n, dtype=np.float64),
        "betti0_9": np.zeros(n, dtype=np.float64),
        "n_nbr_6": np.zeros(n, dtype=np.float64),
        "n_nbr_9": np.zeros(n, dtype=np.float64),
        "n_nbr_12": np.zeros(n, dtype=np.float64),
        "psl_score": np.zeros(n, dtype=np.float64),
    }
    if n == 0:
        return out

    tree = cKDTree(coords)
    nbrs_12 = tree.query_ball_point(coords, r=r3)
    cap_q1 = min(r2, edge_cap_q1)

    for i in range(n):
        v12 = np.asarray(sorted(nbrs_12[i]), dtype=np.int64)
        coords_12 = coords[v12]
        dists_i = np.linalg.norm(coords_12 - coords[i], axis=1)
        mask_9 = dists_i <= r2
        mask_6 = dists_i <= r1
        v9 = v12[mask_9]
        v6 = v12[mask_6]

        out["n_nbr_6"][i] = float(v6.size)
        out["n_nbr_9"][i] = float(v9.size)
        out["n_nbr_12"][i] = float(v12.size)

        if v12.size <= 1:
            out["rho_chem_9"][i] = float(q[i] ** 2)
            out["rho_chem_12"][i] = float(q[i] ** 2)
            out["betti0_9"][i] = 1.0
            continue

        dmat_12 = squareform(pdist(coords_12))
        q_12 = q[v12]
        idx_9_in_12 = np.flatnonzero(mask_9)
        idx_6_in_12 = np.flatnonzero(mask_6)
        idx_6_in_9 = np.searchsorted(v9, v6)

        dmat_9 = dmat_12[np.ix_(idx_9_in_12, idx_9_in_12)]
        q_9 = q_12[idx_9_in_12]
        dmat_6 = dmat_12[np.ix_(idx_6_in_12, idx_6_in_12)]
        q_6 = q_12[idx_6_in_12]

        d0_6, _, _ = _d0_from_dmat(dmat_6, q_6, r1)
        d0_9q0, tr9_s, tr9_g = _d0_from_dmat(dmat_9, q_9, r2)
        d0_12q0, tr12_s, tr12_g = _d0_from_dmat(dmat_12, q_12, r3)

        L0_6 = d0_6.T @ d0_6
        L0_9 = d0_9q0.T @ d0_9q0
        L0_12 = d0_12q0.T @ d0_12q0

        pos_i_6 = int(np.searchsorted(v6, i))
        pos_i_9 = int(np.searchsorted(v9, i))
        pos_i_12 = int(np.searchsorted(v12, i))

        out["d_sheaf_6"][i] = float(L0_6[pos_i_6, pos_i_6])
        out["d_sheaf_9"][i] = float(L0_9[pos_i_9, pos_i_9])
        out["d_sheaf_12"][i] = float(L0_12[pos_i_12, pos_i_12])

        out["rho_chem_9"][i] = tr9_s / tr9_g if tr9_g > 1e-12 else float(q[i] ** 2)
        out["rho_chem_12"][i] = tr12_s / tr12_g if tr12_g > 1e-12 else float(q[i] ** 2)

        L0_6_9 = persistent_sheaf_laplacian_up_schur(d0_9q0, idx_6_in_9)
        L0_9_12 = persistent_sheaf_laplacian_up_schur(d0_12q0, idx_9_in_12)

        s6 = spectral_summary_psd(L0_6)
        s9 = spectral_summary_psd(L0_9)
        s69 = spectral_summary_psd(L0_6_9)
        s912 = spectral_summary_psd(L0_9_12)

        out["fiedler_0_6"][i] = s6["fiedler"]
        out["fiedler_0_6_9"][i] = s69["fiedler"]
        out["fiedler_0_9_12"][i] = s912["fiedler"]
        out["kron_fill_6_9"][i] = max(0.0, s69["mean_nz"] - s6["mean_nz"])
        out["kron_fill_9_12"][i] = max(0.0, s912["mean_nz"] - s9["mean_nz"])
        out["betti0_9"][i] = s9["betti"]
        out["mean_up_1_9"][i] = _mean_up_1_from_dmat(dmat_9, q_9, cap_q1)

        out["psl_score"][i] = out["rho_chem_9"][i] * math.log1p(
            out["fiedler_0_6_9"][i] + out["kron_fill_9_12"][i] + out["mean_up_1_9"][i]
        )

    return out


def compute_ca_burial_nbr10(ca_coords: np.ndarray, radius_A: float = 10.0) -> np.ndarray:
    """Compute C-alpha-native 10 A neighbor count burial coordinate (strictly ``R1 == R2 == R3``)."""
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, r=radius_A, return_length=True)
    return np.maximum(np.asarray(counts, dtype=np.float64) - 1.0, 0.0)


def compute_ca_directional_asymmetry(
    ca_coords: np.ndarray,
    *,
    radius_A: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute C-alpha-native ``(nbr10, alpha_asym, b_iso)`` (strictly ``O(3) x S_N`` & ``R1 == R2 == R3``).

    - ``alpha_asym(i) = ||sum_{j in B_10(i), j != i} r_hat_ij|| / |B_10(i)|`` in ``[0, 1]``
      (1.0 for isolated residues; low for isotropic buried core; high for surface & concave pocket walls).
    - ``b_iso(i) = nbr10(i) * (1.0 - alpha_asym(i))`` isolates isotropic core burial without penalizing
      asymmetric concave pocket walls.
    """
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z.copy(), z.copy()
    if n == 1:
        return np.zeros(1, dtype=np.float64), np.ones(1, dtype=np.float64), np.zeros(1, dtype=np.float64)

    tree = cKDTree(coords)
    balls = tree.query_ball_point(coords, r=radius_A)
    nbr10 = np.zeros(n, dtype=np.float64)
    alpha_asym = np.ones(n, dtype=np.float64)
    for i in range(n):
        nbrs = [j for j in balls[i] if j != i]
        if not nbrs:
            continue
        disp = coords[nbrs] - coords[i]
        dists = np.linalg.norm(disp, axis=1)
        valid = dists > 1e-9
        k = int(np.sum(valid))
        if k == 0:
            continue
        nbr10[i] = float(k)
        u_hat = disp[valid] / dists[valid, None]
        alpha_asym[i] = float(np.clip(np.linalg.norm(np.sum(u_hat, axis=0)) / float(k), 0.0, 1.0))

    b_iso = nbr10 * (1.0 - alpha_asym)
    return nbr10, alpha_asym, b_iso


def _quintic_switch_vec(r: np.ndarray, r_on: float, r_off: float) -> np.ndarray:
    """Vectorized C^2-smooth quintic switch mapping ``r <= r_on -> 1`` and ``r >= r_off -> 0``."""
    s = np.clip((r - r_on) / max(r_off - r_on, 1e-12), 0.0, 1.0)
    return 1.0 - s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def compute_cavity_enclosure(
    ca_coords: np.ndarray,
    *,
    mass_r_A: float = CAV_MASS_R_A,
    mass_sigma_A: float = CAV_MASS_SIGMA_A,
    wall_r_min_A: float = CAV_WALL_R_MIN_A,
    wall_r_max_A: float = CAV_WALL_R_MAX_A,
    wall_r0_A: float = CAV_WALL_R0_A,
    wall_sigma_A: float = CAV_WALL_SIGMA_A,
) -> dict[str, np.ndarray]:
    """Analytical Multi-Scale Directional Cavity Enclosure (``HSE-Overhang``, ``O(3) x S_N`` & ``R1 == R2 == R3``).

    Strictly ``C^2``-smooth in all pairwise distances (zero hard-cutoff step discontinuities):
      - Smooth outward mass-asymmetry vector:
          ``v_out(i) = -sum_j w_mass(r_ij) r_hat_ij / sum_j w_mass(r_ij)``
        where ``w_mass(r) = exp(-r^2 / (2 * 6^2)) * S_5(r; 10, 12)`` and ``alpha_mass(i) = ||v_out(i)||``.
      - Outward hemisphere projection ``p_out(i, j) = max(0, r_hat_ij . v_out(i))``:
          * ``w_core(r) = S_5(r; 5.0, 6.5)``
          * ``w_wall(r) = (1 - w_core(r)) * exp(-(r - 10)^2 / (2 * 2.5^2)) * S_5(r; 12.5, 14.5)``
          * ``E_wall(i) = sum_j p_out(i, j) * w_wall(r_ij)``
          * ``E_core(i) = sum_j w_core(r_ij) * (p_out(i, j) + 0.25 * (1.0 - alpha_mass(i)))``
          * ``S_cav(i) = E_wall(i) / (1.0 + E_core(i))``
    """
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    e_wall = np.zeros(n, dtype=np.float64)
    e_core = np.zeros(n, dtype=np.float64)
    s_cav = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return {"E_wall": e_wall, "E_core": e_core, "S_cav": s_cav}

    wall_hi_off = wall_r_max_A + 0.5
    wall_hi_on = max(wall_r0_A, wall_r_max_A - 1.5)
    core_on = max(0.0, wall_r_min_A - 1.0)
    core_off = wall_r_min_A + 0.5
    mass_on = max(0.0, mass_r_A - 2.0)

    r_query = max(mass_r_A, wall_hi_off) + 0.5
    tree = cKDTree(coords)
    balls = tree.query_ball_point(coords, r=r_query)
    inv_2s_mass = 1.0 / (2.0 * mass_sigma_A * mass_sigma_A)
    inv_2s_wall = 1.0 / (2.0 * wall_sigma_A * wall_sigma_A)

    for i in range(n):
        nbrs = [j for j in balls[i] if j != i]
        if not nbrs:
            continue
        disp = coords[nbrs] - coords[i]
        dists = np.linalg.norm(disp, axis=1)
        valid = dists > 1e-9
        if not np.any(valid):
            continue
        dists = dists[valid]
        u_hat = disp[valid] / dists[:, None]

        w_mass = np.exp(-(dists * dists) * inv_2s_mass) * _quintic_switch_vec(dists, mass_on, mass_r_A)
        w_sum = float(np.sum(w_mass))
        if w_sum <= 1e-15:
            continue
        v_out = -np.sum(w_mass[:, None] * u_hat, axis=0) / w_sum
        alpha_mass = float(np.linalg.norm(v_out))

        proj_out = np.maximum(0.0, u_hat @ v_out)
        w_core = _quintic_switch_vec(dists, core_on, core_off)
        w_wall = (
            (1.0 - w_core)
            * np.exp(-((dists - wall_r0_A) ** 2) * inv_2s_wall)
            * _quintic_switch_vec(dists, wall_hi_on, wall_hi_off)
        )

        ec = float(np.sum(w_core * (proj_out + 0.25 * (1.0 - alpha_mass))))
        ew = float(np.sum(proj_out * w_wall))
        e_core[i] = ec
        e_wall[i] = ew
        s_cav[i] = ew / (1.0 + ec)

    return {"E_wall": e_wall, "E_core": e_core, "S_cav": s_cav}


def compute_accessible_surface_mask(
    nbr10: np.ndarray,
    *,
    ca_coords: np.ndarray | None = None,
    rsasa: np.ndarray | None = None,
    resolution_tier: ResolutionTier | None = None,
    alpha_asym: np.ndarray | None = None,
    burial_percentile: float = BURIAL_SURFACE_PERCENTILE,
    asym_percentile: float = BURIAL_ASYM_CORE_PERCENTILE,
) -> np.ndarray:
    """Solvent/Pocket-Accessible Mask preserving deep concave pocket walls across R1, R2, and R3.

    - ``R1``/``R2`` (when valid ``rsasa`` is supplied): includes every residue with ``rSASA > 0.01``
      OR within ``6.0 A`` C-alpha of a residue with ``rSASA >= 0.05`` (1st-shell pocket wall).
    - ``R3`` / C-alpha-only (``rsasa`` absent or all zero): excludes ONLY isotropic buried core
      (``nbr10 >= P90`` AND ``alpha_asym <= P25``), never asymmetric concave pockets.
    """
    b = np.asarray(nbr10, dtype=np.float64)
    n = int(b.size)
    if n < 10:
        return np.ones(n, dtype=bool)

    use_rsasa = (
        rsasa is not None
        and resolution_tier != ResolutionTier.R3
        and int(np.asarray(rsasa).size) == n
        and bool(np.any(np.asarray(rsasa, dtype=np.float64) > RSASA_EXPOSED_MIN))
    )
    if use_rsasa:
        rs = np.asarray(rsasa, dtype=np.float64)
        mask = rs > RSASA_EXPOSED_MIN
        anchor = rs >= RSASA_WALL_ANCHOR_MIN
        if ca_coords is not None and bool(np.any(anchor)):
            pts = np.asarray(ca_coords, dtype=np.float64)
            tree_anc = cKDTree(pts[anchor])
            dists_to_anc, _ = tree_anc.query(pts, k=1)
            mask = mask | (np.asarray(dists_to_anc, dtype=np.float64) <= POCKET_WALL_SHELL_A + 1e-12)
        if int(np.sum(mask)) >= 2:
            return mask
        return np.ones(n, dtype=bool)

    # C-alpha-native R3 fallback: exclude ONLY isotropic buried core (high nbr10 AND low asymmetry)
    if alpha_asym is None and ca_coords is not None:
        _, alpha_asym, _ = compute_ca_directional_asymmetry(ca_coords)
    p90 = float(np.percentile(b, burial_percentile))
    if alpha_asym is not None and int(np.asarray(alpha_asym).size) == n:
        asym = np.asarray(alpha_asym, dtype=np.float64)
        p25 = float(np.percentile(asym, asym_percentile))
        iso_core = (b >= p90 - 1e-12) & (asym <= p25 + 1e-12)
        mask = ~iso_core
    else:
        mask = b <= p90 + 1e-12
    if int(np.sum(mask)) < 2:
        return np.ones(n, dtype=bool)
    return mask


def kernel_heteroscedastic_standardize_1d2d(
    values: np.ndarray,
    d_feat: np.ndarray,
    b_feat: np.ndarray | None = None,
    *,
    h_d_min: float = 3.0,
    h_b_min: float = 0.15,
    var_floor_frac: float = 0.05,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact chunked Nadaraya-Watson heteroscedastic mean+variance standardization (``SE(3) x S_N`` invariant)."""
    y = np.asarray(values, dtype=np.float64)
    d = np.asarray(d_feat, dtype=np.float64)
    n = int(y.size)
    if n <= 1:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)
    y_max_abs = float(np.max(np.abs(y)))
    if y_max_abs <= 1e-10 or float(np.std(y)) <= 1e-10 * max(1.0, y_max_abs):
        return (
            np.zeros(n, dtype=np.float64),
            np.full(n, float(np.mean(y)), dtype=np.float64),
            np.ones(n, dtype=np.float64),
        )

    sd_d = float(np.std(d))
    h_d = max(h_d_min, 1.06 * sd_d * (n ** (-0.2)))
    b = np.asarray(b_feat, dtype=np.float64) if b_feat is not None else None
    h_b = max(h_b_min, 1.06 * float(np.std(b)) * (n ** (-0.2))) if b is not None else 1.0

    mu = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        lk = -0.5 * ((d[s:e, None] - d[None, :]) / h_d) ** 2
        if b is not None:
            lk = lk - 0.5 * ((b[s:e, None] - b[None, :]) / h_b) ** 2
        lk -= np.max(lk, axis=1, keepdims=True)
        W = np.exp(lk)
        W /= np.sum(W, axis=1, keepdims=True)
        mu[s:e] = W @ y

    resid = y - mu
    r2 = resid * resid
    var_global = float(np.var(y))
    eps_var = (var_floor_frac**2) * max(var_global, 1e-12)
    sigma = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        lk = -0.5 * ((d[s:e, None] - d[None, :]) / h_d) ** 2
        if b is not None:
            lk = lk - 0.5 * ((b[s:e, None] - b[None, :]) / h_b) ** 2
        lk -= np.max(lk, axis=1, keepdims=True)
        W = np.exp(lk)
        W /= np.sum(W, axis=1, keepdims=True)
        sigma[s:e] = np.sqrt(W @ r2 + eps_var)

    return resid / sigma, mu, sigma


def residualize_psl_by_burial(
    psl_raw: np.ndarray,
    nbr10: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    h_b_min: float = 2.0,
) -> np.ndarray:
    """1D Gaussian NW residualization of PSL-Cavity against C-alpha ``nbr10`` over the accessible surface mask."""
    raw = np.asarray(psl_raw, dtype=np.float64)
    b = np.asarray(nbr10, dtype=np.float64)
    n = int(raw.size)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    mask = compute_accessible_surface_mask(b) if active_mask is None else np.asarray(active_mask, dtype=bool)
    if int(np.sum(mask)) < 2:
        mask = np.ones(n, dtype=bool)

    z_surf, _, _ = kernel_heteroscedastic_standardize_1d2d(raw[mask], b[mask], None, h_d_min=h_b_min)
    out = np.empty(n, dtype=np.float64)
    out[mask] = z_surf
    if not bool(np.all(mask)):
        buried = ~mask
        min_active = float(np.min(z_surf))
        b_thresh = float(np.max(b[mask]))
        # Place deeply buried core smoothly below the active surface range (no ties, SE(3)xS_N invariant)
        b_excess = np.maximum(0.0, b[buried] - b_thresh)
        out[buried] = min_active - 0.5 - 0.05 * b_excess + 1e-3 * np.tanh(raw[buried])
    return out


def _snap_near_ties(values: np.ndarray, tie_rel_tol: float = 1e-7) -> np.ndarray:
    """Collapse near-tied values via non-chaining anchor-relative + IQR/MAD-scaled tolerance (outlier-safe)."""
    x = np.asarray(values, dtype=np.float64)
    m = int(x.size)
    if m <= 1:
        return x.copy()
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    q25, q75 = np.percentile(xs, [25.0, 75.0])
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(xs - float(np.median(xs)))))
    scale_floor = max(iqr, 1.4826 * mad, 1e-12)

    snapped = xs.copy()
    grp_start = 0
    anchor = float(xs[0])
    for idx in range(1, m):
        v = float(xs[idx])
        tol = float(tie_rel_tol) * max(abs(v), abs(anchor), scale_floor)
        if abs(v - anchor) > tol:
            if idx - grp_start > 1:
                snapped[grp_start:idx] = float(np.mean(xs[grp_start:idx]))
            grp_start = idx
            anchor = v
    if m - grp_start > 1:
        snapped[grp_start:m] = float(np.mean(xs[grp_start:m]))
    out = np.empty(m, dtype=np.float64)
    out[order] = snapped
    return out


def rank_probit_unit_var(
    values: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    const_tol: float = 1e-10,
    tie_rel_tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Exact finite-N rank-probit transform with outlier-safe tie-snapping and ``Var_marg == 1`` over active mask."""
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    if n <= 1:
        return np.zeros(n, dtype=np.float64), 0.0

    if active_mask is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(active_mask, dtype=bool)
        if int(np.sum(mask)) <= 1:
            mask = np.ones(n, dtype=bool)

    x_act = _snap_near_ties(x[mask], tie_rel_tol=tie_rel_tol)
    m = int(x_act.size)
    if float(np.nanmax(x_act) - np.nanmin(x_act)) <= const_tol:
        return np.zeros(n, dtype=np.float64), 0.0

    ranks = rankdata(x_act, method="average")
    u = np.clip((ranks - 0.5) / float(m), 1e-12, 1.0 - 1e-12)
    z_raw = norm.ppf(u)
    z_raw = z_raw - float(np.mean(z_raw))
    sd = float(np.std(z_raw))
    if sd <= const_tol:
        return np.zeros(n, dtype=np.float64), 0.0
    z_act = z_raw / sd

    if bool(np.all(mask)):
        return z_act, sd

    out = np.empty(n, dtype=np.float64)
    out[mask] = z_act
    inact = ~mask
    x_in = _snap_near_ties(x[inact], tie_rel_tol=tie_rel_tol)
    min_act = float(np.min(z_act))
    if x_in.size == 1 or float(np.nanmax(x_in) - np.nanmin(x_in)) <= const_tol:
        out[inact] = min_act - 1.0
    else:
        r_in = rankdata(x_in, method="average")
        u_in = (r_in - 1.0) / max(float(x_in.size - 1), 1.0)
        out[inact] = min_act - 1.5 + 0.5 * u_in
    return out, sd


def fuse_channels_rank_probit(
    channels: Sequence[np.ndarray],
    *,
    weights: Sequence[float] | None = None,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-free-parameter unit-variance rank-probit free-energy fusion across channels."""
    if not channels:
        return np.zeros(0, dtype=np.float64)
    n = int(np.asarray(channels[0]).size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    k = len(channels)
    wts = [1.0 / float(k)] * k if weights is None else [float(w) for w in weights]
    if len(wts) != k:
        raise ValueError(f"weights length {len(wts)} != channels length {k}.")
    w_sum = sum(wts)
    if w_sum <= 0.0:
        raise ValueError("weights must have positive sum.")
    wts = [w / w_sum for w in wts]

    fused = np.zeros(n, dtype=np.float64)
    for ch, w in zip(channels, wts, strict=True):
        z_ch, _ = rank_probit_unit_var(np.asarray(ch, dtype=np.float64), active_mask=active_mask)
        fused += w * z_ch
    return fused


def _bilinear_interp_2d(
    x_q: np.ndarray,
    y_q: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    f_grid: np.ndarray,
) -> np.ndarray:
    """Exact single-pass bilinear interpolation on a regular 2D grid (zero double-smoothing)."""
    nx, ny = f_grid.shape
    dx = (x_grid[-1] - x_grid[0]) / max(1, nx - 1)
    dy = (y_grid[-1] - y_grid[0]) / max(1, ny - 1)
    tx = np.clip((x_q - x_grid[0]) / max(dx, 1e-12), 0.0, float(nx - 1)) if dx > 1e-12 else np.zeros_like(x_q)
    ty = np.clip((y_q - y_grid[0]) / max(dy, 1e-12), 0.0, float(ny - 1)) if dy > 1e-12 else np.zeros_like(y_q)
    ix0 = np.minimum(np.floor(tx).astype(np.int64), nx - 2) if nx > 1 else np.zeros_like(tx, dtype=np.int64)
    iy0 = np.minimum(np.floor(ty).astype(np.int64), ny - 2) if ny > 1 else np.zeros_like(ty, dtype=np.int64)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    wx = tx - ix0
    wy = ty - iy0
    return (
        (1.0 - wx) * (1.0 - wy) * f_grid[ix0, iy0]
        + wx * (1.0 - wy) * f_grid[ix1, iy0]
        + (1.0 - wx) * wy * f_grid[ix0, iy1]
        + wx * wy * f_grid[ix1, iy1]
    )


def kernel_heteroscedastic_standardize_bilinear_grid(
    values: np.ndarray,
    d_feat: np.ndarray,
    b_feat: np.ndarray,
    *,
    n_d: int = BLIND_NW_GRID_D,
    n_b: int = BLIND_NW_GRID_B,
    h_d_min: float = 3.0,
    h_b_min: float = 0.15,
    var_floor_frac: float = 0.05,
    edge_chunk: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-bounded single-pass ``O(|E|)`` ``32 x 12`` bilinear-interpolated NW standardization."""
    y = np.asarray(values, dtype=np.float64)
    # Snap d and b cleanly to 1e-9 before grid boundary & bin indexing (4-fold symmetry SE(3) safety)
    d = np.round(np.asarray(d_feat, dtype=np.float64), 9)
    b = np.round(np.asarray(b_feat, dtype=np.float64), 9)
    m = int(y.size)
    if m <= 1:
        return np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64), np.ones(m, dtype=np.float64)
    y_max_abs = float(np.max(np.abs(y)))
    if y_max_abs <= 1e-10 or float(np.std(y)) <= 1e-10 * max(1.0, y_max_abs):
        return (
            np.zeros(m, dtype=np.float64),
            np.full(m, float(np.mean(y)), dtype=np.float64),
            np.ones(m, dtype=np.float64),
        )

    h_d = max(h_d_min, 1.06 * float(np.std(d)) * (m ** (-0.2)))
    h_b = max(h_b_min, 1.06 * float(np.std(b)) * (m ** (-0.2)))
    d_grid = np.linspace(float(np.min(d)), float(np.max(d)), n_d)
    b_grid = np.linspace(float(np.min(b)), float(np.max(b)), n_b)
    dg, bg = np.meshgrid(d_grid, b_grid, indexing="ij")
    cd = dg.ravel()
    cb = bg.ravel()
    ng = int(cd.size)

    # Pass 1: find per-grid-point maximum log-kernel for overflow-free log-sum-exp chunking
    max_lk = np.full(ng, -np.inf, dtype=np.float64)
    for s in range(0, m, edge_chunk):
        e = min(m, s + edge_chunk)
        lk = -0.5 * ((cd[:, None] - d[None, s:e]) / h_d) ** 2 - 0.5 * ((cb[:, None] - b[None, s:e]) / h_b) ** 2
        np.maximum(max_lk, np.max(lk, axis=1), out=max_lk)

    # Pass 2: accumulate NW mean on grid centers
    w_sum = np.zeros(ng, dtype=np.float64)
    wy_sum = np.zeros(ng, dtype=np.float64)
    for s in range(0, m, edge_chunk):
        e = min(m, s + edge_chunk)
        lk = -0.5 * ((cd[:, None] - d[None, s:e]) / h_d) ** 2 - 0.5 * ((cb[:, None] - b[None, s:e]) / h_b) ** 2
        W = np.exp(lk - max_lk[:, None])
        w_sum += np.sum(W, axis=1)
        wy_sum += W @ y[s:e]
    mu_g = (wy_sum / np.maximum(w_sum, 1e-300)).reshape(n_d, n_b)

    # Single-pass bilinear interpolation back to edges (zero double-smoothing)
    mu_e = _bilinear_interp_2d(d, b, d_grid, b_grid, mu_g)
    r2_e = (y - mu_e) ** 2

    # Pass 3: accumulate NW variance on grid centers
    wr2_sum = np.zeros(ng, dtype=np.float64)
    for s in range(0, m, edge_chunk):
        e = min(m, s + edge_chunk)
        lk = -0.5 * ((cd[:, None] - d[None, s:e]) / h_d) ** 2 - 0.5 * ((cb[:, None] - b[None, s:e]) / h_b) ** 2
        W = np.exp(lk - max_lk[:, None])
        wr2_sum += W @ r2_e[s:e]
    var_g = (wr2_sum / np.maximum(w_sum, 1e-300)).reshape(n_d, n_b)

    var_e = np.maximum(0.0, _bilinear_interp_2d(d, b, d_grid, b_grid, var_g))
    eps_var = (var_floor_frac**2) * max(float(np.var(y)), 1e-12)
    sig_e = np.sqrt(var_e + eps_var)
    return (y - mu_e) / sig_e, mu_e, sig_e


def standardize_distal_coupling_edges(
    cmat: np.ndarray,
    dmat: np.ndarray,
    burial: np.ndarray,
    *,
    d_distal: float = DISTAL_EUCLIDEAN_CUTOFF_A,
    exact_threshold: int = BLIND_NW_EXACT_THRESHOLD,
    force_mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract distal edge pairs ``(u_e, v_e)`` (``d_uv >= min(12.0, 0.5*diam)``) and ``(d, b_bar)`` NW z-scores."""
    n = int(cmat.shape[0])
    if n <= 1:
        empty_i = np.zeros(0, dtype=np.int64)
        return empty_i, empty_i, np.zeros(0, dtype=np.float64)
    diam = float(np.max(dmat))
    d_cut = min(d_distal, 0.5 * diam) if diam > 1e-9 else 0.0
    iu, ju = np.triu_indices(n, k=1)
    mask = dmat[iu, ju] >= d_cut - 1e-9
    if not np.any(mask):
        mask = np.ones_like(iu, dtype=bool)
    u_e = iu[mask]
    v_e = ju[mask]
    vals = 0.5 * (cmat[u_e, v_e] + cmat[v_e, u_e])
    c_scale = max(1.0, float(np.max(np.abs(cmat))))
    if float(np.max(np.abs(vals))) <= 1e-7 * c_scale:
        return u_e, v_e, np.zeros(vals.size, dtype=np.float64)
    dists = dmat[u_e, v_e]
    b_norm = np.asarray(burial, dtype=np.float64)
    b_span = float(np.max(b_norm) - np.min(b_norm))
    if b_span > 1e-12:
        b_norm = (b_norm - float(np.min(b_norm))) / b_span
    else:
        b_norm = np.zeros_like(b_norm)
    b_pair = 0.5 * (b_norm[u_e] + b_norm[v_e])

    use_exact = (vals.size <= exact_threshold) if force_mode is None else (force_mode == "exact")
    if use_exact:
        z_e, _, _ = kernel_heteroscedastic_standardize_1d2d(vals, dists, b_pair)
    else:
        z_e, _, _ = kernel_heteroscedastic_standardize_bilinear_grid(vals, dists, b_pair)
    return u_e, v_e, z_e


def blind_marginalized_distal_leverage(
    cmat: np.ndarray,
    dmat: np.ndarray,
    burial: np.ndarray,
    *,
    d_distal: float = DISTAL_EUCLIDEAN_CUTOFF_A,
    exact_threshold: int = BLIND_NW_EXACT_THRESHOLD,
    force_mode: str | None = None,
) -> np.ndarray:
    """Blind ``A``-free uniform bivariate ``(d, b_bar)`` NW distal leverage over ``d_uv >= min(12.0, 0.5*diam)``."""
    n = int(cmat.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    u_e, v_e, z_e = standardize_distal_coupling_edges(
        cmat, dmat, burial, d_distal=d_distal, exact_threshold=exact_threshold, force_mode=force_mode
    )
    if u_e.size == 0:
        return np.zeros(n, dtype=np.float64)
    sums = np.zeros(n, dtype=np.float64)
    cnts = np.zeros(n, dtype=np.float64)
    np.add.at(sums, u_e, z_e)
    np.add.at(sums, v_e, z_e)
    np.add.at(cnts, u_e, 1.0)
    np.add.at(cnts, v_e, 1.0)
    return np.divide(sums, cnts, out=np.zeros(n, dtype=np.float64), where=cnts > 0)


def blind_cgf_selective_leverage(
    cmat: np.ndarray,
    dmat: np.ndarray,
    burial: np.ndarray,
    *,
    d_distal: float = DISTAL_EUCLIDEAN_CUTOFF_A,
    exact_threshold: int = BLIND_NW_EXACT_THRESHOLD,
    force_mode: str | None = None,
    clip_z: float = 5.0,
) -> np.ndarray:
    """Zero-free-parameter Free-Energy Softmax / CGF selective distal leverage (pure dynamics, zero local leakage).

    ``L_sel(i) = ln(mean_{j in D(i)} exp(clip(C_tilde_ij, -5, +5)))`` at natural scale ``beta = 1``.
    """
    n = int(cmat.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    u_e, v_e, z_e = standardize_distal_coupling_edges(
        cmat, dmat, burial, d_distal=d_distal, exact_threshold=exact_threshold, force_mode=force_mode
    )
    if u_e.size == 0 or float(np.max(np.abs(z_e))) <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    exp_z = np.exp(np.clip(z_e, -clip_z, clip_z))
    sums = np.zeros(n, dtype=np.float64)
    cnts = np.zeros(n, dtype=np.float64)
    np.add.at(sums, u_e, exp_z)
    np.add.at(sums, v_e, exp_z)
    np.add.at(cnts, u_e, 1.0)
    np.add.at(cnts, v_e, 1.0)
    means = np.divide(sums, cnts, out=np.ones(n, dtype=np.float64), where=cnts > 0)
    return np.log(np.maximum(means, 1e-300))


def blind_bayesian_cavity_leverage(
    cmat: np.ndarray,
    dmat: np.ndarray,
    burial: np.ndarray,
    z_local: np.ndarray,
    *,
    d_distal: float = DISTAL_EUCLIDEAN_CUTOFF_A,
    exact_threshold: int = BLIND_NW_EXACT_THRESHOLD,
    force_mode: str | None = None,
) -> np.ndarray:
    """Exact Bayesian Active-Site Marginalization over strictly distal partners ``j in D(i)``.

    ``M_blind_cav(i) = sum_{j in D(i)} softmax_{D(i)}(z_local(j)) * C_tilde_ij``
    where ``D(i) = {j : d_ij >= min(12.0, 0.5*diam)}`` strictly excludes the local neighborhood of ``i``.
    """
    n = int(cmat.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    u_e, v_e, z_e = standardize_distal_coupling_edges(
        cmat, dmat, burial, d_distal=d_distal, exact_threshold=exact_threshold, force_mode=force_mode
    )
    if u_e.size == 0 or float(np.max(np.abs(z_e))) <= 1e-12:
        return np.zeros(n, dtype=np.float64)

    zl = np.clip(np.asarray(z_local, dtype=np.float64), -10.0, 10.0)
    w_raw = np.exp(zl - float(np.max(zl)))

    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    np.add.at(num, u_e, w_raw[v_e] * z_e)
    np.add.at(den, u_e, w_raw[v_e])
    np.add.at(num, v_e, w_raw[u_e] * z_e)
    np.add.at(den, v_e, w_raw[u_e])
    return np.divide(num, den, out=np.zeros(n, dtype=np.float64), where=den > 1e-300)


def expand_homomeric_orthosteric_union(
    structure: CleanedStructure,
    ortho_indices: Sequence[int],
    *,
    min_seq_identity: float = 0.90,
    max_len_rel_diff: float = 0.05,
) -> list[int]:
    """Expand orthosteric anchors to symmetry-complete union ``A = union_c A_c`` across homomeric chains."""
    n = len(structure.residues)
    base = sorted({int(i) for i in ortho_indices if 0 <= int(i) < n})
    if not base or n == 0:
        return base

    # Group residue indices by chain in canonical (auth_seq_id, ins_code, key) order
    chain_members: dict[str, list[int]] = {}
    for idx, res in enumerate(structure.residues):
        chain_members.setdefault(str(res.chain), []).append(idx)
    if len(chain_members) <= 1:
        return base

    chain_seq: dict[str, list[str]] = {}
    chain_auth_map: dict[str, dict[tuple[int, str], int]] = {}
    chain_pos_map: dict[str, dict[int, int]] = {}
    for cid, idxs in chain_members.items():
        idxs_sorted = sorted(
            idxs,
            key=lambda i: (
                int(structure.residues[i].auth_seq_id),
                str(structure.residues[i].ins_code),
                structure.residues[i].key,
            ),
        )
        chain_members[cid] = idxs_sorted
        chain_seq[cid] = [normalize_aa3(structure.residues[i].comp) for i in idxs_sorted]
        chain_auth_map[cid] = {
            (int(structure.residues[i].auth_seq_id), str(structure.residues[i].ins_code)): i for i in idxs_sorted
        }
        chain_pos_map[cid] = {i: pos for pos, i in enumerate(idxs_sorted)}

    def _are_homomeric(c1: str, c2: str) -> bool:
        if c1 == c2:
            return True
        s1, s2 = chain_seq[c1], chain_seq[c2]
        l1, l2 = len(s1), len(s2)
        if l1 == 0 or l2 == 0:
            return False
        if abs(l1 - l2) / float(max(l1, l2)) > max_len_rel_diff:
            return False
        # Compare on shared (auth_seq_id, ins_code) first if sufficient overlap
        shared_keys = set(chain_auth_map[c1].keys()) & set(chain_auth_map[c2].keys())
        if len(shared_keys) >= 0.8 * min(l1, l2):
            matches = sum(
                1
                for k in shared_keys
                if normalize_aa3(structure.residues[chain_auth_map[c1][k]].comp)
                == normalize_aa3(structure.residues[chain_auth_map[c2][k]].comp)
            )
            return (matches / float(len(shared_keys))) >= min_seq_identity
        # Otherwise positional identity when lengths match
        m_len = min(l1, l2)
        matches = sum(1 for k in range(m_len) if s1[k] == s2[k])
        return (matches / float(m_len)) >= min_seq_identity

    expanded: set[int] = set(base)
    cids = sorted(chain_members.keys())
    for idx in base:
        c_src = str(structure.residues[idx].chain)
        auth_key = (int(structure.residues[idx].auth_seq_id), str(structure.residues[idx].ins_code))
        pos_src = chain_pos_map[c_src][idx]
        for c_dst in cids:
            if c_dst == c_src or not _are_homomeric(c_src, c_dst):
                continue
            if auth_key in chain_auth_map[c_dst]:
                expanded.add(chain_auth_map[c_dst][auth_key])
            elif len(chain_members[c_src]) == len(chain_members[c_dst]):
                expanded.add(chain_members[c_dst][pos_src])

    return sorted(expanded)


def seeded_heteroscedastic_readout(
    raw_coupling: np.ndarray,
    dmat: np.ndarray,
    burial: np.ndarray,
    seed_indices: Sequence[int],
    *,
    d_distal: float = DISTAL_EUCLIDEAN_CUTOFF_A,
) -> np.ndarray:
    """Shell ``(d_i, b_i)`` heteroscedastic (mean + variance) standardization from orthosteric seed union ``A``."""
    raw = np.asarray(raw_coupling, dtype=np.float64)
    n = int(raw.size)
    seeds = sorted({int(i) for i in seed_indices if 0 <= int(i) < n})
    if n <= 1 or not seeds:
        return np.zeros(n, dtype=np.float64)

    d_seed = np.min(dmat[:, seeds], axis=1)
    max_d = float(np.max(d_seed))
    d_cut = min(d_distal, 0.5 * max_d) if max_d > 1e-9 else 0.0
    distal = d_seed >= d_cut
    if int(np.sum(distal)) < 3:
        distal = np.ones(n, dtype=bool)
        distal[seeds] = False
        if int(np.sum(distal)) < 2:
            distal = np.ones(n, dtype=bool)

    raw_scale = max(1.0, float(np.max(np.abs(raw))))
    if float(np.max(np.abs(raw[distal]))) <= 1e-7 * raw_scale:
        return np.zeros(n, dtype=np.float64)

    b_norm = np.asarray(burial, dtype=np.float64)
    b_span = float(np.max(b_norm) - np.min(b_norm))
    if b_span > 1e-12:
        b_norm = (b_norm - float(np.min(b_norm))) / b_span
    else:
        b_norm = np.zeros_like(b_norm)

    z_dist, _, _ = kernel_heteroscedastic_standardize_1d2d(raw[distal], d_seed[distal], b_norm[distal])
    out = np.empty(n, dtype=np.float64)
    out[distal] = z_dist
    if not bool(np.all(distal)):
        prox = ~distal
        min_z = float(np.min(z_dist)) if z_dist.size > 0 else 0.0
        out[prox] = min_z - 1.0 + 1e-3 * np.tanh(raw[prox])
    return out


__all__ = [
    "LocalSheafComplex",
    "blind_bayesian_cavity_leverage",
    "blind_cgf_selective_leverage",
    "blind_marginalized_distal_leverage",
    "build_vr_2skeleton",
    "compute_accessible_surface_mask",
    "compute_ca_burial_nbr10",
    "compute_ca_directional_asymmetry",
    "compute_cavity_enclosure",
    "compute_psl_cavity_features",
    "expand_homomeric_orthosteric_union",
    "fuse_channels_rank_probit",
    "kernel_heteroscedastic_standardize_1d2d",
    "kernel_heteroscedastic_standardize_bilinear_grid",
    "persistent_sheaf_laplacian_up_schur",
    "rank_probit_unit_var",
    "residualize_psl_by_burial",
    "seeded_heteroscedastic_readout",
    "sheaf_coboundary_matrices",
    "spectral_summary_psd",
    "standardize_distal_coupling_edges",
]
