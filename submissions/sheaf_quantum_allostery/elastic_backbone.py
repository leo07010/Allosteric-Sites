"""Positive-definite anisotropic 3D elastic backbone, exact rigid-mode projection, and C0 HingeLog.

Implements:
  - Canonical biological residue ordering ``(chain, auth_seq_id, ins_code, key)`` for permutation-invariant
    covalent hop distances ``d_bb`` across all resolution tiers (``R1``, ``R2``, ``R3``).
  - Positive-definite ``H_aniso = B_3D @ B_3D.T`` with strict topological separation:
      * ``d_bb == 1``: DREIDING covalent peptide backbone (``k_bb = 262.50 kcal mol^-1 A^-2``),
      * ``d_bb == 2``: exact half-angle regularized 1-3 chord stiffness ``k13`` ONLY (zero R3 double-counting),
      * ``d_bb >= 3``: Hinsen (2000) C-alpha radial packing (pure C-alpha at R3; MJ96 * capped C-beta factor
        ``f_cb in [0.75, 1.5]`` + R1/R2 directional cross-beta H-bonds ``r_DA <= 3.5 A`` + R1 covalent S-S
        bridges ``r_SG <= 2.5 A``).
  - Exact multi-component rigid-body basis ``U_0`` (``d_0(alpha) in {3, 5, 6}``) and orthogonal non-zero
    modal decomposition (exact dense ``eigh`` for ``N <= 320``; deterministic shift-invert Lanczos with
    explicit ``U_0`` deflation and degeneracy-safe boundary expansion for ``N > 320``).
  - Local net-force-free and net-torque-free multipole projector ``project_zero_force_zero_torque_multipole``
    with exact ``|L| >= 2`` internal-DOF guard.
  - Unconditionally C0-continuous mode-direct ``H_global`` (primary default; zero multiplet grouping,
    zero 512-mode cap, zero ``chi > 0`` pocket gate, 99% thermal weight) and mode-resolved ``H_logdet``
    ablation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import eigh, svd
from scipy.sparse import csc_matrix, csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

from .constants import (
    AA3_TO_MJ96_IDX,
    BACKBONE_ACCEPTOR_ATOMS,
    CB_MOD_MAX,
    CB_MOD_MIN,
    CB_SOFT_SHIFT_A,
    DEGEN_REL_TOL,
    DENSE_EIGH_MAX_N,
    DREIDING_K_BB,
    DREIDING_K_THETA_EFF,
    HB_CROSS_BETA_BOOST,
    HB_CUT_OFF,
    HB_CUT_ON,
    HB_K0,
    HB_R0,
    HB_SIGMA,
    HINGE_BALL_R_A,
    HINGE_CONTACT_R_A,
    HINGE_N_BANDS,
    HINGE_THERMAL_FRAC,
    HINSEN_CUTOFF_A,
    HINSEN_POWER_COEFF,
    HINSEN_SWITCH_A,
    KJ_NM2_TO_KCAL_A2,
    MJ96_MODULATION_MATRIX,
    PEPTIDE_R_NH,
    SIN2_HALF_THETA_MIN,
    SIN2_THETA_MIN,
    SS_CUTOFF_A,
    SS_K_COV,
    ZERO_MODE_REL_TOL,
    normalize_aa3,
)


def quintic_switch(r: float, r_on: float, r_off: float) -> float:
    """C^2-smooth quintic cutoff switch mapping ``r <= r_on -> 1`` and ``r >= r_off -> 0``."""
    if r <= r_on:
        return 1.0
    if r >= r_off:
        return 0.0
    s = (r - r_on) / (r_off - r_on)
    return 1.0 - s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def compute_k13_half_angle(r1: float, r2: float, cos_th: float) -> tuple[float, bool]:
    """Exact half-angle regularized 1-3 chord stiffness preserving the removable ``theta -> 0`` limit.

    Uses the exact trigonometric identity:
      ``r13^2 / (r1^2 r2^2 sin^2(theta)) = 1 / (r1 r2 cos^2(theta/2)) + (r1 - r2)^2 / (r1^2 r2^2 sin^2(theta))``
    with floor ``theta_min = 15 deg``.
    """
    c = max(-1.0, min(1.0, float(cos_th)))
    cos2_half = 0.5 * (1.0 + c)
    sin2_th = max(0.0, 1.0 - c * c)
    clamped = (cos2_half < SIN2_HALF_THETA_MIN) or (abs(r1 - r2) > 1e-12 and sin2_th < SIN2_THETA_MIN)
    term_sym = 1.0 / (r1 * r2 * max(cos2_half, SIN2_HALF_THETA_MIN))
    dr = r1 - r2
    term_asym = (dr * dr) / (r1 * r1 * r2 * r2 * max(sin2_th, SIN2_THETA_MIN)) if abs(dr) > 1e-15 else 0.0
    return DREIDING_K_THETA_EFF * (term_sym + term_asym), clamped


def canonical_residue_keys(structure: CleanedStructure) -> list[tuple[str, int, str, str]]:
    """Return deterministic biological sorting keys ``(chain, auth_seq_id, ins_code, key)``."""
    return [(str(r.chain), int(r.auth_seq_id), str(r.ins_code), str(r.key)) for r in structure.residues]


def canonical_residue_order(structure: CleanedStructure) -> np.ndarray:
    """Return permutation indices sorting ``structure.residues`` into canonical biological order."""
    keys = canonical_residue_keys(structure)
    return np.asarray(sorted(range(len(keys)), key=lambda i: keys[i]), dtype=np.int64)


def _canonical_rank_from_keys(keys: Sequence[tuple[str, int, str, str]]) -> np.ndarray:
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    rank = np.empty(len(keys), dtype=np.int64)
    for r, idx in enumerate(order):
        rank[idx] = r
    return rank


def build_canonical_backbone_mask(
    ca_coords: np.ndarray,
    residue_order_keys: Sequence[tuple[str, int, str, str]],
    *,
    max_ca_dist: float = 4.5,
) -> np.ndarray:
    """Construct permutation-invariant intra-chain consecutive C-alpha covalent backbone mask."""
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    bb = np.zeros((n, n), dtype=bool)
    if n < 2:
        return bb
    order = sorted(range(n), key=lambda idx: residue_order_keys[idx])
    for pos in range(n - 1):
        i = order[pos]
        j = order[pos + 1]
        if residue_order_keys[i][0] == residue_order_keys[j][0]:
            d_ij = float(np.linalg.norm(coords[j] - coords[i]))
            if 1e-6 < d_ij <= max_ca_dist:
                bb[i, j] = True
                bb[j, i] = True
    return bb


def backbone_hop_distances(n: int, bb_mask: np.ndarray, chains: Sequence[str]) -> np.ndarray:
    """Compute unweighted intra-chain covalent backbone hop distances ``d_bb``."""
    bb = np.asarray(bb_mask, dtype=bool).copy()
    bb = bb | bb.T
    np.fill_diagonal(bb, False)
    ch = np.asarray(chains, dtype=object)
    if n > 0:
        bb &= ch[:, None] == ch[None, :]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if not np.any(bb):
        d = np.full((n, n), np.inf, dtype=np.float64)
        np.fill_diagonal(d, 0.0)
        return d
    return np.asarray(shortest_path(csr_matrix(bb.astype(np.int8)), directed=False, unweighted=True), dtype=np.float64)


def _reconstruct_sp2_nh(
    structure: CleanedStructure,
    bb_mask: np.ndarray,
    canon_rank: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Reconstruct ideal sp2 amide N-H unit vectors and H coordinates (PRO and N-termini excluded)."""
    n = len(structure.residues)
    bb_atoms: list[dict[str, np.ndarray]] = []
    for idx in range(n):
        amap: dict[str, np.ndarray] = {}
        for atom_name, _, xyz in structure.heavy_atoms_by_idx[idx]:
            un = atom_name.strip().upper()
            if un in ("N", "CA", "C"):
                amap[un] = np.asarray(xyz, dtype=np.float64)
        bb_atoms.append(amap)

    nh_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n):
        if normalize_aa3(structure.residues[i].comp) == "PRO":
            continue
        ai = bb_atoms[i]
        if "N" not in ai or "CA" not in ai:
            continue
        nbrs = np.flatnonzero(bb_mask[i])
        prevs = [int(j) for j in nbrs if canon_rank[int(j)] < canon_rank[i]]
        if not prevs:
            continue
        prev_i = max(prevs, key=lambda j: int(canon_rank[j]))
        if "C" not in bb_atoms[prev_i]:
            continue
        v_nc = bb_atoms[prev_i]["C"] - ai["N"]
        v_nca = ai["CA"] - ai["N"]
        n1, n2 = float(np.linalg.norm(v_nc)), float(np.linalg.norm(v_nca))
        if n1 <= 1e-9 or n2 <= 1e-9:
            continue
        bis = v_nc / n1 + v_nca / n2
        nb = float(np.linalg.norm(bis))
        if nb <= 1e-9:
            continue
        d_nh = -bis / nb
        r_h = ai["N"] + PEPTIDE_R_NH * d_nh
        nh_map[i] = (d_nh, r_h)
    return nh_map


def _hb_cos4_factor(
    donor_res: int, acceptor_xyz: np.ndarray, nh_map: dict[int, tuple[np.ndarray, np.ndarray]]
) -> float:
    entry = nh_map.get(donor_res)
    if entry is None:
        return 0.0
    d_nh, r_h = entry
    v_ha = acceptor_xyz - r_h
    n_ha = float(np.linalg.norm(v_ha))
    if n_ha <= 1e-9:
        return 0.0
    c = float(np.dot(d_nh, v_ha / n_ha))
    if c <= 0.0:
        return 0.0
    c2 = c * c
    return c2 * c2


@dataclass
class AnisoElasticSystem:
    """Positive-definite 3D anisotropic elastic network system ``H_aniso = B_3D @ B_3D.T``."""

    n_residues: int
    n_edges: int
    n_components: int
    comp_labels: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_k: np.ndarray
    K_pair: np.ndarray
    B_3D: csc_matrix
    H_sparse: csc_matrix
    d_bb: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    _H_dense_cache: np.ndarray | None = field(default=None, repr=False)

    @property
    def H_aniso(self) -> np.ndarray:
        """Lazily materialize the dense symmetric ``3N x 3N`` Hessian matrix."""
        if self._H_dense_cache is None:
            h_mat = self.H_sparse.toarray()
            self._H_dense_cache = 0.5 * (h_mat + h_mat.T)
        return self._H_dense_cache


def build_h_aniso_from_coords(
    ca_coords: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_k: np.ndarray,
    *,
    d_bb: np.ndarray | None = None,
    diagnostics: dict[str, Any] | None = None,
    materialize_dense: bool | None = None,
) -> AnisoElasticSystem:
    """Assemble sparse & optional dense PSD ``H_aniso = B_3D @ B_3D.T`` from explicit edges."""
    ca = np.asarray(ca_coords, dtype=np.float64)
    n = int(ca.shape[0])
    eu = np.asarray(edge_u, dtype=np.int64)
    ev = np.asarray(edge_v, dtype=np.int64)
    ek = np.asarray(edge_k, dtype=np.float64)
    m = int(eu.size)

    K_pair = np.zeros((n, n), dtype=np.float64)
    if m > 0:
        K_pair[eu, ev] = ek
        K_pair[ev, eu] = ek

    if m == 0:
        B_3D = csc_matrix((3 * n, 0), dtype=np.float64)
        H_sparse = csc_matrix((3 * n, 3 * n), dtype=np.float64)
        n_comp = n
        labels = np.arange(n, dtype=np.int64)
    else:
        disp = ca[ev] - ca[eu]
        dists = np.linalg.norm(disp, axis=1)
        if not (bool(np.all(dists > 1e-12)) and bool(np.all(ek > 0.0))):
            raise ValueError("All elastic edges must have positive distance and positive stiffness.")
        u_hat = disp / dists[:, None]
        sku = np.sqrt(ek)[:, None] * u_hat
        e_idx = np.arange(m, dtype=np.int64)
        rows = np.concatenate([3 * eu, 3 * eu + 1, 3 * eu + 2, 3 * ev, 3 * ev + 1, 3 * ev + 2])
        cols = np.tile(e_idx, 6)
        vals = np.concatenate([sku[:, 0], sku[:, 1], sku[:, 2], -sku[:, 0], -sku[:, 1], -sku[:, 2]])
        B_3D = csc_matrix((vals, (rows, cols)), shape=(3 * n, m), dtype=np.float64)
        H_sparse = (B_3D @ B_3D.T).tocsc()
        H_sparse = (0.5 * (H_sparse + H_sparse.T)).tocsc()
        adj = csr_matrix(
            (np.ones(2 * m, dtype=np.int8), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
            shape=(n, n),
        )
        n_comp, labels = connected_components(adj, directed=False)

    if d_bb is None:
        d_bb = np.full((n, n), np.inf, dtype=np.float64)
        np.fill_diagonal(d_bb, 0.0)

    if materialize_dense is None:
        materialize_dense = n <= DENSE_EIGH_MAX_N
    h_dense: np.ndarray | None = None
    if materialize_dense:
        h_raw = H_sparse.toarray()
        h_dense = 0.5 * (h_raw + h_raw.T)

    return AnisoElasticSystem(
        n_residues=n,
        n_edges=m,
        n_components=int(n_comp),
        comp_labels=np.asarray(labels, dtype=np.int64),
        edge_u=eu,
        edge_v=ev,
        edge_k=ek,
        K_pair=K_pair,
        B_3D=B_3D,
        H_sparse=H_sparse,
        d_bb=d_bb,
        diagnostics=diagnostics or {},
        _H_dense_cache=h_dense,
    )


def build_h_aniso_protein(
    structure: CleanedStructure,
    graph: GraphBundle | None = None,
    *,
    tier_override: ResolutionTier | None = None,
) -> AnisoElasticSystem:
    """Build calibrated positive-definite ``H_aniso`` across ``R1/R2/R3`` with zero 1-3 double-counting."""
    n = len(structure.residues)
    tier = tier_override if tier_override is not None else structure.resolution_tier
    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    chains = [str(r.chain) for r in structure.residues]
    canon_keys = canonical_residue_keys(structure)
    canon_rank = _canonical_rank_from_keys(canon_keys)

    if graph is not None:
        bb_mask = np.asarray(graph.backbone_mask, dtype=bool).copy()
        bb_mask = bb_mask | bb_mask.T
        np.fill_diagonal(bb_mask, False)
        if n > 0:
            ch_arr = np.asarray(chains, dtype=object)
            bb_mask &= ch_arr[:, None] == ch_arr[None, :]
    else:
        bb_mask = build_canonical_backbone_mask(ca, canon_keys)

    d_bb = backbone_hop_distances(n, bb_mask, chains)
    K = np.zeros((n, n), dtype=np.float64)
    diag: dict[str, Any] = {
        "tier": tier.value,
        "n_hb_total": 0,
        "n_hb_cross_beta": 0,
        "n_ss_bridges": 0,
        "n_13_triples": 0,
        "n_13_clamped": 0,
        "k13_all_med": None,
        "max_cb_mod_factor": 1.0,
        "max_nc_spring": 0.0,
        "bb_spring_med": DREIDING_K_BB if np.any(bb_mask) else 0.0,
    }

    if n == 0:
        return build_h_aniso_from_coords(
            ca,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            d_bb=d_bb,
            diagnostics=diag,
        )

    # 1. Non-bonded packing strictly for d_bb >= 3 (consistent across R1, R2, R3)
    ca_pairs = cKDTree(ca).query_pairs(r=HINSEN_CUTOFF_A, output_type="ndarray")
    if ca_pairs.size > 0:
        ia, ib = ca_pairs[:, 0], ca_pairs[:, 1]
        valid = d_bb[ia, ib] >= 3.0
        ia, ib = ia[valid], ib[valid]
        if ia.size > 0:
            r_ca = np.linalg.norm(ca[ia] - ca[ib], axis=1)
            r_eff_nm = np.maximum(r_ca, HINSEN_SWITCH_A) / 10.0
            k_ca_base = (HINSEN_POWER_COEFF * (r_eff_nm**-6)) * KJ_NM2_TO_KCAL_A2
            if tier == ResolutionTier.R3:
                k_pair = k_ca_base
            else:
                cb = np.asarray(structure.cb_coords, dtype=np.float64)
                r_cb = np.linalg.norm(cb[ia] - cb[ib], axis=1)
                f_cb = np.clip(r_ca / (r_cb + CB_SOFT_SHIFT_A), CB_MOD_MIN, CB_MOD_MAX)
                aa_idx = np.asarray(
                    [AA3_TO_MJ96_IDX.get(normalize_aa3(r.comp), -1) for r in structure.residues],
                    dtype=np.int64,
                )
                known = (aa_idx[ia] >= 0) & (aa_idx[ib] >= 0)
                m_mj = np.ones(ia.size, dtype=np.float64)
                if np.any(known):
                    m_mj[known] = MJ96_MODULATION_MATRIX[aa_idx[ia[known]], aa_idx[ib[known]]]
                k_pair = m_mj * f_cb * k_ca_base
                diag["max_cb_mod_factor"] = float(np.max(f_cb))
            np.add.at(K, (ia, ib), k_pair)
            np.add.at(K, (ib, ia), k_pair)
            diag["max_nc_spring"] = float(np.max(k_pair))

    if tier != ResolutionTier.R3:
        # 2. Positive-definite directional backbone H-bonds strictly at r_DA <= 3.50 A (R1/R2)
        nh_map = _reconstruct_sp2_nh(structure, bb_mask, canon_rank)
        bb_coords: list[np.ndarray] = []
        bb_res: list[int] = []
        bb_is_n: list[bool] = []
        bb_is_o: list[bool] = []
        for idx, res in enumerate(structure.residues):
            comp = normalize_aa3(res.comp)
            for aname, _, xyz in sorted(
                structure.heavy_atoms_by_idx[idx],
                key=lambda x: (x[0].strip().upper(), x[1].strip().upper()),
            ):
                un = aname.strip().upper()
                if un == "N" and comp != "PRO":
                    bb_coords.append(np.asarray(xyz, dtype=np.float64))
                    bb_res.append(idx)
                    bb_is_n.append(True)
                    bb_is_o.append(False)
                elif un in BACKBONE_ACCEPTOR_ATOMS:
                    bb_coords.append(np.asarray(xyz, dtype=np.float64))
                    bb_res.append(idx)
                    bb_is_n.append(False)
                    bb_is_o.append(True)

        if len(bb_coords) >= 2:
            arr = np.asarray(bb_coords, dtype=np.float64)
            res_arr = np.asarray(bb_res, dtype=np.int64)
            n_arr = np.asarray(bb_is_n, dtype=bool)
            o_arr = np.asarray(bb_is_o, dtype=bool)
            pairs = cKDTree(arr).query_pairs(r=HB_CUT_OFF, output_type="ndarray")
            for pa, pb in pairs:
                ia_i, ib_i = int(pa), int(pb)
                ra, rb = int(res_arr[ia_i]), int(res_arr[ib_i])
                if ra == rb or d_bb[ra, rb] < 3.0:
                    continue
                if n_arr[ia_i] and o_arr[ib_i]:
                    f_ang = _hb_cos4_factor(ra, arr[ib_i], nh_map)
                elif n_arr[ib_i] and o_arr[ia_i]:
                    f_ang = _hb_cos4_factor(rb, arr[ia_i], nh_map)
                else:
                    continue
                if f_ang <= 0.0:
                    continue
                r_da = float(np.linalg.norm(arr[ia_i] - arr[ib_i]))
                if r_da > HB_CUT_OFF:
                    continue
                env = math.exp(-0.5 * ((r_da - HB_R0) / HB_SIGMA) ** 2) * quintic_switch(r_da, HB_CUT_ON, HB_CUT_OFF)
                if env <= 0.0:
                    continue
                is_long = bool(d_bb[ra, rb] >= 5.0)
                w_topo = HB_CROSS_BETA_BOOST if is_long else 1.0
                k_hb = w_topo * HB_K0 * env * f_ang
                if k_hb > 0.0:
                    K[ra, rb] += k_hb
                    K[rb, ra] += k_hb
                    diag["n_hb_total"] += 1
                    if is_long:
                        diag["n_hb_cross_beta"] += 1

        # 3. Covalent disulfide S-S bridges (Tier R1 only)
        if tier == ResolutionTier.R1:
            sg_pts: list[tuple[int, np.ndarray]] = []
            for idx, res in enumerate(structure.residues):
                if normalize_aa3(res.comp) != "CYS":
                    continue
                for aname, _, xyz in structure.heavy_atoms_by_idx[idx]:
                    if aname.strip().upper() == "SG":
                        sg_pts.append((idx, np.asarray(xyz, dtype=np.float64)))
                        break
            for a in range(len(sg_pts)):
                ia_r, xa = sg_pts[a]
                for b in range(a + 1, len(sg_pts)):
                    ib_r, xb = sg_pts[b]
                    if d_bb[ia_r, ib_r] < 3.0:
                        continue
                    r_ss = float(np.linalg.norm(xa - xb))
                    if r_ss <= SS_CUTOFF_A:
                        K[ia_r, ib_r] += SS_K_COV
                        K[ib_r, ia_r] += SS_K_COV
                        diag["n_ss_bridges"] += 1

    # 4. Covalent peptide backbone (d_bb == 1)
    K[bb_mask] = DREIDING_K_BB

    # 5. Exact half-angle regularized 1-3 bond-angle chord stiffness (d_bb == 2; ALL tiers, ZERO double-counting)
    k13_all: list[float] = []
    for mid in range(n):
        nbrs = np.flatnonzero(bb_mask[mid])
        if nbrs.size < 2:
            continue
        for a in range(nbrs.size):
            u = int(nbrs[a])
            for b in range(a + 1, nbrs.size):
                v = int(nbrs[b])
                if bb_mask[u, v]:
                    continue
                v1 = ca[u] - ca[mid]
                v2 = ca[v] - ca[mid]
                r1 = float(np.linalg.norm(v1))
                r2 = float(np.linalg.norm(v2))
                if r1 <= 1e-9 or r2 <= 1e-9:
                    continue
                cos_th = max(-1.0, min(1.0, float(np.dot(v1, v2) / (r1 * r2))))
                k13, is_clamped = compute_k13_half_angle(r1, r2, cos_th)
                if is_clamped:
                    diag["n_13_clamped"] += 1
                K[u, v] += k13
                K[v, u] += k13
                diag["n_13_triples"] += 1
                k13_all.append(k13)

    if k13_all:
        diag["k13_all_med"] = float(np.median(k13_all))

    np.fill_diagonal(K, 0.0)
    K = 0.5 * (K + K.T)

    # Canonical edge ordering by residue key so B_3D assembly is deterministic & S_N-invariant
    keys = [r.key for r in structure.residues]
    iu_raw, ju_raw = np.where(np.triu(K > 0.0, k=1))
    recs: list[tuple[str, str, int, int, float]] = []
    for i_idx, j_idx in zip(iu_raw.tolist(), ju_raw.tolist(), strict=True):
        if float(np.linalg.norm(ca[j_idx] - ca[i_idx])) <= 1e-12:
            continue
        k_ij = float(K[i_idx, j_idx])
        if k_ij <= 0.0:
            continue
        if keys[i_idx] < keys[j_idx]:
            recs.append((keys[i_idx], keys[j_idx], i_idx, j_idx, k_ij))
        else:
            recs.append((keys[j_idx], keys[i_idx], j_idx, i_idx, k_ij))
    recs.sort(key=lambda r: (r[0], r[1]))
    eu = np.asarray([r[2] for r in recs], dtype=np.int64)
    ev = np.asarray([r[3] for r in recs], dtype=np.int64)
    ek = np.asarray([r[4] for r in recs], dtype=np.float64)
    return build_h_aniso_from_coords(ca, eu, ev, ek, d_bb=d_bb, diagnostics=diag)


def build_analytic_rigid_basis(ca_coords: np.ndarray, comp_labels: np.ndarray) -> np.ndarray:
    """Build exact orthonormal multi-component rigid-body basis ``U_0`` (``d_0(alpha) in {3, 5, 6}``)."""
    ca = np.asarray(ca_coords, dtype=np.float64)
    n = int(ca.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    cols: list[np.ndarray] = []
    for cid in sorted(set(int(c) for c in comp_labels)):
        idx = np.flatnonzero(comp_labels == cid)
        if idx.size == 0:
            continue
        pts = ca[idx]
        rel = pts - np.mean(pts, axis=0, keepdims=True)
        local_cols = np.zeros((3 * idx.size, 6), dtype=np.float64)
        for ax in range(3):
            local_cols[ax::3, ax] = 1.0
        axes = np.eye(3, dtype=np.float64)
        for ax in range(3):
            local_cols[:, 3 + ax] = np.cross(axes[ax][None, :], rel).reshape(-1)
        u_loc, s_loc, _ = svd(local_cols, full_matrices=False)
        keep = s_loc > 1e-12 * max(float(s_loc[0]), 1.0)
        for k in np.flatnonzero(keep):
            vec = np.zeros(3 * n, dtype=np.float64)
            for li, gi in enumerate(idx.tolist()):
                vec[3 * gi : 3 * gi + 3] = u_loc[3 * li : 3 * li + 3, k]
            cols.append(vec)
    if not cols:
        return np.zeros((3 * n, 0), dtype=np.float64)
    M = np.column_stack(cols)
    u_all, s_all, _ = svd(M, full_matrices=False)
    keep_all = s_all > 1e-12 * max(float(s_all[0]), 1.0)
    return u_all[:, keep_all]


def pocket_internal_projector(ca_coords: np.ndarray, pocket_indices: Sequence[int]) -> np.ndarray:
    """Return exact orthogonal projector ``Pi_L^{int} = I - Q_L Q_L^T`` removing rigid motions of pocket ``L``."""
    p_sorted = sorted(set(int(i) for i in pocket_indices))
    k = len(p_sorted)
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)
    pts = np.asarray(ca_coords, dtype=np.float64)[p_sorted]
    rel = pts - np.mean(pts, axis=0, keepdims=True)
    R_loc = np.zeros((3 * k, 6), dtype=np.float64)
    for ax in range(3):
        R_loc[ax::3, ax] = 1.0
    axes = np.eye(3, dtype=np.float64)
    for ax in range(3):
        R_loc[:, 3 + ax] = np.cross(axes[ax][None, :], rel).reshape(-1)
    u_r, s_r, _ = svd(R_loc, full_matrices=False)
    d_L = int(np.sum(s_r > 1e-12 * max(float(s_r[0]), 1.0)))
    Q_L = u_r[:, :d_L]
    proj = np.eye(3 * k, dtype=np.float64) - Q_L @ Q_L.T
    return 0.5 * (proj + proj.T)


def project_zero_force_zero_torque_multipole(
    ca_coords: np.ndarray,
    lining: Sequence[int],
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct unit-norm local net-force-free & net-torque-free multipole ``b_sf`` (exact ``|L| >= 2`` guard)."""
    ca = np.asarray(ca_coords, dtype=np.float64)
    n = int(ca.shape[0])
    lin = sorted(set(int(i) for i in lining))
    k = len(lin)
    if k < 2 or n == 0:
        return np.zeros(3 * n, dtype=np.float64), {
            "n_lining": float(k),
            "d_L_rigid_constraints": float(3 * k),
            "internal_dof": 0.0,
            "net_force_norm": 0.0,
            "torque_local_norm": 0.0,
            "torque_global_norm": 0.0,
        }

    pts = ca[lin]
    centroid = np.mean(pts, axis=0)
    rel = pts - centroid[None, :]
    norms = np.linalg.norm(rel, axis=1, keepdims=True)
    raw_local = np.where(norms > 1e-12, rel / np.maximum(norms, 1e-12), 0.0).reshape(-1)

    R_loc = np.zeros((3 * k, 6), dtype=np.float64)
    for ax in range(3):
        R_loc[ax::3, ax] = 1.0
    axes = np.eye(3, dtype=np.float64)
    for ax in range(3):
        R_loc[:, 3 + ax] = np.cross(axes[ax][None, :], rel).reshape(-1)
    u_r, s_r, _ = svd(R_loc, full_matrices=False)
    d_L = int(np.sum(s_r > 1e-12 * max(float(s_r[0]), 1.0)))
    Q_L = u_r[:, :d_L]

    b_loc = raw_local - Q_L @ (Q_L.T @ raw_local)
    nb = float(np.linalg.norm(b_loc))
    if nb <= 1e-12 and 3 * k > d_L:
        P_perp = np.eye(3 * k, dtype=np.float64) - Q_L @ Q_L.T
        _, u_p = eigh(0.5 * (P_perp + P_perp.T))
        b_loc = u_p[:, -1]
        nb = float(np.linalg.norm(b_loc))
    if nb > 1e-12:
        b_loc = b_loc / nb
    else:
        b_loc = np.zeros(3 * k, dtype=np.float64)

    b_full = np.zeros(3 * n, dtype=np.float64)
    for li, gi in enumerate(lin):
        b_full[3 * gi : 3 * gi + 3] = b_loc[3 * li : 3 * li + 3]

    b_3 = b_full.reshape(n, 3)
    net_force = float(np.linalg.norm(np.sum(b_3, axis=0)))
    global_com = np.mean(ca, axis=0)
    torque_local = float(np.linalg.norm(np.sum(np.cross(ca - centroid[None, :], b_3), axis=0)))
    torque_global = float(np.linalg.norm(np.sum(np.cross(ca - global_com[None, :], b_3), axis=0)))
    return b_full, {
        "n_lining": float(k),
        "d_L_rigid_constraints": float(d_L),
        "internal_dof": float(max(0, 3 * k - d_L)),
        "net_force_norm": net_force,
        "torque_local_norm": torque_local,
        "torque_global_norm": torque_global,
    }


@dataclass(frozen=True)
class ElasticModalDecomposition:
    """Orthogonal rigid-body ``U_0`` and non-zero modal subspace ``(ev_nz, omega_nz, U_nz)``."""

    n_residues: int
    n_zero: int
    lam_max: float
    U_0: np.ndarray
    ev_nz: np.ndarray
    omega_nz: np.ndarray
    U_nz: np.ndarray
    is_exact_full: bool


def decompose_elastic_modes(
    system: AnisoElasticSystem,
    ca_coords: np.ndarray,
    *,
    dense_max_n: int = DENSE_EIGH_MAX_N,
    sparse_k_modes: int = 260,
) -> ElasticModalDecomposition:
    """Decompose ``H_aniso`` into exact ``U_0`` and non-zero eigenmodes with scalability guard.

    - For ``N <= dense_max_n`` (default ``320``): exact dense ``scipy.linalg.eigh(..., driver="evd")``.
    - For ``N > dense_max_n``: deterministic sparse shift-invert Lanczos (``splu`` + ``eigsh``)
      with exact analytic ``U_0`` orthogonalization and degeneracy-safe boundary handling,
      guaranteeing ``||U_0^T U_nz|| <= 1e-13`` and ``SE(3) x S_N <= 1e-6``.
    """
    n = int(system.n_residues)
    dim = 3 * n
    if n == 0 or system.n_edges == 0:
        u0 = build_analytic_rigid_basis(ca_coords, system.comp_labels) if n > 0 else np.zeros((0, 0), dtype=np.float64)
        return ElasticModalDecomposition(
            n_residues=n,
            n_zero=int(u0.shape[1]),
            lam_max=0.0,
            U_0=u0,
            ev_nz=np.zeros(0, dtype=np.float64),
            omega_nz=np.zeros(0, dtype=np.float64),
            U_nz=np.zeros((dim, 0), dtype=np.float64),
            is_exact_full=True,
        )

    if n <= dense_max_n:
        evals, evecs = eigh(system.H_aniso, driver="evd")
        lam_max = float(evals[-1]) if evals.size > 0 else 0.0
        if lam_max <= 1e-12:
            u0 = build_analytic_rigid_basis(ca_coords, system.comp_labels)
            return ElasticModalDecomposition(
                n_residues=n,
                n_zero=int(evals.size),
                lam_max=0.0,
                U_0=u0,
                ev_nz=np.zeros(0, dtype=np.float64),
                omega_nz=np.zeros(0, dtype=np.float64),
                U_nz=np.zeros((dim, 0), dtype=np.float64),
                is_exact_full=True,
            )
        nz_mask = evals > ZERO_MODE_REL_TOL * lam_max
        u0 = evecs[:, ~nz_mask]
        ev_nz = np.maximum(evals[nz_mask], 0.0)
        u_nz = evecs[:, nz_mask]
        return ElasticModalDecomposition(
            n_residues=n,
            n_zero=int(np.sum(~nz_mask)),
            lam_max=lam_max,
            U_0=u0,
            ev_nz=ev_nz,
            omega_nz=np.sqrt(ev_nz),
            U_nz=u_nz,
            is_exact_full=True,
        )

    # Large-N sparse shift-invert path (N > dense_max_n)
    u0_analytic = build_analytic_rigid_basis(ca_coords, system.comp_labels)
    n0_est = int(u0_analytic.shape[1])

    # Estimate largest eigenvalue deterministically for exact zero-mode threshold scaling
    # Deterministic SO(3)-invariant radial/constant seed vector for eigsh reproducibility
    v0_max = np.ones(dim, dtype=np.float64)
    try:
        lam_max_arr = eigsh(system.H_sparse, k=1, which="LA", tol=1e-6, v0=v0_max, return_eigenvectors=False)
        lam_max = float(lam_max_arr[-1])
    except Exception:
        lam_max = float(np.max(np.abs(system.H_sparse.diagonal())) * 2.0)

    if lam_max <= 1e-12:
        return ElasticModalDecomposition(
            n_residues=n,
            n_zero=dim,
            lam_max=0.0,
            U_0=u0_analytic,
            ev_nz=np.zeros(0, dtype=np.float64),
            omega_nz=np.zeros(0, dtype=np.float64),
            U_nz=np.zeros((dim, 0), dtype=np.float64),
            is_exact_full=False,
        )

    # Request n0_est + sparse_k_modes + buffer (for deep Krylov convergence & boundary degeneracy protection)
    k_target = min(dim - 2, n0_est + max(sparse_k_modes, 60) + 24)
    shift = 1e-4 * max(1.0, float(np.median(system.H_sparse.diagonal())))
    if not math.isfinite(shift) or shift <= 0.0:
        shift = 1e-4

    # Deterministic SO(3)-covariant initial vector: radial displacement from global centroid
    com = np.mean(ca_coords, axis=0, keepdims=True)
    v0_low = (ca_coords - com).reshape(-1).astype(np.float64)
    v0_norm = float(np.linalg.norm(v0_low))
    if v0_norm <= 1e-12:
        v0_low = np.ones(dim, dtype=np.float64)
    else:
        v0_low = v0_low / v0_norm

    try:
        h_shifted = (system.H_sparse + shift * eye(dim, format="csc", dtype=np.float64)).tocsc()
        lu = splu(h_shifted)
        op_inv = LinearOperator((dim, dim), matvec=lu.solve, dtype=np.float64)
        ev_raw, u_raw = eigsh(
            system.H_sparse,
            k=k_target,
            sigma=-shift,
            OPinv=op_inv,
            which="LM",
            tol=1e-12,
            v0=v0_low,
        )
    except Exception:
        # Ultra-safe fallback to dense eigh if sparse LU encounters a degenerate singular structure
        evals, evecs = eigh(system.H_aniso, driver="evd")
        nz_mask = evals > ZERO_MODE_REL_TOL * max(float(evals[-1]), 1e-12)
        ev_nz = np.maximum(evals[nz_mask], 0.0)
        return ElasticModalDecomposition(
            n_residues=n,
            n_zero=int(np.sum(~nz_mask)),
            lam_max=float(evals[-1]),
            U_0=evecs[:, ~nz_mask],
            ev_nz=ev_nz,
            omega_nz=np.sqrt(ev_nz),
            U_nz=evecs[:, nz_mask],
            is_exact_full=True,
        )

    order = np.argsort(ev_raw)
    ev_sorted = ev_raw[order]
    u_sorted = u_raw[:, order]

    nz_mask = ev_sorted > ZERO_MODE_REL_TOL * lam_max
    u0_num = u_sorted[:, ~nz_mask]
    # Prefer the exact superset of analytic rigid modes and any floppy zero modes
    if u0_num.shape[1] >= u0_analytic.shape[1]:
        u0 = u0_num
    else:
        u0 = u0_analytic

    ev_nz_all = np.maximum(ev_sorted[nz_mask], 0.0)
    u_nz_all = u_sorted[:, nz_mask]

    # Trim to sparse_k_modes while never splitting a degenerate multiplet at the cutoff
    m_keep = min(int(ev_nz_all.size), max(sparse_k_modes, 60))
    while m_keep < int(ev_nz_all.size) and abs(float(ev_nz_all[m_keep] - ev_nz_all[m_keep - 1])) <= 1e-7 * lam_max:
        m_keep += 1
    ev_nz = ev_nz_all[:m_keep]
    u_nz = u_nz_all[:, :m_keep].copy()

    # Explicitly deflate any trace residual projection onto U_0 and re-orthonormalize
    if u0.shape[1] > 0 and u_nz.shape[1] > 0:
        u_nz -= u0 @ (u0.T @ u_nz)
        u_nz -= u0 @ (u0.T @ u_nz)
        # Re-orthogonalize & re-diagonalize within the tiny m_keep x m_keep subspace
        q_sub, _ = np.linalg.qr(u_nz, mode="reduced")
        h_sub = q_sub.T @ (system.H_sparse @ q_sub)
        h_sub = 0.5 * (h_sub + h_sub.T)
        ev_sub, v_sub = eigh(h_sub)
        ev_nz = np.maximum(ev_sub, 0.0)
        u_nz = q_sub @ v_sub

    return ElasticModalDecomposition(
        n_residues=n,
        n_zero=int(u0.shape[1]),
        lam_max=lam_max,
        U_0=u0,
        ev_nz=ev_nz,
        omega_nz=np.sqrt(ev_nz),
        U_nz=u_nz,
        is_exact_full=False,
    )


def group_degenerate_modes(omega: np.ndarray, rel_tol: float = DEGEN_REL_TOL) -> list[tuple[int, int]]:
    """Group consecutive sorted eigenfrequencies into degenerate multiplets."""
    m = int(omega.size)
    if m == 0:
        return []
    w_max = float(np.max(omega))
    tol = rel_tol * max(w_max, 1e-12)
    groups: list[tuple[int, int]] = []
    s = 0
    for idx in range(1, m):
        if float(omega[idx] - omega[idx - 1]) > tol:
            groups.append((s, idx))
            s = idx
    groups.append((s, m))
    return groups


def compute_spectral_band_weights(
    ev_nz: np.ndarray,
    *,
    n_bands: int = HINGE_N_BANDS,
) -> np.ndarray:
    """Construct ``n_bands`` smooth log-spaced Gaussian partition-of-unity spectral weights ``w_b(lam_a)``.

    Every weight depends strictly on the eigenvalue ``lam_a`` (``sum_b w_b(lam_a) == 1``), so each
    band covariance ``C_b = sum_a (w_b(lam_a) / lam_a) u_a u_a^T = g_b(H)`` is a C^infinity smooth
    matrix function of ``H``, strictly ``O(d_g)``-invariant inside exact degenerate multiplets.
    """
    ev = np.asarray(ev_nz, dtype=np.float64)
    m = int(ev.size)
    k_b = max(1, int(n_bands))
    if m == 0:
        return np.zeros((k_b, 0), dtype=np.float64)
    if k_b == 1:
        return np.ones((1, m), dtype=np.float64)

    log_ev = np.log(np.maximum(ev, 1e-30))
    lo = float(log_ev[0])
    hi = float(log_ev[-1])
    span = hi - lo
    if span <= 1e-12:
        out = np.zeros((k_b, m), dtype=np.float64)
        out[0, :] = 1.0
        return out

    centers = np.linspace(lo, hi, k_b)
    # Compact Gaussian band width (0.30 * spacing, FWHM ~ 0.71 * spacing) prevents
    # the 1/lambda_0 thermal tail from overwhelming higher-frequency spectral bands.
    sigma = max(0.30 * span / float(k_b - 1), 1e-6)
    diff = (log_ev[None, :] - centers[:, None]) / sigma
    log_w = -0.5 * (diff * diff)
    log_w = log_w - np.max(log_w, axis=0, keepdims=True)
    raw = np.exp(log_w)
    denom = np.sum(raw, axis=0, keepdims=True)
    return np.divide(raw, denom, out=np.full_like(raw, 1.0 / float(k_b)), where=denom > 1e-300)


def compute_hingelog_scores(
    ca_coords: np.ndarray,
    system: AnisoElasticSystem,
    decomp: ElasticModalDecomposition | None = None,
    *,
    ball_r: float = HINGE_BALL_R_A,
    contact_r: float = HINGE_CONTACT_R_A,
    thermal_frac: float = HINGE_THERMAL_FRAC,
    n_bands: int = 1,
    degen_rel_tol: float = DEGEN_REL_TOL,
    compute_logdet: bool = True,
) -> dict[str, Any]:
    """Compute ``O(d_g)``-invariant smooth single-band ``C_th`` hinge (``global_log``) and ``H_logdet``.

    - ``global_log`` (primary default): single global collective thermal covariance
      ``C_th = sum_a (1 / lam_a) u_a u_a^T`` over the 99% thermal-weight mode prefix, with smooth
      anti-parallel shear weighting ``psi_smooth(e) = ((1 - clip(tau_th(e), -1, 1)) / 2)^4`` and
      exact Boltzmann shear energy ``w_mode[a] / lam_a``:
      ``H_global(i) = 0.5 * ln(1 + (1 / n_e(i)) sum_{e in E(i)} psi_smooth(e) * sum_a (w_a / lam_a) (b_e^T u_a)^2)``.
      Strictly ``O(d_g)``-invariant inside degenerate multiplets, ``C^infinity``-smooth everywhere,
      zero ``degen_rel_tol`` dependence, and eliminates ``N > 1,000`` zero-collapse without
      high-frequency surface-loop dilution.
    - ``repaired_logdet`` (``H_logdet``, ablation): multiplet-grouped ``log det(I + M_g)`` susceptibility.
    """
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    zeros = np.zeros(n, dtype=np.float64)
    if n < 2:
        return {
            "global_log": zeros,
            "repaired_logdet": zeros.copy(),
            "n_zero_modes": 3 * n,
            "n_eff_modes_global": 0,
            "n_eff_modes_logdet": 0,
            "n_bands": int(n_bands),
            "captured_weight_global": 0.0,
            "k_bar_nc": 0.0,
        }

    if decomp is None:
        decomp = decompose_elastic_modes(system, coords)

    ev_nz = decomp.ev_nz
    w_nz = decomp.omega_nz
    U_nz = decomp.U_nz
    m_nz = int(ev_nz.size)
    if m_nz == 0 or decomp.lam_max <= 1e-12:
        return {
            "global_log": zeros,
            "repaired_logdet": zeros.copy(),
            "n_zero_modes": decomp.n_zero,
            "n_eff_modes_global": 0,
            "n_eff_modes_logdet": 0,
            "n_bands": int(n_bands),
            "captured_weight_global": 0.0,
            "k_bar_nc": 0.0,
        }

    # Median non-bonded spring constant k_bar_nc (d_bb >= 3)
    if system.n_edges > 0:
        nc_mask = system.d_bb[system.edge_u, system.edge_v] >= 3.0
        if np.any(nc_mask):
            k_bar_nc = float(np.median(system.edge_k[nc_mask]))
        else:
            k_bar_nc = float(np.median(system.edge_k))
    else:
        k_bar_nc = 1.0

    # --- Mode-direct global collective thermal covariance C_th (ZERO group_degenerate_modes!) ---
    inv_ev = 1.0 / np.maximum(ev_nz, 1e-30)
    w_mode = inv_ev / max(float(np.sum(inv_ev)), 1e-30)
    cum_mode = np.cumsum(w_mode)
    m_glob = int(np.searchsorted(cum_mode, thermal_frac)) + 1
    m_glob = min(m_nz, max(1, m_glob))
    while m_glob < m_nz and abs(float(ev_nz[m_glob] - ev_nz[m_glob - 1])) <= 1e-12 * decomp.lam_max:
        m_glob += 1
    captured_weight_glob = float(cum_mode[m_glob - 1])

    alpha_th = inv_ev[:m_glob]  # (m_glob,) for C_th = sum_a (1 / lam_a) u_a u_a^T
    w_over_lam_glob = w_mode[:m_glob] * inv_ev[:m_glob]  # (m_glob,) Boltzmann thermal-weighted shear

    # --- Multiplet-grouped prefix for H_logdet ablation ---
    eff_groups: list[tuple[int, int]] = []
    g_lam = np.zeros(0, dtype=np.float64)
    w_th = np.zeros(0, dtype=np.float64)
    eff_end = 0
    if compute_logdet:
        groups = group_degenerate_modes(w_nz, rel_tol=degen_rel_tol)
        g_lam = np.asarray([float(np.mean(ev_nz[s:e])) for s, e in groups], dtype=np.float64)
        g_d = np.asarray([e - s for s, e in groups], dtype=np.float64)
        z_th = float(np.sum(g_d / np.maximum(g_lam, 1e-30)))
        w_th = (1.0 / np.maximum(g_lam, 1e-30)) / max(z_th, 1e-30)
        cum_th = np.cumsum(g_d * w_th)
        n_g_eff = int(np.searchsorted(cum_th, thermal_frac)) + 1
        n_g_eff = min(len(groups), max(1, n_g_eff))
        eff_groups = groups[:n_g_eff]
        eff_end = eff_groups[-1][1]

    max_end = max(m_glob, eff_end)
    U_max = U_nz[:, :max_end].reshape(n, 3, max_end)
    # Precompute trace(C_{th, uu}) for every residue u: (N,)
    norm_u_sq_glob = np.sum(U_max[:, :, :m_glob] ** 2, axis=1)  # (N, m_glob)
    tr_uu_th = norm_u_sq_glob @ alpha_th  # (N,)

    tree = cKDTree(coords)
    balls = tree.query_ball_point(coords, r=ball_r)
    d_bb = system.d_bb

    res_global = np.zeros(n, dtype=np.float64)
    res_logdet = np.zeros(n, dtype=np.float64)
    sqrt_k_bar = math.sqrt(max(k_bar_nc, 0.0))

    for i in range(n):
        nbrs = np.asarray(sorted(balls[i]), dtype=np.int64)
        m_nbr = int(nbrs.size)
        if m_nbr < 2:
            continue
        sub_coords = coords[nbrs]
        sub_dmat = squareform(pdist(sub_coords))
        sub_dbb = d_bb[np.ix_(nbrs, nbrs)]
        ia_l, ib_l = np.where(np.triu((sub_dbb >= 3.0) & (sub_dmat > 1e-9) & (sub_dmat <= contact_r), k=1))
        n_ep = int(ia_l.size)
        if n_ep == 0:
            continue
        eu = nbrs[ia_l]
        ev = nbrs[ib_l]
        disp = coords[ev] - coords[eu]
        u_hat = disp / np.linalg.norm(disp, axis=1, keepdims=True)

        diff_U = U_max[eu] - U_max[ev]
        proj = sqrt_k_bar * np.einsum("ec,eca->ea", u_hat, diff_U)
        proj_sq = proj * proj

        # Smooth single-band C_th anti-parallel shear: O(d_g)-invariant, C^infinity, zero N>1000 collapse!
        dot_glob = np.einsum("eca,eca->ea", U_max[eu, :, :m_glob], U_max[ev, :, :m_glob])  # (n_ep, m_glob)
        tr_uv_th = dot_glob @ alpha_th  # (n_ep,)
        denom_th = np.sqrt(tr_uu_th[eu] * tr_uu_th[ev] + 1e-30)  # (n_ep,)
        tau_th = np.clip(tr_uv_th / denom_th, -1.0, 1.0)
        psi_smooth = (0.5 * (1.0 - tau_th)) ** 4
        b_shear = proj_sq[:, :m_glob] @ w_over_lam_glob
        g_lin = float(np.sum(psi_smooth * b_shear)) / float(n_ep)
        res_global[i] = 0.5 * math.log1p(max(0.0, g_lin))

        if compute_logdet and eff_end > 0:
            dot_ij = (
                dot_glob[:, :eff_end]
                if eff_end <= m_glob
                else np.einsum("eca,eca->ea", U_max[eu, :, :eff_end], U_max[ev, :, :eff_end])
            )
            norm_u_sq = (
                norm_u_sq_glob[eu, :eff_end] if eff_end <= m_glob else np.sum(U_max[eu, :, :eff_end] ** 2, axis=1)
            )
            norm_v_sq = (
                norm_u_sq_glob[ev, :eff_end] if eff_end <= m_glob else np.sum(U_max[ev, :, :eff_end] ** 2, axis=1)
            )
            h_ld = 0.0
            for gi, (s, e) in enumerate(eff_groups):
                lam_g = float(g_lam[gi])
                wt = float(w_th[gi])
                tr_dot = np.sum(dot_ij[:, s:e], axis=1)
                nu_g = np.sum(norm_u_sq[:, s:e], axis=1)
                nv_g = np.sum(norm_v_sq[:, s:e], axis=1)
                tau_g = tr_dot / np.sqrt(nu_g * nv_g + 1e-30)
                psi_g = np.maximum(0.0, -tau_g)
                if np.any(psi_g > 0.0):
                    P_g = proj[:, s:e]
                    M_g = (P_g.T * psi_g[None, :]) @ P_g / (lam_g * float(n_ep))
                    evals_M = np.maximum(np.linalg.eigvalsh(0.5 * (M_g + M_g.T)), 0.0)
                    h_ld += wt * float(np.sum(np.log1p(evals_M)))
            res_logdet[i] = 0.5 * h_ld

    return {
        "global_log": res_global,
        "repaired_logdet": res_logdet,
        "n_zero_modes": decomp.n_zero,
        "n_eff_modes_global": m_glob,
        "n_eff_modes_logdet": eff_end,
        "n_bands": int(n_bands),
        "captured_weight_global": captured_weight_glob,
        "k_bar_nc": k_bar_nc,
    }


__all__ = [
    "AnisoElasticSystem",
    "ElasticModalDecomposition",
    "backbone_hop_distances",
    "build_analytic_rigid_basis",
    "build_canonical_backbone_mask",
    "build_h_aniso_from_coords",
    "build_h_aniso_protein",
    "canonical_residue_keys",
    "canonical_residue_order",
    "compute_hingelog_scores",
    "compute_k13_half_angle",
    "compute_spectral_band_weights",
    "decompose_elastic_modes",
    "group_degenerate_modes",
    "pocket_internal_projector",
    "project_zero_force_zero_torque_multipole",
    "quintic_switch",
]
