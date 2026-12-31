"""Unit tests for submissions/sheaf_quantum_allostery/local_sheaf.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ResidueInfo, ResolutionTier

from .constants import compute_positive_ww_stalk
from .local_sheaf import (
    blind_bayesian_cavity_leverage,
    blind_cgf_selective_leverage,
    blind_marginalized_distal_leverage,
    build_vr_2skeleton,
    compute_accessible_surface_mask,
    compute_ca_burial_nbr10,
    compute_ca_directional_asymmetry,
    compute_cavity_enclosure,
    compute_psl_cavity_features,
    expand_homomeric_orthosteric_union,
    fuse_channels_rank_probit,
    persistent_sheaf_laplacian_up_schur,
    rank_probit_unit_var,
    residualize_psl_by_burial,
    seeded_heteroscedastic_readout,
    sheaf_coboundary_matrices,
)


def test_sheaf_cochain_gauge_sign_invariance_and_schur_singular() -> None:
    rng = np.random.default_rng(404)
    tri_coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]])
    q_signed = np.array([-1.5, 2.3, -0.8])
    q_flipped = np.array([1.5, -2.3, 0.8])
    d0a, d1a = sheaf_coboundary_matrices(build_vr_2skeleton(np.arange(3), tri_coords, q_signed, eps_edge=1.5))
    d0b, _ = sheaf_coboundary_matrices(build_vr_2skeleton(np.arange(3), tri_coords, q_flipped, eps_edge=1.5))
    assert float(np.max(np.abs(d1a @ d0a))) <= 1e-14
    assert float(np.max(np.abs(np.linalg.eigvalsh(d0a.T @ d0a) - np.linalg.eigvalsh(d0b.T @ d0b)))) <= 1e-13

    # Singular L_II (isolated outer component) Schur complement matches Kron congruence
    pts14 = np.vstack([rng.normal(0.0, 4.0, size=(12, 3)), np.array([[100.0, 0.0, 0.0], [103.0, 0.0, 0.0]])])
    q14 = rng.uniform(0.5, 2.0, size=14)
    d0_14, _ = sheaf_coboundary_matrices(build_vr_2skeleton(np.arange(14), pts14, q14, eps_edge=8.5, eps_tri=0.0))
    x_sub = np.arange(6)
    i_sub = np.arange(6, 14)
    L_schur = persistent_sheaf_laplacian_up_schur(d0_14, x_sub)
    L_Y = d0_14.T @ d0_14
    Q = np.diag(q14)
    Lw = Q @ L_Y @ Q
    Lw_kron = (
        Lw[np.ix_(x_sub, x_sub)]
        - Lw[np.ix_(x_sub, i_sub)] @ np.linalg.pinv(Lw[np.ix_(i_sub, i_sub)], rcond=1e-12) @ Lw[np.ix_(i_sub, x_sub)]
    )
    Q_inv = np.diag(1.0 / q14[x_sub])
    assert float(np.max(np.abs(L_schur - Q_inv @ Lw_kron @ Q_inv))) <= 1e-12


def test_psl_cavity_boundaries_and_fast_equivalence() -> None:
    # Isolated N = 1
    f_iso = compute_psl_cavity_features(np.array([[0.0, 0.0, 0.0]]), compute_positive_ww_stalk(["TRP"]))
    assert all(np.all(np.isfinite(v)) for v in f_iso.values())
    assert float(f_iso["psl_score"][0]) == 0.0

    # Singleton |V_6| = 1, |V_9| = 4 boundary
    pts_v6_1 = np.array([[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, 7.2, 0.0], [0.0, 0.0, 7.5]])
    f_v6_1 = compute_psl_cavity_features(pts_v6_1, compute_positive_ww_stalk(["PHE", "LEU", "ALA", "TRP"]))
    assert float(f_v6_1["n_nbr_6"][0]) == 1.0
    assert float(f_v6_1["n_nbr_9"][0]) == 4.0
    assert all(np.all(np.isfinite(v)) for v in f_v6_1.values())
    assert float(f_v6_1["psl_score"][0]) > 0.0

    # Exact dimer N = 2 analytic Fiedler eigenvalue
    pts2 = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
    q2 = compute_positive_ww_stalk(["PHE", "GLY"])
    f2 = compute_psl_cavity_features(pts2, q2)
    analytic_lam2 = float((q2[0] ** 2 + q2[1] ** 2) / (3.8**2))
    assert abs(float(f2["fiedler_0_6"][0]) - analytic_lam2) <= 1e-13

    # Coincident atoms + unknown residue code
    pts_coin = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [5.0, 2.0, 3.0]])
    f_coin = compute_psl_cavity_features(pts_coin, compute_positive_ww_stalk(["ALA", "TRP", "UNK"]))
    assert all(np.all(np.isfinite(v)) for v in f_coin.values())


def test_burial_residualization_and_rank_probit_unit_var() -> None:
    rng = np.random.default_rng(505)
    n = 80
    coords = rng.normal(0.0, 10.0, size=(n, 3))
    q = compute_positive_ww_stalk(["LEU" if i % 2 == 0 else "ASP" for i in range(n)])
    feats = compute_psl_cavity_features(coords, q)
    nbr10 = compute_ca_burial_nbr10(coords)
    mask = compute_accessible_surface_mask(nbr10)

    resid = residualize_psl_by_burial(feats["psl_score"], nbr10, active_mask=mask)
    assert np.all(np.isfinite(resid))

    z_unit, sd_raw = rank_probit_unit_var(resid, active_mask=mask)
    assert sd_raw > 0.0
    assert float(np.var(z_unit[mask])) == pytest.approx(1.0, abs=1e-11)
    assert abs(float(np.mean(z_unit[mask]))) <= 1e-12

    # Constant channel -> all zero
    z_const, sd_const = rank_probit_unit_var(np.full(n, 2.5), active_mask=mask)
    assert sd_const == 0.0 and np.all(z_const == 0.0)

    # Equal-weight fusion
    fused = fuse_channels_rank_probit([resid, rng.normal(size=n)], active_mask=mask)
    assert np.all(np.isfinite(fused))


def test_blind_nw_bilinear_grid_matches_exact_and_is_perm_invariant() -> None:
    rng = np.random.default_rng(606)
    n = 110
    idx = np.arange(n, dtype=np.float64) + 0.5
    rad = 15.0 * (idx / n) ** (1.0 / 3.0)
    phi = np.arccos(1.0 - 2.0 * ((idx * 0.61803398875) % 1.0))
    theta = 2.0 * math.pi * idx * 0.7548776662
    coords = np.column_stack([rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)])
    dmat = squareform(pdist(coords))
    burial = compute_ca_burial_nbr10(coords)
    noise = rng.normal(0.0, 0.2, size=(n, n))
    noise = 0.5 * (noise + noise.T)
    cmat = np.exp(-dmat / 10.0) * (1.0 + 0.25 * noise)
    np.fill_diagonal(cmat, 0.0)

    bl_exact = blind_marginalized_distal_leverage(cmat, dmat, burial, force_mode="exact")
    bl_grid = blind_marginalized_distal_leverage(cmat, dmat, burial, force_mode="grid")
    rel_l2 = float(np.linalg.norm(bl_grid - bl_exact) / max(float(np.linalg.norm(bl_exact)), 1e-12))
    rho = float(spearmanr(bl_exact, bl_grid).statistic)
    assert rel_l2 < 0.01
    assert rho > 0.999

    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    bl_grid_p = blind_marginalized_distal_leverage(
        cmat[np.ix_(perm, perm)], dmat[np.ix_(perm, perm)], burial[perm], force_mode="grid"
    )
    assert float(np.max(np.abs(bl_grid - bl_grid_p[inv_perm]))) <= 1e-12


def test_homomeric_union_and_seeded_c2_equivariance() -> None:
    n_sub = 24
    angles = np.linspace(0.0, 2.0 * math.pi, n_sub, endpoint=False)
    sub_a = np.column_stack([-15.0 + 6.0 * np.cos(angles), 6.0 * np.sin(angles), np.linspace(-5.0, 5.0, n_sub)])
    sub_b = np.column_stack([-sub_a[:, 0], -sub_a[:, 1], sub_a[:, 2]])
    coords = np.vstack([sub_a, sub_b])
    dmat = squareform(pdist(coords))
    seq_a = ["ALA", "LEU", "PHE", "VAL", "GLY", "SER"] * 4

    def _make_dimer(seq_b: list[str]) -> CleanedStructure:
        residues: list[ResidueInfo] = []
        k2i: dict[str, int] = {}
        for i in range(n_sub):
            k = f"A:{i + 1}"
            k2i[k] = i
            residues.append(
                ResidueInfo(
                    key=k,
                    chain="A",
                    auth_seq_id=i + 1,
                    comp=seq_a[i],
                    ca_xyz=tuple(coords[i].tolist()),
                    cb_or_centroid_xyz=tuple(coords[i].tolist()),
                    ca_b=20.0,
                    z_b=0.0,
                    rsasa=0.4,
                    ca_neighbors_10a=6,
                )
            )
        for i in range(n_sub):
            idx = n_sub + i
            k = f"B:{i + 1}"
            k2i[k] = idx
            residues.append(
                ResidueInfo(
                    key=k,
                    chain="B",
                    auth_seq_id=i + 1,
                    comp=seq_b[i],
                    ca_xyz=tuple(coords[idx].tolist()),
                    cb_or_centroid_xyz=tuple(coords[idx].tolist()),
                    ca_b=20.0,
                    z_b=0.0,
                    rsasa=0.4,
                    ca_neighbors_10a=6,
                )
            )
        return CleanedStructure(
            pdb_id="DIMER",
            cif_path="<mem>",
            chains=["A", "B"],
            method="X-RAY DIFFRACTION",
            resolution_A=2.0,
            title="Test dimer",
            resolution_tier=ResolutionTier.R1,
            b_factor_valid=True,
            b_factor_reason="ok",
            stripped_het_counts={},
            residues=residues,
            ca_coords=coords,
            cb_coords=coords,
            rsasa_array=np.full(2 * n_sub, 0.4),
            ca_neighbors_10a_array=np.full(2 * n_sub, 6, dtype=np.int32),
            z_b_array=np.zeros(2 * n_sub),
            ca_dmat=dmat,
            key_to_idx=k2i,
            heavy_atoms_by_idx=[[] for _ in range(2 * n_sub)],
        )

    homo = _make_dimer(seq_a)
    union_homo = expand_homomeric_orthosteric_union(homo, [0, 1, 2])
    assert union_homo == [0, 1, 2, n_sub, n_sub + 1, n_sub + 2]

    # Exact C2 equivariance under symmetry-complete union
    perm_c2 = np.concatenate([np.arange(n_sub, 2 * n_sub), np.arange(0, n_sub)])
    burial = compute_ca_burial_nbr10(coords)
    raw = np.mean(np.exp(-dmat[:, union_homo] / 12.0), axis=1)
    sc = seeded_heteroscedastic_readout(raw, dmat, burial, union_homo)
    assert float(np.max(np.abs(sc - sc[perm_c2]))) <= 1e-13

    # Heterodimer must NOT expand across non-homologous chain
    hetero = _make_dimer(["TRP", "ASP", "ARG", "LYS", "GLU", "HIS"] * 4)
    union_hetero = expand_homomeric_orthosteric_union(hetero, [0, 1, 2])
    assert union_hetero == [0, 1, 2]


def test_rank_probit_outlier_safe_and_buried_tie_snapping() -> None:
    # Extreme outlier must NOT cause tie-chaining collapse of distinct [0, 1] values
    vals = np.concatenate([np.linspace(0.0, 1.0, 99), np.array([1e9])])
    z, _ = rank_probit_unit_var(vals)
    assert len(np.unique(z)) == 100

    # Buried inactive residues with 1e-14 symmetric jitter must tie-snap identically
    n = 20
    mask = np.zeros(n, dtype=bool)
    mask[:16] = True
    base = np.concatenate([np.linspace(0.0, 1.0, 16), np.array([0.2, 0.2 + 1e-14, 0.8, 0.8 - 1e-14])])
    swapped = np.concatenate([np.linspace(0.0, 1.0, 16), np.array([0.2 + 1e-14, 0.2, 0.8 - 1e-14, 0.8])])
    z1, _ = rank_probit_unit_var(base, active_mask=mask)
    z2, _ = rank_probit_unit_var(swapped, active_mask=mask)
    assert float(np.max(np.abs(z1 - z2))) == 0.0
    assert z1[16] == z1[17]
    assert z1[18] == z1[19]


def test_hse_overhang_cavity_enclosure_geometry_and_o3_invariance() -> None:
    # Build a dense 3D sphere of radius 16 A with:
    #  - a deep carved hemispherical pocket centered at (15, 0, 0) (radius 8 A)
    #  - a shallow groove centered at (0, 17, 0) (radius 6.5 A)
    #  - a protruding convex tip at (-22, 0, 0)
    grid = np.mgrid[-16:17:4.0, -16:17:4.0, -16:17:4.0].reshape(3, -1).T
    r_orig = np.linalg.norm(grid, axis=1)
    in_sphere = r_orig <= 16.0
    in_deep_pocket = np.linalg.norm(grid - np.array([15.0, 0.0, 0.0]), axis=1) < 8.0
    in_shallow_groove = np.linalg.norm(grid - np.array([0.0, 17.5, 0.0]), axis=1) < 6.5
    base_pts = grid[in_sphere & (~in_deep_pocket) & (~in_shallow_groove)]

    # Explicitly place 5 landmark probes:
    # 0: deep concave pocket floor at (7, 0, 0)
    # 1: shallow concave groove floor at (0, 11, 0)
    # 2: flat/outer surface residue on -y pole at (0, -16, 0)
    # 3: convex protruding tip at (-22, 0, 0)
    # 4: deep isotropic buried core at (0, 0, 0)
    probes = np.array(
        [
            [7.0, 0.0, 0.0],
            [0.0, 11.0, 0.0],
            [0.0, -16.0, 0.0],
            [-22.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Remove any grid point colliding with probes
    keep = np.min(np.linalg.norm(base_pts[:, None, :] - probes[None, :, :], axis=-1), axis=1) > 2.5
    coords = np.vstack([probes, base_pts[keep]])

    cav = compute_cavity_enclosure(coords)
    s_cav = cav["S_cav"]
    assert np.all(np.isfinite(s_cav))
    assert float(s_cav[0]) > float(s_cav[1]) > float(s_cav[2]) >= 0.0
    assert float(s_cav[2]) == 0.0 and float(s_cav[3]) == 0.0
    assert float(s_cav[0]) > float(s_cav[4])

    # O(3) x S_N invariance including improper reflection (det = -1)
    rng = np.random.default_rng(777)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) > 0.0:
        q_mat[:, 0] *= -1.0  # force reflection in O(3)
    perm = rng.permutation(coords.shape[0])
    inv_perm = np.argsort(perm)
    coords_t = (coords @ q_mat.T + np.array([12.0, -34.0, 5.5]))[perm]
    cav_t = compute_cavity_enclosure(coords_t)
    assert float(np.max(np.abs(s_cav - cav_t["S_cav"][inv_perm]))) <= 1e-13


def test_accessible_surface_mask_r1_pocket_wall_and_r3_isotropic_core() -> None:
    # 0: exposed mouth (rSASA=0.20), 1: pocket wall (rSASA=0.0, 4.5 A from 0),
    # 2..11: deep buried core cluster far from exposed mouth (30 A away)
    coords = np.zeros((12, 3), dtype=np.float64)
    coords[0] = [0.0, 0.0, 0.0]
    coords[1] = [4.5, 0.0, 0.0]
    for k in range(2, 12):
        ang = 2.0 * math.pi * (k - 2) / 10.0
        coords[k] = [30.0 + 3.0 * math.cos(ang), 3.0 * math.sin(ang), 0.5 * ((-1) ** k)]
    rsasa = np.zeros(12, dtype=np.float64)
    rsasa[0] = 0.20
    nbr10, alpha_asym, b_iso = compute_ca_directional_asymmetry(coords)
    assert np.all(alpha_asym >= 0.0) and np.all(alpha_asym <= 1.0 + 1e-12)
    assert np.all(b_iso >= 0.0)

    mask_r1 = compute_accessible_surface_mask(
        nbr10, ca_coords=coords, rsasa=rsasa, resolution_tier=ResolutionTier.R1, alpha_asym=alpha_asym
    )
    assert bool(mask_r1[0]) is True
    assert bool(mask_r1[1]) is True  # protected pocket-wall residue within 6 A of exposed mouth
    assert not np.any(mask_r1[2:])

    # R3 mask must exclude ONLY isotropic buried core (high nbr10 AND low alpha_asym)
    nbr_syn = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 18.0, 20.0])
    asym_syn = np.array([0.8, 0.7, 0.6, 0.5, 0.5, 0.4, 0.4, 0.3, 0.75, 0.05])
    mask_r3 = compute_accessible_surface_mask(nbr_syn, resolution_tier=ResolutionTier.R3, alpha_asym=asym_syn)
    assert bool(mask_r3[8]) is True  # high nbr10 but directional cavity wall (high alpha_asym)
    assert bool(mask_r3[9]) is False  # high nbr10 AND low alpha_asym -> isotropic buried core


def test_blind_cgf_and_bayesian_cavity_leverage_invariance_and_distal_only() -> None:
    rng = np.random.default_rng(818)
    n = 48
    idx = np.arange(n, dtype=np.float64) + 0.5
    rad = 14.0 * (idx / n) ** (1.0 / 3.0)
    phi = np.arccos(1.0 - 2.0 * ((idx * 0.61803398875) % 1.0))
    theta = 2.0 * math.pi * idx * 0.7548776662
    coords = np.column_stack([rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)])
    dmat = squareform(pdist(coords))
    _, _, b_iso = compute_ca_directional_asymmetry(coords)
    raw = rng.uniform(0.0, 1.0, size=(n, n))
    cmat = 0.5 * (raw + raw.T) * np.exp(-dmat / 12.0)
    np.fill_diagonal(cmat, 0.0)
    z_local, _ = rank_probit_unit_var(compute_cavity_enclosure(coords)["S_cav"])

    cgf = blind_cgf_selective_leverage(cmat, dmat, b_iso)
    bay = blind_bayesian_cavity_leverage(cmat, dmat, b_iso, z_local)
    assert np.all(np.isfinite(cgf)) and np.all(np.isfinite(bay))
    assert float(np.std(cgf)) > 0.0 and float(np.std(bay)) > 0.0

    # Strictly distal-only: modifying local pairs (d < 12 A) must cause zero drift
    d_cut = min(12.0, 0.5 * float(np.max(dmat)))
    cmat_near_mod = cmat.copy()
    near = (dmat > 0.0) & (dmat < d_cut - 1e-6)
    cmat_near_mod[near] = 999.0
    np.fill_diagonal(cmat_near_mod, 0.0)
    assert float(np.max(np.abs(cgf - blind_cgf_selective_leverage(cmat_near_mod, dmat, b_iso)))) == 0.0
    assert float(np.max(np.abs(bay - blind_bayesian_cavity_leverage(cmat_near_mod, dmat, b_iso, z_local)))) == 0.0

    # Permutation invariance <= 1e-12
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    cgf_p = blind_cgf_selective_leverage(cmat[np.ix_(perm, perm)], dmat[np.ix_(perm, perm)], b_iso[perm])
    bay_p = blind_bayesian_cavity_leverage(
        cmat[np.ix_(perm, perm)], dmat[np.ix_(perm, perm)], b_iso[perm], z_local[perm]
    )
    assert float(np.max(np.abs(cgf - cgf_p[inv_perm]))) <= 1e-12
    assert float(np.max(np.abs(bay - bay_p[inv_perm]))) <= 1e-12
