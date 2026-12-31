"""Unit tests for submissions/sheaf_quantum_allostery/propagators.py."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh, expm, solve, svdvals

from evalpipe.models import ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .elastic_backbone import (
    build_h_aniso_from_coords,
    build_h_aniso_protein,
    decompose_elastic_modes,
    pocket_internal_projector,
    project_zero_force_zero_torque_multipole,
)
from .propagators import (
    apply_calmon_curl_bandpass,
    build_chiral_hamiltonian,
    build_dirac_operator_2complex,
    build_weighted_dirac_hodge_2complex,
    chiral_ctqw_propagate_columns,
    compute_bimodal_core_preserving_damping,
    compute_q1_roqam_propagator,
    compute_q2_chiral_propagator,
    compute_vossel_lever_propagator,
    estimate_q1_ftqc_provenance,
    solve_preconditioned_gmres,
    solve_projected_resolvent,
    unitary_krylov_roqam,
    vossel_free_protein_transfer,
    vossel_schur_lever,
)


def _stiff_to_soft_lever_system():
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.5, 0.0, 0.0],
            [1.75, 3.0, 0.0],
            [0.9, 0.8, 3.5],
            [2.6, 1.9, 6.8],
            [0.0, 0.0, 10.5],
            [3.5, 0.0, 10.5],
            [1.75, 3.0, 10.5],
        ],
        dtype=np.float64,
    )
    edges = [
        (0, 1, 200.0),
        (1, 2, 200.0),
        (0, 2, 200.0),
        (0, 3, 80.0),
        (1, 3, 80.0),
        (2, 3, 80.0),
        (3, 4, 40.0),
        (0, 4, 25.0),
        (1, 4, 25.0),
        (2, 4, 25.0),
        (4, 5, 10.0),
        (4, 6, 10.0),
        (4, 7, 10.0),
        (3, 5, 6.0),
        (3, 6, 6.0),
        (3, 7, 6.0),
        (5, 6, 2.0),
        (6, 7, 2.0),
        (5, 7, 2.0),
        (0, 5, 1.5),
        (1, 6, 1.5),
        (2, 7, 1.5),
    ]
    sys_lev = build_h_aniso_from_coords(
        coords,
        np.array([e[0] for e in edges]),
        np.array([e[1] for e in edges]),
        np.array([e[2] for e in edges]),
    )
    return coords, sys_lev


def test_vossel_free_protein_exact_kkt_and_nonreciprocity() -> None:
    coords, sys_lev = _stiff_to_soft_lever_system()
    dec = decompose_elastic_modes(sys_lev, coords)
    G = (dec.U_nz / dec.ev_nz[None, :]) @ dec.U_nz.T

    pA = [0, 1, 2]
    pX = [5, 6, 7]
    free_res = vossel_free_protein_transfer(G, dec.U_0, coords, pA, pX)

    bA, _ = project_zero_force_zero_torque_multipole(coords, pA)
    bX, _ = project_zero_force_zero_torque_multipole(coords, pX)
    vA = vossel_schur_lever(sys_lev.H_aniso, pA, bA[:9])
    vX = vossel_schur_lever(sys_lev.H_aniso, pX, bX[15:])

    assert vA["S_is_strictly_pd"] and vX["S_is_strictly_pd"]
    assert vA["energy_balance_err"] <= 1e-12
    assert float(np.linalg.norm(free_res["K_tilde_A"] - vA["C_schur"]) / np.linalg.norm(vA["C_schur"])) <= 1e-11

    x_rows = [3 * vA["s_set"].index(i) + a for i in pX for a in range(3)]
    a_rows = [3 * vX["s_set"].index(i) + a for i in pA for a in range(3)]
    Pi_A = pocket_internal_projector(coords, pA)
    Pi_X = pocket_internal_projector(coords, pX)
    T_XA_direct = Pi_X @ vA["T_transfer"][x_rows, :] @ Pi_A
    T_AX_direct = Pi_A @ vX["T_transfer"][a_rows, :] @ Pi_X

    rel_err = float(np.linalg.norm(T_XA_direct - free_res["T_int"]) / np.linalg.norm(T_XA_direct))
    assert rel_err <= 1e-10
    assert float(np.linalg.norm(T_XA_direct) / np.linalg.norm(T_AX_direct)) > 5.0

    # Scalable all-pairs propagator
    prop = compute_vossel_lever_propagator(sys_lev, coords, decomp=dec, ortho_indices=pA)
    assert prop["C_vossel"].shape == (8, 8)
    assert np.allclose(prop["C_vossel"], prop["C_vossel"].T, atol=1e-14)
    assert prop["nonreciprocity_ratio"] > 0.05
    assert np.all(np.isfinite(prop["seeded_raw"]))


def test_q1_roqam_orthogonality_buried_resonance_gmres_and_krylov() -> None:
    s_r1, g_r1, _ = build_synthetic_test_structure(n_residues=24, resolution_tier=ResolutionTier.R1)
    sys_r1 = build_h_aniso_protein(s_r1, g_r1)
    dec = decompose_elastic_modes(sys_r1, s_r1.ca_coords)

    q1 = compute_q1_roqam_propagator(sys_r1, s_r1, decomp=dec)
    assert q1["max_u0_leak"] <= 1e-12
    assert q1["Q_mode_7"] > 1.0
    assert np.allclose(q1["C_q1"], q1["C_q1"].T, atol=1e-14)
    prov = q1["hardware_provenance"]
    assert prov["opaque_multi_qubit_unitary"] is False
    assert prov["data_loading_2q_gates"] + prov["evolution_2q_gates"] == prov["n_2q_gates"]

    # Uniform buried exact-resonance nonsingularity guard (gamma_floor = 1e-4 * omega_7)
    w7 = float(dec.omega_nz[0])
    g_bur, _ = compute_bimodal_core_preserving_damping(sys_r1.K_pair, np.zeros(24), w7)
    gamma_3n = np.repeat(g_bur, 3)
    Gamma_nz = (dec.U_nz.T * gamma_3n[None, :]) @ dec.U_nz
    Gamma_nz = 0.5 * (Gamma_nz + Gamma_nz.T)
    G_res, A_res = solve_projected_resolvent(dec.ev_nz, dec.U_nz, Gamma_nz, w7)
    assert float(svdvals(A_res)[-1]) >= 0.5 * 1e-4 * (w7 * w7)
    assert np.all(np.isfinite(G_res))

    # Diagonally preconditioned GMRES check
    rng = np.random.default_rng(707)
    b = rng.normal(size=A_res.shape[0]).astype(np.complex128)
    b /= np.linalg.norm(b)
    x_exact = solve(A_res, b, assume_a="sym")
    x_gm, gm_info = solve_preconditioned_gmres(A_res, b)
    assert gm_info["converged"] is True
    assert float(np.linalg.norm(x_gm - x_exact) / np.linalg.norm(x_exact)) < 1e-6

    # Unitary-Krylov ROQAM broadband Green's function check
    freqs = np.geomspace(w7 * 1.05, float(dec.omega_nz[min(10, dec.omega_nz.size - 1)]), 6)
    b_ac = np.zeros(dec.omega_nz.size, dtype=np.complex128)
    n_ac = min(16, dec.omega_nz.size)
    b_ac[:n_ac] = 1.0 / np.sqrt(dec.ev_nz[:n_ac])
    b_ac /= np.linalg.norm(b_ac)
    roq = unitary_krylov_roqam(dec.omega_nz, Gamma_nz, freqs, b_ac, r_krylov=min(36, dec.omega_nz.size))
    for fi, wq in enumerate(freqs.tolist()):
        A_w = np.diag(dec.ev_nz - wq * wq).astype(np.complex128) - 1j * wq * Gamma_nz
        g_ex = complex(np.vdot(b_ac, solve(A_w, b_ac, assume_a="sym")))
        assert abs(roq["gf_values"][fi] - g_ex) / max(abs(g_ex), 1e-15) < 1e-2

    rep = estimate_q1_ftqc_provenance(700, 2790)
    assert rep["n_2q_gates"] > 2000 and rep["opaque_multi_qubit_unitary"] is False


def test_q2_chiral_ctqw_constructions_mirror_and_expm_multiply() -> None:
    # C3 chiral prism: pseudoscalar breaks reciprocity, mirror reflection transposes P_q
    r_ring, h_prism = 3.0, 4.0
    coords_c3 = np.zeros((6, 3), dtype=np.float64)
    normals_c3 = np.zeros((6, 3), dtype=np.float64)
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        coords_c3[k] = [r_ring * math.cos(ang), r_ring * math.sin(ang), 0.0]
        coords_c3[3 + k] = [r_ring * math.cos(ang + 0.35), r_ring * math.sin(ang + 0.35), h_prism]
        tang = np.array([-math.sin(ang), math.cos(ang), 0.0])
        normals_c3[k] = (0.7 * tang + np.array([0.0, 0.0, 0.7])) / math.hypot(0.7, 0.7)
        tang2 = np.array([-math.sin(ang + 0.35), math.cos(ang + 0.35), 0.0])
        normals_c3[3 + k] = (0.7 * tang2 + np.array([0.0, 0.0, 0.7])) / math.hypot(0.7, 0.7)

    J = np.zeros((6, 6), dtype=np.float64)
    for k in range(3):
        for a, b, w in [
            (k, (k + 1) % 3, 10.0),
            (3 + k, 3 + (k + 1) % 3, 10.0),
            (k, 3 + k, 8.0),
            (k, 3 + (k + 1) % 3, 5.0),
        ]:
            J[a, b] = J[b, a] = w

    # Pure gradient -> zero reciprocity asymmetry
    H_grad, _, _ = build_chiral_hamiltonian(J, coords_c3, np.linspace(0.0, 1.0, 6), mode="pure_gradient")
    P_grad = np.abs(expm(-1j * H_grad * 1.2)) ** 2
    assert float(np.max(np.abs(P_grad - P_grad.T))) <= 1e-13

    # Construction B pseudoscalar -> non-reciprocal & mirror reflection == transpose
    H_b, _, _ = build_chiral_hamiltonian(J, coords_c3, np.ones(6), mode="pseudoscalar_so3", normals=normals_c3)
    P_b = np.abs(expm(-1j * H_b * 1.2)) ** 2
    assert float(np.max(np.abs(P_b - P_b.T))) > 0.01
    M_mir = np.diag([1.0, 1.0, -1.0])
    H_mir, _, _ = build_chiral_hamiltonian(
        J, coords_c3 @ M_mir.T, np.ones(6), mode="pseudoscalar_so3", normals=-(normals_c3 @ M_mir.T)
    )
    P_mir = np.abs(expm(-1j * H_mir * 1.2)) ** 2
    assert float(np.max(np.abs(P_mir - P_b.T))) <= 1e-12

    # Sparse expm_multiply matches exact dense expm
    e0 = np.zeros((6, 2), dtype=np.complex128)
    e0[0, 0] = 1.0
    e0[3, 1] = 1.0
    cols_sp = chiral_ctqw_propagate_columns(H_b, e0, t_eval=1.2)
    cols_dn = expm(-1j * H_b * 1.2) @ e0
    assert float(np.max(np.abs(cols_sp - cols_dn))) <= 1e-12

    # End-to-end propagator at R1 and R3 for Construction A and B
    for tier in (ResolutionTier.R1, ResolutionTier.R3):
        st, gr, _ = build_synthetic_test_structure(n_residues=16, resolution_tier=tier)
        sys_t = build_h_aniso_protein(st, gr)
        for const in ("A", "B"):
            res = compute_q2_chiral_propagator(sys_t, st, construction=const, ortho_indices=[0, 1])
            assert np.allclose(res["C_q2"], res["C_q2"].T, atol=1e-14)
            assert np.all(np.isfinite(res["C_q2"]))


def test_q4_dirac_hodge_unit_rescaling_orientation_flip_and_calmon_bandpass() -> None:
    rng = np.random.default_rng(808)
    coords_ann = np.zeros((12, 3), dtype=np.float64)
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        coords_ann[k] = [4.0 * math.cos(a), 4.0 * math.sin(a), 0.0]
        coords_ann[6 + k] = [7.0 * math.cos(a + 0.25), 7.0 * math.sin(a + 0.25), 0.5 * ((-1) ** k)]
    eu_a, ev_a, ew_a = [], [], []
    for k in range(6):
        kn = (k + 1) % 6
        eu_a.extend([min(k, kn), min(6 + k, 6 + kn), k, k])
        ev_a.extend([max(k, kn), max(6 + k, 6 + kn), 6 + k, 6 + kn])
        ew_a.extend([5.0, 5.0, 5.0, 5.0])

    q4 = build_weighted_dirac_hodge_2complex(
        coords_ann, np.array(eu_a), np.array(ev_a), np.array(ew_a), max_edge_dist_A=10.0
    )
    assert q4["beta_1_harmonic_dim"] == 1
    assert q4["scalar_B1_B2_fro_norm"] <= 1e-14

    # Dirac D^2 off-block exactness
    D_sp = build_dirac_operator_2complex(q4["B1"], q4["B2"])
    D2 = (D_sp @ D_sp).toarray()
    n0, n1 = q4["n0_vertices"], q4["n1_edges"]
    assert float(np.linalg.norm(D2[:n0, n0 + n1 :], ord="fro")) <= 1e-13

    # Exact 418.4x unit rescaling invariance
    q4_scaled = build_weighted_dirac_hodge_2complex(
        coords_ann, np.array(eu_a), np.array(ev_a), 418.4 * np.array(ew_a), max_edge_dist_A=10.0
    )
    assert float(np.max(np.abs(q4["L1"].toarray() - q4_scaled["L1"].toarray()))) <= 1e-13
    assert float(np.max(np.abs(q4["C_q4"] - q4_scaled["C_q4"]))) <= 1e-13

    # Exact edge-orientation flip invariance of E_harm_vertex AND C_q4
    flips = rng.choice([-1.0, 1.0], size=q4["n1_edges"])
    q4_flip = build_weighted_dirac_hodge_2complex(
        coords_ann, np.array(eu_a), np.array(ev_a), np.array(ew_a), max_edge_dist_A=10.0, edge_orient_signs=flips
    )
    assert float(np.max(np.abs(q4["E_harm_vertex"] - q4_flip["E_harm_vertex"]))) <= 1e-12
    assert float(np.max(np.abs(q4["C_q4"] - q4_flip["C_q4"]))) <= 1e-12

    # Closed cryptic seam (beta_1 == 0) Calmon curl bandpass isolation
    coords_cl = np.vstack([coords_ann, np.array([[0.0, 0.0, 0.0]])])
    eu_c = eu_a + list(range(6))
    ev_c = ev_a + [12] * 6
    ew_c = ew_a + [0.5] * 6
    q4_cl = build_weighted_dirac_hodge_2complex(
        coords_cl, np.array(eu_c), np.array(ev_c), np.array(ew_c), max_edge_dist_A=10.0
    )
    assert q4_cl["beta_1_harmonic_dim"] == 0
    ev_up, u_up = eigh(q4_cl["L1_up"].toarray())
    seam_mask = np.array([e[1] == 12 for e in q4_cl["edges"]], dtype=bool)
    pos_idx = np.flatnonzero(ev_up > 1e-10)
    best_i = int(pos_idx[int(np.argmax([float(np.sum(u_up[seam_mask, idx] ** 2)) for idx in pos_idx]))])
    bp = apply_calmon_curl_bandpass(q4_cl["B2"], q4_cl["L1_up"], math.sqrt(float(ev_up[best_i])))
    s_edge = bp["s_out_edge"]
    grad_leak = float(np.linalg.norm(q4_cl["L1_down"].toarray() @ s_edge) / max(float(np.linalg.norm(s_edge)), 1e-15))
    assert grad_leak <= 1e-13
    assert float(np.mean(s_edge[seam_mask] ** 2)) / max(float(np.mean(s_edge[~seam_mask] ** 2)), 1e-15) > 1.5


def test_q4_dense_vs_cholesky_vs_splu_equivalence() -> None:
    # Build a 2-complex with both harmonic cavity loops (beta_1 > 0) and triangular faces (curl modes)
    coords = np.zeros((18, 3), dtype=np.float64)
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        coords[k] = [4.0 * math.cos(a), 4.0 * math.sin(a), 0.0]
        coords[6 + k] = [7.0 * math.cos(a + 0.25), 7.0 * math.sin(a + 0.25), 0.4 * ((-1) ** k)]
        coords[12 + k] = [10.0 * math.cos(a + 0.5), 10.0 * math.sin(a + 0.5), -0.4 * ((-1) ** k)]
    eu, ev, ew = [], [], []
    for k in range(6):
        kn = (k + 1) % 6
        for u, v, w in [
            (k, kn, 5.0),
            (6 + k, 6 + kn, 4.0),
            (12 + k, 12 + kn, 3.0),
            (k, 6 + k, 4.5),
            (k, 6 + kn, 3.5),
            (6 + k, 12 + k, 2.5),
        ]:
            a, b = (u, v) if u < v else (v, u)
            eu.append(a)
            ev.append(b)
            ew.append(w)
    eu_a, ev_a, ew_a = np.array(eu), np.array(ev), np.array(ew)

    q_dense = build_weighted_dirac_hodge_2complex(coords, eu_a, ev_a, ew_a, max_edge_dist_A=12.0, dense_max_n1=1000)
    q_chol = build_weighted_dirac_hodge_2complex(
        coords, eu_a, ev_a, ew_a, max_edge_dist_A=12.0, dense_max_n1=1, cholesky_max_n1=1000
    )
    q_splu = build_weighted_dirac_hodge_2complex(
        coords, eu_a, ev_a, ew_a, max_edge_dist_A=12.0, dense_max_n1=1, cholesky_max_n1=1
    )

    assert q_dense["beta_1_harmonic_dim"] == q_chol["beta_1_harmonic_dim"] == q_splu["beta_1_harmonic_dim"]
    assert q_dense["beta_1_harmonic_dim"] >= 1
    assert float(np.max(np.abs(q_chol["C_q4"] - q_splu["C_q4"]))) <= 1e-12
    assert float(np.max(np.abs(q_dense["C_q4"] - q_splu["C_q4"]))) <= 1e-11
    assert float(np.max(np.abs(q_chol["vertex_score"] - q_splu["vertex_score"]))) <= 1e-7
    assert float(np.max(np.abs(q_dense["vertex_score"] - q_splu["vertex_score"]))) <= 1e-4
    assert float(np.corrcoef(q_dense["vertex_score"], q_splu["vertex_score"])[0, 1]) >= 0.999999


def test_vossel_and_q1_dense_vs_sparse_continuity() -> None:
    from scipy.stats import spearmanr

    from .test_solver import _build_globular_structure

    st, gr, _ = _build_globular_structure(48)
    sys_o = build_h_aniso_protein(st, gr)
    dec_d = decompose_elastic_modes(sys_o, st.ca_coords, dense_max_n=100)
    dec_s = decompose_elastic_modes(sys_o, st.ca_coords, dense_max_n=10, sparse_k_modes=80)
    iu, ju = np.triu_indices(48, k=1)

    v_d = compute_vossel_lever_propagator(sys_o, st.ca_coords, decomp=dec_d)
    v_s = compute_vossel_lever_propagator(sys_o, st.ca_coords, decomp=dec_s)
    vos_rel = float(np.linalg.norm(v_s["C_vossel"] - v_d["C_vossel"]) / max(np.linalg.norm(v_d["C_vossel"]), 1e-12))
    assert vos_rel <= 1e-6
    assert float(spearmanr(v_d["C_vossel"][iu, ju], v_s["C_vossel"][iu, ju]).statistic) >= 0.999999

    q_d = compute_q1_roqam_propagator(sys_o, st, decomp=dec_d)
    q_s = compute_q1_roqam_propagator(sys_o, st, decomp=dec_s)
    q1_rel = float(np.linalg.norm(q_s["C_q1"] - q_d["C_q1"]) / max(np.linalg.norm(q_d["C_q1"]), 1e-12))
    assert q1_rel <= 0.05
    assert float(spearmanr(q_d["C_q1"][iu, ju], q_s["C_q1"][iu, ju]).statistic) >= 0.99


def test_q4_dangling_tree_vertices_zeroed_and_se3_invariant() -> None:
    # 12-vertex harmonic annulus + 4-vertex dangling 1D tree tail (vertices 12..15)
    coords = np.zeros((16, 3), dtype=np.float64)
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        coords[k] = [4.0 * math.cos(a), 4.0 * math.sin(a), 0.0]
        coords[6 + k] = [7.0 * math.cos(a + 0.25), 7.0 * math.sin(a + 0.25), 0.4 * ((-1) ** k)]
    coords[12] = [11.0, 0.0, 0.0]
    coords[13] = [14.8, 0.0, 0.0]
    coords[14] = [18.6, 0.0, 0.0]
    coords[15] = [22.4, 0.0, 0.0]

    eu, ev, ew = [], [], []
    for k in range(6):
        kn = (k + 1) % 6
        for u, v, w in [(k, kn, 5.0), (6 + k, 6 + kn, 4.0), (k, 6 + k, 4.5), (k, 6 + kn, 3.5)]:
            a, b = (u, v) if u < v else (v, u)
            eu.append(a)
            ev.append(b)
            ew.append(w)
    # Attach dangling tree tail 6 -> 12 -> 13 -> 14 -> 15
    for u, v in [(6, 12), (12, 13), (13, 14), (14, 15)]:
        eu.append(u)
        ev.append(v)
        ew.append(3.0)
    eu_a, ev_a, ew_a = np.array(eu), np.array(ev), np.array(ew)

    for kwargs in (
        {"dense_max_n1": 1000},
        {"dense_max_n1": 1, "cholesky_max_n1": 1000},
        {"dense_max_n1": 1, "cholesky_max_n1": 1},
    ):
        q4 = build_weighted_dirac_hodge_2complex(coords, eu_a, ev_a, ew_a, max_edge_dist_A=10.0, **kwargs)
        assert np.all(q4["E_harm_vertex"][12:] == 0.0)
        assert np.all(q4["E_curl_vertex"][12:] == 0.0)
        assert np.all(q4["vertex_score"][12:] == 0.0)
        assert np.all(q4["C_q4"][12:, :] == 0.0)
        assert np.all(q4["C_q4"][:, 12:] == 0.0)

    # Check permutation + SE(3) invariance on dangling complex
    rng = np.random.default_rng(1212)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    perm = rng.permutation(16)
    inv_perm = np.argsort(perm)
    coords_t = (coords @ q_mat.T + np.array([5.0, -9.0, 2.0]))[perm]
    q4_base = build_weighted_dirac_hodge_2complex(coords, eu_a, ev_a, ew_a, max_edge_dist_A=10.0)
    q4_perm = build_weighted_dirac_hodge_2complex(coords_t, inv_perm[eu_a], inv_perm[ev_a], ew_a, max_edge_dist_A=10.0)
    assert float(np.max(np.abs(q4_base["vertex_score"] - q4_perm["vertex_score"][inv_perm]))) <= 1e-12
    assert float(np.max(np.abs(q4_base["C_q4"] - q4_perm["C_q4"][np.ix_(inv_perm, inv_perm)]))) <= 1e-12
