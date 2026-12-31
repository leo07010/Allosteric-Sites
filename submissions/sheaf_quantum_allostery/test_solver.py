"""Contract, SE(3) x S_N invariance, R1-R3 parity, and scalability tests for all 19 Track I solvers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evalpipe.contract import AllostericSolver
from evalpipe.models import ResolutionTier
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
    build_synthetic_test_structure,
)

from .solver import (
    ALL_TRACK1_SOLVER_CLASSES,
    CavityEnclosureOnlySolver,
    HingeGlobalOnlySolver,
    HingeLogdetOnlySolver,
    LocalHingeBlindSolver,
    LocalSheafCavitySolver,
    PSLCavityOnlySolver,
    PSLHingeBlindSolver,
    Q1RoqamBlindSolver,
    Q1RoqamDynOnlyBlindSolver,
    Q1RoqamSeededSolver,
    Q2ChiralConstADynOnlyBlindSolver,
    Q2ChiralDynOnlyBlindSolver,
    Q2ChiralQiiBlindSolver,
    Q2ChiralQiiSeededSolver,
    Q4DiracDynOnlyBlindSolver,
    Q4DiracHodgeBlindSolver,
    VosselDynOnlyBlindSolver,
    VosselLeverBlindSolver,
    VosselLeverSeededSolver,
    compute_local_cavity_and_hinge_bundle,
)

_SOLVER_FILE = (Path(__file__).resolve().parent / "solver.py").as_posix()

_LOCAL_ONLY_CLASSES = {
    PSLCavityOnlySolver,
    CavityEnclosureOnlySolver,
    LocalSheafCavitySolver,
    HingeGlobalOnlySolver,
    HingeLogdetOnlySolver,
    PSLHingeBlindSolver,
    LocalHingeBlindSolver,
}


@pytest.mark.parametrize("solver_cls", ALL_TRACK1_SOLVER_CLASSES, ids=lambda c: c.__name__)
def test_track1_solver_loadable_and_contract(solver_cls: type) -> None:
    spec = f"{_SOLVER_FILE}:{solver_cls.__name__}"
    solver, _ = load_solver(spec)
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_external_ml is False

    expects_cmat = solver_cls not in _LOCAL_ONLY_CLASSES
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=expects_cmat,
        n_residues=14,
    )
    if not expects_cmat:
        st, gr, ortho = build_synthetic_test_structure(n_residues=14)
        out = solver.solve(st, gr, ortho, seed=42)
        assert out.connectivity_matrix is None


@pytest.mark.parametrize("solver_cls", ALL_TRACK1_SOLVER_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("tier", [ResolutionTier.R1, ResolutionTier.R3])
def test_track1_solver_se3_and_permutation_invariance(solver_cls: type, tier: ResolutionTier) -> None:
    solver = solver_cls()
    expects_cmat = solver_cls not in _LOCAL_ONLY_CLASSES
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        resolution_tier=tier,
        b_factor_valid=(tier == ResolutionTier.R1),
        n_residues=14,
        atol=1e-6,
        require_connectivity_matrix=expects_cmat,
    )
    assert score_drift <= 1e-6
    if expects_cmat:
        assert cmat_drift is not None and cmat_drift <= 1e-6
    else:
        assert cmat_drift is None


def test_psl_cavity_exact_r1_r2_parity_and_r3_native_ca() -> None:
    s1, g1, o1 = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R1)
    s2, g2, o2 = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R2, b_factor_valid=False)
    s3, g3, o3 = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R3, b_factor_valid=False)
    for cls in (PSLCavityOnlySolver, CavityEnclosureOnlySolver, LocalSheafCavitySolver):
        solver = cls()
        out1 = np.asarray(solver.solve(s1, g1, o1).residue_scores, dtype=np.float64)
        out2 = np.asarray(solver.solve(s2, g2, o2).residue_scores, dtype=np.float64)
        out3 = np.asarray(solver.solve(s3, g3, o3).residue_scores, dtype=np.float64)
        assert float(np.max(np.abs(out1 - out2))) == 0.0
        assert np.all(np.isfinite(out3))

    bundle = compute_local_cavity_and_hinge_bundle(s1, g1)
    assert set(bundle.keys()) >= {"local_sheaf_cav", "z_local_unit", "hinge_band", "b_iso", "surf_mask", "system"}
    assert np.all(np.isfinite(bundle["local_sheaf_cav"]))
    assert np.all(np.isfinite(bundle["hinge_band"]))


def test_expected_solver_names_and_taxonomy_metadata() -> None:
    expected = {
        PSLCavityOnlySolver: ("sqa_psl_cavity", "classical", None, "classical_cpu_gpu"),
        CavityEnclosureOnlySolver: ("sqa_cav_enclosure", "classical", None, "classical_cpu_gpu"),
        HingeGlobalOnlySolver: ("sqa_hinge_global", "classical", None, "classical_cpu_gpu"),
        HingeLogdetOnlySolver: ("sqa_hinge_logdet", "classical", None, "classical_cpu_gpu"),
        VosselDynOnlyBlindSolver: ("sqa_vossel_dyn_only", "classical", None, "classical_cpu_gpu"),
        Q1RoqamDynOnlyBlindSolver: ("sqa_q1_dyn_only", "quantum", None, "5B_Early_FTQC"),
        Q2ChiralDynOnlyBlindSolver: ("sqa_q2_dyn_only", "quantum", None, "5B_Early_FTQC"),
        Q2ChiralConstADynOnlyBlindSolver: ("sqa_q2a_dyn_only", "quantum", None, "5B_Early_FTQC"),
        Q4DiracDynOnlyBlindSolver: ("sqa_q4_dyn_only", "quantum", None, "5B_Early_FTQC"),
        LocalSheafCavitySolver: ("sqa_local_sheaf_cav", "hybrid", "H-CC", "classical_cpu_gpu"),
        PSLHingeBlindSolver: ("sqa_psl_hinge_blind", "hybrid", "H-CC", "classical_cpu_gpu"),
        LocalHingeBlindSolver: ("sqa_local_hinge_blind", "hybrid", "H-CC", "classical_cpu_gpu"),
        VosselLeverBlindSolver: ("sqa_vossel_blind", "hybrid", "H-CC", "classical_cpu_gpu"),
        VosselLeverSeededSolver: ("sqa_vossel_seeded", "hybrid", "H-CC", "classical_cpu_gpu"),
        Q1RoqamBlindSolver: ("sqa_q1_roqam_blind", "hybrid", "H-CQ", "5B_Early_FTQC"),
        Q1RoqamSeededSolver: ("sqa_q1_roqam_seeded", "hybrid", "H-CQ", "5B_Early_FTQC"),
        Q2ChiralQiiBlindSolver: ("sqa_q2_chiral_blind", "hybrid", "H-CQ", "5B_Early_FTQC"),
        Q2ChiralQiiSeededSolver: ("sqa_q2_chiral_seeded", "hybrid", "H-CQ", "5B_Early_FTQC"),
        Q4DiracHodgeBlindSolver: ("sqa_q4_dirac_blind", "hybrid", "H-CQ", "5B_Early_FTQC"),
    }
    assert set(expected.keys()) == set(ALL_TRACK1_SOLVER_CLASSES)
    for cls, (name, tg, sub, tier) in expected.items():
        meta = cls().metadata
        assert meta.solver_name == name
        assert meta.taxonomy_group == tg
        assert meta.hybrid_subtype == sub
        assert meta.hardware_tier == tier
        if tier == "5B_Early_FTQC":
            assert meta.quantum_execution_mode == "subspace_reference_sim"
            assert meta.hardware_provenance is not None
            assert meta.hardware_provenance["opaque_multi_qubit_unitary"] is False
            assert (
                meta.hardware_provenance["data_loading_2q_gates"] + meta.hardware_provenance["evolution_2q_gates"]
                == meta.hardware_provenance["n_2q_gates"]
            )


def _build_globular_structure(n_residues: int) -> tuple:
    """Build a compact 3D globular synthetic protein (density ~70 A^3/residue) for large-N tests."""
    import math

    from evalpipe.hygiene import CleanedStructure, GraphBundle
    from evalpipe.models import ResidueInfo

    r_glob = (3.0 * 70.0 * n_residues / (4.0 * math.pi)) ** (1.0 / 3.0)
    idx = np.arange(n_residues, dtype=np.float64) + 0.5
    rad = r_glob * (idx / n_residues) ** (1.0 / 3.0)
    phi = np.arccos(1.0 - 2.0 * ((idx * 0.61803398875) % 1.0))
    theta = 2.0 * math.pi * idx * 0.7548776662
    ca = np.column_stack([rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)])
    cb = ca + np.array([0.0, 1.2, 0.0], dtype=np.float64)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    nbrs = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int32)
    rsasa = np.clip(1.0 - nbrs / max(float(np.max(nbrs)), 1.0), 0.0, 1.0)
    aa_cycle = ["ALA", "LEU", "PHE", "VAL", "GLY", "ASP", "LYS", "TRP", "SER", "ILE"]
    residues = []
    k2i = {}
    heavy = []
    for i in range(n_residues):
        key = f"A:{i + 1}"
        k2i[key] = i
        heavy.append([("CA", "C", ca[i].copy()), ("CB", "C", cb[i].copy())])
        residues.append(
            ResidueInfo(
                key=key,
                chain="A",
                auth_seq_id=i + 1,
                comp=aa_cycle[i % len(aa_cycle)],
                ca_xyz=tuple(ca[i].tolist()),
                cb_or_centroid_xyz=tuple(cb[i].tolist()),
                ca_b=20.0,
                z_b=0.0,
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(nbrs[i]),
            )
        )
    st = CleanedStructure(
        pdb_id=f"GLOB_{n_residues}",
        cif_path="<mem>",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Globular synthetic protein",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=cb,
        rsasa_array=rsasa,
        ca_neighbors_10a_array=nbrs,
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=k2i,
        heavy_atoms_by_idx=heavy,
    )
    bb = np.zeros((n_residues, n_residues), dtype=bool)
    for i in range(n_residues - 1):
        if dmat[i, i + 1] <= 4.5:
            bb[i, i + 1] = bb[i + 1, i] = True
    nc = (dmat > 0.0) & (dmat <= 8.0) & (~bb)
    w = np.where(bb, 2.0, np.where(nc, 1.0, 0.0))
    gr = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=n_residues,
        beta=0.5,
        backbone_mask=bb,
        noncovalent_mask=nc,
        eps_matrix=-w,
        weight_matrix=w,
        heavy_atom_edge_count=int(np.sum(np.triu(nc, k=1))),
        edge_class_counts={"backbone": int(np.sum(np.triu(bb, k=1)))},
    )
    return st, gr, ["A:1", "A:2", "A:3"]


def test_large_n_sparse_path_se3_invariance() -> None:
    """Verify sparse shift-invert path (N > 320) stays SE(3) x S_N invariant <= 1e-6 on globular 3D fold."""
    from evalpipe.invariance import align_solver_output, make_se3_permuted_bundle

    st, gr, ortho = _build_globular_structure(340)
    st_t, gr_t, _, inv_perm = make_se3_permuted_bundle(st, gr, seed=42, rot_idx=0)
    for cls in (VosselLeverBlindSolver, Q1RoqamBlindSolver, Q2ChiralQiiBlindSolver, Q4DiracHodgeBlindSolver):
        solver = cls()
        out0 = solver.solve(st, gr, ortho, seed=42)
        out1 = solver.solve(st_t, gr_t, ortho, seed=42)
        sc0, cm0 = align_solver_output(st, out0)
        sc1, cm1 = align_solver_output(st_t, out1)
        assert float(np.max(np.abs(sc1[inv_perm] - sc0))) <= 1e-6
        assert cm0 is not None and cm1 is not None
        assert float(np.max(np.abs(cm1[np.ix_(inv_perm, inv_perm)] - cm0))) <= 1e-6
        assert float(np.std(sc0)) > 0.1


def test_c2_homodimer_se3_invariance_and_chain_equivariance_seeded() -> None:
    """Exact C2 homodimer regression test covering buried inactive residues across all 3 seeded solvers."""
    import math

    from evalpipe.hygiene import CleanedStructure, GraphBundle
    from evalpipe.invariance import align_solver_output, make_se3_permuted_bundle
    from evalpipe.models import ResidueInfo

    n_sub = 30
    idx = np.arange(n_sub, dtype=np.float64) + 0.5
    rad = 9.0 * (idx / n_sub) ** (1.0 / 3.0)
    phi = np.arccos(1.0 - 2.0 * ((idx * 0.61803398875) % 1.0))
    theta = 2.0 * math.pi * idx * 0.7548776662
    sub_a = np.column_stack(
        [-9.5 + rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)]
    )
    sub_b = np.column_stack([-sub_a[:, 0], -sub_a[:, 1], sub_a[:, 2]])
    ca = np.vstack([sub_a, sub_b])
    # C2-covariant C-beta offset along radial direction from chain center
    cb_a = sub_a + np.array([0.0, 0.0, 1.2])
    cb_b = sub_b + np.array([0.0, 0.0, 1.2])
    cb = np.vstack([cb_a, cb_b])
    n_tot = 2 * n_sub
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    nbrs = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int32)
    rsasa = np.clip(1.0 - nbrs / max(float(np.max(nbrs)), 1.0), 0.0, 1.0)
    aa_sub = ["ALA", "LEU", "PHE", "VAL", "GLY", "ASP"] * 5

    residues = []
    k2i = {}
    heavy = []
    for ci, ch in enumerate(("A", "B")):
        for i in range(n_sub):
            g = ci * n_sub + i
            key = f"{ch}:{i + 1}"
            k2i[key] = g
            heavy.append([("CA", "C", ca[g].copy()), ("CB", "C", cb[g].copy())])
            residues.append(
                ResidueInfo(
                    key=key,
                    chain=ch,
                    auth_seq_id=i + 1,
                    comp=aa_sub[i],
                    ca_xyz=tuple(ca[g].tolist()),
                    cb_or_centroid_xyz=tuple(cb[g].tolist()),
                    ca_b=20.0,
                    z_b=0.0,
                    rsasa=float(rsasa[g]),
                    ca_neighbors_10a=int(nbrs[g]),
                )
            )

    st = CleanedStructure(
        pdb_id="C2_HOMODIMER",
        cif_path="<mem>",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Exact C2 homodimer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=cb,
        rsasa_array=rsasa,
        ca_neighbors_10a_array=nbrs,
        z_b_array=np.zeros(n_tot, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=k2i,
        heavy_atoms_by_idx=heavy,
    )
    bb = np.zeros((n_tot, n_tot), dtype=bool)
    for ci in (0, 1):
        base = ci * n_sub
        for i in range(n_sub - 1):
            if dmat[base + i, base + i + 1] <= 4.5:
                bb[base + i, base + i + 1] = bb[base + i + 1, base + i] = True
    nc = (dmat > 0.0) & (dmat <= 8.0) & (~bb)
    w = np.where(bb, 2.0, np.where(nc, 1.0, 0.0))
    gr = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=n_tot,
        beta=0.5,
        backbone_mask=bb,
        noncovalent_mask=nc,
        eps_matrix=-w,
        weight_matrix=w,
        heavy_atom_edge_count=int(np.sum(np.triu(nc, k=1))),
        edge_class_counts={"backbone": int(np.sum(np.triu(bb, k=1)))},
    )

    ortho_a = ["A:1", "A:2", "A:3"]
    ortho_ab = ["A:1", "A:2", "A:3", "B:1", "B:2", "B:3"]
    st_t, gr_t, _, inv_perm = make_se3_permuted_bundle(st, gr, seed=19, rot_idx=1)

    for cls in (VosselLeverSeededSolver, Q1RoqamSeededSolver, Q2ChiralQiiSeededSolver):
        solver = cls()
        out_a = solver.solve(st, gr, ortho_a, seed=42)
        out_ab = solver.solve(st, gr, ortho_ab, seed=42)
        out_t = solver.solve(st_t, gr_t, ortho_a, seed=42)
        sc_a, cm_a = align_solver_output(st, out_a)
        sc_ab, _ = align_solver_output(st, out_ab)
        sc_t, cm_t = align_solver_output(st_t, out_t)

        assert float(np.max(np.abs(sc_a - sc_ab))) <= 1e-6
        assert float(np.max(np.abs(sc_a[:n_sub] - sc_a[n_sub:]))) <= 1e-6
        assert float(np.max(np.abs(sc_t[inv_perm] - sc_a))) <= 1e-6
        assert cm_a is not None and cm_t is not None
        assert float(np.max(np.abs(cm_t[np.ix_(inv_perm, inv_perm)] - cm_a))) <= 1e-6


def test_c4_homotetramer_se3_invariance_vossel_and_q4() -> None:
    """Exact 4-fold C_4 homo-tetramer regression test verifying <= 1e-8 SE(3) x S_N drift."""
    import math

    from evalpipe.hygiene import CleanedStructure, GraphBundle
    from evalpipe.invariance import align_solver_output, make_se3_permuted_bundle
    from evalpipe.models import ResidueInfo

    n_sub = 24
    idx = np.arange(n_sub, dtype=np.float64) + 0.5
    rad = 8.0 * (idx / n_sub) ** (1.0 / 3.0)
    phi = np.arccos(1.0 - 2.0 * ((idx * 0.61803398875) % 1.0))
    theta = 2.0 * math.pi * idx * 0.7548776662
    sub_a = np.column_stack(
        [10.0 + rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)]
    )
    # Add 2 dangling tail residues per subunit to also exercise Q4 dangling-tree stability
    sub_a[-2] = [22.0, 0.0, 0.0]
    sub_a[-1] = [25.8, 0.0, 0.0]
    cb_offset = np.array([0.0, 0.0, 1.2], dtype=np.float64)

    ca_blocks = []
    cb_blocks = []
    for k in range(4):
        ang = 0.5 * math.pi * k
        c, s = math.cos(ang), math.sin(ang)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        sub_k = sub_a @ rot_z.T
        ca_blocks.append(sub_k)
        cb_blocks.append(sub_k + cb_offset)

    ca = np.vstack(ca_blocks)
    cb = np.vstack(cb_blocks)
    n_tot = 4 * n_sub
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    nbrs = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int32)
    rsasa = np.clip(1.0 - nbrs / max(float(np.max(nbrs)), 1.0), 0.0, 1.0)
    aa_sub = ["ALA", "LEU", "PHE", "VAL", "GLY", "ASP"] * 4

    residues = []
    k2i = {}
    heavy = []
    for ci, ch in enumerate(("A", "B", "C", "D")):
        for i in range(n_sub):
            g = ci * n_sub + i
            key = f"{ch}:{i + 1}"
            k2i[key] = g
            heavy.append([("CA", "C", ca[g].copy()), ("CB", "C", cb[g].copy())])
            residues.append(
                ResidueInfo(
                    key=key,
                    chain=ch,
                    auth_seq_id=i + 1,
                    comp=aa_sub[i],
                    ca_xyz=tuple(ca[g].tolist()),
                    cb_or_centroid_xyz=tuple(cb[g].tolist()),
                    ca_b=20.0,
                    z_b=0.0,
                    rsasa=float(rsasa[g]),
                    ca_neighbors_10a=int(nbrs[g]),
                )
            )

    st = CleanedStructure(
        pdb_id="C4_TETRAMER",
        cif_path="<mem>",
        chains=["A", "B", "C", "D"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Exact C4 homotetramer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=cb,
        rsasa_array=rsasa,
        ca_neighbors_10a_array=nbrs,
        z_b_array=np.zeros(n_tot, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=k2i,
        heavy_atoms_by_idx=heavy,
    )
    bb = np.zeros((n_tot, n_tot), dtype=bool)
    for ci in range(4):
        base = ci * n_sub
        for i in range(n_sub - 1):
            if dmat[base + i, base + i + 1] <= 4.5:
                bb[base + i, base + i + 1] = bb[base + i + 1, base + i] = True
    nc = (dmat > 0.0) & (dmat <= 8.0) & (~bb)
    w = np.where(bb, 2.0, np.where(nc, 1.0, 0.0))
    gr = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=n_tot,
        beta=0.5,
        backbone_mask=bb,
        noncovalent_mask=nc,
        eps_matrix=-w,
        weight_matrix=w,
        heavy_atom_edge_count=int(np.sum(np.triu(nc, k=1))),
        edge_class_counts={"backbone": int(np.sum(np.triu(bb, k=1)))},
    )

    st_t, gr_t, _, inv_perm = make_se3_permuted_bundle(st, gr, seed=77, rot_idx=2)
    for cls in (VosselDynOnlyBlindSolver, VosselLeverBlindSolver, Q4DiracDynOnlyBlindSolver, Q4DiracHodgeBlindSolver):
        solver = cls()
        out0 = solver.solve(st, gr, [], seed=42)
        out1 = solver.solve(st_t, gr_t, [], seed=42)
        sc0, cm0 = align_solver_output(st, out0)
        sc1, cm1 = align_solver_output(st_t, out1)
        assert float(np.max(np.abs(sc1[inv_perm] - sc0))) <= 1e-8
        assert cm0 is not None and cm1 is not None
        assert float(np.max(np.abs(cm1[np.ix_(inv_perm, inv_perm)] - cm0))) <= 1e-8
        for k in range(1, 4):
            assert float(np.max(np.abs(sc0[:n_sub] - sc0[k * n_sub : (k + 1) * n_sub]))) <= 1e-8
