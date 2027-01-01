"""Unit tests for watertight Delaunay cavity extraction (`pocket_cavity.py`)."""

from __future__ import annotations

import dataclasses

import numpy as np

from evalpipe.models import ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .pocket_cavity import (
    CavityEntity,
    extract_watertight_cavities,
    normalize_aa3,
    project_cavity_scores_sqrt_share,
)


class _ForbiddenHeavyAtomList(list):
    def __getitem__(self, index: object) -> object:
        raise AssertionError("Tier R3 cavity extraction must never read heavy_atoms_by_idx.")

    def __iter__(self) -> object:
        raise AssertionError("Tier R3 cavity extraction must never iterate over heavy_atoms_by_idx.")


def test_normalize_aa3_standard_and_modified() -> None:
    assert normalize_aa3("ala") == "ALA"
    assert normalize_aa3("MSE") == "MET"
    assert normalize_aa3("PTR") == "TYR"
    assert normalize_aa3("SEP") == "SER"
    assert normalize_aa3("TPO") == "THR"


def test_extract_watertight_cavities_r3_pure_and_projection() -> None:
    struct_r3, _, _ = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R3)
    poisoned = dataclasses.replace(
        struct_r3,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(struct_r3.heavy_atoms_by_idx),
        cb_coords=struct_r3.cb_coords + 500.0,
    )
    cavs = extract_watertight_cavities(poisoned)
    assert isinstance(cavs, list)

    dummy = CavityEntity(
        lining=(1, 3),
        res_vol={1: 12.0, 3: 4.0},
        n_spheres=2,
        vol_A3=16.0,
        bar_chi=0.5,
        a_geom=0.25,
        a_bal=0.4,
    )
    proj = project_cavity_scores_sqrt_share([dummy], np.array([2.0]), 20)
    assert proj.shape == (20,)
    assert np.isclose(proj[1], 2.0 * np.sqrt(12.0 / 16.0))
    assert np.isclose(proj[3], 2.0 * np.sqrt(4.0 / 16.0))
    assert proj[0] == 0.0


def test_extract_watertight_cavities_coplanar_qz_safe() -> None:
    """Nearly coplanar 3D coordinates trigger Qhull Qz infinity vertices and must not raise IndexError."""
    n = 48
    struct_r3, _, _ = build_synthetic_test_structure(n_residues=n, resolution_tier=ResolutionTier.R3)
    rng = np.random.default_rng(19)
    xs = np.linspace(0.0, 12.0, n)
    ys = 2.0 * np.sin(np.linspace(0.0, 4.0, n))
    zs = rng.uniform(-1e-13, 1e-13, size=n)
    coplanar_ca = np.stack([xs, ys, zs], axis=1)
    dmat = np.linalg.norm(coplanar_ca[:, None, :] - coplanar_ca[None, :, :], axis=-1)
    coplanar = dataclasses.replace(
        struct_r3,
        ca_coords=coplanar_ca,
        cb_coords=coplanar_ca.copy(),
        ca_dmat=dmat,
    )
    cavs = extract_watertight_cavities(coplanar)
    assert isinstance(cavs, list)
