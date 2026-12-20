from __future__ import annotations

import numpy as np

from wht_hto.optimization import (
    apply_am_overhang_filter_3d,
    apply_extrusion_3d,
    apply_single_draw_3d,
    apply_symmetry_3d,
)
from wht_hto.verification import check_and_clean_connectivity


def test_symmetry_and_extrusion_filters() -> None:
    rng = np.random.default_rng(1)
    rho = rng.random((10, 6, 6))
    sym = apply_symmetry_3d(rho, mode="2-pln-yz")
    assert np.allclose(sym, sym[:, ::-1, :])
    assert np.allclose(sym, sym[:, :, ::-1])

    ext = apply_extrusion_3d(rho, axis=2)
    assert np.allclose(ext[:, :, 0], ext[:, :, -1])


def test_single_draw_monotonicity_zero_undercut() -> None:
    rng = np.random.default_rng(2)
    rho = rng.random((8, 6, 6))
    drawn = apply_single_draw_3d(rho, axis=2)
    assert np.all(np.diff(drawn, axis=2) <= 1e-12)


def test_am_overhang_filter_removes_unsupported_roof() -> None:
    rho = np.zeros((8, 8, 6), dtype=np.float64)
    rho[2:6, 2:6, 4] = 1.0  # Floating unsupported roof at layer z=4
    filtered = apply_am_overhang_filter_3d(rho, build_axis=2)
    assert float(np.max(filtered[:, :, 4])) < 0.05


def test_connectivity_gate_removes_floating_island() -> None:
    rho = np.full((10, 4, 4), 1e-3)
    rho[0:4, :, :] = 1.0   # Connected to hub A
    rho[8, 1:3, 1:3] = 1.0 # Floating island
    hub_a = np.zeros_like(rho, dtype=bool); hub_a[0, :, :] = True
    hub_b = np.zeros_like(rho, dtype=bool); hub_b[-1, :, :] = True
    rep = check_and_clean_connectivity(rho, hub_a_mask=hub_a, hub_b_mask=hub_b)
    assert rep.n_components == 2
    assert rep.n_floating_voxels_removed == 4
    assert rep.hubs_connected is False
    assert float(np.max(rep.cleaned_rho[8, 1:3, 1:3])) < 0.01
