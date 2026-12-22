"""Comprehensive unit tests for extended OptiStruct-grade manufacturing constraints (F-08)."""
from __future__ import annotations

import numpy as np
import pytest

from wht_hto.optimization.manufacturing_filters import (
    apply_mindim_filter_3d,
    apply_radial_draw_3d,
    apply_single_draw_3d,
    apply_split_draw_3d,
    apply_symmetry_3d,
    apply_symmetry_adjoint_3d,
    compute_maxdim_penalty_with_grad,
    mindim_opening_forward_and_vjp,
)


def _assert_radial_monotonic(
    original: np.ndarray,
    filtered: np.ndarray,
    axis: int,
    center: tuple[float, float] | None = None,
) -> float:
    """Verify max(shell[s+1]) <= min(shell[s]) across all slices and return max violation."""
    moved_orig = np.moveaxis(original, axis, 0)
    moved_filt = np.moveaxis(filtered, axis, 0)
    n0, n1, n2 = moved_filt.shape
    c0, c1 = ((n1 - 1) / 2.0, (n2 - 1) / 2.0) if center is None else center

    ii, jj = np.indices((n1, n2), dtype=np.float64)
    radii = np.round(np.hypot(ii - c0, jj - c1), 6)
    unique_radii = np.unique(radii)

    assert np.all(moved_filt <= moved_orig + 1e-15)
    max_violation = 0.0
    for k in range(n0):
        slice_vals = moved_filt[k]
        prev_min = np.inf
        for r in unique_radii:
            shell = slice_vals[radii == r]
            shell_max = float(np.max(shell))
            shell_min = float(np.min(shell))
            if np.isfinite(prev_min):
                max_violation = max(max_violation, shell_max - prev_min)
            prev_min = min(prev_min, shell_min)
    assert max_violation <= 1e-15
    return max_violation


def test_symmetry_planar_modes_exact() -> None:
    """Verify 1-, 2-, and 3-plane reflection symmetries achieve machine precision (< 1e-15)."""
    rng = np.random.default_rng(101)
    rho = rng.random((7, 6, 8), dtype=np.float64)
    orig_copy = rho.copy()

    none_out = apply_symmetry_3d(rho, mode="none")
    assert none_out.dtype == np.float64
    assert np.array_equal(none_out, rho)
    assert none_out is not rho

    mode_axes = {
        "1-pln-x": (0,),
        "1-pln-y": (1,),
        "1-pln-z": (2,),
        "2-pln-xy": (0, 1),
        "2-pln-xz": (0, 2),
        "2-pln-yz": (1, 2),
        "3-pln-xyz": (0, 1, 2),
    }
    for mode, axes in mode_axes.items():
        sym = apply_symmetry_3d(rho, mode=mode)
        assert sym.dtype == np.float64
        for ax in axes:
            err = float(np.max(np.abs(sym - np.flip(sym, axis=ax))))
            assert err < 1e-15, f"mode={mode}, axis={ax}, err={err}"

    assert np.array_equal(rho, orig_copy)


def test_cyclic_general_order_and_rect_adjoint_matches_fd() -> None:
    """Verify cyclic symmetry VJP (transpose) matches directional FD for non-4fold/rectangular grids."""
    rng = np.random.default_rng(41)
    for order, shape, axis in (
        (2, (5, 6, 4), 2),
        (3, (6, 6, 4), 2),
        (4, (5, 6, 4), 2),
        (3, (5, 4, 4), 0),
    ):
        rho = rng.uniform(0.1, 0.9, shape)
        w = rng.standard_normal(shape)
        direction = rng.standard_normal(shape)
        adj = apply_symmetry_adjoint_3d(w, mode="cyclic", cyclic_order=order, cyclic_axis=axis)
        eps = 1e-6
        p = apply_symmetry_3d(rho + eps * direction, mode="cyclic", cyclic_order=order, cyclic_axis=axis)
        m = apply_symmetry_3d(rho - eps * direction, mode="cyclic", cyclic_order=order, cyclic_axis=axis)
        fd = float(np.sum(w * (p - m) / (2.0 * eps)))
        an = float(np.sum(adj * direction))
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-6


def test_mindim_morphological_opening_geometry_and_fd_vjp() -> None:
    """Verify MINDIM opening removes thin members, preserves thick blocks, and matches FD VJP."""
    thin = np.zeros((9, 5, 5), dtype=np.float64)
    thin[4, :, :] = 1.0
    thin[:, 2, 2] = 1.0
    opened_thin = apply_mindim_filter_3d(thin, 1, 1, 1)
    assert int(np.sum(opened_thin > 0.5)) == 0
    assert int(np.sum(opened_thin > 0.5)) < int(np.sum(thin))

    block = np.zeros((9, 5, 5), dtype=np.float64)
    block[2:7, 1:4, 1:4] = 1.0
    opened_block = apply_mindim_filter_3d(block, 1, 1, 1)
    assert int(np.sum(opened_block > 0.5)) == int(np.sum(block))

    const = np.full((5, 4, 4), 0.37, dtype=np.float64)
    assert np.allclose(apply_mindim_filter_3d(const, 1, 1, 1), 0.37, atol=1e-12)

    rng = np.random.default_rng(52)
    rho = rng.uniform(0.08, 0.92, size=(5, 4, 4))
    direction = rng.standard_normal(rho.shape)
    w = rng.standard_normal(rho.shape)
    for m_vox in (2, 4):
        _, vjp = mindim_opening_forward_and_vjp(rho, m_vox)
        an = float(np.sum(vjp(w) * direction))
        eps = 1e-6
        p, _ = mindim_opening_forward_and_vjp(rho + eps * direction, m_vox)
        q, _ = mindim_opening_forward_and_vjp(rho - eps * direction, m_vox)
        fd = float(np.sum(w * (p - q) / (2.0 * eps)))
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-5


def test_symmetry_cyclic_4fold_exact_rot90() -> None:
    """Verify 4-fold cyclic symmetry on square transverse slices hits < 1e-15 error."""
    rng = np.random.default_rng(102)
    rho = rng.random((6, 6, 6), dtype=np.float64)

    for ax in (0, 1, 2):
        plane_axes = tuple(i for i in range(3) if i != ax)
        sym = apply_symmetry_3d(rho, mode="cyclic", cyclic_order=4, cyclic_axis=ax)
        assert sym.dtype == np.float64
        assert np.all(np.isfinite(sym))
        for k in (1, 2, 3):
            err = float(np.max(np.abs(sym - np.rot90(sym, k=k, axes=plane_axes))))
            assert err < 1e-15, f"cyclic_axis={ax}, k={k}, err={err}"


def test_symmetry_cyclic_3fold_and_nonsquare() -> None:
    """Verify 3-fold and non-square 4-fold cyclic symmetries remain finite and bounded."""
    rng = np.random.default_rng(103)
    rho_sq = rng.random((5, 8, 8), dtype=np.float64)
    sym3 = apply_symmetry_3d(rho_sq, mode="cyclic", cyclic_order=3, cyclic_axis=0)
    assert sym3.dtype == np.float64
    assert sym3.shape == rho_sq.shape
    assert np.all(np.isfinite(sym3))
    assert float(np.min(sym3)) >= float(np.min(rho_sq)) - 1e-15
    assert float(np.max(sym3)) <= float(np.max(rho_sq)) + 1e-15

    rho_rect = rng.random((5, 6, 9), dtype=np.float64)
    sym4_rect = apply_symmetry_3d(rho_rect, mode="cyclic", cyclic_order=4, cyclic_axis=0)
    assert sym4_rect.dtype == np.float64
    assert sym4_rect.shape == rho_rect.shape
    assert np.all(np.isfinite(sym4_rect))
    assert float(np.min(sym4_rect)) >= float(np.min(rho_rect)) - 1e-15
    assert float(np.max(sym4_rect)) <= float(np.max(rho_rect)) + 1e-15


def test_symmetry_validation_errors() -> None:
    """Verify invalid symmetry mode, order, axis, and array dimension raise ValueError."""
    rho = np.ones((4, 4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="Unknown symmetry mode"):
        apply_symmetry_3d(rho, mode="invalid-mode")
    with pytest.raises(ValueError, match="cyclic_order"):
        apply_symmetry_3d(rho, mode="cyclic", cyclic_order=1)
    with pytest.raises(ValueError, match="cyclic_order"):
        apply_symmetry_3d(rho, mode="cyclic", cyclic_order=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cyclic_axis"):
        apply_symmetry_3d(rho, mode="cyclic", cyclic_order=4, cyclic_axis=3)
    with pytest.raises(ValueError, match="3D array"):
        apply_symmetry_3d(np.ones((4, 4), dtype=np.float64), mode="3-pln-xyz")


def test_split_draw_zero_undercuts_both_halves() -> None:
    """Verify split draw enforces zero undercuts on both upper and lower halves across axes."""
    rng = np.random.default_rng(201)
    rho = rng.random((9, 8, 7), dtype=np.float64)

    for ax in (0, 1, 2):
        n = rho.shape[ax]
        for split_index in (None, 0, 2, n - 1):
            out = apply_split_draw_3d(rho, axis=ax, split_index=split_index)
            assert out.dtype == np.float64
            assert out.shape == rho.shape
            assert np.all(out <= rho + 1e-15)

            s = n // 2 if split_index is None else split_index
            moved_in = np.moveaxis(rho, ax, 0)
            moved_out = np.moveaxis(out, ax, 0)

            assert np.array_equal(moved_out[s], moved_in[s])
            if moved_out[s:].shape[0] > 1:
                assert np.all(np.diff(moved_out[s:], axis=0) <= 1e-15)
            if s > 0:
                assert np.array_equal(moved_out[s - 1], moved_in[s - 1])
                if s > 1:
                    # Moving backward from s-1 toward 0 must be non-increasing.
                    assert np.all(np.diff(moved_out[:s][::-1], axis=0) <= 1e-15)

            if split_index == 0:
                single = apply_single_draw_3d(rho, axis=ax, reverse=False)
                assert np.array_equal(out, single)


def test_split_draw_validation_errors() -> None:
    """Verify out-of-range and invalid split_index values raise ValueError."""
    rho = np.ones((5, 5, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="split_index"):
        apply_split_draw_3d(rho, axis=2, split_index=-1)
    with pytest.raises(ValueError, match="split_index"):
        apply_split_draw_3d(rho, axis=2, split_index=5)
    with pytest.raises(ValueError, match="axis"):
        apply_split_draw_3d(rho, axis=4)


def test_radial_draw_monotonic_shells() -> None:
    """Verify radial draw enforces max(shell[s+1]) <= min(shell[s]) across axes and centers."""
    rng = np.random.default_rng(301)
    rho_odd = rng.random((4, 7, 7), dtype=np.float64)
    rho_even = rng.random((5, 6, 8), dtype=np.float64)

    for ax in (0, 1, 2):
        out_odd = apply_radial_draw_3d(rho_odd, axis=ax)
        assert out_odd.dtype == np.float64
        _assert_radial_monotonic(rho_odd, out_odd, axis=ax)

        out_even = apply_radial_draw_3d(rho_even, axis=ax)
        assert out_even.dtype == np.float64
        _assert_radial_monotonic(rho_even, out_even, axis=ax)

    custom_center = (1.25, 2.75)
    out_custom = apply_radial_draw_3d(rho_even, axis=0, center=custom_center)
    _assert_radial_monotonic(rho_even, out_custom, axis=0, center=custom_center)

    # Idempotence: applying radial draw twice must produce identical output.
    out_twice = apply_radial_draw_3d(out_custom, axis=0, center=custom_center)
    assert np.array_equal(out_twice, out_custom)


def test_radial_draw_validation_errors() -> None:
    """Verify invalid center coordinates raise ValueError."""
    rho = np.ones((3, 4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="center"):
        apply_radial_draw_3d(rho, axis=0, center=(1.0, float("nan")))
    with pytest.raises(ValueError, match="center"):
        apply_radial_draw_3d(rho, axis=0, center=(1.0,))  # type: ignore[arg-type]


def test_maxdim_penalizes_thick_block_over_thin_and_checkerboard() -> None:
    """Verify MAXDIM penalizes a thick solid region far more than equal-density thin ribs."""
    shape = (8, 8, 8)
    thick = np.zeros(shape, dtype=np.float64)
    thick[:4, :, :] = 1.0  # density = 0.50, 4-voxel thick solid slab

    thin_ribs = np.zeros(shape, dtype=np.float64)
    thin_ribs[::2, :, :] = 1.0  # density = 0.50, 1-voxel thick plates

    ii, jj, kk = np.indices(shape)
    checker = ((ii + jj + kk) % 2 == 0).astype(np.float64)  # density = 0.50

    assert np.isclose(np.mean(thick), np.mean(thin_ribs))
    assert np.isclose(np.mean(thick), np.mean(checker))

    val_thick, grad_thick = compute_maxdim_penalty_with_grad(
        thick, max_radius_voxels=2.0, p_norm=8.0, threshold=0.85, eps_smooth=1e-4
    )
    val_thin, grad_thin = compute_maxdim_penalty_with_grad(
        thin_ribs, max_radius_voxels=2.0, p_norm=8.0, threshold=0.85, eps_smooth=1e-4
    )
    val_chk, grad_chk = compute_maxdim_penalty_with_grad(
        checker, max_radius_voxels=2.0, p_norm=8.0, threshold=0.85, eps_smooth=1e-4
    )

    assert np.isfinite(val_thick) and np.all(np.isfinite(grad_thick))
    assert np.isfinite(val_thin) and np.all(np.isfinite(grad_thin))
    assert np.isfinite(val_chk) and np.all(np.isfinite(grad_chk))
    assert val_thick > 0.05
    assert val_thick > 100.0 * val_thin
    assert val_thick > 100.0 * val_chk


def test_maxdim_gradient_matches_central_fd_interior_and_boundary() -> None:
    """Verify analytical MAXDIM gradient matches central FD (< 1e-5 rel err) everywhere."""
    rng = np.random.default_rng(401)
    rho = 0.35 + 0.5 * rng.random((7, 6, 5), dtype=np.float64)
    # Place dense regions both at an interior zone and at a corner boundary.
    rho[2:5, 2:5, 1:4] = 0.96
    rho[0:2, 0:2, 0:2] = 0.94

    params = {
        "max_radius_voxels": 1.6,
        "p_norm": 8.0,
        "threshold": 0.72,
        "eps_smooth": 1e-4,
    }
    val, grad = compute_maxdim_penalty_with_grad(rho, **params)
    assert np.isfinite(val) and val > 0.0
    assert grad.dtype == np.float64
    assert grad.shape == rho.shape
    assert np.all(np.isfinite(grad))

    probe_voxels = [
        # All 8 corner voxels
        (0, 0, 0),
        (0, 0, 4),
        (0, 5, 0),
        (0, 5, 4),
        (6, 0, 0),
        (6, 0, 4),
        (6, 5, 0),
        (6, 5, 4),
        # Face & edge boundary voxels
        (0, 2, 2),
        (6, 3, 2),
        (3, 0, 2),
        (3, 5, 2),
        (3, 2, 0),
        (3, 2, 4),
        (0, 3, 4),
        # Interior voxels (dense & transition)
        (3, 3, 2),
        (2, 2, 1),
        (4, 4, 3),
        (5, 1, 3),
        (1, 4, 1),
    ]

    # Use optimal central FD step for FP64 across the 5-order dynamic range of grad.
    h = 1e-5
    max_rel_err = 0.0
    for idx in probe_voxels:
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[idx] += h
        rho_m[idx] -= h
        fp, _ = compute_maxdim_penalty_with_grad(rho_p, **params)
        fm, _ = compute_maxdim_penalty_with_grad(rho_m, **params)
        g_fd = (fp - fm) / (2.0 * h)
        g_an = float(grad[idx])
        denom = max(abs(g_an), abs(g_fd), 1e-12)
        rel_err = abs(g_an - g_fd) / denom
        max_rel_err = max(max_rel_err, rel_err)
        assert rel_err < 1e-5, f"idx={idx}: g_an={g_an}, g_fd={g_fd}, rel_err={rel_err}"

    assert max_rel_err < 1e-5


def test_maxdim_zero_field_and_pnorm_one_and_validation() -> None:
    """Verify zero-excess stability, p_norm=1 exactness, and parameter validation."""
    zeros = np.zeros((5, 5, 5), dtype=np.float64)
    val_z, grad_z = compute_maxdim_penalty_with_grad(zeros, threshold=0.85, eps_smooth=1e-4)
    assert np.isfinite(val_z) and val_z >= 0.0 and val_z < 1e-7
    assert np.all(np.isfinite(grad_z))

    # Extreme negative excess guard (no NaN / Inf when scaled**p underflows).
    val_e, grad_e = compute_maxdim_penalty_with_grad(
        zeros, p_norm=64.0, threshold=0.95, eps_smooth=1e-8
    )
    assert np.isfinite(val_e) and np.all(np.isfinite(grad_e))

    # Uniform field with p_norm=1.0 equals smoothplus(rho - threshold) with unit gradient sum.
    rho_u = np.full((6, 5, 4), 0.92, dtype=np.float64)
    threshold = 0.80
    eps = 1e-4
    val_u, grad_u = compute_maxdim_penalty_with_grad(
        rho_u, max_radius_voxels=1.0, p_norm=1.0, threshold=threshold, eps_smooth=eps
    )
    d = 0.92 - threshold
    expected = 0.5 * (d + np.hypot(d, eps))
    assert np.isclose(val_u, expected, rtol=1e-12, atol=1e-14)
    expected_sum = 0.5 * (1.0 + d / np.hypot(d, eps))
    assert np.isclose(float(np.sum(grad_u)), expected_sum, rtol=1e-12, atol=1e-14)

    with pytest.raises(ValueError, match="max_radius_voxels"):
        compute_maxdim_penalty_with_grad(zeros, max_radius_voxels=0.0)
    with pytest.raises(ValueError, match="p_norm"):
        compute_maxdim_penalty_with_grad(zeros, p_norm=0.5)
    with pytest.raises(ValueError, match="eps_smooth"):
        compute_maxdim_penalty_with_grad(zeros, eps_smooth=0.0)
    with pytest.raises(ValueError, match="3D array"):
        compute_maxdim_penalty_with_grad(np.zeros((4, 4), dtype=np.float64))


if __name__ == "__main__":
    test_symmetry_planar_modes_exact()
    test_symmetry_cyclic_4fold_exact_rot90()
    test_symmetry_cyclic_3fold_and_nonsquare()
    test_split_draw_zero_undercuts_both_halves()
    test_radial_draw_monotonic_shells()
    test_maxdim_penalizes_thick_block_over_thin_and_checkerboard()
    test_maxdim_gradient_matches_central_fd_interior_and_boundary()
    test_maxdim_zero_field_and_pnorm_one_and_validation()
    print("All extended manufacturing filter checks passed.")
