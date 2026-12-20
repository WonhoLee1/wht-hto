"""Rigorous theoretical verification tests for Node Morphing (1D CP r-Adaptivity) & TO Regularization."""
from __future__ import annotations

import numpy as np

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    HelmholtzFilter3D,
    MorphedGrid1D,
    build_morphed_separated_operator,
    compute_grayness_mnd,
    evaluate_separated_strain_energy,
)


def _assemble_nonuniform_h8_energy(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    E_3d: np.ndarray,
    nu: float,
    ux_3d: np.ndarray,
    uy_3d: np.ndarray,
    uz_3d: np.ndarray,
) -> float:
    """Independent full 3D 2x2x2 Gauss-integrated H8 elastic strain energy on non-uniform coordinates."""
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    D_unit = np.array(
        [
            [lam + 2 * mu, lam, lam, 0.0, 0.0, 0.0],
            [lam, lam + 2 * mu, lam, 0.0, 0.0, 0.0],
            [lam, lam, lam + 2 * mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )
    signs = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    total_e = 0.0
    for i in range(nx):
        hx = xs[i + 1] - xs[i]
        for j in range(ny):
            hy = ys[j + 1] - ys[j]
            for k in range(nz):
                hz = zs[k + 1] - zs[k]
                # Gather 24-DoF element displacement vector
                u_el = np.zeros(24, dtype=np.float64)
                for a, (sx, sy, sz) in enumerate(signs):
                    ii = i + (1 if sx > 0 else 0)
                    jj = j + (1 if sy > 0 else 0)
                    kk = k + (1 if sz > 0 else 0)
                    u_el[3 * a + 0] = ux_3d[ii, jj, kk]
                    u_el[3 * a + 1] = uy_3d[ii, jj, kk]
                    u_el[3 * a + 2] = uz_3d[ii, jj, kk]
                detJ = (hx * hy * hz) / 8.0
                e_el = 0.0
                for xi in gp:
                    for eta in gp:
                        for zeta in gp:
                            B = np.zeros((6, 24), dtype=np.float64)
                            for a, (sx, sy, sz) in enumerate(signs):
                                dN_dx = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta) * (2.0 / hx)
                                dN_dy = 0.125 * (1 + sx * xi) * sy * (1 + sz * zeta) * (2.0 / hy)
                                dN_dz = 0.125 * (1 + sx * xi) * (1 + sy * eta) * sz * (2.0 / hz)
                                B[0, 3 * a + 0] = dN_dx
                                B[1, 3 * a + 1] = dN_dy
                                B[2, 3 * a + 2] = dN_dz
                                B[3, 3 * a + 0] = dN_dy
                                B[3, 3 * a + 1] = dN_dx
                                B[4, 3 * a + 1] = dN_dz
                                B[4, 3 * a + 2] = dN_dy
                                B[5, 3 * a + 0] = dN_dz
                                B[5, 3 * a + 2] = dN_dx
                            eps = B @ u_el
                            e_el += 0.5 * detJ * float(eps @ (D_unit @ eps))
                total_e += float(E_3d[i, j, k]) * e_el
    return total_e


def test_1d_cp_node_morphing_matches_full_3d_nonuniform_fem_to_machine_precision():
    """Morphed non-uniform 1D-separated C-HiDeNN-TD operator must match full 3D H8 FEM to < 1e-12."""
    grid0 = MorphedGrid1D.uniform(4, 3, 3, 120.0, 60.0, 60.0)
    # Apply both affine link-length scaling and smooth r-adaptivity clustering
    morphed = grid0.scale(sx=1.35, sy=0.85, sz=1.10).concentrate("x", center_frac=0.35, strength=0.30)

    rng = np.random.default_rng(7)
    R = 3
    cp_A = rng.uniform(0.2, 1.0, size=(4, R))
    cp_B = rng.uniform(0.2, 1.0, size=(3, R))
    cp_C = rng.uniform(0.2, 1.0, size=(3, R))
    E0, nu, e_min = 70_000.0, 0.33, 1e-6

    # Reconstruct exact 3D modulus field corresponding to CP factors
    rho_cp = np.einsum("ir,jr,kr->ijk", cp_A, cp_B, cp_C)
    E_3d = E0 * (e_min + (1.0 - e_min) * rho_cp)

    op = build_morphed_separated_operator(morphed, cp_A, cp_B, cp_C, E0=E0, nu=nu, e_min_ratio=e_min)
    ux = rng.standard_normal((5, 4, 4))
    uy = rng.standard_normal((5, 4, 4))
    uz = rng.standard_normal((5, 4, 4))

    e_1d = evaluate_separated_strain_energy(op, ux, uy, uz)
    e_3d = _assemble_nonuniform_h8_energy(morphed.xs, morphed.ys, morphed.zs, E_3d, nu, ux, uy, uz)
    rel_err = abs(e_1d - e_3d) / max(abs(e_3d), 1e-12)
    assert rel_err < 1e-12, f"Morphed 1D vs 3D FEM energy mismatch: {rel_err:.3e}"

    # Verify non-monotonic coordinate guard rejects inverted elements
    try:
        MorphedGrid1D(xs=np.array([0.0, 20.0, 15.0, 40.0]), ys=morphed.ys, zs=morphed.zs)
        raise AssertionError("Expected ValueError for non-monotonic coordinates")
    except ValueError:
        pass


def test_helmholtz_3d_filter_self_adjoint_volume_and_checkerboard_suppression():
    """Verify exact self-adjointness, uniform invariance, volume conservation, and checkerboard damping."""
    hf = HelmholtzFilter3D(nx=10, ny=6, nz=6, dx=10.0, dy=10.0, dz=10.0, radius_mm=22.0)
    rng = np.random.default_rng(123)
    x = rng.uniform(0.0, 1.0, size=(10, 6, 6))
    g = rng.standard_normal((10, 6, 6))

    # 1. Exact self-adjointness <g, Hx> == <H^T g, x>
    lhs = float(np.sum(g * hf.forward(x)))
    rhs = float(np.sum(hf.adjoint(g) * x))
    assert abs(lhs - rhs) / max(abs(lhs), 1e-12) < 1e-13

    # 2. Uniform field invariance & exact volume conservation
    ones = np.full((10, 6, 6), 0.42)
    assert np.max(np.abs(hf.forward(ones) - 0.42)) < 1e-14
    assert abs(float(np.sum(hf.forward(x))) - float(np.sum(x))) / float(np.sum(x)) < 1e-13

    # 3. Pure 3D checkerboard pattern (+1/-1 alternating) is strongly damped
    ii, jj, kk = np.indices((10, 6, 6))
    checker = 0.5 + 0.5 * ((-1.0) ** (ii + jj + kk))
    filtered_checker = hf.forward(checker)
    orig_amp = float(np.max(checker) - np.min(checker))
    filt_amp = float(np.max(filtered_checker) - np.min(filtered_checker))
    assert filt_amp < 0.35 * orig_amp, f"Checkerboard not sufficiently damped: {filt_amp / orig_amp:.3f}"


def test_design_problem_exact_adjoint_gradient_check_and_robust_projection():
    """Verify analytical sensitivity matches Central FD (< 1e-4) and 3-field robust projection runs cleanly."""
    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=120.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="LC1", force_N=(0.0, 0.0, -1000.0)))
    )
    chk = prob.check_gradients(vol_frac=0.45, beta=4.0, n_samples=5, eps=1e-6)
    assert chk["passed"], f"Adjoint gradient check failed: max_rel_err={chk['max_rel_err']:.3e}"
    assert chk["max_rel_err"] < 1e-5

    res_robust = prob.solve(
        vol_frac=0.40,
        n_iter=6,
        filter_mode="helmholtz",
        beta_max=8.0,
        robust_projection=True,
    )
    assert res_robust.metadata["robust_projection"] is True
    assert 0.0 <= res_robust.metadata["grayness_mnd_pct"] <= 100.0
    assert compute_grayness_mnd(np.array([0.0, 1.0, 0.0, 1.0])) == 0.0
    assert abs(compute_grayness_mnd(np.array([0.5, 0.5])) - 100.0) < 1e-12


def test_regularization_config_toggles_and_literature_defaults():
    """Verify every pathology remedy is individually toggleable with authoritative literature defaults."""
    from wht_hto import RegularizationConfig

    default_cfg = RegularizationConfig()
    # Authoritative literature defaults: Andreassen/Lazarov-Sigmund (2011) & Wang-Lazarov-Sigmund (2011)
    assert default_cfg.enable_helmholtz_filter is True
    assert default_cfg.filter_radius_factor == 2.4
    assert default_cfg.enable_heaviside_projection is True
    assert default_cfg.enable_beta_continuation is True
    assert default_cfg.beta_init == 1.0
    assert default_cfg.beta_max == 16.0
    assert default_cfg.eta_projection == 0.50
    assert default_cfg.enable_robust_projection is False
    assert (default_cfg.eta_dilated, default_cfg.eta_intermediate, default_cfg.eta_eroded) == (0.25, 0.50, 0.75)
    assert default_cfg.enable_connectivity_gate is True

    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=120.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="LC1", force_N=(0.0, 0.0, -1000.0)))
    )

    # All remedies OFF -> pure SIMP, exact FD gradients still verified
    all_off = RegularizationConfig(
        enable_helmholtz_filter=False,
        enable_heaviside_projection=False,
        enable_beta_continuation=False,
        enable_robust_projection=False,
        enable_connectivity_gate=False,
    )
    chk_off = prob.check_gradients(vol_frac=0.45, n_samples=4, regularization=all_off)
    assert chk_off["passed"] and chk_off["max_rel_err"] < 1e-5
    res_off = prob.solve(vol_frac=0.40, n_iter=4, regularization=all_off)
    assert res_off.metadata["regularization"]["enable_helmholtz_filter"] is False
    assert res_off.metadata["regularization"]["enable_heaviside_projection"] is False
    assert np.allclose(res_off.cleaned_rho_3d, res_off.rho_3d)

    # All remedies ON via fluent set_regularization()
    prob.set_regularization(
        enable_helmholtz_filter=True,
        enable_heaviside_projection=True,
        enable_beta_continuation=True,
        enable_robust_projection=True,
        enable_connectivity_gate=True,
    )
    res_on = prob.solve(vol_frac=0.40, n_iter=4)
    assert res_on.metadata["regularization"]["enable_robust_projection"] is True
    assert res_on.metadata["regularization"]["eta_eroded"] == 0.75
