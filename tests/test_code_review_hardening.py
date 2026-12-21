"""Regression tests added during expert code review (numerical stability, exact gradients, edge cases)."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.mbd.csv_mujoco_adapter import transform_world_to_body
from wht_hto.mbd.enforced_motion import solve_with_enforced_displacement
from wht_hto.optimization.native_oc_mma import oc_update_step
from wht_hto.optimization.nlopt_optimizer import NLoptMMAOptimizer
from wht_hto.optimization.responses import (
    ks_aggregation_with_grad,
    ks_smooth_min_with_grad,
    pnorm_stress_qp_with_grad,
)
from wht_hto.solvers.nonneg_cp_hals import nonneg_cp_hals_3d


def test_oc_update_mm_n_mpa_large_sensitivity_no_saturation():
    rng = np.random.default_rng(0)
    rho = np.full(100, 0.5, dtype=np.float64)
    # Huge sensitivity magnitude typical of mm-N-MPa units (|dc| ~ 1e12)
    dc = -1e12 * (0.2 + rng.random(100))
    rho_new = oc_update_step(rho, dc, vol_frac=0.35, move=0.2)
    assert abs(float(np.mean(rho_new)) - 0.35) < 1e-3


def test_pnorm_overflow_safe_in_pascal_units_and_exact_grad():
    # Overflow safety check at extreme Pa stress & high p_norm=40 (would overflow float64 without scaling)
    s_vm = np.array([1.2e8, 2.5e8, 4.8e8, 3.1e8], dtype=np.float64)
    rho = np.array([0.3, 0.7, 0.95, 0.6], dtype=np.float64)
    val_hi, _, _ = pnorm_stress_qp_with_grad(s_vm, rho, p_norm=40.0, q_relax=0.5)
    assert np.isfinite(val_hi) and val_hi > 0.0

    # Exact analytical gradient verification vs central finite differences
    val, _g_vm, g_rho = pnorm_stress_qp_with_grad(s_vm, rho, p_norm=8.0, q_relax=0.5)
    assert np.isfinite(val) and val > 0.0
    eps = 1e-6
    scale = float(np.max(np.abs(g_rho)))
    for i in range(len(rho)):
        r_p = rho.copy(); r_p[i] += eps
        r_m = rho.copy(); r_m[i] -= eps
        v_p, _, _ = pnorm_stress_qp_with_grad(s_vm, r_p, p_norm=8.0, q_relax=0.5)
        v_m, _, _ = pnorm_stress_qp_with_grad(s_vm, r_m, p_norm=8.0, q_relax=0.5)
        fd = (v_p - v_m) / (2.0 * eps)
        assert abs(g_rho[i] - fd) / scale < 1e-6


def test_ks_aggregation_and_smooth_min_exact_gradients():
    v = np.array([10.0, 12.5, 11.8, 9.2], dtype=np.float64)
    val_max, g_max = ks_aggregation_with_grad(v, kappa=8.0)
    val_min, g_min = ks_smooth_min_with_grad(v, kappa=8.0)
    assert val_max <= np.max(v) + 1e-12
    assert val_min >= np.min(v) - 1e-12
    eps = 1e-6
    for i in range(len(v)):
        vp = v.copy(); vp[i] += eps
        vm = v.copy(); vm[i] -= eps
        fd_max = (ks_aggregation_with_grad(vp, kappa=8.0)[0] - ks_aggregation_with_grad(vm, kappa=8.0)[0]) / (2.0 * eps)
        fd_min = (ks_smooth_min_with_grad(vp, kappa=8.0)[0] - ks_smooth_min_with_grad(vm, kappa=8.0)[0]) / (2.0 * eps)
        assert abs(g_max[i] - fd_max) < 1e-6
        assert abs(g_min[i] - fd_min) < 1e-6


def test_vectorized_newmark_matches_undamped_free_vibration():
    w0 = 2.0 * np.pi * 10.0
    dt = 1e-4
    t = np.arange(0.0, 0.1, dt)
    p = np.zeros((1, len(t)), dtype=np.float64)
    q_dyn, _, _ = newmark_modal_integrate(np.array([w0]), p, dt=dt, zeta=0.0, q0=np.array([1.0]))
    q_exact = np.cos(w0 * t)
    assert np.max(np.abs(q_dyn[0] - q_exact)) < 5e-3


def test_cp_hals_warm_start_and_early_stop():
    T = np.full((8, 4, 4), 10.0, dtype=np.float64)
    T[:, 0, :] = 1000.0
    T[:, -1, :] = 1000.0
    _, A, B, C, err1 = nonneg_cp_hals_3d(T, rank=4, n_iter=15)
    _, _, _, _, err2 = nonneg_cp_hals_3d(T, rank=4, n_iter=5, init_factors=(A, B, C))
    assert err2 <= err1 + 1e-12


def test_spcd_all_fixed_and_so3_validation():
    K = sparse.csc_matrix(np.diag([10.0, 20.0]))
    f = np.array([1.0, 2.0])
    u, r = solve_with_enforced_displacement(K, f, np.array([0, 1]), np.array([0.5, -0.5]))
    assert np.allclose(u, [0.5, -0.5])
    assert np.allclose(r, [4.0, -12.0])
    try:
        transform_world_to_body(np.array([1.0, 0.0, 0.0]), 2.0 * np.eye(3))
        raised = False
    except ValueError:
        raised = True
    assert raised
    try:
        NLoptMMAOptimizer(n_vars=4, algorithm="INVALID_ALGO")
        raised_algo = False
    except ValueError:
        raised_algo = True
    assert raised_algo


def test_material_density_kg_m3_to_tonne_mm3_and_locked_units():
    from pydantic import ValidationError

    from wht_hto.config import FrameworkConfig, MaterialConfig

    mat = MaterialConfig(E_mpa=70000.0, nu=0.33, density_kg_m3=2700.0)
    assert abs(mat.density_tonne_mm3 - 2.7e-9) < 1e-20
    cfg = FrameworkConfig()
    assert cfg.units == "mm_N_MPa_tonne_s"
    assert abs(cfg.material.density_tonne_mm3 - 2.7e-9) < 1e-20
    try:
        FrameworkConfig(units="m_N_Pa_kg_s")  # type: ignore[arg-type]
        rejected = False
    except ValidationError:
        rejected = True
    assert rejected


def test_mujoco_si_to_mm_n_s_boundary_conversion(tmp_path):
    from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv

    csv_file = tmp_path / "mujoco_si.csv"
    csv_file.write_text(
        "t,Fx,Fy,Fz,Mx,My,Mz,ax_G,ay_G,az_G,wx,wy,wz,alphax,alphay,alphaz\n"
        "0.0,100.0,0.0,-200.0,10.0,-5.0,2.5,1.5,0.0,-9.81,2.0,0.0,0.0,5.0,0.0,0.0\n",
        encoding="utf-8",
    )
    ts = load_mbd_csv(csv_file, frame="body", input_units="mujoco_si")
    assert np.allclose(ts.force_B[0], [100.0, 0.0, -200.0])         # N unchanged
    assert np.allclose(ts.moment_B[0], [10000.0, -5000.0, 2500.0]) # N*m -> N*mm (x1000)
    assert np.allclose(ts.a_G_B[0], [1500.0, 0.0, -9810.0])        # m/s^2 -> mm/s^2 (x1000)
    assert np.allclose(ts.gravity_B[0], [0.0, 0.0, -9810.0])       # default -9.81 -> -9810
    assert np.allclose(ts.omega_B[0], [2.0, 0.0, 0.0])             # rad/s unchanged
    assert np.allclose(ts.alpha_B[0], [5.0, 0.0, 0.0])             # rad/s^2 unchanged
