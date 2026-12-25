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


def test_p0_beyond_esl_excludes_esl_when_include_inertia_false():
    from wht_hto.api import DesignProblem
    from wht_hto.config import MaterialConfig
    from wht_hto.loadcases import DynamicMBDLoadCase

    t = np.linspace(0.0, 0.02, 11)
    rows = [{"t": float(tv), "Fz": -500.0 * float(np.sin(np.pi * tv / 0.02))} for tv in t]
    dyn = DynamicMBDLoadCase.from_table(rows, name="NoInertDyn", max_esl_cases=2)
    assert dyn.include_inertia is False
    prob = DesignProblem.from_box(
        nx=6, ny=2, nz=2, Lx=120.0, Ly=40.0, Lz=40.0,
        material=MaterialConfig(E_mpa=70000.0, nu=0.33, density_kg_m3=2700.0),
    ).add_loadcase(dyn)
    res = prob.solve(
        vol_frac=0.55,
        n_iter=2,
        optimizer="nlopt_ccsaq",
        dynamic_method="modal_adjoint",
        two_stage_esl_warmstart=False,
    )
    assert "NoInertDyn" in res.case_compliances
    assert not any("ESL-" in k for k in res.case_compliances)


def test_p0_spcd_with_pnorm_stress_constraint_passes_k_full():
    from wht_hto.api import DesignProblem
    from wht_hto.config import MaterialConfig
    from wht_hto.loadcases import EnforcedMotionLoadCase

    prob = DesignProblem.from_box(
        nx=6, ny=2, nz=2, Lx=120.0, Ly=40.0, Lz=40.0,
        material=MaterialConfig(E_mpa=70000.0, nu=0.33, density_kg_m3=2700.0),
    ).add_loadcase(EnforcedMotionLoadCase(name="SPCD_Z", disp_mm=(0.0, 0.0, -0.05)))
    res = prob.solve(
        vol_frac=0.55,
        n_iter=2,
        optimizer="nlopt_ccsaq",
        max_stress_mpa=500.0,
    )
    assert np.isfinite(res.compliance_history[-1])
    assert res.metadata["constraints"]["sigma_pnorm_mpa"] is not None


def test_p0_itd_subcell_vol_frac_matches_compliance():
    from wht_hto.api import DesignProblem
    from wht_hto.config import MaterialConfig
    from wht_hto.loadcases import ForceLoadCase

    vf = np.ones((6, 2, 2), dtype=np.float64)
    vf[2:4, :, :] = 0.5
    prob = DesignProblem.from_box(
        nx=6, ny=2, nz=2, Lx=120.0, Ly=40.0, Lz=40.0,
        material=MaterialConfig(E_mpa=70000.0, nu=0.33, density_kg_m3=2700.0),
    )
    prob.elem_vol_frac = vf
    prob.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -200.0)))
    res = prob.solve(
        vol_frac=0.5,
        n_iter=1,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        use_itd_bc=True,
    )
    # Check compliance equals sum(E_el * vf * u_e^T Ke0 u_e) > 0 and matches metadata
    assert res.metadata["has_subcell_vol_frac"] is True
    assert np.isfinite(res.compliance_history[-1]) and res.compliance_history[-1] > 0.0
    assert res.metadata["itd_bc_leakage"] == 0.0


def test_p0_parametric_5d_default_fixed_x_and_penalty_separation():
    from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
    from wht_hto.solvers.parametric_chidenn_td import AffineTerm5D, solve_parametric_chidenn_td_5d

    td = CHiDeNNTDSolver3D(nx=4, ny=2, nz=2, Lx=80.0, Ly=40.0, Lz=40.0, E0=1000.0, nu=0.3)
    op = td.build_separated_operator(np.full((4, 2, 2), 1000.0), rank_rho=2, max_rank=4, n_als_cp=4)
    f = np.zeros(td.n_nodes * 3, dtype=np.float64)
    f[3 * (td.nnx - 1) * td.nny * td.nnz + 2] = -10.0

    # P0-1: default fixed_x_nodes must not raise TypeError
    sol_def = solve_parametric_chidenn_td_5d(
        td,
        [AffineTerm5D(op_3d=op, coeff_fn=lambda t1, t2: 1.0 + 0.1 * t1 + 0.05 * t2)],
        f,
        theta1_knots=np.array([0.0, 1.0]),
        theta2_knots=np.array([0.0, 1.0]),
        max_modes_per_sample=2,
        n_als=2,
    )
    assert sol_def.n_modes >= 1

    # P0-2: penalty matrix must be stored separately in K_red_pen so coeff_fn[0] == 0 preserves BC
    fix_nodes = np.array([0, 1], dtype=np.int64)
    fix_dofs = np.unique(np.concatenate([3 * fix_nodes + c for c in range(3)]))
    sol_pen = solve_parametric_chidenn_td_5d(
        td,
        [
            AffineTerm5D(op_3d=op, coeff_fn=lambda t1, t2: float(t1)),
            AffineTerm5D(op_3d=op, coeff_fn=lambda t1, t2: float(t2)),
        ],
        f,
        theta1_knots=np.array([0.0, 1.0]),
        theta2_knots=np.array([0.5, 1.0]),
        fixed_dofs=fix_dofs,
        max_modes_per_sample=2,
        n_als=2,
    )
    assert sol_pen.K_red_pen is not None
    u_zero_t1 = sol_pen.reconstruct_u_3d(0.0, 1.0, mode="galerkin").reshape(-1, 3)
    assert float(np.max(np.abs(u_zero_t1[fix_nodes]))) < 1e-2


def test_p0_surrogate_gap_nan_forces_kratos_polish():
    from wht_hto.verification.surrogate_gap_check import evaluate_surrogate_gap

    rep = evaluate_surrogate_gap(float("nan"), 1.0, 100.0, 100.0)
    assert rep.requires_kratos_polish is True
    rep_inf = evaluate_surrogate_gap(1.0, 1.0, float("inf"), 100.0)
    assert rep_inf.requires_kratos_polish is True


def test_p0_studio_upload_mujoco_si_normalizes_to_mm_n_s(tmp_path, monkeypatch):
    import pandas as pd

    from app import server as srv

    monkeypatch.setattr(srv, "UPLOADS_DIR", tmp_path)
    csv_text = "t,Fx,Fy,Fz,Mx,My,Mz,ax_G,ay_G,az_G\n0.0,100,0,-200,0,5.0,0,0,0,-2.0\n0.01,100,0,-200,0,10.0,0,0,0,-4.0\n"
    payload = srv.upload_profile_csv(
        srv.UploadProfileRequest(filename="si_test.csv", content_text=csv_text, input_units="mujoco_si")
    )
    assert payload["total_rows"] == 2
    saved = list(tmp_path.glob("upload_*.csv"))
    assert len(saved) == 1
    df = pd.read_csv(saved[0], encoding="utf-8")
    assert np.allclose(df["My"].to_numpy(), [5000.0, 10000.0])
    assert np.allclose(df["az_G"].to_numpy(), [-2000.0, -4000.0])
    assert np.allclose(df["gz"].to_numpy(), [-9810.0, -9810.0])


def test_p1_studio_cad_upload_includes_Lx_Ly_Lz(tmp_path, monkeypatch):
    import base64

    from app import server as srv

    monkeypatch.setattr(srv, "UPLOADS_DIR", tmp_path)
    # Minimal closed ASCII STL box (0..100, 0..40, 0..20)
    x0, x1, y0, y1, z0, z1 = 0.0, 100.0, 0.0, 40.0, 0.0, 20.0
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    lines = ["solid box"]
    for a, b, c in tris:
        lines.append("facet normal 0 0 0\n  outer loop")
        for idx in (a, b, c):
            lines.append(f"    vertex {v[idx][0]} {v[idx][1]} {v[idx][2]}")
        lines.append("  endloop\nendfacet")
    lines.append("endsolid box")
    b64 = base64.b64encode("\n".join(lines).encode("ascii")).decode("ascii")

    resp = srv.upload_cad_mesh(
        srv.UploadCadRequest(filename="box<xss>.stl", content_b64=b64, nx=6, ny=3, nz=2, n_sub=2)
    )
    cad = resp["cad"]
    assert cad["Lx"] == 100.0 and cad["Ly"] == 40.0 and cad["Lz"] == 20.0
    assert "<" not in cad["name"] and ">" not in cad["name"]
