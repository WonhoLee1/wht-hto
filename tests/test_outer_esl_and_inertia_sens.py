"""Verification tests for Outer ESL re-extraction and exact d'Alembert inertia sensitivity."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wht_hto import (
    DesignProblem,
    DynamicMBDLoadCase,
    MaterialConfig,
    compute_dalembert_sensitivity_u_dot_df,
)
from wht_hto.geometry import StructuredHexMesh3D
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import (
    compute_dalembert_nodal_forces,
    project_dalembert_modal_forces,
)


def test_dalembert_sensitivity_matches_central_fd_fixed_and_moving_com() -> None:
    """Verify exact u^T (df_inert / drho_e) vs Central FD for both moving and fixed COM."""
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2, Lx=200.0, Ly=60.0, Lz=60.0)
    rng = np.random.default_rng(7)
    rho = rng.uniform(0.2, 0.9, size=(4, 2, 2))
    u = rng.standard_normal(mesh.n_dof)
    a_G = np.array([-25_000.0, 4_000.0, -9_810.0], dtype=np.float64)
    om = np.array([1.5, -4.2, 2.3], dtype=np.float64)
    al = np.array([-8.0, 15.0, -5.0], dtype=np.float64)
    g = np.array([0.0, 0.0, -9_810.0], dtype=np.float64)

    for com_B in (None, np.array([100.0, 0.0, 0.0], dtype=np.float64)):
        an = compute_dalembert_sensitivity_u_dot_df(mesh, rho, u, a_G, om, al, g, com_B=com_B)
        eps = 1e-7
        fd = np.zeros_like(an)
        for idx in range(mesh.n_elems):
            rp = rho.ravel().copy()
            rm = rho.ravel().copy()
            rp[idx] += eps
            rm[idx] -= eps
            fp = compute_dalembert_nodal_forces(mesh, rp, a_G, om, al, g, com_B=com_B)
            fm = compute_dalembert_nodal_forces(mesh, rm, a_G, om, al, g, com_B=com_B)
            fd[idx] = float(u @ (fp - fm)) / (2.0 * eps)
        rel = float(np.max(np.abs(an - fd)) / max(float(np.max(np.abs(fd))), 1e-18))
        assert rel < 1e-7, f"d'Alembert sensitivity FD mismatch (com_B={com_B}): {rel:.3e}"


def test_vectorized_modal_inertia_projection_exact() -> None:
    """Verify vectorized Phi^T f_inert(rho, t) matches direct loop to near machine precision."""
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2, Lx=200.0, Ly=60.0, Lz=60.0)
    rng = np.random.default_rng(11)
    rho = rng.uniform(0.2, 0.9, size=(4, 2, 2))
    n_modes, n_t = 4, 15
    phi_full = rng.standard_normal((mesh.n_dof, n_modes))
    a_t = rng.standard_normal((n_t, 3)) * 10_000.0
    om_t = rng.standard_normal((n_t, 3)) * 5.0
    al_t = rng.standard_normal((n_t, 3)) * 20.0
    g_t = np.tile(np.array([0.0, 0.0, -9_810.0], dtype=np.float64), (n_t, 1))

    p_ref = np.zeros((n_modes, n_t), dtype=np.float64)
    for ti in range(n_t):
        f_inert = compute_dalembert_nodal_forces(mesh, rho, a_t[ti], om_t[ti], al_t[ti], g_t[ti])
        p_ref[:, ti] = phi_full.T @ f_inert

    p_fast = project_dalembert_modal_forces(mesh, rho, phi_full, a_t, om_t, al_t, g_t)
    rel = float(np.max(np.abs(p_fast - p_ref)) / max(float(np.max(np.abs(p_ref))), 1e-18))
    assert rel < 1e-13, f"Vectorized modal inertia projection mismatch: {rel:.3e}"


def test_design_problem_check_gradients_with_dynamic_inertia_exact() -> None:
    """Verify DesignProblem.check_gradients() passes < 1e-5 with inertia sensitivity and detects omission."""
    n_t = 40
    t = np.linspace(0.0, 0.04, n_t, dtype=np.float64)
    pulse = np.sin(np.pi * t / t[-1])
    # Deliberately small external force and strong body inertia/rotation so +2 u^T df_inert/drho matters clearly
    force_B = np.column_stack([np.zeros(n_t), np.zeros(n_t), -5.0 * pulse])
    moment_B = np.zeros((n_t, 3), dtype=np.float64)
    a_G_B = np.column_stack([5e5 * pulse, -2e5 * pulse, -8e5 * pulse])
    omega_B = np.column_stack([20.0 * pulse, -35.0 * pulse, 25.0 * pulse])
    alpha_B = np.column_stack([800.0 * pulse, 1200.0 * pulse, -600.0 * pulse])
    gravity_B = np.tile(np.array([0.0, 0.0, -9810.0], dtype=np.float64), (n_t, 1))
    ts = MBDTimeSeries(
        t=t,
        force_B=force_B,
        moment_B=moment_B,
        a_G_B=a_G_B,
        omega_B=omega_B,
        alpha_B=alpha_B,
        gravity_B=gravity_B,
    )
    dyn_case = DynamicMBDLoadCase(
        name="HighInertia",
        timeseries=ts,
        max_esl_cases=2,
        include_inertia=True,
    )
    # Use a heavier material so inertia sensitivity dominates visibly relative to stiffness sensitivity
    prob = DesignProblem.from_box(
        nx=6,
        ny=2,
        nz=2,
        Lx=240.0,
        Ly=60.0,
        Lz=60.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=7_850.0),
    ).add_loadcase(dyn_case)

    chk_on = prob.check_gradients(vol_frac=0.45, beta=4.0, n_samples=5, eps=1e-6, include_inertia_sensitivity=True)
    chk_off = prob.check_gradients(vol_frac=0.45, beta=4.0, n_samples=5, eps=1e-6, include_inertia_sensitivity=False)

    assert chk_on["passed"] and chk_on["max_rel_err"] < 1e-5, (
        f"Dynamic inertia gradient check failed: {chk_on['max_rel_err']:.3e}"
    )
    assert chk_off["max_rel_err"] > 10.0 * chk_on["max_rel_err"], (
        f"Expected omission error to be >> exact error: off={chk_off['max_rel_err']:.3e}, on={chk_on['max_rel_err']:.3e}"
    )


def test_outer_esl_reextraction_loop_updates_modes_and_tracks_history() -> None:
    """Verify Outer ESL loop executes multiple cycles using real structural eigenmodes and tracks convergence."""
    profile = Path(__file__).resolve().parents[1] / "data" / "profiles" / "shank_running_70kg.csv"
    dyn_case = DynamicMBDLoadCase.from_csv(profile, name="ShankRun", max_esl_cases=3, include_inertia=True)
    prob = (
        DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(dyn_case)
    )
    res = prob.solve(vol_frac=0.40, n_iter=9, outer_esl_iters=3, esl_tol=1e-9)
    hist = res.metadata["outer_esl_history"]
    s = res.summary()

    assert len(hist) == 3
    assert s["outer_esl_cycles"] == 3
    assert s["esl_rel_change"] is not None
    assert hist[0]["esl_rel_change"] is None
    assert hist[1]["esl_rel_change"] is not None and np.isfinite(hist[1]["esl_rel_change"])
    assert hist[1]["rho_rel_change"] is not None and np.isfinite(hist[1]["rho_rel_change"])
    # Must reflect actual structural eigenmodes (far from old hardcoded 95.0 Hz stub)
    assert hist[0]["f1_hz"] > 120.0
    assert hist[0]["f1_hz"] != 95.0
