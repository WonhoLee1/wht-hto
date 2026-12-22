"""Verification suite for Phase 5A Modal Transient Adjoint solver (`M5A-1` & `M5A-2`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from wht_hto.dynamics.modal_transient_adjoint import (
    ModalTransientAdjointConfig,
    _build_separable_load_basis,
    evaluate_modal_transient_objective_and_grad,
    newmark_modal_adjoint_backward,
    newmark_modal_adjoint_jax,
    newmark_modal_adjoint_warp,
)
from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import compute_dalembert_nodal_forces


def _make_nonuniform_rho(mesh: StructuredHexMesh3D, low: float = 0.40, high: float = 0.85) -> np.ndarray:
    """Create a smooth deterministic non-uniform density field strictly above Pedersen cutoff."""
    ix = np.linspace(0.0, 1.0, mesh.nx, dtype=np.float64)[:, None, None]
    iy = np.linspace(0.0, 1.0, mesh.ny, dtype=np.float64)[None, :, None]
    iz = np.linspace(0.0, 1.0, mesh.nz, dtype=np.float64)[None, None, :]
    pattern = 0.5 + 0.3 * np.sin(math.pi * ix) * np.cos(0.7 * math.pi * (iy - 0.3)) + 0.2 * (iz - 0.25)
    pattern = np.clip(pattern, 0.0, 1.0)
    return low + (high - low) * pattern


def _make_cantilever_ts(
    n_t: int = 36,
    dt: float = 0.002,
    *,
    include_inertia_signals: bool = False,
    force_dir: tuple[float, float, float] = (300.0, -900.0, 600.0),
    moment_dir: tuple[float, float, float] = (1.5e4, -2.0e4, 1.2e4),
) -> MBDTimeSeries:
    """Create deterministic smooth 6-DoF (+ optional rigid-body inertia) time series."""
    t = np.arange(n_t, dtype=np.float64) * dt
    T = max(float(t[-1]), dt)
    env = np.sin(math.pi * t / T) ** 2
    chirp = np.sin(2.0 * math.pi * (18.0 * t + 12.0 * t * t / T))
    env2 = np.cos(0.5 * math.pi * t / T) * np.sin(math.pi * t / T)

    force_B = np.column_stack(
        [
            force_dir[0] * (0.4 * env + 0.6 * chirp),
            force_dir[1] * (0.6 * env + 0.4 * np.sin(2.0 * math.pi * 24.0 * t)),
            force_dir[2] * (0.5 * env2 + 0.5 * chirp),
        ]
    )
    moment_B = np.column_stack(
        [
            moment_dir[0] * np.sin(2.0 * math.pi * 15.0 * t),
            moment_dir[1] * env,
            moment_dir[2] * env2,
        ]
    )

    if include_inertia_signals:
        a_G_B = np.column_stack(
            [
                2.5e4 * env + 1.2e4 * chirp,
                -3.8e4 * np.sin(2.0 * math.pi * 20.0 * t),
                4.2e4 * env2 + 1.5e4 * np.cos(2.0 * math.pi * 14.0 * t),
            ]
        )
        omega_B = np.column_stack(
            [
                18.0 * env + 6.0 * np.sin(2.0 * math.pi * 11.0 * t),
                -24.0 * env2 + 8.0 * chirp,
                31.0 * np.sin(math.pi * t / T),
            ]
        )
        alpha_B = np.column_stack(
            [
                4.5e2 * np.cos(2.0 * math.pi * 16.0 * t),
                -6.2e2 * np.sin(2.0 * math.pi * 19.0 * t),
                5.1e2 * env,
            ]
        )
        gravity_B = np.column_stack(
            [
                1.5e3 * np.sin(0.5 * math.pi * t / T),
                -2.2e3 * np.cos(0.5 * math.pi * t / T),
                np.full(n_t, -9806.65, dtype=np.float64),
            ]
        )
    else:
        zeros = np.zeros((n_t, 3), dtype=np.float64)
        a_G_B = zeros.copy()
        omega_B = zeros.copy()
        alpha_B = zeros.copy()
        gravity_B = zeros.copy()

    return MBDTimeSeries(
        t=t,
        force_B=force_B,
        moment_B=moment_B,
        a_G_B=a_G_B,
        omega_B=omega_B,
        alpha_B=alpha_B,
        gravity_B=gravity_B,
    )


def _max_rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1e-12) -> float:
    """Compute infinity-norm relative error ``||a - b||_inf / max(||a||_inf, ||b||_inf, floor)``."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    scale = max(float(np.max(np.abs(a_arr))), float(np.max(np.abs(b_arr))), floor)
    return float(np.max(np.abs(a_arr - b_arr)) / scale)


def _fd_check_elements(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    ts: MBDTimeSeries,
    cfg: ModalTransientAdjointConfig,
    elem_indices: list[tuple[int, int, int]],
    *,
    eps: float = 1e-6,
    load_scale: float = 1.0,
    penal: float = 3.0,
) -> tuple[float, float, list[tuple[tuple[int, int, int], float, float]]]:
    """Run central finite-difference verification on selected 3D elements."""
    res = evaluate_modal_transient_objective_and_grad(
        mesh,
        rho_3d,
        mesh.axis_B_nodes,
        mesh.axis_A_nodes,
        ts,
        cfg,
        load_scale=load_scale,
        penal=penal,
    )
    max_err = 0.0
    details: list[tuple[tuple[int, int, int], float, float]] = []
    grad_scale = max(float(np.max(np.abs(res.grad_rho_3d))), 1e-12)
    for idx in elem_indices:
        r_p = rho_3d.copy()
        r_m = rho_3d.copy()
        r_p[idx] += eps
        r_m[idx] -= eps
        jp = evaluate_modal_transient_objective_and_grad(
            mesh, r_p, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg, load_scale=load_scale, penal=penal
        ).objective_value
        jm = evaluate_modal_transient_objective_and_grad(
            mesh, r_m, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg, load_scale=load_scale, penal=penal
        ).objective_value
        g_fd = (jp - jm) / (2.0 * eps)
        g_ad = float(res.grad_rho_3d[idx])
        denom = max(abs(g_fd), abs(g_ad), 1e-6 * grad_scale)
        err = abs(g_ad - g_fd) / denom
        max_err = max(max_err, err)
        details.append((idx, g_ad, g_fd))
    return max_err, res.max_perp_residual, details


@pytest.mark.parametrize("damping_mode", ["modal_zeta", "rayleigh"])
def test_newmark_three_backends_parity(damping_mode: str) -> None:
    """Verify exact FP64 parity (< 1e-12) across analytic, JAX, and Warp Newmark adjoints."""
    n_m, n_t, dt = 5, 32, 0.0025
    evals = np.array([1.2e3, 6.8e3, 1.9e4, 4.7e4, 1.1e5], dtype=np.float64)
    t = np.arange(n_t, dtype=np.float64) * dt
    modal_forces = np.vstack(
        [np.sin(2.0 * math.pi * (8.0 + 9.0 * k) * t + 0.3 * k) * (1.5 - 0.2 * k) for k in range(n_m)]
    )
    dJ_dq = np.vstack(
        [np.cos(2.0 * math.pi * (5.0 + 4.0 * k) * t - 0.2 * k) * (0.4 + 0.15 * k) for k in range(n_m)]
    )
    q0 = np.array([1.0e-3, -0.5e-3, 0.2e-3, 0.0, -0.3e-3], dtype=np.float64)
    qd0 = np.array([0.02, -0.01, 0.03, -0.015, 0.005], dtype=np.float64)
    kwargs = {
        "damping_mode": damping_mode,
        "zeta": 0.035,
        "rayleigh_alpha": 1.4,
        "rayleigh_beta": 2.5e-4,
        "q0": q0,
        "qd0": qd0,
    }

    q_an, bl_an, bp_an = newmark_modal_adjoint_backward(evals, modal_forces, dt, dJ_dq, **kwargs)
    q_jx, bl_jx, bp_jx = newmark_modal_adjoint_jax(evals, modal_forces, dt, dJ_dq, **kwargs)
    q_wp, bl_wp, bp_wp = newmark_modal_adjoint_warp(evals, modal_forces, dt, dJ_dq, device="cpu", **kwargs)

    if damping_mode == "modal_zeta":
        q_ref, _, _ = newmark_modal_integrate(np.sqrt(evals), modal_forces, dt, zeta=0.035, q0=q0, qd0=qd0)
        assert _max_rel_err(q_an, q_ref) < 1e-13

    assert _max_rel_err(q_an, q_jx) < 1e-12
    assert _max_rel_err(bl_an, bl_jx) < 1e-12
    assert _max_rel_err(bp_an, bp_jx) < 1e-12

    assert _max_rel_err(q_an, q_wp) < 1e-12
    assert _max_rel_err(bl_an, bl_wp) < 1e-12
    assert _max_rel_err(bp_an, bp_wp) < 1e-12

    # Independent central FD verification on the time-loop recurrence
    eps_rel = 1e-6
    for k in range(n_m):
        de = eps_rel * evals[k]
        ep = evals.copy()
        em = evals.copy()
        ep[k] += de
        em[k] -= de
        qp, _, _ = newmark_modal_adjoint_backward(ep, modal_forces, dt, dJ_dq, **kwargs)
        qm, _, _ = newmark_modal_adjoint_backward(em, modal_forces, dt, dJ_dq, **kwargs)
        fd_lam = float(np.sum((qp - qm) * dJ_dq) / (2.0 * de))
        assert abs(bl_an[k] - fd_lam) / max(abs(fd_lam), 1e-12) < 1e-6

    dp = 1e-6
    for k, ti in ((0, 0), (2, 11), (4, n_t - 1)):
        pp = modal_forces.copy()
        pm = modal_forces.copy()
        pp[k, ti] += dp
        pm[k, ti] -= dp
        qp, _, _ = newmark_modal_adjoint_backward(evals, pp, dt, dJ_dq, **kwargs)
        qm, _, _ = newmark_modal_adjoint_backward(evals, pm, dt, dJ_dq, **kwargs)
        fd_p = float(np.sum((qp - qm) * dJ_dq) / (2.0 * dp))
        assert abs(bp_an[k, ti] - fd_p) / max(abs(fd_p), 1e-12) < 1e-6


def test_mode_acceleration_zero_static_truncation_error() -> None:
    """Mode-Acceleration matches exact 3D static energy (< 1e-12) on slow ramp with m=4."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=90.0, Lz=90.0)
    rho_3d = _make_nonuniform_rho(mesh)

    # Very slow linear ramp so dynamic inertia terms are < 1e-12 relative to static energy
    n_t = 5
    dt = 1.0e3
    t = np.arange(n_t, dtype=np.float64) * dt
    ramp = t / t[-1]
    F_end = np.array([250.0, -700.0, 450.0], dtype=np.float64)
    M_end = np.array([1.0e4, -1.5e4, 8.0e3], dtype=np.float64)
    zeros = np.zeros((n_t, 3), dtype=np.float64)
    ts = MBDTimeSeries(
        t=t,
        force_B=ramp[:, None] * F_end[None, :],
        moment_B=ramp[:, None] * M_end[None, :],
        a_G_B=zeros,
        omega_B=zeros,
        alpha_B=zeros,
        gravity_B=zeros,
    )

    fixed_dofs = np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)])
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    K_ff = mesh.assemble_K(rho_3d, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    lu_ff = splu(K_ff)

    f_end = np.zeros(mesh.n_dof, dtype=np.float64)
    f_rbe = distribute_6dof_rbe_load(mesh.coords, mesh.axis_B_nodes, F_end, M_end)
    for i_n, nd in enumerate(mesh.axis_B_nodes):
        f_end[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[i_n]
    u_static = np.zeros(mesh.n_dof, dtype=np.float64)
    u_static[free_dofs] = lu_ff.solve(f_end[free_dofs])
    U_static_exact = 0.5 * float(f_end @ u_static)

    cfg_ma = ModalTransientAdjointConfig(
        n_modes=4,
        objective="time_integrated_energy",
        include_mode_acceleration=True,
        include_inertia=False,
        damping_zeta=0.05,
        warn_mode_accel_ratio=1.0,
    )
    cfg_no_ma = ModalTransientAdjointConfig(
        n_modes=4,
        objective="time_integrated_energy",
        include_mode_acceleration=False,
        include_inertia=False,
        damping_zeta=0.05,
    )
    res_ma = evaluate_modal_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg_ma, K_ff=K_ff, lu_ff=lu_ff
    )
    res_no_ma = evaluate_modal_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg_no_ma, K_ff=K_ff, lu_ff=lu_ff
    )

    rel_err_ma = abs(res_ma.U_dyn_timeseries[-1] - U_static_exact) / U_static_exact
    rel_err_no_ma = abs(res_no_ma.U_dyn_timeseries[-1] - U_static_exact) / U_static_exact
    assert rel_err_ma < 1e-12
    assert rel_err_no_ma > 1e-3


def test_separable_inertia_basis_matches_dalembert() -> None:
    """Separable 18-basis load representation reproduces RBE + D'Alembert forces (< 1e-12)."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=90.0, Lz=90.0)
    rho_3d = _make_nonuniform_rho(mesh)
    ts = _make_cantilever_ts(n_t=20, dt=0.003, include_inertia_signals=True)
    load_scale = 1.35

    B_mat, C_t = _build_separable_load_basis(
        mesh, rho_3d.ravel(), mesh.axis_B_nodes, ts, load_scale=load_scale, include_inertia=True
    )
    assert B_mat.shape == (mesh.n_dof, 18)
    assert C_t.shape == (18, ts.t.size)
    F_sep = B_mat @ C_t

    F_direct = np.zeros_like(F_sep)
    for ti in range(ts.t.size):
        f_rbe = distribute_6dof_rbe_load(
            mesh.coords, mesh.axis_B_nodes, ts.force_B[ti] * load_scale, ts.moment_B[ti] * load_scale
        )
        for i_n, nd in enumerate(mesh.axis_B_nodes):
            F_direct[3 * int(nd) : 3 * int(nd) + 3, ti] += f_rbe[i_n]
        F_direct[:, ti] += compute_dalembert_nodal_forces(
            mesh,
            rho_3d,
            ts.a_G_B[ti] * load_scale,
            ts.omega_B[ti],
            ts.alpha_B[ti],
            ts.gravity_B[ti],
            com_B=None,
        )

    rel_err = float(np.max(np.abs(F_sep - F_direct)) / np.max(np.abs(F_direct)))
    assert rel_err < 1e-12


@pytest.mark.parametrize("include_ma", [True, False])
@pytest.mark.parametrize("n_modes", [4, 12])
def test_modal_transient_adjoint_fd_energy_and_mode_accel(include_ma: bool, n_modes: int) -> None:
    """Central FD check (< 1e-5) for time_integrated_energy with/without Mode-Acceleration."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=90.0, Lz=90.0)
    rho_3d = _make_nonuniform_rho(mesh)
    ts = _make_cantilever_ts(n_t=30, dt=0.002, include_inertia_signals=False)
    elems = [(0, 0, 0), (0, 2, 2), (2, 1, 1), (3, 0, 2), (4, 2, 0), (5, 1, 2), (5, 0, 0)]

    cfg = ModalTransientAdjointConfig(
        n_modes=n_modes,
        objective="time_integrated_energy",
        time_backend="analytic",
        include_mode_acceleration=include_ma,
        include_inertia=False,
        damping_zeta=0.03,
        warn_mode_accel_ratio=1.0,
    )
    max_err, max_perp, _ = _fd_check_elements(mesh, rho_3d, ts, cfg, elems, eps=1e-5)
    assert max_err < 1e-5
    assert max_perp < 1e-9

    if include_ma and n_modes == 4:
        cfg_warn = ModalTransientAdjointConfig(
            n_modes=4,
            objective="time_integrated_energy",
            include_mode_acceleration=True,
            include_inertia=False,
            warn_mode_accel_ratio=1e-6,
        )
        with pytest.warns(RuntimeWarning, match="Mode-acceleration correction ratio"):
            res_w = evaluate_modal_transient_objective_and_grad(
                mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg_warn
            )
        assert res_w.mode_accel_corr_ratio > 0.0


def test_modal_transient_adjoint_fd_ks_energy_compliance_disp() -> None:
    """Central FD check (< 1e-5) for time_integrated_compliance, ks_peak_energy, and ks_peak_disp."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=90.0, Lz=90.0)
    rho_3d = _make_nonuniform_rho(mesh)
    ts = _make_cantilever_ts(n_t=32, dt=0.002, include_inertia_signals=False)
    elems = [(0, 0, 1), (1, 2, 2), (2, 1, 0), (3, 2, 1), (4, 0, 2), (5, 1, 1)]

    # 1) time_integrated_compliance
    cfg_comp = ModalTransientAdjointConfig(
        n_modes=6,
        objective="time_integrated_compliance",
        include_mode_acceleration=True,
        include_inertia=False,
        warn_mode_accel_ratio=1.0,
    )
    err_comp, perp_comp, _ = _fd_check_elements(mesh, rho_3d, ts, cfg_comp, elems)
    assert err_comp < 1e-5
    assert perp_comp < 1e-9

    # 2) ks_peak_energy with fixed constant reference scale
    base_e = evaluate_modal_transient_objective_and_grad(
        mesh,
        rho_3d,
        mesh.axis_B_nodes,
        mesh.axis_A_nodes,
        ts,
        ModalTransientAdjointConfig(
            n_modes=6,
            objective="time_integrated_energy",
            include_mode_acceleration=True,
            include_inertia=False,
            warn_mode_accel_ratio=1.0,
        ),
    )
    cfg_kse = ModalTransientAdjointConfig(
        n_modes=6,
        objective="ks_peak_energy",
        include_mode_acceleration=True,
        include_inertia=False,
        ks_kappa=10.0,
        ks_scale_ref=max(base_e.U_dyn_max, 1e-6),
        warn_mode_accel_ratio=1.0,
    )
    err_kse, perp_kse, _ = _fd_check_elements(mesh, rho_3d, ts, cfg_kse, elems)
    assert err_kse < 1e-5
    assert perp_kse < 1e-9

    # 3) ks_peak_disp with linear observation vector at loaded tip face
    obs = np.zeros(mesh.n_dof, dtype=np.float64)
    tip_nodes = mesh.axis_B_nodes
    obs[3 * tip_nodes + 1] = -0.7 / tip_nodes.size
    obs[3 * tip_nodes + 2] = 0.7 / tip_nodes.size
    cfg_ksd_probe = ModalTransientAdjointConfig(
        n_modes=6,
        objective="ks_peak_disp",
        include_mode_acceleration=True,
        include_inertia=False,
        ks_kappa=10.0,
        ks_scale_ref=1.0,
        obs_dof_vector=obs,
        warn_mode_accel_ratio=1.0,
    )
    probe_disp = abs(
        evaluate_modal_transient_objective_and_grad(
            mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, cfg_ksd_probe
        ).objective_value
    )
    cfg_ksd = ModalTransientAdjointConfig(
        n_modes=6,
        objective="ks_peak_disp",
        include_mode_acceleration=True,
        include_inertia=False,
        ks_kappa=10.0,
        ks_scale_ref=max(probe_disp, 1e-4),
        obs_dof_vector=obs,
        warn_mode_accel_ratio=1.0,
    )
    err_ksd, perp_ksd, _ = _fd_check_elements(mesh, rho_3d, ts, cfg_ksd, elems)
    assert err_ksd < 1e-5
    assert perp_ksd < 1e-9


def test_modal_transient_adjoint_fd_with_dalembert_inertia_com_shift() -> None:
    """Central FD check (< 1e-5) with 6-DoF RBE + D'Alembert inertia and COM shift."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=90.0, Lz=90.0)
    rho_3d = _make_nonuniform_rho(mesh, low=0.25, high=0.90)
    ts = _make_cantilever_ts(n_t=30, dt=0.002, include_inertia_signals=True)
    elems = [(0, 0, 0), (0, 2, 2), (1, 1, 2), (2, 0, 1), (3, 2, 0), (4, 1, 1), (5, 0, 2), (5, 2, 1)]

    cfg_e = ModalTransientAdjointConfig(
        n_modes=6,
        objective="time_integrated_energy",
        include_mode_acceleration=True,
        include_inertia=True,
        warn_mode_accel_ratio=1.0,
    )
    err_e, perp_e, _ = _fd_check_elements(mesh, rho_3d, ts, cfg_e, elems, eps=1e-6)
    assert err_e < 1e-5
    assert perp_e < 1e-9

    obs = np.zeros(mesh.n_dof, dtype=np.float64)
    tip_nodes = mesh.axis_B_nodes
    obs[3 * tip_nodes + 0] = 0.2 / tip_nodes.size
    obs[3 * tip_nodes + 1] = -0.6 / tip_nodes.size
    obs[3 * tip_nodes + 2] = 0.8 / tip_nodes.size
    cfg_d = ModalTransientAdjointConfig(
        n_modes=6,
        objective="ks_peak_disp",
        include_mode_acceleration=True,
        include_inertia=True,
        ks_kappa=8.0,
        ks_scale_ref=0.05,
        obs_dof_vector=obs,
        warn_mode_accel_ratio=1.0,
    )
    err_d, perp_d, _ = _fd_check_elements(mesh, rho_3d, ts, cfg_d, elems, eps=1e-6)
    assert err_d < 1e-5
    assert perp_d < 1e-9


def test_modal_transient_adjoint_fd_symmetric_repeated_eigenvalues() -> None:
    """Handle exact repeated & 0.1% near-repeated bending modes without NaN/blow-up."""
    # Case A: exact square symmetric beam (lambda_0 == lambda_1)
    mesh_sym = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=80.0, Lz=80.0)
    rho_sym = np.full((6, 3, 3), 0.65, dtype=np.float64)
    ts_sym = _make_cantilever_ts(
        n_t=28,
        dt=0.002,
        include_inertia_signals=False,
        force_dir=(0.0, 700.0, 700.0),
        moment_dir=(0.0, -8.0e3, 8.0e3),
    )
    cfg_sym = ModalTransientAdjointConfig(
        n_modes=6,
        objective="time_integrated_energy",
        include_mode_acceleration=True,
        include_inertia=False,
        deg_eig_tol=1e-4,
        deg_reg_eps=1e-6,
        warn_mode_accel_ratio=1.0,
    )
    res_sym = evaluate_modal_transient_objective_and_grad(
        mesh_sym, rho_sym, mesh_sym.axis_B_nodes, mesh_sym.axis_A_nodes, ts_sym, cfg_sym
    )
    assert (0, 1) in res_sym.deg_mode_pairs
    assert np.all(np.isfinite(res_sym.grad_rho_3d))
    assert res_sym.max_perp_residual < 1e-9

    # Both symmetric pairs AND asymmetric single elements match FD via exact Daleckii-Krein terms
    eps = 1e-5
    sym_pairs = [
        ((0, 0, 0), (0, 0, 0)),
        ((2, 0, 2), (2, 2, 0)),
        ((4, 1, 0), (4, 0, 1)),
        ((1, 0, 2), (1, 0, 2)),
        ((3, 2, 1), (3, 2, 1)),
    ]
    grad_scale = max(float(np.max(np.abs(res_sym.grad_rho_3d))), 1e-12)
    for p1, p2 in sym_pairs:
        rp = rho_sym.copy()
        rm = rho_sym.copy()
        rp[p1] += eps
        rm[p1] -= eps
        if p2 != p1:
            rp[p2] += eps
            rm[p2] -= eps
        jp = evaluate_modal_transient_objective_and_grad(
            mesh_sym, rp, mesh_sym.axis_B_nodes, mesh_sym.axis_A_nodes, ts_sym, cfg_sym
        ).objective_value
        jm = evaluate_modal_transient_objective_and_grad(
            mesh_sym, rm, mesh_sym.axis_B_nodes, mesh_sym.axis_A_nodes, ts_sym, cfg_sym
        ).objective_value
        fd_dir = (jp - jm) / (2.0 * eps)
        ad_dir = float(res_sym.grad_rho_3d[p1]) + (0.0 if p2 == p1 else float(res_sym.grad_rho_3d[p2]))
        assert abs(ad_dir - fd_dir) / max(abs(fd_dir), abs(ad_dir), 1e-6 * grad_scale) < 1e-5

    # Case B: slightly perturbed near-repeated beam (~0.1% eigenvalue gap)
    mesh_near = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=300.0, Ly=80.0, Lz=80.04)
    rho_near = np.full((6, 3, 3), 0.65, dtype=np.float64)
    cfg_near = ModalTransientAdjointConfig(
        n_modes=6,
        objective="time_integrated_energy",
        include_mode_acceleration=True,
        include_inertia=False,
        deg_eig_tol=1e-4,
        deg_reg_eps=1e-6,
        warn_mode_accel_ratio=1.0,
    )
    elems_near = [(0, 0, 0), (1, 2, 1), (3, 0, 2), (5, 1, 2)]
    err_near, perp_near, _ = _fd_check_elements(mesh_near, rho_near, ts_sym, cfg_near, elems_near, eps=1e-5)
    assert err_near < 1e-5
    assert perp_near < 1e-9

    # Case C: exact repeated modes with ks_peak_disp objective
    obs = np.zeros(mesh_sym.n_dof, dtype=np.float64)
    obs[3 * mesh_sym.axis_B_nodes + 1] = 0.6 / mesh_sym.axis_B_nodes.size
    obs[3 * mesh_sym.axis_B_nodes + 2] = 0.8 / mesh_sym.axis_B_nodes.size
    cfg_sym_disp = ModalTransientAdjointConfig(
        n_modes=6,
        objective="ks_peak_disp",
        include_mode_acceleration=True,
        include_inertia=False,
        ks_kappa=8.0,
        ks_scale_ref=0.05,
        obs_dof_vector=obs,
        deg_eig_tol=1e-4,
        deg_reg_eps=1e-6,
        warn_mode_accel_ratio=1.0,
    )
    err_disp, perp_disp, _ = _fd_check_elements(
        mesh_sym, rho_sym, ts_sym, cfg_sym_disp, [(0, 0, 0), (2, 0, 2), (4, 1, 0)], eps=1e-5
    )
    assert err_disp < 1e-5
    assert perp_disp < 1e-9


@pytest.mark.cuda
def test_warp_cuda_modal_adjoint() -> None:
    """CUDA-only verification of Warp FP64 Tape parity against analytic backend."""
    import warp as wp

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA driver not available on this host.")

    n_m, n_t, dt = 6, 40, 0.002
    evals = np.array([1.2e3, 6.8e3, 1.9e4, 4.7e4, 1.1e5, 2.3e5], dtype=np.float64)
    t = np.arange(n_t, dtype=np.float64) * dt
    modal_forces = np.vstack([np.sin(2.0 * math.pi * (10.0 + 7.0 * k) * t) for k in range(n_m)])
    dJ_dq = np.vstack([np.cos(2.0 * math.pi * (6.0 + 3.0 * k) * t) for k in range(n_m)])

    q_an, bl_an, bp_an = newmark_modal_adjoint_backward(evals, modal_forces, dt, dJ_dq, zeta=0.03)
    q_cu, bl_cu, bp_cu = newmark_modal_adjoint_warp(evals, modal_forces, dt, dJ_dq, zeta=0.03, device="cuda")

    assert _max_rel_err(q_an, q_cu) < 1e-12
    assert _max_rel_err(bl_an, bl_cu) < 1e-12
    assert _max_rel_err(bp_an, bp_cu) < 1e-12


def test_design_problem_modal_adjoint_api_gradients_and_solve() -> None:
    """Verify DesignProblem check_gradients and 2-stage solve integration for modal_adjoint."""
    from wht_hto import DesignProblem, DynamicMBDLoadCase, MaterialConfig

    ts = _make_cantilever_ts(n_t=24, dt=0.002, include_inertia_signals=True)
    dyn_case = DynamicMBDLoadCase(
        name="LC_Dyn",
        timeseries=ts,
        damping_zeta=0.04,
        include_inertia=True,
        max_esl_cases=2,
    )
    prob = DesignProblem.from_box(
        nx=6,
        ny=3,
        nz=3,
        Lx=300.0,
        Ly=90.0,
        Lz=90.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    ).add_loadcase(dyn_case)

    cfg = ModalTransientAdjointConfig(
        n_modes=6,
        objective="time_integrated_energy",
        time_backend="analytic",
        include_mode_acceleration=True,
        include_inertia=True,
        damping_zeta=0.04,
        warn_mode_accel_ratio=1.0,
    )
    chk = prob.check_gradients(
        vol_frac=0.45,
        n_samples=4,
        eps=1e-5,
        dynamic_method="modal_adjoint",
        modal_adjoint_config=cfg,
    )
    assert chk["passed"], f"DesignProblem modal_adjoint check_gradients failed: {chk}"
    assert chk["max_rel_err"] < 1e-5

    res = prob.solve(
        vol_frac=0.45,
        n_iter=20,
        optimizer="oc",  # auto-promotes to nlopt_ccsaq under Beyond-ESL
        dynamic_method="modal_adjoint",
        modal_adjoint_config=cfg,
        two_stage_esl_warmstart=True,
        mma_obj_scale=1.0,
    )
    assert res.metadata["dynamic_method"] == "modal_adjoint"
    assert res.metadata["constraints"]["optimizer"] == "nlopt_ccsaq"
    assert res.metadata["two_stage_esl_warmstart"] is True
    assert res.metadata["time_backend_used"] == "analytic"
    assert len(res.audit_checks) == 5
    assert res.connectivity.hubs_connected_26
    assert res.compliance_history[-1] < res.compliance_history[0]
    assert abs(res.actual_vol_frac - 0.45) < 0.02
