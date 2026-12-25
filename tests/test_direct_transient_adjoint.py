"""Tests for Phase 5B direct 3D transient Newmark-beta adjoint solver and Revolve checkpointing."""
from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from wht_hto.dynamics.direct_transient_adjoint import (
    DirectTransientAdjointConfig,
    _build_inertia_nodal_moments,
    evaluate_direct_transient_objective_and_grad,
    revolve_schedule,
)
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.modal_dynamic import compute_rayleigh_damping
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import compute_dalembert_nodal_forces


@cache
def _optimal_revolve_advances(length: int, snaps: int) -> int:
    """Compute exact minimum forward advance steps from the binomial DP recurrence."""
    if length <= 1:
        return 0
    if snaps == 1:
        return (length - 1) * length // 2
    if snaps >= length - 1:
        return length - 1
    return min(
        k + _optimal_revolve_advances(length - k, snaps - 1) + _optimal_revolve_advances(k, snaps)
        for k in range(1, length)
    )


def _make_beam_mesh() -> StructuredHexMesh3D:
    """Create a compact 4x2x2 3D cantilever hexahedral mesh in mm-N-s-MPa-tonne."""
    return StructuredHexMesh3D(
        nx=4,
        ny=2,
        nz=2,
        Lx=200.0,
        Ly=60.0,
        Lz=60.0,
        E0=70000.0,
        nu=0.33,
        rho_mat=2.7e-9,
        e_min_ratio=1e-3,
    )


def _make_nonuniform_density(mesh: StructuredHexMesh3D) -> np.ndarray:
    """Build deterministic non-uniform density field away from the Pedersen cutoff (0.1)."""
    rho = np.linspace(0.32, 0.92, mesh.n_elems, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
    # Place one element firmly below pedersen_cutoff=0.1 to exercise both mass branches.
    rho[2, 1, 0] = 0.06
    return rho


def _make_6dof_timeseries(n_t: int = 30, dt: float = 2.0e-4, with_inertia: bool = False) -> MBDTimeSeries:
    """Build smooth deterministic 6-DoF transient excitation (optional body kinematics)."""
    t = np.arange(n_t, dtype=np.float64) * dt
    s1 = np.sin(2.0 * np.pi * 120.0 * t)
    c1 = np.cos(2.0 * np.pi * 85.0 * t)
    env = 1.0 - np.exp(-t / (3.0 * dt))

    force_B = np.column_stack([
        350.0 * env * c1,
        -1200.0 * env * (0.4 + 0.6 * s1),
        900.0 * env * np.sin(2.0 * np.pi * 165.0 * t + 0.3),
    ])
    moment_B = np.column_stack([
        4500.0 * env * s1,
        -3200.0 * env * c1,
        6000.0 * env * (0.5 + 0.5 * s1),
    ])

    if with_inertia:
        a_G_B = np.column_stack([
            1.8e4 * env * s1,
            -2.6e4 * env * (0.3 + 0.7 * c1),
            1.4e4 * env * np.sin(2.0 * np.pi * 140.0 * t + 0.4),
        ])
        omega_B = np.column_stack([
            18.0 * env * c1,
            -14.0 * env * s1,
            22.0 * env * (0.5 + 0.5 * np.sin(2.0 * np.pi * 95.0 * t)),
        ])
        alpha_B = np.column_stack([
            9.5e2 * env * s1,
            -1.2e3 * env * c1,
            1.5e3 * env * np.cos(2.0 * np.pi * 110.0 * t + 0.2),
        ])
        gravity_B = np.tile(np.array([0.0, -9810.0, 0.0], dtype=np.float64), (n_t, 1))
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


def _fixed_rayleigh_for(mesh: StructuredHexMesh3D, rho_3d: np.ndarray, zeta: float = 0.04) -> tuple[float, float]:
    """Compute deterministic fixed Rayleigh coefficients from the nominal design for FD checks."""
    fixed_dofs = np.unique(np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)]))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    rng_state = np.random.get_state()
    try:
        np.random.seed(0)
        omegas, _, _ = compute_structural_eigenmodes(mesh, rho_3d, free_dofs, n_modes=2, penal=3.0)
    finally:
        np.random.set_state(rng_state)
    f1 = float(omegas[0] / (2.0 * np.pi))
    f2 = float(omegas[1] / (2.0 * np.pi))
    return compute_rayleigh_damping(f1, f2, zeta=zeta)


def _verify_central_fd(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    ts: MBDTimeSeries,
    cfg: DirectTransientAdjointConfig,
    *,
    eps: float = 1e-4,
    tol: float = 1e-5,
) -> float:
    """Verify full-field element-wise gradient against 4th-order Richardson central FD.

    Combines central differences at ``eps`` and ``2*eps`` via ``(4*D(eps) - D(2*eps)) / 3``
    so both ``O(eps^2)`` truncation (sixth-order Pedersen mass branch at ``rho=0.06``)
    and FP64 cancellation noise amplified by Newmark ``a0 = 4/dt^2`` remain well below ``tol``.
    """
    res = evaluate_direct_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg
    )
    assert res.grad_rho_3d.shape == (mesh.nx, mesh.ny, mesh.nz)
    assert res.grad_rho_3d.dtype == np.float64
    assert np.all(np.isfinite(res.grad_rho_3d))

    # Use full-storage forward evaluation for FD perturbations to keep FD fast and exact.
    cfg_eval = DirectTransientAdjointConfig(
        objective=cfg.objective,
        rayleigh_alpha=cfg.rayleigh_alpha,
        rayleigh_beta=cfg.rayleigh_beta,
        damping_zeta=cfg.damping_zeta,
        include_inertia=cfg.include_inertia,
        use_checkpointing=False,
        n_checkpoints=cfg.n_checkpoints,
        ks_kappa=cfg.ks_kappa,
        ks_scale_ref=cfg.ks_scale_ref,
        pedersen_cutoff=cfg.pedersen_cutoff,
    )

    grad_ad = res.grad_rho_3d.ravel()
    rho_flat = rho_3d.ravel()

    def _central_diff(step: float) -> np.ndarray:
        out = np.zeros_like(grad_ad)
        for e in range(mesh.n_elems):
            rho_p = rho_flat.copy()
            rho_m = rho_flat.copy()
            rho_p[e] += step
            rho_m[e] -= step
            jp = evaluate_direct_transient_objective_and_grad(
                mesh, rho_p.reshape(rho_3d.shape), mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg_eval
            ).objective_value
            jm = evaluate_direct_transient_objective_and_grad(
                mesh, rho_m.reshape(rho_3d.shape), mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg_eval
            ).objective_value
            out[e] = (jp - jm) / (2.0 * step)
        return out

    grad_fd = (4.0 * _central_diff(eps) - _central_diff(2.0 * eps)) / 3.0

    denom = np.maximum(np.maximum(np.abs(grad_fd), np.abs(grad_ad)), 1e-12 * float(np.max(np.abs(grad_fd))))
    max_rel_err = float(np.max(np.abs(grad_ad - grad_fd) / denom))
    assert max_rel_err < tol, (
        f"FD mismatch for objective={cfg.objective}, inertia={cfg.include_inertia}: "
        f"max_rel_err={max_rel_err:.3e}, grad_ad={grad_ad}, grad_fd={grad_fd}"
    )
    return max_rel_err


@pytest.mark.parametrize(
    ("n_steps", "n_snaps"),
    [(1, 1), (2, 1), (10, 10), (10, 15), (10, 1), (25, 4), (100, 8)],
)
def test_revolve_schedule_invariants(n_steps: int, n_snaps: int) -> None:
    """Verify slot safety, store-before-restore, exact reverse order, and DP optimality."""
    sched = revolve_schedule(n_steps, n_snaps)
    slots: dict[int, int] = {}
    cur_step = 0
    reversed_steps: list[int] = []
    n_advances = 0

    for op, arg1, arg2 in sched:
        if op == "store":
            assert 0 <= arg1 < n_snaps
            assert cur_step == arg2
            slots[arg1] = arg2
        elif op == "advance":
            assert cur_step == arg1
            assert arg2 > arg1
            assert arg2 < n_steps
            n_advances += arg2 - arg1
            cur_step = arg2
        elif op == "restore":
            assert arg1 in slots
            assert slots[arg1] == arg2
            cur_step = arg2
        elif op == "reverse":
            assert arg1 == arg2
            assert cur_step == arg1
            reversed_steps.append(arg1)
        else:
            pytest.fail(f"Unexpected Revolve action: {(op, arg1, arg2)}")

    assert reversed_steps == list(range(n_steps - 1, -1, -1))
    assert n_advances == _optimal_revolve_advances(n_steps, n_snaps)


def test_revolve_checkpointing_matches_full_storage() -> None:
    """Checkpointed adjoint must match full-storage adjoint to machine precision."""
    mesh = _make_beam_mesh()
    rho_3d = _make_nonuniform_density(mesh)
    ts = _make_6dof_timeseries(n_t=30, dt=2.0e-4, with_inertia=True)
    alpha_r, beta_r = _fixed_rayleigh_for(mesh, rho_3d, zeta=0.04)

    cfg_full = DirectTransientAdjointConfig(
        objective="time_integrated_energy",
        rayleigh_alpha=alpha_r,
        rayleigh_beta=beta_r,
        include_inertia=True,
        use_checkpointing=False,
    )
    cfg_ckpt = DirectTransientAdjointConfig(
        objective="time_integrated_energy",
        rayleigh_alpha=alpha_r,
        rayleigh_beta=beta_r,
        include_inertia=True,
        use_checkpointing=True,
        n_checkpoints=4,
    )
    cfg_wide = DirectTransientAdjointConfig(
        objective="time_integrated_energy",
        rayleigh_alpha=alpha_r,
        rayleigh_beta=beta_r,
        include_inertia=True,
        use_checkpointing=True,
        n_checkpoints=30,
    )

    res_full = evaluate_direct_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg_full
    )
    res_ckpt = evaluate_direct_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg_ckpt
    )
    res_wide = evaluate_direct_transient_objective_and_grad(
        mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts, config=cfg_wide
    )

    obj_rel_err = abs(res_ckpt.objective_value - res_full.objective_value) / max(
        abs(res_full.objective_value), 1e-30
    )
    grad_rel_err = float(
        np.linalg.norm(res_ckpt.grad_rho_3d - res_full.grad_rho_3d)
        / max(float(np.linalg.norm(res_full.grad_rho_3d)), 1e-30)
    )
    ts_rel_err = float(
        np.linalg.norm(res_ckpt.U_dyn_timeseries - res_full.U_dyn_timeseries)
        / max(float(np.linalg.norm(res_full.U_dyn_timeseries)), 1e-30)
    )

    assert obj_rel_err < 1e-12
    assert grad_rel_err < 1e-12
    assert ts_rel_err < 1e-14
    assert res_ckpt.memory_saved_ratio > 0.8
    assert res_ckpt.n_recomputations == _optimal_revolve_advances(30, 4)
    assert res_full.n_recomputations == 0
    assert res_full.memory_saved_ratio == 0.0
    assert res_wide.n_recomputations == 0
    assert res_wide.memory_saved_ratio == 0.0
    assert np.allclose(res_wide.grad_rho_3d, res_full.grad_rho_3d, rtol=1e-12, atol=1e-14)


def test_direct_transient_adjoint_fd_energy_ks_compliance() -> None:
    """Central FD verification for all three objectives with fixed Rayleigh damping."""
    mesh = _make_beam_mesh()
    rho_3d = _make_nonuniform_density(mesh)
    ts = _make_6dof_timeseries(n_t=24, dt=2.0e-4, with_inertia=False)
    alpha_r, beta_r = _fixed_rayleigh_for(mesh, rho_3d, zeta=0.04)

    ref_res = evaluate_direct_transient_objective_and_grad(
        mesh,
        rho_3d,
        mesh.axis_B_nodes,
        mesh.axis_A_nodes,
        ts,
        config=DirectTransientAdjointConfig(
            objective="time_integrated_energy",
            rayleigh_alpha=alpha_r,
            rayleigh_beta=beta_r,
            include_inertia=False,
            use_checkpointing=False,
        ),
    )
    ks_scale_ref = max(ref_res.U_dyn_max, 1e-12)

    for obj, scale_ref in (
        ("time_integrated_energy", None),
        ("ks_peak_energy", ks_scale_ref),
        ("time_integrated_compliance", None),
    ):
        cfg = DirectTransientAdjointConfig(
            objective=obj,  # type: ignore[arg-type]
            rayleigh_alpha=alpha_r,
            rayleigh_beta=beta_r,
            include_inertia=False,
            use_checkpointing=True,
            n_checkpoints=5,
            ks_kappa=12.0,
            ks_scale_ref=scale_ref,
        )
        _verify_central_fd(mesh, rho_3d, ts, cfg, eps=1e-4, tol=1e-5)


def test_direct_transient_adjoint_fd_with_inertia_com_shift() -> None:
    """Central FD verification with 6-DoF load + nonzero a_G, omega, alpha, g and COM shift."""
    mesh = _make_beam_mesh()
    rho_3d = _make_nonuniform_density(mesh)
    ts = _make_6dof_timeseries(n_t=24, dt=2.0e-4, with_inertia=True)
    alpha_r, beta_r = _fixed_rayleigh_for(mesh, rho_3d, zeta=0.04)

    # Cross-check O(n_nodes) inertia moment evaluator against compute_dalembert_nodal_forces.
    m_node, mr_node = _build_inertia_nodal_moments(mesh, rho_3d.ravel())
    for idx in (0, 7, 15, 23):
        f_ref = compute_dalembert_nodal_forces(
            mesh, rho_3d, ts.a_G_B[idx], ts.omega_B[idx], ts.alpha_B[idx], ts.gravity_B[idx], com_B=None
        )
        f_fast = (
            -m_node[:, None] * (ts.a_G_B[idx] - ts.gravity_B[idx])[None, :]
            - np.cross(ts.alpha_B[idx][None, :], mr_node)
            - np.cross(ts.omega_B[idx][None, :], np.cross(ts.omega_B[idx][None, :], mr_node))
        ).ravel()
        rel = float(np.linalg.norm(f_fast - f_ref) / max(float(np.linalg.norm(f_ref)), 1e-30))
        assert rel < 1e-13

    ref_res = evaluate_direct_transient_objective_and_grad(
        mesh,
        rho_3d,
        mesh.axis_B_nodes,
        mesh.axis_A_nodes,
        ts,
        config=DirectTransientAdjointConfig(
            objective="time_integrated_energy",
            rayleigh_alpha=alpha_r,
            rayleigh_beta=beta_r,
            include_inertia=True,
            use_checkpointing=False,
        ),
    )
    ks_scale_ref = max(ref_res.U_dyn_max, 1e-12)

    for obj, scale_ref in (
        ("time_integrated_energy", None),
        ("ks_peak_energy", ks_scale_ref),
        ("time_integrated_compliance", None),
    ):
        cfg = DirectTransientAdjointConfig(
            objective=obj,  # type: ignore[arg-type]
            rayleigh_alpha=alpha_r,
            rayleigh_beta=beta_r,
            include_inertia=True,
            use_checkpointing=True,
            n_checkpoints=5,
            ks_kappa=12.0,
            ks_scale_ref=scale_ref,
        )
        _verify_central_fd(mesh, rho_3d, ts, cfg, eps=1e-4, tol=1e-5)


def test_direct_transient_auto_rayleigh_and_validation() -> None:
    """Verify automatic Rayleigh damping resolution and strict input validation."""
    mesh = _make_beam_mesh()
    rho_3d = _make_nonuniform_density(mesh)
    ts = _make_6dof_timeseries(n_t=12, dt=2.0e-4, with_inertia=False)

    alpha_exp, beta_exp = _fixed_rayleigh_for(mesh, rho_3d, zeta=0.03)
    res = evaluate_direct_transient_objective_and_grad(
        mesh,
        rho_3d,
        mesh.axis_B_nodes,
        mesh.axis_A_nodes,
        ts,
        config=DirectTransientAdjointConfig(damping_zeta=0.03, include_inertia=False),
    )
    assert np.isclose(res.rayleigh_alpha_used, alpha_exp, rtol=1e-12)
    assert np.isclose(res.rayleigh_beta_used, beta_exp, rtol=1e-12)
    assert res.objective_value > 0.0
    assert res.peak_disp_mm > 0.0
    assert np.all(np.isfinite(res.grad_rho_3d))

    with pytest.raises(ValueError, match="n_steps"):
        revolve_schedule(0, 4)
    with pytest.raises(ValueError, match="n_snaps"):
        revolve_schedule(10, 0)
    with pytest.raises(ValueError, match="Unsupported objective"):
        evaluate_direct_transient_objective_and_grad(
            mesh,
            rho_3d,
            mesh.axis_B_nodes,
            mesh.axis_A_nodes,
            ts,
            config=DirectTransientAdjointConfig(objective="invalid"),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_direct_transient_objective_and_grad(
            mesh,
            rho_3d,
            mesh.axis_B_nodes,
            mesh.axis_A_nodes,
            ts,
            config=DirectTransientAdjointConfig(rayleigh_alpha=-1.0),
        )
    ts_bad = MBDTimeSeries(
        t=np.zeros(12, dtype=np.float64),
        force_B=ts.force_B,
        moment_B=ts.moment_B,
        a_G_B=ts.a_G_B,
        omega_B=ts.omega_B,
        alpha_B=ts.alpha_B,
        gravity_B=ts.gravity_B,
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_direct_transient_objective_and_grad(
            mesh, rho_3d, mesh.axis_B_nodes, mesh.axis_A_nodes, ts_bad
        )


def test_direct_matches_modal_near_full_spectrum() -> None:
    """Direct 3D adjoint matches Modal adjoint (106/108 modes + Mode-Accel) under Rayleigh damping."""
    from wht_hto.dynamics.modal_transient_adjoint import (
        ModalTransientAdjointConfig,
        evaluate_modal_transient_objective_and_grad,
    )

    mesh = _make_beam_mesh()
    rho_3d = _make_nonuniform_density(mesh)
    ts = _make_6dof_timeseries(n_t=20, dt=2.0e-4, with_inertia=True)
    alpha_r, beta_r = _fixed_rayleigh_for(mesh, rho_3d, zeta=0.04)

    fixed_dofs = np.unique(np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)]))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    n_free = int(np.sum(free_mask))

    for obj in ("time_integrated_energy", "time_integrated_compliance", "ks_peak_energy"):
        m_res = evaluate_modal_transient_objective_and_grad(
            mesh,
            rho_3d,
            mesh.axis_B_nodes,
            mesh.axis_A_nodes,
            ts,
            ModalTransientAdjointConfig(
                n_modes=n_free,
                objective=obj,  # type: ignore[arg-type]
                damping_mode="rayleigh",
                rayleigh_alpha=alpha_r,
                rayleigh_beta=beta_r,
                include_inertia=True,
                include_mode_acceleration=True,
                ks_kappa=12.0,
                ks_scale_ref=10.0,
                warn_mode_accel_ratio=1.0,
            ),
        )
        d_res = evaluate_direct_transient_objective_and_grad(
            mesh,
            rho_3d,
            mesh.axis_B_nodes,
            mesh.axis_A_nodes,
            ts,
            DirectTransientAdjointConfig(
                objective=obj,  # type: ignore[arg-type]
                rayleigh_alpha=alpha_r,
                rayleigh_beta=beta_r,
                include_inertia=True,
                use_checkpointing=True,
                n_checkpoints=5,
                ks_kappa=12.0,
                ks_scale_ref=10.0,
            ),
        )
        obj_rel = abs(m_res.objective_value - d_res.objective_value) / max(abs(d_res.objective_value), 1e-30)
        grad_rel = float(
            np.linalg.norm(m_res.grad_rho_3d - d_res.grad_rho_3d)
            / max(float(np.linalg.norm(d_res.grad_rho_3d)), 1e-30)
        )
        assert obj_rel < 1e-6, f"{obj}: obj_rel={obj_rel:.3e}"
        assert grad_rel < 1e-6, f"{obj}: grad_rel={grad_rel:.3e}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
