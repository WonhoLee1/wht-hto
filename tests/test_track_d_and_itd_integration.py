"""Integration tests for Track D Predict-and-Correct, +ITD BC in DesignProblem,
6-point Stage 0 safety router advisories, and Studio v4.0 API wiring.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

from wht_hto import (
    AUTO_HIDENN_PCG_MIN_DOF,
    AffineLoadTerm4D,
    AffineTerm4D,
    CHiDeNNTDSolver3D,
    DesignProblem,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    INNTDParametricSurrogate,
    build_itd_blending_from_fixed_dofs,
    compute_topology_iou,
    predict_and_correct_pcg,
    solve_itd_blended_pcg,
    solve_parametric_chidenn_td_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.mbd.enforced_motion import solve_with_enforced_displacement

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_tip_load(mesh: StructuredHexMesh3D, fz: float = -1000.0) -> np.ndarray:
    """Distribute a vertical tip force evenly across the ``x = Lx`` face."""
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f[3 * tip_nodes + 2] = float(fz) / float(tip_nodes.size)
    return f


def _make_fixed_x0_dofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    """Return all DOFs on the ``x = 0`` plane."""
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    return np.sort(np.concatenate([3 * x0_nodes + d for d in range(3)]))


def test_track_d_predict_and_correct_track_b_id_vs_ood() -> None:
    """Track B ID query passes gate (0 PCG iters); perturbed/OOD query triggers PCG correction."""
    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=60.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.33)
    solver = CHiDeNNTDSolver3D(
        nx=6, ny=2, nz=2, Lx=60.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.33, use_chidenn=False
    )
    f_glob = _make_tip_load(mesh, fz=-500.0)
    fixed_dofs = _make_fixed_x0_dofs(mesh)
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    e_knots = np.array([50_000.0, 70_000.0, 90_000.0], dtype=np.float64)
    rho_ones = np.ones((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
    K_base = mesh.assemble_K(rho_ones, penal=1.0)[free_dofs][:, free_dofs].tocsc()
    u_base = np.zeros(mesh.n_dof, dtype=np.float64)
    u_base[free_dofs] = spsolve(K_base, f_glob[free_dofs])

    snaps = np.stack([(70_000.0 / e_v) * u_base for e_v in e_knots], axis=0)
    surrogate = INNTDParametricSurrogate().fit(
        [e_knots], snaps, interp_kind="chidenn_1d", energy_tol=1e-12
    )

    # 1. In-distribution query (exact knot E=70 GPa) -> residual gate passes, 0 PCG iters
    e_id = np.full((mesh.nx, mesh.ny, mesh.nz), 70_000.0, dtype=np.float64)
    res_id = predict_and_correct_pcg(
        surrogate,
        [70_000.0],
        solver,
        e_id,
        f_glob,
        fixed_dofs=fixed_dofs,
        residual_tol=1e-3,
        pcg_tol=1e-8,
    )
    assert res_id.predictor_kind == "track_b_inn_td"
    assert res_id.gate_passed is True
    assert res_id.corrected is False
    assert res_id.corrector_kind == "none"
    assert res_id.pcg_iters == 0
    assert res_id.rel_res_before < 1e-10
    assert res_id.bc_leakage_after == 0.0

    # 2. Out-of-distribution heterogeneous stiffness -> gate trips, hidenn_pcg corrects cleanly
    e_ood = np.full((mesh.nx, mesh.ny, mesh.nz), 70_000.0, dtype=np.float64)
    e_ood[2:4, :, :] = 15_000.0
    res_ood = predict_and_correct_pcg(
        surrogate,
        [70_000.0],
        solver,
        e_ood,
        f_glob,
        fixed_dofs=fixed_dofs,
        residual_tol=1e-3,
        pcg_tol=1e-7,
    )
    assert res_ood.gate_passed is False
    assert res_ood.corrected is True
    assert res_ood.corrector_kind == "hidenn_pcg"
    assert res_ood.pcg_iters > 0
    assert res_ood.rel_res_after < 1e-6
    assert res_ood.rel_res_after < res_ood.rel_res_before
    assert res_ood.bc_leakage_after == 0.0


def test_track_d_predict_and_correct_track_c_4d_and_itd() -> None:
    """Track D works with ParametricSolution4D (Track C) and +ITD blended PCG corrector."""
    mesh = StructuredHexMesh3D(nx=5, ny=2, nz=2, Lx=50.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.33)
    solver = CHiDeNNTDSolver3D(nx=5, ny=2, nz=2, Lx=50.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.33)
    e_ref = np.full((mesh.nx, mesh.ny, mesh.nz), 70_000.0, dtype=np.float64)
    op = solver.build_separated_operator(e_ref, rank_rho=2, max_rank=4, n_als_cp=5)
    f_glob = _make_tip_load(mesh, fz=-400.0)
    theta_knots = np.array([0.8, 1.0, 1.2], dtype=np.float64)

    sol_4d = solve_parametric_chidenn_td_4d(
        terms=[AffineTerm4D(op_3d=op, coeff_fn=lambda th: th)],
        load_terms=[AffineLoadTerm4D(f_glob=f_glob, coeff_fn=lambda th: np.ones_like(th))],
        theta_knots=theta_knots,
        max_modes=6,
        n_als=3,
        fixed_x_nodes=(0,),
    )

    fixed_dofs = _make_fixed_x0_dofs(mesh)
    blending = build_itd_blending_from_fixed_dofs(
        fixed_dofs,
        mesh.nnx,
        mesh.nny,
        mesh.nnz,
        mesh.coords,
        delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
        profile="tanh",
    )
    # Use a perturbed stiffness so correction is guaranteed to fire via +ITD PCG.
    e_perturbed = e_ref.copy()
    e_perturbed[1:3, :, :] = 35_000.0
    res = predict_and_correct_pcg(
        sol_4d,
        [1.05],
        solver,
        e_perturbed,
        f_glob,
        blending=blending,
        residual_tol=1e-4,
        pcg_tol=1e-7,
    )
    assert res.predictor_kind == "track_c_4d"
    assert res.corrected is True
    assert res.corrector_kind == "itd_blended_pcg"
    assert res.pcg_iters > 0
    assert res.rel_res_after < 1e-6
    assert res.bc_leakage_after == 0.0


def test_design_problem_use_itd_bc_roller_and_spcd_parity() -> None:
    """DesignProblem.solve(..., use_itd_bc=True) matches fem_3d for roller and SPCD cases with 0.0 BC leakage."""
    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    # Roller-style non-uniform fixed_dofs: fix u_x on x=0, u_z on bottom edge of x=0, u_y at one anchor node.
    z_min_x0 = x0_nodes[np.isclose(mesh.coords[x0_nodes, 2], mesh.coords[:, 2].min())]
    roller_dofs = np.unique(
        np.concatenate([3 * x0_nodes + 0, 3 * z_min_x0 + 2, np.array([3 * int(z_min_x0[0]) + 1], dtype=np.int64)])
    )

    # (a) Roller + force loadcase
    prob_r = DesignProblem(mesh, fixed_nodes=x0_nodes, load_nodes=tip_nodes, fixed_dofs=roller_dofs)
    prob_r.add_loadcase(ForceLoadCase(name="RollerFz", force_N=(0.0, 0.0, -500.0)))
    res_fem_r = prob_r.solve(vol_frac=0.45, n_iter=2, solver_mode="fem_3d", optimizer="oc")
    res_itd_r = prob_r.solve(vol_frac=0.45, n_iter=2, solver_mode="hidenn_pcg", use_itd_bc=True, optimizer="oc")

    assert res_itd_r.metadata["use_itd_bc"] is True
    assert res_itd_r.metadata["itd_bc_leakage"] == 0.0
    assert len(res_itd_r.audit_checks) == 5
    rel_c_r = abs(res_itd_r.compliance_history[0] - res_fem_r.compliance_history[0]) / max(
        abs(res_fem_r.compliance_history[0]), 1e-12
    )
    assert rel_c_r < 1e-4

    # (b) Enforced displacement (SPCD) loadcase
    prob_s = DesignProblem(mesh, fixed_nodes=x0_nodes, load_nodes=tip_nodes)
    prob_s.add_loadcase(EnforcedMotionLoadCase(name="TipSPCD", disp_mm=(0.0, 0.0, -0.5)))
    res_fem_s = prob_s.solve(vol_frac=0.45, n_iter=2, solver_mode="fem_3d", optimizer="oc")
    res_itd_s = prob_s.solve(vol_frac=0.45, n_iter=2, solver_mode="hidenn_pcg", use_itd_bc=True, optimizer="oc")

    assert res_itd_s.metadata["use_itd_bc"] is True
    assert res_itd_s.metadata["itd_bc_leakage"] == 0.0
    assert len(res_itd_s.audit_checks) == 5
    rel_c_s = abs(res_itd_s.compliance_history[0] - res_fem_s.compliance_history[0]) / max(
        abs(res_fem_s.compliance_history[0]), 1e-12
    )
    assert rel_c_s < 1e-4


def test_stage0_6point_router_advisories() -> None:
    """Empirical Stage 0 safety advisories trigger deterministically without altering len(audit_checks)==5."""
    mesh_inc = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=60.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.49)
    prob_inc = DesignProblem(mesh_inc)
    prob_inc.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -200.0)))

    r1 = prob_inc.solve(vol_frac=0.45, n_iter=1, solver_mode="fem_3d", optimizer="oc")
    codes_1 = {a["code"] for a in r1.metadata["router_advisories"]}
    assert "R01_NEAR_INCOMPRESSIBLE" in codes_1
    assert len(r1.audit_checks) == 5

    r2 = prob_inc.solve(
        vol_frac=0.45,
        n_iter=1,
        solver_mode="hidenn_td",
        inn_enhanced=False,
        pgd_n_modes=4,
        pgd_n_als=2,
        optimizer="oc",
        warm_start_rho=r1.rho_3d,
    )
    codes_2 = {a["code"] for a in r2.metadata["router_advisories"]}
    assert "R02_HIGH_CONTRAST_TD_NO_INN" in codes_2
    assert "R06_NO_PURE_ZEROSHOT" in codes_2
    assert len(r2.audit_checks) == 5

    r3 = prob_inc.solve(
        vol_frac=0.45,
        n_iter=1,
        solver_mode="hidenn_pcg",
        use_itd_bc=True,
        max_stress_mpa=250.0,
        min_freq_hz=10.0,
        optimizer="nlopt_ccsaq",
    )
    codes_3 = {a["code"] for a in r3.metadata["router_advisories"]}
    assert "R03_CURVED_THIN_ITD_STRESS" in codes_3
    assert "R04_MODAL_CERTIFICATION_GATE" in codes_3
    assert len(r3.audit_checks) == 5


def test_studio_api_use_itd_bc_and_router_advisories() -> None:
    """app.server.run_optimization accepts use_itd_bc=True and surfaces router_advisories & leakage in solver_info."""
    from app.server import RunJobRequest, _execute_request_core

    req = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=3,
        nz=3,
        n_iter=2,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        use_itd_bc=True,
    )
    payload, res_obj, _ = _execute_request_core(req)
    si = payload["solver_info"]
    assert si["use_itd_bc"] is True
    assert si["itd_bc_leakage"] == 0.0
    assert isinstance(si["router_advisories"], list)
    assert res_obj.metadata["use_itd_bc"] is True
    assert len(payload["audit_checks"]) == 5


def test_itd_blended_pcg_true_deflation_reduces_iters_and_zero_leakage() -> None:
    """True A-orthogonal Deflated PCG in +ITD cuts PCG iterations with 0.0 BC leakage."""
    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e_3d = np.full((8, 3, 3), 70_000.0, dtype=np.float64)
    f_glob = _make_tip_load(mesh, fz=-1000.0)
    fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fixed_dofs = np.sort(np.concatenate([3 * fixed_nodes + 0, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2]))
    blend = build_itd_blending_from_fixed_dofs(
        fixed_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, profile="tanh"
    )
    sol_base = solve_itd_blended_pcg(td, e_3d, f_glob, blend, pcg_tol=1e-12, max_pcg_iter=600)
    u_exact = sol_base.reconstruct_u_glob()
    mask_c = blend.phi_3d.ravel() <= 0.0

    # (a) Exact-span deflation basis converges in 0 PCG iterations with 0.0 BC leakage.
    sol_zero = solve_itd_blended_pcg(
        td,
        e_3d,
        f_glob,
        blend,
        pcg_tol=1e-9,
        max_pcg_iter=600,
        deflation_basis=u_exact[None, :],
        deflation_accept_tol=1e-6,
    )
    assert sol_zero.pcg_iters == 0
    assert sol_zero.pcg_rel_res < 1e-10
    assert float(np.max(np.abs(sol_zero.reconstruct_u_glob()[mask_c]))) == 0.0

    # (b) Non-zero SPCD (g != 0) with deflation basis keeps 0.0 leakage and matches FEM.
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    spcd_dofs = 3 * tip_nodes + 2
    spcd_vals = np.full(tip_nodes.size, -0.5, dtype=np.float64)
    spcd_map = {int(d): float(v) for d, v in zip(spcd_dofs, spcd_vals)}
    all_fixed = np.unique(np.concatenate([fixed_dofs, spcd_dofs]))
    all_fixed_vals = np.array([spcd_map.get(int(d), 0.0) for d in all_fixed], dtype=np.float64)
    blend_spcd = build_itd_blending_from_fixed_dofs(
        fixed_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, spcd_values=spcd_map, profile="tanh"
    )
    sol_spcd_ref = solve_itd_blended_pcg(td, e_3d, np.zeros(mesh.n_dof), blend_spcd, pcg_tol=1e-12, max_pcg_iter=600)
    k_mat = mesh.assemble_K(np.ones((8, 3, 3), dtype=np.float64), penal=3.0)
    u_fem_spcd, _ = solve_with_enforced_displacement(k_mat, np.zeros(mesh.n_dof), all_fixed, all_fixed_vals)
    # Homogeneous basis v = u - g = phi * u_tilde satisfies the deflation contract.
    g_spcd = blend_spcd.lift_g_3d.ravel()
    v_spcd_hom = sol_spcd_ref.reconstruct_u_glob() - g_spcd
    sol_spcd_defl = solve_itd_blended_pcg(
        td,
        e_3d,
        np.zeros(mesh.n_dof),
        blend_spcd,
        pcg_tol=1e-9,
        max_pcg_iter=600,
        deflation_basis=v_spcd_hom[None, :],
        deflation_accept_tol=1e-6,
    )
    u_spcd = sol_spcd_defl.reconstruct_u_glob()
    mc_spcd = blend_spcd.phi_3d.ravel() <= 0.0
    assert sol_spcd_defl.pcg_iters == 0
    assert float(np.max(np.abs(u_spcd[mc_spcd] - g_spcd[mc_spcd]))) == 0.0
    e_fem_s = float(u_fem_spcd @ (k_mat @ u_fem_spcd))
    e_itd_s = float(u_spcd @ (k_mat @ u_spcd))
    assert abs(e_itd_s - e_fem_s) / max(abs(e_fem_s), 1e-12) < 1e-6

    # (b2) Edge-case guards: rank-deficient basis & tiny positive phi (~1e-200) must stay finite.
    sol_rank = solve_itd_blended_pcg(
        td,
        e_3d,
        f_glob,
        blend,
        pcg_tol=1e-9,
        max_pcg_iter=600,
        deflation_basis=np.vstack([u_exact, u_exact]),
        deflation_accept_tol=1e-6,
    )
    assert sol_rank.pcg_iters == 0
    assert np.all(np.isfinite(sol_rank.reconstruct_u_glob()))

    phi_tiny = blend.phi_3d.copy()
    free_idx = int(np.flatnonzero(phi_tiny.ravel() > 0.0)[0])
    phi_tiny.ravel()[free_idx] = 1e-200
    from wht_hto.solvers.itd_sdf_blending import ITDBlendingField

    blend_tiny = ITDBlendingField(
        phi_3d=phi_tiny, lift_g_3d=blend.lift_g_3d.copy(), delta_mm=blend.delta_mm, profile="tanh"
    )
    sol_tiny = solve_itd_blended_pcg(
        td,
        e_3d,
        f_glob,
        blend_tiny,
        pcg_tol=1e-6,
        max_pcg_iter=600,
        deflation_basis=u_exact[None, :],
        deflation_accept_tol=1e-3,
    )
    assert np.all(np.isfinite(sol_tiny.reconstruct_u_glob()))
    assert float(np.max(np.abs(sol_tiny.reconstruct_u_glob()[mask_c]))) == 0.0

    # (c) Multi-iteration roller TO: use_rb_recycle=True strictly cuts total_pcg_iters with exact topology.
    m12 = StructuredHexMesh3D(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    x0_12 = np.flatnonzero(np.isclose(m12.coords[:, 0], 0.0))
    tip_12 = np.flatnonzero(np.isclose(m12.coords[:, 0], m12.Lx))
    zmin_x0 = x0_12[np.isclose(m12.coords[x0_12, 2], m12.coords[:, 2].min())]
    roller_12 = np.unique(
        np.concatenate([3 * x0_12 + 0, 3 * zmin_x0 + 2, np.array([3 * int(zmin_x0[0]) + 1], dtype=np.int64)])
    )

    def _make_roller() -> DesignProblem:
        return DesignProblem(m12, fixed_nodes=x0_12, load_nodes=tip_12, fixed_dofs=roller_12).add_loadcase(
            ForceLoadCase(name="RollerTip", force_N=(0.0, 0.0, -800.0))
        )

    res_no_rb = _make_roller().solve(
        vol_frac=0.45, n_iter=12, optimizer="oc", solver_mode="hidenn_pcg", use_itd_bc=True, use_rb_recycle=False
    )
    res_rb = _make_roller().solve(
        vol_frac=0.45,
        n_iter=12,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        use_itd_bc=True,
        use_rb_recycle=True,
        rb_max_basis=8,
        rb_tol=1e-3,
    )
    assert res_rb.metadata["use_rb_recycle"] is True
    assert res_rb.metadata["itd_bc_leakage"] == 0.0
    assert res_rb.metadata["total_pcg_iters"] < res_no_rb.metadata["total_pcg_iters"]
    assert compute_topology_iou(res_rb.rho_3d, res_no_rb.rho_3d) >= 0.98
    c0 = float(res_no_rb.compliance_history[-1])
    c1 = float(res_rb.compliance_history[-1])
    assert abs(c1 - c0) / max(abs(c0), 1e-12) < 0.005


def test_solver_mode_auto_crossover_6000_dof_and_guards() -> None:
    """solver_mode='auto' switches to hidenn_pcg + RB recycling at >= 6,000 DoF with direct-LU guards."""
    assert AUTO_HIDENN_PCG_MIN_DOF == 6_000

    # Small mesh (432 DoF) stays on fem_3d with RB recycling off.
    p_small = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0))
    )
    r_small = p_small.solve(vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc")
    assert r_small.metadata["effective_solver"] == "fem_3d"
    assert r_small.metadata["use_rb_recycle"] is False
    assert r_small.metadata["auto_crossover_dof"] == 6_000

    # Medium mesh (20x10x10 => 7,623 DoF) switches to hidenn_pcg + RB recycling automatically.
    def _make_med() -> DesignProblem:
        return DesignProblem.from_box(nx=20, ny=10, nz=10, Lx=200.0, Ly=100.0, Lz=100.0).add_loadcase(
            ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0))
        )

    r_auto = _make_med().solve(vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc")
    r_fem = _make_med().solve(vol_frac=0.45, n_iter=2, solver_mode="fem_3d", optimizer="oc")
    assert r_auto.metadata["effective_solver"] == "hidenn_pcg"
    assert r_auto.metadata["use_rb_recycle"] is True
    assert r_auto.metadata["auto_crossover_dof"] == 6_000
    c_auto = float(r_auto.compliance_history[0])
    c_fem = float(r_fem.compliance_history[0])
    assert abs(c_auto - c_fem) / max(abs(c_fem), 1e-12) < 1e-4

    # Direct-LU guard: NLopt with stress constraint keeps fem_3d (avoids duplicate LU + PCG).
    r_guard = _make_med().solve(
        vol_frac=0.45, n_iter=1, solver_mode="auto", optimizer="nlopt_mma", max_stress_mpa=250.0
    )
    assert r_guard.metadata["effective_solver"] == "fem_3d"
    assert r_guard.metadata["use_rb_recycle"] is False

    # Explicit use_rb_recycle=False is strictly respected even when auto chooses hidenn_pcg.
    r_explicit_off = _make_med().solve(
        vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc", use_rb_recycle=False
    )
    assert r_explicit_off.metadata["effective_solver"] == "hidenn_pcg"
    assert r_explicit_off.metadata["use_rb_recycle"] is False
    assert r_explicit_off.metadata["use_pc_rb"] is False

    # Conflicting canonical use_pc_rb and legacy use_rb_recycle alias raises ValueError.
    import pytest

    with pytest.raises(ValueError, match="Conflicting"):
        _make_med().solve(
            vol_frac=0.45, n_iter=1, solver_mode="hidenn_pcg", use_pc_rb=True, use_rb_recycle=False
        )
