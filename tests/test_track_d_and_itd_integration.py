"""Integration tests for Track D Predict-and-Correct, +ITD BC in DesignProblem,
6-point Stage 0 safety router advisories, and Studio v4.0 API wiring.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

from wht_hto import (
    AUTO_HIDENN_PCG_MIN_DOF_PARDISO,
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
    solve_itd_pure_pgd_als,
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
    """Dual-tier auto crossover: 6,000 DoF (SuperLU/CUDA) vs 50,000 DoF (PyPARDISO CPU)."""
    from unittest.mock import patch

    import wht_hto.api as api_mod
    from wht_hto.solvers.smart_router import AUTO_HIDENN_PCG_MIN_DOF as _BASE_MIN_DOF

    assert _BASE_MIN_DOF == 6_000
    assert AUTO_HIDENN_PCG_MIN_DOF_PARDISO == 50_000

    # Small mesh (432 DoF) stays on fem_3d with RB recycling off.
    p_small = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0))
    )
    r_small = p_small.solve(vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc")
    assert r_small.metadata["effective_solver"] == "fem_3d"
    assert r_small.metadata["use_rb_recycle"] is False

    # Medium mesh (20x10x10 => 7,623 DoF):
    # - With PyPARDISO available (CPU), auto stays on faster fem_3d (crossover = 50,000).
    # - Without PyPARDISO (SuperLU fallback), auto switches to hidenn_pcg + RB (crossover = 6,000).
    def _make_med() -> DesignProblem:
        return DesignProblem.from_box(nx=20, ny=10, nz=10, Lx=200.0, Ly=100.0, Lz=100.0).add_loadcase(
            ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0))
        )

    r_fem = _make_med().solve(vol_frac=0.45, n_iter=2, solver_mode="fem_3d", optimizer="oc")
    if api_mod.is_pardiso_available():
        r_pd = _make_med().solve(vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc")
        assert r_pd.metadata["effective_solver"] == "fem_3d"
        assert r_pd.metadata["auto_crossover_dof"] == 50_000

    with patch.object(api_mod, "is_pardiso_available", return_value=False):
        r_auto = _make_med().solve(vol_frac=0.45, n_iter=2, solver_mode="auto", optimizer="oc")
        assert r_auto.metadata["effective_solver"] == "hidenn_pcg"
        assert r_auto.metadata["use_rb_recycle"] is True
        assert r_auto.metadata["auto_crossover_dof"] == 6_000
        c_auto = float(r_auto.compliance_history[0])
        c_fem = float(r_fem.compliance_history[0])
        assert abs(c_auto - c_fem) / max(abs(c_fem), 1e-12) < 1e-4

        # Direct-LU guard: NLopt with stress constraint keeps fem_3d even under SuperLU.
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


def test_itd_pure_pgd_als_banded_exactness_mode_convergence_and_to() -> None:
    """Verify exact graph-colored banded 1D assembly, mode convergence, SPCD, and TO wiring."""
    from wht_hto.solvers.itd_sdf_blending import (
        _assemble_colored_1d_block,
        _axis_half_bandwidth,
    )

    # 1. Exact graph-colored banded A_X assembly vs dense reference (< 1e-13)
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    # Heterogeneous stiffness field (zero CP truncation)
    e_het = np.full((6, 3, 3), 70_000.0, dtype=np.float64)
    e_het[1:4, 0:2, 1:3] = 25_000.0
    e_het[4:6, 2, :] = 10_000.0
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    zmin_x0 = x0_nodes[np.isclose(mesh.coords[x0_nodes, 2], mesh.coords[:, 2].min())]
    roller_dofs = np.unique(
        np.concatenate([3 * x0_nodes + 0, 3 * zmin_x0 + 2, np.array([3 * int(zmin_x0[0]) + 1], dtype=np.int64)])
    )
    blend = build_itd_blending_from_fixed_dofs(
        roller_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, profile="tanh"
    )
    phi = blend.phi_3d.ravel()
    active = phi > 0.0

    def _mv(v: np.ndarray) -> np.ndarray:
        out = phi * td.matvec(e_het, phi * v).ravel()
        out[~active] = 0.0
        return out

    rng = np.random.default_rng(42)
    X_t = rng.standard_normal((3, mesh.nnx))
    Y_t = rng.standard_normal((3, mesh.nny))
    Z_t = rng.standard_normal((3, mesh.nnz))
    r_4d = rng.standard_normal((mesh.nnx, mesh.nny, mesh.nz + 1, 3))
    buf = np.zeros((mesh.nnx, mesh.nny, mesh.nnz, 3), dtype=np.float64)
    bw_x = _axis_half_bandwidth(td.bx)
    assert bw_x == 1
    Ax_col, bx_col = _assemble_colored_1d_block(
        0, mesh.nnx, mesh.nny, mesh.nnz, bw_x, _mv, X_t, Y_t, Z_t, r_4d, buf
    )
    Ax_ref = np.zeros_like(Ax_col)
    bx_ref = np.zeros_like(bx_col)
    for a in range(3):
        yz_a = np.outer(Y_t[a], Z_t[a])
        for i in range(mesh.nnx):
            bx_ref[a * mesh.nnx + i] = float(np.sum(r_4d[i, :, :, a] * yz_a))
    for c in range(3):
        yz_c = np.outer(Y_t[c], Z_t[c])
        for j in range(mesh.nnx):
            e_vec = np.zeros((mesh.nnx, mesh.nny, mesh.nnz, 3), dtype=np.float64)
            e_vec[j, :, :, c] = yz_c
            w_4d = _mv(e_vec.ravel()).reshape(mesh.nnx, mesh.nny, mesh.nnz, 3)
            for a in range(3):
                yz_a = np.outer(Y_t[a], Z_t[a])
                for i in range(mesh.nnx):
                    Ax_ref[a * mesh.nnx + i, c * mesh.nnx + j] = float(np.sum(w_4d[i, :, :, a] * yz_a))
    rel_ax = float(np.linalg.norm(Ax_col - Ax_ref) / max(np.linalg.norm(Ax_ref), 1e-30))
    rel_bx = float(np.linalg.norm(bx_col - bx_ref) / max(np.linalg.norm(bx_ref), 1e-30))
    assert rel_ax < 1e-13
    assert rel_bx < 1e-13

    # 1b. Exactness across axes 1, 2 and C-HiDeNN p=2, s=1 (bw=3, nn_axis <= stride)
    td_c = CHiDeNNTDSolver3D(nx=4, ny=3, nz=3, Lx=40.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33, use_chidenn=True)
    e_c = np.full((4, 3, 3), 70_000.0, dtype=np.float64)
    e_c[1:3, 1, :] = 20_000.0
    m_c = StructuredHexMesh3D(nx=4, ny=3, nz=3, Lx=40.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    fd_c = _make_fixed_x0_dofs(m_c)
    bl_c = build_itd_blending_from_fixed_dofs(fd_c, m_c.nnx, m_c.nny, m_c.nnz, m_c.coords, delta_mm=m_c.dx, profile="tanh")
    phi_c = bl_c.phi_3d.ravel()
    act_c = phi_c > 0.0

    def _mv_c(v: np.ndarray) -> np.ndarray:
        out = phi_c * td_c.matvec(e_c, phi_c * v).ravel()
        out[~act_c] = 0.0
        return out

    Xc = rng.standard_normal((3, m_c.nnx))
    Yc = rng.standard_normal((3, m_c.nny))
    Zc = rng.standard_normal((3, m_c.nnz))
    rc_4d = rng.standard_normal((m_c.nnx, m_c.nny, m_c.nnz, 3))
    buf_c = np.zeros((m_c.nnx, m_c.nny, m_c.nnz, 3), dtype=np.float64)
    for ax, basis_ax, nn_ax in ((1, td_c.by, m_c.nny), (2, td_c.bz, m_c.nnz)):
        bw_ax = _axis_half_bandwidth(basis_ax)
        assert bw_ax == 3
        A_col, b_col = _assemble_colored_1d_block(
            ax, m_c.nnx, m_c.nny, m_c.nnz, bw_ax, _mv_c, Xc, Yc, Zc, rc_4d, buf_c
        )
        A_ref = np.zeros_like(A_col)
        for c in range(3):
            om_c = np.outer(Xc[c], Zc[c]) if ax == 1 else np.outer(Xc[c], Yc[c])
            for j in range(nn_ax):
                ev = np.zeros((m_c.nnx, m_c.nny, m_c.nnz, 3), dtype=np.float64)
                if ax == 1:
                    ev[:, j, :, c] = om_c
                else:
                    ev[:, :, j, c] = om_c
                w4 = _mv_c(ev.ravel()).reshape(m_c.nnx, m_c.nny, m_c.nnz, 3)
                for a in range(3):
                    om_a = np.outer(Xc[a], Zc[a]) if ax == 1 else np.outer(Xc[a], Yc[a])
                    if ax == 1:
                        A_ref[a * nn_ax : (a + 1) * nn_ax, c * nn_ax + j] = np.einsum("ijk,ik->j", w4[:, :, :, a], om_a)
                    else:
                        A_ref[a * nn_ax : (a + 1) * nn_ax, c * nn_ax + j] = np.einsum("ijk,ij->k", w4[:, :, :, a], om_a)
        assert float(np.linalg.norm(A_col - A_ref) / max(np.linalg.norm(A_ref), 1e-30)) < 1e-13
        assert float(np.max(np.abs(b_col))) > 0.0

    # 2. Mode convergence on 10x4x4 roller (6 -> 16 -> 32) with 0.0 leakage & monotone energy
    m10 = StructuredHexMesh3D(nx=10, ny=4, nz=4, Lx=100.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    td10 = CHiDeNNTDSolver3D(nx=10, ny=4, nz=4, Lx=100.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e10 = np.full((10, 4, 4), 70_000.0, dtype=np.float64)
    e10[2:7, 1:3, 1:3] = 20_000.0
    x0_10 = np.flatnonzero(np.isclose(m10.coords[:, 0], 0.0))
    zmin_10 = x0_10[np.isclose(m10.coords[x0_10, 2], m10.coords[:, 2].min())]
    roller_10 = np.unique(
        np.concatenate([3 * x0_10 + 0, 3 * zmin_10 + 2, np.array([3 * int(zmin_10[0]) + 1], dtype=np.int64)])
    )
    blend10 = build_itd_blending_from_fixed_dofs(
        roller_10, m10.nnx, m10.nny, m10.nnz, m10.coords, delta_mm=m10.dx, profile="tanh"
    )
    f10 = _make_tip_load(m10, fz=-1000.0)
    u_ref = solve_itd_blended_pcg(td10, e10, f10, blend10, pcg_tol=1e-11, max_pcg_iter=800).reconstruct_u_glob()
    c_ref = float(f10 @ u_ref)
    mask_c10 = blend10.phi_3d.ravel() <= 0.0

    errs: list[float] = []
    for mm in (6, 16, 32):
        sol_m = solve_itd_pure_pgd_als(
            td10, e10, f10, blend10, max_modes=mm, n_als=3, pgd_tol=1e-6, backfit_passes=1, backfit_top_k=4
        )
        u_m = sol_m.reconstruct_u_glob()
        assert float(np.max(np.abs(u_m[mask_c10]))) == 0.0
        assert sol_m.cp_rel_err == 0.0
        assert sol_m.effective_cp_rank == 0
        # Monotone reduced energy history
        eh = sol_m.energy_history
        assert all(eh[k + 1] >= eh[k] - 1e-10 * max(abs(eh[k]), 1.0) for k in range(len(eh) - 1))
        errs.append(abs(sol_m.compliance_Nmm - c_ref) / max(abs(c_ref), 1e-12))

    assert errs[2] <= errs[1] + 1e-6
    assert errs[1] <= errs[0] + 1e-6
    assert errs[2] < 0.03

    # 3. Non-zero SPCD (g != 0) keeps exact 0.0 leakage and matches PCG reference
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    spcd_dofs = 3 * tip_nodes + 2
    spcd_map = {int(d): -0.5 for d in spcd_dofs}
    fixed_x0 = _make_fixed_x0_dofs(mesh)
    blend_spcd = build_itd_blending_from_fixed_dofs(
        fixed_x0, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, spcd_values=spcd_map, profile="tanh"
    )
    e_spcd = np.full((6, 3, 3), 70_000.0, dtype=np.float64)
    sol_spcd = solve_itd_pure_pgd_als(
        td, e_spcd, np.zeros(mesh.n_dof), blend_spcd, max_modes=18, n_als=3, pgd_tol=1e-5
    )
    sol_spcd_ref = solve_itd_blended_pcg(td, e_spcd, np.zeros(mesh.n_dof), blend_spcd, pcg_tol=1e-11, max_pcg_iter=600)
    u_spcd = sol_spcd.reconstruct_u_glob()
    u_spcd_ref = sol_spcd_ref.reconstruct_u_glob()
    mc_s = blend_spcd.phi_3d.ravel() <= 0.0
    assert float(np.max(np.abs(u_spcd[mc_s] - blend_spcd.lift_g_3d.ravel()[mc_s]))) == 0.0
    rel_spcd_u = float(np.linalg.norm(u_spcd - u_spcd_ref) / max(np.linalg.norm(u_spcd_ref), 1e-30))
    assert rel_spcd_u < 1e-3

    # 4. DesignProblem.solve(..., solver_mode="hidenn_td", use_itd_bc=True)
    prob_td_itd = DesignProblem(
        mesh,
        fixed_nodes=x0_nodes,
        load_nodes=tip_nodes,
        fixed_dofs=roller_dofs,
    ).add_loadcase(ForceLoadCase(name="RollerFz", force_N=(0.0, 0.0, -500.0)))
    res_td_itd = prob_td_itd.solve(
        vol_frac=0.45,
        n_iter=3,
        optimizer="oc",
        solver_mode="hidenn_td",
        use_itd_bc=True,
        pgd_preset="balanced",
    )
    assert res_td_itd.metadata["effective_solver"] == "hidenn_td"
    assert res_td_itd.metadata["use_itd_bc"] is True
    assert res_td_itd.metadata["itd_bc_leakage"] == 0.0
    assert res_td_itd.metadata["cp_rel_err"] == 0.0
    assert len(res_td_itd.audit_checks) == 5


def test_itd_pure_pgd_als_warm_start_zero_leakage_and_accuracy() -> None:
    """Verify solve_itd_pure_pgd_als(..., init_modes=...) keeps 0.0 leakage and matches cold solve."""
    mesh = StructuredHexMesh3D(nx=10, ny=4, nz=4, Lx=100.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=10, ny=4, nz=4, Lx=100.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e1 = np.full((10, 4, 4), 70_000.0, dtype=np.float64)
    e1[3:7, 1:3, 1:3] = 1e-3 * 70_000.0
    f = _make_tip_load(mesh, fz=-500.0)
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    zmin_x0 = x0_nodes[np.isclose(mesh.coords[x0_nodes, 2], mesh.coords[:, 2].min())]
    roller_dofs = np.unique(
        np.concatenate([3 * x0_nodes + 0, 3 * zmin_x0 + 2, np.array([3 * int(zmin_x0[0]) + 1], dtype=np.int64)])
    )
    blend = build_itd_blending_from_fixed_dofs(
        roller_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, profile="tanh"
    )
    mc = blend.phi_3d.ravel() <= 0.0
    s1 = solve_itd_pure_pgd_als(td, e1, f, blend, max_modes=12, n_als=3, pgd_tol=1e-3)
    e2 = e1.copy()
    e2[2:5, 0, -1] *= 0.85
    s2_c = solve_itd_pure_pgd_als(td, e2, f, blend, max_modes=12, n_als=3, pgd_tol=1e-3)
    s2_w = solve_itd_pure_pgd_als(
        td,
        e2,
        f,
        blend,
        max_modes=12,
        n_als=3,
        pgd_tol=1e-3,
        init_modes=(s1.X_modes, s1.Y_modes, s1.Z_modes),
    )
    assert float(np.max(np.abs(s2_w.reconstruct_u_glob()[mc]))) == 0.0
    assert abs(s2_w.compliance_Nmm - s2_c.compliance_Nmm) / max(abs(s2_c.compliance_Nmm), 1e-12) < 5e-2
    assert s2_w.energy_history[-1] >= s2_w.energy_history[0] - 1e-12
