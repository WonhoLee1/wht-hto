"""Unit and integration tests for PyPARDISO/SuperLU direct solver wrapper & Smart Auto-Router."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    factorize_sparse,
    is_pardiso_available,
    resolve_smart_solver_plan,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.solvers.hidenn_fem_solver import HiDeNNFEMSolver3D


def _make_1d_poisson(n: int = 24) -> csc_matrix:
    main = np.full(n, 4.0, dtype=np.float64)
    off = np.full(n - 1, -1.0, dtype=np.float64)
    return diags([off, main, off], [-1, 0, 1], format="csc", dtype=np.float64)


def test_factorize_sparse_spd_indefinite_nonsymmetric_and_multi_rhs() -> None:
    """Test mtype=2 (SPD), mtype=-2 (symmetric indefinite), mtype=11 (nonsymmetric), 1D & 2D RHS."""
    rng = np.random.default_rng(7)
    n = 30
    b1 = rng.standard_normal(n)
    b2 = rng.standard_normal((n, 3))

    # 1. SPD matrix (mtype=2 when PyPARDISO available)
    a_spd = _make_1d_poisson(n)
    x_ref1 = spsolve(a_spd, b1)
    x_ref2 = np.column_stack([spsolve(a_spd, b2[:, k]) for k in range(3)])
    fac_spd = factorize_sparse(a_spd, matrix_type="spd", prefer_pardiso=True)
    if is_pardiso_available():
        assert fac_spd.backend == "pypardiso"
        assert fac_spd.mtype == 2
    assert np.linalg.norm(fac_spd.solve(b1) - x_ref1) / np.linalg.norm(x_ref1) < 1e-12
    assert np.linalg.norm(fac_spd.solve(b2) - x_ref2) / np.linalg.norm(x_ref2) < 1e-12
    fac_spd.free_memory()

    # 2. Symmetric indefinite matrix (negative & positive eigenvalues -> mtype=-2)
    a_indef = _make_1d_poisson(n) - 4.2 * diags([np.ones(n)], [0], format="csc", dtype=np.float64)
    x_iref = spsolve(a_indef, b1)
    fac_indef = factorize_sparse(a_indef, matrix_type="symmetric_indefinite", prefer_pardiso=True)
    if is_pardiso_available():
        assert fac_indef.backend == "pypardiso"
        assert fac_indef.mtype == -2
    assert np.linalg.norm(fac_indef.solve(b1) - x_iref) / np.linalg.norm(x_iref) < 1e-12
    fac_indef.free_memory()

    # 3. Genuine nonsymmetric matrix (mtype=11)
    sub = np.full(n - 1, -1.7, dtype=np.float64)
    sup = np.full(n - 1, -0.3, dtype=np.float64)
    a_ns = diags([sub, np.full(n, 4.0), sup], [-1, 0, 1], format="csc", dtype=np.float64)
    x_nref1 = spsolve(a_ns, b1)
    x_nref2 = np.column_stack([spsolve(a_ns, b2[:, k]) for k in range(3)])
    fac_ns = factorize_sparse(a_ns, matrix_type="nonsymmetric", prefer_pardiso=True)
    if is_pardiso_available():
        assert fac_ns.backend == "pypardiso"
        assert fac_ns.mtype == 11
    assert np.linalg.norm(fac_ns.solve(b1) - x_nref1) / np.linalg.norm(x_nref1) < 1e-12
    assert np.linalg.norm(fac_ns.solve(b2) - x_nref2) / np.linalg.norm(x_nref2) < 1e-12
    fac_ns.free_memory()

    # 4. Explicit SciPy SuperLU fallback (prefer_pardiso=False)
    fac_lu = factorize_sparse(a_ns, matrix_type="nonsymmetric", prefer_pardiso=False)
    assert fac_lu.backend == "scipy_splu"
    assert fac_lu.mtype is None
    assert np.linalg.norm(fac_lu.solve(b2) - x_nref2) / np.linalg.norm(x_nref2) < 1e-12

    # 5. Indefinite matrix mistakenly passed as SPD must fall back cleanly (never crash on PyPardisoError)
    a_neg = diags([np.full(n - 1, -1.0), np.full(n, -2.0), np.full(n - 1, -1.0)], [-1, 0, 1], format="csc", dtype=np.float64)
    x_neg_ref = spsolve(a_neg, b1)
    with factorize_sparse(a_neg, matrix_type="spd", prefer_pardiso=True) as fac_neg:
        assert np.linalg.norm(fac_neg.solve(b1) - x_neg_ref) / np.linalg.norm(x_neg_ref) < 1e-12
        if is_pardiso_available():
            assert fac_neg.backend == "pypardiso"
            assert fac_neg.mtype == 11
    assert fac_neg._freed is True

    # 6. Zero-diagonal saddle-point symmetric indefinite matrix escalates cleanly to mtype=11 (or SuperLU)
    a_sp = csc_matrix(np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64))
    b_sp = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    x_sp_ref = np.linalg.solve(a_sp.toarray(), b_sp)
    with factorize_sparse(a_sp, matrix_type="symmetric_indefinite", prefer_pardiso=True) as fac_sp:
        assert np.linalg.norm(fac_sp.solve(b_sp) - x_sp_ref) / np.linalg.norm(x_sp_ref) < 1e-12

    # 7. Validation error
    with pytest.raises(ValueError, match="matrix_type"):
        factorize_sparse(a_spd, matrix_type="bogus")  # type: ignore[arg-type]


def test_smart_router_all_tiers_and_suggestions() -> None:
    """Verify every branch of resolve_smart_solver_plan (SuperLU 6k & PyPARDISO 50k dual tiers)."""
    # Small < 6k (SuperLU) -> fem_3d
    p_small = resolve_smart_solver_plan(n_dof=3_000, nx=8, ny=4, nz=4, pardiso_available=False)
    assert p_small.effective_solver == "fem_3d"
    assert p_small.effective_preconditioner == "none"
    assert p_small.auto_crossover_dof == 6_000
    assert any(s["code"] == "S03_INSTALL_PARDISO" for s in p_small.smart_suggestions)

    # Multi-RHS (< 20k DoF, >= 6 loadcases) -> fem_3d
    p_mrhs = resolve_smart_solver_plan(n_dof=10_000, n_loadcases=8, nx=20, ny=8, nz=8, pardiso_available=False)
    assert p_mrhs.effective_solver == "fem_3d"

    # Medium 8k DoF: SuperLU -> hidenn_pcg (BJ +RB), PyPARDISO -> fem_3d (faster real TO!)
    p_med_lu = resolve_smart_solver_plan(n_dof=8_000, nx=24, ny=8, nz=10, pardiso_available=False)
    assert p_med_lu.effective_solver == "hidenn_pcg"
    assert p_med_lu.effective_preconditioner == "block_jacobi"
    assert p_med_lu.use_pc_rb is True
    assert p_med_lu.use_itd_bc is False
    p_med_pd = resolve_smart_solver_plan(n_dof=20_000, nx=32, ny=12, nz=12, pardiso_available=True)
    assert p_med_pd.effective_solver == "fem_3d"
    assert p_med_pd.auto_crossover_dof == 50_000

    # Large 20k DoF even grid (SuperLU) -> hidenn_pcg + gmg + +PC+RB
    p_big_lu = resolve_smart_solver_plan(n_dof=20_000, nx=32, ny=12, nz=12, pardiso_available=False)
    assert p_big_lu.effective_solver == "hidenn_pcg"
    assert p_big_lu.effective_preconditioner == "gmg"
    assert p_big_lu.use_pc_rb is True

    # Very large 60k DoF even grid (PyPARDISO) -> hidenn_pcg + gmg + +PC+RB + S05_LARGE_SMOOTH_TD
    p_big_pd = resolve_smart_solver_plan(n_dof=60_000, nx=48, ny=20, nz=20, pardiso_available=True)
    assert p_big_pd.effective_solver == "hidenn_pcg"
    assert p_big_pd.effective_preconditioner == "gmg"
    assert p_big_pd.use_pc_rb is True
    assert any(s["code"] == "S05_LARGE_SMOOTH_TD" for s in p_big_pd.smart_suggestions)

    # Very large 60k DoF odd grid (PyPARDISO) -> block_jacobi fallback + S01_ODD_GRID_GMG
    p_odd = resolve_smart_solver_plan(n_dof=60_000, nx=35, ny=13, nz=13, pardiso_available=True)
    assert p_odd.effective_solver == "hidenn_pcg"
    assert p_odd.effective_preconditioner == "block_jacobi"
    assert p_odd.gmg_eligible is False
    assert any(s["code"] == "S01_ODD_GRID_GMG" for s in p_odd.smart_suggestions)

    # Large thin plate (aspect ratio 20) -> block_jacobi fallback
    p_thin = resolve_smart_solver_plan(n_dof=60_000, nx=48, ny=20, nz=20, dx=20.0, dy=20.0, dz=1.0, pardiso_available=True)
    assert p_thin.effective_preconditioner == "block_jacobi"
    assert p_thin.gmg_eligible is False

    # CAD sub-cell + low fill ratio -> auto hidenn_pcg + +ITD + S02_LOW_FILL_UNSTRUCTURED
    p_cad = resolve_smart_solver_plan(
        n_dof=4_500, nx=12, ny=6, nz=6, has_subcell_vol_frac=True, fill_ratio=0.30
    )
    assert p_cad.effective_solver == "hidenn_pcg"
    assert p_cad.use_itd_bc is True
    assert any(s["code"] == "S02_LOW_FILL_UNSTRUCTURED" for s in p_cad.smart_suggestions)

    # Safety guards: Beyond-ESL, Free-Free, NLopt stress -> fem_3d
    for kw in (
        {"use_beyond_esl": True},
        {"is_free_free": True},
        {"is_free_free": True, "use_itd_bc": True},
        {"use_nlopt": True, "max_stress_mpa": 250.0},
    ):
        pg = resolve_smart_solver_plan(n_dof=20_000, nx=32, ny=12, nz=12, **kw)
        assert pg.effective_solver == "fem_3d"

    # Explicit iterative mode + SPCD + use_itd_bc=None on small grid (<6k DoF) enables +ITD
    p_spcd_sm = resolve_smart_solver_plan(
        solver_mode="hidenn_pcg", n_dof=2_000, nx=8, ny=4, nz=4, has_spcd_lc=True, use_itd_bc=None
    )
    assert p_spcd_sm.effective_solver == "hidenn_pcg"
    assert p_spcd_sm.use_itd_bc is True

    # Auto mode + NLopt stress guard is NOT overridden by explicit use_itd_bc=True
    p_auto_stress = resolve_smart_solver_plan(
        solver_mode="auto", n_dof=20_000, nx=32, ny=12, nz=12, use_nlopt=True, max_stress_mpa=250.0, use_itd_bc=True
    )
    assert p_auto_stress.effective_solver == "fem_3d"

    # Explicit fem_3d on large grid does NOT emit misleading "소형 격자" text
    p_man_fem = resolve_smart_solver_plan(solver_mode="fem_3d", n_dof=20_000, nx=32, ny=12, nz=12)
    assert "소형 격자" not in p_man_fem.reason

    # Explicit preconditioner='gmg' on odd grid does NOT emit misleading S01_ODD_GRID_GMG tip
    p_odd_gmg = resolve_smart_solver_plan(solver_mode="hidenn_pcg", preconditioner="gmg", n_dof=20_000, nx=25, ny=9, nz=9)
    assert not any(s["code"] == "S01_ODD_GRID_GMG" for s in p_odd_gmg.smart_suggestions)

    # Explicit hidenn_pcg + SPCD + use_itd_bc=False notes direct 3D K fallback instead of claiming 0 B 3D K
    p_spcd_off = resolve_smart_solver_plan(
        solver_mode="hidenn_pcg", n_dof=8_000, nx=24, ny=8, nz=10, has_spcd_lc=True, use_itd_bc=False
    )
    assert "직접 3D K 폴백" in p_spcd_off.reason
    assert "0 B 3D K" not in p_spcd_off.reason

    # Option A: explicit c_hidenn_td/hidenn_td preserves CP-PGD on roller BCs unless use_itd_bc=True
    p_td_rol_auto = resolve_smart_solver_plan(
        solver_mode="c_hidenn_td", n_dof=2_000, nx=10, ny=3, nz=5, has_nonplanar_bc=True, use_itd_bc=None
    )
    assert p_td_rol_auto.use_itd_bc is False
    p_pcg_rol_auto = resolve_smart_solver_plan(
        solver_mode="hidenn_pcg", n_dof=2_000, nx=10, ny=3, nz=5, has_nonplanar_bc=True, use_itd_bc=None
    )
    assert p_pcg_rol_auto.use_itd_bc is True
    p_td_rol_on = resolve_smart_solver_plan(
        solver_mode="c_hidenn_td", n_dof=2_000, nx=10, ny=3, nz=5, has_nonplanar_bc=True, use_itd_bc=True
    )
    assert p_td_rol_on.use_itd_bc is True


def test_design_problem_smart_auto_router_and_gmg_end_to_end() -> None:
    """Verify DesignProblem.solve with preconditioner='gmg', auto +ITD on roller BC, and Tet4 direct solver."""
    # 1. Explicit GMG on DesignProblem matches fem_3d
    def _make_box() -> DesignProblem:
        return DesignProblem.from_box(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0).add_loadcase(
            ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0))
        )

    r_fem = _make_box().solve(vol_frac=0.45, n_iter=3, optimizer="oc", solver_mode="fem_3d")
    r_gmg = _make_box().solve(vol_frac=0.45, n_iter=3, optimizer="oc", solver_mode="hidenn_pcg", preconditioner="gmg")
    assert r_gmg.metadata["effective_preconditioner"] == "gmg"
    assert isinstance(r_gmg.metadata["router_decision"], dict)
    assert r_gmg.metadata["direct_backend"] in ("pypardiso", "scipy_splu")
    rel_c = abs(r_gmg.compliance_history[-1] - r_fem.compliance_history[-1]) / max(
        abs(r_fem.compliance_history[-1]), 1e-12
    )
    assert rel_c < 1e-4

    # Simulated CUDA active context auto-constructs GMGConfig(device="cuda:0", use_warp_kernels=True)
    # and falls back cleanly on CPU-only hosts without bypassing the Warp path.
    from unittest.mock import patch

    from wht_hto.backends.device_manager import ComputeContext
    from wht_hto.solvers.gmg_preconditioner import GMGConfig

    seen_cfgs: list[GMGConfig | None] = []
    from wht_hto.solvers import chidenn_td_solver as _tds

    orig_hyb = _tds.CHiDeNNTDSolver3D.solve_hybrid_pgd_pcg

    def _spy_hyb(self, *args, **kwargs):
        seen_cfgs.append(kwargs.get("gmg_config"))
        return orig_hyb(self, *args, **kwargs)

    p_cu = _make_box()
    p_cu.compute_context = ComputeContext(
        requested_device="cuda",
        active_device="cuda:0",
        active_backend="warp",
        precision="fp64",
        warp_available=True,
        jax_available=True,
    )
    with patch.object(_tds.CHiDeNNTDSolver3D, "solve_hybrid_pgd_pcg", _spy_hyb):
        p_cu.solve(vol_frac=0.45, n_iter=1, optimizer="oc", solver_mode="hidenn_pcg", preconditioner="gmg")
    assert seen_cfgs and isinstance(seen_cfgs[0], GMGConfig)
    assert seen_cfgs[0].device == "cuda:0" and seen_cfgs[0].use_warp_kernels is True

    # 2. Roller BC with use_itd_bc=None (auto) automatically activates +ITD with 0.0 leakage
    m = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    x0 = np.flatnonzero(np.isclose(m.coords[:, 0], 0.0))
    tip = np.flatnonzero(np.isclose(m.coords[:, 0], m.Lx))
    zmin_x0 = x0[np.isclose(m.coords[x0, 2], m.coords[:, 2].min())]
    roller = np.unique(np.concatenate([3 * x0 + 0, 3 * zmin_x0 + 2, np.array([3 * int(zmin_x0[0]) + 1])]))
    p_rol = DesignProblem(m, fixed_nodes=x0, load_nodes=tip, fixed_dofs=roller).add_loadcase(
        ForceLoadCase(name="RollerFz", force_N=(0.0, 0.0, -500.0))
    )
    r_rol = p_rol.solve(vol_frac=0.45, n_iter=2, optimizer="oc", solver_mode="hidenn_pcg", use_itd_bc=None)
    assert r_rol.metadata["use_itd_bc"] is True
    assert r_rol.metadata["itd_bc_leakage"] == 0.0

    # 3. Unstructured Tet4 solves cleanly through factorize_sparse
    coords_t = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float64,
    )
    conn_t = np.array([[0, 1, 2, 3]], dtype=np.int64)
    umesh = UnstructuredMesh3D(coords=coords_t, conn=conn_t, cell_type="tet4", E0=70_000.0, nu=0.33)
    fixed_t = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    solver_t = HiDeNNFEMSolver3D(umesh, fixed_dofs=fixed_t)
    f_t = np.zeros(solver_t.n_dof, dtype=np.float64)
    f_t[11] = -100.0
    out_t = solver_t.solve_static(np.ones(1, dtype=np.float64), f_t)
    assert np.isfinite(out_t["compliance_Nmm"]) and out_t["compliance_Nmm"] > 0.0


def test_studio_api_preconditioner_and_router_decision() -> None:
    """Studio RunJobRequest accepts preconditioner='gmg' and surfaces router_decision & direct_backend."""
    from app.server import RunJobRequest, _execute_request_core

    req = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=4,
        nz=4,
        n_iter=2,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        preconditioner="gmg",
        use_itd_bc=None,
    )
    payload, res_obj, _ = _execute_request_core(req)
    si = payload["solver_info"]
    assert si["effective_preconditioner"] == "gmg"
    assert si["direct_backend"] in ("pypardiso", "scipy_splu")
    assert isinstance(si["router_decision"], dict)
    assert isinstance(si["smart_suggestions"], list)
    assert res_obj.metadata["effective_preconditioner"] == "gmg"
    assert len(payload["audit_checks"]) == 5


def test_matrix_free_zero_assemble_k_and_shared_gmg_multiload() -> None:
    """hidenn_pcg never calls assemble_K (true 0 B 3D K) and reuses GMG across loadcases."""
    from unittest.mock import patch

    from wht_hto.solvers.gmg_preconditioner import GeometricMultigridPreconditioner3D

    def _make_prob(multi: bool = False) -> DesignProblem:
        p = DesignProblem.from_box(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0)
        p.add_loadcase(ForceLoadCase(name="LC1", force_N=(0.0, 0.0, -500.0)))
        if multi:
            p.add_loadcase(ForceLoadCase(name="LC2", force_N=(0.0, 300.0, -100.0)))
            p.add_loadcase(ForceLoadCase(name="LC3", force_N=(200.0, 0.0, -250.0)))
        return p

    r_fem = _make_prob().solve(vol_frac=0.45, n_iter=3, optimizer="oc", solver_mode="fem_3d")

    with patch.object(StructuredHexMesh3D, "assemble_K", side_effect=AssertionError("assemble_K must NOT be called")):
        r_pcg = _make_prob().solve(
            vol_frac=0.45, n_iter=3, optimizer="oc", solver_mode="hidenn_pcg", preconditioner="block_jacobi"
        )
    assert r_pcg.f1_hz > 0.0
    rel_f1 = abs(r_pcg.f1_hz - r_fem.f1_hz) / max(abs(r_fem.f1_hz), 1e-12)
    assert rel_f1 < 0.05, f"matrix-free f1_hz {r_pcg.f1_hz:.3f} vs fem {r_fem.f1_hz:.3f}"

    init_count = 0
    orig_init = GeometricMultigridPreconditioner3D.__init__

    def _spy_init(self, *args, **kwargs):
        nonlocal init_count
        init_count += 1
        return orig_init(self, *args, **kwargs)

    with patch.object(GeometricMultigridPreconditioner3D, "__init__", _spy_init):
        _make_prob(multi=True).solve(
            vol_frac=0.45, n_iter=2, optimizer="oc", solver_mode="hidenn_pcg", preconditioner="gmg", use_pc_rb=False
        )
    # 2 TO evals + 1 post-step eval (it == n_inner - 1) + 1 matrix-free f1_hz = 4 total (not 3*3+1=10).
    assert init_count == 4, f"expected shared GMG (4 inits), got {init_count}"


def test_v331_core_review_regression_guards() -> None:
    """Verify v3.31.0 fixes: cut-cell mass scaling, Free-Free/C-HiDeNN f1 guards, R==0 op, S05 gating, robust_projection."""
    import numpy as np

    from wht_hto.api import _estimate_f1_hz_matrix_free
    from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
    from wht_hto.solvers.smart_router import resolve_smart_solver_plan

    # 1. Cut-cell elem_vol_frac mass scaling preserves E/M ratio uniformly.
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0)
    rho = np.full(mesh.n_elems, 0.8, dtype=np.float64)
    m_base = mesh.lumped_mass_vector(rho)
    vf = np.full(mesh.n_elems, 0.25, dtype=np.float64)
    m_scaled = mesh.lumped_mass_vector(rho, elem_vol_frac=vf)
    assert np.allclose(m_scaled, 0.25 * m_base, rtol=1e-13, atol=0.0)

    # 2. _estimate_f1_hz_matrix_free returns 0.0 on Free-Free (<6 fixed DOFs) and falls back safely for C-HiDeNN + GMG.
    td_p2 = CHiDeNNTDSolver3D(nx=4, ny=2, nz=2, Lx=40.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.3, use_chidenn=True)
    m4 = StructuredHexMesh3D(nx=4, ny=2, nz=2, Lx=40.0, Ly=20.0, Lz=20.0)
    e4 = np.full((4, 2, 2), 70_000.0, dtype=np.float64)
    m_vec4 = m4.lumped_mass_vector(np.ones(m4.n_elems))
    assert _estimate_f1_hz_matrix_free(td_p2, e4, m_vec4, np.array([0, 1, 2], dtype=np.int64)) == 0.0
    fd4 = np.sort(np.concatenate([3 * m4.axis_A_nodes + c for c in range(3)]))
    f1_p2 = _estimate_f1_hz_matrix_free(td_p2, e4, m_vec4, fd4, preconditioner="gmg", n_power=3)
    assert np.isfinite(f1_p2) and f1_p2 > 0.0

    # 3. build_separated_operator on all-zero E_field returns R >= 1 (no empty stack crash).
    td_lin = CHiDeNNTDSolver3D(nx=4, ny=2, nz=2, Lx=40.0, Ly=20.0, Lz=20.0, E0=70_000.0, nu=0.3, use_chidenn=False)
    op_zero = td_lin.build_separated_operator(np.zeros((4, 2, 2), dtype=np.float64), rank_rho=4, adaptive_tol=None)
    assert op_zero.R >= 1

    # 4. S05_LARGE_SMOOTH_TD suppressed when hidenn_td is explicitly selected or NLopt stress/freq guard is active.
    p_td = resolve_smart_solver_plan(
        solver_mode="hidenn_td", n_dof=60_000, nx=48, ny=20, nz=20, pardiso_available=True
    )
    assert not any(s["code"] == "S05_LARGE_SMOOTH_TD" for s in p_td.smart_suggestions)
    p_stress = resolve_smart_solver_plan(
        solver_mode="auto", n_dof=60_000, nx=48, ny=20, nz=20, use_nlopt=True, max_stress_mpa=250.0, pardiso_available=True
    )
    assert not any(s["code"] == "S05_LARGE_SMOOTH_TD" for s in p_stress.smart_suggestions)

    # 5. NLopt robust_projection preserves intermediate state cleanly with finite stress & f1_hz.
    prob_rp = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0)
    prob_rp.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0)))
    res_rp = prob_rp.solve(
        vol_frac=0.45, n_iter=2, optimizer="nlopt_ccsaq", max_stress_mpa=500.0, robust_projection=True
    )
    assert np.isfinite(res_rp.f1_hz) and res_rp.f1_hz > 0.0
