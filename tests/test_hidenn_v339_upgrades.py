"""Rigorous FP64 verification tests for v3.39.0 HiDeNN 5-Pillar Upgrades.

Covers:
1. ``n >= 2`` thin-axis C-HiDeNN activation (``12x2x2`` L/h=10 cantilever bending error cut)
   and 3D ``material_aware_mask`` patch clipping (exact symmetry, SPD, clean PCG convergence).
2. ``p``-Multigrid (``p=2 C-HiDeNN -> p=1 H8 GMG Galerkin/V&W-Cycle/PARDISO``) symmetry &
   major PCG iteration reduction vs Block-Jacobi, PLUS separated ``B-bar``
   (``reduced_volumetric=True``) fixing ``nu=0.499`` non-convergence and locking in BOTH
   ``C-HiDeNN-PCG`` and pure 1D ``C-HiDeNN-TD``.
3. ``HiDeNNFEMSolver3D`` ``r``-adaptivity coordinate sensitivity (``dC/dX``) verified against
   central finite differences (< 1e-5) for ``tet10``, ``hex8 (b_bar)``, and ``hex8 (q1m6)``,
   plus Jacobian-guarded energy-decreasing steps.
4. Matrix-free ``C-HiDeNN`` consistent mass (``matvec_M`` symmetry & mass conservation) and
   matrix-free geometric stiffness (``matvec_KG`` parity < 1e-12 vs assembled ``K_G``),
   plus matrix-free Euler buckling (``solve_linear_buckling_chidenn``, ``0 B 3D K / K_G``).
"""
from __future__ import annotations

import math

import numpy as np

from wht_hto import (
    CHiDeNNTDSolver3D,
    GeometricMultigridPreconditioner3D,
    GMGConfig,
    HiDeNNFEMSolver3D,
    UnstructuredMesh3D,
    assemble_geometric_stiffness_hex8,
    solve_linear_buckling_chidenn,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.chidenn_1d_basis import build_1d_element_basis


def _make_cantilever_setup(
    nx: int, ny: int, nz: int, Lx: float, Ly: float, Lz: float, E0: float, Fz: float, Fx: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build fixed DOFs, load nodes, global force vector, and uniform modulus field."""
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0)
    fix_n = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    ld_n = np.flatnonzero(np.isclose(mesh.coords[:, 0], Lx))
    fd = np.sort(np.unique(np.concatenate([3 * fix_n + c for c in range(3)])))
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    if Fx != 0.0:
        f_glob[3 * ld_n + 0] = Fx / float(ld_n.size)
    if Fz != 0.0:
        f_glob[3 * ld_n + 2] = Fz / float(ld_n.size)
    e_3d = np.full((nx, ny, nz), E0, dtype=np.float64)
    return fd, ld_n, f_glob, e_3d


def test_chidenn_thin_axis_n2_and_material_aware_patch_clipping() -> None:
    """Verify ``n>=2`` activates C-HiDeNN on all axes and material-aware clipping preserves SPD."""
    Lx, Ly, Lz, E0, nu, Fz = 200.0, 10.0, 20.0, 70_000.0, 0.30, -100.0
    i_yy = Ly * (Lz**3) / 12.0
    g0 = E0 / (2.0 * (1.0 + nu))
    w_timo = abs(Fz) * (Lx**3) / (3.0 * E0 * i_yy) + abs(Fz) * Lx / ((5.0 / 6.0) * g0 * Ly * Lz)

    td_thin = CHiDeNNTDSolver3D(nx=12, ny=2, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, use_chidenn=True)
    assert td_thin.use_chidenn_axes == (True, True, True)
    fd, ld_n, f_glob, e_3d = _make_cantilever_setup(12, 2, 2, Lx, Ly, Lz, E0, Fz)
    sol = td_thin.solve_hybrid_pgd_pcg(
        e_3d, f_glob, fixed_dofs=fd, preconditioner="gmg", pcg_tol=1e-7, max_pcg_iter=200
    )
    w_thin = float(np.mean(np.abs(sol.reconstruct_u_glob().reshape(-1, 3)[ld_n, 2])))
    err_thin = abs(w_thin - w_timo) / w_timo
    assert err_thin < 0.025, f"Expected thin-axis n=2 C-HiDeNN error < 2.5%, got {err_thin * 100:.2f}%"

    # 1D material-aware patch clipping keeps partition of unity & exact zero void cross-coupling
    act_1d = np.array([True, True, True, False, True, True, True], dtype=bool)
    b1d = build_1d_element_basis(7, 70.0, use_chidenn=True, active_elem_mask=act_1d)
    for e in (0, 1, 2):
        used = b1d["elem_nodes"][e, : b1d["elem_n_act"][e]]
        assert int(np.max(used)) <= 3, f"Left active elem {e} smeared across void: {used}"
    for e in (4, 5, 6):
        used = b1d["elem_nodes"][e, : b1d["elem_n_act"][e]]
        assert int(np.min(used)) >= 4, f"Right active elem {e} smeared across void: {used}"

    # 3D material-aware patch clipping on L-bracket void cutout: exact symmetry + clean PCG
    void_mask = np.zeros((8, 4, 6), dtype=bool)
    void_mask[4:, :, 3:] = True
    e_cut = np.where(void_mask, 1e-3 * E0, E0)
    td_ma = CHiDeNNTDSolver3D(
        nx=8, ny=4, nz=6, Lx=80.0, Ly=40.0, Lz=60.0, E0=E0, nu=nu,
        use_chidenn=True, material_aware_mask=void_mask,
    )
    rng = np.random.default_rng(42)
    u1 = rng.standard_normal(3 * td_ma.n_nodes)
    u2 = rng.standard_normal(3 * td_ma.n_nodes)
    ku1 = td_ma.matvec(e_cut, u1).ravel()
    ku2 = td_ma.matvec(e_cut, u2).ravel()
    sym_err = abs(float(u2 @ ku1) - float(u1 @ ku2)) / max(abs(float(u2 @ ku1)), 1e-12)
    assert sym_err < 1e-12
    # Exact SPD check on non-zero random vector
    assert float(u1 @ ku1) > 0.0
    # Rigid-body translation yields zero internal force
    u_rbm = np.tile([1.3, -0.7, 2.1], td_ma.n_nodes)
    assert float(np.linalg.norm(td_ma.matvec(e_cut, u_rbm).ravel())) / max(float(np.linalg.norm(e_cut)), 1.0) < 1e-11


def test_chidenn_separated_bbar_incompressible_and_p_multigrid_speedup() -> None:
    """Verify p-Multigrid slashes C-HiDeNN PCG iters and separated B-bar fixes nu=0.499 locking."""
    # 1. Slender bending (12x3x3, L/h=10): p-Multigrid V-cycle & W-cycle vs Block-Jacobi
    Lx, Ly, Lz, E0, nu, Fz = 200.0, 10.0, 20.0, 70_000.0, 0.30, -100.0
    td = CHiDeNNTDSolver3D(nx=12, ny=3, nz=3, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, use_chidenn=True)
    fd, _ld_n, f_glob, e_3d = _make_cantilever_setup(12, 3, 3, Lx, Ly, Lz, E0, Fz)
    fixed_mask = np.zeros(3 * td.n_nodes, dtype=bool)
    fixed_mask[fd] = True

    # Verify exact symmetry of p-Multigrid preconditioner operator
    pmg = GeometricMultigridPreconditioner3D(td, e_3d, fixed_mask=fixed_mask, config=GMGConfig(device="cpu"))
    assert pmg.is_p_multigrid is True
    rng = np.random.default_rng(7)
    r1 = rng.standard_normal(3 * td.n_nodes)
    r2 = rng.standard_normal(3 * td.n_nodes)
    z1 = pmg.apply(r1)
    z2 = pmg.apply(r2)
    sym_p = abs(float(r1 @ z2) - float(r2 @ z1)) / max(abs(float(r1 @ z2)), 1e-12)
    assert sym_p < 1e-11, f"p-Multigrid preconditioner not symmetric: {sym_p:.3e}"
    assert float(r1 @ z1) > 0.0
    pmg.close()

    sol_bj = td.solve_hybrid_pgd_pcg(e_3d, f_glob, fixed_dofs=fd, preconditioner="block_jacobi", pcg_tol=1e-7, max_pcg_iter=600)
    sol_pmg_v = td.solve_hybrid_pgd_pcg(e_3d, f_glob, fixed_dofs=fd, preconditioner="gmg", gmg_config=GMGConfig(device="cpu", cycle="v"), pcg_tol=1e-7, max_pcg_iter=200)
    sol_pmg_w = td.solve_hybrid_pgd_pcg(e_3d, f_glob, fixed_dofs=fd, preconditioner="gmg", gmg_config=GMGConfig(device="cpu", cycle="w"), pcg_tol=1e-7, max_pcg_iter=200)

    assert sol_pmg_v.pcg_iters * 4 < sol_bj.pcg_iters, (
        f"Expected >4x iteration reduction via p-Multigrid: pmg_v={sol_pmg_v.pcg_iters} vs bj={sol_bj.pcg_iters}"
    )
    assert sol_pmg_w.pcg_iters <= sol_pmg_v.pcg_iters + 2
    u_bj = sol_bj.reconstruct_u_glob()
    u_v = sol_pmg_v.reconstruct_u_glob()
    u_w = sol_pmg_w.reconstruct_u_glob()
    assert float(np.linalg.norm(u_v - u_bj)) / float(np.linalg.norm(u_bj)) < 1e-5
    assert float(np.linalg.norm(u_w - u_bj)) / float(np.linalg.norm(u_bj)) < 1e-5

    # 2. Near-incompressible nu=0.499 (10x3x3): separated B-bar + p-Multigrid converges & unlocks
    nu_inc = 0.499
    Lx_i, Ly_i, Lz_i = 100.0, 10.0, 10.0
    fd_i, ld_i, f_i, e_i = _make_cantilever_setup(10, 3, 3, Lx_i, Ly_i, Lz_i, E0, Fz)
    td_bbar = CHiDeNNTDSolver3D(
        nx=10, ny=3, nz=3, Lx=Lx_i, Ly=Ly_i, Lz=Lz_i, E0=E0, nu=nu_inc,
        use_chidenn=True, reduced_volumetric=True,
    )
    sol_bbar = td_bbar.solve_hybrid_pgd_pcg(
        e_i, f_i, fixed_dofs=fd_i, preconditioner="gmg", pcg_tol=1e-6, max_pcg_iter=300
    )
    assert sol_bbar.pcg_rel_res is not None and sol_bbar.pcg_rel_res < 1e-5
    w_bbar = float(np.mean(np.abs(sol_bbar.reconstruct_u_glob().reshape(-1, 3)[ld_i, 2])))
    # Compare with locked standard H8 (~0.151 mm)
    assert w_bbar > 0.45, f"Expected separated B-bar C-HiDeNN to unlock nu=0.499 (>0.45 mm), got {w_bbar:.4f}"

    # Pure 1D separated C-HiDeNN-TD (PGD-ALS) must also work cleanly with reduced_volumetric=True
    op_bb = td_bbar.build_separated_operator(e_i, rank_rho=6, adaptive_tol=None)
    assert op_bb.c11_terms is not None and op_bb.lam_terms is not None and op_bb.mu_terms is not None
    sol_td_bb = td_bbar.solve_pure_pgd_als(op_bb, f_i, max_modes=8, n_als=4, fixed_dofs=fd_i)
    w_td_bb = float(np.mean(np.abs(sol_td_bb.reconstruct_u_glob().reshape(-1, 3)[ld_i, 2])))
    assert w_td_bb > 0.40, f"Expected pure TD separated B-bar >0.40 mm, got {w_td_bb:.4f}"


def test_hidenn_fem_r_adaptivity_tet10_and_hex8_q1m6_bbar() -> None:
    """Verify JAX FP64 ``dC/dX`` matches central FD (< 1e-5) for ``tet10``, ``b_bar``, and ``q1m6``."""
    # Single skewed Hex8 for B-bar and Q1M6
    hex_coords = np.array(
        [
            [0.0, 0.0, 0.0], [10.4, 0.6, -0.3], [9.9, 8.5, 0.5], [-0.4, 7.8, 0.4],
            [0.3, -0.4, 6.1], [10.8, 0.2, 6.6], [9.5, 8.1, 5.8], [-0.2, 8.3, 6.4],
        ],
        dtype=np.float64,
    )
    h_mesh = UnstructuredMesh3D(coords=hex_coords, conn=np.arange(8, dtype=np.int64).reshape(1, 8), cell_type="hex8", E0=70_000.0, nu=0.33)
    fd_h = np.array([0, 1, 2, 9, 10, 11, 12, 13, 14, 21, 22, 23], dtype=np.int64)
    f_h = np.zeros(24, dtype=np.float64)
    f_h[[3 * 1 + 2, 3 * 2 + 2, 3 * 5 + 2, 3 * 6 + 2]] = -250.0
    rho_1 = np.ones(1, dtype=np.float64)

    for form in ("b_bar", "q1m6"):
        slv = HiDeNNFEMSolver3D(h_mesh, fixed_dofs=fd_h, penal=1.0, hex_formulation=form)  # type: ignore[arg-type]
        u0 = slv.solve_static(rho_1, f_h)["u_glob"]
        gx = slv.compute_node_coordinate_sensitivity(rho_1, u0)
        # Finite-difference check on free node 5 (x-coordinate) using exact adjoint identity:
        # dC/dX = -u^T (dK/dX) u holding u fixed matches total derivative of f^T u(X)
        eps = 1e-6
        node_idx, coord_idx = 5, 0
        c_p = h_mesh.coords.copy(); c_p[node_idx, coord_idx] += eps
        c_m = h_mesh.coords.copy(); c_m[node_idx, coord_idx] -= eps
        sp = HiDeNNFEMSolver3D(UnstructuredMesh3D(c_p, h_mesh.conn, "hex8", E0=70_000.0, nu=0.33), fd_h, penal=1.0, hex_formulation=form)  # type: ignore[arg-type]
        sm = HiDeNNFEMSolver3D(UnstructuredMesh3D(c_m, h_mesh.conn, "hex8", E0=70_000.0, nu=0.33), fd_h, penal=1.0, hex_formulation=form)  # type: ignore[arg-type]
        fd_val = (float(sp.solve_static(rho_1, f_h)["compliance_Nmm"]) - float(sm.solve_static(rho_1, f_h)["compliance_Nmm"])) / (2.0 * eps)
        ad_val = float(gx[node_idx, coord_idx])
        assert abs(ad_val - fd_val) / max(abs(fd_val), 1e-12) < 1e-5, f"{form} dC/dX mismatch: ad={ad_val}, fd={fd_val}"

        # Verify r-adaptivity step accepts and strictly increases compliance (decreases Pi)
        res_r = slv.run_r_adaptivity_steps(rho_1, f_h, movable_node_mask=np.array([i == 5 for i in range(8)]), n_steps=2, step_scale=0.05)
        assert res_r.final_compliance_Nmm >= res_r.initial_compliance_Nmm

    # Single curved Tet10 finite-difference dC/dX check
    corners = np.array([[0.0, 0.0, 0.0], [10.0, 0.4, -0.2], [0.3, 9.0, 0.3], [-0.2, 0.5, 7.5]], dtype=np.float64)
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    mids = np.array([0.5 * (corners[a] + corners[b]) + np.array([0.08, -0.05, 0.04]) for a, b in edges])
    t_coords = np.vstack([corners, mids])
    t_mesh = UnstructuredMesh3D(t_coords, np.arange(10, dtype=np.int64).reshape(1, 10), "tet10", E0=70_000.0, nu=0.33)
    fd_t = np.array([0, 1, 2, 6, 7, 8, 9, 10, 11], dtype=np.int64)
    f_t = np.zeros(30, dtype=np.float64)
    f_t[3 * 1 + 2] = -300.0
    slv_t = HiDeNNFEMSolver3D(t_mesh, fd_t, penal=1.0)
    u0_t = slv_t.solve_static(rho_1, f_t)["u_glob"]
    gx_t = slv_t.compute_node_coordinate_sensitivity(rho_1, u0_t)
    eps = 1e-6
    node_idx, coord_idx = 4, 1
    cp = t_coords.copy(); cp[node_idx, coord_idx] += eps
    cm = t_coords.copy(); cm[node_idx, coord_idx] -= eps
    sp_t = HiDeNNFEMSolver3D(UnstructuredMesh3D(cp, t_mesh.conn, "tet10", E0=70_000.0, nu=0.33), fd_t, penal=1.0)
    sm_t = HiDeNNFEMSolver3D(UnstructuredMesh3D(cm, t_mesh.conn, "tet10", E0=70_000.0, nu=0.33), fd_t, penal=1.0)
    fd_val_t = (float(sp_t.solve_static(rho_1, f_t)["compliance_Nmm"]) - float(sm_t.solve_static(rho_1, f_t)["compliance_Nmm"])) / (2.0 * eps)
    ad_val_t = float(gx_t[node_idx, coord_idx])
    assert abs(ad_val_t - fd_val_t) / max(abs(fd_val_t), 1e-12) < 1e-5, f"tet10 dC/dX mismatch: ad={ad_val_t}, fd={fd_val_t}"


def test_chidenn_consistent_mass_and_matrix_free_buckling() -> None:
    """Verify ``matvec_M``, ``matvec_KG``, and matrix-free ``C-HiDeNN p=2`` Euler buckling (< 3%)."""
    Lx, Ly, Lz, E0, nu, rho_m = 60.0, 20.0, 10.0, 70_000.0, 0.30, 2.7e-9
    rho_3d = np.full((6, 2, 2), rho_m, dtype=np.float64)
    rng = np.random.default_rng(12)

    # Consistent C-HiDeNN mass symmetry & exact total mass conservation
    td_ch = CHiDeNNTDSolver3D(nx=6, ny=2, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, use_chidenn=True)
    v1 = rng.standard_normal(3 * td_ch.n_nodes)
    v2 = rng.standard_normal(3 * td_ch.n_nodes)
    mv1 = td_ch.matvec_M(rho_3d, v1).ravel()
    mv2 = td_ch.matvec_M(rho_3d, v2).ravel()
    assert abs(float(v2 @ mv1) - float(v1 @ mv2)) / max(abs(float(v2 @ mv1)), 1e-30) < 1e-13
    ones_x = np.zeros(3 * td_ch.n_nodes, dtype=np.float64)
    ones_x[0::3] = 1.0
    m_tot_exact = rho_m * Lx * Ly * Lz
    m_tot_mv = float(ones_x @ td_ch.matvec_M(rho_3d, ones_x).ravel())
    assert abs(m_tot_mv - m_tot_exact) / m_tot_exact < 1e-12

    # Matrix-free K_G exact parity vs assembled K_G when use_chidenn=False
    td_p1 = CHiDeNNTDSolver3D(nx=6, ny=2, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, use_chidenn=False)
    m_h8 = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu)
    u_pre = 1e-3 * rng.standard_normal(m_h8.n_dof)
    e_3d = np.full((6, 2, 2), E0, dtype=np.float64)
    kg_mat = assemble_geometric_stiffness_hex8(m_h8, u_pre)
    kg_mv_p1 = td_p1.matvec_KG(e_3d, u_pre, v1).ravel()
    kg_ref_p1 = kg_mat @ v1
    assert float(np.linalg.norm(kg_mv_p1 - kg_ref_p1)) / max(float(np.linalg.norm(kg_ref_p1)), 1e-30) < 1e-12

    # Symmetry of C-HiDeNN p=2 matvec_KG
    kg_v1 = td_ch.matvec_KG(e_3d, u_pre, v1).ravel()
    kg_v2 = td_ch.matvec_KG(e_3d, u_pre, v2).ravel()
    assert abs(float(v2 @ kg_v1) - float(v1 @ kg_v2)) / max(abs(float(v2 @ kg_v1)), 1e-30) < 1e-12

    # Matrix-free C-HiDeNN p=2 Euler column buckling (300x20x10, 0 B 3D K / K_G)
    Lx_e, Ly_e, Lz_e, p_ref = 300.0, 20.0, 10.0, 1000.0
    lam_euler = (math.pi**2) * E0 * (Ly_e * (Lz_e**3) / 12.0) / (4.0 * Lx_e * Lx_e) / p_ref
    fd_e, _, f_e, e_e = _make_cantilever_setup(16, 2, 2, Lx_e, Ly_e, Lz_e, E0, Fz=0.0, Fx=-p_ref)
    td_e = CHiDeNNTDSolver3D(nx=16, ny=2, nz=2, Lx=Lx_e, Ly=Ly_e, Lz=Lz_e, E0=E0, nu=nu, use_chidenn=True)
    res_mf = solve_linear_buckling_chidenn(td_e, e_e, f_e, fd_e, n_modes=2, preconditioner="gmg")
    assert res_mf.k_mem_mb == 0.0
    assert res_mf.mesh_type == "chidenn_p2"
    assert res_mf.critical_load_factor is not None
    err_e = abs(res_mf.critical_load_factor - lam_euler) / lam_euler
    assert err_e < 0.03, f"Matrix-free C-HiDeNN Euler error {err_e * 100:.2f}% >= 3%"
    assert max(res_mf.mode_residuals) < 1e-5


if __name__ == "__main__":
    test_chidenn_thin_axis_n2_and_material_aware_patch_clipping()
    test_chidenn_separated_bbar_incompressible_and_p_multigrid_speedup()
    test_hidenn_fem_r_adaptivity_tet10_and_hex8_q1m6_bbar()
    test_chidenn_consistent_mass_and_matrix_free_buckling()
    print("All v3.39.0 HiDeNN 5-pillar upgrade tests passed.")
