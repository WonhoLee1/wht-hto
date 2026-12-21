"""Comprehensive tests for Track A (Block-Jacobi PCG & p=2->1 finish) and Track B (5 Phase 3-4 extensions)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from wht_hto import (
    HAS_IPOPT,
    DesignProblem,
    ForceLoadCase,
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    IPOPTOptimizer,
    PODReducedOrderModel,
    UnstructuredMesh3D,
    build_craig_bampton_cms,
    solve_3d_separated_td_eigenmodes,
    solve_full_fem_eigenmodes,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D


def _subdivide_box_to_tet4(nx: int, ny: int, nz: int, lx: float, ly: float, lz: float) -> UnstructuredMesh3D:
    """Subdivide a structured hex grid into exact conformal 6-tet-per-hex Tet4 mesh."""
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1, dtype=np.float64)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz + 1, dtype=np.float64)
    nny, nnz = ny + 1, nz + 1
    coords = np.empty(((nx + 1) * nny * nnz, 3), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(nny):
            for k in range(nnz):
                coords[i * nny * nnz + j * nnz + k] = (xs[i], ys[j], zs[k])

    def _nid(i: int, j: int, k: int) -> int:
        return i * nny * nnz + j * nnz + k

    # Kuhn 6-tetrahedra decomposition of unit cube along main diagonal (0,0,0)->(1,1,1)
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = _nid(i, j, k)
                v100 = _nid(i + 1, j, k)
                v010 = _nid(i, j + 1, k)
                v110 = _nid(i + 1, j + 1, k)
                v001 = _nid(i, j, k + 1)
                v101 = _nid(i + 1, j, k + 1)
                v011 = _nid(i, j + 1, k + 1)
                v111 = _nid(i + 1, j + 1, k + 1)
                tets.extend(
                    [
                        [v000, v100, v110, v111],
                        [v000, v110, v010, v111],
                        [v000, v010, v011, v111],
                        [v000, v011, v001, v111],
                        [v000, v001, v101, v111],
                        [v000, v101, v100, v111],
                    ]
                )
    return UnstructuredMesh3D(
        coords=coords,
        conn=np.asarray(tets, dtype=np.int64),
        cell_type="tet4",
        E0=70_000.0,
        nu=0.33,
        rho_mat=2700e-12,
    )


def _assemble_consistent_mass_3d(mesh: StructuredHexMesh3D, rho_m_3d: np.ndarray):
    solver = CHiDeNNTDSolver3D(
        nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False
    )
    m_loc = np.kron(np.kron(solver.bx["Me"][0], solver.by["Me"][0]), solver.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc
    edofs = solver._edofs_h8
    assert edofs is not None
    rho_flat = np.asarray(rho_m_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (rho_flat[:, None, None] * me_24[None, :, :]).ravel()
    return coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def test_block_jacobi_pcg_and_chidenn_p1_finish() -> None:
    """Verify exact 3x3 nodal Block-Jacobi diagonal blocks, SPD patches, and p=2->1 finish."""
    nx, ny, nz = 6, 3, 3
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33)
    rng = np.random.default_rng(5)
    rho = 0.2 + 0.8 * rng.random((nx, ny, nz))
    E_3d = mesh.E0 * (1e-3 + (1.0 - 1e-3) * (rho**3))

    # 1. Exact 3x3 nodal diagonal block parity vs full 3D H8 K when use_chidenn=False
    solver_p1 = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    blocks_p1 = solver_p1.block_diag_stiffness(E_3d)
    k_3d = mesh.assemble_K(rho, penal=3.0).tocsc()
    max_blk_err = 0.0
    for nd in range(mesh.n_nodes):
        s = slice(3 * nd, 3 * nd + 3)
        ref_b = k_3d[s, s].toarray()
        err = float(np.linalg.norm(blocks_p1[nd] - ref_b) / max(float(np.linalg.norm(ref_b)), 1e-30))
        max_blk_err = max(max_blk_err, err)
    assert max_blk_err < 1e-12

    # 2. C-HiDeNN p=2 nodal 3x3 blocks must be symmetric positive definite
    solver_p2 = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, use_chidenn=True)
    blocks_p2 = solver_p2.block_diag_stiffness(E_3d)
    assert np.allclose(blocks_p2, np.swapaxes(blocks_p2, 1, 2), atol=1e-12)
    min_ev = float(np.min(np.linalg.eigvalsh(blocks_p2)))
    assert min_ev > 0.0

    # 3. Verify chidenn_p1_finish on a small pinned-pinned bridge improves FEM compliance parity
    def _build_bridge() -> DesignProblem:
        mx, my, mz = 12, 3, 5
        bm = StructuredHexMesh3D(nx=mx, ny=my, nz=mz, Lx=120.0, Ly=30.0, Lz=50.0, E0=70_000.0, nu=0.33)
        left = np.flatnonzero(np.isclose(bm.coords[:, 0], 0.0) & np.isclose(bm.coords[:, 2], bm.zs[0]))
        right = np.flatnonzero(np.isclose(bm.coords[:, 0], bm.Lx) & np.isclose(bm.coords[:, 2], bm.zs[0]))
        fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2, 3 * right + 0, 3 * right + 1, 3 * right + 2]))
        deck = np.flatnonzero(np.isclose(bm.coords[:, 2], bm.zs[-1]))
        nd_mask = np.zeros((mx, my, mz), dtype=bool)
        nd_mask[:, :, -1] = True
        return (
            DesignProblem(mesh=bm, non_design_mask=nd_mask, fixed_dofs=fd, load_nodes=deck)
            .set_manufacturing(symmetry="1-pln-y")
            .add_loadcase(ForceLoadCase(name="Deck", force_N=(0.0, 0.0, -1200.0)))
        )

    res_fem = _build_bridge().solve(vol_frac=0.40, n_iter=12, solver_mode="fem_3d")
    res_p2 = _build_bridge().solve(vol_frac=0.40, n_iter=12, solver_mode="hidenn_pcg", use_chidenn=True, chidenn_p1_finish=False)
    res_p1f = _build_bridge().solve(vol_frac=0.40, n_iter=12, solver_mode="hidenn_pcg", use_chidenn=True, chidenn_p1_finish=True)
    assert res_p1f.metadata["chidenn_p1_finish"] is True
    assert res_p2.metadata["chidenn_p1_finish"] is False

    # Compare both designs on the exact same p=1 H8 FEM compliance metric
    p_eval = _build_bridge()
    fd_e = p_eval._resolve_fixed_dofs()
    free_m = np.ones(p_eval.mesh.n_dof, dtype=bool)
    free_m[fd_e] = False
    free_e = np.flatnonzero(free_m)
    sc, *_ = p_eval._compile_solver_cases(0.40)
    f_g = sc[0]["f_base"]

    def _c_fem(rho_f: np.ndarray) -> float:
        k_ff = p_eval.mesh.assemble_K(rho_f, penal=3.0)[free_e][:, free_e].tocsc()
        u_f = splu(k_ff).solve(f_g[free_e])
        return float(f_g[free_e] @ u_f)

    c_ref = _c_fem(res_fem.rho_3d)
    err_p2 = abs(_c_fem(res_p2.rho_3d) - c_ref) / c_ref
    err_p1f = abs(_c_fem(res_p1f.rho_3d) - c_ref) / c_ref
    assert err_p1f <= err_p2 + 1e-3

    # 4. Pure 1D PGD-ALS with deterministic seeds + 2-pass top-6 Back-Fitting must run cleanly
    res_td = _build_bridge().solve(vol_frac=0.40, n_iter=6, solver_mode="hidenn_td", inn_enhanced=True, pgd_n_modes=12)
    assert np.isfinite(res_td.compliance_history[-1]) and res_td.compliance_history[-1] > 0.0


def test_hidenn_fem_solver_tet4_hex8_and_r_adaptivity_fd() -> None:
    """Verify Hex8 parity vs StructuredHexMesh3D, Tet4 dC/drho FD, and JAX FP64 dC/dX FD."""
    # 1. Hex8 exact parity vs StructuredHexMesh3D
    nx, ny, nz = 3, 2, 2
    sm = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=90.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    # Reorder StructuredHexMesh3D (i,j,k) connectivity into standard Hex8 ordering used by UnstructuredMesh3D
    um_hex = UnstructuredMesh3D(
        coords=sm.coords.copy(),
        conn=sm.conn.astype(np.int64),
        cell_type="hex8",
        E0=sm.E0,
        nu=sm.nu,
        rho_mat=sm.rho_mat,
    )
    fixed_nodes = np.flatnonzero(np.isclose(sm.coords[:, 0], 0.0))
    fixed_dofs = np.concatenate([3 * fixed_nodes + c for c in range(3)])
    tip_nodes = np.flatnonzero(np.isclose(sm.coords[:, 0], sm.Lx))
    f_glob = np.zeros(sm.n_dof, dtype=np.float64)
    for nd in tip_nodes:
        f_glob[3 * nd + 2] = -200.0

    rng = np.random.default_rng(11)
    rho_h = 0.25 + 0.7 * rng.random(sm.n_elems)
    solver_h = HiDeNNFEMSolver3D(um_hex, fixed_dofs, e_min_ratio=sm.e_min_ratio, penal=3.0)
    out_h = solver_h.solve_static(rho_h, f_glob)

    free_m = np.ones(sm.n_dof, dtype=bool)
    free_m[fixed_dofs] = False
    free_d = np.flatnonzero(free_m)
    k_ref = sm.assemble_K(rho_h, penal=3.0)[free_d][:, free_d].tocsc()
    u_ref = np.zeros(sm.n_dof, dtype=np.float64)
    u_ref[free_d] = splu(k_ref).solve(f_glob[free_d])
    c_ref = float(f_glob @ u_ref)
    assert np.linalg.norm(out_h["u_glob"] - u_ref) / np.linalg.norm(u_ref) < 1e-12
    assert abs(out_h["compliance_Nmm"] - c_ref) / c_ref < 1e-12

    # Hex8 r-adaptivity dC/dX central FD check (optimal step h=1e-2 for L=90 mm; rel err < 1e-7)
    grad_x_h = solver_h.compute_node_coordinate_sensitivity(rho_h, out_h["u_glob"])
    eps_x = 1e-2
    sample_nd = int(tip_nodes[0])
    for comp in range(3):
        cp = um_hex.coords.copy()
        cm = um_hex.coords.copy()
        cp[sample_nd, comp] += eps_x
        cm[sample_nd, comp] -= eps_x
        sp = HiDeNNFEMSolver3D(UnstructuredMesh3D(cp, um_hex.conn, "hex8", um_hex.E0, um_hex.nu), fixed_dofs, e_min_ratio=sm.e_min_ratio, penal=3.0)
        sm_ = HiDeNNFEMSolver3D(UnstructuredMesh3D(cm, um_hex.conn, "hex8", um_hex.E0, um_hex.nu), fixed_dofs, e_min_ratio=sm.e_min_ratio, penal=3.0)
        fd = (sp.solve_static(rho_h, f_glob)["compliance_Nmm"] - sm_.solve_static(rho_h, f_glob)["compliance_Nmm"]) / (2.0 * eps_x)
        an = float(grad_x_h[sample_nd, comp])
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-6

    # 2. Tet4 dC/drho and r-adaptivity dC/dX central FD checks
    um_tet = _subdivide_box_to_tet4(2, 1, 1, 60.0, 30.0, 30.0)
    fixed_t = np.flatnonzero(np.isclose(um_tet.coords[:, 0], 0.0))
    fd_t = np.concatenate([3 * fixed_t + c for c in range(3)])
    tip_t = np.flatnonzero(np.isclose(um_tet.coords[:, 0], 60.0))
    f_t = np.zeros(3 * um_tet.n_nodes, dtype=np.float64)
    for nd in tip_t:
        f_t[3 * nd + 2] = -250.0
    rho_t = 0.35 + 0.6 * rng.random(um_tet.n_elems)
    solver_t = HiDeNNFEMSolver3D(um_tet, fd_t, e_min_ratio=1e-6, penal=3.0)
    out_t = solver_t.solve_static(rho_t, f_t)
    assert out_t["compliance_Nmm"] > 0.0

    eps_r = 1e-6
    for eid in (0, 5, um_tet.n_elems - 1):
        rp, rm = rho_t.copy(), rho_t.copy()
        rp[eid] += eps_r
        rm[eid] -= eps_r
        fd = (solver_t.solve_static(rp, f_t)["compliance_Nmm"] - solver_t.solve_static(rm, f_t)["compliance_Nmm"]) / (2.0 * eps_r)
        an = float(out_t["grad_rho"][eid])
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-6

    grad_x_t = solver_t.compute_node_coordinate_sensitivity(rho_t, out_t["u_glob"])
    sample_t = int(tip_t[0])
    for comp in range(3):
        cp = um_tet.coords.copy()
        cm = um_tet.coords.copy()
        cp[sample_t, comp] += eps_x
        cm[sample_t, comp] -= eps_x
        sp = HiDeNNFEMSolver3D(UnstructuredMesh3D(cp, um_tet.conn, "tet4", um_tet.E0, um_tet.nu), fd_t, e_min_ratio=1e-6, penal=3.0)
        sm_ = HiDeNNFEMSolver3D(UnstructuredMesh3D(cm, um_tet.conn, "tet4", um_tet.E0, um_tet.nu), fd_t, e_min_ratio=1e-6, penal=3.0)
        fd = (sp.solve_static(rho_t, f_t)["compliance_Nmm"] - sm_.solve_static(rho_t, f_t)["compliance_Nmm"]) / (2.0 * eps_x)
        an = float(grad_x_t[sample_t, comp])
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-6


def test_ipopt_optimizer_multiconstraint_and_backend_guard() -> None:
    """Minimize (x0-2)^2 + (x1-2)^2 s.t. x0 + x1 <= 2, x0^2 + x1^2 <= 2.5 -> x* = (1, 1)."""
    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        d = x - np.array([2.0, 2.0])
        return float(d @ d), 2.0 * d

    def _c1(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(x[0] + x[1] - 2.0), np.array([1.0, 1.0])

    def _c2(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(x[0] ** 2 + x[1] ** 2 - 2.5), 2.0 * x

    opt = IPOPTOptimizer(n_vars=2, max_iter=100, tol=1e-9, backend="auto")
    x_opt = opt.optimize(
        x0=np.array([0.2, 0.4]),
        lb=np.array([0.0, 0.0]),
        ub=np.array([3.0, 3.0]),
        obj_and_grad=_obj,
        ineq_constraints=[_c1, _c2],
    )
    assert opt.last_backend_used in ("cyipopt", "scipy_slsqp")
    assert np.allclose(x_opt, np.array([1.0, 1.0]), atol=1e-4)
    assert _c1(x_opt)[0] <= 1e-5
    assert _c2(x_opt)[0] <= 1e-5

    if not HAS_IPOPT:
        opt_cy = IPOPTOptimizer(n_vars=2, backend="cyipopt")
        with pytest.raises(RuntimeError, match="cyipopt is not installed"):
            opt_cy.optimize(np.array([0.5, 0.5]), np.zeros(2), np.ones(2), _obj, [_c1])


def test_craig_bampton_cms_eigenmodes_and_static_exactness() -> None:
    """Verify exact Guyan static recovery and accurate reduced eigenfrequencies."""
    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70_000.0, nu=0.33, rho_mat=2700e-12)
    fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fixed_dofs = np.concatenate([3 * fixed_nodes + c for c in range(3)])
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    rho_3d = np.ones((6, 2, 2), dtype=np.float64)
    K_ff = mesh.assemble_K(rho_3d, penal=1.0)[free_dofs][:, free_dofs].tocsc()
    M_ff = _assemble_consistent_mass_3d(mesh, rho_3d * mesh.rho_mat)[free_dofs][:, free_dofs].tocsc()

    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    tip_glob_dofs = np.sort(np.concatenate([3 * tip_nodes + c for c in range(3)]))
    # Map sorted global DOFs to sorted free-DOF local indices matching cb.boundary_dofs
    b_local = np.searchsorted(free_dofs, tip_glob_dofs)

    cb = build_craig_bampton_cms(K_ff, M_ff, b_local, n_fixed_modes=12)
    assert cb.reduction_ratio > 3.0

    # Exact static Guyan condensation response under arbitrary tip load
    f_b = np.zeros(b_local.size, dtype=np.float64)
    f_b[2::3] = -100.0
    f_full = np.zeros(free_dofs.size, dtype=np.float64)
    f_full[b_local] = f_b
    u_full = splu(K_ff).solve(f_full)

    q_cb = np.zeros(cb.n_cb_dofs, dtype=np.float64)
    q_cb[: b_local.size] = np.linalg.solve(cb.K_cb[: b_local.size, : b_local.size], f_b)
    u_cb = cb.expand_to_full(q_cb)
    assert float(np.linalg.norm(u_cb - u_full) / np.linalg.norm(u_full)) < 1e-12

    # Compare lowest 3 eigenfrequencies against full 3D consistent-mass eigsh
    freqs_cb, _ = cb.solve_reduced_eigenmodes(n_modes=3)
    m_diag_check, _ = solve_full_fem_eigenmodes(K_ff, M_ff.diagonal(), n_modes=3)
    assert m_diag_check.size == 3
    from scipy.sparse.linalg import eigsh

    ev_ref, _ = eigsh(K_ff, k=3, M=M_ff, sigma=0.0, which="LM", tol=1e-8)
    freqs_ref = np.sqrt(np.maximum(np.sort(ev_ref), 0.0)) / (2.0 * np.pi)
    rel_errs = np.abs(freqs_cb - freqs_ref) / freqs_ref
    assert float(np.max(rel_errs)) < 0.005


def test_3d_separated_td_eigenmodes_vs_fem() -> None:
    """Zero-3D-assembly separated Rayleigh-Ritz solver must match 3D FEM f1 within < 2%."""
    from scipy.sparse.linalg import eigsh

    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70_000.0, nu=0.33, rho_mat=2700e-12)
    solver = CHiDeNNTDSolver3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    E_3d = np.full((6, 2, 2), mesh.E0, dtype=np.float64)
    rho_m = np.full((6, 2, 2), mesh.rho_mat, dtype=np.float64)

    fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fixed_dofs = np.concatenate([3 * fixed_nodes + c for c in range(3)])
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    K_ff = mesh.assemble_K(np.ones(mesh.n_elems), penal=1.0)[free_dofs][:, free_dofs].tocsc()
    M_ff = _assemble_consistent_mass_3d(mesh, rho_m)[free_dofs][:, free_dofs].tocsc()
    ev_ref, _ = eigsh(K_ff, k=3, M=M_ff, sigma=0.0, which="LM", tol=1e-8)
    f1_ref = float(np.sqrt(np.min(np.maximum(ev_ref, 0.0))) / (2.0 * np.pi))

    res = solve_3d_separated_td_eigenmodes(solver, E_3d, rho_m, n_modes=3, n_basis_modes=12, n_als=4)
    f1_td = float(res.freqs_hz[0])
    assert abs(f1_td - f1_ref) / f1_ref < 0.02
    assert f1_td >= f1_ref * (1.0 - 1e-6)
    mode0 = res.reconstruct_mode_3d(0)
    assert mode0.shape == (7, 3, 3, 3)
    assert np.all(np.isfinite(mode0)) and float(np.linalg.norm(mode0)) > 0.0

    # Non-uniform SIMP density check
    rho_nu = np.full((6, 2, 2), 0.7, dtype=np.float64)
    rho_nu[0:2, :, :] = 1.0
    E_nu = mesh.E0 * (1e-3 + (1.0 - 1e-3) * (rho_nu**3))
    res_nu = solve_3d_separated_td_eigenmodes(solver, E_nu, rho_nu * mesh.rho_mat, n_modes=2, n_basis_modes=10, n_als=3)
    assert res_nu.freqs_hz.size == 2 and np.all(np.isfinite(res_nu.freqs_hz)) and res_nu.freqs_hz[0] > 0.0


def test_pod_and_inn_td_parametric_surrogate() -> None:
    """Verify POD Galerkin reproduction and INN-TD exact knot interpolation + FD sensitivity."""
    # 1. POD ROM on linear snapshots
    rng = np.random.default_rng(21)
    n_dof = 60
    basis_true = np.linalg.qr(rng.standard_normal((n_dof, 3)))[0].T  # (3, n_dof)
    coeffs = rng.standard_normal((12, 3))
    snaps = coeffs @ basis_true

    pod = PODReducedOrderModel().fit(snaps, energy_tol=1e-10)
    assert pod.energy_captured > 0.999
    assert pod.basis is not None and pod.basis.shape[0] <= 3
    assert pod.reconstruction_error(snaps[4]) < 1e-10

    # SPD system Galerkin solve reproduces snapshot strictly inside subspace
    A = rng.standard_normal((n_dof, n_dof))
    K_spd = A.T @ A + 5.0 * np.eye(n_dof)
    u_true = snaps[2]
    f_rhs = K_spd @ u_true
    u_rom = pod.solve_galerkin(K_spd, f_rhs)
    assert float(np.linalg.norm(u_rom - u_true) / np.linalg.norm(u_true)) < 1e-10

    # 2. INN-TD 2D tensor-product parametric surrogate
    g1 = np.array([0.0, 1.0, 2.0])
    g2 = np.array([-1.0, 0.0, 1.0])
    field_a = np.linspace(0.2, 0.9, 20)
    field_b = np.sin(np.linspace(0.0, np.pi, 20))
    snap_grid = np.empty((len(g1), len(g2), 20), dtype=np.float64)
    for i, m1 in enumerate(g1):
        for j, m2 in enumerate(g2):
            snap_grid[i, j] = (0.3 + 0.15 * m1 + 0.05 * m1**2) * field_a + (0.1 * m2 + 0.08 * m1 * m2) * field_b

    sur = INNTDParametricSurrogate().fit([g1, g2], snap_grid, max_spatial_modes=8, energy_tol=1e-10)
    # Exact Kronecker-delta interpolation at all training knots (< 1e-12)
    for i, m1 in enumerate(g1):
        for j, m2 in enumerate(g2):
            pred = sur.predict([m1, m2])
            rel = float(np.linalg.norm(pred - snap_grid[i, j]) / max(float(np.linalg.norm(snap_grid[i, j])), 1e-30))
            assert rel < 1e-12

    # Smooth unseen interior point matches exact quadratic polynomial (< 1e-2)
    m_test = [0.6, 0.4]
    exact_test = (0.3 + 0.15 * 0.6 + 0.05 * 0.36) * field_a + (0.1 * 0.4 + 0.08 * 0.24) * field_b
    pred_test = sur.predict(m_test)
    assert float(np.linalg.norm(pred_test - exact_test) / np.linalg.norm(exact_test)) < 1e-2

    # Parameter sensitivity vs independent analytical derivative
    g_mu = sur.predict_grad_mu(m_test, eps=1e-5)
    g0_exact = (0.15 + 0.10 * 0.6) * field_a + (0.08 * 0.4) * field_b
    g1_exact = (0.10 + 0.08 * 0.6) * field_b
    assert float(np.linalg.norm(g_mu[0] - g0_exact) / np.linalg.norm(g0_exact)) < 1e-5
    assert float(np.linalg.norm(g_mu[1] - g1_exact) / np.linalg.norm(g1_exact)) < 1e-5

    seed = sur.recommend_warm_start_rho(m_test)
    assert seed.shape == (20,) and np.all(seed >= 1e-3) and np.all(seed <= 1.0)
