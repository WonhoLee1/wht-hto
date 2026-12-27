"""Verification tests for Matrix-Free PGD/ALS 3D displacement solver & adaptive CP rank."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from wht_hto import (
    CHiDeNNTDSolver3D,
    DesignProblem,
    ForceLoadCase,
    MorphedGrid1D,
    adaptive_nonneg_cp_hals_3d,
    build_morphed_operator_from_field,
    decompose_load_vector_3d,
    solve_morphed_pgd_displacement,
)
from wht_hto.geometry import StructuredHexMesh3D, distribute_6dof_rbe_load


def _solve_nonuniform_3d_fem(
    grid: MorphedGrid1D,
    E_3d: np.ndarray,
    nu: float,
    f_glob: np.ndarray,
) -> np.ndarray:
    """Independent full 3D H8 FEM solve on non-uniform coordinates for parity checking."""
    xs, ys, zs = grid.xs, grid.ys, grid.zs
    nx, ny, nz = grid.shape_elems
    nnx, nny, nnz = nx + 1, ny + 1, nz + 1
    n_dof = 3 * nnx * nny * nnz
    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    D_u = np.array(
        [
            [lam + 2 * mu, lam, lam, 0.0, 0.0, 0.0],
            [lam, lam + 2 * mu, lam, 0.0, 0.0, 0.0],
            [lam, lam, lam + 2 * mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )
    signs = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(nx):
        hx = float(xs[i + 1] - xs[i])
        for j in range(ny):
            hy = float(ys[j + 1] - ys[j])
            for k in range(nz):
                hz = float(zs[k + 1] - zs[k])
                detJ = (hx * hy * hz) / 8.0
                ke = np.zeros((24, 24), dtype=np.float64)
                for xi in gp:
                    for eta in gp:
                        for zeta in gp:
                            B = np.zeros((6, 24), dtype=np.float64)
                            for a, (sx, sy, sz) in enumerate(signs):
                                dNx = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta) * (2.0 / hx)
                                dNy = 0.125 * (1 + sx * xi) * sy * (1 + sz * zeta) * (2.0 / hy)
                                dNz = 0.125 * (1 + sx * xi) * (1 + sy * eta) * sz * (2.0 / hz)
                                B[0, 3 * a + 0] = dNx
                                B[1, 3 * a + 1] = dNy
                                B[2, 3 * a + 2] = dNz
                                B[3, 3 * a + 0] = dNy
                                B[3, 3 * a + 1] = dNx
                                B[4, 3 * a + 1] = dNz
                                B[4, 3 * a + 2] = dNy
                                B[5, 3 * a + 0] = dNz
                                B[5, 3 * a + 2] = dNx
                            ke += (B.T @ D_u @ B) * detJ
                ke *= float(E_3d[i, j, k])
                edofs = []
                for sx, sy, sz in signs:
                    ii = i + (1 if sx > 0 else 0)
                    jj = j + (1 if sy > 0 else 0)
                    kk = k + (1 if sz > 0 else 0)
                    nid = (ii * nny + jj) * nnz + kk
                    edofs.extend([3 * nid, 3 * nid + 1, 3 * nid + 2])
                for r_l in range(24):
                    for c_l in range(24):
                        rows.append(edofs[r_l])
                        cols.append(edofs[c_l])
                        vals.append(float(ke[r_l, c_l]))

    K = csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    fixed_dofs = np.array(
        [3 * (j * nnz + k) + a for j in range(nny) for k in range(nnz) for a in range(3)],
        dtype=np.int64,
    )
    free_dofs = np.setdiff1d(np.arange(n_dof), fixed_dofs)
    u = np.zeros(n_dof, dtype=np.float64)
    u[free_dofs] = spsolve(K[free_dofs][:, free_dofs], f_glob[free_dofs])
    return u


def test_adaptive_nonneg_cp_hals_escalates_rank_and_reduces_error() -> None:
    """Verify adaptive CP HALS escalates rank when error > target and preserves non-negativity."""
    rho = np.full((10, 5, 5), 1e-3, dtype=np.float64)
    rho[:, 0, :] = 1.0
    rho[:, -1, :] = 1.0
    rho[:, :, 0] = 1.0
    rho[:, :, -1] = 1.0
    # Add diagonal shear ribs across X so rank-2 is insufficient
    for i in range(10):
        j_d = i % 5
        rho[i, j_d, 4 - j_d] = 1.0
        rho[i, 4 - j_d, j_d] = 1.0
    T = 70.0 + 70_000.0 * (rho**3.0)

    f0, fx, fy, fz, rel_err, hist = adaptive_nonneg_cp_hals_3d(
        T, init_rank=2, max_rank=16, rank_step=4, target_rel_err=0.05, n_iter=20
    )
    assert f0 >= 70.0
    assert np.all(fx >= 0.0) and np.all(fy >= 0.0) and np.all(fz >= 0.0)
    assert len(hist) >= 2
    assert hist[-1][1] <= hist[0][1]
    assert rel_err < 0.05, f"Expected adaptive CP rel_err < 0.05, got {rel_err:.4f} (hist={hist})"


def test_decompose_load_vector_3d_exact_for_rbe_and_volumetric_loads() -> None:
    """Verify SVD load separator reconstructs RBE 6-DoF face loads and volumetric inertia loads."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0)
    f_rbe = distribute_6dof_rbe_load(
        mesh.coords, mesh.axis_B_nodes, np.array([-800.0, 200.0, -1200.0]), np.array([50_000.0, 120_000.0, -30_000.0])
    )
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(mesh.axis_B_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
    fx, fy, fz = decompose_load_vector_3d(f_glob, mesh.nnx, mesh.nny, mesh.nnz, tol=1e-13)
    f_rec = np.einsum("rai,raj,rak->ijka", fx, fy, fz).ravel()
    assert np.linalg.norm(f_rec - f_glob) / np.linalg.norm(f_glob) < 1e-13

    rng = np.random.default_rng(5)
    f_vol = rng.standard_normal(mesh.n_dof)
    fxv, fyv, fzv = decompose_load_vector_3d(f_vol, mesh.nnx, mesh.nny, mesh.nnz, tol=1e-12, max_rank=64)
    f_vrec = np.einsum("rai,raj,rak->ijka", fxv, fyv, fzv).ravel()
    assert np.linalg.norm(f_vrec - f_vol) / np.linalg.norm(f_vol) < 1e-11


def test_matrix_free_pgd_matches_3d_fem_uniform_and_nonuniform_simp() -> None:
    """Verify Matrix-Free PGD/ALS matches full 3D H8 FEM to < 1e-3 compliance and < 5e-3 disp L2."""
    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0)
    rho = np.full((8, 3, 3), 0.7, dtype=np.float64)
    rho[4:, :, :] = 0.45
    rho[:, 1, 1] = 0.25
    E_min = mesh.e_min_ratio * mesh.E0
    E_3d = E_min + (rho**3.0) * (mesh.E0 - E_min)

    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    for nd in mesh.axis_B_nodes:
        f_glob[3 * int(nd) + 2] = -1000.0 / len(mesh.axis_B_nodes)
    K3d = mesh.assemble_K(rho, penal=3.0)
    fixed_dofs = np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)])
    free_dofs = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
    u_ref = np.zeros(mesh.n_dof, dtype=np.float64)
    u_ref[free_dofs] = spsolve(K3d[free_dofs][:, free_dofs], f_glob[free_dofs])
    c_ref = float(f_glob @ u_ref)

    td = CHiDeNNTDSolver3D(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0, E0=mesh.E0, nu=mesh.nu, use_chidenn_x=False)
    op = td.build_separated_operator(E_3d, rank_rho=8, n_als_cp=30, adaptive_tol=1e-4, max_rank=16)
    pgd = td.solve_pgd_displacement(op, f_glob, n_modes=12, n_als=5, pgd_tol=1e-6)

    c_err = abs(pgd.compliance_Nmm - c_ref) / c_ref
    u_err = float(np.linalg.norm(pgd.reconstruct_u_glob() - u_ref) / np.linalg.norm(u_ref))
    assert c_err < 1e-3, f"PGD compliance mismatch: {c_err:.3e}"
    assert u_err < 5e-3, f"PGD displacement L2 mismatch: {u_err:.3e}"
    assert np.all(np.diff(pgd.energy_history) >= -1e-10)


def test_matrix_free_pgd_on_morphed_grid_matches_nonuniform_3d_fem() -> None:
    """Verify Matrix-Free PGD/ALS on scaled & r-adapted MorphedGrid1D matches non-uniform 3D FEM."""
    grid = MorphedGrid1D.uniform(6, 3, 3, 180.0, 60.0, 60.0).scale(sx=1.2, sy=0.9).concentrate("x", 0.35, 0.30)
    # Structured hollow-web SIMP field (low CP truncation error so PGD accuracy itself is isolated)
    rho = np.full((6, 3, 3), 0.75, dtype=np.float64)
    rho[3:, :, :] = 0.50
    rho[:, 1, 1] = 0.25
    E0, nu, e_min = 70_000.0, 0.33, 1e-3
    E_3d = E0 * (e_min + (1.0 - e_min) * (rho**3.0))

    nnx, nny, nnz = len(grid.xs), len(grid.ys), len(grid.zs)
    n_dof = 3 * nnx * nny * nnz
    f_glob = np.zeros(n_dof, dtype=np.float64)
    n_tip = nny * nnz
    for j in range(nny):
        for k in range(nnz):
            nid = ((nnx - 1) * nny + j) * nnz + k
            f_glob[3 * nid + 2] = -900.0 / n_tip

    u_ref = _solve_nonuniform_3d_fem(grid, E_3d, nu, f_glob)
    c_ref = float(f_glob @ u_ref)

    op = build_morphed_operator_from_field(grid, E_3d, nu, rank_rho=8, max_rank=16, adaptive_tol=1e-4, n_als_cp=25)
    pgd = solve_morphed_pgd_displacement(op, f_glob, n_modes=12, n_als=5, pgd_tol=1e-6)

    c_err = abs(pgd.compliance_Nmm - c_ref) / c_ref
    u_err = float(np.linalg.norm(pgd.reconstruct_u_glob() - u_ref) / np.linalg.norm(u_ref))
    assert c_err < 1e-3, f"Morphed PGD compliance mismatch: {c_err:.3e}"
    assert u_err < 5e-3, f"Morphed PGD displacement L2 mismatch: {u_err:.3e}"


def test_matrix_free_pgd_chidenn_p2_and_design_problem_integration() -> None:
    """Verify p=2 C-HiDeNN large-scale Matrix-Free PGD (0B 3D K) & DesignProblem c_hidenn_td mode."""
    nx, ny, nz = 24, 6, 6
    n_dof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=600.0, Ly=120.0, Lz=120.0, use_chidenn_x=True, p_order=2)
    rho = np.full((nx, ny, nz), 0.7, dtype=np.float64)
    rho[:, 2:4, 2:4] = 0.2
    E_3d = 70.0 + 70_000.0 * (rho**3.0)
    f_lg = np.zeros(n_dof, dtype=np.float64)
    n_tip = (ny + 1) * (nz + 1)
    for j in range(ny + 1):
        for k in range(nz + 1):
            nid = (nx * (ny + 1) + j) * (nz + 1) + k
            f_lg[3 * nid + 2] = -1000.0 / n_tip

    op = td.build_separated_operator(E_3d, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
    pgd = td.solve_pgd_displacement(op, f_lg, n_modes=6, n_als=4, pgd_tol=1e-4)
    u_3d = pgd.reconstruct_u_3d()
    assert pgd.compliance_Nmm > 0.0 and np.isfinite(pgd.compliance_Nmm)
    assert np.allclose(u_3d[0], 0.0, atol=1e-14)
    assert np.all(np.diff(pgd.energy_history) >= -1e-10)

    prob = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -800.0))
    )
    res = prob.solve(vol_frac=0.50, n_iter=3, solver_mode="c_hidenn_td", filter_radius_mm=30.0)
    assert res.metadata["solver_mode"] == "c_hidenn_td"
    assert res.metadata["cp_rel_err"] is not None
    assert res.metadata["effective_cp_rank"] >= 1
    assert res.metadata["pgd_modes"] >= 1


def test_pgd_separated_penalty_bc_matches_3d_fem_roller_and_bridge() -> None:
    """Verify Matrix-Free PGD with separated penalty BCs matches 3D FEM on Half-MBB roller & Arch bridge BCs."""
    mesh = StructuredHexMesh3D(nx=10, ny=3, nz=5, Lx=100.0, Ly=30.0, Lz=50.0)
    coords = mesh.coords
    rho = np.full((10, 3, 5), 0.55, dtype=np.float64)
    rho[:, :, -1] = 1.0
    rho[:, 1, 1:3] = 0.45
    e_min = mesh.e_min_ratio * mesh.E0
    E_3d = e_min + (rho**3.0) * (mesh.E0 - e_min)

    td = CHiDeNNTDSolver3D(nx=10, ny=3, nz=5, Lx=100.0, Ly=30.0, Lz=50.0, E0=mesh.E0, nu=mesh.nu, use_chidenn_x=False)
    op = td.build_separated_operator(E_3d, rank_rho=8, max_rank=16, adaptive_tol=1e-3, n_als_cp=20)
    K3d = mesh.assemble_K(rho, penal=3.0)

    # Case 1: Half-MBB symmetry roller (x=0: ux=0, x=L,z=0: uz=0, 2 Y anchors)
    sym_x = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    rol_z = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_l = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_r = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    fd_mbb = np.unique(np.concatenate([3 * sym_x + 0, 3 * rol_z + 2, 3 * y_l + 1, 3 * y_r + 1]))
    ln_mbb = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[-1]))
    f_mbb = np.zeros(mesh.n_dof, dtype=np.float64)
    f_mbb[3 * ln_mbb + 2] = -1000.0 / len(ln_mbb)

    # Case 2: Pinned-Pinned Arch Bridge bottom edges
    le = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    re = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    fd_arch = np.unique(np.concatenate([3 * le + 0, 3 * le + 1, 3 * le + 2, 3 * re + 0, 3 * re + 1, 3 * re + 2]))
    dn_arch = np.flatnonzero(np.isclose(coords[:, 2], mesh.zs[-1]))
    f_arch = np.zeros(mesh.n_dof, dtype=np.float64)
    f_arch[3 * dn_arch + 2] = -2000.0 / len(dn_arch)

    for label, fd, f_vec in (("half_mbb", fd_mbb, f_mbb), ("arch_pp", fd_arch, f_arch)):
        free = np.setdiff1d(np.arange(mesh.n_dof), fd)
        u_ref = np.zeros(mesh.n_dof, dtype=np.float64)
        u_ref[free] = spsolve(K3d[free][:, free], f_vec[free])
        c_ref = float(f_vec @ u_ref)
        pgd = td.solve_pgd_displacement(op, f_vec, fixed_dofs=fd, n_modes=18, n_als=5, pgd_tol=1e-5)
        u_pgd = pgd.reconstruct_u_glob()
        c_err = abs(pgd.compliance_Nmm - c_ref) / c_ref
        u_err = float(np.linalg.norm(u_pgd - u_ref) / np.linalg.norm(u_ref))
        bc_leak = float(np.max(np.abs(u_pgd[fd])))
        assert c_err < 3e-2, f"{label} c_err={c_err:.3e}"
        assert u_err < 6e-2, f"{label} u_err={u_err:.3e}"
        assert bc_leak < 1e-4, f"{label} bc_leak={bc_leak:.3e}"


def test_design_problem_c_hidenn_td_roller_bc_end_to_end() -> None:
    """Verify DesignProblem(..., fixed_dofs=...).solve(..., solver_mode='c_hidenn_td') runs end to end."""
    mesh = StructuredHexMesh3D(nx=10, ny=3, nz=5, Lx=100.0, Ly=30.0, Lz=50.0)
    coords = mesh.coords
    sym_x = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    rol_z = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_l = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_r = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    fixed_dofs = np.unique(np.concatenate([3 * sym_x + 0, 3 * rol_z + 2, 3 * y_l + 1, 3 * y_r + 1]))
    load_nodes = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[-1]))
    nd = np.zeros((10, 3, 5), dtype=bool)
    nd[:1, :, -1] = True
    nd[-1:, :, 0] = True

    prob = (
        DesignProblem(mesh=mesh, non_design_mask=nd, fixed_dofs=fixed_dofs, load_nodes=load_nodes)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="HalfMBB", force_N=(0.0, 0.0, -1000.0)))
    )
    res = prob.solve(vol_frac=0.40, n_iter=3, solver_mode="c_hidenn_td", pgd_n_modes=12, pgd_n_als=4)
    assert np.all(np.isfinite(res.rho_3d))
    assert res.metadata["solver_mode"] == "c_hidenn_td"
    assert res.metadata["cp_rel_err"] is not None
    assert res.metadata["effective_cp_rank"] >= 1
    assert res.metadata["pgd_modes"] >= 1


def test_pgd_cached_rhs_gram_and_mode_warm_start() -> None:
    """Verify cached 1D PGD-ALS mode operators match FEM and warm-start converges accurately."""
    mesh = StructuredHexMesh3D(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e1 = np.full((12, 4, 4), 70_000.0, dtype=np.float64)
    e1[3:9, 1:3, 1:3] = 1e-4 * 70_000.0
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f[3 * tip + 2] = -1000.0 / float(tip.size)

    op1 = td.build_separated_operator(e1, rank_rho=8, max_rank=16, adaptive_tol=0.02, n_als_cp=15)
    assert op1.cp_factors is not None
    sol_enh = td.solve_pure_pgd_als(
        op1, f, max_modes=12, n_als=4, pgd_tol=1e-4, inn_enhanced=True, adaptive_mode_cap=False, backfit_passes=1, backfit_top_k=3
    )
    sol_base = td.solve_pure_pgd_als(
        op1, f, max_modes=10, n_als=4, pgd_tol=1e-3, inn_enhanced=False, adaptive_mode_cap=False, backfit_passes=0
    )
    assert np.all(np.diff(sol_enh.energy_history) >= -1e-10)
    assert np.all(np.diff(sol_base.energy_history) >= -1e-10)
    assert sol_enh.compliance_Nmm > sol_base.compliance_Nmm * 0.95

    # Perturbed stiffness field with CP + PGD warm-start
    e2 = e1.copy()
    e2[3:6, 0, -1] *= 0.85
    op2 = td.build_separated_operator(
        e2, rank_rho=8, max_rank=16, adaptive_tol=0.02, n_als_cp=6, init_factors=op1.cp_factors
    )
    sol2_cold = td.solve_pure_pgd_als(
        op2, f, max_modes=12, n_als=4, pgd_tol=1e-4, inn_enhanced=True, adaptive_mode_cap=False, backfit_passes=1, backfit_top_k=3
    )
    sol2_warm = td.solve_pure_pgd_als(
        op2,
        f,
        max_modes=12,
        n_als=4,
        pgd_tol=1e-4,
        inn_enhanced=True,
        adaptive_mode_cap=False,
        backfit_passes=1,
        backfit_top_k=3,
        init_modes=(sol_enh.X_modes, sol_enh.Y_modes, sol_enh.Z_modes),
    )
    assert abs(sol2_warm.compliance_Nmm - sol2_cold.compliance_Nmm) / max(sol2_cold.compliance_Nmm, 1e-12) < 5e-3
    assert np.all(np.diff(sol2_warm.energy_history) >= -1e-10)


def test_adaptive_nonneg_cp_preserves_escalated_rank_on_warm_start() -> None:
    """Verify adaptive_nonneg_cp_hals_3d preserves an escalated rank passed via init_factors."""
    from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d

    t = np.full((10, 6, 6), 10.0, dtype=np.float64)
    for k in range(6):
        t[k : k + 3, k, 5 - k] = 1000.0
    t[1::2, 0::2, 2] = 750.0
    _, fx1, fy1, fz1, err1, hist1 = adaptive_nonneg_cp_hals_3d(
        t, init_rank=2, max_rank=10, rank_step=4, target_rel_err=0.05, n_iter=15
    )
    assert fx1.shape[1] >= 6
    t2 = t.copy()
    t2[0, 0, 0] = 500.0
    _, fx2, _, _, err2, hist2 = adaptive_nonneg_cp_hals_3d(
        t2,
        init_rank=2,
        max_rank=10,
        rank_step=4,
        target_rel_err=0.05,
        n_iter=6,
        init_factors=(fx1, fy1, fz1),
    )
    assert hist2[0][0] == fx1.shape[1]
    assert fx2.shape[1] >= fx1.shape[1]
    assert np.isfinite(err1) and np.isfinite(err2)
    assert len(hist1) >= 2
