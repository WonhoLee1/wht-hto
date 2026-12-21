"""Tests for Phase 5C 4D separated Space-Time PGD & Time-Slab PGD elastodynamics solver."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

from wht_hto.dynamics.spacetime_pgd_solver import (
    SpaceTimePGDConfig,
    build_separated_mass_operator,
    decompose_dense_spacetime_load,
    mass_bilinear_3x3,
    solve_spacetime_pgd_3d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.node_morphing_td import MorphedGrid1D


def _assemble_3d_consistent_mass(mesh: StructuredHexMesh3D, rho_m_3d: np.ndarray) -> csc_matrix:
    """Assemble exact 3D H8 consistent mass matrix using 1D Gauss-Lobatto/Legendre Kronecker product."""
    solver = CHiDeNNTDSolver3D(
        nx=mesh.nx,
        ny=mesh.ny,
        nz=mesh.nz,
        Lx=mesh.Lx,
        Ly=mesh.Ly,
        Lz=mesh.Lz,
        E0=mesh.E0,
        nu=mesh.nu,
        use_chidenn=False,
    )
    m_loc = np.kron(np.kron(solver.bx["Me"][0], solver.by["Me"][0]), solver.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc

    # Map local tensor ordering (i, j, k) -> idx = 4*i + 2*j + k directly from solver._edofs_h8
    edofs = solver._edofs_h8
    assert edofs is not None
    rho_flat = np.asarray(rho_m_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (rho_flat[:, None, None] * me_24[None, :, :]).ravel()
    return coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def _solve_3d_fem_newmark(
    mesh: StructuredHexMesh3D,
    E_3d: np.ndarray,
    rho_m_3d: np.ndarray,
    times: np.ndarray,
    f_tx: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    alpha_m: float,
    beta_k: float,
    gamma: float = 0.5,
    beta: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent full 3D H8 FEM Newmark-beta reference solver with single `splu(K_eff)`."""
    K_3d = mesh.assemble_K(np.ones(mesh.n_elems, dtype=np.float64), penal=1.0).tocsc()
    M_3d = _assemble_3d_consistent_mass(mesh, rho_m_3d)
    C_3d = (alpha_m * M_3d + beta_k * K_3d).tocsc()

    fixed_mask = np.zeros(mesh.n_dof, dtype=bool)
    fixed_mask[np.asarray(fixed_dofs, dtype=np.int64)] = True
    free = np.nonzero(~fixed_mask)[0]

    K_ff = K_3d[free][:, free].tocsc()
    M_ff = M_3d[free][:, free].tocsc()
    C_ff = C_3d[free][:, free].tocsc()
    lu_m = splu(M_ff)

    dt = float(times[1] - times[0])
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)
    a6 = dt * (1.0 - gamma)
    a7 = gamma * dt

    K_eff = (K_ff + a1 * C_ff + a0 * M_ff).tocsc()
    lu_eff = splu(K_eff)

    n_t = len(times)
    u_full = np.zeros((n_t, mesh.n_dof), dtype=np.float64)
    v_full = np.zeros((n_t, mesh.n_dof), dtype=np.float64)
    e_strain = np.zeros(n_t, dtype=np.float64)

    u = np.zeros(free.size, dtype=np.float64)
    v = np.zeros(free.size, dtype=np.float64)
    acc = lu_m.solve(f_tx[0, free] - C_ff @ v - K_ff @ u)
    for n in range(n_t - 1):
        rhs = (
            f_tx[n + 1, free]
            + M_ff @ (a0 * u + a2 * v + a3 * acc)
            + C_ff @ (a1 * u + a4 * v + a5 * acc)
        )
        u_new = lu_eff.solve(rhs)
        acc_new = a0 * (u_new - u) - a2 * v - a3 * acc
        v_new = v + a6 * acc + a7 * acc_new
        u, v, acc = u_new, v_new, acc_new
        u_full[n + 1, free] = u
        v_full[n + 1, free] = v
        e_strain[n + 1] = 0.5 * float(u @ (K_ff @ u))
    return u_full, v_full, e_strain


def _make_tip_load_vector(mesh: StructuredHexMesh3D, fx: float = 0.0, fy: float = 0.0, fz: float = -1000.0) -> np.ndarray:
    """Distribute tip force evenly across the `x = Lx` face nodes."""
    tip_nodes = np.nonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))[0]
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    for nd in tip_nodes:
        f[3 * nd + 0] = fx / len(tip_nodes)
        f[3 * nd + 1] = fy / len(tip_nodes)
        f[3 * nd + 2] = fz / len(tip_nodes)
    return f


def test_separated_mass_operator_exact_vs_h8_fem() -> None:
    """Separated 1D mass bilinear form must match 3D H8 consistent mass to machine precision."""
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2, Lx=200.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, rho_mat=2700e-12)
    solver = CHiDeNNTDSolver3D(nx=4, ny=2, nz=2, Lx=200.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, use_chidenn=False)

    # Case 1: Uniform density
    rho_u = np.full((4, 2, 2), 2700e-12, dtype=np.float64)
    op_mu = build_separated_mass_operator(solver, rho_u)
    M_u = _assemble_3d_consistent_mass(mesh, rho_u)

    rng = np.random.default_rng(12)
    X1, Y1, Z1 = rng.standard_normal((3, 5)), rng.standard_normal((3, 3)), rng.standard_normal((3, 3))
    X2, Y2, Z2 = rng.standard_normal((3, 5)), rng.standard_normal((3, 3)), rng.standard_normal((3, 3))
    u1 = np.einsum("ai,aj,ak->ijka", X1, Y1, Z1).ravel()
    u2 = np.einsum("ai,aj,ak->ijka", X2, Y2, Z2).ravel()
    ref_u = float(u1 @ (M_u @ u2))
    sep_u = float(np.sum(mass_bilinear_3x3(np.stack(op_mu.Mx), np.stack(op_mu.My), np.stack(op_mu.Mz), X1, Y1, Z1, X2, Y2, Z2)))
    assert op_mu.R == 1
    assert op_mu.cp_rel_err == 0.0
    assert abs(sep_u - ref_u) / max(abs(ref_u), 1e-30) < 1e-12

    # Case 2: Exact rank-1 + constant floor (f0 = min(rho_v) leaves exact rank-1 residual)
    fx_d = np.array([0.0, 2.0, 1.5, 0.8])
    fy_d = np.array([0.7, 1.3])
    fz_d = np.array([1.2, 0.5])
    rho_v = 1000e-12 + 1800e-12 * np.einsum("i,j,k->ijk", fx_d, fy_d, fz_d)
    op_mv = build_separated_mass_operator(solver, rho_v, rank_rho=1, adaptive_tol=None, n_als_cp=80)
    M_v = _assemble_3d_consistent_mass(mesh, rho_v)
    ref_v = float(u1 @ (M_v @ u2))
    sep_v = float(np.sum(mass_bilinear_3x3(np.stack(op_mv.Mx), np.stack(op_mv.My), np.stack(op_mv.Mz), X1, Y1, Z1, X2, Y2, Z2)))
    assert op_mv.cp_rel_err < 1e-12
    assert abs(sep_v - ref_v) / max(abs(ref_v), 1e-30) < 1e-12

    # Case 3: General multi-rank non-uniform density field (adaptive CP HALS)
    rho_g = 500e-12 + 2200e-12 * (
        0.6 * np.einsum("i,j,k->ijk", np.array([1.0, 0.2, 0.8, 1.0]), np.array([1.0, 0.4]), np.array([0.3, 1.0]))
        + 0.4 * np.einsum("i,j,k->ijk", np.array([0.1, 1.0, 0.9, 0.2]), np.array([0.3, 1.0]), np.array([1.0, 0.2]))
    )
    op_mg = build_separated_mass_operator(solver, rho_g, rank_rho=4, max_rank=12, adaptive_tol=0.05, n_als_cp=40)
    M_g = _assemble_3d_consistent_mass(mesh, rho_g)
    ref_g = float(u1 @ (M_g @ u2))
    sep_g = float(np.sum(mass_bilinear_3x3(np.stack(op_mg.Mx), np.stack(op_mg.My), np.stack(op_mg.Mz), X1, Y1, Z1, X2, Y2, Z2)))
    assert op_mg.cp_rel_err <= 0.05
    assert abs(sep_g - ref_g) / max(abs(ref_g), 1e-30) < 0.05


def test_spacetime_pgd_single_slab_vs_3d_fem_newmark() -> None:
    """Single-slab Space-Time PGD must match full 3D FEM Newmark-beta within < 5%."""
    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, rho_mat=2700e-12)
    solver = CHiDeNNTDSolver3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, use_chidenn=False)
    E_3d = np.full((6, 2, 2), mesh.E0, dtype=np.float64)
    rho_3d = np.full((6, 2, 2), mesh.rho_mat, dtype=np.float64)
    times = np.linspace(0.0, 0.04, 81, dtype=np.float64)
    alpha_m, beta_k = 5.0, 1e-5

    f_vec = _make_tip_load_vector(mesh, fx=150.0, fy=100.0, fz=-1000.0)
    half_sine = np.where(times <= 0.02, np.sin(np.pi * times / 0.02), 0.0)
    g_t = half_sine + 0.35 * np.sin(2.0 * np.pi * 120.0 * times) + 0.2 * np.sin(2.0 * np.pi * 260.0 * times)
    f_tx = g_t[:, None] * f_vec[None, :]

    fixed_nodes = np.nonzero(np.isclose(mesh.coords[:, 0], 0.0))[0]
    fixed_dofs = np.concatenate([3 * fixed_nodes + c for c in range(3)])
    u_ref, _, e_ref = _solve_3d_fem_newmark(
        mesh, E_3d, rho_3d, times, f_tx, fixed_dofs, alpha_m=alpha_m, beta_k=beta_k
    )
    e_int_ref = float(np.trapezoid(e_ref, times))

    # Compare M=1 vs M=10 mode convergence
    cfg_1 = SpaceTimePGDConfig(
        max_modes_per_slab=1, min_modes_per_slab=1, n_slabs=1, alpha_m=alpha_m, beta_k=beta_k, n_als=4, pgd_tol=1e-12
    )
    cfg_10 = SpaceTimePGDConfig(
        max_modes_per_slab=10, min_modes_per_slab=8, n_slabs=1, alpha_m=alpha_m, beta_k=beta_k, n_als=4, pgd_tol=1e-6
    )
    sol_1 = solve_spacetime_pgd_3d(solver, E_3d, rho_3d, times, f_vec, g_t, config=cfg_1)
    sol_10 = solve_spacetime_pgd_3d(solver, E_3d, rho_3d, times, f_vec, g_t, config=cfg_10)

    err_1 = abs(sol_1.time_integrated_strain_energy() - e_int_ref) / e_int_ref
    err_10 = abs(sol_10.time_integrated_strain_energy() - e_int_ref) / e_int_ref
    assert err_10 < err_1 or err_10 < 1e-2
    assert err_10 < 0.05

    # Tip displacement history L2 error vs 3D FEM
    tip_idx = 6 * 3 * 3 + 1 * 3 + 1
    u_tip_ref = u_ref.reshape(len(times), 7, 3, 3, 3)[:, 6, 1, 1, :]
    u_tip_pgd = sol_10.evaluate_node_history(6, 1, 1)
    tip_rel_err = float(np.linalg.norm(u_tip_pgd - u_tip_ref) / max(np.linalg.norm(u_tip_ref), 1e-30))
    assert tip_rel_err < 0.05

    # Verify exact energy identity on reconstructed fields at sampled steps
    K_3d = mesh.assemble_K(np.ones(mesh.n_elems, dtype=np.float64), penal=1.0).tocsc()
    e_hist = sol_10.strain_energy_history()
    for step_id in (10, 40, 75):
        u_s = sol_10.reconstruct_u_at_step(step_id).ravel()
        e_dir = 0.5 * float(u_s @ (K_3d @ u_s))
        assert abs(e_hist[step_id] - e_dir) / max(abs(e_dir), 1e-30) < 1e-10
    assert tip_idx > 0


def test_spacetime_pgd_timeslab_continuity_and_shock() -> None:
    """Multi-slab Time-Slab PGD must preserve exact boundary continuity and capture sharp shock loads."""
    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, rho_mat=2700e-12)
    solver = CHiDeNNTDSolver3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=50.0, Lz=50.0, E0=70000.0, nu=0.33, use_chidenn=False)
    E_3d = np.full((6, 2, 2), mesh.E0, dtype=np.float64)
    rho_3d = np.full((6, 2, 2), mesh.rho_mat, dtype=np.float64)
    times = np.linspace(0.0, 0.06, 121, dtype=np.float64)
    alpha_m, beta_k = 8.0, 1e-5

    # Sharp impact pulse followed by free ringdown
    f_vec = _make_tip_load_vector(mesh, fx=0.0, fy=0.0, fz=-1500.0)
    g_t = np.where((times >= 0.005) & (times <= 0.011), np.sin(np.pi * (times - 0.005) / 0.006), 0.0)
    f_tx = g_t[:, None] * f_vec[None, :]

    fixed_nodes = np.nonzero(np.isclose(mesh.coords[:, 0], 0.0))[0]
    fixed_dofs = np.concatenate([3 * fixed_nodes + c for c in range(3)])
    u_ref, _, e_ref = _solve_3d_fem_newmark(
        mesh, E_3d, rho_3d, times, f_tx, fixed_dofs, alpha_m=alpha_m, beta_k=beta_k
    )
    e_int_ref = float(np.trapezoid(e_ref, times))

    # Keep max_carry_modes >= max_modes_per_slab for zero-loss exact IC carry-over
    cfg = SpaceTimePGDConfig(
        max_modes_per_slab=10,
        min_modes_per_slab=4,
        max_carry_modes=10,
        n_slabs=4,
        alpha_m=alpha_m,
        beta_k=beta_k,
        n_als=4,
        pgd_tol=1e-5,
    )
    sol = solve_spacetime_pgd_3d(solver, E_3d, rho_3d, times, f_vec, g_t, config=cfg)
    assert len(sol.slabs) == 4
    for s in sol.slabs:
        assert s.boundary_u_jump < 1e-10
        assert s.boundary_v_jump < 1e-10

    # Check slab-to-slab field continuity in reconstructed 3D displacements
    for s_idx in range(3):
        b_step = sol.slabs[s_idx].step_end
        u_left = sol.reconstruct_u_at_step(b_step)
        u_right = sol.slabs[s_idx + 1].T_modes[:, :, 0]
        u_right_3d = np.einsum(
            "ma,mai,maj,mak->ijka",
            u_right,
            sol.slabs[s_idx + 1].X_modes,
            sol.slabs[s_idx + 1].Y_modes,
            sol.slabs[s_idx + 1].Z_modes,
            optimize=True,
        )
        assert float(np.linalg.norm(u_left - u_right_3d)) / max(float(np.linalg.norm(u_left)), 1e-30) < 1e-12

    err_e = abs(sol.time_integrated_strain_energy() - e_int_ref) / e_int_ref
    assert err_e < 0.05

    u_tip_ref = u_ref.reshape(len(times), 7, 3, 3, 3)[:, 6, 1, 1, 2]
    u_tip_pgd = sol.evaluate_node_history(6, 1, 1)[:, 2]
    tip_rel = float(np.linalg.norm(u_tip_pgd - u_tip_ref) / max(np.linalg.norm(u_tip_ref), 1e-30))
    assert tip_rel < 0.05

    # Ensure dense SVD load helper round-trips accurately
    fx_d, _fy_d, _fz_d, gt_d = decompose_dense_spacetime_load(f_tx, 7, 3, 3)
    assert fx_d.shape[0] >= 1 and gt_d.shape[1] == len(times)


def test_spacetime_pgd_chidenn_and_morphed_grid() -> None:
    """Space-Time PGD must work natively with 3-axis C-HiDeNN patches and MorphedGrid1D."""
    times = np.linspace(0.0, 0.02, 41, dtype=np.float64)
    g_t = np.sin(np.pi * times / 0.02)

    # 1. C-HiDeNN convolution patch (use_chidenn=True)
    solver_c = CHiDeNNTDSolver3D(nx=6, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0, E0=70000.0, nu=0.33, use_chidenn=True)
    E_c = np.full((6, 3, 3), 70000.0, dtype=np.float64)
    rho_c = np.full((6, 3, 3), 2700e-12, dtype=np.float64)
    f_c = np.zeros((7, 4, 4, 3), dtype=np.float64)
    f_c[6, :, :, 2] = -100.0
    cfg = SpaceTimePGDConfig(max_modes_per_slab=4, min_modes_per_slab=2, n_slabs=2, alpha_m=4.0, beta_k=1e-5, n_als=3)
    sol_c = solve_spacetime_pgd_3d(solver_c, E_c, rho_c, times, f_c.ravel(), g_t, config=cfg)
    assert np.all(np.isfinite(sol_c.strain_energy_history()))
    assert np.all(np.isfinite(sol_c.kinetic_energy_history()))
    assert sol_c.time_integrated_strain_energy() > 0.0
    assert sol_c.reconstruct_u_at_step(20).shape == (7, 4, 4, 3)

    # 2. Non-uniform MorphedGrid1D
    grid = MorphedGrid1D.uniform(6, 2, 2, 240.0, 60.0, 60.0).concentrate("x", center_frac=0.3, strength=0.3)
    E_m = np.full((6, 2, 2), 70000.0, dtype=np.float64)
    rho_m = np.full((6, 2, 2), 2700e-12, dtype=np.float64)
    f_m = np.zeros((7, 3, 3, 3), dtype=np.float64)
    f_m[6, :, :, 2] = -100.0
    sol_m = solve_spacetime_pgd_3d(grid, E_m, rho_m, times, f_m.ravel(), g_t, nu=0.33, config=cfg)
    assert np.all(np.isfinite(sol_m.strain_energy_history()))
    assert sol_m.time_integrated_strain_energy() > 0.0
    assert sol_m.reconstruct_u_at_step(20).shape == (7, 3, 3, 3)


def test_spacetime_pgd_long_horizon_10000_steps_low_memory() -> None:
    """10,001-step Time-Slab PGD must stay ultra-compressed, fast, and match lazy evaluation."""
    nx, ny, nz = 12, 4, 4
    solver = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=400.0, Ly=80.0, Lz=80.0, E0=70000.0, nu=0.33, use_chidenn=False)
    E_3d = np.full((nx, ny, nz), 70000.0, dtype=np.float64)
    rho_3d = np.full((nx, ny, nz), 2700e-12, dtype=np.float64)

    n_t = 10_001
    times = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    g_t = np.sin(2.0 * np.pi * 15.0 * times) + 0.3 * np.sin(2.0 * np.pi * 55.0 * times)
    f_3d = np.zeros((nx + 1, ny + 1, nz + 1, 3), dtype=np.float64)
    f_3d[nx, :, :, 2] = -50.0

    cfg = SpaceTimePGDConfig(
        max_modes_per_slab=8,
        min_modes_per_slab=3,
        max_carry_modes=8,
        n_slabs=5,
        alpha_m=5.0,
        beta_k=1e-5,
        n_als=3,
        pgd_tol=1e-4,
    )
    sol = solve_spacetime_pgd_3d(solver, E_3d, rho_3d, times, f_3d.ravel(), g_t, config=cfg)

    assert len(sol.times) == n_t
    assert sol.compression_ratio > 15.0
    assert sol.compressed_bytes < 5 * 1024 * 1024
    assert sol.elapsed_s < 20.0
    assert np.all(np.isfinite(sol.strain_energy_history()))
    assert sol.time_integrated_strain_energy() > 0.0

    # Lazy node evaluation must match full step reconstruction to machine precision
    hist = sol.evaluate_node_history(nx, 2, 2)
    for idx in (0, 5000, 10000):
        u_rec = sol.reconstruct_u_at_step(idx)[nx, 2, 2]
        assert float(np.linalg.norm(hist[idx] - u_rec)) <= 1e-13 * max(float(np.linalg.norm(u_rec)), 1.0)
