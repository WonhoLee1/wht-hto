"""Core unit & physics parity tests for Stage 0 Phase H0 (Track A+ITD, Track B/B+ITD, Track C/C+ITD)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from wht_hto import (
    AffineLoadTerm4D,
    AffineTerm4D,
    AffineTerm5D,
    CHiDeNNTDSolver3D,
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    ITDParametricSurrogate,
    SeparatedOperator3D,
    UnstructuredMesh3D,
    build_itd_blending_from_fixed_dofs,
    compute_break_even_calls,
    compute_modal_frf,
    compute_relative_residual,
    compute_subcell_volume_fractions,
    elastic_bilinear_3x3,
    eval_chidenn_1d_weights,
    run_kratos_unstructured_static_verification,
    solve_itd_blended_pcg,
    solve_parametric_chidenn_td_4d,
    solve_parametric_chidenn_td_5d,
    solve_parametric_frf_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.rom_inn_surrogate import _lagrange_1d_weights


def _cantilever_tip_load(mesh: StructuredHexMesh3D, fz: float = -1000.0) -> np.ndarray:
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    for nd in tip:
        f[3 * int(nd) + 2] = fz / len(tip)
    return f


def _clamped_left_dofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    return np.concatenate([3 * left + c for c in range(3)])


def _solve_fem(mesh: StructuredHexMesh3D, E_3d: np.ndarray, f_glob: np.ndarray, fixed_dofs: np.ndarray) -> tuple[np.ndarray, float]:
    rho = np.clip((E_3d - mesh.e_min_ratio * mesh.E0) / (mesh.E0 * (1.0 - mesh.e_min_ratio)), 0.0, 1.0) ** (1.0 / 3.0)
    k = mesh.assemble_K(rho, penal=3.0).tocsc()
    free = np.ones(mesh.n_dof, dtype=bool)
    free[fixed_dofs] = False
    fd_idx = np.flatnonzero(free)
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[fd_idx] = splu(k[fd_idx][:, fd_idx].tocsc()).solve(f_glob[fd_idx])
    return u, float(f_glob @ u)


def test_eval_chidenn_1d_weights_kronecker_quadratic_and_runge() -> None:
    """Verify Kronecker-delta, POU, p=2 exactness on non-uniform knots, and Runge suppression."""
    knots = np.array([0.0, 0.12, 0.31, 0.55, 0.72, 0.90, 1.0], dtype=np.float64)
    # 1. Kronecker-delta & partition of unity at every knot
    for j, xj in enumerate(knots):
        w = eval_chidenn_1d_weights(float(xj), knots, p_order=2, s_patch=1, a_dilation=2.5)
        expected = np.zeros_like(knots)
        expected[j] = 1.0
        assert np.allclose(w, expected, atol=1e-11)
        assert abs(float(np.sum(w)) - 1.0) < 1e-12

    # 2. Quadratic polynomial reproduction across interior and boundary intervals
    def _quad(x: np.ndarray) -> np.ndarray:
        return 2.5 - 1.3 * x + 0.7 * x**2

    yk = _quad(knots)
    for xq in (0.05, 0.21, 0.44, 0.63, 0.85, 0.96):
        w = eval_chidenn_1d_weights(xq, knots, p_order=2, s_patch=1, a_dilation=2.5)
        assert abs(float(np.sum(w)) - 1.0) < 1e-12
        assert abs(float(w @ yk) - float(_quad(np.array([xq]))[0])) < 1e-11

    # 3. 11-knot Runge function: local 1D C-HiDeNN suppresses boundary oscillation vs global Lagrange
    r_knots = np.linspace(-1.0, 1.0, 11, dtype=np.float64)
    r_vals = 1.0 / (1.0 + 25.0 * r_knots**2)
    eval_pts = np.linspace(-0.98, 0.98, 200, dtype=np.float64)
    exact = 1.0 / (1.0 + 25.0 * eval_pts**2)
    err_lag = max(abs(float(_lagrange_1d_weights(float(x), r_knots) @ r_vals) - float(ex)) for x, ex in zip(eval_pts, exact))
    err_chi = max(abs(float(eval_chidenn_1d_weights(float(x), r_knots) @ r_vals) - float(ex)) for x, ex in zip(eval_pts, exact))
    assert err_chi < 0.1 * err_lag


def test_inn_td_chidenn_1d_vs_lagrange_and_residual_gate() -> None:
    """Verify Track B INN-TD 1D C-HiDeNN interpolation, scalar functional, residual gate, and N_be."""
    knots = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
    base_vec = np.linspace(0.5, 2.0, 24, dtype=np.float64)
    snaps = np.stack([(1.0 / (1.0 + 25.0 * th**2)) * base_vec for th in knots], axis=0)

    surr_chi = INNTDParametricSurrogate().fit([knots], snaps, interp_kind="chidenn_1d")
    surr_lag = INNTDParametricSurrogate().fit([knots], snaps, interp_kind="lagrange")
    assert surr_chi.interp_kind == "chidenn_1d"
    assert surr_chi.fit_elapsed_s >= 0.0

    # Exact knot reproduction
    for j, th in enumerate(knots):
        assert np.max(np.abs(surr_chi.predict([float(th)]) - snaps[j])) < 1e-12

    # ID Runge suppression vs global Lagrange
    test_th = 0.88
    exact = (1.0 / (1.0 + 25.0 * test_th**2)) * base_vec
    e_chi = np.linalg.norm(surr_chi.predict([test_th]) - exact) / np.linalg.norm(exact)
    e_lag = np.linalg.norm(surr_lag.predict([test_th]) - exact) / np.linalg.norm(exact)
    assert e_chi < 0.2 * e_lag

    # O(r) scalar projection matches full reconstruction dot product
    assert surr_chi.pod is not None and surr_chi.pod.basis is not None
    func_vec = np.cos(np.arange(24, dtype=np.float64))
    proj = surr_chi.pod.basis @ func_vec
    s_fast = surr_chi.predict_scalar_projection([0.33], proj)
    s_full = float(surr_chi.predict([0.33]) @ func_vec)
    assert abs(s_fast - s_full) < 1e-12

    # Residual gate & break-even count
    k_diag = np.full(24, 3.0, dtype=np.float64)
    f_vec = k_diag * exact
    gate = surr_chi.predict_with_residual_gate(
        [test_th],
        lambda v: k_diag * v,
        f_vec,
        tol=1e-6,
        corrector_fn=lambda _u: f_vec / k_diag,
    )
    assert gate["rel_residual"] > 1e-6
    assert gate["corrected"] is True
    assert gate["rel_residual_after"] < 1e-14
    assert compute_relative_residual(f_vec / k_diag, lambda v: k_diag * v, f_vec) < 1e-14
    assert compute_break_even_calls(10.0, 1.0, 0.001) == 11.0
    assert np.isinf(compute_break_even_calls(10.0, 0.5, 0.8))


def test_track_c_4d_a_priori_poisson_and_bimaterial_vs_fem() -> None:
    """Verify zero-snapshot Track C 4D A Priori Parametric C-HiDeNN-TD matches Full 3D FEM."""
    nx, ny, nz = 8, 3, 3
    lx, ly, lz = 160.0, 60.0, 60.0
    e0 = 70_000.0
    mesh0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33)
    f_tip = _cantilever_tip_load(mesh0, fz=-1000.0)
    fixed_dofs = _clamped_left_dofs(mesh0)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33, use_chidenn=False)

    # (a) Poisson's ratio 2-term affine decomposition (zero snapshots)
    op_unit = td.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)
    nu_knots = np.linspace(0.20, 0.40, 7, dtype=np.float64)
    terms_nu = [
        AffineTerm4D(op_unit, lambda v: e0 * v / ((1.0 + v) * (1.0 - 2.0 * v)), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm4D(op_unit, lambda v: e0 / (2.0 * (1.0 + v)), c11=2.0, lam=0.0, mu=1.0),
    ]
    loads_nu = [AffineLoadTerm4D(f_tip, lambda v: np.ones_like(v, dtype=np.float64))]
    sol_nu = solve_parametric_chidenn_td_4d(
        terms_nu,
        loads_nu,
        nu_knots,
        max_modes=12,
        n_als=5,
        pgd_tol=1e-6,
        fixed_x_nodes=(0,),
        use_chidenn_theta=True,
    )
    f_proj = sol_nu.project_load_modes(f_tip)
    for nu_test, u_lim, c_lim in ((0.23, 0.015, 0.010), (0.35, 0.015, 0.010), (0.42, 0.045, 0.040)):  # ID + OOD
        m_ref = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=nu_test)
        u_ref, c_ref = _solve_fem(m_ref, np.full((nx, ny, nz), e0), f_tip, fixed_dofs)
        u_pred = sol_nu.reconstruct_u_glob(nu_test)
        c_pred = sol_nu.evaluate_compliance_fast(nu_test, f_proj)
        u_err = float(np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref))
        c_err = abs(c_pred - c_ref) / c_ref
        assert u_err < u_lim, f"Poisson nu={nu_test}: u_err={u_err:.4e}"
        assert c_err < c_lim, f"Poisson nu={nu_test}: c_err={c_err:.4e}"

    # (b) Two-zone bimaterial log10(E2/E1) 2-term affine decomposition (zero snapshots)
    z1 = np.zeros((nx, ny, nz), dtype=np.float64)
    z1[: nx // 2, :, :] = 1.0
    z2 = 1.0 - z1
    op_z1 = td.build_separated_operator(z1, rank_rho=1, adaptive_tol=None)
    op_z2 = td.build_separated_operator(z2, rank_rho=1, adaptive_tol=None)
    alpha_knots = np.linspace(-2.0, 0.0, 7, dtype=np.float64)
    terms_bi = [
        AffineTerm4D(op_z1, lambda log_a: np.full_like(log_a, e0, dtype=np.float64)),
        AffineTerm4D(op_z2, lambda log_a: e0 * (10.0**log_a)),
    ]
    sol_bi = solve_parametric_chidenn_td_4d(
        terms_bi,
        loads_nu,
        alpha_knots,
        max_modes=16,
        n_als=5,
        pgd_tol=1e-6,
        fixed_x_nodes=(0,),
        use_chidenn_theta=True,
    )
    for log_a in (-1.5, -0.5):
        e_field = e0 * (z1 + (10.0**log_a) * z2)
        u_ref, c_ref = _solve_fem(mesh0, e_field, f_tip, fixed_dofs)
        u_pred = sol_bi.reconstruct_u_glob(log_a)
        u_err = float(np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref))
        c_err = abs(float(f_tip @ u_pred) - c_ref) / c_ref
        assert u_err < 0.05, f"Bimaterial log_a={log_a}: u_err={u_err:.4e}"
        assert c_err < 0.03, f"Bimaterial log_a={log_a}: c_err={c_err:.4e}"


def test_track_c_4d_a_priori_frf_resonance_vs_modal_frf() -> None:
    """Verify Data-Free 4D separated complex FRF matches full modal FRF near resonance."""
    nx, ny, nz = 8, 2, 2
    lx, ly, lz = 200.0, 40.0, 40.0
    e0 = 70_000.0
    rho_m = 2.7e-9
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33, rho_mat=rho_m)
    f_tip = _cantilever_tip_load(mesh, fz=-500.0)
    fixed_dofs = _clamped_left_dofs(mesh)

    # Full FEM reference modal FRF
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh

    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33, use_chidenn=False)
    m_loc = np.kron(np.kron(td.bx["Me"][0], td.by["Me"][0]), td.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc
    edofs = td._edofs_h8
    assert edofs is not None
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (np.full(mesh.n_elems, rho_m)[:, None, None] * me_24[None, :, :]).ravel()
    m_glob = coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()
    k_glob = mesh.assemble_K(np.ones(mesh.n_elems), penal=3.0).tocsc()

    free = np.ones(mesh.n_dof, dtype=bool)
    free[fixed_dofs] = False
    fd_idx = np.flatnonzero(free)
    eigvals, eigvecs = eigsh(k_glob[fd_idx][:, fd_idx], k=6, M=m_glob[fd_idx][:, fd_idx], sigma=0.0, which="LM")
    ord_i = np.argsort(np.maximum(eigvals, 0.0))
    omega_m = np.sqrt(np.maximum(eigvals[ord_i], 0.0))
    phi_full = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    phi_full[fd_idx, :] = eigvecs[:, ord_i]
    om1 = float(omega_m[0])

    omega_test = np.linspace(0.25 * om1, 1.35 * om1, 7, dtype=np.float64)
    freqs_hz_test = omega_test / (2.0 * np.pi)
    _, ref_amp = compute_modal_frf(omega_m, phi_full, f_tip, freqs_hz_test, zeta=0.04)

    alpha_m = 0.08 * om1
    frf_4d = solve_parametric_frf_4d(
        td,
        np.full((nx, ny, nz), e0),
        np.full((nx, ny, nz), rho_m),
        f_tip,
        omega_test,
        n_basis_modes=10,
        alpha_m=alpha_m,
        beta_k=0.0,
    )
    pred_amp = np.array([abs(complex(f_tip @ frf_4d.reconstruct_u_glob(float(om)))) for om in omega_test])
    rel_err = float(np.linalg.norm(pred_amp - ref_amp) / np.linalg.norm(ref_amp))
    assert rel_err < 0.08


def test_itd_sdf_blending_roller_spcd_and_hole_subcell() -> None:
    """Verify Track A+ITD exact zero BC leakage for rollers & SPCD, plus hole subcell fractions."""
    nx, ny, nz = 12, 3, 5
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=30.0, Lz=50.0, E0=70_000.0, nu=0.33)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    roller = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx) & np.isclose(mesh.coords[:, 2], mesh.zs[0]))
    fixed_dofs = np.unique(np.concatenate([3 * left + 0, 3 * roller + 2, np.array([3 * left[0] + 1])]))
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    top_mid = np.flatnonzero(np.isclose(mesh.coords[:, 0], 60.0) & np.isclose(mesh.coords[:, 2], mesh.zs[-1]))
    for nd in top_mid:
        f_glob[3 * int(nd) + 2] = -500.0 / len(top_mid)

    # Non-zero SPCD on left x=0 face (ux = 0.05 mm)
    spcd_vals = {int(3 * nd + 0): 0.05 for nd in left}
    blend = build_itd_blending_from_fixed_dofs(
        fixed_dofs,
        mesh.nx + 1,
        mesh.ny + 1,
        mesh.nz + 1,
        mesh.coords,
        delta_mm=15.0,
        spcd_values=spcd_vals,
    )
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    e_3d = np.full((nx, ny, nz), mesh.E0, dtype=np.float64)
    sol_itd = solve_itd_blended_pcg(td, e_3d, f_glob, blend, pcg_tol=1e-9, max_pcg_iter=600)
    u_itd = sol_itd.reconstruct_u_glob()

    # Exact machine-precision Dirichlet boundary enforcement
    for di in fixed_dofs:
        target = spcd_vals.get(int(di), 0.0)
        assert u_itd[int(di)] == target

    # Compare vs exact Full 3D FEM with SPCD lifting
    k_glob = mesh.assemble_K(np.ones(mesh.n_elems), penal=3.0).tocsc()
    g_vec = np.zeros(mesh.n_dof, dtype=np.float64)
    for di, val in spcd_vals.items():
        g_vec[di] = val
    free = np.ones(mesh.n_dof, dtype=bool)
    free[fixed_dofs] = False
    fd_idx = np.flatnonzero(free)
    u_ref = g_vec.copy()
    rhs = (f_glob - k_glob @ g_vec)[fd_idx]
    u_ref[fd_idx] = splu(k_glob[fd_idx][:, fd_idx].tocsc()).solve(rhs)
    assert np.linalg.norm(u_itd - u_ref) / np.linalg.norm(u_ref) < 1e-6

    # Subcell volume fraction test for central cylindrical hole along Y
    def _plate_with_hole_sdf(pts: np.ndarray) -> np.ndarray:
        r_hole = np.hypot(pts[:, 0] - 60.0, pts[:, 2])
        return 12.0 - r_hole  # <= 0 outside hole (solid), > 0 inside hole (void)

    vf_sub = compute_subcell_volume_fractions(mesh, _plate_with_hole_sdf, n_sub=4, alpha_min=1e-6)
    assert vf_sub.shape == (nx, ny, nz)
    assert np.any((vf_sub > 1e-5) & (vf_sub < 0.999))  # smooth partial cut cells exist
    assert float(np.min(vf_sub)) >= 1e-6


def test_hidenn_fem_r_adaptivity_monotone_energy_and_positive_det_j() -> None:
    """Verify HiDeNNFEMSolver3D r-adaptivity moves along +dC/dX, lowers Pi, and keeps det(J)>0."""
    nx, ny, nz = 4, 2, 2
    sm = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    um = UnstructuredMesh3D(sm.coords.copy(), sm.conn.astype(np.int64), "hex8", E0=sm.E0, nu=sm.nu)
    fixed_dofs = _clamped_left_dofs(sm)
    f_glob = _cantilever_tip_load(sm, fz=-1000.0)
    rho = np.ones(sm.n_elems, dtype=np.float64)

    solver = HiDeNNFEMSolver3D(um, fixed_dofs, e_min_ratio=sm.e_min_ratio, penal=3.0)
    radapt = solver.run_r_adaptivity_steps(rho, f_glob, n_steps=4, step_scale=0.15)
    assert radapt.n_steps_accepted >= 1
    assert radapt.final_compliance_Nmm > radapt.initial_compliance_Nmm
    assert min(radapt.min_det_j_history) > 0.0

    vm = solver.compute_element_von_mises(rho, radapt.final_u_glob)
    assert vm.shape == (sm.n_elems,) and np.all(np.isfinite(vm)) and float(np.max(vm)) > 0.0


def test_track_b_plus_itd_surrogate_zero_bc_leakage() -> None:
    """Verify Track B+ITD ITDParametricSurrogate strictly enforces zero BC leakage even on OOD."""
    nx, ny, nz = 8, 2, 4
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=160.0, Ly=40.0, Lz=80.0, E0=70_000.0, nu=0.33)
    fixed_dofs = _clamped_left_dofs(mesh)
    f_glob = _cantilever_tip_load(mesh, fz=-500.0)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    blend_const = build_itd_blending_from_fixed_dofs(
        fixed_dofs, mesh.nx + 1, mesh.ny + 1, mesh.nz + 1, mesh.coords, delta_mm=20.0
    )
    knots = np.array([0.8, 1.0, 1.2], dtype=np.float64)
    u_tilde_snaps = []
    for s in knots:
        e_arr = np.full((nx, ny, nz), mesh.E0 * s, dtype=np.float64)
        sol = solve_itd_blended_pcg(td, e_arr, f_glob, blend_const, pcg_tol=1e-7, max_pcg_iter=300)
        u_full = sol.reconstruct_u_glob()
        phi = blend_const.phi_3d.ravel()
        safe_phi = np.where(phi > 0.0, phi, 1.0)
        u_tilde = np.where(phi > 0.0, u_full / safe_phi, 0.0)
        u_tilde_snaps.append(u_tilde.reshape(mesh.nx + 1, mesh.ny + 1, mesh.nz + 1, 3))

    surr = ITDParametricSurrogate().fit(
        knots,
        np.stack(u_tilde_snaps, axis=0),
        lambda _th: blend_const,
        interp_kind="chidenn_1d",
    )
    u_ood = surr.predict(1.45).ravel()
    assert float(np.max(np.abs(u_ood[fixed_dofs]))) == 0.0


def test_track_c_5d_a_priori_2d_param_sx_nu_vs_fem() -> None:
    """Verify exact 6-term (s_x, nu) affine decomposition (<1e-12) and Track C 5D A Priori accuracy."""
    nx, ny, nz = 8, 3, 3
    lx, ly, lz = 160.0, 40.0, 40.0
    e0 = 70_000.0
    mesh0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.30)
    f_tip = _cantilever_tip_load(mesh0, fz=-1000.0)
    fixed_dofs = _clamped_left_dofs(mesh0)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.30, use_chidenn=False)
    op0 = td.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)

    def _zero_like(arr: np.ndarray) -> np.ndarray:
        return np.zeros_like(arr)

    op_sx_inv = SeparatedOperator3D(
        R=1,
        Mx=[_zero_like(op0.Mx[0])], Dx=[_zero_like(op0.Dx[0])], Sx=[op0.Sx[0].copy()],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )
    op_sx_zero = SeparatedOperator3D(
        R=1,
        Mx=[_zero_like(op0.Mx[0])], Dx=[op0.Dx[0].copy()], Sx=[_zero_like(op0.Sx[0])],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )
    op_sx_pos = SeparatedOperator3D(
        R=1,
        Mx=[op0.Mx[0].copy()], Dx=[_zero_like(op0.Dx[0])], Sx=[_zero_like(op0.Sx[0])],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )

    def _lam(nu_v: float) -> float:
        return e0 * nu_v / ((1.0 + nu_v) * (1.0 - 2.0 * nu_v))

    def _mu(nu_v: float) -> float:
        return e0 / (2.0 * (1.0 + nu_v))

    affine_terms = [
        AffineTerm5D(op_sx_inv, lambda sx, nu: _lam(nu) / sx, c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_sx_inv, lambda sx, nu: _mu(nu) / sx, c11=2.0, lam=0.0, mu=1.0),
        AffineTerm5D(op_sx_zero, lambda _sx, nu: _lam(nu), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_sx_zero, lambda _sx, nu: _mu(nu), c11=2.0, lam=0.0, mu=1.0),
        AffineTerm5D(op_sx_pos, lambda sx, nu: _lam(nu) * sx, c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_sx_pos, lambda sx, nu: _mu(nu) * sx, c11=2.0, lam=0.0, mu=1.0),
    ]

    # 1. Exact energy identity vs StructuredHexMesh3D.assemble_K (< 1e-12)
    rng = np.random.default_rng(7)
    rx = rng.standard_normal((3, nx + 1))
    ry = rng.standard_normal((3, ny + 1))
    rz = rng.standard_normal((3, nz + 1))
    u_sep = np.einsum("ai,aj,ak->ijka", rx, ry, rz).ravel()
    sx_chk, nu_chk = 1.23, 0.37
    m_chk = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx * sx_chk, Ly=ly, Lz=lz, E0=e0, nu=nu_chk)
    k_chk = m_chk.assemble_K(np.ones(m_chk.n_elems), penal=3.0)
    e_fem = float(u_sep @ (k_chk @ u_sep))
    e_aff = 0.0
    for term in affine_terms:
        op = term.op_3d
        kb = elastic_bilinear_3x3(
            term.c11 or 0.0, term.lam or 0.0, term.mu or 0.0,
            np.stack(op.Mx), np.stack(op.Dx), np.stack(op.Sx),
            np.stack(op.My), np.stack(op.Dy), np.stack(op.Sy),
            np.stack(op.Mz), np.stack(op.Dz), np.stack(op.Sz),
            rx, ry, rz, rx, ry, rz,
        )
        e_aff += term.coeff_fn(sx_chk, nu_chk) * float(np.sum(kb))
    assert abs(e_aff - e_fem) / abs(e_fem) < 1e-12

    # 2. Track C 5D A Priori solve using separated sample PGD modes
    def _sample_pgd(sx_s: float, nu_s: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        td_s = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx * sx_s, Ly=ly, Lz=lz, E0=e0, nu=nu_s, use_chidenn=False)
        op_s = td_s.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)
        sol_s = td_s.solve_pure_pgd_als(
            op_s, f_tip, max_modes=8, n_als=5, pgd_tol=1e-6, fixed_x_nodes=(0,), inn_enhanced=True, adaptive_mode_cap=False
        )
        return [(sol_s.X_modes[m], sol_s.Y_modes[m], sol_s.Z_modes[m]) for m in range(sol_s.n_modes)]

    k1 = np.linspace(0.7, 1.3, 5, dtype=np.float64)
    k2 = np.linspace(0.2, 0.4, 5, dtype=np.float64)
    sol_5d = solve_parametric_chidenn_td_5d(
        td, affine_terms, f_tip, k1, k2, sample_solver_fn=_sample_pgd, fixed_x_nodes=(0,)
    )
    for sx_t, nu_t, lim in ((0.85, 0.25, 0.02), (1.18, 0.36, 0.02), (1.42, 0.43, 0.04)):
        m_ref = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx * sx_t, Ly=ly, Lz=lz, E0=e0, nu=nu_t)
        u_ref, c_ref = _solve_fem(m_ref, np.full((nx, ny, nz), e0), f_tip, fixed_dofs)
        u_g = sol_5d.reconstruct_u_glob(sx_t, nu_t, mode="galerkin")
        c_g = sol_5d.evaluate_compliance_fast(sx_t, nu_t, mode="galerkin")
        assert np.linalg.norm(u_g - u_ref) / np.linalg.norm(u_ref) < lim
        assert abs(c_g - c_ref) / c_ref < lim


@pytest.mark.kratos
def test_kratos_unstructured_hex8_static_parity() -> None:
    """Verify run_kratos_unstructured_static_verification matches HiDeNNFEMSolver3D (< 1e-11)."""
    sm = StructuredHexMesh3D(nx=4, ny=1, nz=4, Lx=48.0, Ly=1.0, Lz=44.0, E0=1000.0, nu=0.33)
    coords = sm.coords.copy()
    # Skew into a Cook's Membrane trapezoid
    for i in range(coords.shape[0]):
        xi = coords[i, 0] / 48.0
        eta = coords[i, 2] / 44.0
        coords[i, 2] = (44.0 * xi) + eta * (44.0 - 28.0 * xi)
    um = UnstructuredMesh3D(coords, sm.conn.astype(np.int64), "hex8", E0=1000.0, nu=0.33)
    left = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    fixed_dofs = np.unique(np.concatenate([3 * left + 0, 3 * left + 2, 3 * np.arange(um.n_nodes) + 1]))
    right = np.flatnonzero(np.isclose(coords[:, 0], 48.0))
    f_glob = np.zeros(3 * um.n_nodes, dtype=np.float64)
    for nd in right:
        f_glob[3 * int(nd) + 2] = 1.0 / len(right)

    fem = HiDeNNFEMSolver3D(um, fixed_dofs, e_min_ratio=1e-6, penal=1.0)
    u_ref = fem.solve_static(np.ones(um.n_elems), f_glob)["u_glob"]
    kr = run_kratos_unstructured_static_verification(um, f_glob, fixed_dofs=fixed_dofs)
    rel_err = float(np.linalg.norm(kr.u_glob - u_ref) / np.linalg.norm(u_ref))
    assert rel_err < 1e-11
    assert kr.elem_vm_3d.shape == (um.n_elems,) and float(np.max(kr.elem_vm_3d)) > 0.0


@pytest.mark.cuda
def test_parametric_chidenn_td_cuda_parity() -> None:
    """Verify ``device='cuda'`` routing contract for Track C 4D A Priori Parametric C-HiDeNN-TD.

    Note: Current 1D operators run on CPU NumPy until dedicated Warp GPU Track C kernels are added.
    """
    import warp as wp

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("No CUDA GPU detected.")
    nx, ny, nz = 6, 2, 2
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    f_tip = _cantilever_tip_load(mesh)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    op = td.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)
    knots = np.linspace(0.20, 0.40, 5, dtype=np.float64)
    terms = [
        AffineTerm4D(op, lambda v: mesh.E0 * v / ((1.0 + v) * (1.0 - 2.0 * v)), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm4D(op, lambda v: mesh.E0 / (2.0 * (1.0 + v)), c11=2.0, lam=0.0, mu=1.0),
    ]
    loads = [AffineLoadTerm4D(f_tip, lambda v: np.ones_like(v))]
    s_cpu = solve_parametric_chidenn_td_4d(terms, loads, knots, max_modes=8, device="cpu")
    s_gpu = solve_parametric_chidenn_td_4d(terms, loads, knots, max_modes=8, device="cuda")
    err = np.linalg.norm(s_cpu.reconstruct_u_glob(0.31) - s_gpu.reconstruct_u_glob(0.31)) / np.linalg.norm(
        s_cpu.reconstruct_u_glob(0.31)
    )
    assert float(err) < 1e-5
