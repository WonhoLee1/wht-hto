"""Unit and CUDA tests for Matrix-Free 3D Geometric Multigrid (GMG) preconditioner & Warp kernels."""
from __future__ import annotations

import numpy as np
import pytest

from wht_hto import (
    CHiDeNNTDSolver3D,
    GeometricMultigridPreconditioner3D,
    GMGConfig,
    build_itd_blending_from_fixed_dofs,
    solve_itd_blended_pcg,
)
from wht_hto.backends.warp_backend import HAS_WARP
from wht_hto.backends.warp_gmg_kernels import (
    damped_block_jacobi_step_warp,
    h8_matvec_gather_warp,
    h8_matvec_warp,
    prolong_3d_warp,
    restrict_3d_warp,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.direct_solver import is_pardiso_available
from wht_hto.solvers.gmg_preconditioner import (
    _assemble_coarse_active_csc,
    _build_prolong_sparse_matrix,
    prolong_3d_numpy,
    restrict_3d_numpy,
)


def _make_heterogeneous_simp_field(nx: int, ny: int, nz: int, e0: float = 70_000.0) -> np.ndarray:
    """Deterministic high-contrast (1e-6) SIMP-like stiffness field."""
    e = np.full((nx, ny, nz), e0, dtype=np.float64)
    # Carve soft interior cavity and alternating ribs without randomness.
    e[nx // 4 : (3 * nx) // 4, ny // 3 : max(ny // 3 + 1, (2 * ny) // 3), nz // 3 : max(nz // 3 + 1, (2 * nz) // 3)] = (
        1e-6 * e0
    )
    e[1::3, 0, -1] = 0.08 * e0
    return e


def _make_tip_load(mesh: StructuredHexMesh3D, fz: float = -1000.0) -> np.ndarray:
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f[3 * tip_nodes + 2] = float(fz) / float(tip_nodes.size)
    return f


def _make_roller_dofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    zmin_x0 = x0_nodes[np.isclose(mesh.coords[x0_nodes, 2], mesh.coords[:, 2].min())]
    return np.unique(
        np.concatenate([3 * x0_nodes + 0, 3 * zmin_x0 + 2, np.array([3 * int(zmin_x0[0]) + 1], dtype=np.int64)])
    )


def test_gmg_prolong_restrict_exact_adjoint_and_hierarchy() -> None:
    """Verify exact adjoint R = P^T (< 1e-14) on full and semi-coarsening grids."""
    rng = np.random.default_rng(7)
    cases = [
        ((5, 3, 3), (True, True, True)),   # 8x4x4 elems -> 4x2x2 elems
        ((7, 4, 6), (True, True, False)),  # 12x6x5 elems -> semi-coarsened 6x3x5 elems
        ((4, 5, 4), (False, True, False)),
    ]
    for (ncx, ncy, ncz), axes in cases:
        nfx = (2 * ncx - 1) if axes[0] else ncx
        nfy = (2 * ncy - 1) if axes[1] else ncy
        nfz = (2 * ncz - 1) if axes[2] else ncz
        uc = rng.standard_normal((ncx, ncy, ncz, 3))
        rf = rng.standard_normal((nfx, nfy, nfz, 3))
        puc = prolong_3d_numpy(uc, axes)
        rrf = restrict_3d_numpy(rf, axes)
        lhs = float(np.vdot(puc, rf))
        rhs = float(np.vdot(uc, rrf))
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        assert rel < 1e-14

    mesh_h = StructuredHexMesh3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e = _make_heterogeneous_simp_field(16, 8, 8)
    x0_h = np.flatnonzero(np.isclose(mesh_h.coords[:, 0], 0.0))
    fix_h = np.zeros(mesh_h.n_dof, dtype=bool)
    fix_h[np.concatenate([3 * x0_h + c for c in range(3)])] = True
    gmg = GeometricMultigridPreconditioner3D(td, e, fixed_mask=fix_h, config=GMGConfig(max_levels=4))
    summary = gmg.level_summary()
    assert len(summary) == 4
    assert summary[0]["grid"] == "16x8x8"
    assert summary[1]["grid"] == "8x4x4"
    assert summary[2]["grid"] == "4x2x2"
    assert summary[3]["grid"] == "2x2x2"
    assert summary[-1]["direct_coarse"] is True


def test_gmg_vcycle_spd_symmetry_standard_and_itd() -> None:
    """Verify GMG V-cycle is strictly SPD (symmetry < 1e-12, positive definite) for standard and +ITD."""
    rng = np.random.default_rng(19)
    mesh = StructuredHexMesh3D(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e = _make_heterogeneous_simp_field(8, 4, 4)

    # Standard fixed-DOF mask
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fixed_dofs = np.sort(np.concatenate([3 * x0_nodes + c for c in range(3)]))
    fixed_mask = np.zeros(mesh.n_dof, dtype=bool)
    fixed_mask[fixed_dofs] = True
    gmg_std = GeometricMultigridPreconditioner3D(td, e, fixed_mask=fixed_mask)

    x = rng.standard_normal(mesh.n_dof)
    y = rng.standard_normal(mesh.n_dof)
    x[fixed_mask] = 0.0
    y[fixed_mask] = 0.0
    mx = gmg_std.apply(x)
    my = gmg_std.apply(y)
    sym_err = abs(float(x @ my - y @ mx)) / max(float(np.linalg.norm(x) * np.linalg.norm(my)), 1e-30)
    assert sym_err < 1e-12
    assert float(x @ mx) > 0.0
    assert float(y @ my) > 0.0
    assert float(np.max(np.abs(mx[fixed_mask]))) == 0.0

    # +ITD roller SDF blending
    roller_dofs = _make_roller_dofs(mesh)
    blend = build_itd_blending_from_fixed_dofs(
        roller_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, profile="tanh"
    )
    act = blend.phi_3d.ravel() > 0.0
    gmg_itd = GeometricMultigridPreconditioner3D(td, e, phi_3d=blend.phi_3d)
    x2 = rng.standard_normal(mesh.n_dof)
    y2 = rng.standard_normal(mesh.n_dof)
    x2[~act] = 0.0
    y2[~act] = 0.0
    mx2 = gmg_itd.apply(x2)
    my2 = gmg_itd.apply(y2)
    sym_err2 = abs(float(x2 @ my2 - y2 @ mx2)) / max(float(np.linalg.norm(x2) * np.linalg.norm(my2)), 1e-30)
    assert sym_err2 < 1e-12
    assert float(x2 @ mx2) > 0.0
    assert float(np.max(np.abs(mx2[~act]))) == 0.0


def test_gmg_pcg_reduces_iterations_and_matches_block_jacobi() -> None:
    """GMG cuts PCG iterations by > 50% on both standard 16x8x8 SIMP and +ITD 16x6x6 roller."""
    # (a) Standard 16x8x8 heterogeneous SIMP cantilever
    m1 = StructuredHexMesh3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33)
    td1 = CHiDeNNTDSolver3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e1 = _make_heterogeneous_simp_field(16, 8, 8)
    f1 = _make_tip_load(m1, fz=-1000.0)
    x0_1 = np.flatnonzero(np.isclose(m1.coords[:, 0], 0.0))
    fix1 = np.sort(np.concatenate([3 * x0_1 + c for c in range(3)]))

    sol_bj1 = td1.solve_hybrid_pgd_pcg(
        e1, f1, fixed_dofs=fix1, pgd_modes=0, pcg_tol=1e-7, max_pcg_iter=1500, preconditioner="block_jacobi"
    )
    sol_gmg1 = td1.solve_hybrid_pgd_pcg(
        e1, f1, fixed_dofs=fix1, pgd_modes=0, pcg_tol=1e-7, max_pcg_iter=1500, preconditioner="gmg"
    )
    u_bj1 = sol_bj1.reconstruct_u_glob()
    u_gmg1 = sol_gmg1.reconstruct_u_glob()
    assert sol_gmg1.pcg_iters < 0.5 * sol_bj1.pcg_iters
    assert sol_gmg1.pcg_rel_res <= 1e-7
    assert float(np.linalg.norm(u_gmg1 - u_bj1) / max(np.linalg.norm(u_bj1), 1e-30)) < 1e-5
    assert abs(sol_gmg1.compliance_Nmm - sol_bj1.compliance_Nmm) / max(abs(sol_bj1.compliance_Nmm), 1e-30) < 1e-5

    # (b) +ITD 16x6x6 roller SDF blending + deflation check
    m2 = StructuredHexMesh3D(nx=16, ny=6, nz=6, Lx=160.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33)
    td2 = CHiDeNNTDSolver3D(nx=16, ny=6, nz=6, Lx=160.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e2 = _make_heterogeneous_simp_field(16, 6, 6)
    f2 = _make_tip_load(m2, fz=-1000.0)
    roller2 = _make_roller_dofs(m2)
    blend2 = build_itd_blending_from_fixed_dofs(
        roller2, m2.nnx, m2.nny, m2.nnz, m2.coords, delta_mm=m2.dx, profile="tanh"
    )
    mc2 = blend2.phi_3d.ravel() <= 0.0
    sol_bj2 = solve_itd_blended_pcg(
        td2, e2, f2, blend2, pcg_tol=1e-7, max_pcg_iter=1500, preconditioner="block_jacobi"
    )
    sol_gmg2 = solve_itd_blended_pcg(
        td2, e2, f2, blend2, pcg_tol=1e-7, max_pcg_iter=1500, preconditioner="gmg"
    )
    u_bj2 = sol_bj2.reconstruct_u_glob()
    u_gmg2 = sol_gmg2.reconstruct_u_glob()
    assert sol_gmg2.pcg_iters < 0.5 * sol_bj2.pcg_iters
    assert float(np.max(np.abs(u_gmg2[mc2]))) == 0.0
    assert float(np.linalg.norm(u_gmg2 - u_bj2) / max(np.linalg.norm(u_bj2), 1e-30)) < 1e-5

    # Exact-span deflation + GMG converges in 0 PCG iterations with 0.0 leakage.
    sol_d = solve_itd_blended_pcg(
        td2,
        e2,
        f2,
        blend2,
        pcg_tol=1e-7,
        max_pcg_iter=500,
        deflation_basis=u_gmg2[None, :],
        deflation_accept_tol=1e-5,
        preconditioner="gmg",
    )
    assert sol_d.pcg_iters == 0
    assert float(np.max(np.abs(sol_d.reconstruct_u_glob()[mc2]))) == 0.0


def _assert_warp_kernels_match_numpy(device: str) -> None:
    """Shared parity verification for all 4 Warp GMG kernels on CPU or CUDA."""
    rng = np.random.default_rng(123)
    td = CHiDeNNTDSolver3D(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e = _make_heterogeneous_simp_field(8, 4, 4)

    # 1. H8 matvec kernels (legacy scatter & Phase W1 atomic-free node-centric gather)
    u = rng.standard_normal(3 * td.n_nodes)
    mv_np = td.matvec(e, u).ravel()
    assert td._ke_h8_24 is not None and td._edofs_h8 is not None
    mv_wp = h8_matvec_warp(u, e.ravel(), td._ke_h8_24, td._edofs_h8, 3 * td.n_nodes, device=device)
    mv_ga = h8_matvec_gather_warp(u, e.ravel(), td._ke_h8_24, td.nx, td.ny, td.nz, device=device)
    assert float(np.linalg.norm(mv_wp - mv_np) / max(np.linalg.norm(mv_np), 1e-30)) < 1e-12
    assert float(np.linalg.norm(mv_ga - mv_np) / max(np.linalg.norm(mv_np), 1e-30)) < 1e-12

    # 2. Damped 3x3 Block-Jacobi kernel
    r = rng.standard_normal(3 * td.n_nodes)
    act = np.ones(3 * td.n_nodes, dtype=bool)
    act[0:30] = False
    b_inv = np.linalg.inv(td.block_diag_stiffness(e))
    bj_np = u + 0.55 * np.einsum("nij,nj->ni", b_inv, r.reshape(td.n_nodes, 3)).ravel()
    bj_np[~act] = 0.0
    bj_wp = damped_block_jacobi_step_warp(u, r, b_inv, act, 0.55, device=device)
    assert float(np.linalg.norm(bj_wp - bj_np) / max(np.linalg.norm(bj_np), 1e-30)) < 1e-12

    # 3. Prolongation & Restriction kernels (semi-coarsening included)
    for axes in ((True, True, True), (True, False, True)):
        ncx = 5 if axes[0] else 9
        ncy = 3 if axes[1] else 5
        ncz = 3 if axes[2] else 5
        nfx, nfy, nfz = 9, 5, 5
        uc = rng.standard_normal((ncx, ncy, ncz, 3))
        rf = rng.standard_normal((nfx, nfy, nfz, 3))
        p_np = prolong_3d_numpy(uc, axes)
        p_wp = prolong_3d_warp(uc, axes, device=device)
        r_np = restrict_3d_numpy(rf, axes)
        r_wp = restrict_3d_warp(rf, axes, device=device)
        assert float(np.linalg.norm(p_wp - p_np) / max(np.linalg.norm(p_np), 1e-30)) < 1e-14
        assert float(np.linalg.norm(r_wp - r_np) / max(np.linalg.norm(r_np), 1e-30)) < 1e-14

    # 4. Full GMG V-cycle and Galerkin W-cycle using device-resident Warp match NumPy
    for coarse_op, cyc in (("arithmetic", "v"), ("galerkin", "v"), ("galerkin", "w")):
        gmg_np = GeometricMultigridPreconditioner3D(
            td,
            e,
            fixed_mask=~act,
            config=GMGConfig(use_warp_kernels=False, device="cpu", coarse_operator=coarse_op, cycle=cyc),
        )
        gmg_wp = GeometricMultigridPreconditioner3D(
            td,
            e,
            fixed_mask=~act,
            config=GMGConfig(use_warp_kernels=True, device=device, coarse_operator=coarse_op, cycle=cyc),
        )
        if device.startswith("cuda"):
            assert gmg_wp.active_device == device
        assert gmg_wp._device_resident is True
        z_np = gmg_np.apply(r)
        z_wp = gmg_wp.apply(r)
        assert float(np.linalg.norm(z_wp - z_np) / max(np.linalg.norm(z_np), 1e-30)) < 1e-12


def test_warp_gmg_kernels_cpu_parity() -> None:
    """Verify all 4 NVIDIA Warp GMG kernels on CPU match NumPy reference to < 1e-12."""
    if not HAS_WARP:
        pytest.skip("warp-lang not installed")
    _assert_warp_kernels_match_numpy(device="cpu")


def test_gmg_validation_and_extreme_regimes() -> None:
    """Verify invalid config/preconditioner guards, RBM coarse fallback, and 1e-9 / nu=0.49 SPD stability."""
    mesh = StructuredHexMesh3D(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.49)
    td = CHiDeNNTDSolver3D(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.49, use_chidenn=False)
    e_ext = np.full((8, 4, 4), 70_000.0, dtype=np.float64)
    e_ext[2:6, 1:3, 1:3] = 1e-9 * 70_000.0

    # Validation errors
    with pytest.raises(ValueError, match="n_pre_smooth == n_post_smooth"):
        GMGConfig(n_pre_smooth=2, n_post_smooth=1)
    with pytest.raises(ValueError, match="omega"):
        GMGConfig(omega=2.0)
    with pytest.raises(ValueError, match="device"):
        GMGConfig(device="rocm:0")
    with pytest.raises(ValueError, match="preconditioner"):
        td.solve_hybrid_pgd_pcg(e_ext, np.ones(mesh.n_dof), preconditioner="invalid")  # type: ignore[arg-type]
    bl0 = build_itd_blending_from_fixed_dofs(
        _make_roller_dofs(mesh), mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx
    )
    with pytest.raises(ValueError, match="preconditioner"):
        solve_itd_blended_pcg(td, e_ext, np.ones(mesh.n_dof), bl0, preconditioner="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="odd"):
        restrict_3d_numpy(np.zeros((4, 3, 3, 3)), (True, False, False))

    # Unconstrained (6 RBM) grid safely disables singular direct coarse LU & remains SPD.
    rng = np.random.default_rng(31)
    gmg_rbm = GeometricMultigridPreconditioner3D(td, e_ext, fixed_mask=None)
    assert gmg_rbm.level_summary()[-1]["direct_coarse"] is False
    x = rng.standard_normal(mesh.n_dof)
    y = rng.standard_normal(mesh.n_dof)
    mx = gmg_rbm.apply(x)
    my = gmg_rbm.apply(y)
    assert abs(float(x @ my - y @ mx)) / max(float(np.linalg.norm(x) * np.linalg.norm(my)), 1e-30) < 1e-12
    assert float(x @ mx) > 0.0

    # Extreme SIMP contrast (1e-9) + near-incompressible nu=0.49 stays strictly SPD and converges.
    x0_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fix_dofs = np.sort(np.concatenate([3 * x0_nodes + c for c in range(3)]))
    fix_mask = np.zeros(mesh.n_dof, dtype=bool)
    fix_mask[fix_dofs] = True
    gmg_ext = GeometricMultigridPreconditioner3D(td, e_ext, fixed_mask=fix_mask)
    x[~fix_mask] = rng.standard_normal(int(np.sum(~fix_mask)))
    y[~fix_mask] = rng.standard_normal(int(np.sum(~fix_mask)))
    x[fix_mask] = 0.0
    y[fix_mask] = 0.0
    mx_e = gmg_ext.apply(x)
    my_e = gmg_ext.apply(y)
    assert abs(float(x @ my_e - y @ mx_e)) / max(float(np.linalg.norm(x) * np.linalg.norm(my_e)), 1e-30) < 1e-12
    assert float(x @ mx_e) > 0.0
    sol_ext = td.solve_hybrid_pgd_pcg(
        e_ext, _make_tip_load(mesh), fixed_dofs=fix_dofs, pgd_modes=0, pcg_tol=1e-7, max_pcg_iter=600, preconditioner="gmg"
    )
    assert sol_ext.pcg_rel_res <= 1e-7


def _make_sharp_01_topology_field(nx: int, ny: int, nz: int, e0: float = 70_000.0) -> np.ndarray:
    """Deterministic sharp 0/1 SIMP topology (1e-6 cavities + alternating thin truss ribs)."""
    e = np.full((nx, ny, nz), 1e-6 * e0, dtype=np.float64)
    # Top/bottom flanges + end loading plates + diagonal truss ribs
    e[:, :, 0] = e0
    e[:, :, -1] = e0
    e[0, :, :] = e0
    e[-1, :, :] = e0
    for ix in range(nx):
        iz_diag = (ix * (nz - 1)) // max(nx - 1, 1)
        iz_anti = (nz - 1) - iz_diag
        e[ix, 0, iz_diag] = e0
        e[ix, -1, iz_diag] = e0
        e[ix, 0, iz_anti] = e0
        e[ix, -1, iz_anti] = e0
    # Alternating interior stiffeners/cutouts creating jump discontinuities across coarse blocks
    e[1::2, 1:-1:2, 1:-1] = e0
    e[2::4, ::2, 1:-1] = 1e-6 * e0
    return e


def test_gmg_warp_gather_matvec_parity() -> None:
    """Verify zero-edofs, atomic-free node-centric gather matches matvec (< 1e-12) across shapes."""
    if not HAS_WARP:
        pytest.skip("warp-lang not installed")
    rng = np.random.default_rng(77)
    for nx, ny, nz in ((8, 4, 4), (8, 5, 3), (1, 4, 4)):
        td = CHiDeNNTDSolver3D(
            nx=nx, ny=ny, nz=nz, Lx=10.0 * nx, Ly=10.0 * ny, Lz=10.0 * nz, E0=70_000.0, nu=0.33, use_chidenn=False
        )
        e = np.full((nx, ny, nz), 70_000.0, dtype=np.float64)
        e[::2, ::2, ::2] = 1e-9 * 70_000.0
        u = rng.standard_normal(3 * td.n_nodes)
        ref = td.matvec(e, u).ravel()
        assert td._ke_h8_24 is not None
        got = h8_matvec_gather_warp(u, e.ravel(), td._ke_h8_24, nx, ny, nz, device="cpu")
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
        assert rel < 1e-12, f"Gather parity failed for {(nx, ny, nz)}: {rel}"


def test_gmg_galerkin_exact_algebraic_identity_and_wcycle_spd() -> None:
    """Verify Level-1 Galerkin equals M_1 P_0^T A_0 P_0 M_1 (< 1e-13) and V/W cycles are SPD."""
    from scipy.sparse import diags

    rng = np.random.default_rng(42)

    with pytest.raises(ValueError, match="W-cycle requires coarse_operator='galerkin'"):
        GMGConfig(coarse_operator="arithmetic", cycle="w")
    with pytest.raises(ValueError, match="coarse_operator"):
        GMGConfig(coarse_operator="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycle"):
        GMGConfig(cycle="f")  # type: ignore[arg-type]

    cases = [
        ("std_8x4x4", 8, 4, 4, False),
        ("itd_8x4x4", 8, 4, 4, True),
        ("semi_8x6x4", 8, 6, 4, False),
    ]
    for name, nx, ny, nz, use_itd in cases:
        mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=10.0 * nx, Ly=10.0 * ny, Lz=10.0 * nz, E0=70_000.0, nu=0.33)
        td = CHiDeNNTDSolver3D(
            nx=nx, ny=ny, nz=nz, Lx=10.0 * nx, Ly=10.0 * ny, Lz=10.0 * nz, E0=70_000.0, nu=0.33, use_chidenn=False
        )
        e = _make_heterogeneous_simp_field(nx, ny, nz)

        if use_itd:
            roller = _make_roller_dofs(mesh)
            blend = build_itd_blending_from_fixed_dofs(
                roller, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx, profile="tanh"
            )
            phi_3d = blend.phi_3d
            fix_mask = None
            act0 = phi_3d.ravel() > 0.0
            phi0 = phi_3d.ravel()
        else:
            x0 = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
            fix_mask = np.zeros(mesh.n_dof, dtype=bool)
            fix_mask[np.concatenate([3 * x0 + c for c in range(3)])] = True
            phi_3d = None
            act0 = ~fix_mask
            phi0 = None

        gmg_v = GeometricMultigridPreconditioner3D(
            td,
            e,
            fixed_mask=fix_mask,
            phi_3d=phi_3d,
            config=GMGConfig(coarse_operator="galerkin", cycle="v", max_levels=3),
        )
        gmg_w = GeometricMultigridPreconditioner3D(
            td,
            e,
            fixed_mask=fix_mask,
            phi_3d=phi_3d,
            config=GMGConfig(coarse_operator="galerkin", cycle="w", max_levels=3),
        )

        # Exact algebraic identity: A_1 == M_1 P_0^T A_0 P_0 M_1
        lvl0, lvl1 = gmg_v.levels[0], gmg_v.levels[1]
        assert lvl0.coarsen_axes is not None and lvl1.galerkin_csr is not None
        a0_sub, act0_idx = _assemble_coarse_active_csc(td, e, act0, phi0)
        from scipy.sparse import csr_matrix

        n0 = mesh.n_dof
        rows0, cols0 = a0_sub.nonzero()
        a0_full = csr_matrix((a0_sub.data, (act0_idx[rows0], act0_idx[cols0])), shape=(n0, n0), dtype=np.float64)
        p0 = _build_prolong_sparse_matrix(lvl1.nnx, lvl1.nny, lvl1.nnz, lvl0.coarsen_axes)
        m1 = diags(lvl1.active_mask.astype(np.float64), format="csr", dtype=np.float64)
        ref_a1 = (m1 @ p0.T @ a0_full @ p0 @ m1).tocsr()
        diff_a1 = (lvl1.galerkin_csr - ref_a1).data
        ref_norm = float(np.linalg.norm(ref_a1.data))
        diff_norm = float(np.linalg.norm(diff_a1)) if diff_a1.size else 0.0
        assert diff_norm / max(ref_norm, 1e-30) < 1e-13, f"Galerkin identity failed for {name}"

        # SPD symmetry and zero leakage for V and W cycles
        x = rng.standard_normal(mesh.n_dof)
        y = rng.standard_normal(mesh.n_dof)
        x[~act0] = 0.0
        y[~act0] = 0.0
        for prec in (gmg_v, gmg_w):
            mx = prec.apply(x)
            my = prec.apply(y)
            sym = abs(float(x @ my - y @ mx)) / max(float(np.linalg.norm(x) * np.linalg.norm(my)), 1e-30)
            assert sym < 1e-12, f"Symmetry violated for {name} ({prec.config.cycle}): {sym}"
            assert float(x @ mx) > 0.0
            assert float(np.max(np.abs(mx[~act0]))) == 0.0

        # Device-resident Warp parity (both standard and +ITD)
        if HAS_WARP:
            for cyc, prec_np in (("v", gmg_v), ("w", gmg_w)):
                prec_wp = GeometricMultigridPreconditioner3D(
                    td,
                    e,
                    fixed_mask=fix_mask,
                    phi_3d=phi_3d,
                    config=GMGConfig(coarse_operator="galerkin", cycle=cyc, use_warp_kernels=True, max_levels=3),
                )
                assert prec_wp._device_resident is True
                z_np = prec_np.apply(x)
                z_wp = prec_wp.apply(x)
                rel = float(np.linalg.norm(z_wp - z_np) / max(np.linalg.norm(z_np), 1e-30))
                assert rel < 1e-12, f"Warp parity failed for {name} ({cyc}): {rel}"


def test_gmg_galerkin_wcycle_improves_sharp_01_topology_and_pardiso_coarse() -> None:
    """Galerkin W-cycle cuts PCG iterations on sharp 0/1 SIMP topology and uses PyPARDISO coarsest."""
    mesh = StructuredHexMesh3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33)
    td = CHiDeNNTDSolver3D(nx=16, ny=8, nz=8, Lx=160.0, Ly=80.0, Lz=80.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    e = _make_sharp_01_topology_field(16, 8, 8)
    f = _make_tip_load(mesh, fz=-1000.0)
    x0 = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fix = np.sort(np.concatenate([3 * x0 + c for c in range(3)]))

    sol_bj = td.solve_hybrid_pgd_pcg(
        e, f, fixed_dofs=fix, pgd_modes=0, pcg_tol=1e-7, max_pcg_iter=2000, preconditioner="block_jacobi"
    )
    sol_ar_v = td.solve_hybrid_pgd_pcg(
        e,
        f,
        fixed_dofs=fix,
        pgd_modes=0,
        pcg_tol=1e-7,
        max_pcg_iter=2000,
        preconditioner="gmg",
        gmg_config=GMGConfig(coarse_operator="arithmetic", cycle="v"),
    )
    sol_ga_v = td.solve_hybrid_pgd_pcg(
        e,
        f,
        fixed_dofs=fix,
        pgd_modes=0,
        pcg_tol=1e-7,
        max_pcg_iter=2000,
        preconditioner="gmg",
        gmg_config=GMGConfig(coarse_operator="galerkin", cycle="v"),
    )
    sol_ga_w = td.solve_hybrid_pgd_pcg(
        e,
        f,
        fixed_dofs=fix,
        pgd_modes=0,
        pcg_tol=1e-7,
        max_pcg_iter=2000,
        preconditioner="gmg",
        gmg_config=GMGConfig(coarse_operator="galerkin", cycle="w"),
    )

    u_bj = sol_bj.reconstruct_u_glob()
    for sol in (sol_ga_v, sol_ga_w):
        assert sol.pcg_rel_res <= 1e-7
        u = sol.reconstruct_u_glob()
        assert float(np.linalg.norm(u - u_bj) / max(np.linalg.norm(u_bj), 1e-30)) < 1e-5

    assert sol_ga_w.pcg_iters < sol_ar_v.pcg_iters

    # Verify coarsest direct backend selection
    fix_mask = np.zeros(mesh.n_dof, dtype=bool)
    fix_mask[fix] = True
    prec = GeometricMultigridPreconditioner3D(td, e, fixed_mask=fix_mask, config=GMGConfig(max_levels=4))
    summary = prec.level_summary()
    assert summary[-1]["direct_coarse"] is True
    assert summary[-1]["coarse_operator"] == "galerkin"
    if is_pardiso_available():
        assert summary[-1]["coarse_backend"] == "pypardiso"
    else:
        assert summary[-1]["coarse_backend"] == "scipy_splu"


@pytest.mark.cuda
def test_warp_gmg_kernels_cuda_parity() -> None:
    """Verify all 4 NVIDIA Warp GMG kernels on CUDA match NumPy reference to < 1e-12."""
    if not HAS_WARP:
        pytest.skip("warp-lang not installed")
    import warp as wp  # type: ignore

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device not available")
    _assert_warp_kernels_match_numpy(device="cuda:0")
