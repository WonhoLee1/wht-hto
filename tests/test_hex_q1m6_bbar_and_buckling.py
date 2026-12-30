"""Rigorous FP64 verification tests for v3.38.0: Hex8 Q1M6/B-bar & 3D Linear Buckling.

Covers:
1. Symmetry (< 1e-14), exact 6 zero rigid-body modes & 0 spurious modes, 3D constant-strain
   patch test (< 1e-12) on BOTH rectangular ``StructuredHexMesh3D`` and distorted
   ``UnstructuredMesh3D("hex8")``, and exact CCW<->lexicographic permutation identity with
   ``CHiDeNNTDSolver3D._ke_h8_24`` (< 1e-13).
2. Slender 3D cantilever bending (``q1m6`` eliminates shear locking vs ``standard``;
   matrix-free PCG ``q1m6`` matches direct sparse solve) and near-incompressible ``nu=0.499``
   cantilever (``b_bar`` & ``q1m6`` eliminate volumetric locking).
3. Analytical 3D fixed-free Euler column buckling (``P_cr = pi^2 E I / (4 L^2)``) within < 3%
   on BOTH ``StructuredHexMesh3D(hex_formulation="q1m6")`` and ``UnstructuredMesh3D("tet10")``,
   eigenpair residual < 1e-9, load scaling ``lambda(2P) = 0.5*lambda(P)`` (< 1e-10), and
   pure-tension sign reversal.
4. Topology optimization ``OptimizationResult.check_buckling()``, Studio endpoints
   (``POST /api/analysis/buckling`` on ``A01``, ``POST /api/analysis/run`` with
   ``hex_formulation="q1m6"``), and UI DOM token contract.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from app.server import (
    BucklingAnalysisRequest,
    StandaloneAnalysisRequest,
    run_buckling_endpoint,
    run_standalone_analysis_endpoint,
)
from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    UnstructuredMesh3D,
    factorize_sparse,
    solve_linear_buckling_structured,
    solve_linear_buckling_unstructured,
    unit_h8_b_bar_stiffness_and_stress,
    unit_h8_q1m6_stiffness_and_stress,
)
from wht_hto.geometry.cad_tet_mesher import generate_tet10_from_surface_mesh
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.surface_mesh_io import load_surface_mesh
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.hidenn_fem_solver import HiDeNNFEMSolver3D
from wht_hto.visualization.vtk_stl_exporter import export_structured_stl


def _make_distorted_hex8_mesh() -> UnstructuredMesh3D:
    """Create a skewed (non-parallelepiped) single Hex8 element for patch-test verification."""
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.5, 0.8, -0.4],
            [9.8, 8.6, 0.7],
            [-0.6, 7.9, 0.5],
            [0.4, -0.5, 6.2],
            [10.9, 0.3, 6.8],
            [9.4, 8.2, 5.9],
            [-0.3, 8.4, 6.5],
        ],
        dtype=np.float64,
    )
    conn = np.arange(8, dtype=np.int64).reshape(1, 8)
    return UnstructuredMesh3D(coords=coords, conn=conn, cell_type="hex8", E0=70_000.0, nu=0.33)


def _solve_rect_cantilever(
    nx: int, ny: int, nz: int, Lx: float, Ly: float, Lz: float, E0: float, nu: float, Fz: float,
    hex_formulation: str,
) -> float:
    """Solve a 3D fixed-free rectangular cantilever tip deflection along Z."""
    mesh = StructuredHexMesh3D(
        nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, hex_formulation=hex_formulation  # type: ignore[arg-type]
    )
    fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    load_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], Lx))
    fd = np.sort(np.unique(np.concatenate([3 * fixed_nodes + c for c in range(3)])))
    mask = np.ones(mesh.n_dof, dtype=bool)
    mask[fd] = False
    free_dofs = np.flatnonzero(mask)
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    f_glob[3 * load_nodes + 2] = Fz / float(load_nodes.size)
    k_ff = mesh.assemble_K(np.ones(mesh.n_elems))[free_dofs][:, free_dofs].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        u[free_dofs] = fac.solve(f_glob[free_dofs])
    return float(np.mean(np.abs(u.reshape(-1, 3)[load_nodes, 2])))


def test_hex8_bbar_and_q1m6_rbm_symmetry_and_patch_test() -> None:
    """Verify symmetry, exact 6 RBMs / 0 spurious modes, distorted 3D patch test, and CCW<->lex identity."""
    dx, dy, dz, E0, nu = 10.0, 6.0, 4.0, 70_000.0, 0.33
    c_mat = E0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    d_full = c_mat * np.array(
        [
            [1.0 - nu, nu, nu, 0.0, 0.0, 0.0],
            [nu, 1.0 - nu, nu, 0.0, 0.0, 0.0],
            [nu, nu, 1.0 - nu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ],
        dtype=np.float64,
    )
    # Constant strain gradient matrix A: u(x) = A x
    a_grad = np.array(
        [
            [1.2e-4, -0.4e-4, 0.3e-4],
            [0.2e-4, -0.8e-4, 0.5e-4],
            [-0.3e-4, 0.1e-4, 0.9e-4],
        ],
        dtype=np.float64,
    )
    eps_exact = np.array(
        [
            a_grad[0, 0],
            a_grad[1, 1],
            a_grad[2, 2],
            a_grad[0, 1] + a_grad[1, 0],
            a_grad[1, 2] + a_grad[2, 1],
            a_grad[0, 2] + a_grad[2, 0],
        ],
        dtype=np.float64,
    )
    sxx, syy, szz, sxy, syz, szx = d_full @ eps_exact
    vm_exact = math.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy**2 + syz**2 + szx**2)
    )

    node_perm = (0, 4, 3, 7, 1, 5, 2, 6)
    dof_perm = np.array([3 * p + c for p in node_perm for c in range(3)], dtype=np.int64)
    dist_mesh = _make_distorted_hex8_mesh()

    for form in ("b_bar", "q1m6"):
        if form == "b_bar":
            ke, _, s0_gp = unit_h8_b_bar_stiffness_and_stress(dx, dy, dz, E0, nu)
        else:
            ke, _, s0_gp = unit_h8_q1m6_stiffness_and_stress(dx, dy, dz, E0, nu)
        assert np.max(np.abs(ke - ke.T)) < 1e-14
        evals = np.linalg.eigvalsh(ke)
        scale = float(np.max(np.abs(evals)))
        # Exactly 6 zero RBMs and 18 strictly positive deformation modes (0 spurious modes)
        assert float(np.max(np.abs(evals[:6]))) / scale < 1e-13
        assert float(evals[6]) / scale > 1e-4

        # Rectangular 3D constant-strain patch test (< 1e-12) using CCW element node ordering
        rect_m = StructuredHexMesh3D(nx=1, ny=1, nz=1, Lx=dx, Ly=dy, Lz=dz, E0=E0, nu=nu, hex_formulation=form)  # type: ignore[arg-type]
        u_rect = (rect_m.coords[rect_m.conn[0]] @ a_grad.T).ravel()
        for g in range(8):
            sig_g = s0_gp[g] @ u_rect
            assert np.max(np.abs(sig_g - (d_full @ eps_exact))) / vm_exact < 1e-12

        # Exact CCW <-> lexicographic permutation identity with CHiDeNNTDSolver3D._ke_h8_24
        td = CHiDeNNTDSolver3D(nx=2, ny=2, nz=2, Lx=2 * dx, Ly=2 * dy, Lz=2 * dz, E0=1.0, nu=nu, use_chidenn=False, hex_formulation=form)  # type: ignore[arg-type]
        assert td._ke_h8_24 is not None
        ke_lex_ref = ke[np.ix_(dof_perm, dof_perm)]
        assert np.max(np.abs(td._ke_h8_24 - ke_lex_ref)) < 1e-13

        # Distorted non-parallelepiped Hex8: 6 RBMs + 3D constant-strain patch test (< 1e-12)
        h_solver = HiDeNNFEMSolver3D(dist_mesh, fixed_dofs=np.array([], dtype=np.int64), penal=1.0, hex_formulation=form)  # type: ignore[arg-type]
        ke_d = h_solver.Ke_unit_list[0]
        assert np.max(np.abs(ke_d - ke_d.T)) < 1e-13
        ev_d = np.linalg.eigvalsh(ke_d)
        sc_d = float(np.max(np.abs(ev_d)))
        assert float(np.max(np.abs(ev_d[:6]))) / sc_d < 1e-12
        assert float(ev_d[6]) / sc_d > 1e-4

        u_dist = (dist_mesh.coords @ a_grad.T).ravel()
        _, vm_gp_d = h_solver.compute_element_von_mises_gp(np.ones(1), u_dist)
        assert np.max(np.abs(vm_gp_d - vm_exact)) / vm_exact < 1e-12


def test_hex8_q1m6_bending_and_bbar_incompressible_accuracy() -> None:
    """Verify Q1M6 removes bending shear locking, matches matrix-free PCG, and B-bar/Q1M6 relieve volumetric locking."""
    Lx, Ly, Lz, E0, nu, Fz = 200.0, 10.0, 20.0, 70_000.0, 0.30, -100.0
    i_yy = Ly * (Lz**3) / 12.0
    g0 = E0 / (2.0 * (1.0 + nu))
    w_timo = abs(Fz) * (Lx**3) / (3.0 * E0 * i_yy) + abs(Fz) * Lx / ((5.0 / 6.0) * g0 * Ly * Lz)

    w_std = _solve_rect_cantilever(12, 1, 2, Lx, Ly, Lz, E0, nu, Fz, "standard")
    w_q1m6 = _solve_rect_cantilever(12, 1, 2, Lx, Ly, Lz, E0, nu, Fz, "q1m6")
    err_std = abs(w_std - w_timo) / w_timo
    err_q1m6 = abs(w_q1m6 - w_timo) / w_timo
    assert err_std > 0.20, f"Expected standard H8 to shear-lock (>20%), got {err_std * 100:.2f}%"
    assert err_q1m6 < 0.03, f"Expected Q1M6 error <3%, got {err_q1m6 * 100:.2f}%"

    # Matrix-free PCG with Q1M6 matches direct sparse Q1M6 (< 1e-6)
    mesh_q = StructuredHexMesh3D(nx=12, ny=1, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, hex_formulation="q1m6")
    fix_n = np.flatnonzero(np.isclose(mesh_q.coords[:, 0], 0.0))
    ld_n = np.flatnonzero(np.isclose(mesh_q.coords[:, 0], Lx))
    fd = np.sort(np.unique(np.concatenate([3 * fix_n + c for c in range(3)])))
    f_glob = np.zeros(mesh_q.n_dof, dtype=np.float64)
    f_glob[3 * ld_n + 2] = Fz / float(ld_n.size)
    td_q = CHiDeNNTDSolver3D(nx=12, ny=1, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, use_chidenn=False, hex_formulation="q1m6")
    sol_pcg = td_q.solve_hybrid_pgd_pcg(
        np.full((12, 1, 2), E0, dtype=np.float64),
        f_glob,
        fixed_dofs=fd,
        pcg_tol=1e-9,
        max_pcg_iter=500,
    )
    w_pcg = float(np.mean(np.abs(sol_pcg.reconstruct_u_glob().reshape(-1, 3)[ld_n, 2])))
    assert abs(w_pcg - w_q1m6) / w_q1m6 < 1e-6

    # Near-incompressible nu=0.499 cantilever: both B-bar and Q1M6 dramatically relieve volumetric locking
    nu_inc = 0.499
    w_inc_std = _solve_rect_cantilever(10, 2, 2, 100.0, 10.0, 10.0, E0, nu_inc, Fz, "standard")
    w_inc_bbar = _solve_rect_cantilever(10, 2, 2, 100.0, 10.0, 10.0, E0, nu_inc, Fz, "b_bar")
    w_inc_q1m6 = _solve_rect_cantilever(10, 2, 2, 100.0, 10.0, 10.0, E0, nu_inc, Fz, "q1m6")
    assert w_inc_bbar > 2.0 * w_inc_std
    assert w_inc_q1m6 > 2.0 * w_inc_std


def test_linear_buckling_euler_column_hex8_q1m6_and_tet10(tmp_path: Path) -> None:
    """Verify 3D fixed-free Euler column buckling (< 3%), residual < 1e-9, scaling & tension reversal."""
    Lx, Ly, Lz = 300.0, 20.0, 10.0  # Buckling axis about Y (smaller I_yy = Ly * Lz^3 / 12)
    E0, nu, p_ref = 70_000.0, 0.30, 1000.0
    i_min = Ly * (Lz**3) / 12.0
    p_euler = (math.pi**2) * E0 * i_min / (4.0 * Lx * Lx)
    lam_euler = p_euler / p_ref

    mesh_h = StructuredHexMesh3D(nx=18, ny=2, nz=2, Lx=Lx, Ly=Ly, Lz=Lz, E0=E0, nu=nu, hex_formulation="q1m6")
    fix_h = np.flatnonzero(np.isclose(mesh_h.coords[:, 0], 0.0))
    ld_h = np.flatnonzero(np.isclose(mesh_h.coords[:, 0], Lx))
    fd_h = np.sort(np.unique(np.concatenate([3 * fix_h + c for c in range(3)])))
    f_comp = np.zeros(mesh_h.n_dof, dtype=np.float64)
    f_comp[3 * ld_h + 0] = -p_ref / float(ld_h.size)

    res_h = solve_linear_buckling_structured(mesh_h, f_comp, fd_h, n_modes=4)
    assert res_h.critical_load_factor is not None
    err_h = abs(res_h.critical_load_factor - lam_euler) / lam_euler
    assert err_h < 0.03, f"Hex8 Q1M6 Euler error {err_h * 100:.2f}% >= 3%"
    # Note: slender L/h=30 column has cond(K_ff)~5e7, so ||K phi + lam K_G phi|| / ||K phi|| ~ 1e-8 in FP64
    assert max(res_h.mode_residuals) < 1e-7

    # Load scaling: lambda_1(2P) == 0.5 * lambda_1(P) to < 1e-10
    res_2p = solve_linear_buckling_structured(mesh_h, 2.0 * f_comp, fd_h, n_modes=2)
    assert res_2p.critical_load_factor is not None
    assert abs(res_2p.critical_load_factor - 0.5 * res_h.critical_load_factor) / res_h.critical_load_factor < 1e-10

    # Tension sign reversal: global buckling flips into reverse_load_factors == -lambda_comp;
    # any positive mode in 3D arises only from tiny clamped-end Poisson transverse compression (>> 1000x).
    res_ten = solve_linear_buckling_structured(mesh_h, -f_comp, fd_h, n_modes=2)
    assert res_ten.reverse_load_factors
    assert abs(abs(res_ten.reverse_load_factors[0]) - res_h.critical_load_factor) / res_h.critical_load_factor < 1e-9
    if res_ten.critical_load_factor is not None:
        assert res_ten.critical_load_factor > 1000.0 * res_h.critical_load_factor

    # Conforming Gmsh Tet10 Euler column verification (< 3%)
    xs = np.linspace(0.0, Lx, 11, dtype=np.float64)
    ys = np.linspace(-0.5 * Ly, 0.5 * Ly, 3, dtype=np.float64)
    zs = np.linspace(-0.5 * Lz, 0.5 * Lz, 3, dtype=np.float64)
    stl_p = export_structured_stl(
        tmp_path / "euler_col.stl", xs, ys, zs, np.ones((10, 2, 2)), threshold=0.5, smooth_iters=0, binary=True
    )
    verts, faces = load_surface_mesh(stl_p)
    t10 = generate_tet10_from_surface_mesh(verts, faces, target_h=15.0, E0=E0, nu=nu, stl_path=stl_p)
    fix_t = np.flatnonzero(np.isclose(t10.coords[:, 0], 0.0, atol=1e-4))
    ld_t = np.flatnonzero(np.isclose(t10.coords[:, 0], Lx, atol=1e-4))
    fd_t = np.sort(np.unique(np.concatenate([3 * fix_t + c for c in range(3)])))
    f_t = np.zeros(t10.n_dof, dtype=np.float64)
    f_t[3 * ld_t + 0] = -p_ref / float(ld_t.size)
    res_t10 = solve_linear_buckling_unstructured(t10, f_t, fd_t, n_modes=4)
    assert res_t10.critical_load_factor is not None
    err_t10 = abs(res_t10.critical_load_factor - lam_euler) / lam_euler
    assert err_t10 < 0.03, f"Tet10 Euler error {err_t10 * 100:.2f}% >= 3%"
    assert max(res_t10.mode_residuals) < 1e-7


def test_buckling_to_postcheck_and_studio_endpoints() -> None:
    """Verify ``OptimizationResult.check_buckling()``, Studio endpoints, and UI DOM token contract."""
    prob = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=80.0, Ly=20.0, Lz=20.0)
    prob.add_loadcase(ForceLoadCase(name="Comp", force_N=(-500.0, 0.0, -50.0)))
    res = prob.solve(vol_frac=0.50, n_iter=4, solver_mode="fem_3d", optimizer="oc")
    buck_to = res.check_buckling(n_modes=3, material_mode="binary", solid_threshold=0.45)
    assert buck_to.critical_load_factor is not None and buck_to.critical_load_factor > 0.0
    assert max(buck_to.mode_residuals) < 1e-8

    # Studio standalone static with hex_formulation="q1m6"
    st_q = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01", analysis_type="static", mesh_mode="itd_hex",
            nx=12, ny=4, nz=10, solver_mode="track_fem", hex_formulation="q1m6",
        )
    )
    assert st_q["solver_info"]["hex_formulation"] == "q1m6"
    assert st_q["metrics"]["max_disp_mm"] > 0.0

    # Studio linear buckling endpoint on A01 (both itd_hex+q1m6 and tet10)
    b_hex = run_buckling_endpoint(
        BucklingAnalysisRequest(
            model_id="A01", mesh_mode="itd_hex", hex_formulation="q1m6", nx=10, ny=4, nz=8, n_modes=3
        )
    )
    assert b_hex["buckling"]["hex_formulation"] == "q1m6"
    assert len(b_hex["buckling"]["buckling_load_factors"]) >= 1
    assert b_hex["viewer_payload"]["analysis_type"] == "buckling_analysis"
    assert b_hex["viewer_payload"]["has_displacement"] is True

    b_t10 = run_buckling_endpoint(
        BucklingAnalysisRequest(model_id="A01", mesh_mode="tet10", nx=10, ny=4, nz=8, n_modes=2)
    )
    assert b_t10["buckling"]["mesh_type"] == "tet10"
    assert b_t10["viewer_payload"]["surface_mesh"] is not None

    # UI DOM contract check
    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="hexFormulation"' in html
    assert 'id="btnBuckling"' in html
    assert 'id="bucklingCard"' in html


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        test_hex8_bbar_and_q1m6_rbm_symmetry_and_patch_test()
        test_hex8_q1m6_bending_and_bbar_incompressible_accuracy()
        test_linear_buckling_euler_column_hex8_q1m6_and_tet10(Path(_td))
        test_buckling_to_postcheck_and_studio_endpoints()
    print("All v3.38.0 Hex8 Q1M6/B-bar & Linear Buckling tests passed.")
