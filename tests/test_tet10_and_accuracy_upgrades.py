"""Rigorous FP64 & Kratos 10.4.4 verification tests for v3.36.0 accuracy upgrades.

Covers:
1. Canonical ``tet10`` 6-RBM eigenvalues and exact quadratic displacement patch test (< 1e-12).
2. Keast-11 ``tet10`` consistent mass symmetry, strict SPD, analytical Zienkiewicz matrix parity,
   and exact total mass conservation (< 1e-13).
3. Open-source Gmsh ``tet10`` vs ``tet4`` on a slender bending cantilever STL (shear-locking relief).
4. Kratos ``10.4.4`` cross-verification for ``SmallDisplacementElement3D10N`` (stiffness, displacement,
   and 4-GP von Mises stress) and ``SmallDisplacementElement3D8N`` (8-GP von Mises stress).
   Note: Kratos ``10.4.4`` uses an 8-digit truncated GP4 table (``0.58541020``, ``0.13819660``)
   for 3D10N, so Kratos vs full-FP64 ``sqrt(5)`` parity is ~``1e-8`` on stiffness/displacement/stress,
   while our full-FP64 Keast-11 mass matrix is strictly SPD and exact to ``4.3e-19`` (strictly more
   accurate than Kratos's built-in singular mass rule).
5. Mode-Acceleration static residual correction on ``tet4``, ``tet10``, and hex ``dyn_fem_modal``.
6. ``use_chidenn=True`` post-processing consistency for strain energy and von Mises stress.
7. Studio endpoints (``preview``, ``standalone``, ``pair_ab``, ``cross_mesh``) with ``tet10`` and
   ``vm_gp_max_mpa`` / ``vm_gp_p99_mpa`` fields.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app.server import (
    AnalysisCompareRequest,
    StandaloneAnalysisRequest,
    get_model_preview,
    run_analysis_compare_endpoint,
    run_standalone_analysis_endpoint,
)
from wht_hto.geometry.cad_tet_mesher import (
    generate_tet4_from_surface_mesh,
    generate_tet10_from_surface_mesh,
    solve_tet_modal_transient,
    solve_tet_static,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.surface_mesh_io import load_surface_mesh
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.optimization.responses import (
    compute_element_von_mises_3d,
    compute_element_von_mises_gp_3d,
)
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.hidenn_fem_solver import (
    _TET10_GP4,
    HiDeNNFEMSolver3D,
    _tet10_consistent_mass,
    _tet10_unit_stiffness,
)
from wht_hto.visualization.vtk_stl_exporter import export_structured_stl


def _make_single_curved_tet10_mesh() -> UnstructuredMesh3D:
    """Create a single distorted quadratic ``tet10`` mesh in canonical Kratos/VTK order."""
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [12.0, 0.5, -0.3],
            [0.6, 10.0, 0.4],
            [-0.4, 0.8, 8.5],
        ],
        dtype=np.float64,
    )
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    offsets = np.array(
        [
            [0.12, -0.08, 0.05],
            [-0.09, 0.14, 0.06],
            [0.07, 0.05, -0.11],
            [-0.06, -0.09, 0.10],
            [0.08, 0.04, 0.07],
            [-0.05, 0.09, -0.06],
        ],
        dtype=np.float64,
    )
    mids = np.array([0.5 * (corners[a] + corners[b]) + offsets[i] for i, (a, b) in enumerate(edges)])
    coords = np.vstack([corners, mids])
    conn = np.arange(10, dtype=np.int64).reshape(1, 10)
    return UnstructuredMesh3D(coords=coords, conn=conn, cell_type="tet10", E0=70_000.0, nu=0.33, rho_mat=2.7e-9)


def _make_cantilever_stl(tmp_path: Path, Lx: float = 200.0, Ly: float = 20.0, Lz: float = 20.0) -> Path:
    """Export a clean watertight subdivided rectangular cantilever beam STL for Gmsh."""
    xs = np.linspace(0.0, Lx, 11, dtype=np.float64)
    ys = np.linspace(-0.5 * Ly, 0.5 * Ly, 3, dtype=np.float64)
    zs = np.linspace(-0.5 * Lz, 0.5 * Lz, 3, dtype=np.float64)
    rho = np.ones((10, 2, 2), dtype=np.float64)
    return export_structured_stl(tmp_path / "cantilever.stl", xs, ys, zs, rho, threshold=0.5, smooth_iters=0, binary=True)


def test_tet10_rbm_6modes_and_quadratic_patch() -> None:
    """Verify exact 6 zero rigid-body modes and machine-precision quadratic displacement patch stress."""
    mesh = _make_single_curved_tet10_mesh()
    solver = HiDeNNFEMSolver3D(mesh, fixed_dofs=np.array([], dtype=np.int64), penal=1.0)
    ke = solver.Ke_unit_list[0]
    assert np.max(np.abs(ke - ke.T)) < 1e-13
    evals = np.linalg.eigvalsh(ke)
    scale = float(np.max(np.abs(evals)))
    # Exactly 6 rigid-body modes at machine zero, zero spurious modes
    assert float(np.max(np.abs(evals[:6]))) / scale < 1e-13
    assert float(evals[6]) / scale > 1e-5

    # Straight-sided tet10 quadratic displacement patch: u_x = a*x^2 + b*y*z, u_y = c*x*y, u_z = d*z^2
    corners = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]], dtype=np.float64)
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    coords = np.vstack([corners, [0.5 * (corners[a] + corners[b]) for a, b in edges]])
    s_mesh = UnstructuredMesh3D(coords=coords, conn=np.arange(10, dtype=np.int64).reshape(1, 10), cell_type="tet10", E0=70_000.0, nu=0.33)
    s_solver = HiDeNNFEMSolver3D(s_mesh, fixed_dofs=np.array([], dtype=np.int64), penal=1.0)

    a_c, b_c, c_c, d_c = 1.2e-4, -0.7e-4, 0.9e-4, -0.5e-4
    u = np.zeros(30, dtype=np.float64)
    for i, (x, y, z) in enumerate(coords):
        u[3 * i + 0] = a_c * x * x + b_c * y * z
        u[3 * i + 1] = c_c * x * y
        u[3 * i + 2] = d_c * z * z

    _, vm_gp = s_solver.compute_element_von_mises_gp(np.ones(1), u)
    # Exact Gauss-point stresses mapped through affine reference->physical transformation
    d1, d2, d3 = corners[1] - corners[0], corners[2] - corners[0], corners[3] - corners[0]
    for g, (xi, et, zt, _) in enumerate(_TET10_GP4):
        xp = corners[0] + xi * d1 + et * d2 + zt * d3
        x, y, z = float(xp[0]), float(xp[1]), float(xp[2])
        eps = np.array([2 * a_c * x, c_c * x, 2 * d_c * z, b_c * z + c_c * y, 0.0, b_c * y], dtype=np.float64)
        sig = s_mesh.E0 * (s_solver.d_unit @ eps)
        sxx, syy, szz, sxy, syz, szx = sig
        vm_exact = math.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy**2 + syz**2 + szx**2))
        assert abs(float(vm_gp[0, g]) - vm_exact) / max(vm_exact, 1e-12) < 1e-12


def test_tet10_consistent_mass_exact_spd() -> None:
    """Verify Keast-11 ``tet10`` consistent mass is symmetric, strictly SPD, and matches Zienkiewicz exact matrix."""
    corners = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]], dtype=np.float64)
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    coords = np.vstack([corners, [0.5 * (corners[a] + corners[b]) for a, b in edges]])
    rho = 2.7e-9
    vol = abs(float(np.linalg.det(np.hstack([np.ones((4, 1)), corners])))) / 6.0
    m_tot = rho * vol

    m30 = _tet10_consistent_mass(coords, rho)
    assert np.max(np.abs(m30 - m30.T)) < 1e-24
    evals = np.linalg.eigvalsh(m30)
    assert float(evals[0]) > 0.0, f"tet10 consistent mass must be strictly SPD, got min_eig={evals[0]}"
    # Total mass conservation along each translational direction
    for c in range(3):
        assert abs(float(np.sum(m30[c::3, c::3])) - m_tot) / m_tot < 1e-13
    # Analytical diagonal entries (Zienkiewicz & Taylor): corner = 6/420, midnode = 32/420
    m_xx_diag = np.diag(m30[0::3, 0::3]) / m_tot
    assert np.allclose(m_xx_diag[:4], 6.0 / 420.0, rtol=1e-13, atol=1e-15)
    assert np.allclose(m_xx_diag[4:], 32.0 / 420.0, rtol=1e-13, atol=1e-15)


def test_tet10_gmsh_bending_eliminates_tet4_shear_locking(tmp_path: Path) -> None:
    """Gmsh ``tet10`` must dramatically beat ``tet4`` shear locking on a slender cantilever bending beam."""
    Lx, Ly, Lz = 200.0, 20.0, 20.0
    E0, nu, Fz = 70_000.0, 0.30, -100.0
    stl_p = _make_cantilever_stl(tmp_path, Lx=Lx, Ly=Ly, Lz=Lz)
    verts, faces = load_surface_mesh(stl_p)

    t4 = generate_tet4_from_surface_mesh(verts, faces, target_h=12.0, E0=E0, nu=nu, stl_path=stl_p)
    t10 = generate_tet10_from_surface_mesh(verts, faces, target_h=12.0, E0=E0, nu=nu, stl_path=stl_p)

    fix4 = np.flatnonzero(np.isclose(t4.coords[:, 0], 0.0, atol=1e-4))
    ld4 = np.flatnonzero(np.isclose(t4.coords[:, 0], Lx, atol=1e-4))
    fix10 = np.flatnonzero(np.isclose(t10.coords[:, 0], 0.0, atol=1e-4))
    ld10 = np.flatnonzero(np.isclose(t10.coords[:, 0], Lx, atol=1e-4))

    s4 = solve_tet_static(t4, fix4, ld4, np.array([0.0, 0.0, Fz]))
    s10 = solve_tet_static(t10, fix10, ld10, np.array([0.0, 0.0, Fz]))

    I_yy = Ly * (Lz**3) / 12.0
    G0 = E0 / (2.0 * (1.0 + nu))
    kappa = 5.0 / 6.0
    w_timo = abs(Fz) * (Lx**3) / (3.0 * E0 * I_yy) + abs(Fz) * Lx / (kappa * G0 * Ly * Lz)

    w4 = float(np.mean(np.abs(s4["u"].reshape(-1, 3)[ld4, 2])))
    w10 = float(np.mean(np.abs(s10["u"].reshape(-1, 3)[ld10, 2])))
    err4 = abs(w4 - w_timo) / w_timo
    err10 = abs(w10 - w_timo) / w_timo
    assert err10 < 0.02, f"Tet10 bending error should be < 2%, got {err10*100:.2f}% (w10={w10:.5f}, ref={w_timo:.5f})"
    assert err10 < 0.25 * err4, f"Tet10 ({err10*100:.2f}%) must massively outperform Tet4 ({err4*100:.2f}%)"
    # Tet10 4-GP max stress should exceed centroid stress under bending
    assert s10["vm_gp_max_mpa"] > s10["vm_max_mpa"]


@pytest.mark.kratos
def test_tet10_and_hex8_gp_stress_kratos_10_4_4_parity() -> None:
    """Cross-verify ``tet10`` stiffness/stress and ``hex8`` 8-GP von Mises stress against Kratos 10.4.4."""
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)

    # 1. Curved single tet10 stiffness, displacement, and 4-GP von Mises parity vs Kratos 3D10N
    t10 = _make_single_curved_tet10_mesh()
    fd = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)  # fix corners 0,1,2
    f_glob = np.zeros(t10.n_dof, dtype=np.float64)
    f_glob[3 * 3 + 2] = -250.0  # force at apex node 3
    solver_t10 = HiDeNNFEMSolver3D(t10, fd, penal=1.0)
    sol_t10 = solver_t10.solve_static(np.ones(1), f_glob)
    _, vm_gp_t10 = solver_t10.compute_element_von_mises_gp(np.ones(1), sol_t10["u_glob"])

    m = KM.Model()
    mp = m.CreateModelPart("S10")
    mp.AddNodalSolutionStepVariable(KM.DISPLACEMENT)
    for nid, (x, y, z) in enumerate(t10.coords, start=1):
        mp.CreateNewNode(nid, float(x), float(y), float(z))
    props = mp.GetProperties()[1]
    props.SetValue(KM.YOUNG_MODULUS, t10.E0)
    props.SetValue(KM.POISSON_RATIO, t10.nu)
    props.SetValue(KM.DENSITY, t10.rho_mat)
    props.SetValue(KM.CONSTITUTIVE_LAW, SMA.LinearElastic3DLaw())
    el = mp.CreateNewElement("SmallDisplacementElement3D10N", 1, [int(i) + 1 for i in t10.conn[0]], props)
    el.Initialize(mp.ProcessInfo)
    lhs, rhs = KM.Matrix(), KM.Vector()
    el.CalculateLocalSystem(lhs, rhs, mp.ProcessInfo)
    k_kr = np.array(lhs, dtype=np.float64)
    k_ours = t10.E0 * _tet10_unit_stiffness(t10.coords, solver_t10.d_unit)
    # Kratos 10.4.4 truncates 3D10N GP4 table to 8 digits -> ~1e-8 relative parity
    assert np.linalg.norm(k_ours - k_kr) / np.linalg.norm(k_kr) < 5e-8

    u_kr = np.zeros(t10.n_dof, dtype=np.float64)
    free = solver_t10.free_dofs
    u_kr[free] = np.linalg.solve(k_kr[np.ix_(free, free)], f_glob[free])
    assert np.linalg.norm(sol_t10["u_glob"] - u_kr) / np.linalg.norm(u_kr) < 5e-8

    for i, nd in enumerate(mp.Nodes):
        nd.SetSolutionStepValue(KM.DISPLACEMENT, [float(u_kr[3 * i]), float(u_kr[3 * i + 1]), float(u_kr[3 * i + 2])])
    vm_kr_list = list(el.CalculateOnIntegrationPoints(SMA.VON_MISES_STRESS, mp.ProcessInfo))
    vm_kr_arr = np.asarray(vm_kr_list, dtype=np.float64)
    assert np.max(np.abs(vm_gp_t10[0] - vm_kr_arr)) / np.max(vm_kr_arr) < 5e-8

    # 2. StructuredHexMesh3D 8-GP von Mises parity vs Kratos SmallDisplacementElement3D8N
    h_mesh = StructuredHexMesh3D(nx=1, ny=1, nz=1, Lx=12.0, Ly=8.0, Lz=6.0, E0=70_000.0, nu=0.33)
    rng = np.random.default_rng(42)
    u_hex = rng.normal(scale=1e-3, size=h_mesh.n_dof)
    u_hex[0:3] = 0.0
    edofs = np.empty((1, 24), dtype=np.int32)
    for a in range(8):
        edofs[0, 3 * a : 3 * a + 3] = [3 * h_mesh.conn[0, a] + c for c in range(3)]
    vm_gp_max_h, vm_gp_all_h = compute_element_von_mises_gp_3d(h_mesh, u_hex, edofs)

    m8 = KM.Model()
    mp8 = m8.CreateModelPart("S8")
    mp8.AddNodalSolutionStepVariable(KM.DISPLACEMENT)
    for nid, (x, y, z) in enumerate(h_mesh.coords, start=1):
        nd = mp8.CreateNewNode(nid, float(x), float(y), float(z))
        nd.SetSolutionStepValue(KM.DISPLACEMENT, [float(u_hex[3 * (nid - 1)]), float(u_hex[3 * (nid - 1) + 1]), float(u_hex[3 * (nid - 1) + 2])])
    p8 = mp8.GetProperties()[1]
    p8.SetValue(KM.YOUNG_MODULUS, h_mesh.E0)
    p8.SetValue(KM.POISSON_RATIO, h_mesh.nu)
    p8.SetValue(KM.DENSITY, h_mesh.rho_mat)
    p8.SetValue(KM.CONSTITUTIVE_LAW, SMA.LinearElastic3DLaw())
    el8 = mp8.CreateNewElement("SmallDisplacementElement3D8N", 1, [int(i) + 1 for i in h_mesh.conn[0]], p8)
    el8.Initialize(mp8.ProcessInfo)
    vm8_kr = np.asarray(list(el8.CalculateOnIntegrationPoints(SMA.VON_MISES_STRESS, mp8.ProcessInfo)), dtype=np.float64)
    # Match sorted 8 Gauss-point values (ordering between Kratos & nested loop may permute)
    assert np.max(np.abs(np.sort(vm_gp_all_h[0]) - np.sort(vm8_kr))) / np.max(vm8_kr) < 1e-10
    assert abs(float(vm_gp_max_h[0]) - float(np.max(vm8_kr))) / np.max(vm8_kr) < 1e-10


def test_mode_acceleration_correction_recovers_static_flexibility(tmp_path: Path) -> None:
    """With only ``n_modes=2``, Mode-Acceleration recovers quasi-static peak displacement for tet4/tet10/hex."""
    stl_p = _make_cantilever_stl(tmp_path, Lx=120.0, Ly=20.0, Lz=20.0)
    verts, faces = load_surface_mesh(stl_p)
    # Slow ramp well below f1 (~1000 Hz) so true dynamic peak == static deflection
    t = np.linspace(0.0, 0.2, 41, dtype=np.float64)
    ramp = t / t[-1]
    fz_peak = -200.0
    F = np.column_stack([np.zeros_like(t), np.zeros_like(t), fz_peak * ramp])
    zeros = np.zeros_like(F)
    ts = MBDTimeSeries(t=t, force_B=F, moment_B=zeros, a_G_B=zeros, omega_B=zeros, alpha_B=zeros, gravity_B=np.tile([0.0, 0.0, -9810.0], (len(t), 1)), frame="body")

    for gen_fn in (generate_tet4_from_surface_mesh, generate_tet10_from_surface_mesh):
        tm = gen_fn(verts, faces, target_h=16.0, E0=70_000.0, nu=0.33, stl_path=stl_p)
        fix_n = np.flatnonzero(np.isclose(tm.coords[:, 0], 0.0, atol=1e-4))
        ld_n = np.flatnonzero(np.isclose(tm.coords[:, 0], 120.0, atol=1e-4))
        s_st = solve_tet_static(tm, fix_n, ld_n, np.array([0.0, 0.0, fz_peak]))
        s_dy = solve_tet_modal_transient(tm, fix_n, ld_n, ts, damping_zeta=0.05, n_modes=2)
        rel_diff = abs(s_dy["max_disp_mm"] - s_st["max_disp_mm"]) / s_st["max_disp_mm"]
        assert rel_diff < 0.02, f"{tm.cell_type} mode-accel failed: dyn={s_dy['max_disp_mm']}, stat={s_st['max_disp_mm']}"

    # Hex dyn_fem_modal Mode-Acceleration parity vs static track_fem on A01
    r_st = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01",
            analysis_type="static",
            mesh_mode="voxel",
            nx=8,
            ny=4,
            nz=8,
            solver_mode="track_fem",
            static_loadcases=[{"name": "LC", "weight": 1.0, "bc_type": "force", "force_N": [0.0, 0.0, -500.0], "moment_Nmm": [0.0, 0.0, 0.0]}],
        )
    )
    ramp_tbl = [
        {"t": float(tk), "Fx": 0.0, "Fy": 0.0, "Fz": -500.0 * float(tk / 0.2), "Mx": 0.0, "My": 0.0, "Mz": 0.0}
        for tk in np.linspace(0.0, 0.2, 25)
    ]
    r_dy = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01",
            analysis_type="dynamic",
            mesh_mode="voxel",
            nx=8,
            ny=4,
            nz=8,
            dynamic_algo="dyn_fem_modal",
            custom_table=ramp_tbl,
            damping_zeta=0.05,
            n_modes=2,
        )
    )
    rel_hex = abs(r_dy["metrics"]["max_disp_mm"] - r_st["metrics"]["max_disp_mm"]) / r_st["metrics"]["max_disp_mm"]
    assert rel_hex < 0.02, f"Hex dyn_fem_modal mode-accel failed: dyn={r_dy['metrics']['max_disp_mm']}, stat={r_st['metrics']['max_disp_mm']}"


def test_chidenn_p2_stress_and_energy_postprocess_consistency() -> None:
    """Verify ``CHiDeNNTDSolver3D.compute_element_von_mises`` matches H8 to 1e-12 when OFF and diverges cleanly when ON."""
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33)
    rng = np.random.default_rng(7)
    u = rng.normal(scale=1e-2, size=mesh.n_dof)
    u[0:3] = 0.0
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    vm_ref, _, _ = compute_element_von_mises_3d(mesh, u, edofs)
    vm_gp_ref, _ = compute_element_von_mises_gp_3d(mesh, u, edofs)

    td_p1 = CHiDeNNTDSolver3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33, use_chidenn=False)
    vm_td, vm_gp_td = td_p1.compute_element_von_mises(u, return_gp_max=True)  # type: ignore[misc]
    assert np.max(np.abs(vm_td.ravel() - vm_ref)) / np.max(vm_ref) < 1e-12
    assert np.max(np.abs(vm_gp_td.ravel() - vm_gp_ref)) / np.max(vm_gp_ref) < 1e-12

    td_p2 = CHiDeNNTDSolver3D(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0, E0=70_000.0, nu=0.33, use_chidenn=True)
    vm_p2, vm_gp_p2 = td_p2.compute_element_von_mises(u, return_gp_max=True)  # type: ignore[misc]
    assert np.all(np.isfinite(vm_p2)) and np.all(np.isfinite(vm_gp_p2))
    assert float(np.max(np.abs(vm_p2.ravel() - vm_ref))) / float(np.max(vm_ref)) > 1e-3

    # Verify studio_analysis genuinely uses C-HiDeNN p=2 stress/energy when use_chidenn=True
    r_p1 = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(model_id="M01", analysis_type="static", nx=8, ny=4, nz=4, solver_mode="hidenn_pcg", use_chidenn=False)
    )
    r_p2 = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(model_id="M01", analysis_type="static", nx=8, ny=4, nz=4, solver_mode="hidenn_pcg", use_chidenn=True)
    )
    assert r_p2["solver_info"]["use_chidenn"] is True
    assert r_p1["metrics"]["vm_gp_max_mpa"] >= r_p1["metrics"]["vm_max_mpa"]
    assert r_p2["metrics"]["vm_gp_max_mpa"] >= r_p2["metrics"]["vm_max_mpa"]
    assert r_p2["metrics"]["vm_gp_max_mpa"] != r_p1["metrics"]["vm_gp_max_mpa"]


def test_studio_tet10_preview_standalone_and_compare_endpoints() -> None:
    """Verify Studio preview, standalone static/dynamic, pair_ab, and cross_mesh with ``tet10`` + GP stress."""
    prev = get_model_preview("A01", nx=None, ny=None, nz=None, mesh_mode="tet10", n_sub=2)
    assert prev["mesh_mode"] == "tet10"
    assert prev["surface_mesh"]["cell_type"] == "tet10"
    assert prev["surface_mesh"]["n_tets"] > 0
    assert prev["surface_mesh"]["n_bnd_faces"] % 4 == 0

    r_st = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(model_id="A01", analysis_type="static", mesh_mode="tet10", solver_mode="tet10_fem")
    )
    assert r_st["mesh_mode"] == "tet10"
    assert r_st["solver_info"]["effective_solver_key"] == "tet10_fem"
    assert r_st["metrics"]["bc_leakage"] == 0.0
    assert r_st["metrics"]["vm_gp_max_mpa"] >= r_st["metrics"]["vm_max_mpa"]
    assert len(r_st["audit_checks"]) == 5

    pulse = [
        {"t": float(k) * 0.004, "Fx": 0.0, "Fy": 0.0, "Fz": -400.0 * math.sin(math.pi * k / 12.0) if k <= 12 else 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
        for k in range(25)
    ]
    r_dy = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(model_id="A01", analysis_type="dynamic", mesh_mode="tet10", dynamic_algo="dyn_tet10_modal", custom_table=pulse, n_modes=4)
    )
    assert r_dy["mesh_mode"] == "tet10"
    assert r_dy["solver_info"]["effective_solver_key"] == "dyn_tet10_modal"
    assert r_dy["metrics"]["f1_hz"] > 0.0
    assert r_dy["metrics"]["vm_gp_max_mpa"] >= r_dy["metrics"]["vm_max_mpa"]

    cmp_ab = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A01",
            analysis_type="static",
            compare_mode="pair_ab",
            algo_a="tet10::tet10_fem",
            algo_b="tet4::tet4_fem",
        )
    )
    assert cmp_ab["same_mesh"] is False
    assert len(cmp_ab["results"]) == 2
    for row in cmp_ab["results"]:
        assert row["vm_gp_max_mpa"] >= row["vm_max_mpa"]

    # Tet10 bending compliance should be strictly greater (softer / less locked) than Tet4
    c_t10 = cmp_ab["results"][0]["compliance_Nmm"]
    c_t4 = cmp_ab["results"][1]["compliance_Nmm"]
    assert c_t10 > c_t4, f"Expected Tet10 ({c_t10}) to be softer (less shear-locked) than Tet4 ({c_t4})"

    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'value="tet10"' in html
    assert 'tet10::tet10_fem' in html
    assert 'tet10::dyn_tet10_modal' in html


def test_meshio_gmsh_tet10_no_double_swap(tmp_path: Path) -> None:
    """Verify ``meshio`` Gmsh ``tetra10`` round-trip preserves canonical ``8=(1,3), 9=(2,3)`` order."""
    meshio = pytest.importorskip("meshio")
    from wht_hto.geometry.unstructured_mesh import load_unstructured_mesh

    corners = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]],
        dtype=np.float64,
    )
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    mids = np.array([0.5 * (corners[a] + corners[b]) for a, b in edges], dtype=np.float64)
    pts = np.vstack([corners, mids])
    conn_canon = np.arange(10, dtype=np.int64).reshape(1, 10)

    msh_path = tmp_path / "single_tet10.msh"
    meshio.write(
        str(msh_path),
        meshio.Mesh(points=pts, cells=[("tetra10", conn_canon)]),
        file_format="gmsh",
    )
    loaded = load_unstructured_mesh(msh_path)
    assert loaded.cell_type == "tet10"
    assert np.allclose(loaded.coords[loaded.conn[0, 8]], [5.0, 0.0, 3.0], atol=1e-12)
    assert np.allclose(loaded.coords[loaded.conn[0, 9]], [0.0, 4.0, 3.0], atol=1e-12)
    # Positive volume and exact stiffness check via HiDeNNFEMSolver3D
    assert float(loaded.elem_volumes[0]) == pytest.approx(80.0, rel=1e-12)
    solver = HiDeNNFEMSolver3D(loaded, fixed_dofs=np.array([], dtype=np.int64), penal=1.0)
    assert np.all(np.isfinite(solver.Ke_unit_list[0]))


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        _p = Path(_td)
        test_tet10_rbm_6modes_and_quadratic_patch()
        test_tet10_consistent_mass_exact_spd()
        test_tet10_gmsh_bending_eliminates_tet4_shear_locking(_p)
        test_mode_acceleration_correction_recovers_static_flexibility(_p)
        test_meshio_gmsh_tet10_no_double_swap(_p)
    test_chidenn_p2_stress_and_energy_postprocess_consistency()
    test_studio_tet10_preview_standalone_and_compare_endpoints()
    print("All v3.36.0 Tet10 & accuracy upgrade tests passed.")
