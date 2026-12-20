"""Automated verification tests for v2.5.0: Static NLopt continuation, FRF, WarmStartBank, Mfg invariants & Kratos parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from wht_hto import (
    DesignProblem,
    DynamicMBDLoadCase,
    ForceLoadCase,
    MaterialConfig,
    WarmStartBank,
    build_problem_from_preset,
    compute_modal_frf,
    is_kratos_available,
)
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification


def test_static_nlopt_two_stage_continuation_connected() -> None:
    """Verify static NLopt uses 2-stage continuation (beta 1->4), reduces compliance, and stays connected."""
    prob = (
        DesignProblem.from_box(
            nx=10,
            ny=3,
            nz=3,
            Lx=300.0,
            Ly=60.0,
            Lz=60.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="JointLoad", force_N=(-1200.0, 0.0, -250.0), moment_Nmm=(0.0, 120_000.0, 0.0)))
    )
    res = prob.solve(vol_frac=0.45, n_iter=20, optimizer="nlopt_ccsaq")
    history = res.metadata.get("outer_esl_history", [])
    assert len(history) == 2
    assert res.connectivity.hubs_connected_26 is True
    assert res.connectivity.n_floating_voxels_removed == 0
    assert res.compliance_history[-1] < res.compliance_history[0]
    assert res.metadata["constraints"]["vol_frac_actual_pre_clean"] <= 0.47


def test_warm_start_bank_timeseries_seed_and_nlopt_feasibility() -> None:
    """Verify WarmStartBank.from_solved_cases produces a valid seed handled feasibly by NLopt."""
    prof_dir = Path(__file__).resolve().parents[1] / "data" / "profiles"
    lc1 = DynamicMBDLoadCase.from_csv(prof_dir / "shank_walking_70kg.csv", name="Walk", max_esl_cases=2)
    lc2 = DynamicMBDLoadCase.from_csv(prof_dir / "leg_jump_landing_70kg.csv", name="Jump", max_esl_cases=2)
    lc_q = DynamicMBDLoadCase.from_csv(prof_dir / "shank_running_70kg.csv", name="Run", max_esl_cases=2)

    pairs = []
    for lc in (lc1, lc2):
        p = (
            DesignProblem.from_box(nx=10, ny=4, nz=4, Lx=400.0, Ly=80.0, Lz=80.0)
            .set_manufacturing(symmetry="1-pln-y")
            .add_loadcase(lc)
        )
        r = p.solve(vol_frac=0.45, n_iter=20, optimizer="nlopt_ccsaq")
        pairs.append((lc.timeseries, r.rho_3d))

    bank = WarmStartBank.from_solved_cases(pairs)
    seed = bank.predict_seed_for_timeseries(lc_q.timeseries, temperature=0.25)
    assert seed.shape == (10, 4, 4)
    assert np.all(np.isfinite(seed))
    assert float(np.min(seed)) >= 1e-3 and float(np.max(seed)) <= 1.0

    # Test feasibility adjustment with an intentionally inflated warm-start seed (volume > target)
    inflated_seed = np.clip(seed + 0.25, 1e-3, 1.0)
    p_q = (
        DesignProblem.from_box(nx=10, ny=4, nz=4, Lx=400.0, Ly=80.0, Lz=80.0)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(lc_q)
    )
    res_q = p_q.solve(
        vol_frac=0.45, n_iter=8, outer_esl_iters=1, optimizer="nlopt_ccsaq", warm_start_rho=inflated_seed
    )
    assert np.all(np.isfinite(res_q.rho_3d))
    assert res_q.compliance_history[-1] <= res_q.compliance_history[0]
    assert res_q.connectivity.hubs_connected is True
    assert res_q.metadata["constraints"]["vol_frac_actual_pre_clean"] <= 0.47


def test_compute_modal_frf_analytical_sdof_exact() -> None:
    """Verify compute_modal_frf matches exact closed-form 1-DoF harmonic transfer function (< 1e-12)."""
    m_kg = 2.5
    w0 = 2.0 * np.pi * 80.0
    zeta = 0.04
    f0 = 12.5
    phi = np.array([[1.0 / np.sqrt(m_kg)]], dtype=np.float64)  # phi^T M phi = 1
    omegas = np.array([w0], dtype=np.float64)
    f_amp = np.array([f0], dtype=np.float64)
    freqs_hz = np.array([10.0, 50.0, 80.0, 120.0, 200.0], dtype=np.float64)

    u_num, c_num = compute_modal_frf(omegas, phi, f_amp, freqs_hz, zeta=zeta)
    w_exc = 2.0 * np.pi * freqs_hz
    u_exact = np.abs(f0 / (m_kg * (w0**2 - w_exc**2 + 2j * zeta * w0 * w_exc)))
    c_exact = f0 * u_exact

    rel_u = float(np.max(np.abs(u_num - u_exact) / u_exact))
    rel_c = float(np.max(np.abs(c_num - c_exact) / c_exact))
    assert rel_u < 1e-12
    assert rel_c < 1e-12


def test_manufacturing_suite_geometric_invariants() -> None:
    """Verify geometric invariants on interior design domain for symmetry, draw, extrusion, and AM overhang."""
    def _solve_case(sym: str, proc: str) -> np.ndarray:
        p = (
            DesignProblem.from_box(nx=8, ny=4, nz=4, Lx=240.0, Ly=80.0, Lz=80.0)
            .set_manufacturing(symmetry=sym, process_constraint=proc)
            .add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -1000.0)))
        )
        r = p.solve(vol_frac=0.40, n_iter=6, optimizer="oc")
        return r.rho_3d[1:-1, :, :]

    rho_sym = _solve_case("1-pln-y", "none")
    assert float(np.max(np.abs(rho_sym - rho_sym[:, ::-1, :]))) < 1e-12

    rho_draw = _solve_case("none", "single_draw")
    assert int(np.sum(np.diff(rho_draw, axis=2) > 1e-6)) == 0

    rho_extr = _solve_case("none", "extrusion")
    assert float(np.max(np.ptp(rho_extr, axis=1))) < 1e-12

    rho_am = _solve_case("none", "am_overhang")
    solid = rho_am >= 0.45
    nx, ny, nz = solid.shape
    unsupported = 0
    for k in range(1, nz):
        prev = np.pad(solid[:, :, k - 1], 1, mode="constant", constant_values=False)
        supported = np.zeros((nx, ny), dtype=bool)
        for di in range(3):
            for dj in range(3):
                supported |= prev[di : di + nx, dj : dj + ny]
        unsupported += int(np.sum(solid[:, :, k] & (~supported)))
    assert unsupported == 0


@pytest.mark.kratos
def test_lbracket_and_modal_kratos_parity() -> None:
    """Verify M03 L-bracket static parity and 10x4x4 lumped modal frequency parity (< 1e-10) in Kratos 10.4.4."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    # 1. M03 L-Bracket static displacement parity with void cutout & top-face fixed nodes
    _, prob_l = build_problem_from_preset("M03")
    rho_l = np.full((prob_l.mesh.nx, prob_l.mesh.ny, prob_l.mesh.nz), 0.7, dtype=np.float64)
    rho_l[prob_l.void_mask] = 1e-3
    f_rbe = distribute_6dof_rbe_load(
        prob_l.mesh.coords,
        prob_l.load_nodes,
        np.array([0.0, 0.0, -800.0], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    f_glob = np.zeros(prob_l.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob_l.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]

    fixed_dofs = np.concatenate([3 * prob_l.fixed_nodes + d for d in range(3)])
    free_mask = np.ones(prob_l.mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    K_ff = prob_l.mesh.assemble_K(rho_l, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    u_fem = np.zeros(prob_l.mesh.n_dof, dtype=np.float64)
    u_fem[free_dofs] = splu(K_ff).solve(f_glob[free_dofs])

    kr_stat = run_kratos_static_verification(
        prob_l.mesh, rho_l, f_glob, fixed_nodes=prob_l.fixed_nodes
    )
    u_rel_err = float(np.linalg.norm(kr_stat.u_glob - u_fem) / max(float(np.linalg.norm(u_fem)), 1e-18))
    assert u_rel_err < 1e-10, f"L-Bracket Kratos static parity err={u_rel_err:.3e}"

    # 2. 10x4x4 lumped modal parity
    prob_b = DesignProblem.from_box(nx=10, ny=4, nz=4, Lx=400.0, Ly=80.0, Lz=80.0)
    rho_b = np.full((10, 4, 4), 0.65, dtype=np.float64)
    fix_b = np.concatenate([3 * prob_b.fixed_nodes + d for d in range(3)])
    fm_b = np.ones(prob_b.mesh.n_dof, dtype=bool)
    fm_b[fix_b] = False
    free_b = np.flatnonzero(fm_b)
    w_py, _, _ = compute_structural_eigenmodes(prob_b.mesh, rho_b, free_b, n_modes=3)
    f_py = w_py / (2.0 * np.pi)
    kr_mod = run_kratos_eigenvalue_verification(
        prob_b.mesh, rho_b, n_modes=3, lumped_mass=True, fixed_nodes=prob_b.fixed_nodes
    )
    f_kr = np.asarray(kr_mod.frequencies_hz, dtype=np.float64)
    f_rel_err = float(np.max(np.abs(f_kr - f_py) / np.maximum(f_py, 1e-12)))
    assert f_rel_err < 1e-10, f"10x4x4 Kratos lumped modal parity err={f_rel_err:.3e}"


def test_oc_projected_volume_conservation_and_connectivity() -> None:
    """Verify projected OC preserves Heaviside-projected physical volume and achieves connected binary design."""
    prob = (
        DesignProblem.from_box(
            nx=16,
            ny=4,
            nz=6,
            Lx=400.0,
            Ly=80.0,
            Lz=120.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -1000.0)))
    )
    res = prob.solve(vol_frac=0.40, n_iter=30, optimizer="oc")
    assert abs(float(np.mean(res.rho_3d)) - 0.40) < 0.02
    assert res.connectivity.hubs_connected_26 is True
    assert res.connectivity.n_floating_voxels_removed == 0
    assert float(res.metadata["grayness_mnd_pct"]) < 25.0


def test_default_filter_radius_anisotropic_cap() -> None:
    """Verify default filter radius uses geometric-mean cell size capped at 38% of shortest dimension."""
    from wht_hto import RegularizationConfig
    from wht_hto.api import _default_filter_radius_mm
    from wht_hto.geometry.mesh_model import StructuredHexMesh3D

    mesh = StructuredHexMesh3D(nx=10, ny=4, nz=4, Lx=400.0, Ly=80.0, Lz=80.0)
    reg = RegularizationConfig()
    r_auto = _default_filter_radius_mm(mesh, reg, mindim_voxels=1)
    assert r_auto <= 0.38 * 80.0 + 1e-12
    assert r_auto < 40.0

    reg_explicit = RegularizationConfig(filter_radius_mm=18.5)
    assert _default_filter_radius_mm(mesh, reg_explicit, mindim_voxels=1) == 18.5


def test_connectivity_report_26_vs_6_diagnostic() -> None:
    """Verify 26-connected diagnostic distinguishes diagonal corner-touches from true floating islands."""
    from wht_hto.verification.connectivity_gate import check_and_clean_connectivity

    # 1. Diagonal corner-touch bridge: 6-connected False, 26-connected True
    rho_diag = np.full((5, 3, 3), 1e-3, dtype=np.float64)
    rho_diag[0, :, :] = 1.0
    rho_diag[1, 1, 1] = 1.0
    rho_diag[2, 2, 2] = 1.0  # corner-adjacent to (1,1,1)
    rho_diag[3, 2, 2] = 1.0
    rho_diag[4, :, :] = 1.0
    hub_a = np.zeros_like(rho_diag, dtype=bool)
    hub_a[0, :, :] = True
    hub_b = np.zeros_like(rho_diag, dtype=bool)
    hub_b[4, :, :] = True
    rep_diag = check_and_clean_connectivity(rho_diag, solid_threshold=0.45, hub_a_mask=hub_a, hub_b_mask=hub_b)
    assert rep_diag.hubs_connected is False
    assert rep_diag.hubs_connected_26 is True
    assert rep_diag.n_floating_voxels_removed == 0

    # 2. Genuine gap: both 6- and 26-connected False and isolated island removed
    rho_gap = rho_diag.copy()
    rho_gap[2, :, :] = 1e-3
    rep_gap = check_and_clean_connectivity(rho_gap, solid_threshold=0.45, hub_a_mask=hub_a, hub_b_mask=hub_b)
    assert rep_gap.hubs_connected is False
    assert rep_gap.hubs_connected_26 is False
    assert rep_gap.n_floating_voxels_removed > 0


def test_design_problem_component_wise_roller_bc_and_fd_gradients() -> None:
    """Verify component-wise roller BC (fixed_dofs) solves Half-MBB and matches Central FD (< 1e-5)."""
    from wht_hto.geometry.mesh_model import StructuredHexMesh3D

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
    chk = prob.check_gradients(vol_frac=0.40, beta=2.0, n_samples=4, eps=1e-5)
    assert chk["passed"] and chk["max_rel_err"] < 1e-5

    res = prob.solve(vol_frac=0.40, n_iter=18, beta_max=6.0, optimizer="oc")
    assert np.all(np.isfinite(res.rho_3d))
    assert abs(res.actual_vol_frac - 0.40) < 0.02
    assert res.compliance_history[-1] < res.compliance_history[0]


@pytest.mark.kratos
def test_kratos_static_roller_bc_parity() -> None:
    """Verify Kratos 10.4.4 static verification honors component-wise fixed_dofs (< 1e-11)."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    from wht_hto.geometry.mesh_model import StructuredHexMesh3D

    mesh = StructuredHexMesh3D(nx=8, ny=4, nz=4, Lx=160.0, Ly=80.0, Lz=80.0)
    coords = mesh.coords
    sym_x = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    rol_z = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_l = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_r = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    fixed_dofs = np.unique(np.concatenate([3 * sym_x + 0, 3 * rol_z + 2, 3 * y_l + 1, 3 * y_r + 1]))
    load_nodes = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[-1]))
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    f_glob[3 * load_nodes + 2] = -1000.0 / len(load_nodes)
    rho = np.full((8, 4, 4), 0.65, dtype=np.float64)

    free_dofs = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
    K_ff = mesh.assemble_K(rho, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    u_py = np.zeros(mesh.n_dof, dtype=np.float64)
    u_py[free_dofs] = splu(K_ff).solve(f_glob[free_dofs])

    kr = run_kratos_static_verification(mesh, rho, f_glob, fixed_dofs=fixed_dofs)
    u_rel_err = float(np.linalg.norm(kr.u_glob - u_py) / max(float(np.linalg.norm(u_py)), 1e-18))
    assert u_rel_err < 1e-11, f"Roller BC Kratos static parity err={u_rel_err:.3e}"
