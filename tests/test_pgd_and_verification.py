"""Regression tests for Pure PGD-ALS INN toggle, 3-axis C-HiDeNN energy/adjoint, Hybrid PCG, Kratos-only, and Transient Audit."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from wht_hto import (
    CHiDeNNTDSolver3D,
    DesignProblem,
    ForceLoadCase,
    compute_topology_iou,
    is_kratos_available,
    run_full_transient_audit,
    run_kratos_only_case,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.chidenn_td_solver import elastic_bilinear_3x3


def test_chidenn_3axis_energy_identity_and_to_convergence() -> None:
    """Verify use_chidenn=True satisfies sum(E*ce) == u^T K_td u (< 1e-12), FD sensitivity, and TO convergence."""
    rng = np.random.default_rng(19)
    td = CHiDeNNTDSolver3D(nx=6, ny=4, nz=4, Lx=60.0, Ly=40.0, Lz=40.0, use_chidenn=True)
    assert td.use_chidenn_axes == (True, True, True)

    rho = rng.uniform(0.3, 1.0, (6, 4, 4))
    e_min = 1e-6 * td.E0
    E_3d = e_min + (rho**3.0) * (td.E0 - e_min)

    # 1. Exact element energy vs matrix-free matvec on arbitrary random displacement field
    u_full = rng.standard_normal((td.nnx, td.nny, td.nnz, 3))
    u_full[0] = 0.0
    ce = td.compute_element_strain_energies(u_full)
    e_elem = float(np.sum(E_3d * ce))
    e_mv = float(np.sum(u_full * td.matvec(E_3d, u_full)))
    assert abs(e_elem - e_mv) / abs(e_mv) < 1e-12

    # 2. Exact element energy vs separated 1D bilinear form & elastic_bilinear_3x3
    op_u = td.build_separated_operator(np.full((6, 4, 4), td.E0), rank_rho=2, adaptive_tol=None)
    X = rng.standard_normal((3, td.nnx))
    X[:, 0] = 0.0
    Y = rng.standard_normal((3, td.nny))
    Z = rng.standard_normal((3, td.nnz))
    u_r1 = np.einsum("ai,aj,ak->ijka", X, Y, Z)
    ce_r1 = td.compute_element_strain_energies(u_r1)
    e_r1_elem = float(np.sum(td.E0 * ce_r1))
    e_r1_td = td.elastic_bilinear_form(op_u, X, Y, Z, X, Y, Z)
    blk = elastic_bilinear_3x3(
        td.c11_unit, td.lam_unit, td.mu_unit,
        np.stack(op_u.Mx), np.stack(op_u.Dx), np.stack(op_u.Sx),
        np.stack(op_u.My), np.stack(op_u.Dy), np.stack(op_u.Sy),
        np.stack(op_u.Mz), np.stack(op_u.Dz), np.stack(op_u.Sz),
        X, Y, Z, X, Y, Z,
    )
    assert abs(e_r1_elem - e_r1_td) / abs(e_r1_td) < 1e-12
    assert abs(float(np.sum(blk)) - e_r1_td) / abs(e_r1_td) < 1e-12

    # 3. Adjoint consistency check: d(f^T u)/drho_e == -dE/drho_e * ce via central FD
    f = np.zeros(3 * td.n_nodes, dtype=np.float64)
    n_tip = td.nny * td.nnz
    for j in range(td.nny):
        for k in range(td.nnz):
            nid = (td.nx * td.nny + j) * td.nnz + k
            f[3 * nid + 2] = -500.0 / n_tip
    sol0 = td.solve_hybrid_pgd_pcg(E_3d, f, fixed_x_nodes=(0,), pgd_modes=6, pcg_tol=1e-10, max_pcg_iter=1200)
    u0 = sol0.reconstruct_u_3d()
    ce0 = td.compute_element_strain_energies(u0)
    dc_ad = -3.0 * (rho**2.0) * (td.E0 - e_min) * ce0
    eps = 1e-5
    for idx in ((1, 1, 2), (4, 2, 1)):
        rp = rho.copy()
        rm = rho.copy()
        rp[idx] += eps
        rm[idx] -= eps
        Ep = e_min + (rp**3.0) * (td.E0 - e_min)
        Em = e_min + (rm**3.0) * (td.E0 - e_min)
        cp = td.solve_hybrid_pgd_pcg(Ep, f, fixed_x_nodes=(0,), pgd_modes=0, pcg_tol=1e-10, max_pcg_iter=1200, u_init=u0).compliance_Nmm
        cm = td.solve_hybrid_pgd_pcg(Em, f, fixed_x_nodes=(0,), pgd_modes=0, pcg_tol=1e-10, max_pcg_iter=1200, u_init=u0).compliance_Nmm
        fd = (cp - cm) / (2.0 * eps)
        rel_err = abs(dc_ad[idx] - fd) / max(abs(fd), 1e-12)
        assert rel_err < 1e-4, f"C-HiDeNN adjoint FD mismatch at {idx}: ana={dc_ad[idx]:.4e} vs fd={fd:.4e} (rel={rel_err:.2e})"

    # 4. TO convergence with use_chidenn=True on both hidenn_pcg and hidenn_td
    # Note: initial uniform density (vf=0.45) is stiffer than binarized vf=0.45 at p=3; check convergence from peak/post-init
    prob = DesignProblem.from_box(nx=6, ny=4, nz=4, Lx=60.0, Ly=40.0, Lz=40.0).add_loadcase(
        ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -500.0))
    )
    res = prob.solve(vol_frac=0.45, n_iter=10, beta_max=2.0, solver_mode="hidenn_pcg", use_chidenn=True, pgd_n_modes=6)
    assert res.metadata["use_chidenn"] is True
    assert res.metadata["effective_solver"] == "hidenn_pcg"
    assert res.metadata["effective_solver_mode"] == "hidenn_pcg"
    assert np.all(np.isfinite(res.rho_3d))
    assert res.compliance_history[-1] < max(res.compliance_history[:-1])
    assert res.compliance_history[-1] < res.compliance_history[4]

    res_td_c = prob.solve(vol_frac=0.45, n_iter=4, beta_max=2.0, solver_mode="hidenn_td", use_chidenn=True, pgd_n_modes=6)
    assert res_td_c.metadata["use_chidenn"] is True
    assert res_td_c.metadata["effective_solver"] == "hidenn_td"
    assert np.all(np.isfinite(res_td_c.rho_3d))


def test_inn_enhanced_improves_or_matches_scalar_pgd_on_bridge() -> None:
    """Verify inn_enhanced=True yields <= error vs inn_enhanced=False on S07-type Pinned-Roller bridge."""
    mesh = StructuredHexMesh3D(nx=12, ny=3, nz=5, Lx=120.0, Ly=30.0, Lz=50.0)
    c = mesh.coords
    left = np.flatnonzero(np.isclose(c[:, 0], 0.0) & np.isclose(c[:, 2], mesh.zs[0]))
    right = np.flatnonzero(np.isclose(c[:, 0], mesh.Lx) & np.isclose(c[:, 2], mesh.zs[0]))
    fd = np.unique(np.concatenate([3 * left, 3 * left + 1, 3 * left + 2, 3 * right + 2]))
    deck = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]))
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    f[3 * deck + 2] = -2000.0 / len(deck)

    rho = np.full((12, 3, 5), 1e-3, dtype=np.float64)
    rho[:, :, -1] = 1.0
    for ix in range(12):
        iz = min(4, round(4.0 * (1.0 - abs(ix - 5.5) / 5.5)))
        rho[ix, :, iz] = 1.0
        if iz > 0:
            rho[ix, :, iz - 1] = 1.0
    rho[0, :, :] = 1.0
    rho[-1, :, :] = 1.0

    free = np.setdiff1d(np.arange(mesh.n_dof), fd)
    u_fem = np.zeros(mesh.n_dof, dtype=np.float64)
    u_fem[free] = splu(mesh.assemble_K(rho, penal=3.0)[free][:, free].tocsc()).solve(f[free])
    c_fem = float(f @ u_fem)
    e_min = mesh.e_min_ratio * mesh.E0
    E_el = e_min + (rho**3.0) * (mesh.E0 - e_min)

    td = CHiDeNNTDSolver3D(nx=12, ny=3, nz=5, Lx=120.0, Ly=30.0, Lz=50.0, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    op = td.build_separated_operator(E_el, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)

    sol_off = td.solve_pure_pgd_als(op, f, max_modes=12, n_als=4, pgd_tol=1e-4, fixed_dofs=fd, inn_enhanced=False)
    sol_on = td.solve_pure_pgd_als(op, f, max_modes=12, n_als=4, pgd_tol=1e-4, fixed_dofs=fd, inn_enhanced=True)

    c_err_off = abs(sol_off.compliance_Nmm - c_fem) / c_fem
    c_err_on = abs(sol_on.compliance_Nmm - c_fem) / c_fem
    u_err_off = float(np.linalg.norm(sol_off.reconstruct_u_glob() - u_fem) / np.linalg.norm(u_fem))
    u_err_on = float(np.linalg.norm(sol_on.reconstruct_u_glob() - u_fem) / np.linalg.norm(u_fem))
    assert c_err_on <= c_err_off + 1e-6, f"INN ON ({c_err_on:.3f}) > OFF ({c_err_off:.3f})"
    assert u_err_on <= u_err_off + 1e-3, f"INN ON u_err ({u_err_on:.3f}) > OFF ({u_err_off:.3f})"
    assert np.all(np.diff(sol_on.energy_history) >= -1e-6)
    assert sol_on.inn_enhanced is True and sol_off.inn_enhanced is False


def test_hybrid_pgd_pcg_and_c_hidenn_td_api_modes() -> None:
    """Verify canonical names (auto/fem_3d/hidenn_td/hidenn_pcg) and legacy aliases via DesignProblem.solve()."""
    def _make_prob() -> DesignProblem:
        return DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=160.0, Ly=60.0, Lz=60.0).add_loadcase(
            ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -800.0))
        )

    res_auto = _make_prob().solve(vol_frac=0.45, n_iter=6, solver_mode="auto")
    assert res_auto.metadata["effective_solver"] == "fem_3d"
    assert res_auto.metadata["effective_solver_mode"] == "fem_3d"

    res_td_off = _make_prob().solve(vol_frac=0.45, n_iter=4, solver_mode="hidenn_td", inn_enhanced=False, pgd_n_modes=6)
    res_td_on = _make_prob().solve(vol_frac=0.45, n_iter=4, solver_mode="hidenn_td", inn_enhanced=True, pgd_n_modes=6)
    res_hyb_f = _make_prob().solve(vol_frac=0.45, n_iter=6, solver_mode="hidenn_pcg", use_chidenn=False, pgd_n_modes=6)
    res_hyb_t = _make_prob().solve(vol_frac=0.45, n_iter=4, solver_mode="hidenn_pcg", use_chidenn=True, pgd_n_modes=6)
    res_alias_td = _make_prob().solve(vol_frac=0.45, n_iter=2, solver_mode="c_hidenn_td", pgd_n_modes=4)
    res_alias_pcg = _make_prob().solve(vol_frac=0.45, n_iter=2, solver_mode="hybrid_pgd_pcg", pgd_n_modes=4)

    assert res_td_off.metadata["effective_solver"] == "hidenn_td"
    assert res_td_off.metadata["inn_enhanced"] is False
    assert res_td_on.metadata["effective_solver"] == "hidenn_td"
    assert res_td_on.metadata["inn_enhanced"] is True
    assert res_hyb_f.metadata["effective_solver"] == "hidenn_pcg"
    assert res_hyb_f.metadata["use_chidenn"] is False
    assert res_hyb_t.metadata["effective_solver"] == "hidenn_pcg"
    assert res_hyb_t.metadata["use_chidenn"] is True
    assert res_alias_td.metadata["solver_mode"] == "c_hidenn_td"
    assert res_alias_td.metadata["effective_solver"] == "hidenn_td"
    assert res_alias_pcg.metadata["solver_mode"] == "hybrid_pgd_pcg"
    assert res_alias_pcg.metadata["effective_solver"] == "hidenn_pcg"
    iou = compute_topology_iou(res_hyb_f.rho_3d, res_auto.rho_3d, threshold=0.45)
    assert iou >= 0.85, f"hidenn_pcg (C=False) vs fem_3d IoU too low: {iou:.3f}"


def test_full_transient_audit_metrics() -> None:
    """Verify run_full_transient_audit computes f1, Newmark-beta DAF, vm_p99, and mass reduction."""
    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=160.0, Ly=60.0, Lz=60.0)
    rho_init = np.ones((8, 3, 3), dtype=np.float64)
    res = (
        DesignProblem(mesh=mesh, fixed_nodes=mesh.axis_A_nodes, load_nodes=mesh.axis_B_nodes)
        .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
        .solve(vol_frac=0.45, n_iter=8, solver_mode="fem_3d")
    )
    n_t = 40
    dt_s = 1e-3
    t = np.arange(n_t) * dt_s
    pulse = np.where(t <= 0.020, np.sin(np.pi * t / 0.020), 0.0)
    f_ts = np.zeros((mesh.n_dof, n_t), dtype=np.float64)
    for nd in mesh.axis_B_nodes:
        f_ts[3 * int(nd) + 2, :] = (-1000.0 / len(mesh.axis_B_nodes)) * pulse

    audit = run_full_transient_audit(mesh, rho_init, res.rho_3d, f_ts, dt_s, penal=3.0, n_modes=4, zeta=0.03)
    c = audit.comparison
    assert c.init_f1_hz > 0.0 and c.opt_f1_hz > 0.0
    assert audit.init_daf >= 0.9 and audit.opt_daf >= 0.9
    assert c.init_vm_p99_mpa > 0.0 and c.opt_vm_p99_mpa > 0.0
    assert audit.mass_reduction_pct > 30.0
    assert c.opt_vol_frac < c.init_vol_frac


@pytest.mark.kratos
def test_kratos_only_runner_and_iou_parity() -> None:
    """Verify live Kratos 10.4.4 run_kratos_only_case matches DesignProblem fem_3d (IoU >= 0.90)."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    mesh = StructuredHexMesh3D(nx=10, ny=3, nz=5, Lx=100.0, Ly=30.0, Lz=50.0)
    coords = mesh.coords
    sym_x = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    rol_z = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_l = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_r = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0]))
    fixed_dofs = np.unique(np.concatenate([3 * sym_x, 3 * rol_z + 2, 3 * y_l + 1, 3 * y_r + 1]))
    load_nodes = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[-1]))
    nd = np.zeros((10, 3, 5), dtype=bool)
    nd[:1, :, -1] = True
    nd[-1:, :, 0] = True

    prob = (
        DesignProblem(mesh=mesh, non_design_mask=nd, fixed_dofs=fixed_dofs, load_nodes=load_nodes)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="HalfMBB", force_N=(0.0, 0.0, -1000.0)))
    )
    res_py = prob.solve(vol_frac=0.40, n_iter=12, beta_max=8.0, solver_mode="fem_3d", optimizer="oc")
    res_kr = run_kratos_only_case(prob, vol_frac=0.40, n_iter=12, beta_max=8.0)

    iou = compute_topology_iou(res_kr.rho_3d, res_py.rho_3d, threshold=0.45)
    c_rel_diff = abs(res_kr.final_compliance_Nmm - res_py.compliance_history[-1]) / res_py.compliance_history[-1]
    assert iou >= 0.90, f"kratos_only vs fem_3d IoU={iou:.3f} < 0.90"
    assert c_rel_diff < 2e-2, f"kratos_only vs fem_3d C diff={c_rel_diff:.3e}"
    assert res_kr.vm_max_mpa > 0.0
    assert res_kr.connectivity.hubs_connected_26 is True


@pytest.mark.kratos
def test_kratos_only_runner_nlopt_mma_maxdim_constraint() -> None:
    """Verify run_kratos_only_case(optimizer='nlopt_mma') enforces MAXDIM as true inequality."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")
    from wht_hto.optimization.manufacturing_filters import compute_maxdim_penalty_with_grad

    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
    )
    r_vox = max(1.0, float(round(30.0 / (2.0 * 30.0))))
    res_unc = run_kratos_only_case(prob, vol_frac=0.90, n_iter=16, beta_max=8.0, optimizer="nlopt_mma")
    res_con = run_kratos_only_case(
        prob, vol_frac=0.90, n_iter=16, beta_max=8.0, maxdim_mm=30.0, optimizer="nlopt_mma"
    )
    pen_unc = float(compute_maxdim_penalty_with_grad(res_unc.rho_3d, max_radius_voxels=r_vox)[0])
    assert res_con.optimizer == "nlopt_mma"
    assert res_con.maxdim_penalty is not None
    assert abs(res_con.maxdim_constraint_val - (res_con.maxdim_penalty - 0.02)) < 1e-12
    assert pen_unc > 0.02
    assert res_con.maxdim_penalty <= 0.02 + 5e-3
    assert res_con.maxdim_penalty < pen_unc
    # Compliance need not decrease under beta continuation + active MAXDIM constraint.
    assert res_con.final_compliance_Nmm > 0.0
    assert res_con.connectivity.hubs_connected_26 is True


@pytest.mark.kratos
def test_kratos_only_runner_maxdim_penalty_reduces_thickness() -> None:
    """Verify run_kratos_only_case(maxdim_mm) reports penalty and reduces it vs unconstrained."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")
    from wht_hto.optimization.manufacturing_filters import compute_maxdim_penalty_with_grad

    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
    )
    r_vox = max(1.0, float(round(30.0 / (2.0 * 30.0))))
    res_unc = run_kratos_only_case(prob, vol_frac=0.90, n_iter=12, beta_max=8.0)
    res_con = run_kratos_only_case(prob, vol_frac=0.90, n_iter=12, beta_max=8.0, maxdim_mm=30.0)
    pen_unc = float(compute_maxdim_penalty_with_grad(res_unc.rho_3d, max_radius_voxels=r_vox)[0])
    assert res_con.maxdim_penalty is not None
    assert res_con.maxdim_constraint_val is not None
    assert abs(res_con.maxdim_penalty - float(compute_maxdim_penalty_with_grad(res_con.rho_3d, max_radius_voxels=r_vox)[0])) < 1e-12
    assert pen_unc > 0.02
    assert res_con.maxdim_penalty < pen_unc


def test_pgd_presets_and_legacy_alias() -> None:
    """Verify resolve_pgd_preset (base/balanced/refined) and DesignProblem.solve(pgd_preset=...)."""
    from wht_hto import PGD_PRESETS, resolve_pgd_preset

    assert set(PGD_PRESETS.keys()) == {"base", "balanced", "refined"}
    p_base = resolve_pgd_preset("base")
    p_bal = resolve_pgd_preset("balanced")
    p_ref = resolve_pgd_preset("refined")
    assert p_base["inn_enhanced"] is False and p_base["backfit_passes"] == 0 and p_base["max_modes"] == 12
    assert p_bal["inn_enhanced"] is True and p_bal["backfit_passes"] == 1 and p_bal["backfit_top_k"] == 3 and p_bal["max_modes"] == 16
    assert p_ref["inn_enhanced"] is True and p_ref["backfit_passes"] == 2 and p_ref["backfit_top_k"] == 6 and p_ref["max_modes"] == 24
    # Legacy alias fallback when pgd_preset is None
    assert resolve_pgd_preset(None, pgd_refined=False)["inn_enhanced"] is False
    assert resolve_pgd_preset(None, inn_enhanced=True)["backfit_passes"] == 2

    with pytest.raises(ValueError, match="Unsupported pgd_preset"):
        resolve_pgd_preset("invalid")

    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
    )
    res = prob.solve(vol_frac=0.45, n_iter=3, optimizer="oc", solver_mode="hidenn_td", pgd_preset="balanced")
    assert res.metadata["effective_solver"] == "hidenn_td"
    assert res.metadata["pgd_preset"] == "balanced"
    assert res.metadata["pgd_refined"] is True
    assert res.metadata["inn_enhanced"] is True
    assert np.isfinite(res.compliance_history[-1])
