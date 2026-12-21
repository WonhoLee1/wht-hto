"""Kratos Multiphysics 10.4.4 OptimizationApplication runner & live Kratos-only SIMP TO."""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wht_hto.kratos_adapter.implicit_dynamic import _extract_elem_vm_3d, _solid_stress_stats
from wht_hto.kratos_adapter.mdpa_bridge import (
    assign_simp_element_properties,
    compute_simp_element_materials,
    export_structured_hex_to_mdpa,
    write_kratos_materials_json,
)
from wht_hto.optimization.manufacturing_filters import (
    apply_am_overhang_filter_3d,
    apply_extrusion_3d,
    apply_radial_draw_3d,
    apply_single_draw_3d,
    apply_split_draw_3d,
    apply_symmetry_3d,
)
from wht_hto.optimization.native_oc_mma import oc_update_projected_step, oc_update_step
from wht_hto.optimization.regularization import (
    HelmholtzFilter3D,
    RegularizationConfig,
    beta_continuation_value,
    compute_grayness_mnd,
    heaviside_project_with_deriv,
    volume_preserving_eta,
)
from wht_hto.verification.connectivity_gate import ConnectivityReport, check_and_clean_connectivity

if TYPE_CHECKING:
    from wht_hto.api import DesignProblem


@dataclass
class KratosOnlyOptimizationResult:
    """Result container for live Kratos 10.4.4-driven SIMP topology optimization."""

    rho_3d: np.ndarray
    cleaned_rho_3d: np.ndarray
    compliance_history: list[float]
    final_compliance_Nmm: float
    actual_vol_frac: float
    grayness_mnd_pct: float
    max_disp_mm: float
    elem_vm_3d: np.ndarray
    vm_max_mpa: float
    vm_p99_mpa: float
    connectivity: ConnectivityReport
    elapsed_s: float


def compute_topology_iou(rho_a: np.ndarray, rho_b: np.ndarray, threshold: float = 0.45) -> float:
    """Compute solid-voxel Intersection-over-Union (IoU in ``[0.0, 1.0]``) between two density fields.

    Args:
        rho_a: First 3D (or flat) density array.
        rho_b: Second density array with the same shape as ``rho_a``.
        threshold: Solid classification threshold (default ``0.45``).

    Returns:
        IoU ratio in ``[0.0, 1.0]``. Returns ``1.0`` if both masks are empty.
    """
    a = np.asarray(rho_a, dtype=np.float64) >= float(threshold)
    b = np.asarray(rho_b, dtype=np.float64) >= float(threshold)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in compute_topology_iou: {a.shape} vs {b.shape}.")
    union = int(np.sum(a | b))
    if union == 0:
        return 1.0
    return float(np.sum(a & b) / union)


def run_kratos_optimization(opt_params_path: str | Path) -> dict[str, Any]:
    """Execute Kratos 10.4.4 OptimizationApplication problem when installed on Windows/Linux."""
    import KratosMultiphysics as KM  # type: ignore
    from KratosMultiphysics.OptimizationApplication.optimization_analysis import (  # type: ignore
        OptimizationAnalysis,
    )

    with open(opt_params_path, "r", encoding="utf-8") as f:
        params = KM.Parameters(f.read())
    model = KM.Model()
    analysis = OptimizationAnalysis(model, params)
    analysis.Run()
    return {"status": "completed", "model_parts": list(model.GetModelPartNames())}


def run_kratos_only_case(
    problem: DesignProblem,
    *,
    vol_frac: float = 0.35,
    n_iter: int = 35,
    penal: float = 3.0,
    beta_max: float = 8.0,
    beta_init: float | None = None,
    init_rho_3d: np.ndarray | None = None,
    filter_radius_mm: float | None = None,
    solid_threshold: float = 0.45,
) -> KratosOnlyOptimizationResult:
    """Run SIMP topology optimization where every FEA solve executes live inside Kratos 10.4.4.

    Reuses a single initialized ``StructuralMechanicsAnalysis`` instance across all iterations,
    updating per-element ``YOUNG_MODULUS`` properties in-place, solving with Kratos's C++
    ``sparse_lu`` solver, extracting nodal displacements for compliance sensitivity, and
    finishing with Kratos Gauss-point ``VON_MISES_STRESS`` extraction.

    Args:
        problem: Configured ``DesignProblem`` with static loadcase(s) and BCs.
        vol_frac: Target solid volume fraction over non-void domain.
        n_iter: Number of SIMP optimization iterations.
        penal: SIMP penalization exponent.
        beta_max: Maximum Heaviside continuation sharpness.
        filter_radius_mm: Optional explicit Helmholtz filter radius override (mm).
        solid_threshold: Threshold for connectivity and solid stress statistics.

    Returns:
        ``KratosOnlyOptimizationResult`` containing density field, compliance history,
        Kratos von Mises stress field, connectivity report, and runtime.
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    from wht_hto.api import _default_filter_radius_mm

    t0 = time.perf_counter()
    mesh = problem.mesh
    sym = problem.symmetry
    proc = problem.process_constraint
    reg_dict = problem.regularization.to_dict()
    reg_dict["beta_max"] = float(beta_max)
    if beta_init is not None:
        reg_dict["beta_init"] = float(beta_init)
    if filter_radius_mm is not None:
        reg_dict["filter_radius_mm"] = float(filter_radius_mm)
    reg = RegularizationConfig(**reg_dict)

    solver_cases, _, _, _, _, _ = problem._compile_solver_cases(vol_frac)
    if any(c["kind"] != "force" for c in solver_cases):
        raise ValueError("run_kratos_only_case currently supports static ForceLoadCase problems only.")
    total_w = sum(float(c["weight"]) for c in solver_cases)
    fixed_dofs = problem._resolve_fixed_dofs()

    r_mm = _default_filter_radius_mm(mesh, reg, mindim_voxels=problem.mindim_voxels)
    helmholtz = HelmholtzFilter3D(
        nx=mesh.nx,
        ny=mesh.ny,
        nz=mesh.nz,
        dx=mesh.dx,
        dy=mesh.dy,
        dz=mesh.dz,
        radius_mm=r_mm,
    )
    nonvoid_mask = ~problem.void_mask
    design_mask = nonvoid_mask & (~problem.non_design_mask)
    n_nonvoid = max(int(np.sum(nonvoid_mask)), 1)
    dg_vol_phys = np.where(nonvoid_mask, 1.0 / n_nonvoid, 0.0).astype(np.float64)
    E_min = mesh.e_min_ratio * mesh.E0

    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    if init_rho_3d is not None:
        rho_seed = np.asarray(init_rho_3d, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
        rho = np.clip(rho_seed, 1e-3, 1.0)
    else:
        rho = np.full((mesh.nx, mesh.ny, mesh.nz), vol_frac, dtype=np.float64)
    rho[problem.non_design_mask] = 1.0
    rho[problem.void_mask] = 1e-3

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    total_steps = int(n_iter) * len(solver_cases) + len(solver_cases) + 4

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        mdpa_path = export_structured_hex_to_mdpa(
            mesh,
            tdp / "kratos_opt.mdpa",
            fixed_nodes=problem.fixed_nodes,
            include_point_load_conditions=True,
        )
        mat_path = write_kratos_materials_json(mesh, tdp / "StructuralMaterials.json")
        params_dict = {
            "problem_data": {
                "problem_name": "kratos_opt",
                "parallel_type": "OpenMP",
                "echo_level": 0,
                "start_time": 0.0,
                "end_time": float(total_steps),
            },
            "solver_settings": {
                "solver_type": "Static",
                "analysis_type": "linear",
                "model_part_name": "Structure",
                "domain_size": 3,
                "time_stepping": {"time_step": 1.0},
                "model_import_settings": {"input_type": "mdpa", "input_filename": str(mdpa_path.with_suffix(""))},
                "material_import_settings": {"materials_filename": str(mat_path)},
                "linear_solver_settings": {"solver_type": "LinearSolversApplication.sparse_lu"},
                "echo_level": 0,
            },
            "processes": {"constraints_process_list": []},
        }

        E_init, rho_m_init = compute_simp_element_materials(mesh, rho, penal=penal)

        class _LiveKratosAnalysis(StructuralMechanicsAnalysis):
            def ModifyInitialProperties(self) -> None:
                super().ModifyInitialProperties()
                assign_simp_element_properties(self.model.GetModelPart("Structure"), mesh, E_init, rho_m_init)

        model = KM.Model()
        analysis = _LiveKratosAnalysis(model, KM.Parameters(json.dumps(params_dict)))
        analysis.Initialize()
        mp = model.GetModelPart("Structure")

        # Apply component-wise Dirichlet/roller BCs directly on Kratos nodes
        comp_vars = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z)
        for dof in np.asarray(fixed_dofs, dtype=np.int64).ravel():
            node_id1 = int(dof // 3) + 1
            comp = int(dof % 3)
            mp.GetNode(node_id1).Fix(comp_vars[comp])

        elements_list = list(mp.Elements)
        nodes_list = [mp.GetNode(i + 1) for i in range(mesh.n_nodes)]
        pl_var = SMA.POINT_LOAD
        disp_var = KM.DISPLACEMENT

        def _set_point_loads(f_glob: np.ndarray) -> None:
            f_mat = f_glob.reshape(mesh.n_nodes, 3)
            for nid0, node in enumerate(nodes_list):
                node.SetSolutionStepValue(
                    pl_var, [float(f_mat[nid0, 0]), float(f_mat[nid0, 1]), float(f_mat[nid0, 2])]
                )

        def _solve_kratos_field(rho_phys_3d: np.ndarray) -> tuple[float, np.ndarray, float]:
            rf = rho_phys_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)
            for e_idx, elem in enumerate(elements_list):
                elem.Properties.SetValue(KM.YOUNG_MODULUS, float(E_el[e_idx]))

            obj_c = 0.0
            dc_tot = np.zeros(mesh.n_elems, dtype=np.float64)
            max_disp = 0.0
            for cspec in solver_cases:
                f_glob = np.asarray(cspec["f_base"], dtype=np.float64)
                _set_point_loads(f_glob)
                analysis.time = analysis._GetSolver().AdvanceInTime(analysis.time)
                analysis.InitializeSolutionStep()
                analysis._GetSolver().Predict()
                analysis._GetSolver().SolveSolutionStep()
                analysis.FinalizeSolutionStep()

                u = np.empty((mesh.n_nodes, 3), dtype=np.float64)
                for nid0, node in enumerate(nodes_list):
                    dv = node.GetSolutionStepValue(disp_var)
                    u[nid0, 0] = float(dv[0])
                    u[nid0, 1] = float(dv[1])
                    u[nid0, 2] = float(dv[2])
                u_flat = u.ravel()
                max_disp = max(max_disp, float(np.max(np.linalg.norm(u, axis=1))))
                ue = u_flat[edofs]
                ce = np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
                w = float(cspec["weight"]) / max(total_w, 1e-18)
                obj_c += w * float(np.sum(E_el * ce))
                dc_tot += w * (-dE_dr * ce)
            return obj_c, dc_tot.reshape(mesh.nx, mesh.ny, mesh.nz), max_disp

        def _filter_only(r_in: np.ndarray) -> np.ndarray:
            rt = helmholtz.forward(r_in) if reg.enable_helmholtz_filter else r_in.copy()
            if sym != "none":
                rt = apply_symmetry_3d(rt, mode=sym)
            if proc == "single_draw":
                rt = apply_single_draw_3d(rt, axis=2)
            elif proc == "split_draw":
                rt = apply_split_draw_3d(rt, axis=2)
            elif proc == "radial_draw":
                rt = apply_radial_draw_3d(rt, axis=0)
            elif proc == "extrusion":
                rt = apply_extrusion_3d(rt, axis=1)
            elif proc == "am_overhang":
                rt = apply_am_overhang_filter_3d(rt, build_axis=2)
            return rt

        comp_history: list[float] = []
        rho_phys = rho.copy()
        max_disp_mm = 0.0
        for it in range(max(1, int(n_iter))):
            beta = (
                beta_continuation_value(it, int(n_iter), reg.beta_init, reg.beta_max)
                if reg.enable_beta_continuation
                else reg.beta_init
            )
            rho_tilde = _filter_only(rho)
            if reg.enable_heaviside_projection:
                eta_eff = (
                    volume_preserving_eta(rho_tilde, beta=beta, design_mask=design_mask)
                    if reg.enable_volume_preserving_eta
                    else reg.eta_projection
                )
                rho_phys, drho_bar = heaviside_project_with_deriv(rho_tilde, beta=beta, eta=eta_eff)
                rho_phys = np.clip(rho_phys, 1e-3, 1.0)
                rho_phys[problem.non_design_mask] = 1.0
                rho_phys[problem.void_mask] = 1e-3
                drho_bar[problem.non_design_mask | problem.void_mask] = 0.0
            else:
                rho_phys = np.clip(rho_tilde, 1e-3, 1.0)
                rho_phys[problem.non_design_mask] = 1.0
                rho_phys[problem.void_mask] = 1e-3
                drho_bar = np.ones_like(rho_phys)
                eta_eff = reg.eta_projection

            obj_c, dc_phys, max_disp_mm = _solve_kratos_field(rho_phys)
            comp_history.append(float(obj_c))
            dc_tilde = dc_phys * drho_bar
            dc_3d = helmholtz.adjoint(dc_tilde) if reg.enable_helmholtz_filter else dc_tilde
            dc_3d[problem.void_mask] = 0.0

            if reg.enable_heaviside_projection and (not reg.enable_volume_preserving_eta):
                def _oc_proj(cand: np.ndarray, _b: float = beta, _e: float = eta_eff) -> np.ndarray:
                    rt_c = _filter_only(cand)
                    rp_c, _ = heaviside_project_with_deriv(rt_c, beta=_b, eta=_e)
                    rp_c = np.clip(rp_c, 1e-3, 1.0)
                    rp_c[problem.non_design_mask] = 1.0
                    rp_c[problem.void_mask] = 1e-3
                    return rp_c

                dv_t = dg_vol_phys * drho_bar
                if sym != "none":
                    dv_t = apply_symmetry_3d(dv_t, mode=sym)
                if proc == "extrusion":
                    dv_t = apply_extrusion_3d(dv_t, axis=1)
                dv_3d = helmholtz.adjoint(dv_t) if reg.enable_helmholtz_filter else dv_t
                rho = oc_update_projected_step(
                    rho,
                    dc_3d,
                    dv_3d,
                    vol_frac=vol_frac,
                    project_fn=_oc_proj,
                    non_design_mask=problem.non_design_mask,
                    void_mask=problem.void_mask,
                    move=0.18,
                )
                rho[problem.void_mask] = 1e-3
                if it == int(n_iter) - 1:
                    rho_phys = _oc_proj(rho)
            else:
                rho = oc_update_step(rho, dc_3d, vol_frac=vol_frac, non_design_mask=problem.non_design_mask, move=0.18)
                rho[problem.void_mask] = 1e-3

        # Final post-sync Kratos solve + Gauss-point von Mises stress extraction
        final_c, _, max_disp_mm = _solve_kratos_field(rho_phys)
        comp_history[-1] = float(final_c)
        elem_vm_3d = _extract_elem_vm_3d(mp, mesh, SMA)
        vm_max, vm_p99 = _solid_stress_stats(elem_vm_3d, rho_phys, solid_threshold)
        analysis.Finalize()

    hub_a = np.any(np.isin(mesh.conn, problem.fixed_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
    hub_b = np.any(np.isin(mesh.conn, problem.load_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
    conn_rep = check_and_clean_connectivity(
        rho_phys, solid_threshold=solid_threshold, hub_a_mask=hub_a, hub_b_mask=hub_b
    )
    mnd = float(compute_grayness_mnd(rho_phys, design_mask))
    actual_vf = float(np.mean(rho_phys[nonvoid_mask]))
    return KratosOnlyOptimizationResult(
        rho_3d=rho_phys,
        cleaned_rho_3d=conn_rep.cleaned_rho,
        compliance_history=comp_history,
        final_compliance_Nmm=float(final_c),
        actual_vol_frac=actual_vf,
        grayness_mnd_pct=round(mnd, 2),
        max_disp_mm=float(max_disp_mm),
        elem_vm_3d=elem_vm_3d,
        vm_max_mpa=float(vm_max),
        vm_p99_mpa=float(vm_p99),
        connectivity=conn_rep,
        elapsed_s=float(time.perf_counter() - t0),
    )


def run_kratos_polish_step(
    problem: DesignProblem,
    init_rho_3d: np.ndarray,
    *,
    vol_frac: float,
    n_polish_iter: int = 3,
    penal: float = 3.0,
    beta: float = 8.0,
    filter_radius_mm: float | None = None,
    solid_threshold: float = 0.45,
) -> KratosOnlyOptimizationResult:
    """Run a warm-started live Kratos 10.4.4 polish pass starting from ``init_rho_3d``.

    Typically invoked automatically when ``SurrogateGapReport.requires_kratos_polish``
    is ``True`` to eliminate discrepancy between surrogate solves and exact Kratos FEM.

    Args:
        problem: Configured ``DesignProblem`` with static loadcase(s) and BCs.
        init_rho_3d: Starting 3D density field `(nx, ny, nz)` from HiDeNN/PGD optimization.
        vol_frac: Target solid volume fraction over non-void domain.
        n_polish_iter: Number of Kratos-driven polish iterations (minimum ``1``).
        penal: SIMP penalization exponent.
        beta: Fixed Heaviside sharpness used during polish (`beta_init = beta_max = beta`).
        filter_radius_mm: Optional explicit Helmholtz filter radius override (mm).
        solid_threshold: Threshold for connectivity and solid stress statistics.

    Returns:
        ``KratosOnlyOptimizationResult`` after the Kratos polish pass.
    """
    return run_kratos_only_case(
        problem,
        vol_frac=vol_frac,
        n_iter=max(1, int(n_polish_iter)),
        penal=penal,
        beta_max=float(beta),
        beta_init=float(beta),
        init_rho_3d=init_rho_3d,
        filter_radius_mm=filter_radius_mm,
        solid_threshold=solid_threshold,
    )
