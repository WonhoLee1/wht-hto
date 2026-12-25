"""Kratos Multiphysics 10.4.4 OptimizationApplication runner & live Kratos-only SIMP TO."""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from wht_hto.kratos_adapter.implicit_dynamic import _extract_elem_vm_3d, _solid_stress_stats
from wht_hto.kratos_adapter.mdpa_bridge import (
    assign_simp_element_properties,
    compute_simp_element_materials,
    export_structured_hex_to_mdpa,
    write_kratos_materials_json,
)
from wht_hto.optimization.manufacturing_filters import (
    am_overhang_forward_and_vjp,
    apply_extrusion_3d,
    apply_extrusion_adjoint_3d,
    apply_symmetry_3d,
    apply_symmetry_adjoint_3d,
    compute_maxdim_penalty_with_grad,
    mindim_opening_forward_and_vjp,
    radial_draw_forward_and_vjp,
    single_draw_forward_and_vjp,
    split_draw_forward_and_vjp,
)
from wht_hto.optimization.native_oc_mma import oc_update_projected_step, oc_update_step
from wht_hto.optimization.regularization import (
    HelmholtzFilter3D,
    RegularizationConfig,
    beta_continuation_value,
    compute_grayness_mnd,
    heaviside_project_with_eta_deriv,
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
    maxdim_penalty: float | None = None
    maxdim_constraint_val: float | None = None
    optimizer: str = "oc"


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
    process_axis: int | None = None,
    draw_reverse: bool = False,
    split_index: int | None = None,
    cyclic_order: int = 4,
    cyclic_axis: int = 0,
    maxdim_mm: float | None = None,
    optimizer: Literal["oc", "nlopt_mma", "nlopt_ccsaq"] = "oc",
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
        process_axis: Manufacturing axis override (defaults mirror
            ``DesignProblem.solve``: radial_draw->0, extrusion->1, else 2).
        draw_reverse: Reverse single-draw direction.
        split_index: Split-draw parting-plane index (None -> center).
        cyclic_order/cyclic_axis: Cyclic symmetry sector count/axis.
        maxdim_mm: Optional MAXDIM upper member-size (mm). With ``optimizer="oc"``
            a Guest/Lazarov penalty (tolerance 0.02) is added to the OC sensitivity
            with a compliance-scaled adaptive weight; with ``nlopt_mma`` /
            ``nlopt_ccsaq`` it is passed as a true inequality constraint. The final
            penalty/constraint value is reported on the result. Frequency/stress
            response constraints remain ``api.py``-path only.
        optimizer: ``"oc"`` (default, legacy parity), ``"nlopt_mma"`` (LD_MMA) or
            ``"nlopt_ccsaq"`` (LD_CCSAQ). NLopt modes evaluate objective/gradient
            with live Kratos solves and enforce volume (+MAXDIM) as constraints,
            mirroring ``DesignProblem.solve`` beta-continuation staging.

    Note:
        The filter chain mirrors ``DesignProblem.solve`` (H->S->P->MINDIM).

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

    if maxdim_mm is not None and (not np.isfinite(maxdim_mm) or maxdim_mm <= 0.0):
        raise ValueError(f"maxdim_mm must be finite and > 0, got {maxdim_mm!r}.")
    if optimizer not in ("oc", "nlopt_mma", "nlopt_ccsaq"):
        raise ValueError(f"Unsupported optimizer={optimizer!r}; expected 'oc', 'nlopt_mma' or 'nlopt_ccsaq'.")

    solver_cases, _, _, _, _, _ = problem._compile_solver_cases(vol_frac)
    if any(c["kind"] != "force" for c in solver_cases):
        raise ValueError("run_kratos_only_case currently supports static ForceLoadCase problems only.")
    total_w = sum(float(c["weight"]) for c in solver_cases)
    fixed_dofs = problem._resolve_fixed_dofs()

    r_mm = _default_filter_radius_mm(mesh, reg, mindim_voxels=1)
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

    rho_min = 1e-3
    if init_rho_3d is not None:
        rho_seed = np.asarray(init_rho_3d, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
        rho = np.clip(rho_seed, rho_min, 1.0)
    else:
        phi_nd = float(np.sum(problem.non_design_mask & nonvoid_mask)) / float(n_nonvoid)
        des_init = float(np.clip((float(vol_frac) - phi_nd) / max(1.0 - phi_nd, 1e-12), rho_min, 1.0))
        rho = np.full((mesh.nx, mesh.ny, mesh.nz), des_init, dtype=np.float64)
    rho[problem.non_design_mask] = 1.0
    rho[problem.void_mask] = rho_min

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    _step_factor = 6 if optimizer in ("nlopt_mma", "nlopt_ccsaq") else 1
    total_steps = int(n_iter) * _step_factor * len(solver_cases) + len(solver_cases) + 4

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
            def ModifyAfterSolverInitialize(self) -> None:
                pass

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

        def _solve_kratos_field(rho_phys_3d: np.ndarray, *, return_vm: bool = False) -> tuple[Any, ...]:
            rf = rho_phys_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)
            for e_idx, elem in enumerate(elements_list):
                elem.Properties.SetValue(KM.YOUNG_MODULUS, float(E_el[e_idx]))

            obj_c = 0.0
            dc_tot = np.zeros(mesh.n_elems, dtype=np.float64)
            max_disp = 0.0
            vm_env: np.ndarray | None = None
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
                if return_vm:
                    vm_k = _extract_elem_vm_3d(mp, mesh, SMA)
                    vm_env = vm_k if vm_env is None else np.maximum(vm_env, vm_k)
            if return_vm:
                if vm_env is None:
                    vm_env = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
                return obj_c, dc_tot.reshape(mesh.nx, mesh.ny, mesh.nz), max_disp, vm_env
            return obj_c, dc_tot.reshape(mesh.nx, mesh.ny, mesh.nz), max_disp

        if process_axis is not None:
            eff_proc_axis = int(process_axis)
        elif proc == "radial_draw":
            eff_proc_axis = 0
        elif proc == "extrusion":
            eff_proc_axis = 1
        else:
            eff_proc_axis = 2

        def _filter_forward_and_vjp(r_in: np.ndarray):
            rt = helmholtz.forward(r_in) if reg.enable_helmholtz_filter else r_in.copy()
            if sym != "none":
                rt = apply_symmetry_3d(rt, mode=sym, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
            proc_vjp = None
            if proc == "single_draw":
                rt, proc_vjp = single_draw_forward_and_vjp(rt, axis=eff_proc_axis, reverse=draw_reverse)
            elif proc == "split_draw":
                rt, proc_vjp = split_draw_forward_and_vjp(rt, axis=eff_proc_axis, split_index=split_index)
            elif proc == "radial_draw":
                rt, proc_vjp = radial_draw_forward_and_vjp(rt, axis=eff_proc_axis)
            elif proc == "extrusion":
                rt = apply_extrusion_3d(rt, axis=eff_proc_axis)
                proc_vjp = lambda g: apply_extrusion_adjoint_3d(g, axis=eff_proc_axis)
            elif proc == "am_overhang":
                rt, proc_vjp = am_overhang_forward_and_vjp(rt, build_axis=eff_proc_axis)
            mindim_vjp = None
            if problem.mindim_voxels > 1:
                rt, mindim_vjp = mindim_opening_forward_and_vjp(rt, problem.mindim_voxels)

            def _pullback(g_t: np.ndarray) -> np.ndarray:
                out = mindim_vjp(g_t) if mindim_vjp is not None else g_t.copy()
                out = proc_vjp(out) if proc_vjp is not None else out
                if sym != "none":
                    out = apply_symmetry_adjoint_3d(out, mode=sym, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
                if reg.enable_helmholtz_filter:
                    out = helmholtz.adjoint(out)
                return out

            return rt, _pullback

        def _affine_floor(rp_raw: np.ndarray, drp_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rp_out = rho_min + (1.0 - rho_min) * rp_raw
            drp_out = (1.0 - rho_min) * drp_raw
            rp_out[problem.non_design_mask] = 1.0
            rp_out[problem.void_mask] = rho_min
            drp_out[problem.non_design_mask | problem.void_mask] = 0.0
            return rp_out, drp_out

        comp_history: list[float] = []
        rho_phys = rho.copy()
        max_disp_mm = 0.0
        for it in range(max(1, int(n_iter)) if optimizer == "oc" else 0):
            beta = (
                beta_continuation_value(it, int(n_iter), reg.beta_init, reg.beta_max)
                if reg.enable_beta_continuation
                else reg.beta_init
            )
            rho_tilde, filter_vjp = _filter_forward_and_vjp(rho)
            if reg.enable_heaviside_projection:
                eta_eff = (
                    volume_preserving_eta(rho_tilde, beta=beta, design_mask=design_mask)
                    if reg.enable_volume_preserving_eta
                    else reg.eta_projection
                )
                rp_raw, drp_raw, _ = heaviside_project_with_eta_deriv(rho_tilde, beta=beta, eta=eta_eff)
                rho_phys, drho_bar = _affine_floor(rp_raw, drp_raw)
            else:
                rho_phys, drho_bar = _affine_floor(rho_tilde, np.ones_like(rho_tilde))
                eta_eff = reg.eta_projection

            obj_c, dc_phys, max_disp_mm = _solve_kratos_field(rho_phys)
            comp_history.append(float(obj_c))
            dc_tilde = dc_phys * drho_bar
            dc_3d = filter_vjp(dc_tilde)
            if maxdim_mm is not None:
                _tol = 0.02
                _r_vox = max(1.0, float(round(float(maxdim_mm) / (2.0 * max(min(mesh.dx, mesh.dy, mesh.dz), 1e-9)))))
                _pen, _pen_grad = compute_maxdim_penalty_with_grad(rho_phys, max_radius_voxels=_r_vox)
                _excess = float(_pen) - _tol
                if _excess > 0.0:
                    _lam = min(10.0 * abs(float(obj_c)), abs(float(obj_c)) * _excess / _tol)
                    dc_3d = dc_3d + _lam * filter_vjp(_pen_grad * drho_bar)
            dc_3d[problem.void_mask] = 0.0

            if reg.enable_heaviside_projection and (not reg.enable_volume_preserving_eta):
                def _oc_proj(cand: np.ndarray, _b: float = beta, _e: float = eta_eff) -> np.ndarray:
                    rt_c, _ = _filter_forward_and_vjp(cand)
                    rp_c_raw, drp_c_raw, _ = heaviside_project_with_eta_deriv(rt_c, beta=_b, eta=_e)
                    rp_c, _ = _affine_floor(rp_c_raw, drp_c_raw)
                    return rp_c

                dv_t = dg_vol_phys * drho_bar
                dv_3d = filter_vjp(dv_t)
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
                rho[problem.void_mask] = rho_min
                if it == int(n_iter) - 1:
                    rho_phys = _oc_proj(rho)
            else:
                rho = oc_update_step(
                    rho,
                    dc_3d,
                    vol_frac=vol_frac,
                    non_design_mask=problem.non_design_mask,
                    void_mask=problem.void_mask,
                    move=0.18,
                )
                rho[problem.void_mask] = rho_min
                if it == int(n_iter) - 1:
                    rt_fin, _ = _filter_forward_and_vjp(rho)
                    if reg.enable_heaviside_projection:
                        eta_fin = (
                            volume_preserving_eta(rt_fin, beta=beta, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rp_fin, drp_fin, _ = heaviside_project_with_eta_deriv(rt_fin, beta=beta, eta=eta_fin)
                        rho_phys, _ = _affine_floor(rp_fin, drp_fin)
                    else:
                        rho_phys, _ = _affine_floor(rt_fin, np.ones_like(rt_fin))

        if optimizer in ("nlopt_mma", "nlopt_ccsaq"):
            from wht_hto.optimization.nlopt_optimizer import NLoptMMAOptimizer

            _algo = "LD_CCSAQ" if optimizer == "nlopt_ccsaq" else "LD_MMA"
            _total_it = max(1, int(n_iter))
            if reg.enable_beta_continuation and _total_it >= 16:
                _n_outer = min(4, max(2, _total_it // 10))
            elif reg.enable_beta_continuation and _total_it >= 8:
                _n_outer = 2
            else:
                _n_outer = 1
            _base_q, _rem = divmod(_total_it, _n_outer)
            _cycle_counts = [_base_q + (1 if _c < _rem else 0) for _c in range(_n_outer)]
            _des_count = int(np.sum(design_mask))
            _lb = np.full(_des_count, rho_min, dtype=np.float64)
            _ub = np.ones(_des_count, dtype=np.float64)
            _cache_nl: dict[str, Any] = {"key": None, "state": None}
            _c_scale_nl: dict[str, float] = {"val": 0.0}
            _r_vox_nl = (
                max(1.0, float(round(float(maxdim_mm) / (2.0 * max(min(mesh.dx, mesh.dy, mesh.dz), 1e-9)))))
                if maxdim_mm is not None
                else 2.0
            )

            def _forward_phys_nl(x_vec: np.ndarray, beta_stage: float):
                rho_full = np.full((mesh.nx, mesh.ny, mesh.nz), rho_min, dtype=np.float64)
                rho_full[design_mask] = np.clip(x_vec, rho_min, 1.0)
                rho_full[problem.non_design_mask] = 1.0
                rho_full[problem.void_mask] = rho_min
                rt_nl, fv_nl = _filter_forward_and_vjp(rho_full)
                eta_vp_nl: tuple[float, np.ndarray] | None = None
                if reg.enable_heaviside_projection:
                    eta_nl = (
                        volume_preserving_eta(rt_nl, beta=beta_stage, design_mask=design_mask)
                        if reg.enable_volume_preserving_eta
                        else reg.eta_projection
                    )
                    rp_raw_nl, drp_raw_nl, drp_deta_raw_nl = heaviside_project_with_eta_deriv(rt_nl, beta=beta_stage, eta=eta_nl)
                    rp_nl, drho_nl = _affine_floor(rp_raw_nl, drp_raw_nl)
                    if reg.enable_volume_preserving_eta and 0.025 < eta_nl < 0.975:
                        drp_deta_eff_nl = (1.0 - rho_min) * drp_deta_raw_nl
                        drp_deta_eff_nl[problem.non_design_mask | problem.void_mask] = 0.0
                        sum_deta_nl = float(np.sum(drp_deta_eff_nl[design_mask]))
                        if abs(sum_deta_nl) > 1e-12:
                            eta_vp_nl = (sum_deta_nl, drp_deta_eff_nl)
                else:
                    rp_nl, drho_nl = _affine_floor(rt_nl, np.ones_like(rt_nl))
                return rp_nl, drho_nl, fv_nl, eta_vp_nl

            def _forward_eval_nl(x_vec: np.ndarray, beta_stage: float) -> dict[str, Any]:
                key_nl = (np.asarray(x_vec, dtype=np.float64) + 0.0).tobytes() + f"|{beta_stage:.12g}".encode()
                if _cache_nl["key"] == key_nl and _cache_nl["state"] is not None:
                    return _cache_nl["state"]
                rp_nl, drho_nl, fv_nl, eta_vp_nl = _forward_phys_nl(x_vec, beta_stage)
                obj_nl, dc_phys_nl, md_nl = _solve_kratos_field(rp_nl)
                st_nl = {
                    "rho_phys": rp_nl,
                    "drho_bar": drho_nl,
                    "filter_vjp": fv_nl,
                    "eta_vp_info": eta_vp_nl,
                    "obj_c": float(obj_nl),
                    "dc_phys": dc_phys_nl,
                    "max_disp": float(md_nl),
                }
                _cache_nl["key"] = key_nl
                _cache_nl["state"] = st_nl
                return st_nl

            def _pullback_nl(dg_phys_nl: np.ndarray, st_nl: dict[str, Any]) -> np.ndarray:
                dg_t_nl = dg_phys_nl * st_nl["drho_bar"]
                vp_nl = st_nl.get("eta_vp_info")
                if vp_nl is not None:
                    sum_deta_nl, drp_deta_eff_nl = vp_nl
                    num_eta_nl = float(np.sum(dg_phys_nl[design_mask] * drp_deta_eff_nl[design_mask]))
                    dg_t_nl = dg_t_nl.copy()
                    dg_t_nl[design_mask] += (num_eta_nl / sum_deta_nl) * ((1.0 - rho_min) - st_nl["drho_bar"][design_mask])
                return st_nl["filter_vjp"](dg_t_nl)[design_mask].astype(np.float64)

            for _stage, _n_inner in enumerate(_cycle_counts):
                if not reg.enable_beta_continuation:
                    _beta_stage = float(reg.beta_init)
                elif _n_outer == 1:
                    _beta_stage = float(min(reg.beta_max, 4.0))
                else:
                    _beta_hi = float(min(reg.beta_max, reg.beta_init * (2.0 ** min(4, _n_outer))))
                    _beta_stage = float(reg.beta_init * ((_beta_hi / reg.beta_init) ** (_stage / max(_n_outer - 1, 1))))

                def _obj_fn_nl(x_in: np.ndarray, _bs: float = _beta_stage) -> tuple[float, np.ndarray]:
                    st_nl = _forward_eval_nl(x_in, _bs)
                    oc_nl = float(st_nl["obj_c"])
                    if _c_scale_nl["val"] <= 0.0:
                        _c_scale_nl["val"] = max(oc_nl, 1e-12)
                    comp_history.append(oc_nl)
                    _sf = 1.0 / _c_scale_nl["val"]
                    return oc_nl * _sf, _pullback_nl(st_nl["dc_phys"], st_nl) * _sf

                def _vol_fn_nl(x_in: np.ndarray, _bs: float = _beta_stage) -> tuple[float, np.ndarray]:
                    st_nl = _forward_eval_nl(x_in, _bs)
                    g_nl = float(np.mean(st_nl["rho_phys"][nonvoid_mask]) - float(vol_frac))
                    return g_nl, _pullback_nl(dg_vol_phys, st_nl)

                _ineq_nl: list[Any] = [_vol_fn_nl]
                if maxdim_mm is not None:

                    def _maxdim_fn_nl(x_in: np.ndarray, _bs: float = _beta_stage, _rv: float = _r_vox_nl):
                        st_nl = _forward_eval_nl(x_in, _bs)
                        pen_nl, pen_grad_nl = compute_maxdim_penalty_with_grad(
                            st_nl["rho_phys"], max_radius_voxels=_rv
                        )
                        return float(pen_nl - 0.02), _pullback_nl(pen_grad_nl, st_nl)

                    _ineq_nl.append(_maxdim_fn_nl)

                _x0 = np.clip(rho[design_mask].astype(np.float64), rho_min, 1.0)
                _rp0, _, _, _ = _forward_phys_nl(_x0, _beta_stage)
                if float(np.mean(_rp0[nonvoid_mask])) > float(vol_frac) - 1e-4:
                    _lo_s, _hi_s = rho_min, 0.99
                    for _ in range(28):
                        _mid_s = 0.5 * (_lo_s + _hi_s)
                        _rp_t, _, _, _ = _forward_phys_nl(np.full(_des_count, _mid_s), _beta_stage)
                        if float(np.mean(_rp_t[nonvoid_mask])) > float(vol_frac) - 1e-4:
                            _hi_s = _mid_s
                        else:
                            _lo_s = _mid_s
                    _x0 = np.full(_des_count, _lo_s, dtype=np.float64)
                _opt_nl = NLoptMMAOptimizer(
                    n_vars=_des_count,
                    algorithm=_algo,
                    maxeval=max(1, int(_n_inner)),
                    xtol_rel=1e-4,
                    ftol_rel=0.0 if _stage < _n_outer - 1 else 1e-5,
                    initial_step=0.18 if _des_count > 1 else None,
                    inner_maxeval=3 if _algo == "LD_CCSAQ" else None,
                )
                _x_opt = _opt_nl.optimize(_x0, _lb, _ub, _obj_fn_nl, _ineq_nl)
                rho[design_mask] = np.clip(_x_opt, rho_min, 1.0)
                rho[problem.non_design_mask] = 1.0
                rho[problem.void_mask] = rho_min
                _st_fin = _forward_eval_nl(rho[design_mask], _beta_stage)
                rho_phys = _st_fin["rho_phys"]
                max_disp_mm = float(_st_fin["max_disp"])
                if not comp_history or abs(comp_history[-1] - float(_st_fin["obj_c"])) > 1e-9:
                    comp_history.append(float(_st_fin["obj_c"]))

        # Final post-sync Kratos solve + Gauss-point von Mises stress envelope across all load cases
        final_c, _, max_disp_mm, elem_vm_3d = _solve_kratos_field(rho_phys, return_vm=True)
        comp_history[-1] = float(final_c)
        vm_max, vm_p99 = _solid_stress_stats(elem_vm_3d, rho_phys, solid_threshold)
        analysis.Finalize()

    hub_a = np.any(np.isin(mesh.conn, problem.fixed_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
    hub_b = np.any(np.isin(mesh.conn, problem.load_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
    conn_rep = check_and_clean_connectivity(
        rho_phys, solid_threshold=solid_threshold, hub_a_mask=hub_a, hub_b_mask=hub_b
    )
    mnd = float(compute_grayness_mnd(rho_phys, design_mask))
    actual_vf = float(np.mean(rho_phys[nonvoid_mask]))
    maxdim_penalty: float | None = None
    maxdim_constraint_val: float | None = None
    if maxdim_mm is not None:
        _r_vox_f = max(1.0, float(round(float(maxdim_mm) / (2.0 * max(min(mesh.dx, mesh.dy, mesh.dz), 1e-9)))))
        _pen_f, _ = compute_maxdim_penalty_with_grad(rho_phys, max_radius_voxels=_r_vox_f)
        maxdim_penalty = float(_pen_f)
        maxdim_constraint_val = float(_pen_f - 0.02)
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
        maxdim_penalty=maxdim_penalty,
        maxdim_constraint_val=maxdim_constraint_val,
        optimizer=str(optimizer),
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
