"""Kratos Multiphysics 10.4.4 Static & Implicit Dynamic (Bossak / Newmark-beta) verification runners."""
from __future__ import annotations

import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.kratos_adapter.mdpa_bridge import (
    assign_simp_element_properties,
    compute_simp_element_materials,
    export_structured_hex_to_mdpa,
    write_kratos_materials_json,
)
from wht_hto.kratos_adapter.modal_dynamic import compute_rayleigh_damping, run_kratos_eigenvalue_verification
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import compute_dalembert_nodal_forces


@dataclass
class KratosStaticResult:
    """Result container for Kratos 10.4.4 linear static verification."""

    u_glob: np.ndarray
    max_disp_mm: float
    elem_vm_3d: np.ndarray
    vm_max_mpa: float
    vm_p99_mpa: float
    elapsed_s: float


@dataclass
class KratosTransientResult:
    """Result container for Kratos 10.4.4 Implicit Dynamic (Bossak / Newmark-beta) verification."""

    t_s: np.ndarray
    max_disp_history_mm: np.ndarray
    peak_disp_mm: float
    peak_disp_time_s: float
    peak_vm_max_mpa: float
    peak_vm_p99_mpa: float
    peak_vm_time_s: float
    peak_elem_vm_3d: np.ndarray
    quasi_static_peak_disp_mm: float
    quasi_static_peak_vm_p99_mpa: float
    kratos_daf: float
    rayleigh_alpha: float
    rayleigh_beta: float
    scheme: str
    dt_s: float
    n_steps: int
    stride: int
    elapsed_s: float


def _solid_stress_stats(
    elem_vm_3d: np.ndarray,
    rho_3d: np.ndarray | None,
    solid_threshold: float,
) -> tuple[float, float]:
    if rho_3d is not None:
        solid_mask = np.asarray(rho_3d, dtype=np.float64).reshape(elem_vm_3d.shape) >= float(solid_threshold)
        vals = elem_vm_3d[solid_mask] if np.any(solid_mask) else elem_vm_3d.ravel()
    else:
        vals = elem_vm_3d.ravel()
    if vals.size == 0:
        return 0.0, 0.0
    return float(np.max(vals)), float(np.percentile(vals, 99.0))


def _extract_elem_vm_3d(mp: Any, mesh: StructuredHexMesh3D, sma_mod: Any) -> np.ndarray:
    vm_flat = np.zeros(mesh.n_elems, dtype=np.float64)
    pinfo = mp.ProcessInfo
    vm_var = sma_mod.VON_MISES_STRESS
    for elem in mp.Elements:
        gps = elem.CalculateOnIntegrationPoints(vm_var, pinfo)
        vm_flat[elem.Id - 1] = float(np.mean(gps))
    return vm_flat.reshape(mesh.nx, mesh.ny, mesh.nz)


def _apply_nodal_point_loads(mp: Any, f_glob: np.ndarray, n_nodes: int, sma_mod: Any) -> None:
    f_mat = np.asarray(f_glob, dtype=np.float64).reshape(n_nodes, 3)
    pl_var = sma_mod.POINT_LOAD
    for nid0 in range(n_nodes):
        mp.GetNode(nid0 + 1).SetSolutionStepValue(
            pl_var,
            [float(f_mat[nid0, 0]), float(f_mat[nid0, 1]), float(f_mat[nid0, 2])],
        )


def build_kratos_implicit_dynamic_params(
    mdpa_stem: str,
    end_time: float,
    dt: float,
    scheme: str = "bossak",
    *,
    materials_filename: str = "StructuralMaterials.json",
    analysis_type: str = "linear",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    fixed_submodelpart: str = "Structure.AxisA_Fixed",
    echo_level: int = 0,
) -> dict[str, Any]:
    """Generate Kratos 10.4.4 Implicit Dynamic `ProjectParameters` dictionary.

    Args:
        mdpa_stem: `.mdpa` path stem (without extension) for Kratos model import.
        end_time: Simulation end time (s).
        dt: Fixed implicit time step size (s).
        scheme: Time integration scheme (`"bossak"` or `"newmark"`).
        materials_filename: Path to single-property `StructuralMaterials.json`.
        analysis_type: `"linear"` or `"non_linear"`.
        rayleigh_alpha: Mass-proportional Rayleigh damping coefficient (1/s).
        rayleigh_beta: Stiffness-proportional Rayleigh damping coefficient (s).
        fixed_submodelpart: SubModelPart name with fixed displacement BCs.
        echo_level: Kratos verbosity level (0 = silent).

    Returns:
        JSON-serializable Kratos `ProjectParameters` dictionary.
    """
    solver_settings: dict[str, Any] = {
        "solver_type": "Dynamic",
        "time_integration_method": "implicit",
        "scheme_type": str(scheme),
        "analysis_type": str(analysis_type),
        "model_part_name": "Structure",
        "domain_size": 3,
        "time_stepping": {"time_step": float(dt)},
        "model_import_settings": {"input_type": "mdpa", "input_filename": str(mdpa_stem)},
        "material_import_settings": {"materials_filename": str(materials_filename)},
        "linear_solver_settings": {"solver_type": "LinearSolversApplication.sparse_lu"},
        "rayleigh_alpha": float(rayleigh_alpha),
        "rayleigh_beta": float(rayleigh_beta),
        "echo_level": int(echo_level),
    }
    if analysis_type != "linear":
        solver_settings["convergence_criterion"] = "residual_criterion"
        solver_settings["residual_relative_tolerance"] = 1e-6
        solver_settings["residual_absolute_tolerance"] = 1e-9
    return {
        "problem_data": {
            "problem_name": Path(mdpa_stem).name,
            "parallel_type": "OpenMP",
            "echo_level": int(echo_level),
            "start_time": 0.0,
            "end_time": float(end_time),
        },
        "solver_settings": solver_settings,
        "processes": {
            "constraints_process_list": [
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": fixed_submodelpart,
                        "variable_name": "DISPLACEMENT",
                        "constrained": [True, True, True],
                        "value": [0.0, 0.0, 0.0],
                    },
                }
            ]
        },
    }


def run_kratos_static_verification(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray | None,
    f_nodal_glob: np.ndarray,
    *,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    material_mode: Literal["simp", "binary"] = "simp",
    solid_threshold: float = 0.45,
    fixed_nodes: np.ndarray | None = None,
    fixed_dofs: np.ndarray | None = None,
    work_dir: str | Path | None = None,
) -> KratosStaticResult:
    """Run live Kratos 10.4.4 linear static verification and extract nodal displacements & von Mises stress.

    Args:
        mesh: Source structured 3D H8 hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_3d: Element density field `(nx, ny, nz)` or `None` for uniform solid.
        f_nodal_glob: Global nodal force vector of length `mesh.n_dof` (N).
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff.
        material_mode: `"simp"` or `"binary"`.
        solid_threshold: Threshold for computing solid-region `vm_max` / `vm_p99`.
        fixed_nodes: Optional 0-based fixed node indices (defaults to `mesh.axis_A_nodes`).
        fixed_dofs: Optional component-wise constrained global DOF indices (e.g., symmetry/roller BCs).
            When provided, overrides ``fixed_nodes`` and fixes only the specified DOFs.
        work_dir: Optional directory for intermediate Kratos files; uses `TemporaryDirectory` if `None`.

    Returns:
        `KratosStaticResult` with FP64 global displacement vector and element von Mises stress field (MPa).
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    f_vec = np.asarray(f_nodal_glob, dtype=np.float64).ravel()
    if f_vec.size != mesh.n_dof:
        raise ValueError(f"Expected force vector of length {mesh.n_dof}, got {f_vec.size}.")

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    E_elem, rho_mass_elem = compute_simp_element_materials(
        mesh,
        rho_3d,
        penal=penal,
        pedersen_cutoff=pedersen_cutoff,
        material_mode=material_mode,
        solid_threshold=solid_threshold,
    )

    class _SimpStaticAnalysis(StructuralMechanicsAnalysis):
        def ModifyAfterSolverInitialize(self) -> None:
            pass

        def ModifyInitialProperties(self) -> None:
            super().ModifyInitialProperties()
            assign_simp_element_properties(self.model.GetModelPart("Structure"), mesh, E_elem, rho_mass_elem)

    def _execute(tdp: Path) -> KratosStaticResult:
        t0 = time.perf_counter()
        mdpa_path = export_structured_hex_to_mdpa(
            mesh,
            tdp / "static.mdpa",
            fixed_nodes=fixed_nodes,
            include_point_load_conditions=True,
        )
        mat_path = write_kratos_materials_json(mesh, tdp / "StructuralMaterials.json")
        params_dict = {
            "problem_data": {
                "problem_name": "static",
                "parallel_type": "OpenMP",
                "echo_level": 0,
                "start_time": 0.0,
                "end_time": 1.0,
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
            "processes": {
                "constraints_process_list": []
                if fixed_dofs is not None
                else [
                    {
                        "python_module": "assign_vector_variable_process",
                        "kratos_module": "KratosMultiphysics",
                        "Parameters": {
                            "model_part_name": "Structure.AxisA_Fixed",
                            "variable_name": "DISPLACEMENT",
                            "constrained": [True, True, True],
                            "value": [0.0, 0.0, 0.0],
                        },
                    }
                ]
            },
        }
        model = KM.Model()
        sim = _SimpStaticAnalysis(model, KM.Parameters(json.dumps(params_dict)))
        sim.Initialize()
        mp = model.GetModelPart("Structure")
        if fixed_dofs is not None:
            comp_vars = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z)
            for dof in np.unique(np.asarray(fixed_dofs, dtype=np.int64)):
                nd = mp.GetNode(int(dof // 3) + 1)
                var = comp_vars[int(dof % 3)]
                nd.Fix(var)
                nd.SetSolutionStepValue(var, 0.0)
        sim.time = sim._GetSolver().AdvanceInTime(sim.time)
        sim.InitializeSolutionStep()
        _apply_nodal_point_loads(mp, f_vec, mesh.n_nodes, SMA)
        sim._GetSolver().Predict()
        sim._GetSolver().SolveSolutionStep()
        sim.FinalizeSolutionStep()

        u_glob = np.zeros(mesh.n_dof, dtype=np.float64)
        disp_var = KM.DISPLACEMENT
        for nid0 in range(mesh.n_nodes):
            d = mp.GetNode(nid0 + 1).GetSolutionStepValue(disp_var)
            u_glob[3 * nid0 + 0] = float(d[0])
            u_glob[3 * nid0 + 1] = float(d[1])
            u_glob[3 * nid0 + 2] = float(d[2])

        elem_vm_3d = _extract_elem_vm_3d(mp, mesh, SMA)
        sim.Finalize()
        vm_max, vm_p99 = _solid_stress_stats(elem_vm_3d, rho_3d, solid_threshold)
        u_norms = np.linalg.norm(u_glob.reshape(mesh.n_nodes, 3), axis=1)
        return KratosStaticResult(
            u_glob=u_glob,
            max_disp_mm=float(np.max(u_norms)),
            elem_vm_3d=elem_vm_3d,
            vm_max_mpa=vm_max,
            vm_p99_mpa=vm_p99,
            elapsed_s=float(time.perf_counter() - t0),
        )

    if work_dir is not None:
        d = Path(work_dir)
        d.mkdir(parents=True, exist_ok=True)
        return _execute(d)

    with tempfile.TemporaryDirectory() as td:
        return _execute(Path(td))


def run_kratos_implicit_dynamic_verification(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    timeseries: MBDTimeSeries,
    *,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    material_mode: Literal["simp", "binary"] = "simp",
    solid_threshold: float = 0.45,
    scheme: Literal["bossak", "newmark"] = "bossak",
    damping_zeta: float = 0.03,
    rayleigh_alpha: float | None = None,
    rayleigh_beta: float | None = None,
    include_inertia: bool = True,
    load_scale: float = 1.0,
    stride: int | None = None,
    max_steps: int | None = 60,
    fixed_nodes: np.ndarray | None = None,
    fixed_dofs: np.ndarray | None = None,
    load_nodes: np.ndarray | None = None,
    f1_f2_hz: tuple[float, float] | None = None,
    work_dir: str | Path | None = None,
) -> KratosTransientResult:
    """Run live Kratos 10.4.4 Implicit Dynamic (Bossak / Newmark-beta) verification over an MBD history.

    Applies time-varying 6-DoF RBE joint loads plus optional 3D d'Alembert body inertia forces
    across the full MBD duration `[t[0], t[-1]]`, computes Rayleigh damping from `(f1, f2)` when
    not supplied, and cross-checks peak dynamic response against Kratos linear static analysis
    at the peak external-force timestep to evaluate the true Kratos DAF.

    Args:
        mesh: Source structured 3D H8 hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_3d: Element density field `(nx, ny, nz)`.
        timeseries: MBD time series in body frame (`mm-N-s`).
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff.
        material_mode: `"simp"` or `"binary"`.
        solid_threshold: Solid density threshold for von Mises P99/Max statistics.
        scheme: Implicit integration scheme (`"bossak"` or `"newmark"`).
        damping_zeta: Modal damping ratio used to compute Rayleigh `(alpha, beta)`.
        rayleigh_alpha: Optional explicit mass-proportional Rayleigh coefficient (1/s).
        rayleigh_beta: Optional explicit stiffness-proportional Rayleigh coefficient (s).
        include_inertia: If True, add 3D d'Alembert nodal inertia forces at every step.
        load_scale: Multiplicative scale applied to forces, moments, and linear accelerations.
        stride: Optional fixed sample stride over `timeseries.t`.
        max_steps: Maximum number of implicit steps when `stride is None` (covers full duration).
        fixed_nodes: Optional 0-based fixed node indices (defaults to `mesh.axis_A_nodes`).
        load_nodes: Optional 0-based load-bearing node indices (defaults to `mesh.axis_B_nodes`).
        f1_f2_hz: Optional `(f1_hz, f2_hz)` pair for Rayleigh damping; auto-computed via Kratos modal if omitted.
        work_dir: Optional directory for intermediate Kratos files; uses `TemporaryDirectory` if `None`.

    Returns:
        `KratosTransientResult` with displacement history, peak von Mises stress field, and Kratos DAF.
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    rho_arr = np.asarray(rho_3d, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
    t_all = np.asarray(timeseries.t, dtype=np.float64)
    if t_all.size < 2:
        raise ValueError("MBDTimeSeries must contain at least 2 time samples for dynamic verification.")

    if stride is None:
        if max_steps is None:
            stride_eff = 1
        else:
            stride_eff = max(1, math.ceil((t_all.size - 1) / max(int(max_steps), 1)))
    else:
        stride_eff = max(1, int(stride))

    sample_idx = np.arange(0, t_all.size, stride_eff, dtype=np.int64)
    if sample_idx.size < 2:
        sample_idx = np.array([0, t_all.size - 1], dtype=np.int64)
    dt_s = float(t_all[sample_idx[1]] - t_all[sample_idx[0]])
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"Non-positive or non-finite time step dt_s={dt_s} in MBDTimeSeries.")
    n_steps = int(sample_idx.size - 1)
    end_time = float((n_steps + 0.5) * dt_s)

    if rayleigh_alpha is None or rayleigh_beta is None:
        if f1_f2_hz is None:
            modal_ref = run_kratos_eigenvalue_verification(
                mesh,
                rho_arr,
                n_modes=2,
                penal=penal,
                pedersen_cutoff=pedersen_cutoff,
                material_mode=material_mode,
                solid_threshold=solid_threshold,
                fixed_nodes=fixed_nodes,
                fixed_dofs=fixed_dofs,
            )
            f1_v = modal_ref.frequencies_hz[0]
            f2_v = modal_ref.frequencies_hz[1] if len(modal_ref.frequencies_hz) > 1 else 1.5 * f1_v
        else:
            f1_v, f2_v = float(f1_f2_hz[0]), float(f1_f2_hz[1])
        a_auto, b_auto = compute_rayleigh_damping(f1_v, f2_v, zeta=damping_zeta)
        r_alpha = a_auto if rayleigh_alpha is None else float(rayleigh_alpha)
        r_beta = b_auto if rayleigh_beta is None else float(rayleigh_beta)
    else:
        r_alpha = float(rayleigh_alpha)
        r_beta = float(rayleigh_beta)

    ld_nodes = mesh.axis_B_nodes if load_nodes is None else np.asarray(load_nodes, dtype=np.int64)
    rho_eff_inertia = (
        np.where(rho_arr >= float(solid_threshold), 1.0, 1e-3)
        if material_mode == "binary"
        else rho_arr
    )

    def _nodal_force_at(ti: int) -> np.ndarray:
        Fc = timeseries.force_B[ti] * float(load_scale)
        Mc = timeseries.moment_B[ti] * float(load_scale)
        f_rbe = distribute_6dof_rbe_load(mesh.coords, ld_nodes, Fc, Mc)
        f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
        for idx_n, nd in enumerate(ld_nodes):
            f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
        if include_inertia:
            f_inert = compute_dalembert_nodal_forces(
                mesh,
                rho_eff_inertia,
                timeseries.a_G_B[ti] * float(load_scale),
                timeseries.omega_B[ti],
                timeseries.alpha_B[ti],
                timeseries.gravity_B[ti],
            )
            f_glob += f_inert
        return f_glob

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    E_elem, rho_mass_elem = compute_simp_element_materials(
        mesh,
        rho_arr,
        penal=penal,
        pedersen_cutoff=pedersen_cutoff,
        material_mode=material_mode,
        solid_threshold=solid_threshold,
    )

    class _SimpDynamicAnalysis(StructuralMechanicsAnalysis):
        def ModifyAfterSolverInitialize(self) -> None:
            pass

        def ModifyInitialProperties(self) -> None:
            super().ModifyInitialProperties()
            assign_simp_element_properties(self.model.GetModelPart("Structure"), mesh, E_elem, rho_mass_elem)

    def _execute(tdp: Path) -> KratosTransientResult:
        t0 = time.perf_counter()
        mdpa_path = export_structured_hex_to_mdpa(
            mesh,
            tdp / "dyn.mdpa",
            fixed_nodes=fixed_nodes,
            load_nodes=ld_nodes,
            include_point_load_conditions=True,
        )
        mat_path = write_kratos_materials_json(mesh, tdp / "StructuralMaterials.json")
        params_dict = build_kratos_implicit_dynamic_params(
            str(mdpa_path.with_suffix("")),
            end_time=end_time,
            dt=dt_s,
            scheme=scheme,
            materials_filename=str(mat_path),
            analysis_type="linear",
            rayleigh_alpha=r_alpha,
            rayleigh_beta=r_beta,
            echo_level=0,
        )
        if fixed_dofs is not None:
            params_dict["processes"]["constraints_process_list"] = []
        model = KM.Model()
        sim = _SimpDynamicAnalysis(model, KM.Parameters(json.dumps(params_dict)))
        sim.Initialize()
        mp = model.GetModelPart("Structure")
        if fixed_dofs is not None:
            comp_vars = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z)
            for dof in np.unique(np.asarray(fixed_dofs, dtype=np.int64)):
                nd = mp.GetNode(int(dof // 3) + 1)
                var = comp_vars[int(dof % 3)]
                nd.Fix(var)
                nd.SetSolutionStepValue(var, 0.0)

        t_hist = np.zeros(n_steps, dtype=np.float64)
        u_hist = np.zeros(n_steps, dtype=np.float64)
        peak_disp = 0.0
        peak_disp_t = float(t_all[sample_idx[0]])
        peak_vm_max = 0.0
        peak_vm_p99 = 0.0
        peak_vm_t = float(t_all[sample_idx[0]])
        peak_elem_vm = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
        disp_var = KM.DISPLACEMENT

        step = 0
        while sim.KeepAdvancingSolutionLoop() and step < n_steps:
            ti = int(sample_idx[step + 1])
            sim.time = sim._GetSolver().AdvanceInTime(sim.time)
            sim.InitializeSolutionStep()
            _apply_nodal_point_loads(mp, _nodal_force_at(ti), mesh.n_nodes, SMA)
            sim._GetSolver().Predict()
            sim._GetSolver().SolveSolutionStep()
            sim.FinalizeSolutionStep()

            t_cur = float(t_all[ti])
            t_hist[step] = t_cur
            u_max = max(float(np.linalg.norm(n.GetSolutionStepValue(disp_var))) for n in mp.Nodes)
            u_hist[step] = u_max
            if u_max >= peak_disp:
                peak_disp = u_max
                peak_disp_t = t_cur

            vm_3d = _extract_elem_vm_3d(mp, mesh, SMA)
            peak_elem_vm = np.maximum(peak_elem_vm, vm_3d)
            vm_max_k, vm_p99_k = _solid_stress_stats(vm_3d, rho_arr, solid_threshold)
            if vm_p99_k >= peak_vm_p99:
                peak_vm_p99 = vm_p99_k
                peak_vm_t = t_cur
            peak_vm_max = max(peak_vm_max, vm_max_k)
            step += 1

        sim.Finalize()
        t_hist = t_hist[:step]
        u_hist = u_hist[:step]

        # Quasi-static Kratos reference at peak external force magnitude among sampled indices
        f_mags = np.linalg.norm(timeseries.force_B[sample_idx], axis=1)
        ti_peak = int(sample_idx[int(np.argmax(f_mags))])
        qs_res = run_kratos_static_verification(
            mesh,
            rho_arr,
            _nodal_force_at(ti_peak),
            penal=penal,
            pedersen_cutoff=pedersen_cutoff,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            fixed_nodes=fixed_nodes,
            work_dir=tdp / "qs_ref",
        )
        kratos_daf = float(peak_disp / max(qs_res.max_disp_mm, 1e-18))

        return KratosTransientResult(
            t_s=t_hist,
            max_disp_history_mm=u_hist,
            peak_disp_mm=float(peak_disp),
            peak_disp_time_s=float(peak_disp_t),
            peak_vm_max_mpa=float(peak_vm_max),
            peak_vm_p99_mpa=float(peak_vm_p99),
            peak_vm_time_s=float(peak_vm_t),
            peak_elem_vm_3d=peak_elem_vm,
            quasi_static_peak_disp_mm=float(qs_res.max_disp_mm),
            quasi_static_peak_vm_p99_mpa=float(qs_res.vm_p99_mpa),
            kratos_daf=kratos_daf,
            rayleigh_alpha=r_alpha,
            rayleigh_beta=r_beta,
            scheme=str(scheme),
            dt_s=dt_s,
            n_steps=step,
            stride=stride_eff,
            elapsed_s=float(time.perf_counter() - t0),
        )

    if work_dir is not None:
        d = Path(work_dir)
        d.mkdir(parents=True, exist_ok=True)
        return _execute(d)

    with tempfile.TemporaryDirectory() as td:
        return _execute(Path(td))


def run_kratos_unstructured_static_verification(
    mesh: UnstructuredMesh3D,
    f_nodal_glob: np.ndarray,
    *,
    fixed_dofs: np.ndarray,
    work_dir: str | Path | None = None,
) -> KratosStaticResult:
    """Run live Kratos 10.4.4 linear static verification on an unstructured Tet4/Hex8 mesh.

    Writes 1-based `.mdpa` with `PointLoadCondition3D1N` on all nodes so arbitrary distributed
    nodal tractions (e.g. Cook's Membrane shear, Twisted Beam tip loads, Lamé radial pressure)
    can be verified identically against `HiDeNNFEMSolver3D`.

    Args:
        mesh: Source unstructured 3D volume mesh (`tet4` or `hex8`, `mm-N-s-MPa-tonne`).
        f_nodal_glob: Global nodal force vector of length `3 * mesh.n_nodes` (N).
        fixed_dofs: Component-wise constrained global DOF indices.
        work_dir: Optional directory for intermediate Kratos files; uses `TemporaryDirectory` if `None`.

    Returns:
        `KratosStaticResult` where `elem_vm_3d` has 1D shape `(mesh.n_elems,)` (MPa).
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    n_dof = 3 * mesh.n_nodes
    f_vec = np.asarray(f_nodal_glob, dtype=np.float64).ravel()
    if f_vec.size != n_dof:
        raise ValueError(f"Expected force vector of length {n_dof}, got {f_vec.size}.")

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    kratos_elem = "SmallDisplacementElement3D4N" if mesh.cell_type == "tet4" else "SmallDisplacementElement3D8N"

    def _execute(tdp: Path) -> KratosStaticResult:
        t0 = time.perf_counter()
        mdpa_path = tdp / "unstructured_static.mdpa"
        lines: list[str] = [
            "Begin ModelPartData\nEnd ModelPartData\n\nBegin Properties 0\nEnd Properties\n",
            "Begin Nodes",
        ]
        for nid, (x, y, z) in enumerate(mesh.coords, start=1):
            lines.append(f"  {nid} {x:.12e} {y:.12e} {z:.12e}")
        lines.append("End Nodes\n")
        lines.append(f"Begin Elements {kratos_elem}")
        for eid, conn in enumerate(mesh.conn, start=1):
            nids = " ".join(str(int(c) + 1) for c in conn)
            lines.append(f"  {eid} 0 {nids}")
        lines.append("End Elements\n")
        lines.append("Begin Conditions PointLoadCondition3D1N")
        for nid in range(1, mesh.n_nodes + 1):
            lines.append(f"  {nid} 0 {nid}")
        lines.append("End Conditions\n")
        mdpa_path.write_text("\n".join(lines), encoding="utf-8")

        mat_path = tdp / "StructuralMaterials.json"
        mat_payload = {
            "properties": [
                {
                    "model_part_name": "Structure",
                    "properties_id": 1,
                    "Material": {
                        "constitutive_law": {"name": "LinearElastic3DLaw"},
                        "Variables": {
                            "YOUNG_MODULUS": float(mesh.E0),
                            "POISSON_RATIO": float(mesh.nu),
                            "DENSITY": float(mesh.rho_mat),
                        },
                        "Tables": {},
                    },
                }
            ]
        }
        mat_path.write_text(json.dumps(mat_payload, indent=2), encoding="utf-8")

        params_dict = {
            "problem_data": {
                "problem_name": "unstructured_static",
                "parallel_type": "OpenMP",
                "echo_level": 0,
                "start_time": 0.0,
                "end_time": 1.0,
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
        model = KM.Model()
        sim = StructuralMechanicsAnalysis(model, KM.Parameters(json.dumps(params_dict)))
        sim.Initialize()
        mp = model.GetModelPart("Structure")
        comp_vars = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z)
        for dof in np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel()):
            nd = mp.GetNode(int(dof // 3) + 1)
            var = comp_vars[int(dof % 3)]
            nd.Fix(var)
            nd.SetSolutionStepValue(var, 0.0)
        sim.time = sim._GetSolver().AdvanceInTime(sim.time)
        sim.InitializeSolutionStep()
        _apply_nodal_point_loads(mp, f_vec, mesh.n_nodes, SMA)
        sim._GetSolver().Predict()
        sim._GetSolver().SolveSolutionStep()
        sim.FinalizeSolutionStep()

        u_glob = np.zeros(n_dof, dtype=np.float64)
        disp_var = KM.DISPLACEMENT
        for nid0 in range(mesh.n_nodes):
            d = mp.GetNode(nid0 + 1).GetSolutionStepValue(disp_var)
            u_glob[3 * nid0 + 0] = float(d[0])
            u_glob[3 * nid0 + 1] = float(d[1])
            u_glob[3 * nid0 + 2] = float(d[2])

        vm_flat = np.zeros(mesh.n_elems, dtype=np.float64)
        pinfo = mp.ProcessInfo
        vm_var = SMA.VON_MISES_STRESS
        for elem in mp.Elements:
            gps = elem.CalculateOnIntegrationPoints(vm_var, pinfo)
            vm_flat[elem.Id - 1] = float(np.mean(gps))

        sim.Finalize()
        u_norms = np.linalg.norm(u_glob.reshape(mesh.n_nodes, 3), axis=1)
        return KratosStaticResult(
            u_glob=u_glob,
            max_disp_mm=float(np.max(u_norms)),
            elem_vm_3d=vm_flat,
            vm_max_mpa=float(np.max(vm_flat)) if vm_flat.size else 0.0,
            vm_p99_mpa=float(np.percentile(vm_flat, 99.0)) if vm_flat.size else 0.0,
            elapsed_s=float(time.perf_counter() - t0),
        )

    if work_dir is not None:
        d = Path(work_dir)
        d.mkdir(parents=True, exist_ok=True)
        return _execute(d)

    with tempfile.TemporaryDirectory() as td:
        return _execute(Path(td))
