"""Complete High-Level Python Library API for WHT-HTO (Geometry, Multi-LoadCase, Solvers, Kratos, Pareto, Viz)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto.backends.device_manager import ComputeContext, resolve_compute_context
from wht_hto.config import ComputeConfig, FrameworkConfig, MaterialConfig, load_config
from wht_hto.dynamics.direct_transient_adjoint import (
    DirectTransientAdjointConfig,
    evaluate_direct_transient_objective_and_grad,
)
from wht_hto.dynamics.esl_extractor import extract_design_dependent_esl
from wht_hto.dynamics.modal_transient_adjoint import (
    ModalTransientAdjointConfig,
    evaluate_modal_transient_objective_and_grad,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load, verify_nodal_resultant
from wht_hto.geometry.voxel_sdf import build_robot_hub_link_geometry
from wht_hto.kratos_adapter.implicit_dynamic import (
    KratosTransientResult,
    build_kratos_implicit_dynamic_params,
    run_kratos_implicit_dynamic_verification,
)
from wht_hto.kratos_adapter.kratos_opt_runner import run_kratos_polish_step
from wht_hto.kratos_adapter.mdpa_bridge import (
    export_structured_hex_to_mdpa,
    is_kratos_available,
    write_kratos_materials_json,
)
from wht_hto.kratos_adapter.modal_dynamic import (
    KratosModalResult,
    build_kratos_eigen_project_params,
    run_kratos_eigenvalue_verification,
)
from wht_hto.loadcases import (
    AnyLoadCase,
    DynamicMBDLoadCase,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    LoadCaseSet,
)
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.enforced_motion import solve_with_enforced_displacement
from wht_hto.mbd.inertia_loads import (
    compute_dalembert_nodal_forces,
    compute_dalembert_sensitivity_u_dot_df,
)
from wht_hto.optimization.esl_to_pipeline import OuterESLCycleRecord
from wht_hto.optimization.manufacturing_filters import (
    apply_am_overhang_filter_3d,
    apply_extrusion_3d,
    apply_radial_draw_3d,
    apply_single_draw_3d,
    apply_split_draw_3d,
    apply_symmetry_3d,
)
from wht_hto.optimization.native_oc_mma import oc_update_projected_step, oc_update_step
from wht_hto.optimization.nlopt_optimizer import NLoptMMAOptimizer
from wht_hto.optimization.regularization import (
    HelmholtzFilter3D,
    RegularizationConfig,
    beta_continuation_value,
    compute_grayness_mnd,
    heaviside_project_with_deriv,
    robust_three_field_projections,
    volume_preserving_eta,
)
from wht_hto.optimization.responses import (
    evaluate_eigenfreq_constraint,
    evaluate_pnorm_stress_constraint,
    ks_aggregation_with_grad,
)
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.verification.connectivity_gate import ConnectivityReport, check_and_clean_connectivity
from wht_hto.verification.surrogate_gap_check import SurrogateGapReport, evaluate_surrogate_gap
from wht_hto.visualization.solid_voxel_plot import DEFAULT_CMAP_NAME, render_voxel_blocks_3d
from wht_hto.visualization.vtk_stl_exporter import export_structured_stl, export_structured_vtk


def _spcd_nodal_displacements(
    coords: np.ndarray,
    load_nodes: np.ndarray,
    disp_mm: np.ndarray,
    rot_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pts = coords[load_nodes]
    center = np.mean(pts, axis=0)
    theta = np.deg2rad(np.asarray(rot_deg, dtype=np.float64))
    u0 = np.asarray(disp_mm, dtype=np.float64)
    u_nodes = u0[None, :] + np.cross(theta[None, :], pts - center[None, :])
    dofs = np.concatenate([3 * load_nodes + d for d in range(3)])
    vals = np.concatenate([u_nodes[:, d] for d in range(3)])
    return dofs, vals


def _default_filter_radius_mm(
    mesh: StructuredHexMesh3D,
    reg: RegularizationConfig,
    mindim_voxels: int = 1,
) -> float:
    """Compute physical Helmholtz filter radius (mm) safely on anisotropic 3D grids.

    Uses the geometric-mean element size ``(dx*dy*dz)^(1/3)`` scaled by ``filter_radius_factor``.
    On meshes with at least 3 elements along every axis, caps the default radius at
    ``max(1.4 * min_h, 0.38 * min(Lx, Ly, Lz))`` so coarse anisotropic beams never over-smooth
    across their entire thickness while staying above a single voxel. On tiny test meshes
    (``min(nx, ny, nz) < 3``), returns the uncapped radius to keep ``K_ff`` well-conditioned
    during finite-difference gradient checks. Explicit ``reg.filter_radius_mm`` overrides are
    returned unchanged.
    """
    if reg.filter_radius_mm is not None:
        return float(reg.filter_radius_mm)
    h_eff = float((mesh.dx * mesh.dy * mesh.dz) ** (1.0 / 3.0))
    r_raw = h_eff * float(reg.filter_radius_factor) * max(int(mindim_voxels), 1)
    if min(mesh.nx, mesh.ny, mesh.nz) < 3:
        return r_raw
    min_h = float(min(mesh.dx, mesh.dy, mesh.dz))
    r_cap = max(1.4 * min_h, 0.38 * float(min(mesh.Lx, mesh.Ly, mesh.Lz)))
    return float(min(r_raw, r_cap))


def _estimate_f1_hz_rayleigh(K_ff, m_diag_f: np.ndarray, lu_f, n_power: int = 8) -> float:
    n_f = m_diag_f.size
    if n_f == 0:
        return 0.0
    m_safe = np.maximum(m_diag_f, 1e-18)
    rng = np.random.default_rng(7)
    v = rng.standard_normal(n_f)
    v /= max(float(np.linalg.norm(v)), 1e-18)
    for _ in range(n_power):
        v = lu_f.solve(m_safe * v)
        v /= float(np.sqrt(max(float(v @ (m_safe * v)), 1e-30)))
    omega_sq = max(float(v @ (K_ff @ v)) / max(float(v @ (m_safe * v)), 1e-30), 0.0)
    return float(np.sqrt(omega_sq) / (2.0 * np.pi))


@dataclass
class KratosVerificationReport:
    """Combined Kratos 10.4.4 modal and optional implicit-dynamic cross-verification report."""

    modal: KratosModalResult
    transient: KratosTransientResult | None
    surrogate_gap: SurrogateGapReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification summary metrics to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "modal": {
                "frequencies_hz": [round(f, 3) for f in self.modal.frequencies_hz],
                "lumped_mass": self.modal.lumped_mass,
                "material_mode": self.modal.material_mode,
                "elapsed_s": round(self.modal.elapsed_s, 3),
            },
            "surrogate_gap": {
                "disp_gap_pct": round(self.surrogate_gap.disp_gap_pct, 3),
                "freq_gap_pct": round(self.surrogate_gap.freq_gap_pct, 3),
                "requires_kratos_polish": self.surrogate_gap.requires_kratos_polish,
            },
            "transient": None,
        }
        if self.transient is not None:
            tr = self.transient
            out["transient"] = {
                "peak_disp_mm": round(tr.peak_disp_mm, 4),
                "peak_disp_time_s": round(tr.peak_disp_time_s, 4),
                "peak_vm_max_mpa": round(tr.peak_vm_max_mpa, 3),
                "peak_vm_p99_mpa": round(tr.peak_vm_p99_mpa, 3),
                "peak_vm_time_s": round(tr.peak_vm_time_s, 4),
                "quasi_static_peak_disp_mm": round(tr.quasi_static_peak_disp_mm, 4),
                "quasi_static_peak_vm_p99_mpa": round(tr.quasi_static_peak_vm_p99_mpa, 3),
                "kratos_daf": round(tr.kratos_daf, 4),
                "rayleigh_alpha": round(tr.rayleigh_alpha, 4),
                "rayleigh_beta": tr.rayleigh_beta,
                "scheme": tr.scheme,
                "dt_s": tr.dt_s,
                "n_steps": tr.n_steps,
                "stride": tr.stride,
                "elapsed_s": round(tr.elapsed_s, 3),
            }
        return out


@dataclass
class OptimizationResult:
    """Unified high-level result object with verification, Kratos export, VTK/JSON export, and 3D plotting."""

    mesh: StructuredHexMesh3D
    rho_3d: np.ndarray
    cleaned_rho_3d: np.ndarray
    elem_energy_3d: np.ndarray
    void_mask: np.ndarray
    compliance_history: list[float]
    case_compliances: dict[str, float]
    extracted_esl_loadcases: list[dict[str, Any]]
    load_arrows: list[dict[str, Any]]
    timeseries_preview: dict[str, Any]
    max_disp_mm: float
    f1_hz: float
    daf: float
    mass_g: float
    actual_vol_frac: float
    rbe_equilibrium_err: float
    connectivity: ConnectivityReport
    audit_checks: list[dict[str, str]]
    metadata: dict[str, Any]
    fixed_nodes: np.ndarray | None = None
    load_nodes: np.ndarray | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "final_compliance_Nmm": round(self.compliance_history[-1], 3),
            "compliance_history": [round(c, 3) for c in self.compliance_history],
            "case_compliances": {k: round(v, 3) for k, v in self.case_compliances.items()},
            "max_disp_mm": round(self.max_disp_mm, 4),
            "mass_g": round(self.mass_g, 1),
            "f1_hz": round(self.f1_hz, 1),
            "daf": round(self.daf, 3),
            "actual_vol_frac": round(self.actual_vol_frac, 4),
            "solid_voxels": int(np.sum((self.cleaned_rho_3d >= 0.45) & (~self.void_mask))),
            "rbe_equilibrium_err": float(f"{self.rbe_equilibrium_err:.2e}"),
            "n_components": self.connectivity.n_components,
            "removed_islands": self.connectivity.n_floating_voxels_removed,
            "n_esl_loadcases": len(self.extracted_esl_loadcases),
            "grayness_mnd_pct": self.metadata.get("grayness_mnd_pct"),
            "cp_rel_err": self.metadata.get("cp_rel_err"),
            "outer_esl_cycles": len(self.metadata.get("outer_esl_history", [])),
            "esl_rel_change": (
                self.metadata["outer_esl_history"][-1].get("esl_rel_change")
                if self.metadata.get("outer_esl_history")
                else None
            ),
            "optimizer": self.metadata.get("constraints", {}).get("optimizer", "oc"),
            "sigma_pnorm_mpa": self.metadata.get("constraints", {}).get("sigma_pnorm_mpa"),
        }

    def evaluate_surrogate_gap(
        self,
        max_u_fem_mm: float,
        f1_fem_hz: float,
        gap_alert_pct: float = 10.0,
    ) -> SurrogateGapReport:
        """Compare this result's displacement & f1 against an independent Kratos/FEM reference."""
        return evaluate_surrogate_gap(self.max_disp_mm, max_u_fem_mm, self.f1_hz, f1_fem_hz, gap_alert_pct=gap_alert_pct)

    def export_vtk(self, vtk_path: str | Path) -> Path:
        return export_structured_vtk(
            vtk_path,
            self.mesh.xs,
            self.mesh.ys,
            self.mesh.zs,
            cell_fields={
                "density": self.cleaned_rho_3d,
                "raw_density": self.rho_3d,
            },
        )

    def export_stl(
        self,
        stl_path: str | Path,
        *,
        threshold: float = 0.45,
        smooth_iters: int = 2,
        binary: bool = True,
        use_cleaned_rho: bool = True,
    ) -> Path:
        """Export the optimized 3D topology as a watertight CAD STL mesh."""
        rho_field = self.cleaned_rho_3d if use_cleaned_rho else self.rho_3d
        return export_structured_stl(
            stl_path,
            self.mesh.xs,
            self.mesh.ys,
            self.mesh.zs,
            rho_field,
            threshold=threshold,
            smooth_iters=smooth_iters,
            binary=binary,
        )

    def export_report_json(self, json_path: str | Path) -> Path:
        out = Path(json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "audit_checks": self.audit_checks,
            "extracted_esl_loadcases": self.extracted_esl_loadcases,
            "metadata": self.metadata,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def export_kratos_case(
        self,
        out_dir: str | Path,
        case_stem: str = "wht_hto_model",
        n_modes: int = 6,
        end_time_s: float = 0.2,
        dt_s: float = 0.001,
    ) -> dict[str, Path]:
        """Export Kratos 10.4.4 `.mdpa`, `StructuralMaterials.json`, and Eigen/Dynamic parameter JSONs."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        mdpa = export_structured_hex_to_mdpa(
            self.mesh,
            d / f"{case_stem}.mdpa",
            fixed_nodes=self.fixed_nodes,
            load_nodes=self.load_nodes,
            include_point_load_conditions=True,
        )
        mat_p = write_kratos_materials_json(self.mesh, d / "StructuralMaterials.json")
        eigen_p = d / f"{case_stem}_eigen_params.json"
        dyn_p = d / f"{case_stem}_implicit_dynamic_params.json"
        eigen_p.write_text(json.dumps(build_kratos_eigen_project_params(case_stem, n_modes=n_modes), indent=2), encoding="utf-8")
        dyn_p.write_text(json.dumps(build_kratos_implicit_dynamic_params(case_stem, end_time=end_time_s, dt=dt_s), indent=2), encoding="utf-8")
        return {
            "mdpa": mdpa,
            "materials": mat_p,
            "eigen_params": eigen_p,
            "implicit_dynamic_params": dyn_p,
        }

    def verify_with_kratos(
        self,
        dynamic_case: DynamicMBDLoadCase | MBDTimeSeries | None = None,
        *,
        n_modes: int = 6,
        penal: float = 3.0,
        material_mode: Literal["simp", "binary"] = "simp",
        solid_threshold: float = 0.45,
        lumped_mass: bool = False,
        scheme: Literal["bossak", "newmark"] = "bossak",
        max_steps: int | None = 50,
        stride: int | None = None,
        gap_alert_pct: float = 10.0,
        use_cleaned_rho: bool = True,
    ) -> KratosVerificationReport:
        """Independently cross-verify this result using live Kratos Multiphysics 10.4.4.

        Args:
            dynamic_case: Optional `DynamicMBDLoadCase` or `MBDTimeSeries` to also run Bossak/Newmark
                Implicit Dynamic time integration and extract peak von Mises stress and Kratos DAF.
            n_modes: Number of eigenvalues to compute.
            penal: SIMP penalization exponent `p`.
            material_mode: `"simp"` or `"binary"` element property mapping.
            solid_threshold: Solid element threshold for von Mises stress statistics.
            lumped_mass: Enable Kratos lumped mass matrix in eigenvalue verification.
            scheme: Implicit dynamic integration scheme (`"bossak"` or `"newmark"`).
            max_steps: Maximum implicit steps covering the full MBD duration.
            stride: Optional explicit time-series stride.
            gap_alert_pct: Threshold (%) for flagging `requires_kratos_polish`.
            use_cleaned_rho: Verify `cleaned_rho_3d` (True) or raw `rho_3d` (False).

        Returns:
            `KratosVerificationReport` containing modal, optional transient, and surrogate gap results.
        """
        rho_eval = self.cleaned_rho_3d if use_cleaned_rho else self.rho_3d
        modal = run_kratos_eigenvalue_verification(
            self.mesh,
            rho_eval,
            n_modes=n_modes,
            penal=penal,
            lumped_mass=lumped_mass,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            fixed_nodes=self.fixed_nodes,
        )
        transient: KratosTransientResult | None = None
        if dynamic_case is not None:
            if isinstance(dynamic_case, DynamicMBDLoadCase):
                ts = dynamic_case.timeseries
                include_inertia = dynamic_case.include_inertia
                load_scale = dynamic_case.load_scale
                damping_zeta = dynamic_case.damping_zeta
            else:
                ts = dynamic_case
                include_inertia = True
                load_scale = 1.0
                damping_zeta = 0.03
            f1_f2 = (
                modal.frequencies_hz[0],
                modal.frequencies_hz[1] if len(modal.frequencies_hz) > 1 else 1.5 * modal.frequencies_hz[0],
            )
            transient = run_kratos_implicit_dynamic_verification(
                self.mesh,
                rho_eval,
                ts,
                penal=penal,
                material_mode=material_mode,
                solid_threshold=solid_threshold,
                scheme=scheme,
                damping_zeta=damping_zeta,
                include_inertia=include_inertia,
                load_scale=load_scale,
                stride=stride,
                max_steps=max_steps,
                fixed_nodes=self.fixed_nodes,
                load_nodes=self.load_nodes,
                f1_f2_hz=f1_f2,
            )

        kr_f1 = modal.frequencies_hz[0] if modal.frequencies_hz else 0.0
        kr_u = transient.peak_disp_mm if transient is not None else self.max_disp_mm
        gap = evaluate_surrogate_gap(self.max_disp_mm, kr_u, self.f1_hz, kr_f1, gap_alert_pct=gap_alert_pct)
        return KratosVerificationReport(modal=modal, transient=transient, surrogate_gap=gap)

    def plot_3d(
        self,
        save_path: str | Path | None = None,
        solid_threshold: float = 0.45,
        title: str = "WHT-HTO 3D Solid Result",
        cmap_name: str = DEFAULT_CMAP_NAME,
    ) -> Path | None:
        """Render exposed-face solid 3D hexahedral voxel blocks (zero scatter) and optionally save PNG."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 5), dpi=130)
        ax = fig.add_subplot(111, projection="3d")
        solid = (self.cleaned_rho_3d >= solid_threshold) & (~self.void_mask)
        vmax = max(float(np.max(self.elem_energy_3d[solid])) if np.any(solid) else 1.0, 1e-12)
        mappable = render_voxel_blocks_3d(
            ax, solid, self.elem_energy_3d, self.mesh.xs, self.mesh.ys, self.mesh.zs, vmax=vmax, cmap_name=cmap_name
        )
        fig.colorbar(mappable, ax=ax, shrink=0.65, label="Element Strain Energy (N·mm)")
        ax.set_title(f"{title} | mass={self.mass_g:.1f}g, f1={self.f1_hz:.1f}Hz")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
            return out
        plt.close(fig)
        return None

    def to_web_payload(self, model_info: dict[str, Any], analysis_type: str) -> dict[str, Any]:
        vis_mask = (self.cleaned_rho_3d >= 0.15) & (~self.void_mask)
        ii, jj, kk = np.nonzero(vis_mask)
        e_vals = self.elem_energy_3d[ii, jj, kk]
        e_max = max(float(np.max(e_vals)) if e_vals.size else 1.0, 1e-18)
        voxels = [
            {
                "x": round(float(self.mesh.xs[i] + 0.5 * self.mesh.dx), 2),
                "y": round(float(self.mesh.ys[j] + 0.5 * self.mesh.dy), 2),
                "z": round(float(self.mesh.zs[k] + 0.5 * self.mesh.dz), 2),
                "rho": round(float(self.cleaned_rho_3d[i, j, k]), 3),
                "val": round(float(v / e_max), 4),
            }
            for i, j, k, v in zip(ii, jj, kk, e_vals)
        ]
        return {
            "model": model_info,
            "analysis_type": analysis_type,
            "voxel_size": [round(self.mesh.dx, 2), round(self.mesh.dy, 2), round(self.mesh.dz, 2)],
            "bbox": [self.mesh.Lx, self.mesh.Ly, self.mesh.Lz],
            "voxels": voxels,
            "load_arrow": self.load_arrows[0] if self.load_arrows else {"origin": [self.mesh.Lx, 0.0, 0.0], "force": [0.0, 0.0, 0.0]},
            "load_arrows": self.load_arrows,
            "extracted_esl_loadcases": self.extracted_esl_loadcases,
            "audit_checks": self.audit_checks,
            "metrics": self.summary(),
            "timeseries": self.timeseries_preview,
        }


class DesignProblem:
    """
    Unified high-level facade exposing every WHT-HTO capability:
      - Geometry construction (`from_preset`, `from_box`, `from_config`, `add_void_box`, `add_non_design_box`)
      - Multi-LoadCase registry (`ForceLoadCase`, `EnforcedMotionLoadCase`, `DynamicMBDLoadCase`)
      - Manufacturing constraints (`set_manufacturing`)
      - Static / Dynamic ESL optimization (`solve`), Static-vs-Dynamic comparison (`compare_static_vs_dynamic`),
        and warm-started mass Pareto sweep (`pareto_sweep`)
      - Compute context (`cpu`/`cuda`/`auto`), C-HiDeNN-TD operator diagnostics, and Kratos 10.4.4 export.
    """

    def __init__(
        self,
        mesh: StructuredHexMesh3D,
        void_mask: np.ndarray | None = None,
        non_design_mask: np.ndarray | None = None,
        fixed_nodes: np.ndarray | None = None,
        load_nodes: np.ndarray | None = None,
        arrow_origin: list[float] | None = None,
        compute: ComputeConfig | None = None,
        fixed_dofs: np.ndarray | None = None,
    ) -> None:
        self.mesh = mesh
        shape = (mesh.nx, mesh.ny, mesh.nz)
        self.void_mask = np.zeros(shape, dtype=bool) if void_mask is None else np.asarray(void_mask, dtype=bool).copy()
        if non_design_mask is None:
            nd = np.zeros(shape, dtype=bool)
            nd[0, :, :] = True
            nd[-1, :, :] = True
            self.non_design_mask = nd
        else:
            self.non_design_mask = np.asarray(non_design_mask, dtype=bool).copy()
        self.fixed_dofs: np.ndarray | None = (
            None if fixed_dofs is None else np.unique(np.asarray(fixed_dofs, dtype=np.int64))
        )
        if fixed_nodes is not None:
            self.fixed_nodes = np.asarray(fixed_nodes, dtype=np.int64)
        elif self.fixed_dofs is not None:
            self.fixed_nodes = np.unique(self.fixed_dofs // 3)
        else:
            self.fixed_nodes = mesh.axis_A_nodes
        self.load_nodes = mesh.axis_B_nodes if load_nodes is None else np.asarray(load_nodes, dtype=np.int64)
        self.arrow_origin = arrow_origin if arrow_origin is not None else [mesh.Lx, 0.0, 0.0]
        self.loadcases = LoadCaseSet()
        self.symmetry: str = "none"
        self.process_constraint: str = "none"
        self.mindim_voxels: int = 1
        self.regularization: RegularizationConfig = RegularizationConfig()
        self.compute_context: ComputeContext = resolve_compute_context(compute or ComputeConfig())

    def _resolve_fixed_dofs(self) -> np.ndarray:
        """Return component-wise constrained global DOF indices for Dirichlet/roller BCs."""
        if self.fixed_dofs is not None:
            return self.fixed_dofs
        return np.concatenate([3 * self.fixed_nodes + d for d in range(3)])

    @classmethod
    def from_box(
        cls,
        nx: int = 14,
        ny: int = 4,
        nz: int = 5,
        Lx: float = 400.0,
        Ly: float = 80.0,
        Lz: float = 100.0,
        material: MaterialConfig | None = None,
        compute: ComputeConfig | None = None,
    ) -> DesignProblem:
        mat = material or MaterialConfig()
        mesh = StructuredHexMesh3D(
            nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz,
            E0=mat.E_mpa, nu=mat.nu, rho_mat=mat.density_tonne_mm3,
        )
        return cls(mesh=mesh, compute=compute)

    @classmethod
    def from_robot_hub_link(
        cls,
        nx: int = 40,
        ny: int = 8,
        nz: int = 12,
        Lx: float = 400.0,
        Ly: float = 80.0,
        Lz: float = 120.0,
        *,
        r_outer: float | None = None,
        r_bore: float | None = None,
        r_sleeve: float | None = None,
        beam_height: float | None = None,
        beam_width: float | None = None,
        material: MaterialConfig | None = None,
        compute: ComputeConfig | None = None,
    ) -> DesignProblem:
        """Create a realistic dual-cylinder actuator hub robot link ``DesignProblem``.

        Constructs two Y-axis cylindrical hubs with circular through-bores connected by a
        central beam, assigns bearing sleeves as non-design space, and constrains/loads
        exclusively the inner bore walls of active sleeve elements.
        """
        mat = material or MaterialConfig()
        geom = build_robot_hub_link_geometry(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            r_outer=r_outer,
            r_bore=r_bore,
            r_sleeve=r_sleeve,
            beam_height=beam_height,
            beam_width=beam_width,
            E0=mat.E_mpa,
            nu=mat.nu,
            rho_mat=mat.density_tonne_mm3,
        )
        return cls(
            mesh=geom.mesh,
            void_mask=geom.void_mask,
            non_design_mask=geom.non_design_mask,
            fixed_nodes=geom.fixed_nodes,
            load_nodes=geom.load_nodes,
            arrow_origin=geom.arrow_origin,
            compute=compute,
        )

    @classmethod
    def from_preset(
        cls,
        model_id: str = "M05",
        material: MaterialConfig | None = None,
        compute: ComputeConfig | None = None,
    ) -> DesignProblem:
        from wht_hto.examples_catalog import build_problem_from_preset

        mat = material or MaterialConfig()
        _, prob = build_problem_from_preset(model_id, E_mpa=mat.E_mpa, nu=mat.nu, density_kg_m3=mat.density_kg_m3)
        if compute is not None:
            prob.compute_context = resolve_compute_context(compute)
        return prob

    @classmethod
    def from_config(
        cls,
        cfg: FrameworkConfig | str | Path,
        model_id: str = "M05",
    ) -> DesignProblem:
        c = load_config(cfg) if isinstance(cfg, (str, Path)) else cfg
        prob = cls.from_preset(model_id=model_id, material=c.material, compute=c.compute)
        prob.set_manufacturing(symmetry=c.manufacturing.symmetry, process_constraint=c.manufacturing.process_constraint)
        return prob

    def add_void_box(self, x_range: tuple[float, float], y_range: tuple[float, float], z_range: tuple[float, float]) -> DesignProblem:
        """Mark a 3D coordinate box (mm) as permanent void (e.g., wiring channel or cutout)."""
        xc = self.mesh.xs[:-1] + 0.5 * self.mesh.dx
        yc = self.mesh.ys[:-1] + 0.5 * self.mesh.dy
        zc = self.mesh.zs[:-1] + 0.5 * self.mesh.dz
        X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
        mask = (X >= x_range[0]) & (X <= x_range[1]) & (Y >= y_range[0]) & (Y <= y_range[1]) & (Z >= z_range[0]) & (Z <= z_range[1])
        self.void_mask |= mask
        self.non_design_mask &= ~mask
        return self

    def add_non_design_box(self, x_range: tuple[float, float], y_range: tuple[float, float], z_range: tuple[float, float]) -> DesignProblem:
        """Mark a 3D coordinate box (mm) as permanent solid non-design space (e.g., actuator boss / flange)."""
        xc = self.mesh.xs[:-1] + 0.5 * self.mesh.dx
        yc = self.mesh.ys[:-1] + 0.5 * self.mesh.dy
        zc = self.mesh.zs[:-1] + 0.5 * self.mesh.dz
        X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
        mask = (X >= x_range[0]) & (X <= x_range[1]) & (Y >= y_range[0]) & (Y <= y_range[1]) & (Z >= z_range[0]) & (Z <= z_range[1])
        self.non_design_mask |= mask
        self.void_mask &= ~mask
        return self

    def set_manufacturing(
        self,
        symmetry: str = "none",
        process_constraint: str = "none",
        mindim_voxels: int = 1,
    ) -> DesignProblem:
        self.symmetry = symmetry
        self.process_constraint = process_constraint
        self.mindim_voxels = max(1, int(mindim_voxels))
        return self

    def set_regularization(self, config: RegularizationConfig | None = None, **kwargs: Any) -> DesignProblem:
        """Configure per-module on/off switches & literature coefficients for TO pathology remedies."""
        if config is not None and kwargs:
            self.regularization = RegularizationConfig(**{**config.to_dict(), **kwargs})
        elif config is not None:
            self.regularization = config
        else:
            self.regularization = RegularizationConfig(**{**self.regularization.to_dict(), **kwargs})
        return self

    def add_loadcase(self, case: AnyLoadCase) -> DesignProblem:
        self.loadcases.add(case)
        return self

    def remove_loadcase(self, name: str) -> bool:
        return self.loadcases.remove(name)

    def clear_loadcases(self) -> DesignProblem:
        self.loadcases.clear()
        return self

    def _compile_solver_cases(
        self,
        vol_frac: float,
        *,
        rho_current: np.ndarray | None = None,
        penal: float = 3.0,
        esl_n_modes: int = 6,
        K_ff: Any | None = None,
        lu_ff: Any | None = None,
        prev_modal_corr: dict[str, np.ndarray] | None = None,
        esl_damping: float = 1.0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float, dict[str, Any], dict[str, Any]]:
        if len(self.loadcases) == 0:
            raise ValueError("DesignProblem requires at least one load case (call add_loadcase first).")

        mesh = self.mesh
        fixed_dofs = self._resolve_fixed_dofs()
        solver_cases: list[dict[str, Any]] = []
        extracted_records: list[dict[str, Any]] = []
        rbe_err = 0.0
        max_daf = 1.0
        ts_preview: dict[str, Any] = {"t_ms": [0.0], "Fx": [0.0], "Fz": [0.0], "My_Nm": [0.0], "esl_t_ms": []}
        modal_corr_map: dict[str, np.ndarray] = {}
        modal_freqs_hz: list[float] = []
        esl_times_ms: list[float] = []
        f_esl_parts: list[np.ndarray] = []

        if rho_current is None:
            rho_eval = np.full((mesh.nx, mesh.ny, mesh.nz), float(vol_frac), dtype=np.float64)
            rho_eval[self.non_design_mask] = 1.0
            rho_eval[self.void_mask] = 1e-3
        else:
            rho_eval = np.asarray(rho_current, dtype=np.float64)

        for lc in self.loadcases:
            if isinstance(lc, ForceLoadCase):
                Fc, Mc = lc.scaled_force, lc.scaled_moment
                f_rbe = distribute_6dof_rbe_load(mesh.coords, self.load_nodes, Fc, Mc)
                F_chk, M_chk = verify_nodal_resultant(mesh.coords, self.load_nodes, f_rbe)
                rbe_err = max(rbe_err, float(max(np.linalg.norm(F_chk - Fc), np.linalg.norm(M_chk - Mc))))
                f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
                for idx_n, nd in enumerate(self.load_nodes):
                    f_glob[3 * nd : 3 * nd + 3] += f_rbe[idx_n]
                solver_cases.append({
                    "name": lc.name, "kind": "force", "weight": lc.weight,
                    "f_base": f_glob, "f_vec": f_glob, "inertia_kinematics": None,
                    "spcd_dofs": None, "spcd_vals": None, "arrow_vec": Fc.tolist(),
                })
                extracted_records.append({
                    "esl_id": lc.name, "mode": "Force/Moment", "t_ms": 0.0, "weight": lc.weight,
                    "Fx_N": round(float(Fc[0]), 1), "Fy_N": round(float(Fc[1]), 1), "Fz_N": round(float(Fc[2]), 1),
                    "Mx_Nmm": round(float(Mc[0]), 1), "My_Nmm": round(float(Mc[1]), 1), "Mz_Nmm": round(float(Mc[2]), 1),
                    "inertia_norm_N": 0.0, "U_dyn_ratio": 1.0,
                })
            elif isinstance(lc, EnforcedMotionLoadCase):
                d_mm, r_deg = lc.scaled_disp, lc.scaled_rot_deg
                spcd_dofs, spcd_vals = _spcd_nodal_displacements(mesh.coords, self.load_nodes, d_mm, r_deg)
                all_dofs = np.concatenate([fixed_dofs, spcd_dofs])
                all_vals = np.concatenate([np.zeros(fixed_dofs.size, dtype=np.float64), spcd_vals])
                zeros_f = np.zeros(mesh.n_dof, dtype=np.float64)
                solver_cases.append({
                    "name": lc.name, "kind": "spcd", "weight": lc.weight,
                    "f_base": zeros_f, "f_vec": zeros_f, "inertia_kinematics": None,
                    "spcd_dofs": all_dofs, "spcd_vals": all_vals, "arrow_vec": (d_mm * 100.0).tolist(),
                })
                extracted_records.append({
                    "esl_id": lc.name, "mode": "SPCD", "t_ms": 0.0, "weight": lc.weight,
                    "Fx_N": round(float(d_mm[0]), 3), "Fy_N": round(float(d_mm[1]), 3), "Fz_N": round(float(d_mm[2]), 3),
                    "Mx_Nmm": round(float(r_deg[0]), 3), "My_Nmm": round(float(r_deg[1]), 3), "Mz_Nmm": round(float(r_deg[2]), 3),
                    "inertia_norm_N": 0.0, "U_dyn_ratio": 1.0,
                })
            elif isinstance(lc, DynamicMBDLoadCase):
                ts = lc.timeseries
                t_arr = ts.t
                F_s = ts.force_B * lc.load_scale
                M_s = ts.moment_B * lc.load_scale
                esl_res = extract_design_dependent_esl(
                    mesh,
                    rho_eval,
                    self.load_nodes,
                    self.fixed_nodes,
                    ts,
                    load_scale=lc.load_scale,
                    damping_zeta=lc.damping_zeta,
                    include_inertia=lc.include_inertia,
                    max_esl_cases=lc.max_esl_cases,
                    n_modes=esl_n_modes,
                    penal=penal,
                    K_ff=K_ff,
                    lu_ff=lu_ff,
                )
                rbe_err = max(rbe_err, esl_res.rbe_err)
                max_daf = max(max_daf, esl_res.daf)
                if not modal_freqs_hz:
                    modal_freqs_hz = list(esl_res.modal_freqs_hz)
                per_esl_w = lc.weight / len(esl_res.esl_indices)

                for k, ti in enumerate(esl_res.esl_indices, start=1):
                    Fc, Mc = F_s[ti], M_s[ti]
                    key = f"{lc.name}:{int(ti)}"
                    f_corr_new = esl_res.f_modal_dyn_corr_list[k - 1]
                    if (
                        prev_modal_corr is not None
                        and key in prev_modal_corr
                        and 0.0 < esl_damping < 1.0
                    ):
                        f_corr = (1.0 - esl_damping) * prev_modal_corr[key] + esl_damping * f_corr_new
                    else:
                        f_corr = f_corr_new
                    modal_corr_map[key] = f_corr

                    f_ext = esl_res.f_ext_list[k - 1]
                    f_base = f_ext + f_corr
                    if lc.include_inertia:
                        kin: dict[str, np.ndarray] | None = {
                            "a_G_B": np.asarray(ts.a_G_B[ti] * lc.load_scale, dtype=np.float64),
                            "omega_B": np.asarray(ts.omega_B[ti], dtype=np.float64),
                            "alpha_B": np.asarray(ts.alpha_B[ti], dtype=np.float64),
                            "gravity_B": np.asarray(ts.gravity_B[ti], dtype=np.float64),
                        }
                        f_inert = compute_dalembert_nodal_forces(mesh, rho_eval, **kin)
                        f_vec = f_base + f_inert
                    else:
                        kin = None
                        f_vec = f_base
                    f_esl_parts.append(f_vec)
                    t_ms_val = round(float(t_arr[ti] * 1000.0), 2)
                    esl_times_ms.append(t_ms_val)
                    esl_label = f"{lc.name}:ESL-{k}" if len(self.loadcases) > 1 else f"ESL-{k}"
                    solver_cases.append({
                        "name": esl_label, "kind": "force", "weight": per_esl_w,
                        "f_base": f_base, "f_vec": f_vec, "inertia_kinematics": kin,
                        "spcd_dofs": None, "spcd_vals": None, "arrow_vec": Fc.tolist(),
                    })
                    extracted_records.append({
                        "esl_id": esl_label, "mode": "ESL-Dynamic", "step_idx": int(ti),
                        "t_ms": t_ms_val, "weight": round(per_esl_w, 3),
                        "Fx_N": round(float(Fc[0]), 1), "Fy_N": round(float(Fc[1]), 1), "Fz_N": round(float(Fc[2]), 1),
                        "Mx_Nmm": round(float(Mc[0]), 1), "My_Nmm": round(float(Mc[1]), 1), "Mz_Nmm": round(float(Mc[2]), 1),
                        "inertia_norm_N": round(esl_res.inertia_norms_N[k - 1], 2),
                        "U_dyn_ratio": round(esl_res.U_dyn_ratios[k - 1], 3),
                    })

                stride = max(1, len(t_arr) // 160)
                ts_preview = {
                    "t_ms": [round(float(v * 1000.0), 2) for v in t_arr[::stride]],
                    "Fx": [round(float(v), 1) for v in F_s[::stride, 0]],
                    "Fz": [round(float(v), 1) for v in F_s[::stride, 2]],
                    "My_Nm": [round(float(v / 1000.0), 2) for v in M_s[::stride, 1]],
                    "esl_t_ms": [round(float(t_arr[idx] * 1000.0), 2) for idx in esl_res.esl_indices],
                }
            else:
                raise TypeError(f"Unsupported load case type: {type(lc).__name__}")

        esl_diag: dict[str, Any] = {
            "modal_freqs_hz": modal_freqs_hz,
            "modal_corr_map": modal_corr_map,
            "esl_times_ms": esl_times_ms,
            "f_esl_stack": np.concatenate(f_esl_parts) if f_esl_parts else None,
        }
        return solver_cases, extracted_records, rbe_err, max_daf, ts_preview, esl_diag

    def solve(
        self,
        vol_frac: float = 0.35,
        n_iter: int = 8,
        penal: float = 3.0,
        symmetry: str | None = None,
        process_constraint: str | None = None,
        aggregation: Literal["weighted_sum", "ks_minmax"] = "weighted_sum",
        ks_kappa: float = 8.0,
        solver_mode: Literal["auto", "fem_3d", "hidenn_td", "hidenn_pcg", "c_hidenn_td", "hybrid_pgd_pcg"] = "auto",
        warm_start_rho: np.ndarray | None = None,
        filter_mode: Literal["helmholtz", "box"] | None = None,
        filter_radius_mm: float | None = None,
        beta_max: float | None = None,
        robust_projection: bool | None = None,
        regularization: RegularizationConfig | None = None,
        outer_esl_iters: int | None = None,
        esl_n_modes: int = 6,
        esl_damping: float = 0.6,
        esl_tol: float = 0.03,
        include_inertia_sensitivity: bool = True,
        optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "oc",
        min_freq_hz: float | None = None,
        max_stress_mpa: float | None = None,
        stress_p_norm: float = 8.0,
        stress_q_relax: float = 0.5,
        freq_ks_kappa: float = 12.0,
        freq_n_modes: int = 3,
        nlopt_xtol_rel: float = 1e-4,
        nlopt_ftol_rel: float = 1e-5,
        pgd_n_modes: int = 12,
        pgd_n_als: int = 4,
        pgd_tol: float = 1e-4,
        inn_enhanced: bool = True,
        use_chidenn: bool = False,
        chidenn_p1_finish: bool = False,
        dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
        modal_adjoint_config: ModalTransientAdjointConfig | None = None,
        direct_adjoint_config: DirectTransientAdjointConfig | None = None,
        two_stage_esl_warmstart: bool = False,
    ) -> OptimizationResult:
        """Solve the multi-loadcase 3D topology optimization problem in FP64.

        Supports Optimality Criteria (`optimizer="oc"`), direct `NLopt`
        (`"nlopt_ccsaq"` / `"nlopt_mma"`), Outer ESL (`dynamic_method="esl"`), and
        Beyond-ESL exact discrete transient adjoint optimization
        (`dynamic_method="modal_adjoint"` or `"direct_adjoint"`).
        """
        if dynamic_method not in ("esl", "modal_adjoint", "direct_adjoint"):
            raise ValueError(f"Unsupported dynamic_method={dynamic_method!r}")
        has_dynamic = any(isinstance(lc, DynamicMBDLoadCase) for lc in self.loadcases)
        use_beyond_esl = has_dynamic and dynamic_method in ("modal_adjoint", "direct_adjoint")

        optimizer_eff: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = optimizer
        if optimizer_eff == "oc" and (min_freq_hz is not None or max_stress_mpa is not None or use_beyond_esl):
            optimizer_eff = "nlopt_ccsaq"
        use_nlopt = optimizer_eff in ("nlopt_ccsaq", "nlopt_mma")

        mesh = self.mesh
        sym = self.symmetry if symmetry is None else symmetry
        proc = self.process_constraint if process_constraint is None else process_constraint
        total_iters = max(1, int(n_iter))

        # Optional 2-Stage Beyond-ESL: run fast Outer ESL first to warm-start Stage 2 adjoint optimization.
        stage1_outer_history: list[dict[str, Any]] = []
        stage1_iters_used = 0
        if use_beyond_esl and two_stage_esl_warmstart and warm_start_rho is None and total_iters >= 4:
            if total_iters >= 10:
                stage1_iters_used = max(8, round(0.55 * total_iters))
            else:
                stage1_iters_used = max(2, total_iters // 2)
            stage1_res = self.solve(
                vol_frac=vol_frac,
                n_iter=stage1_iters_used,
                penal=penal,
                symmetry=sym,
                process_constraint=proc,
                aggregation=aggregation,
                ks_kappa=ks_kappa,
                solver_mode=solver_mode,
                filter_mode=filter_mode,
                filter_radius_mm=filter_radius_mm,
                beta_max=beta_max,
                robust_projection=robust_projection,
                regularization=regularization,
                outer_esl_iters=min(2, stage1_iters_used),
                esl_n_modes=esl_n_modes,
                esl_damping=esl_damping,
                esl_tol=esl_tol,
                include_inertia_sensitivity=include_inertia_sensitivity,
                optimizer=optimizer_eff,
                min_freq_hz=min_freq_hz,
                max_stress_mpa=max_stress_mpa,
                stress_p_norm=stress_p_norm,
                stress_q_relax=stress_q_relax,
                freq_ks_kappa=freq_ks_kappa,
                freq_n_modes=freq_n_modes,
                nlopt_xtol_rel=nlopt_xtol_rel,
                nlopt_ftol_rel=nlopt_ftol_rel,
                pgd_n_modes=pgd_n_modes,
                pgd_n_als=pgd_n_als,
                pgd_tol=pgd_tol,
                inn_enhanced=inn_enhanced,
                use_chidenn=use_chidenn,
                chidenn_p1_finish=chidenn_p1_finish,
                dynamic_method="esl",
                two_stage_esl_warmstart=False,
            )
            warm_start_rho = stage1_res.rho_3d.copy()
            stage1_outer_history = list(stage1_res.metadata.get("outer_esl_history", []))
            total_iters = max(2, total_iters - stage1_iters_used)

        reg_base = (regularization or self.regularization).to_dict()
        if filter_mode is not None:
            reg_base["enable_helmholtz_filter"] = (filter_mode == "helmholtz")
        if filter_radius_mm is not None:
            reg_base["filter_radius_mm"] = float(filter_radius_mm)
        if beta_max is not None:
            reg_base["beta_max"] = float(beta_max)
        if robust_projection is not None:
            reg_base["enable_robust_projection"] = bool(robust_projection)
        reg = RegularizationConfig(**reg_base)

        if use_beyond_esl:
            if outer_esl_iters is not None:
                n_outer = max(1, min(int(outer_esl_iters), total_iters))
            elif two_stage_esl_warmstart and stage1_iters_used > 0:
                n_outer = 1
            else:
                n_outer = 2 if total_iters >= 8 else 1
        elif not has_dynamic:
            if use_nlopt and reg.enable_beta_continuation and outer_esl_iters is None and total_iters >= 8:
                n_outer = 2
            else:
                n_outer = 1
        elif outer_esl_iters is None:
            n_outer = 2 if total_iters >= 4 else 1
        else:
            n_outer = max(1, min(int(outer_esl_iters), total_iters))

        base_q, rem = divmod(total_iters, n_outer)
        cycle_counts = [base_q + (1 if c < rem else 0) for c in range(n_outer)]

        fixed_dofs = self._resolve_fixed_dofs()
        free_mask = np.ones(mesh.n_dof, dtype=bool)
        free_mask[fixed_dofs] = False
        free_dofs = np.flatnonzero(free_mask)

        edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
        for a in range(8):
            edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
            edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
            edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

        if warm_start_rho is not None and warm_start_rho.shape == (mesh.nx, mesh.ny, mesh.nz):
            rho = np.clip(np.asarray(warm_start_rho, dtype=np.float64), 1e-3, 1.0).copy()
        else:
            rho = np.full((mesh.nx, mesh.ny, mesh.nz), float(vol_frac), dtype=np.float64)
        rho[self.non_design_mask] = 1.0
        rho[self.void_mask] = 1e-3

        E_min = mesh.e_min_ratio * mesh.E0
        comp_history: list[float] = []
        case_compliances: dict[str, float] = {}
        elem_energy = np.zeros(mesh.n_elems, dtype=np.float64)
        max_disp_mm = 0.0
        K_final = None
        lu_final = None

        r_phys_mm = _default_filter_radius_mm(mesh, reg, self.mindim_voxels)
        helmholtz = HelmholtzFilter3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz,
            dx=mesh.dx, dy=mesh.dy, dz=mesh.dz,
            radius_mm=r_phys_mm,
        )
        design_mask = (~self.void_mask) & (~self.non_design_mask)

        def _project_rho_preview(rho_in: np.ndarray, global_it: int) -> np.ndarray:
            rt = helmholtz.forward(rho_in) if reg.enable_helmholtz_filter else rho_in.copy()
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
            beta_p = (
                beta_continuation_value(global_it, total_iters, beta_min=reg.beta_init, beta_max=reg.beta_max)
                if reg.enable_beta_continuation
                else reg.beta_init
            )
            if reg.enable_robust_projection:
                rp, _ = robust_three_field_projections(
                    rt,
                    beta=beta_p,
                    eta_eroded=reg.eta_eroded,
                    eta_intermediate=reg.eta_intermediate,
                    eta_dilated=reg.eta_dilated,
                )["intermediate"]
            elif reg.enable_heaviside_projection:
                eta_p = (
                    volume_preserving_eta(rt, beta=beta_p, design_mask=design_mask)
                    if reg.enable_volume_preserving_eta
                    else reg.eta_projection
                )
                rp, _ = heaviside_project_with_deriv(rt, beta=beta_p, eta=eta_p)
            else:
                rp = rt
            rp = np.clip(rp, 1e-3, 1.0)
            rp[self.non_design_mask] = 1.0
            rp[self.void_mask] = 1e-3
            return rp

        is_default_x0_fixed = (
            self.fixed_dofs is None
            and np.array_equal(np.sort(self.fixed_nodes), np.sort(mesh.axis_A_nodes))
        )
        _SOLVER_ALIASES: dict[str, Literal["fem_3d", "hidenn_td", "hidenn_pcg"]] = {
            "fem_3d": "fem_3d",
            "hidenn_td": "hidenn_td",
            "hidenn_pcg": "hidenn_pcg",
            "c_hidenn_td": "hidenn_td",
            "hybrid_pgd_pcg": "hidenn_pcg",
        }
        effective_solver: Literal["fem_3d", "hidenn_td", "hidenn_pcg"]
        if solver_mode == "auto":
            effective_solver = "fem_3d" if mesh.n_dof < 25_000 else "hidenn_pcg"
        elif solver_mode in _SOLVER_ALIASES:
            effective_solver = _SOLVER_ALIASES[solver_mode]
        else:
            raise ValueError(f"Unsupported solver_mode={solver_mode!r}")
        if use_chidenn and effective_solver == "fem_3d":
            effective_solver = "hidenn_pcg"

        use_pgd_td = effective_solver == "hidenn_td"
        use_hybrid_td = effective_solver == "hidenn_pcg"
        p1_finish_active = bool(chidenn_p1_finish and use_chidenn and total_iters >= 10)
        p1_finish_start = total_iters - max(4, total_iters // 4) if p1_finish_active else total_iters + 1
        p1_switched = False
        td_solver_p2: CHiDeNNTDSolver3D | None = (
            CHiDeNNTDSolver3D(
                nx=mesh.nx,
                ny=mesh.ny,
                nz=mesh.nz,
                Lx=mesh.Lx,
                Ly=mesh.Ly,
                Lz=mesh.Lz,
                E0=mesh.E0,
                nu=mesh.nu,
                use_chidenn=bool(use_chidenn),
            )
            if (use_pgd_td or use_hybrid_td or use_chidenn)
            else None
        )
        td_solver: CHiDeNNTDSolver3D | None = td_solver_p2
        td_solver_p1: CHiDeNNTDSolver3D | None = None
        last_cp_rel_err: float | None = None
        last_cp_rank: int | None = None
        last_pgd_modes: int | None = None
        last_pcg_iters: int = 0
        last_backfit_accepted: int = 0
        last_mode_accel_ratio: float | None = None
        last_deg_pairs: list[tuple[int, int]] = []
        last_time_backend_used: str | None = None
        last_revolve_recomp: int = 0
        last_revolve_mem_saved: float = 0.0
        fixed_ks_scales: dict[str, float] = {}
        prev_u_cache: dict[str, np.ndarray] = {}

        def _eval_beyond_esl(
            rho_field_3d: np.ndarray,
            solver_cases_cur: list[dict[str, Any]],
            total_w_cur: float,
        ) -> tuple[float, np.ndarray, np.ndarray, float, dict[str, float], Any, Any, list[np.ndarray], list[dict[str, np.ndarray] | None]]:
            """Evaluate exact Beyond-ESL transient adjoint objective & gradient (plus optional static cases)."""
            nonlocal last_mode_accel_ratio, last_deg_pairs, last_time_backend_used
            nonlocal last_revolve_recomp, last_revolve_mem_saved, daf_val

            K_loc = mesh.assemble_K(rho_field_3d, penal=penal)
            K_ff_loc = K_loc[free_dofs][:, free_dofs].tocsc()
            lu_loc = splu(K_ff_loc)

            rf = rho_field_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)

            dyn_cases = [lc for lc in self.loadcases if isinstance(lc, DynamicMBDLoadCase)]
            static_cases = [c for c in solver_cases_cur if c["kind"] != "spcd" and c.get("inertia_kinematics") is None]
            all_weights = [float(lc.weight) for lc in dyn_cases] + [float(c["weight"]) for c in static_cases]
            w_sum = max(sum(all_weights), 1e-18)

            obj_total = 0.0
            grad_total = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
            cc_map: dict[str, float] = {}
            max_daf_cur = 1.0

            for lc in dyn_cases:
                w_lc = float(lc.weight) / w_sum
                if dynamic_method == "modal_adjoint":
                    m_cfg = modal_adjoint_config or ModalTransientAdjointConfig(
                        n_modes=max(esl_n_modes, 18),
                        damping_zeta=lc.damping_zeta,
                        include_inertia=lc.include_inertia,
                        warn_mode_accel_ratio=1.0,
                    )
                    if m_cfg.objective in ("ks_peak_energy", "ks_peak_disp") and m_cfg.ks_scale_ref is None:
                        if lc.name not in fixed_ks_scales:
                            probe = evaluate_modal_transient_objective_and_grad(
                                mesh,
                                rho_field_3d,
                                self.load_nodes,
                                self.fixed_nodes,
                                lc.timeseries,
                                replace(m_cfg, ks_scale_ref=1.0),
                                fixed_dofs=fixed_dofs,
                                load_scale=lc.load_scale,
                                penal=penal,
                                K_ff=K_ff_loc,
                                lu_ff=lu_loc,
                            )
                            fixed_ks_scales[lc.name] = max(probe.U_dyn_max if m_cfg.objective == "ks_peak_energy" else abs(probe.objective_value), 1e-6)
                        m_cfg = replace(m_cfg, ks_scale_ref=fixed_ks_scales[lc.name])
                    m_res = evaluate_modal_transient_objective_and_grad(
                        mesh,
                        rho_field_3d,
                        self.load_nodes,
                        self.fixed_nodes,
                        lc.timeseries,
                        m_cfg,
                        fixed_dofs=fixed_dofs,
                        load_scale=lc.load_scale,
                        penal=penal,
                        K_ff=K_ff_loc,
                        lu_ff=lu_loc,
                    )
                    obj_total += w_lc * m_res.objective_value
                    grad_total += w_lc * m_res.grad_rho_3d
                    cc_map[lc.name] = float(m_res.objective_value)
                    max_daf_cur = max(max_daf_cur, float(m_res.daf))
                    last_mode_accel_ratio = float(m_res.mode_accel_corr_ratio)
                    last_deg_pairs = list(m_res.deg_mode_pairs)
                    last_time_backend_used = m_res.time_backend_used
                else:
                    d_cfg = direct_adjoint_config or DirectTransientAdjointConfig(
                        damping_zeta=lc.damping_zeta,
                        include_inertia=lc.include_inertia,
                    )
                    if d_cfg.objective == "ks_peak_energy" and d_cfg.ks_scale_ref is None:
                        if lc.name not in fixed_ks_scales:
                            probe_d = evaluate_direct_transient_objective_and_grad(
                                mesh,
                                rho_field_3d,
                                self.load_nodes,
                                self.fixed_nodes,
                                lc.timeseries,
                                replace(d_cfg, ks_scale_ref=1.0),
                                fixed_dofs=fixed_dofs,
                                load_scale=lc.load_scale,
                                penal=penal,
                            )
                            fixed_ks_scales[lc.name] = max(probe_d.U_dyn_max, 1e-6)
                        d_cfg = replace(d_cfg, ks_scale_ref=fixed_ks_scales[lc.name])
                    d_res = evaluate_direct_transient_objective_and_grad(
                        mesh,
                        rho_field_3d,
                        self.load_nodes,
                        self.fixed_nodes,
                        lc.timeseries,
                        d_cfg,
                        fixed_dofs=fixed_dofs,
                        load_scale=lc.load_scale,
                        penal=penal,
                    )
                    obj_total += w_lc * d_res.objective_value
                    grad_total += w_lc * d_res.grad_rho_3d
                    cc_map[lc.name] = float(d_res.objective_value)
                    last_revolve_recomp = int(d_res.n_recomputations)
                    last_revolve_mem_saved = float(d_res.memory_saved_ratio)
                    last_time_backend_used = "direct_newmark"

            # Representative ESL static snapshot for stress-constraint/visualization energy & max_disp.
            u_list: list[np.ndarray] = []
            kin_list: list[dict[str, np.ndarray] | None] = []
            e_rep = np.zeros(mesh.n_elems, dtype=np.float64)
            md_rep = 0.0
            for cspec in solver_cases_cur:
                if cspec["kind"] == "spcd":
                    continue
                kin = cspec.get("inertia_kinematics")
                f_tot = (
                    cspec["f_base"] + compute_dalembert_nodal_forces(mesh, rho_field_3d, **kin)
                    if kin is not None
                    else cspec["f_base"]
                )
                u_v = np.zeros(mesh.n_dof, dtype=np.float64)
                u_v[free_dofs] = lu_loc.solve(f_tot[free_dofs])
                ue = u_v[edofs]
                ce = np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
                e_rep += (cspec["weight"] / max(total_w_cur, 1e-18)) * (E_el * ce)
                md_rep = max(md_rep, float(np.max(np.abs(u_v))))
                u_list.append(u_v)
                kin_list.append(kin)
                if kin is None:
                    w_sc = float(cspec["weight"]) / w_sum
                    c_sc = float(np.sum(E_el * ce))
                    obj_total += w_sc * c_sc
                    grad_total += w_sc * (-dE_dr * ce).reshape(mesh.nx, mesh.ny, mesh.nz)
                    cc_map[cspec["name"]] = c_sc

            daf_val = max_daf_cur
            return float(obj_total), grad_total, e_rep, md_rep, cc_map, K_ff_loc, lu_loc, u_list, kin_list

        def _eval_field(
            rho_field_3d: np.ndarray,
            solver_cases_cur: list[dict[str, Any]],
            total_w_cur: float,
        ) -> tuple[float, np.ndarray, np.ndarray, float, dict[str, float], Any, Any, list[np.ndarray], list[dict[str, np.ndarray] | None]]:
            nonlocal last_cp_rel_err, last_cp_rank, last_pgd_modes, last_pcg_iters, last_backfit_accepted
            nonlocal td_solver, td_solver_p1, p1_switched
            if p1_finish_active and global_it >= p1_finish_start and (not p1_switched):
                td_solver_p1 = CHiDeNNTDSolver3D(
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
                td_solver = td_solver_p1
                prev_u_cache.clear()
                p1_switched = True
            active_chidenn = bool(use_chidenn and (not p1_switched))
            has_spcd = any(c["kind"] == "spcd" for c in solver_cases_cur)
            need_fem = (not (use_pgd_td or use_hybrid_td)) or has_spcd or (use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None))
            K_loc = None
            K_ff_loc = None
            lu_loc = None
            if need_fem:
                K_loc = mesh.assemble_K(rho_field_3d, penal=penal)
                K_ff_loc = K_loc[free_dofs][:, free_dofs].tocsc()
                lu_loc = splu(K_ff_loc)

            rf = rho_field_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)
            E_3d = E_el.reshape(mesh.nx, mesh.ny, mesh.nz)

            op_td = None
            if (use_pgd_td or use_hybrid_td) and td_solver is not None:
                op_needed = use_pgd_td or (not prev_u_cache)
                if op_needed:
                    op_td = td_solver.build_separated_operator(
                        E_3d,
                        rank_rho=12,
                        max_rank=24,
                        adaptive_tol=0.05,
                        n_als_cp=15,
                    )
                    last_cp_rel_err = round(float(op_td.cp_rel_err), 5)
                    last_cp_rank = int(op_td.effective_rank or op_td.R)

            c_l: list[float] = []
            dc_l: list[np.ndarray] = []
            e_l: list[np.ndarray] = []
            u_list: list[np.ndarray] = []
            kin_list: list[dict[str, np.ndarray] | None] = []
            md = 0.0
            cc: dict[str, float] = {}
            for cspec in solver_cases_cur:
                kin = cspec.get("inertia_kinematics")
                if kin is not None:
                    f_tot = cspec["f_base"] + compute_dalembert_nodal_forces(mesh, rho_field_3d, **kin)
                else:
                    f_tot = cspec["f_base"]
                if cspec["kind"] == "spcd":
                    u, _ = solve_with_enforced_displacement(K_loc, f_tot, cspec["spcd_dofs"], cspec["spcd_vals"])
                elif use_pgd_td and td_solver is not None and op_td is not None:
                    pgd_sol = td_solver.solve_pure_pgd_als(
                        op_td,
                        f_tot,
                        max_modes=pgd_n_modes,
                        n_als=pgd_n_als,
                        pgd_tol=pgd_tol,
                        fixed_dofs=None if is_default_x0_fixed else fixed_dofs,
                        inn_enhanced=inn_enhanced,
                    )
                    u = pgd_sol.reconstruct_u_glob()
                    last_pgd_modes = int(pgd_sol.n_modes)
                    last_backfit_accepted = int(pgd_sol.backfit_accepted)
                elif use_hybrid_td and td_solver is not None:
                    u_prev_case = prev_u_cache.get(cspec["name"])
                    max_it_pcg = (300 if u_prev_case is not None else 500) if active_chidenn else 800
                    hyb_sol = td_solver.solve_hybrid_pgd_pcg(
                        E_3d,
                        f_tot,
                        op=op_td,
                        fixed_dofs=fixed_dofs,
                        inn_enhanced=inn_enhanced,
                        pgd_modes=min(pgd_n_modes, 6),
                        pgd_als=pgd_n_als,
                        pcg_tol=1e-5 if active_chidenn else 1e-6,
                        max_pcg_iter=max_it_pcg,
                        u_init=u_prev_case,
                    )
                    u = hyb_sol.reconstruct_u_glob()
                    prev_u_cache[cspec["name"]] = u
                    if hyb_sol.n_modes > 0:
                        last_pgd_modes = int(hyb_sol.n_modes)
                    last_pcg_iters = int(hyb_sol.pcg_iters)
                    last_backfit_accepted = int(hyb_sol.backfit_accepted)
                else:
                    u = np.zeros(mesh.n_dof, dtype=np.float64)
                    u[free_dofs] = lu_loc.solve(f_tot[free_dofs])
                md = max(md, float(np.max(np.abs(u))))
                if active_chidenn and td_solver is not None:
                    ce = td_solver.compute_element_strain_energies(
                        u.reshape(mesh.nnx, mesh.nny, mesh.nnz, 3)
                    ).ravel()
                else:
                    ue = u[edofs]
                    ce = np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
                c_val = float(np.sum(E_el * ce))
                dc_case = -dE_dr * ce
                if include_inertia_sensitivity and kin is not None:
                    dc_case = dc_case + 2.0 * compute_dalembert_sensitivity_u_dot_df(
                        mesh, rho_field_3d, u, **kin
                    )
                c_l.append(c_val)
                dc_l.append(dc_case)
                e_l.append(E_el * ce)
                u_list.append(u)
                kin_list.append(kin)
                cc[cspec["name"]] = c_val

            if aggregation == "ks_minmax" and len(c_l) > 1:
                c_arr = np.asarray(c_l, dtype=np.float64)
                c_scale = max(float(np.max(c_arr)), 1e-18)
                ks_val, ks_w = ks_aggregation_with_grad(c_arr / c_scale, kappa=ks_kappa)
                oc = ks_val * c_scale
                dcf = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_w, dc_l))
                eel = sum(float(w_k) * e_k for w_k, e_k in zip(ks_w, e_l))
            else:
                weights = [c["weight"] / total_w_cur for c in solver_cases_cur]
                oc = sum(w * c for w, c in zip(weights, c_l))
                dcf = sum(w * dc for w, dc in zip(weights, dc_l))
                eel = sum(w * ek for w, ek in zip(weights, e_l))
            return float(oc), dcf.reshape(mesh.nx, mesh.ny, mesh.nz), eel, md, cc, K_ff_loc, lu_loc, u_list, kin_list

        outer_esl_history: list[OuterESLCycleRecord] = []
        prev_modal_corr: dict[str, np.ndarray] | None = None
        prev_f_stack: np.ndarray | None = None
        prev_rho_phys: np.ndarray | None = None
        rho_phys = rho.copy()
        global_it = 0
        nlopt_total_evals = 0
        last_freq_g: float | None = None
        last_stress_g: float | None = None
        last_sigma_pn: float | None = None
        solver_cases: list[dict[str, Any]] = []
        extracted_records: list[dict[str, Any]] = []
        rbe_err = 0.0
        daf_val = 1.0
        ts_preview: dict[str, Any] = {"t_ms": [0.0], "Fx": [0.0], "Fz": [0.0], "My_Nm": [0.0], "esl_t_ms": []}
        nonvoid_mask = ~self.void_mask
        n_nonvoid = max(int(np.sum(nonvoid_mask)), 1)
        dg_vol_phys = np.where(nonvoid_mask, 1.0 / n_nonvoid, 0.0).astype(np.float64)

        for outer_m, n_inner in enumerate(cycle_counts):
            if n_inner <= 0:
                continue
            rho_cur_phys = _project_rho_preview(rho, global_it)
            if (not use_beyond_esl) or outer_m == 0:
                solver_cases, extracted_records, rbe_err, daf_val, ts_preview, esl_diag = self._compile_solver_cases(
                    vol_frac,
                    rho_current=rho_cur_phys,
                    penal=penal,
                    esl_n_modes=esl_n_modes,
                    prev_modal_corr=prev_modal_corr,
                    esl_damping=esl_damping if outer_m >= 1 else 1.0,
                )
                prev_modal_corr = esl_diag["modal_corr_map"]
            total_w = sum(c["weight"] for c in solver_cases)
            eval_fn = _eval_beyond_esl if use_beyond_esl else _eval_field

            cur_f_stack = esl_diag["f_esl_stack"]
            if prev_f_stack is None or cur_f_stack is None:
                esl_rel_change: float | None = None
            elif prev_f_stack.shape != cur_f_stack.shape:
                esl_rel_change = 1.0
            else:
                esl_rel_change = float(
                    np.linalg.norm(cur_f_stack - prev_f_stack) / max(float(np.linalg.norm(cur_f_stack)), 1e-12)
                )
            prev_f_stack = None if cur_f_stack is None else cur_f_stack.copy()

            if prev_rho_phys is None:
                rho_rel_change: float | None = None
            else:
                rho_rel_change = float(
                    np.linalg.norm(rho_cur_phys - prev_rho_phys) / max(float(np.linalg.norm(rho_cur_phys)), 1e-12)
                )
            prev_rho_phys = rho_cur_phys.copy()

            cycle_start_it = global_it
            if use_nlopt:
                if not reg.enable_beta_continuation:
                    beta_stage = reg.beta_init
                elif n_outer == 1:
                    if use_beyond_esl and warm_start_rho is not None:
                        beta_stage = float(min(reg.beta_max, 8.0))
                    else:
                        beta_stage = float(min(reg.beta_max, 4.0))
                else:
                    beta_hi = float(min(reg.beta_max, 8.0))
                    beta_stage = float(reg.beta_init * ((beta_hi / reg.beta_init) ** (outer_m / max(n_outer - 1, 1))))

                cache: dict[str, Any] = {"key": None, "state": None}
                c_scale_box: dict[str, float] = {"val": 0.0}
                des_idx_count = int(np.sum(design_mask))
                x0 = np.clip(rho[design_mask].astype(np.float64), 1e-3, 1.0)
                lb = np.full(des_idx_count, 1e-3, dtype=np.float64)
                ub = np.ones(des_idx_count, dtype=np.float64)

                def _preview_phys_vol(x_vec: np.ndarray, _beta_stage: float = beta_stage) -> float:
                    rho_tmp = np.full((mesh.nx, mesh.ny, mesh.nz), 1e-3, dtype=np.float64)
                    rho_tmp[design_mask] = np.clip(x_vec, 1e-3, 1.0)
                    rho_tmp[self.non_design_mask] = 1.0
                    rho_tmp[self.void_mask] = 1e-3
                    rt_t = helmholtz.forward(rho_tmp) if reg.enable_helmholtz_filter else rho_tmp
                    if sym != "none":
                        rt_t = apply_symmetry_3d(rt_t, mode=sym)
                    if proc == "single_draw":
                        rt_t = apply_single_draw_3d(rt_t, axis=2)
                    elif proc == "split_draw":
                        rt_t = apply_split_draw_3d(rt_t, axis=2)
                    elif proc == "radial_draw":
                        rt_t = apply_radial_draw_3d(rt_t, axis=0)
                    elif proc == "extrusion":
                        rt_t = apply_extrusion_3d(rt_t, axis=1)
                    elif proc == "am_overhang":
                        rt_t = apply_am_overhang_filter_3d(rt_t, build_axis=2)
                    if reg.enable_robust_projection:
                        rp_t, _ = robust_three_field_projections(
                            rt_t,
                            beta=_beta_stage,
                            eta_eroded=reg.eta_eroded,
                            eta_intermediate=reg.eta_intermediate,
                            eta_dilated=reg.eta_dilated,
                        )["intermediate"]
                    elif reg.enable_heaviside_projection:
                        eta_t = (
                            volume_preserving_eta(rt_t, beta=_beta_stage, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rp_t, _ = heaviside_project_with_deriv(rt_t, beta=_beta_stage, eta=eta_t)
                    else:
                        rp_t = rt_t
                    rp_t = np.clip(rp_t, 1e-3, 1.0)
                    rp_t[self.non_design_mask] = 1.0
                    rp_t[self.void_mask] = 1e-3
                    return float(np.mean(rp_t[nonvoid_mask]))

                # Ensure NLopt starts strictly volume-feasible (especially with large non-design hubs)
                if outer_m == 0 and warm_start_rho is None and _preview_phys_vol(x0) > vol_frac - 1e-4:
                    lo_s, hi_s = 0.02, 0.99
                    for _ in range(25):
                        mid_s = 0.5 * (lo_s + hi_s)
                        if _preview_phys_vol(np.full(des_idx_count, mid_s, dtype=np.float64)) > vol_frac - 1e-4:
                            hi_s = mid_s
                        else:
                            lo_s = mid_s
                    x0 = np.full(des_idx_count, lo_s, dtype=np.float64)
                    rho[design_mask] = x0
                elif _preview_phys_vol(x0) > vol_frac - 1e-4:
                    lo_d, hi_d = 0.0, 0.99
                    for _ in range(25):
                        mid_d = 0.5 * (lo_d + hi_d)
                        if _preview_phys_vol(np.clip(x0 - mid_d, 1e-3, 1.0)) > vol_frac - 1e-4:
                            lo_d = mid_d
                        else:
                            hi_d = mid_d
                    x0 = np.clip(x0 - hi_d, 1e-3, 1.0)
                    rho[design_mask] = x0

                def _forward_and_eval(
                    x_in: np.ndarray,
                    _beta_stage: float = beta_stage,
                    _cache: dict[str, Any] = cache,
                    _eval_fn: Any = eval_fn,
                    _solver_cases: list[dict[str, Any]] = solver_cases,
                    _total_w: float = total_w,
                    _elem_energy_init: np.ndarray = elem_energy,
                ) -> dict[str, Any]:
                    nonlocal rho_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final
                    key = x_in.tobytes()
                    if _cache["key"] == key and _cache["state"] is not None:
                        return _cache["state"]

                    rho_full = np.full((mesh.nx, mesh.ny, mesh.nz), 1e-3, dtype=np.float64)
                    rho_full[design_mask] = np.clip(x_in, 1e-3, 1.0)
                    rho_full[self.non_design_mask] = 1.0
                    rho_full[self.void_mask] = 1e-3

                    rt = helmholtz.forward(rho_full) if reg.enable_helmholtz_filter else rho_full.copy()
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

                    if reg.enable_robust_projection:
                        fields = robust_three_field_projections(
                            rt,
                            beta=_beta_stage,
                            eta_eroded=reg.eta_eroded,
                            eta_intermediate=reg.eta_intermediate,
                            eta_dilated=reg.eta_dilated,
                        )
                        r_objs: list[float] = []
                        r_dcs_t: list[np.ndarray] = []
                        rp_mid = np.zeros_like(rt)
                        drp_mid = np.ones_like(rt)
                        eel_m = _elem_energy_init
                        md_m = 0.0
                        cc_m: dict[str, float] = {}
                        kff_m = None
                        lu_m = None
                        u_l_m: list[np.ndarray] = []
                        kin_l_m: list[dict[str, np.ndarray] | None] = []
                        for fname in ("eroded", "intermediate", "dilated"):
                            rf_raw, drf_3d = fields[fname]
                            rf_3d = np.clip(rf_raw, 1e-3, 1.0)
                            drf_3d[(rf_raw <= 1e-3) | (rf_raw >= 1.0)] = 0.0
                            rf_3d[self.non_design_mask] = 1.0
                            rf_3d[self.void_mask] = 1e-3
                            drf_3d[self.non_design_mask | self.void_mask] = 0.0
                            oc_f, dc_f, eel_f, md_f, cc_f, kff_f, lu_f, ul_f, kl_f = _eval_fn(
                                rf_3d, _solver_cases, _total_w
                            )
                            r_objs.append(oc_f)
                            r_dcs_t.append(dc_f * drf_3d)
                            if fname == "intermediate":
                                rp_mid, drp_mid = rf_3d, drf_3d
                                eel_m, md_m, cc_m = eel_f, md_f, cc_f
                                kff_m, lu_m, u_l_m, kin_l_m = kff_f, lu_f, ul_f, kl_f
                        r_arr = np.asarray(r_objs, dtype=np.float64)
                        r_scale = max(float(np.max(r_arr)), 1e-18)
                        ks_r, ks_rw = ks_aggregation_with_grad(r_arr / r_scale, kappa=reg.robust_ks_kappa)
                        oc_val = float(ks_r * r_scale)
                        dc_t_override = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_rw, r_dcs_t))
                        st = {
                            "rho_phys": rp_mid, "drho_bar": drp_mid, "obj_c": oc_val,
                            "dc_phys": None, "dc_tilde_override": dc_t_override,
                            "elem_energy": eel_m, "max_disp": md_m, "case_comp": cc_m,
                            "K_ff": kff_m, "lu_ff": lu_m, "u_list": u_l_m, "kin_list": kin_l_m,
                        }
                    elif reg.enable_heaviside_projection:
                        eta_eff = (
                            volume_preserving_eta(rt, beta=_beta_stage, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rp_raw, drp_3d = heaviside_project_with_deriv(rt, beta=_beta_stage, eta=eta_eff)
                        rp_3d = np.clip(rp_raw, 1e-3, 1.0)
                        drp_3d[(rp_raw <= 1e-3) | (rp_raw >= 1.0)] = 0.0
                        rp_3d[self.non_design_mask] = 1.0
                        rp_3d[self.void_mask] = 1e-3
                        drp_3d[self.non_design_mask | self.void_mask] = 0.0
                        oc_val, dc_p, eel_v, md_v, cc_v, kff_v, lu_v, ul_v, kl_v = _eval_fn(
                            rp_3d, _solver_cases, _total_w
                        )
                        st = {
                            "rho_phys": rp_3d, "drho_bar": drp_3d, "obj_c": oc_val,
                            "dc_phys": dc_p, "dc_tilde_override": None,
                            "elem_energy": eel_v, "max_disp": md_v, "case_comp": cc_v,
                            "K_ff": kff_v, "lu_ff": lu_v, "u_list": ul_v, "kin_list": kl_v,
                        }
                    else:
                        rp_3d = np.clip(rt, 1e-3, 1.0)
                        drp_3d = np.ones_like(rt)
                        drp_3d[(rt <= 1e-3) | (rt >= 1.0)] = 0.0
                        rp_3d[self.non_design_mask] = 1.0
                        rp_3d[self.void_mask] = 1e-3
                        drp_3d[self.non_design_mask | self.void_mask] = 0.0
                        oc_val, dc_p, eel_v, md_v, cc_v, kff_v, lu_v, ul_v, kl_v = _eval_fn(
                            rp_3d, _solver_cases, _total_w
                        )
                        st = {
                            "rho_phys": rp_3d, "drho_bar": drp_3d, "obj_c": oc_val,
                            "dc_phys": dc_p, "dc_tilde_override": None,
                            "elem_energy": eel_v, "max_disp": md_v, "case_comp": cc_v,
                            "K_ff": kff_v, "lu_ff": lu_v, "u_list": ul_v, "kin_list": kl_v,
                        }

                    _cache["key"] = key
                    _cache["state"] = st
                    return st

                def _pullback_tilde(dg_t: np.ndarray) -> np.ndarray:
                    out = dg_t.copy()
                    if sym != "none":
                        out = apply_symmetry_3d(out, mode=sym)
                    if proc == "extrusion":
                        out = apply_extrusion_3d(out, axis=1)
                    out = helmholtz.adjoint(out) if reg.enable_helmholtz_filter else out
                    return out[design_mask].astype(np.float64)

                def _pullback_phys(dg_phys: np.ndarray, drho_bar_arr: np.ndarray) -> np.ndarray:
                    return _pullback_tilde(dg_phys * drho_bar_arr)

                def _obj_fn(x_in: np.ndarray, _c_scale_box: dict[str, float] = c_scale_box) -> tuple[float, np.ndarray]:
                    st = _forward_and_eval(x_in)
                    oc_val = float(st["obj_c"])
                    if _c_scale_box["val"] <= 0.0:
                        _c_scale_box["val"] = max(oc_val, 1e-12)
                    comp_history.append(oc_val)
                    if st["dc_tilde_override"] is not None:
                        g_vec = _pullback_tilde(st["dc_tilde_override"]) / _c_scale_box["val"]
                    else:
                        g_vec = _pullback_phys(st["dc_phys"], st["drho_bar"]) / _c_scale_box["val"]
                    return oc_val / _c_scale_box["val"], g_vec

                def _vol_fn(x_in: np.ndarray) -> tuple[float, np.ndarray]:
                    st = _forward_and_eval(x_in)
                    g_val = float(np.mean(st["rho_phys"][nonvoid_mask]) - vol_frac)
                    return g_val, _pullback_phys(dg_vol_phys, st["drho_bar"])

                ineq_list = [_vol_fn]
                if min_freq_hz is not None:
                    def _freq_fn(x_in: np.ndarray) -> tuple[float, np.ndarray]:
                        st = _forward_and_eval(x_in)
                        gf, dgf, _, _ = evaluate_eigenfreq_constraint(
                            mesh,
                            st["rho_phys"],
                            free_dofs,
                            edofs,
                            float(min_freq_hz),
                            penal=penal,
                            n_modes=freq_n_modes,
                            ks_kappa=freq_ks_kappa,
                            K_ff=st["K_ff"],
                            lu_ff=st["lu_ff"],
                        )
                        return gf, _pullback_phys(dgf, st["drho_bar"])
                    ineq_list.append(_freq_fn)

                if max_stress_mpa is not None:
                    def _stress_fn(x_in: np.ndarray) -> tuple[float, np.ndarray]:
                        st = _forward_and_eval(x_in)
                        gs, dgs, _, _ = evaluate_pnorm_stress_constraint(
                            mesh,
                            st["rho_phys"],
                            free_dofs,
                            edofs,
                            st["lu_ff"],
                            st["u_list"],
                            st["kin_list"],
                            float(max_stress_mpa),
                            active_mask=nonvoid_mask,
                            penal=penal,
                            p_norm=stress_p_norm,
                            q_relax=stress_q_relax,
                            include_inertia_sensitivity=include_inertia_sensitivity,
                        )
                        return gs, _pullback_phys(dgs, st["drho_bar"])
                    ineq_list.append(_stress_fn)

                algo_name = "LD_CCSAQ" if optimizer_eff == "nlopt_ccsaq" else "LD_MMA"
                opt_nl = NLoptMMAOptimizer(
                    n_vars=des_idx_count,
                    algorithm=algo_name,
                    maxeval=max(1, n_inner),
                    xtol_rel=nlopt_xtol_rel,
                    ftol_rel=nlopt_ftol_rel,
                )
                x_opt = opt_nl.optimize(x0, lb, ub, _obj_fn, ineq_list)
                nlopt_total_evals += opt_nl.last_eval_count
                rho[design_mask] = np.clip(x_opt, 1e-3, 1.0)
                rho[self.non_design_mask] = 1.0
                rho[self.void_mask] = 1e-3

                st_final = _forward_and_eval(rho[design_mask])
                rho_phys = st_final["rho_phys"]
                elem_energy = st_final["elem_energy"]
                max_disp_mm = st_final["max_disp"]
                case_compliances = st_final["case_comp"]
                K_final = st_final["K_ff"]
                lu_final = st_final["lu_ff"]
                final_obj_c = float(st_final["obj_c"])
                if not comp_history or abs(comp_history[-1] - final_obj_c) > 1e-9:
                    comp_history.append(final_obj_c)
                if min_freq_hz is not None:
                    last_freq_g, _, _, _ = evaluate_eigenfreq_constraint(
                        mesh, rho_phys, free_dofs, edofs, float(min_freq_hz),
                        penal=penal, n_modes=freq_n_modes, ks_kappa=freq_ks_kappa,
                        K_ff=K_final, lu_ff=lu_final,
                    )
                if max_stress_mpa is not None:
                    last_stress_g, _, last_sigma_pn, _ = evaluate_pnorm_stress_constraint(
                        mesh, rho_phys, free_dofs, edofs, lu_final,
                        st_final["u_list"], st_final["kin_list"], float(max_stress_mpa),
                        active_mask=nonvoid_mask, penal=penal, p_norm=stress_p_norm, q_relax=stress_q_relax,
                        include_inertia_sensitivity=include_inertia_sensitivity,
                    )
                global_it += n_inner
            else:
                for it in range(n_inner):
                    rho_tilde = helmholtz.forward(rho) if reg.enable_helmholtz_filter else rho.copy()
                    if sym != "none":
                        rho_tilde = apply_symmetry_3d(rho_tilde, mode=sym)
                    if proc == "single_draw":
                        rho_tilde = apply_single_draw_3d(rho_tilde, axis=2)
                    elif proc == "split_draw":
                        rho_tilde = apply_split_draw_3d(rho_tilde, axis=2)
                    elif proc == "radial_draw":
                        rho_tilde = apply_radial_draw_3d(rho_tilde, axis=0)
                    elif proc == "extrusion":
                        rho_tilde = apply_extrusion_3d(rho_tilde, axis=1)
                    elif proc == "am_overhang":
                        rho_tilde = apply_am_overhang_filter_3d(rho_tilde, build_axis=2)

                    beta = (
                        beta_continuation_value(global_it, total_iters, beta_min=reg.beta_init, beta_max=reg.beta_max)
                        if reg.enable_beta_continuation
                        else reg.beta_init
                    )

                    if reg.enable_robust_projection:
                        fields = robust_three_field_projections(
                            rho_tilde,
                            beta=beta,
                            eta_eroded=reg.eta_eroded,
                            eta_intermediate=reg.eta_intermediate,
                            eta_dilated=reg.eta_dilated,
                        )
                        r_objs = []
                        r_dcs_tilde = []
                        drho_bar_vol = np.ones_like(rho_tilde)
                        for fname in ("eroded", "intermediate", "dilated"):
                            rf_3d, drf_3d = fields[fname]
                            rf_3d = np.clip(rf_3d, 1e-3, 1.0)
                            rf_3d[self.non_design_mask] = 1.0
                            rf_3d[self.void_mask] = 1e-3
                            drf_3d[self.non_design_mask | self.void_mask] = 0.0
                            oc_f, dc_f, eel_f, md_f, cc_f, kff_f, lu_f, _, _ = _eval_field(
                                rf_3d, solver_cases, total_w
                            )
                            r_objs.append(oc_f)
                            r_dcs_tilde.append(dc_f * drf_3d)
                            if fname == "intermediate":
                                rho_phys = rf_3d
                                drho_bar_vol = drf_3d
                                elem_energy, max_disp_mm, case_compliances = eel_f, md_f, cc_f
                                K_final, lu_final = kff_f, lu_f
                        r_arr = np.asarray(r_objs, dtype=np.float64)
                        r_scale = max(float(np.max(r_arr)), 1e-18)
                        ks_r, ks_rw = ks_aggregation_with_grad(r_arr / r_scale, kappa=reg.robust_ks_kappa)
                        obj_c = ks_r * r_scale
                        dc_tilde = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_rw, r_dcs_tilde))
                        eta_oc = reg.eta_intermediate
                    elif reg.enable_heaviside_projection:
                        eta_eff = (
                            volume_preserving_eta(rho_tilde, beta=beta, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rho_phys, drho_bar = heaviside_project_with_deriv(rho_tilde, beta=beta, eta=eta_eff)
                        rho_phys = np.clip(rho_phys, 1e-3, 1.0)
                        rho_phys[self.non_design_mask] = 1.0
                        rho_phys[self.void_mask] = 1e-3
                        drho_bar[self.non_design_mask | self.void_mask] = 0.0
                        obj_c, dc_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final, _, _ = _eval_field(
                            rho_phys, solver_cases, total_w
                        )
                        dc_tilde = dc_phys * drho_bar
                        drho_bar_vol = drho_bar
                        eta_oc = eta_eff
                    else:
                        rho_phys = np.clip(rho_tilde, 1e-3, 1.0)
                        rho_phys[self.non_design_mask] = 1.0
                        rho_phys[self.void_mask] = 1e-3
                        obj_c, dc_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final, _, _ = _eval_field(
                            rho_phys, solver_cases, total_w
                        )
                        dc_tilde = dc_phys
                        drho_bar_vol = np.ones_like(rho_phys)
                        eta_oc = reg.eta_projection

                    comp_history.append(float(obj_c))
                    dc_3d = helmholtz.adjoint(dc_tilde) if reg.enable_helmholtz_filter else dc_tilde
                    dc_3d[self.void_mask] = 0.0
                    if (
                        (reg.enable_heaviside_projection or reg.enable_robust_projection)
                        and (not reg.enable_volume_preserving_eta)
                    ):
                        def _oc_project(cand_rho: np.ndarray, _beta: float = beta, _eta: float = eta_oc) -> np.ndarray:
                            rt_c = helmholtz.forward(cand_rho) if reg.enable_helmholtz_filter else cand_rho.copy()
                            if sym != "none":
                                rt_c = apply_symmetry_3d(rt_c, mode=sym)
                            if proc == "single_draw":
                                rt_c = apply_single_draw_3d(rt_c, axis=2)
                            elif proc == "split_draw":
                                rt_c = apply_split_draw_3d(rt_c, axis=2)
                            elif proc == "radial_draw":
                                rt_c = apply_radial_draw_3d(rt_c, axis=0)
                            elif proc == "extrusion":
                                rt_c = apply_extrusion_3d(rt_c, axis=1)
                            elif proc == "am_overhang":
                                rt_c = apply_am_overhang_filter_3d(rt_c, build_axis=2)
                            rp_c, _ = heaviside_project_with_deriv(rt_c, beta=_beta, eta=_eta)
                            rp_c = np.clip(rp_c, 1e-3, 1.0)
                            rp_c[self.non_design_mask] = 1.0
                            rp_c[self.void_mask] = 1e-3
                            return rp_c

                        dv_t = dg_vol_phys * drho_bar_vol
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
                            project_fn=_oc_project,
                            non_design_mask=self.non_design_mask,
                            void_mask=self.void_mask,
                            move=0.18,
                        )
                        rho[self.void_mask] = 1e-3
                        if it == n_inner - 1:
                            rho_phys = _oc_project(rho)
                            (
                                obj_c_post,
                                _,
                                elem_energy,
                                max_disp_mm,
                                case_compliances,
                                K_final,
                                lu_final,
                                _,
                                _,
                            ) = _eval_field(rho_phys, solver_cases, total_w)
                            comp_history[-1] = float(obj_c_post)
                    else:
                        rho = oc_update_step(rho, dc_3d, vol_frac=vol_frac, non_design_mask=self.non_design_mask, move=0.18)
                        rho[self.void_mask] = 1e-3
                    global_it += 1

            if esl_diag["modal_freqs_hz"]:
                cycle_f1 = float(esl_diag["modal_freqs_hz"][0])
            elif K_final is not None and lu_final is not None:
                cycle_f1 = _estimate_f1_hz_rayleigh(K_final, mesh.lumped_mass_vector(rho_phys)[free_dofs], lu_final)
            else:
                k_tmp_c = mesh.assemble_K(rho_phys, penal=penal)[free_dofs][:, free_dofs].tocsc()
                lu_tmp_c = splu(k_tmp_c)
                cycle_f1 = _estimate_f1_hz_rayleigh(k_tmp_c, mesh.lumped_mass_vector(rho_phys)[free_dofs], lu_tmp_c)
            outer_esl_history.append(
                OuterESLCycleRecord(
                    outer_cycle=outer_m,
                    global_iter_start=cycle_start_it,
                    n_inner_iters=n_inner,
                    f1_hz=round(cycle_f1, 3),
                    daf=round(float(daf_val), 4),
                    esl_times_ms=list(esl_diag["esl_times_ms"]),
                    esl_rel_change=None if esl_rel_change is None else round(esl_rel_change, 5),
                    rho_rel_change=None if rho_rel_change is None else round(rho_rel_change, 5),
                    final_compliance_Nmm=round(float(comp_history[-1]), 3),
                )
            )
            if (
                has_dynamic
                and (not use_beyond_esl)
                and outer_m >= 1
                and esl_rel_change is not None
                and rho_rel_change is not None
                and esl_rel_change < esl_tol
                and rho_rel_change < esl_tol
            ):
                break

        cp_rel_err: float | None = last_cp_rel_err
        if effective_solver == "hidenn_td" and cp_rel_err is None:
            td = CHiDeNNTDSolver3D(nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=bool(use_chidenn))
            E_3d = E_min + (rho_phys**penal) * (mesh.E0 - E_min)
            op = td.build_separated_operator(E_3d, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
            cp_rel_err = round(float(op.cp_rel_err), 5)
            last_cp_rank = int(op.effective_rank or op.R)

        if K_final is None or lu_final is None:
            K_tmp = mesh.assemble_K(rho_phys, penal=penal)
            K_final = K_tmp[free_dofs][:, free_dofs].tocsc()
            lu_final = splu(K_final)

        m_vec = mesh.lumped_mass_vector(rho_phys)
        f1_hz = _estimate_f1_hz_rayleigh(K_final, m_vec[free_dofs], lu_final)
        hub_a_mask = np.any(np.isin(mesh.conn, self.fixed_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
        hub_b_mask = np.any(np.isin(mesh.conn, self.load_nodes), axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)
        conn_rep = check_and_clean_connectivity(
            rho_phys,
            solid_threshold=reg.connectivity_threshold,
            hub_a_mask=hub_a_mask,
            hub_b_mask=hub_b_mask,
        )
        cleaned = conn_rep.cleaned_rho if reg.enable_connectivity_gate else rho_phys.copy()
        actual_vf = float(np.mean(cleaned[~self.void_mask]))
        mass_g = float(np.sum(cleaned[~self.void_mask]) * mesh.elem_vol * (mesh.rho_mat * 1e6))

        audit_checks = [
            {"name": "6-DoF RBE 평형 오차", "status": "PASS" if rbe_err < 1e-7 else "WARN", "value": f"{rbe_err:.2e}", "criterion": "< 1e-7"},
            {
                "name": "3D 연결성 게이트",
                "status": "PASS" if (conn_rep.n_components_26 == 1 and conn_rep.hubs_connected_26) else "WARN",
                "value": f"26-conn {conn_rep.n_components_26} comp / 6-conn {conn_rep.n_components} comp (섬 {conn_rep.n_floating_voxels_removed}개 제거)",
                "criterion": "26-conn 1 comp & 허브 연결",
            },
            {"name": "체적비 수렴 정합", "status": "PASS" if abs(actual_vf - vol_frac) < 0.08 else "WARN", "value": f"{actual_vf*100:.1f}% (목표 {vol_frac*100:.0f}%)", "criterion": "±8% 이내"},
            {"name": "1차 고유진동수 / DAF", "status": "PASS" if f1_hz >= 40.0 else "WARN", "value": f"f1={f1_hz:.1f} Hz · DAF={daf_val:.2f}×", "criterion": "f1 >= 40 Hz"},
            {"name": "이진화도 (Sigmund M_nd)", "status": "PASS" if compute_grayness_mnd(rho_phys, (~self.void_mask) & (~self.non_design_mask)) < 25.0 else "WARN", "value": f"{compute_grayness_mnd(rho_phys, (~self.void_mask) & (~self.non_design_mask)):.1f}%", "criterion": "< 25% (0%=완전 0/1)"},
        ]
        load_arrows = [{"origin": self.arrow_origin, "force": c["arrow_vec"], "label": c["name"]} for c in solver_cases]

        return OptimizationResult(
            mesh=mesh,
            rho_3d=rho_phys,
            cleaned_rho_3d=cleaned,
            elem_energy_3d=elem_energy.reshape(mesh.nx, mesh.ny, mesh.nz),
            void_mask=self.void_mask.copy(),
            compliance_history=comp_history,
            case_compliances=case_compliances,
            extracted_esl_loadcases=extracted_records,
            load_arrows=load_arrows,
            timeseries_preview=ts_preview,
            max_disp_mm=max_disp_mm,
            f1_hz=f1_hz,
            daf=daf_val,
            mass_g=mass_g,
            actual_vol_frac=actual_vf,
            rbe_equilibrium_err=rbe_err,
            connectivity=conn_rep,
            audit_checks=audit_checks,
            metadata={
                "aggregation": aggregation,
                "symmetry": sym,
                "process_constraint": proc,
                "solver_mode": solver_mode,
                "effective_solver": effective_solver,
                "effective_solver_mode": effective_solver,
                "inn_enhanced": bool(inn_enhanced),
                "use_chidenn": bool(use_chidenn),
                "chidenn_p1_finish": bool(chidenn_p1_finish),
                "filter_mode": "helmholtz" if reg.enable_helmholtz_filter else "none",
                "robust_projection": reg.enable_robust_projection,
                "regularization": reg.to_dict(),
                "grayness_mnd_pct": round(compute_grayness_mnd(rho_phys, (~self.void_mask) & (~self.non_design_mask)), 2),
                "cp_rel_err": cp_rel_err,
                "effective_cp_rank": last_cp_rank,
                "pgd_modes": last_pgd_modes,
                "pgd_pcg_iters": last_pcg_iters,
                "backfit_accepted": last_backfit_accepted,
                "active_device": self.compute_context.active_device,
                "active_backend": self.compute_context.active_backend,
                "kratos_available": is_kratos_available(),
                "include_inertia_sensitivity": bool(include_inertia_sensitivity),
                "dynamic_method": dynamic_method if has_dynamic else "static",
                "two_stage_esl_warmstart": bool(two_stage_esl_warmstart and stage1_iters_used > 0),
                "stage1_esl_iters": int(stage1_iters_used),
                "stage1_outer_esl_history": stage1_outer_history,
                "mode_accel_corr_ratio": last_mode_accel_ratio,
                "deg_mode_pairs": last_deg_pairs,
                "time_backend_used": last_time_backend_used,
                "revolve_recomputations": int(last_revolve_recomp),
                "revolve_memory_saved_ratio": round(float(last_revolve_mem_saved), 5),
                "outer_esl_history": [rec.to_dict() for rec in outer_esl_history],
                "constraints": {
                    "optimizer": optimizer_eff,
                    "nlopt_evals": int(nlopt_total_evals),
                    "vol_frac_target": float(vol_frac),
                    "vol_frac_actual_pre_clean": round(float(np.mean(rho_phys[nonvoid_mask])), 5),
                    "min_freq_hz": None if min_freq_hz is None else float(min_freq_hz),
                    "freq_constraint_val": None if last_freq_g is None else round(float(last_freq_g), 5),
                    "max_stress_mpa": None if max_stress_mpa is None else float(max_stress_mpa),
                    "sigma_pnorm_mpa": None if last_sigma_pn is None else round(float(last_sigma_pn), 3),
                    "stress_constraint_val": None if last_stress_g is None else round(float(last_stress_g), 5),
                },
            },
            fixed_nodes=self.fixed_nodes.copy(),
            load_nodes=self.load_nodes.copy(),
        )

    def check_gradients(
        self,
        vol_frac: float = 0.40,
        penal: float = 3.0,
        beta: float = 4.0,
        filter_radius_mm: float | None = None,
        n_samples: int = 5,
        eps: float = 1e-6,
        regularization: RegularizationConfig | None = None,
        include_inertia_sensitivity: bool = True,
        check_constraints: bool = False,
        min_freq_hz: float | None = None,
        max_stress_mpa: float | None = None,
        stress_p_norm: float = 8.0,
        stress_q_relax: float = 0.5,
        dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
        modal_adjoint_config: ModalTransientAdjointConfig | None = None,
        direct_adjoint_config: DirectTransientAdjointConfig | None = None,
    ) -> dict[str, Any]:
        """Verify analytical sensitivities (compliance or Beyond-ESL dynamic, plus optional constraints) against Central FD."""
        if dynamic_method not in ("esl", "modal_adjoint", "direct_adjoint"):
            raise ValueError(f"Unsupported dynamic_method={dynamic_method!r}")
        mesh = self.mesh
        rng = np.random.default_rng(42)
        rho0 = np.clip(vol_frac + 0.15 * rng.standard_normal((mesh.nx, mesh.ny, mesh.nz)), 0.15, 0.85)
        rho0[self.non_design_mask] = 1.0
        rho0[self.void_mask] = 1e-3

        dyn_cases_chk = [lc for lc in self.loadcases if isinstance(lc, DynamicMBDLoadCase)]
        use_beyond_chk = bool(dyn_cases_chk) and dynamic_method in ("modal_adjoint", "direct_adjoint")
        solver_cases, _, _, _, _, _ = self._compile_solver_cases(vol_frac, rho_current=rho0, penal=penal)
        force_cases = [c for c in solver_cases if c["kind"] != "spcd"]
        if not force_cases and not use_beyond_chk:
            raise ValueError("check_gradients currently requires at least one force/dynamic loadcase.")

        fixed_dofs = self._resolve_fixed_dofs()
        free_mask = np.ones(mesh.n_dof, dtype=bool)
        free_mask[fixed_dofs] = False
        free_dofs = np.flatnonzero(free_mask)
        edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
        for a in range(8):
            edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
            edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
            edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

        reg = regularization or self.regularization
        r_mm = (
            float(filter_radius_mm)
            if filter_radius_mm is not None
            else _default_filter_radius_mm(mesh, reg, self.mindim_voxels)
        )
        helm = HelmholtzFilter3D(mesh.nx, mesh.ny, mesh.nz, mesh.dx, mesh.dy, mesh.dz, radius_mm=r_mm)
        E_min = mesh.e_min_ratio * mesh.E0
        total_w = sum(c["weight"] for c in force_cases)
        nonvoid_mask = ~self.void_mask
        n_nonvoid = max(int(np.sum(nonvoid_mask)), 1)
        dg_vol_phys = np.where(nonvoid_mask, 1.0 / n_nonvoid, 0.0).astype(np.float64)

        def _eval_all(rho_in: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
            rt = helm.forward(rho_in) if reg.enable_helmholtz_filter else rho_in.copy()
            if reg.enable_heaviside_projection:
                rp_raw, drp = heaviside_project_with_deriv(rt, beta=beta, eta=reg.eta_projection)
            else:
                rp_raw, drp = rt.copy(), np.ones_like(rt)
            rp = np.clip(rp_raw, 1e-3, 1.0)
            drp[(rp_raw <= 1e-3) | (rp_raw >= 1.0)] = 0.0
            rp[self.non_design_mask] = 1.0
            rp[self.void_mask] = 1e-3
            drp[self.non_design_mask | self.void_mask] = 0.0

            K = mesh.assemble_K(rp, penal=penal)
            K_ff = K[free_dofs][:, free_dofs].tocsc()
            lu = splu(K_ff)
            rf = rp.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)

            obj = 0.0
            dc_phys_3d = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
            u_list: list[np.ndarray] = []
            kin_list: list[dict[str, np.ndarray] | None] = []
            if use_beyond_chk:
                static_only = [c for c in force_cases if c.get("inertia_kinematics") is None]
                w_all_chk = max(sum(float(lc.weight) for lc in dyn_cases_chk) + sum(float(c["weight"]) for c in static_only), 1e-18)
                for lc in dyn_cases_chk:
                    w_lc = float(lc.weight) / w_all_chk
                    if dynamic_method == "modal_adjoint":
                        mc = modal_adjoint_config or ModalTransientAdjointConfig(
                            n_modes=min(12, max(2, free_dofs.size - 2)),
                            damping_zeta=lc.damping_zeta,
                            include_inertia=lc.include_inertia,
                            warn_mode_accel_ratio=1.0,
                        )
                        mr = evaluate_modal_transient_objective_and_grad(
                            mesh, rp, self.load_nodes, self.fixed_nodes, lc.timeseries, mc,
                            fixed_dofs=fixed_dofs, load_scale=lc.load_scale, penal=penal, K_ff=K_ff, lu_ff=lu,
                        )
                        obj += w_lc * mr.objective_value
                        dc_phys_3d += w_lc * mr.grad_rho_3d
                    else:
                        dc_cfg = direct_adjoint_config or DirectTransientAdjointConfig(
                            damping_zeta=lc.damping_zeta,
                            include_inertia=lc.include_inertia,
                        )
                        dr = evaluate_direct_transient_objective_and_grad(
                            mesh, rp, self.load_nodes, self.fixed_nodes, lc.timeseries, dc_cfg,
                            fixed_dofs=fixed_dofs, load_scale=lc.load_scale, penal=penal,
                        )
                        obj += w_lc * dr.objective_value
                        dc_phys_3d += w_lc * dr.grad_rho_3d
                for cspec in static_only:
                    w = float(cspec["weight"]) / w_all_chk
                    u = np.zeros(mesh.n_dof, dtype=np.float64)
                    u[free_dofs] = lu.solve(cspec["f_base"][free_dofs])
                    ue = u[edofs]
                    ce = np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
                    obj += w * float(np.sum(E_el * ce))
                    dc_phys_3d += w * (-dE_dr * ce).reshape(mesh.nx, mesh.ny, mesh.nz)
                    u_list.append(u)
                    kin_list.append(None)
            else:
                for cspec in force_cases:
                    w = cspec["weight"] / total_w
                    kin = cspec.get("inertia_kinematics")
                    if kin is not None:
                        f_tot = cspec["f_base"] + compute_dalembert_nodal_forces(mesh, rp, **kin)
                    else:
                        f_tot = cspec["f_base"]
                    u = np.zeros(mesh.n_dof, dtype=np.float64)
                    u[free_dofs] = lu.solve(f_tot[free_dofs])
                    ue = u[edofs]
                    ce = np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
                    obj += w * float(np.sum(E_el * ce))
                    dc_case = -dE_dr * ce
                    if include_inertia_sensitivity and kin is not None:
                        dc_case = dc_case + 2.0 * compute_dalembert_sensitivity_u_dot_df(mesh, rp, u, **kin)
                    dc_phys_3d += (w * dc_case).reshape(mesh.nx, mesh.ny, mesh.nz)
                    u_list.append(u)
                    kin_list.append(kin)

            def _pb(g_p: np.ndarray) -> np.ndarray:
                gt = g_p * drp
                return helm.adjoint(gt) if reg.enable_helmholtz_filter else gt

            out: dict[str, tuple[float, np.ndarray]] = {"compliance": (obj, _pb(dc_phys_3d))}
            if check_constraints:
                out["volume"] = (float(np.mean(rp[nonvoid_mask]) - vol_frac), _pb(dg_vol_phys))
                if min_freq_hz is not None:
                    gf, dgf, _, _ = evaluate_eigenfreq_constraint(
                        mesh, rp, free_dofs, edofs, float(min_freq_hz), penal=penal, K_ff=K_ff, lu_ff=lu
                    )
                    out["eigenfreq"] = (gf, _pb(dgf))
                if max_stress_mpa is not None:
                    gs, dgs, _, _ = evaluate_pnorm_stress_constraint(
                        mesh, rp, free_dofs, edofs, lu, u_list, kin_list, float(max_stress_mpa),
                        active_mask=nonvoid_mask, penal=penal, p_norm=stress_p_norm, q_relax=stress_q_relax,
                        include_inertia_sensitivity=include_inertia_sensitivity,
                    )
                    out["pnorm_stress"] = (gs, _pb(dgs))
            return out

        base_eval = _eval_all(rho0)
        design_indices = np.argwhere((~self.void_mask) & (~self.non_design_mask))
        pick = design_indices[np.linspace(0, len(design_indices) - 1, min(n_samples, len(design_indices)), dtype=int)]
        samples = []
        max_rel_err = 0.0
        constraint_errs: dict[str, float] = {k: 0.0 for k in base_eval if k != "compliance"}

        for idx in pick:
            i, j, k = int(idx[0]), int(idx[1]), int(idx[2])
            rp_plus = rho0.copy()
            rp_plus[i, j, k] += eps
            rp_minus = rho0.copy()
            rp_minus[i, j, k] -= eps
            ep = _eval_all(rp_plus)
            em = _eval_all(rp_minus)

            g_fd = (ep["compliance"][0] - em["compliance"][0]) / (2.0 * eps)
            g_an = float(base_eval["compliance"][1][i, j, k])
            rel = abs(g_an - g_fd) / max(abs(g_fd), 1e-12)
            max_rel_err = max(max_rel_err, rel)
            samples.append({"ijk": [i, j, k], "analytical": g_an, "finite_diff": g_fd, "rel_err": rel})

            for cname, crel_prev in constraint_errs.items():
                cfd = (ep[cname][0] - em[cname][0]) / (2.0 * eps)
                can = float(base_eval[cname][1][i, j, k])
                crel = abs(can - cfd) / max(abs(cfd), 1e-12)
                constraint_errs[cname] = max(crel_prev, crel)

        overall_err = max([max_rel_err, *constraint_errs.values()])
        res: dict[str, Any] = {
            "passed": overall_err < 1e-4,
            "max_rel_err": overall_err,
            "compliance_max_rel_err": max_rel_err,
            "samples": samples,
        }
        if check_constraints:
            res["constraints"] = {
                cname: {"passed": err < 1e-4, "max_rel_err": err}
                for cname, err in constraint_errs.items()
            }
        return res

    def compare_static_vs_dynamic(
        self,
        dynamic_case: DynamicMBDLoadCase,
        vol_frac: float = 0.35,
        n_iter: int = 6,
        **solve_kwargs: Any,
    ) -> dict[str, Any]:
        """Run single Static Peak TO vs full Dynamic ESL TO on the same geometry and return side-by-side comparison."""
        ts = dynamic_case.timeseries
        i_peak = int(np.argmax(np.linalg.norm(ts.force_B, axis=1)))
        static_peak = ForceLoadCase(
            name=f"{dynamic_case.name}_StaticPeak",
            force_N=tuple((ts.force_B[i_peak] * dynamic_case.load_scale).tolist()),    # type: ignore[arg-type]
            moment_Nmm=tuple((ts.moment_B[i_peak] * dynamic_case.load_scale).tolist()), # type: ignore[arg-type]
        )

        saved_cases = list(self.loadcases.cases)
        try:
            self.loadcases.cases = [static_peak]
            res_static = self.solve(vol_frac=vol_frac, n_iter=n_iter, **solve_kwargs)
            self.loadcases.cases = [dynamic_case]
            res_dynamic = self.solve(vol_frac=vol_frac, n_iter=n_iter, **solve_kwargs)
        finally:
            self.loadcases.cases = saved_cases

        return {
            "static_peak_summary": res_static.summary(),
            "dynamic_esl_summary": res_dynamic.summary(),
            "static_result": res_static,
            "dynamic_result": res_dynamic,
            "daf": res_dynamic.daf,
        }

    def pareto_sweep(
        self,
        vol_fracs: Sequence[float] = (0.25, 0.35, 0.45),
        n_iter: int = 5,
        **solve_kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Warm-started mass vs compliance/frequency Pareto sweep across target volume fractions."""
        frontier: list[dict[str, Any]] = []
        prev_rho: np.ndarray | None = None
        for vf in sorted(vol_fracs, reverse=True):
            res = self.solve(vol_frac=float(vf), n_iter=n_iter, warm_start_rho=prev_rho, **solve_kwargs)
            prev_rho = res.rho_3d
            frontier.append({
                "vol_frac_target": float(vf),
                "mass_g": res.mass_g,
                "compliance_Nmm": res.compliance_history[-1],
                "max_disp_mm": res.max_disp_mm,
                "f1_hz": res.f1_hz,
            })
        return list(reversed(frontier))

    def polish_with_kratos(
        self,
        result: OptimizationResult,
        *,
        n_polish_iter: int = 3,
        gap_report: SurrogateGapReport | None = None,
        force: bool = False,
        solid_threshold: float = 0.45,
    ) -> OptimizationResult:
        """Run an automatic warm-started Kratos 10.4.4 polish pass when discrepancy exceeds threshold.

        Args:
            result: Previously solved ``OptimizationResult`` to inspect/polish.
            n_polish_iter: Number of Kratos-driven SIMP polish iterations.
            gap_report: Optional ``SurrogateGapReport``; if provided and
                ``requires_kratos_polish`` is ``False`` (with ``force=False``), polish is skipped.
            force: Force Kratos polish even if ``gap_report.requires_kratos_polish`` is ``False``.
            solid_threshold: Solid threshold passed to connectivity and stress stats.

        Returns:
            Updated ``OptimizationResult`` with ``metadata["kratos_polish"]`` recorded
            (preserving ``len(audit_checks) == 5``).
        """
        meta = dict(result.metadata)
        if gap_report is not None and (not gap_report.requires_kratos_polish) and (not force):
            meta["kratos_polish"] = {
                "triggered": False,
                "reason": "within_gap_threshold",
                "disp_gap_pct": float(gap_report.disp_gap_pct),
                "freq_gap_pct": float(gap_report.freq_gap_pct),
            }
            return replace(result, metadata=meta)

        target_vf = float(meta.get("vol_frac", result.actual_vol_frac))
        penal = float(meta.get("penal", 3.0))
        beta = float(self.regularization.beta_max)
        pre_c = float(result.compliance_history[-1])
        kres = run_kratos_polish_step(
            self,
            result.rho_3d,
            vol_frac=target_vf,
            n_polish_iter=n_polish_iter,
            penal=penal,
            beta=beta,
            solid_threshold=solid_threshold,
        )
        mesh = self.mesh
        mass_g = float(np.sum(kres.cleaned_rho_3d[~self.void_mask]) * mesh.elem_vol * (mesh.rho_mat * 1e6))
        meta["kratos_polish"] = {
            "triggered": True,
            "n_polish_iter": int(max(1, int(n_polish_iter))),
            "pre_compliance_Nmm": pre_c,
            "post_compliance_Nmm": float(kres.final_compliance_Nmm),
            "kratos_vm_p99_mpa": float(kres.vm_p99_mpa),
            "kratos_vm_max_mpa": float(kres.vm_max_mpa),
            "elapsed_s": float(kres.elapsed_s),
        }
        return replace(
            result,
            rho_3d=kres.rho_3d,
            cleaned_rho_3d=kres.cleaned_rho_3d,
            compliance_history=list(result.compliance_history) + list(kres.compliance_history),
            max_disp_mm=float(kres.max_disp_mm),
            mass_g=mass_g,
            actual_vol_frac=float(kres.actual_vol_frac),
            connectivity=kres.connectivity,
            metadata=meta,
        )
