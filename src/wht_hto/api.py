"""Complete High-Level Python Library API for WHT-HTO (Geometry, Multi-LoadCase, Solvers, Kratos, Pareto, Viz)."""
from __future__ import annotations

import base64
import json
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.backends.device_manager import ComputeContext, resolve_compute_context
from wht_hto.config import ComputeConfig, FrameworkConfig, ManufacturingConfig, MaterialConfig, load_config
from wht_hto.dynamics.direct_transient_adjoint import (
    DirectTransientAdjointConfig,
    evaluate_direct_transient_objective_and_grad,
)
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes, extract_design_dependent_esl
from wht_hto.dynamics.modal_transient_adjoint import (
    ModalTransientAdjointConfig,
    evaluate_modal_transient_objective_and_grad,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load, verify_nodal_resultant
from wht_hto.geometry.surface_mesh_io import (
    compute_surface_subcell_volume_fractions,
    load_surface_mesh,
)
from wht_hto.geometry.voxel_sdf import build_robot_hub_link_geometry, voxelize_surface_triangles
from wht_hto.kratos_adapter.implicit_dynamic import (
    KratosStaticResult,
    KratosTransientResult,
    build_kratos_implicit_dynamic_params,
    run_kratos_implicit_dynamic_verification,
    run_kratos_static_verification,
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
    am_overhang_forward_and_vjp,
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
from wht_hto.optimization.nlopt_optimizer import NLoptMMAOptimizer
from wht_hto.optimization.regularization import (
    HelmholtzFilter3D,
    RegularizationConfig,
    beta_continuation_value,
    compute_grayness_mnd,
    heaviside_project_with_eta_deriv,
    robust_three_field_projections,
    volume_preserving_eta,
)
from wht_hto.optimization.responses import (
    evaluate_eigenfreq_constraint,
    evaluate_pnorm_stress_constraint,
    ks_aggregation_with_grad,
)
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D, resolve_pgd_preset, solve_hybrid_pgd_pcg
from wht_hto.solvers.direct_solver import factorize_sparse, is_pardiso_available
from wht_hto.solvers.gmg_preconditioner import GeometricMultigridPreconditioner3D, GMGConfig
from wht_hto.solvers.greedy_rb_surrogate import OnTheFlyRBSpace
from wht_hto.solvers.itd_sdf_blending import (
    ITDBlendingField,
    build_itd_blending_from_fixed_dofs,
    solve_itd_blended_pcg,
    solve_itd_pure_pgd_als,
)
from wht_hto.solvers.smart_router import resolve_smart_solver_plan
from wht_hto.solvers.solver_advisor import SolverRecommendationReport, recommend_solvers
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


_MAXDIM_PENALTY_TOL = 0.02  # Guest/Lazarov local-volume penalty upper bound (<= 0.02)


def _build_stage0_router_advisories(
    *,
    nu: float,
    use_chidenn: bool,
    effective_solver: str,
    inn_enhanced: bool,
    itd_active: bool,
    void_ratio: float,
    max_stress_mpa: float | None,
    min_freq_hz: float | None,
    has_dynamic: bool,
    dynamic_method: str,
    daf_val: float,
    min_dyn_duration_ms: float | None,
    total_iters: int,
    warm_start_applied: bool,
) -> list[dict[str, str]]:
    """Build deterministic Stage 0 empirical safety advisories (H01~H14 findings)."""
    advisories: list[dict[str, str]] = []
    if nu >= 0.48 and not use_chidenn:
        advisories.append({
            "code": "R01_NEAR_INCOMPRESSIBLE",
            "severity": "caution",
            "title": "비압축성 근접 포아송비 체적 잠김 주의",
            "message": f"nu={nu:.3f} 조건에서 P1 H8 변위형 요소는 체적 잠김(H13)으로 강성이 과대평가될 수 있습니다.",
            "recommendation": "C-HiDeNN(p=2) 활성화 또는 Kratos 정밀 검증을 권장합니다.",
        })
    if effective_solver == "hidenn_td" and not inn_enhanced:
        advisories.append({
            "code": "R02_HIGH_CONTRAST_TD_NO_INN",
            "severity": "caution",
            "title": "비분리 고대비 TO에서 INN 미적용 Pure TD 주의",
            "message": "hidenn_td 단독 + inn_enhanced=False 조합은 고대비 SIMP 위상에서 잔차 오차가 증가할 수 있습니다(H02).",
            "recommendation": "inn_enhanced=True 또는 hidenn_pcg(C=OFF, Matrix-Free PCG) 사용을 권장합니다.",
        })
    if itd_active and (void_ratio > 0.35 or max_stress_mpa is not None):
        advisories.append({
            "code": "R03_CURVED_THIN_ITD_STRESS",
            "severity": "warn",
            "title": "비틀림·곡면·응력 제약에서의 직교 +ITD 한계",
            "message": "직교 +ITD 단독 사용 시 곡면/비틀림 경계 및 국부 응력 피크에 계단 오차가 발생할 수 있습니다(H11~H12).",
            "recommendation": "최종 응력 인증은 Body-fitted hidenn_fem 또는 Kratos 10.4.4 검증으로 확인하세요.",
        })
    if (min_freq_hz is not None) or has_dynamic:
        advisories.append({
            "code": "R04_MODAL_CERTIFICATION_GATE",
            "severity": "info",
            "title": "고유진동수 인증 게이트 안내",
            "message": "고대비 허브 구조의 1차/고차 고유진동수는 1D TD 단독 인증을 지양합니다(H05).",
            "recommendation": "modal_cms 또는 Kratos 10.4.4 고유치 검증으로 최종 확인하세요.",
        })
    if has_dynamic and (
        (min_dyn_duration_ms is not None and min_dyn_duration_ms <= 25.0)
        or (dynamic_method == "esl" and daf_val >= 1.5)
    ):
        advisories.append({
            "code": "R05_SHORT_TRANSIENT_SHARP_PULSE",
            "severity": "warn",
            "title": "단기 급충격·고 DAF 과도 응답 주의",
            "message": (
                f"동적 지속시간={min_dyn_duration_ms if min_dyn_duration_ms is not None else -1:.1f} ms, "
                f"DAF={daf_val:.2f}x 조건에서 저차 근사는 급충격 피크를 과소평가할 수 있습니다(H06)."
            ),
            "recommendation": "modal_adjoint 또는 Kratos Bossak 과도 해석 검증을 권장합니다.",
        })
    if total_iters <= 1 and warm_start_applied:
        advisories.append({
            "code": "R06_NO_PURE_ZEROSHOT",
            "severity": "caution",
            "title": "Pure Zero-Shot 단독 인증 금지",
            "message": "초기해(Warm-Start) 이후 물리 반복이 1회 이하이면 수렴성·평형 무결성을 보장할 수 없습니다(H10).",
            "recommendation": "최소 수 회 이상의 물리 반복 최적화 및 최종 Kratos 검증을 수행하세요.",
        })
    return advisories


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

    Note:
        ``mindim_voxels`` is retained for backward API compatibility only. MINDIM is now
        enforced by the differentiable morphological opening filter
        (:func:`mindim_opening_forward_and_vjp`) after the process filter chain, so the
        Helmholtz radius no longer scales with ``mindim_voxels``.
    """
    _ = mindim_voxels
    if reg.filter_radius_mm is not None:
        return float(reg.filter_radius_mm)
    h_eff = float((mesh.dx * mesh.dy * mesh.dz) ** (1.0 / 3.0))
    r_raw = h_eff * float(reg.filter_radius_factor)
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


def _estimate_f1_hz_matrix_free(
    td_solver: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    m_diag_full: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    preconditioner: Literal["block_jacobi", "gmg"] = "block_jacobi",
    gmg_config: GMGConfig | None = None,
    n_power: int = 8,
    pcg_tol: float = 1e-4,
    max_pcg_iter: int | None = None,
) -> float:
    """Estimate fundamental frequency ``f1`` (Hz) via matrix-free inverse iteration (0 B 3D K).

    Always seeds from a full-support deterministic vector (never purely from a single-axis
    load displacement, which can be orthogonal to the softer fundamental mode).
    Returns ``0.0`` immediately for Free-Free / underconstrained models (``< 6`` fixed DOFs)
    and falls back safely to ``block_jacobi`` if the solver lacks a linear H8 element matrix
    required by GMG (e.g., C-HiDeNN p=2 patch).
    """
    n_dof = m_diag_full.size
    if n_dof == 0:
        return 0.0
    fixed_mask = np.zeros(n_dof, dtype=bool)
    if fixed_dofs.size > 0:
        fixed_mask[np.asarray(fixed_dofs, dtype=np.int64)] = True
    if int(np.count_nonzero(fixed_mask)) < 6:
        return 0.0
    free_mask = ~fixed_mask
    if not np.any(free_mask):
        return 0.0

    eff_prec: Literal["block_jacobi", "gmg"] = preconditioner
    if eff_prec == "gmg" and getattr(td_solver, "_ke_h8_24", None) is None:
        eff_prec = "block_jacobi"
    pcg_iters_cap = (
        int(max_pcg_iter)
        if max_pcg_iter is not None
        else (250 if eff_prec == "gmg" else 800)
    )

    m_safe = np.where(free_mask, np.maximum(m_diag_full, 1e-18), 0.0)
    rng = np.random.default_rng(7)
    v = rng.standard_normal(n_dof)
    v[fixed_mask] = 0.0
    v_mn = float(np.sqrt(max(float(v @ (m_safe * v)), 1e-30)))
    v /= v_mn

    gmg_shared: GeometricMultigridPreconditioner3D | None = None
    try:
        if eff_prec == "gmg":
            gmg_shared = GeometricMultigridPreconditioner3D(
                td_solver, E_3d, fixed_mask=fixed_mask, config=gmg_config
            )
        for _ in range(max(1, int(n_power))):
            rhs = m_safe * v
            sol = solve_hybrid_pgd_pcg(
                td_solver,
                E_3d,
                rhs,
                fixed_dofs=fixed_dofs,
                pgd_modes=0,
                pcg_tol=pcg_tol,
                max_pcg_iter=pcg_iters_cap,
                u_init=v,
                preconditioner=eff_prec,
                gmg_config=gmg_config,
                gmg_preconditioner=gmg_shared,
            )
            v_next = sol.reconstruct_u_glob().ravel()
            v_next[fixed_mask] = 0.0
            mn = float(np.sqrt(max(float(v_next @ (m_safe * v_next)), 0.0)))
            if not np.isfinite(mn) or mn <= 1e-30:
                break
            v = v_next / mn
        kv = td_solver.matvec(E_3d, v).ravel()
        kv[fixed_mask] = 0.0
        denom = float(v @ (m_safe * v))
        if not np.isfinite(denom) or denom <= 1e-30:
            return 0.0
        omega_sq = max(float(v @ kv) / denom, 0.0)
        return float(np.sqrt(omega_sq) / (2.0 * np.pi))
    finally:
        if gmg_shared is not None:
            gmg_shared.close()


@dataclass
class KratosVerificationReport:
    """Combined Kratos 10.4.4 modal, static (0/1 binary or SIMP), and optional implicit-dynamic report."""

    modal: KratosModalResult
    transient: KratosTransientResult | None
    surrogate_gap: SurrogateGapReport
    static: KratosStaticResult | None = None
    material_mode: str = "simp"
    solid_threshold: float = 0.45
    binary_vol_frac: float | None = None
    grayness_mnd_pct: float | None = None
    compliance_opt_Nmm: float | None = None
    compliance_kratos_Nmm: float | None = None
    compliance_gap_pct: float | None = None
    verdict: Literal["PASS", "WARN", "FAIL"] = "PASS"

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
            "static": None,
            "transient": None,
            "material_mode": self.material_mode,
            "solid_threshold": float(self.solid_threshold),
            "binary_vol_frac": None if self.binary_vol_frac is None else round(float(self.binary_vol_frac), 4),
            "grayness_mnd_pct": None if self.grayness_mnd_pct is None else round(float(self.grayness_mnd_pct), 2),
            "compliance_opt_Nmm": None if self.compliance_opt_Nmm is None else round(float(self.compliance_opt_Nmm), 4),
            "compliance_kratos_Nmm": None if self.compliance_kratos_Nmm is None else round(float(self.compliance_kratos_Nmm), 4),
            "compliance_gap_pct": None if self.compliance_gap_pct is None else round(float(self.compliance_gap_pct), 3),
            "verdict": self.verdict,
            "passed": bool(self.verdict == "PASS"),
        }
        if self.static is not None:
            st = self.static
            out["static"] = {
                "max_disp_mm": round(float(st.max_disp_mm), 6),
                "vm_max_mpa": round(float(st.vm_max_mpa), 3),
                "vm_p99_mpa": round(float(st.vm_p99_mpa), 3),
                "compliance_Nmm": None if self.compliance_kratos_Nmm is None else round(float(self.compliance_kratos_Nmm), 4),
                "elapsed_s": round(float(st.elapsed_s), 3),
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
    non_design_mask: np.ndarray | None = None
    u_glob: np.ndarray | None = None
    rho_design_3d: np.ndarray | None = None
    fixed_dofs: np.ndarray | None = None
    representative_force_glob: np.ndarray | None = None
    kratos_verification: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "final_compliance_Nmm": round(self.compliance_history[-1], 3) if self.compliance_history else 0.0,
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
        run_static: bool = True,
        force_glob: np.ndarray | None = None,
    ) -> KratosVerificationReport:
        """Independently cross-verify this result using live Kratos Multiphysics 10.4.4.

        Executes real Kratos eigenvalue analysis and (when ``run_static=True`` and a force
        vector is available) real Kratos linear static verification using the exact same
        fixed DOFs and either continuous ``"simp"`` or thresholded ``"binary"`` (0/1)
        solid/void material mapping.

        Args:
            dynamic_case: Optional `DynamicMBDLoadCase` or `MBDTimeSeries` to also run Bossak/Newmark
                Implicit Dynamic time integration and extract peak von Mises stress and Kratos DAF.
            n_modes: Number of eigenvalues to compute.
            penal: SIMP penalization exponent `p`.
            material_mode: `"simp"` or `"binary"` (0/1 thresholded design check).
            solid_threshold: Solid element threshold for binary conversion & von Mises stats.
            lumped_mass: Enable Kratos lumped mass matrix in eigenvalue verification.
            scheme: Implicit dynamic integration scheme (`"bossak"` or `"newmark"`).
            max_steps: Maximum implicit steps covering the full MBD duration.
            stride: Optional explicit time-series stride.
            gap_alert_pct: Threshold (%) for flagging `requires_kratos_polish`.
            use_cleaned_rho: Verify `cleaned_rho_3d` (True) or raw `rho_3d` (False).
            run_static: When True and a representative force vector exists, run live Kratos
                static verification (eliminating self-comparison on displacement).
            force_glob: Optional explicit global nodal force vector `(mesh.n_dof,)` in N.

        Returns:
            `KratosVerificationReport` containing modal, static (when run), optional transient,
            binary grayness metrics, surrogate gap, and ``PASS | WARN | FAIL`` verdict.
        """
        rho_eval = self.cleaned_rho_3d if use_cleaned_rho else self.rho_3d
        use_fd = self.fixed_dofs if (self.fixed_dofs is not None and self.fixed_dofs.size >= 6) else None
        modal = run_kratos_eigenvalue_verification(
            self.mesh,
            rho_eval,
            n_modes=n_modes,
            penal=penal,
            lumped_mass=lumped_mass,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            fixed_nodes=self.fixed_nodes,
            fixed_dofs=use_fd,
        )

        f_eval = force_glob if force_glob is not None else self.representative_force_glob
        static_res: KratosStaticResult | None = None
        c_opt_val: float | None = None
        c_kr_val: float | None = None
        c_gap_pct: float | None = None
        if run_static and f_eval is not None:
            f_arr = np.asarray(f_eval, dtype=np.float64).ravel()
            if f_arr.size == self.mesh.n_dof and float(np.linalg.norm(f_arr)) > 1e-18:
                static_res = run_kratos_static_verification(
                    self.mesh,
                    rho_eval,
                    f_arr,
                    penal=penal,
                    material_mode=material_mode,
                    solid_threshold=solid_threshold,
                    fixed_nodes=self.fixed_nodes,
                    fixed_dofs=use_fd,
                )
                c_kr_val = float(f_arr @ static_res.u_glob)
                if self.u_glob is not None and self.u_glob.size == self.mesh.n_dof:
                    c_opt_val = float(f_arr @ self.u_glob)
                elif self.compliance_history:
                    c_opt_val = float(self.compliance_history[-1])
                if c_opt_val is not None:
                    c_gap_pct = 100.0 * abs(c_opt_val - c_kr_val) / max(abs(c_kr_val), 1e-12)

        transient: KratosTransientResult | None = None
        if dynamic_case is not None:
            if isinstance(dynamic_case, DynamicMBDLoadCase):
                ts = dynamic_case.axis_scaled_timeseries()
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
                fixed_dofs=use_fd,
                load_nodes=self.load_nodes,
                f1_f2_hz=f1_f2,
            )

        # Match Kratos Euclidean nodal norm ||u_i||_2 when full displacement vector is stored.
        if self.u_glob is not None and self.u_glob.size == self.mesh.n_dof:
            ref_u_mm = float(np.max(np.linalg.norm(self.u_glob.reshape(self.mesh.n_nodes, 3), axis=1)))
        else:
            ref_u_mm = float(self.max_disp_mm)

        kr_f1 = modal.frequencies_hz[0] if modal.frequencies_hz else 0.0
        kr_u = (
            transient.peak_disp_mm
            if transient is not None
            else (static_res.max_disp_mm if static_res is not None else ref_u_mm)
        )
        gap = evaluate_surrogate_gap(ref_u_mm, kr_u, self.f1_hz, kr_f1, gap_alert_pct=gap_alert_pct)

        nonvoid = ~self.void_mask
        bin_vf = float(np.mean(rho_eval[nonvoid] >= float(solid_threshold))) if np.any(nonvoid) else 0.0
        mnd_pct = float(compute_grayness_mnd(rho_eval, nonvoid))

        pass_lim = max(float(gap_alert_pct), 15.0 if material_mode == "binary" else float(gap_alert_pct))
        warn_lim = 2.5 * pass_lim
        gaps_to_check = [gap.disp_gap_pct, gap.freq_gap_pct]
        if c_gap_pct is not None:
            gaps_to_check.append(c_gap_pct)
        if not all(np.isfinite(g) for g in gaps_to_check):
            verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL"
        else:
            worst_gap = max(gaps_to_check)
            if worst_gap <= pass_lim:
                verdict = "PASS"
            elif worst_gap <= warn_lim:
                verdict = "WARN"
            else:
                verdict = "FAIL"

        return KratosVerificationReport(
            modal=modal,
            transient=transient,
            surrogate_gap=gap,
            static=static_res,
            material_mode=material_mode,
            solid_threshold=float(solid_threshold),
            binary_vol_frac=bin_vf,
            grayness_mnd_pct=mnd_pct,
            compliance_opt_Nmm=c_opt_val,
            compliance_kratos_Nmm=c_kr_val,
            compliance_gap_pct=c_gap_pct,
            verdict=verdict,
        )

    def check_buckling(
        self,
        *,
        n_modes: int = 4,
        material_mode: Literal["binary", "simp"] = "binary",
        solid_threshold: float = 0.45,
        force_glob: np.ndarray | None = None,
        penal: float = 3.0,
        use_cleaned_rho: bool = True,
    ) -> Any:
        """Run 3D linear elastic buckling check on the optimized topology design in FP64.

        Uses Ferrari-Sigmund zero-void-stress interpolation so void regions cannot generate
        spurious buckling modes.

        Args:
            n_modes: Maximum number of positive buckling modes to compute.
            material_mode: ``"binary"`` (thresholded 0/1 design) or ``"simp"`` (continuous density).
            solid_threshold: Density threshold used when ``material_mode="binary"``.
            force_glob: Optional explicit global nodal force vector ``(mesh.n_dof,)`` (N).
                Defaults to ``self.representative_force_glob``.
            penal: SIMP stiffness penalization exponent for ``material_mode="simp"``.
            use_cleaned_rho: Evaluate ``cleaned_rho_3d`` (True) or raw ``rho_3d`` (False).

        Returns:
            :class:`wht_hto.solvers.buckling_solver.LinearBucklingResult`.
        """
        from wht_hto.solvers.buckling_solver import solve_linear_buckling_structured

        f_eval = force_glob if force_glob is not None else self.representative_force_glob
        if f_eval is None:
            raise ValueError(
                "No representative force vector available for buckling check; pass force_glob explicitly."
            )
        fd = (
            self.fixed_dofs
            if (self.fixed_dofs is not None and self.fixed_dofs.size > 0)
            else np.sort(np.unique(np.concatenate([3 * np.asarray(self.fixed_nodes, dtype=np.int64) + c for c in range(3)])))
        )
        rho_base = self.cleaned_rho_3d if use_cleaned_rho else self.rho_3d
        if material_mode == "binary":
            rho_eval = np.where((rho_base >= float(solid_threshold)) & (~self.void_mask), 1.0, 0.0)
            eff_penal = 1.0
        else:
            rho_eval = np.where(self.void_mask, 0.0, rho_base)
            eff_penal = float(penal)
        return solve_linear_buckling_structured(
            self.mesh,
            f_eval,
            fd,
            rho_field=rho_eval,
            penal=eff_penal,
            void_mask=self.void_mask,
            n_modes=n_modes,
        )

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
        load_elem_3d = self.mesh.elements_touching_nodes(self.load_nodes).reshape(
            self.mesh.nx, self.mesh.ny, self.mesh.nz
        )
        bc_node_ids = self.fixed_nodes
        bc_elem_3d = self.mesh.elements_touching_nodes(bc_node_ids).reshape(
            self.mesh.nx, self.mesh.ny, self.mesh.nz
        )
        nd_3d = (
            self.non_design_mask
            if self.non_design_mask is not None
            else np.zeros((self.mesh.nx, self.mesh.ny, self.mesh.nz), dtype=bool)
        )

        def _region(i: int, j: int, k: int) -> tuple[str, bool, bool]:
            is_load = bool(load_elem_3d[i, j, k])
            is_bc = bool(bc_elem_3d[i, j, k])
            reg = "load" if is_load else ("bc" if is_bc else ("non_design" if nd_3d[i, j, k] else "design"))
            return reg, is_load, is_bc

        u_elem_vec: np.ndarray | None = None
        if self.u_glob is not None and self.u_glob.size == self.mesh.n_dof:
            u_elem_vec = np.mean(
                np.asarray(self.u_glob, dtype=np.float64).reshape(self.mesh.n_nodes, 3)[self.mesh.conn],
                axis=1,
            ).reshape(self.mesh.nx, self.mesh.ny, self.mesh.nz, 3)

        def _fmt_d(val: float) -> float:
            return 0.0 if abs(val) < 1e-18 else float(f"{val:.5g}")

        voxels = []
        for i, j, k, v in zip(ii, jj, kk, e_vals):
            reg, is_load, is_bc = _region(int(i), int(j), int(k))
            item: dict[str, Any] = {
                "elem_idx": int((int(i) * self.mesh.ny + int(j)) * self.mesh.nz + int(k)),
                "i": int(i),
                "j": int(j),
                "k": int(k),
                "x": round(float(self.mesh.xs[i] + 0.5 * self.mesh.dx), 2),
                "y": round(float(self.mesh.ys[j] + 0.5 * self.mesh.dy), 2),
                "z": round(float(self.mesh.zs[k] + 0.5 * self.mesh.dz), 2),
                "rho": round(float(self.cleaned_rho_3d[i, j, k]), 3),
                "val": round(float(v / e_max), 4),
                "region": reg,
                "is_load": is_load,
                "is_bc": is_bc,
            }
            if u_elem_vec is not None:
                item["ux"] = _fmt_d(float(u_elem_vec[i, j, k, 0]))
                item["uy"] = _fmt_d(float(u_elem_vec[i, j, k, 1]))
                item["uz"] = _fmt_d(float(u_elem_vec[i, j, k, 2]))
            voxels.append(item)
        load_points = (
            [
                [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)]
                for p in self.mesh.coords[self.load_nodes]
            ]
            if self.load_nodes is not None
            else []
        )
        rbe_origin = (
            [round(float(v), 2) for v in self.load_arrows[0]["origin"]]
            if self.load_arrows and "origin" in self.load_arrows[0]
            else [round(float(self.mesh.Lx), 2), 0.0, 0.0]
        )
        out_payload: dict[str, Any] = {
            "model": model_info,
            "analysis_type": analysis_type,
            "has_displacement": u_elem_vec is not None,
            "voxel_size": [round(self.mesh.dx, 2), round(self.mesh.dy, 2), round(self.mesh.dz, 2)],
            "bbox": [self.mesh.Lx, self.mesh.Ly, self.mesh.Lz],
            "voxels": voxels,
            "load_arrow": self.load_arrows[0] if self.load_arrows else {"origin": [self.mesh.Lx, 0.0, 0.0], "force": [0.0, 0.0, 0.0]},
            "load_arrows": self.load_arrows,
            "rbe_origin": rbe_origin,
            "load_points": load_points,
            "extracted_esl_loadcases": self.extracted_esl_loadcases,
            "audit_checks": self.audit_checks,
            "metrics": self.summary(),
            "timeseries": self.timeseries_preview,
        }
        if self.u_glob is not None and self.u_glob.size == self.mesh.n_dof:
            out_payload["grid_shape"] = [int(self.mesh.nx), int(self.mesh.ny), int(self.mesh.nz)]
            out_payload["grid_node_disp_b64"] = base64.b64encode(
                np.asarray(self.u_glob, dtype="<f4").ravel().tobytes()
            ).decode("ascii")
        if self.kratos_verification is not None:
            out_payload["kratos_verification"] = self.kratos_verification
        return out_payload


class DesignProblem:
    """Unified high-level facade exposing every WHT-HTO capability.

    Factory constructors:
        - ``DesignProblem.from_box(...)`` — Parametric 3D structured H8 domain.
        - ``DesignProblem.from_preset("M01".."M14")`` — Built-in Studio benchmark models.
        - ``DesignProblem.from_surface_mesh(path, ...)`` — External STL/OBJ/CAD with
          sub-cell volume fractions (auto-triggers ``+ITD`` under ``use_itd_bc=None``).
        - ``DesignProblem.from_robot_hub_link(...)`` — Dual-cylinder actuator hub link.
        - ``DesignProblem.from_config(cfg)`` — Build from YAML / ``FrameworkConfig``.

    Core workflow:
        1. Add regions: ``add_void_box(...)``, ``add_non_design_box(...)``.
        2. Add loads: ``add_loadcase(ForceLoadCase | EnforcedMotionLoadCase | DynamicMBDLoadCase)``.
        3. Optional constraints: ``set_manufacturing(symmetry=..., process_constraint=..., mindim_voxels=...)``.
        4. Solve with zero-config Smart Auto-Router: ``res = prob.solve(vol_frac=0.35, n_iter=20)``.
        5. Inspect ``res.metadata["router_decision"]`` and ``res.metadata["smart_suggestions"]``,
           compare via ``compare_static_vs_dynamic(...)`` / ``pareto_sweep(...)``, and export
           via ``res.export_vtk(...)``, ``res.export_stl(...)``, ``res.export_kratos_case(...)``.

    Note:
        All internal units are fixed to ``mm - N - s - MPa - tonne``.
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
        elem_vol_frac: np.ndarray | None = None,
    ) -> None:
        self.mesh = mesh
        shape = (mesh.nx, mesh.ny, mesh.nz)
        self.void_mask = np.zeros(shape, dtype=bool) if void_mask is None else np.asarray(void_mask, dtype=bool).copy()
        if elem_vol_frac is not None:
            evf = np.asarray(elem_vol_frac, dtype=np.float64)
            if evf.shape != shape:
                raise ValueError(f"elem_vol_frac shape {evf.shape} must match mesh shape {shape}.")
            self.elem_vol_frac: np.ndarray | None = evf.copy()
        else:
            self.elem_vol_frac = None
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

    def _inspect_problem_routing_features(self, fixed_dofs: np.ndarray | None = None) -> dict[str, Any]:
        """Extract shared geometric/BC/load features used by Smart Router and Solver Advisor."""
        mesh = self.mesh
        fd = self._resolve_fixed_dofs() if fixed_dofs is None else fixed_dofs
        has_spcd_lc = any(isinstance(lc, EnforcedMotionLoadCase) for lc in self.loadcases)
        has_nonplanar_bc = False
        if self.fixed_dofs is not None and fd.size > 0:
            fd_nodes = fd // 3
            uniq_n, counts_n = np.unique(fd_nodes, return_counts=True)
            if np.any(counts_n != 3):
                has_nonplanar_bc = True
            else:
                n_coords = mesh.coords[uniq_n]
                if not any(np.allclose(n_coords[:, ax], n_coords[0, ax], atol=1e-6) for ax in range(3)):
                    has_nonplanar_bc = True
        elif self.fixed_nodes is not None and self.fixed_nodes.size > 0:
            n_coords = mesh.coords[self.fixed_nodes]
            if not any(np.allclose(n_coords[:, ax], n_coords[0, ax], atol=1e-6) for ax in range(3)):
                has_nonplanar_bc = True
        return {
            "has_spcd_lc": has_spcd_lc,
            "has_nonplanar_bc": has_nonplanar_bc,
            "has_subcell_vol_frac": bool(self.elem_vol_frac is not None),
            "is_free_free": bool(fd.size == 0),
            "fill_ratio": float(np.mean(~self.void_mask)),
            "is_cuda": bool(self.compute_context.active_device.startswith("cuda")),
        }

    def recommend_solvers(
        self,
        *,
        optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "nlopt_mma",
        min_freq_hz: float | None = None,
        max_stress_mpa: float | None = None,
        dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
        n_parametric_queries: int = 1,
        memory_budget_mb: float | None = None,
        matrix_type: Literal["spd", "symmetric_indefinite", "nonsymmetric"] = "spd",
    ) -> SolverRecommendationReport:
        """Rank all candidate solvers for this problem with Speed/Accuracy/Memory benchmarks.

        Examples:
            >>> advice = prob.recommend_solvers(n_parametric_queries=1)
            >>> print(advice.format_table())
            >>> res = prob.solve(vol_frac=0.35, n_iter=20, **advice.top_ready.solve_kwargs)
        """
        mesh = self.mesh
        feat = self._inspect_problem_routing_features()
        has_dynamic = any(isinstance(lc, DynamicMBDLoadCase) for lc in self.loadcases)
        use_beyond_esl = has_dynamic and dynamic_method in ("modal_adjoint", "direct_adjoint")
        use_nlopt = optimizer in ("nlopt_ccsaq", "nlopt_mma") or (
            min_freq_hz is not None or max_stress_mpa is not None or use_beyond_esl
        )
        return recommend_solvers(
            mesh_type="structured_h8",
            matrix_type=matrix_type,
            nx=mesh.nx,
            ny=mesh.ny,
            nz=mesh.nz,
            dx=mesh.dx,
            dy=mesh.dy,
            dz=mesh.dz,
            n_dof=mesh.n_dof,
            n_elems=mesh.n_elems,
            n_loadcases=max(len(self.loadcases), 1),
            fill_ratio=feat["fill_ratio"],
            has_subcell_vol_frac=feat["has_subcell_vol_frac"],
            has_nonplanar_bc=feat["has_nonplanar_bc"],
            has_spcd_lc=feat["has_spcd_lc"],
            is_free_free=feat["is_free_free"],
            use_beyond_esl=use_beyond_esl,
            use_nlopt=use_nlopt,
            min_freq_hz=min_freq_hz,
            max_stress_mpa=max_stress_mpa,
            n_parametric_queries=n_parametric_queries,
            memory_budget_mb=memory_budget_mb,
            is_cuda=feat["is_cuda"],
            pardiso_available=is_pardiso_available(),
        )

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
    def from_surface_mesh(
        cls,
        source: str | Path | tuple[np.ndarray, np.ndarray],
        *,
        nx: int = 20,
        ny: int = 8,
        nz: int = 8,
        n_sub: int = 2,
        padding: float = 0.0,
        material: MaterialConfig | None = None,
        compute: ComputeConfig | None = None,
    ) -> DesignProblem:
        """Create an immersed-ready ``DesignProblem`` from an external CAD/STL/OBJ surface mesh.

        Voxelizes the closed surface onto a structured H8 background grid, computes exact
        boundary-band sub-cell volume fractions (when ``n_sub >= 2``) for ``+ITD`` softening,
        and assigns active extreme-X faces as fixed/load non-design boundary regions.
        """
        mat = material or MaterialConfig()
        if isinstance(source, (str, Path)):
            verts, faces = load_surface_mesh(source)
        else:
            verts, faces = source
            verts = np.asarray(verts, dtype=np.float64)
            faces = np.asarray(faces, dtype=np.int64)

        vox = voxelize_surface_triangles(
            verts,
            faces,
            nx=int(nx),
            ny=int(ny),
            nz=int(nz),
            padding=float(padding),
            E0=mat.E_mpa,
            nu=mat.nu,
            rho_mat=mat.density_tonne_mm3,
        )
        if not np.any(vox.design_mask):
            raise ValueError("Voxelized surface mesh produced zero active solid voxels.")

        bmin = np.min(verts, axis=0) - float(padding)
        bmax = np.max(verts, axis=0) + float(padding)
        elem_vol_frac = (
            compute_surface_subcell_volume_fractions(
                verts, faces, vox, bmin=bmin, bmax=bmax, n_sub=int(n_sub)
            )
            if int(n_sub) >= 2
            else None
        )

        mesh = vox.mesh
        active_i = np.flatnonzero(np.any(vox.design_mask, axis=(1, 2)))
        i_fix = int(active_i[0])
        i_load = int(active_i[-1])

        non_design = np.zeros_like(vox.design_mask, dtype=bool)
        non_design[i_fix, :, :] |= vox.design_mask[i_fix, :, :]
        non_design[i_load, :, :] |= vox.design_mask[i_load, :, :]

        fix_mask_3d = np.zeros_like(vox.design_mask, dtype=bool)
        fix_mask_3d[i_fix, :, :] = vox.design_mask[i_fix, :, :]
        fix_elems = np.flatnonzero(fix_mask_3d.ravel())
        fix_corner_nodes = np.unique(mesh.conn[fix_elems].ravel().astype(np.int64))
        fix_plane_nodes = fix_corner_nodes[
            np.isclose(mesh.coords[fix_corner_nodes, 0], mesh.xs[i_fix])
        ]
        fixed_nodes = fix_plane_nodes if fix_plane_nodes.size > 0 else fix_corner_nodes

        load_mask_3d = np.zeros_like(vox.design_mask, dtype=bool)
        load_mask_3d[i_load, :, :] = vox.design_mask[i_load, :, :]
        load_elems = np.flatnonzero(load_mask_3d.ravel())
        load_corner_nodes = np.unique(mesh.conn[load_elems].ravel().astype(np.int64))
        load_plane_nodes = load_corner_nodes[
            np.isclose(mesh.coords[load_corner_nodes, 0], mesh.xs[i_load + 1])
        ]
        load_nodes = load_plane_nodes if load_plane_nodes.size > 0 else load_corner_nodes
        arrow_origin = [float(v) for v in np.mean(mesh.coords[load_nodes], axis=0)]

        return cls(
            mesh=mesh,
            void_mask=vox.void_mask,
            non_design_mask=non_design,
            fixed_nodes=fixed_nodes,
            load_nodes=load_nodes,
            arrow_origin=arrow_origin,
            compute=compute,
            elem_vol_frac=elem_vol_frac,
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
        # Validate against the canonical Pydantic schema (Literal values + mutual exclusivity).
        ManufacturingConfig(symmetry=symmetry, process_constraint=process_constraint)
        if isinstance(mindim_voxels, bool) or not isinstance(mindim_voxels, (int, np.integer)):
            raise TypeError(f"mindim_voxels must be an integer >= 1, got {mindim_voxels!r}.")
        if int(mindim_voxels) < 1:
            raise ValueError(f"mindim_voxels must be >= 1, got {mindim_voxels}.")
        self.symmetry = symmetry
        self.process_constraint = process_constraint
        self.mindim_voxels = int(mindim_voxels)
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
                    "arrow_moment": Mc.tolist(),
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
                    "arrow_moment": (r_deg * 100.0).tolist(),
                })
                extracted_records.append({
                    "esl_id": lc.name, "mode": "SPCD", "t_ms": 0.0, "weight": lc.weight,
                    "Fx_N": round(float(d_mm[0]), 3), "Fy_N": round(float(d_mm[1]), 3), "Fz_N": round(float(d_mm[2]), 3),
                    "Mx_Nmm": round(float(r_deg[0]), 3), "My_Nmm": round(float(r_deg[1]), 3), "Mz_Nmm": round(float(r_deg[2]), 3),
                    "inertia_norm_N": 0.0, "U_dyn_ratio": 1.0,
                })
            elif isinstance(lc, DynamicMBDLoadCase):
                ts = lc.axis_scaled_timeseries()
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
                    fixed_dofs=fixed_dofs,
                )
                rbe_err = max(rbe_err, esl_res.rbe_err)
                max_daf = max(max_daf, esl_res.daf)
                if not modal_freqs_hz:
                    modal_freqs_hz = list(esl_res.modal_freqs_hz)
                per_esl_w = lc.weight / len(esl_res.esl_indices)
                min_sep_match = max(2, len(t_arr) // 20)

                for k, ti in enumerate(esl_res.esl_indices, start=1):
                    Fc, Mc = F_s[ti], M_s[ti]
                    key = f"{lc.name}:{int(ti)}"
                    f_corr_new = esl_res.f_modal_dyn_corr_list[k - 1]
                    f_corr_prev = None
                    if prev_modal_corr is not None:
                        if key in prev_modal_corr:
                            f_corr_prev = prev_modal_corr[key]
                        else:
                            # Nearest-timestep match so a 1-step peak shift still receives ESL damping.
                            prefix = f"{lc.name}:"
                            best_d = min_sep_match + 1
                            for pk, pv in prev_modal_corr.items():
                                if pk.startswith(prefix):
                                    try:
                                        ti_p = int(pk.split(":")[-1])
                                    except ValueError:
                                        continue
                                    d_step = abs(int(ti) - ti_p)
                                    if d_step < best_d:
                                        best_d = d_step
                                        f_corr_prev = pv
                    if f_corr_prev is not None and 0.0 < esl_damping < 1.0:
                        f_corr = (1.0 - esl_damping) * f_corr_prev + esl_damping * f_corr_new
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
                        "name": esl_label, "kind": "force", "is_esl": True, "weight": per_esl_w,
                        "f_base": f_base, "f_vec": f_vec, "inertia_kinematics": kin,
                        "spcd_dofs": None, "spcd_vals": None, "arrow_vec": Fc.tolist(),
                        "arrow_moment": Mc.tolist(),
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
                    "Fy": [round(float(v), 1) for v in F_s[::stride, 1]],
                    "Fz": [round(float(v), 1) for v in F_s[::stride, 2]],
                    "Mx_Nm": [round(float(v / 1000.0), 2) for v in M_s[::stride, 0]],
                    "My_Nm": [round(float(v / 1000.0), 2) for v in M_s[::stride, 1]],
                    "Mz_Nm": [round(float(v / 1000.0), 2) for v in M_s[::stride, 2]],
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
        warm_start_is_design: bool = False,
        continue_state: dict[str, Any] | None = None,
        filter_mode: Literal["helmholtz", "box"] | None = None,
        filter_radius_mm: float | None = None,
        beta_max: float | None = None,
        robust_projection: bool | None = None,
        regularization: RegularizationConfig | None = None,
        outer_esl_iters: int | None = None,
        inner_esl_iters: int | None = None,
        esl_n_modes: int = 6,
        esl_damping: float = 0.6,
        esl_tol: float = 0.03,
        include_inertia_sensitivity: bool = True,
        optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "oc",
        min_freq_hz: float | None = None,
        max_stress_mpa: float | None = None,
        stress_p_norm: float = 8.0,
        stress_q_relax: float = 0.5,
        adaptive_stress_scale: bool = False,
        exclude_non_design_stress: bool = False,
        freq_ks_kappa: float = 12.0,
        freq_n_modes: int = 3,
        nlopt_xtol_rel: float = 1e-4,
        nlopt_ftol_rel: float = 1e-5,
        pgd_n_modes: int = 12,
        pgd_n_als: int = 4,
        pgd_tol: float = 1e-4,
        pgd_preset: Literal["base", "balanced", "refined"] | None = None,
        pgd_refined: bool | None = None,
        inn_enhanced: bool = True,
        use_chidenn: bool = False,
        chidenn_p1_finish: bool = False,
        use_itd_bc: bool | None = None,
        use_pc_rb: bool | None = None,
        use_rb_recycle: bool | None = None,
        preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
        gmg_config: GMGConfig | None = None,
        rb_max_basis: int = 10,
        rb_tol: float = 1e-3,
        fast_iter: bool = False,
        normalize_loadcases: bool = False,
        mma_obj_scale: float = 10.0,
        initial_density: float | None = None,
        process_axis: int | None = None,
        draw_reverse: bool = False,
        split_index: int | None = None,
        cyclic_order: int = 4,
        cyclic_axis: int = 0,
        maxdim_mm: float | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
        modal_adjoint_config: ModalTransientAdjointConfig | None = None,
        direct_adjoint_config: DirectTransientAdjointConfig | None = None,
        two_stage_esl_warmstart: bool = False,
        auto_verify_kratos_binary: bool = False,
        kratos_solid_threshold: float = 0.45,
    ) -> OptimizationResult:
        """Solve the multi-loadcase 3D topology optimization problem in strict FP64.

        Zero-Config Default (``solver_mode="auto"``, ``preconditioner="auto"``, ``use_itd_bc=None``):
            Delegates automatically to :func:`wht_hto.solvers.smart_router.resolve_smart_solver_plan`:
            - CPU ``PyPARDISO`` enabled: grids ``< 50,000 DoF`` (and Multi-RHS, Beyond-ESL,
              Free-Free, NLopt stress/frequency constraints, non-ITD SPCD) use ``"fem_3d"``
              (``PyPARDISO mtype=2``). Without ``PyPARDISO`` (``SuperLU``) or on CUDA, the
              crossover is ``6,000 DoF``.
            - Above crossover (or tight RAM / CAD sub-cell): true zero-assembly Matrix-Free
              ``"hidenn_pcg"`` with ``+PC+RB`` (``0 B 3D K``, ``assemble_K`` called 0 times,
              matrix-free ``f1_hz``, ``IoU 100%`` vs FEM).
            - Large even grids (``>= 16,000 DoF`` CPU / ``>= 10,000 DoF`` CUDA, aspect ``<= 8``,
              loadcases ``< 10``) automatically switch to ``"gmg"`` O(N) preconditioner.
            - CAD/STL sub-cell domains (``elem_vol_frac``), non-planar/roller BCs, and SPCD on
              iterative modes automatically enable ``+ITD`` SDF blending (``0.0`` BC leakage).

        Key Parameters:
            vol_frac: Target solid volume fraction in ``(0, 1]``.
            n_iter: Total outer/design optimization iterations.
            solver_mode: ``"auto"`` (recommended), ``"fem_3d"``, ``"hidenn_td"`` (1D mode-cached,
                CP/PGD warm-started; fastest & ultra-low-memory for ``>=42k DoF`` smooth/cavity 3D
                elasticity, while sharp ``0/1`` TO still requires Kratos verification), or
                ``"hidenn_pcg"`` (legacy aliases ``"c_hidenn_td"`` / ``"hybrid_pgd_pcg"`` are
                normalized automatically).
            preconditioner: PCG preconditioner for ``"hidenn_pcg"``: ``"auto"`` (recommended),
                ``"block_jacobi"``, or ``"gmg"`` (Matrix-Free 3D Geometric Multigrid V-cycle).
            gmg_config: Optional :class:`~wht_hto.solvers.gmg_preconditioner.GMGConfig` tuning
                smoothing sweeps, damping cap, and CPU/CUDA Warp kernel dispatch.
            use_itd_bc: ``None`` (auto-detect CAD/roller/SPCD), ``True`` (always enforce ``+ITD``
                SDF blending, ``0.0`` BC leakage), or ``False`` (standard orthogonal elimination).
            use_pc_rb: Enable combined ``+PC+RB`` acceleration (Predict-Correct residual gate +
                On-the-Fly Deflated/Recycled Reduced-Basis PCG). When both ``use_pc_rb`` and legacy
                alias ``use_rb_recycle`` are ``None``, ``+PC+RB`` turns on automatically whenever
                ``solver_mode="auto"`` selects ``"hidenn_pcg"``.
            use_rb_recycle: Backward-compatible alias for ``use_pc_rb`` (conflicting values raise ``ValueError``).
            pgd_preset: ``"base"`` | ``"balanced"`` | ``"refined"`` (applies to ``"hidenn_td"`` only;
                controls PGD tensor decomposition modes ``M``, NOT eigenfrequency modes).
            optimizer: ``"oc"`` (simple volume constraint) or ``"nlopt_ccsaq"`` / ``"nlopt_mma"``
                (auto-promoted to ``"nlopt_ccsaq"`` for stress/frequency/MAXDIM/Beyond-ESL).
            dynamic_method: ``"esl"`` (Outer ESL default), ``"modal_adjoint"``, or ``"direct_adjoint"``.
            normalize_loadcases: If ``True`` with ``>= 2`` static/ESL loadcases, normalize each
                case by its initial compliance ``C_k(x_0)`` (recommended for >10x scale gaps or Force+SPCD).
                Reported ``case_compliances`` and ``elem_energy_3d`` remain in physical ``N*mm``.
            mma_obj_scale: Positive scalar factor applied to normalized NLopt objective/gradient.
            warm_start_rho: Optional initial 3D density field (``(nx, ny, nz)``).
            warm_start_is_design: When ``True``, ``warm_start_rho`` is treated as the raw
                unfiltered design variable (``rho_design_3d``) to avoid double-filtering on continuation.
            continue_state: Optional dict restored from ``prev_res.metadata["continue_state"]``
                (``completed_iters``, ``total_iters_ref``, ``last_beta``, ``last_c_scale``,
                ``last_stress_c_k``) for seamless ``+1`` / multi-stage continuation.

        Metadata Returned:
            Inspect ``res.metadata["router_decision"]`` (full :class:`SmartSolverPlan` dict),
            ``res.metadata["smart_suggestions"]`` (tips ``S01``–``S05``), ``res.metadata["direct_backend"]``
            (``"pypardiso"`` | ``"scipy_splu"``), ``res.metadata["effective_solver"]``, and
            ``res.metadata["effective_preconditioner"]``.

        Examples:
            1. Zero-config static solve (auto chooses FEM+PyPARDISO or PCG+RB/GMG):

               >>> res = prob.solve(vol_frac=0.35, n_iter=20)
               >>> print(res.metadata["effective_solver"], res.metadata["direct_backend"])
               >>> print(res.metadata["router_decision"]["reason"])

            2. External CAD/STL with automatic ``+ITD`` (0.0 BC leakage):

               >>> cad_prob = DesignProblem.from_surface_mesh("bracket.stl", nx=24, ny=8, nz=10)
               >>> cad_res = cad_prob.solve(vol_frac=0.40, n_iter=20, use_itd_bc=None)
               >>> assert cad_res.metadata["itd_bc_leakage"] == 0.0

            3. Dynamic MBD/ESL + independent Kratos 10.4.4 verification:

               >>> dyn = DynamicMBDLoadCase.from_csv("data/profiles/shank_running_70kg.csv")
               >>> d_res = prob.add_loadcase(dyn).solve(vol_frac=0.35, n_iter=16, dynamic_method="esl")
               >>> report = d_res.verify_with_kratos()
        """
        if mma_obj_scale <= 0.0:
            raise ValueError(f"mma_obj_scale must be positive, got {mma_obj_scale}.")
        if maxdim_mm is not None and (not np.isfinite(maxdim_mm) or maxdim_mm <= 0.0):
            raise ValueError(f"maxdim_mm must be finite and > 0, got {maxdim_mm!r}.")
        if min_freq_hz is not None and (not np.isfinite(min_freq_hz) or min_freq_hz < 0.0):
            raise ValueError(f"min_freq_hz must be finite and >= 0, got {min_freq_hz!r}.")
        if min_freq_hz == 0.0:
            min_freq_hz = None
        if max_stress_mpa is not None and (not np.isfinite(max_stress_mpa) or max_stress_mpa <= 0.0):
            raise ValueError(f"max_stress_mpa must be finite and > 0, got {max_stress_mpa!r}.")
        if initial_density is not None and (
            not np.isfinite(initial_density) or initial_density <= 0.0 or initial_density > 1.0
        ):
            raise ValueError(f"initial_density must be finite and in (0, 1], got {initial_density!r}.")
        if use_pc_rb is not None and use_rb_recycle is not None and bool(use_pc_rb) != bool(use_rb_recycle):
            raise ValueError("Conflicting values passed for use_pc_rb and legacy alias use_rb_recycle.")
        pc_rb_arg = use_pc_rb if use_pc_rb is not None else use_rb_recycle
        if dynamic_method not in ("esl", "modal_adjoint", "direct_adjoint"):
            raise ValueError(f"Unsupported dynamic_method={dynamic_method!r}")
        has_dynamic = any(isinstance(lc, DynamicMBDLoadCase) for lc in self.loadcases)
        use_beyond_esl = has_dynamic and dynamic_method in ("modal_adjoint", "direct_adjoint")

        opt_norm = "oc" if optimizer == "native_oc" else optimizer
        if opt_norm not in ("oc", "nlopt_ccsaq", "nlopt_mma"):
            raise ValueError(f"Unsupported optimizer={optimizer!r}. Expected 'oc', 'nlopt_ccsaq', or 'nlopt_mma'.")
        optimizer_eff: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = opt_norm  # type: ignore[assignment]
        if optimizer_eff == "oc" and (
            min_freq_hz is not None
            or max_stress_mpa is not None
            or maxdim_mm is not None
            or use_beyond_esl
        ):
            optimizer_eff = "nlopt_ccsaq"
        use_nlopt = optimizer_eff in ("nlopt_ccsaq", "nlopt_mma")

        mesh = self.mesh
        sym = self.symmetry if symmetry is None else symmetry
        proc = self.process_constraint if process_constraint is None else process_constraint
        if has_dynamic and outer_esl_iters is not None and inner_esl_iters is not None:
            total_iters = max(1, int(outer_esl_iters)) * max(1, int(inner_esl_iters))
        else:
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
                process_axis=process_axis,
                draw_reverse=draw_reverse,
                split_index=split_index,
                cyclic_order=cyclic_order,
                cyclic_axis=cyclic_axis,
                maxdim_mm=maxdim_mm,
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
                adaptive_stress_scale=adaptive_stress_scale,
                exclude_non_design_stress=exclude_non_design_stress,
                freq_ks_kappa=freq_ks_kappa,
                freq_n_modes=freq_n_modes,
                nlopt_xtol_rel=nlopt_xtol_rel,
                nlopt_ftol_rel=nlopt_ftol_rel,
                pgd_n_modes=pgd_n_modes,
                pgd_n_als=pgd_n_als,
                pgd_tol=pgd_tol,
                pgd_preset=pgd_preset,
                pgd_refined=pgd_refined,
                inn_enhanced=inn_enhanced,
                use_chidenn=use_chidenn,
                chidenn_p1_finish=chidenn_p1_finish,
                use_itd_bc=use_itd_bc,
                use_pc_rb=use_pc_rb,
                use_rb_recycle=use_rb_recycle,
                preconditioner=preconditioner,
                gmg_config=gmg_config,
                rb_max_basis=rb_max_basis,
                rb_tol=rb_tol,
                fast_iter=fast_iter,
                normalize_loadcases=normalize_loadcases,
                mma_obj_scale=mma_obj_scale,
                initial_density=initial_density,
                dynamic_method="esl",
                two_stage_esl_warmstart=False,
                on_step=on_step,
                cancel_event=cancel_event,
            )
            if stage1_res.rho_design_3d is not None:
                warm_start_rho = stage1_res.rho_design_3d.copy()
                warm_start_is_design = True
            else:
                warm_start_rho = stage1_res.rho_3d.copy()
                warm_start_is_design = False
            stage1_cont = stage1_res.metadata.get("continue_state")
            if isinstance(stage1_cont, dict):
                continue_state = {**stage1_cont, "last_c_scale": 0.0}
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
            if outer_esl_iters is not None and inner_esl_iters is not None:
                n_outer = max(1, int(outer_esl_iters))
                cycle_counts = [max(1, int(inner_esl_iters))] * n_outer
            elif outer_esl_iters is not None:
                n_outer = max(1, min(int(outer_esl_iters), total_iters))
                base_q, rem = divmod(total_iters, n_outer)
                cycle_counts = [base_q + (1 if c < rem else 0) for c in range(n_outer)]
            elif two_stage_esl_warmstart and stage1_iters_used > 0:
                n_outer = 1
                cycle_counts = [total_iters]
            else:
                n_outer = 2 if total_iters >= 8 else 1
                base_q, rem = divmod(total_iters, n_outer)
                cycle_counts = [base_q + (1 if c < rem else 0) for c in range(n_outer)]
        elif not has_dynamic:
            if use_nlopt and reg.enable_beta_continuation and outer_esl_iters is None:
                if total_iters >= 16:
                    n_outer = min(4, max(2, total_iters // 10))
                elif total_iters >= 8:
                    n_outer = 2
                else:
                    n_outer = 1
            else:
                n_outer = 1
            base_q, rem = divmod(total_iters, n_outer)
            cycle_counts = [base_q + (1 if c < rem else 0) for c in range(n_outer)]
        elif outer_esl_iters is not None and inner_esl_iters is not None:
            n_outer = max(1, int(outer_esl_iters))
            cycle_counts = [max(1, int(inner_esl_iters))] * n_outer
        elif outer_esl_iters is None:
            n_outer = 2 if total_iters >= 4 else 1
            base_q, rem = divmod(total_iters, n_outer)
            cycle_counts = [base_q + (1 if c < rem else 0) for c in range(n_outer)]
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

        nonvoid_mask_init = ~self.void_mask
        nd_nonvoid = int(np.sum(self.non_design_mask & nonvoid_mask_init))
        n_nonvoid_init = max(int(np.sum(nonvoid_mask_init)), 1)
        phi_nd = float(nd_nonvoid) / float(n_nonvoid_init)
        rho_min = 1e-3
        min_feasible_vf = phi_nd + rho_min * (1.0 - phi_nd)
        if float(vol_frac) < min_feasible_vf - 1e-6:
            raise ValueError(
                f"Target vol_frac={vol_frac:.3f} is infeasible: non-design fraction is {phi_nd:.3f} "
                f"(minimum achievable vol_frac >= {min_feasible_vf:.3f})."
            )
        init_vf = float(vol_frac if initial_density is None else initial_density)
        warm_start_applied = bool(
            warm_start_rho is not None and warm_start_rho.shape == (mesh.nx, mesh.ny, mesh.nz)
        )
        # initial_density feasibility only gates the uniform cold-start path; when a
        # warm start is applied it is ignored (reported effective value = warm volume).
        if not warm_start_applied and init_vf < min_feasible_vf - 1e-6:
            raise ValueError(
                f"initial_density={init_vf:.3f} is infeasible: non-design fraction is {phi_nd:.3f} "
                f"(minimum achievable initial density >= {min_feasible_vf:.3f})."
            )
        des_init_val = float(np.clip((init_vf - phi_nd) / max(1.0 - phi_nd, 1e-12), rho_min, 1.0))

        if warm_start_applied:
            rho = np.clip(np.asarray(warm_start_rho, dtype=np.float64), rho_min, 1.0).copy()
            rho[self.non_design_mask] = 1.0
            rho[self.void_mask] = rho_min
            init_vf_effective = float(np.mean(rho[nonvoid_mask_init]))
        else:
            rho = np.full((mesh.nx, mesh.ny, mesh.nz), des_init_val, dtype=np.float64)
            init_vf_effective = init_vf
        rho[self.non_design_mask] = 1.0
        rho[self.void_mask] = rho_min

        E_min = mesh.e_min_ratio * mesh.E0
        comp_history: list[float] = []
        case_compliances: dict[str, float] = {}
        elem_energy = np.zeros(mesh.n_elems, dtype=np.float64)
        max_disp_mm = 0.0
        K_final = None
        lu_final = None

        def _free_lu(fac: Any) -> None:
            if fac is not None and hasattr(fac, "free_memory"):
                fac.free_memory()

        r_phys_mm = _default_filter_radius_mm(mesh, reg, self.mindim_voxels)
        helmholtz = HelmholtzFilter3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz,
            dx=mesh.dx, dy=mesh.dy, dz=mesh.dz,
            radius_mm=r_phys_mm,
        )
        design_mask = (~self.void_mask) & (~self.non_design_mask)

        def _default_proc_axis() -> int:
            if process_axis is not None:
                return int(process_axis)
            if proc == "radial_draw":
                return 0
            if proc == "extrusion":
                return 1
            return 2

        eff_proc_axis = _default_proc_axis()

        def _filter_forward_and_vjp(rho_in: np.ndarray) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
            """Apply H -> S -> P -> M (MINDIM opening) forward and return exact reverse pullback M^T o P^T o S^T o H^T."""
            rt = helmholtz.forward(rho_in) if reg.enable_helmholtz_filter else rho_in.copy()
            if sym != "none":
                rt = apply_symmetry_3d(rt, mode=sym, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
            proc_vjp: Callable[[np.ndarray], np.ndarray] | None = None
            if proc == "single_draw":
                rt, proc_vjp = single_draw_forward_and_vjp(rt, axis=eff_proc_axis, reverse=draw_reverse)
            elif proc == "split_draw":
                rt, proc_vjp = split_draw_forward_and_vjp(rt, axis=eff_proc_axis, split_index=split_index)
            elif proc == "radial_draw":
                rt, proc_vjp = radial_draw_forward_and_vjp(rt, axis=eff_proc_axis)
            elif proc == "extrusion":
                from wht_hto.optimization.manufacturing_filters import apply_extrusion_3d

                rt = apply_extrusion_3d(rt, axis=eff_proc_axis)
                proc_vjp = lambda g: apply_extrusion_adjoint_3d(g, axis=eff_proc_axis)
            elif proc == "am_overhang":
                rt, proc_vjp = am_overhang_forward_and_vjp(rt, build_axis=eff_proc_axis)
            mindim_vjp: Callable[[np.ndarray], np.ndarray] | None = None
            if self.mindim_voxels > 1:
                rt, mindim_vjp = mindim_opening_forward_and_vjp(rt, self.mindim_voxels)

            def _pullback(grad_tilde: np.ndarray) -> np.ndarray:
                out = mindim_vjp(grad_tilde) if mindim_vjp is not None else grad_tilde.copy()
                out = proc_vjp(out) if proc_vjp is not None else out
                if sym != "none":
                    out = apply_symmetry_adjoint_3d(out, mode=sym, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
                if reg.enable_helmholtz_filter:
                    out = helmholtz.adjoint(out)
                return out

            return rt, _pullback

        def _affine_floor(rp_raw: np.ndarray, drp_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """C-infinity affine floor preventing dead-gradient zones at 0 and 1."""
            rp_out = rho_min + (1.0 - rho_min) * rp_raw
            drp_out = (1.0 - rho_min) * drp_raw
            rp_out[self.non_design_mask] = 1.0
            rp_out[self.void_mask] = rho_min
            drp_out[self.non_design_mask | self.void_mask] = 0.0
            return rp_out, drp_out

        iter_offset = int(continue_state.get("completed_iters", 0)) if continue_state else 0
        prev_total_ref = int(continue_state.get("total_iters_ref", 0)) if continue_state else 0
        beta_total_ref = max(prev_total_ref, iter_offset + total_iters)
        prev_beta_cont: float | None = (
            float(continue_state["last_beta"])
            if (continue_state and continue_state.get("last_beta") is not None)
            else None
        )
        prev_c_scale_cont: float = (
            float(continue_state["last_c_scale"])
            if (continue_state and continue_state.get("last_c_scale") is not None)
            else 0.0
        )

        def _project_rho_preview(rho_in: np.ndarray, global_it: int) -> np.ndarray:
            rt, _ = _filter_forward_and_vjp(rho_in)
            if not reg.enable_beta_continuation:
                beta_p = reg.beta_init
            elif use_nlopt and prev_beta_cont is not None:
                beta_p = float(min(reg.beta_max, max(reg.beta_init, prev_beta_cont)))
            else:
                beta_p = beta_continuation_value(
                    global_it, beta_total_ref, beta_min=reg.beta_init, beta_max=reg.beta_max
                )
                if prev_beta_cont is not None:
                    beta_p = float(min(reg.beta_max, max(beta_p, prev_beta_cont)))
            if reg.enable_robust_projection:
                rp_raw, drp_raw = robust_three_field_projections(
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
                rp_raw, drp_raw, _ = heaviside_project_with_eta_deriv(rt, beta=beta_p, eta=eta_p)
            else:
                rp_raw, drp_raw = rt, np.ones_like(rt)
            rp, _ = _affine_floor(rp_raw, drp_raw)
            return rp

        is_default_x0_fixed = (
            self.fixed_dofs is None
            and np.array_equal(np.sort(self.fixed_nodes), np.sort(mesh.axis_A_nodes))
        )
        feat = self._inspect_problem_routing_features(fixed_dofs)
        has_spcd_lc = bool(feat["has_spcd_lc"])
        has_nonplanar_bc = bool(feat["has_nonplanar_bc"])
        is_cuda_active = bool(feat["is_cuda"])

        solver_plan = resolve_smart_solver_plan(
            solver_mode=solver_mode,
            preconditioner=preconditioner,
            use_pc_rb=pc_rb_arg,
            use_itd_bc=use_itd_bc,
            use_chidenn=bool(use_chidenn),
            use_beyond_esl=use_beyond_esl,
            use_nlopt=use_nlopt,
            has_spcd_lc=has_spcd_lc,
            has_subcell_vol_frac=bool(feat["has_subcell_vol_frac"]),
            has_nonplanar_bc=has_nonplanar_bc,
            min_freq_hz=min_freq_hz,
            max_stress_mpa=max_stress_mpa,
            is_free_free=bool(feat["is_free_free"]),
            nx=mesh.nx,
            ny=mesh.ny,
            nz=mesh.nz,
            dx=mesh.dx,
            dy=mesh.dy,
            dz=mesh.dz,
            n_dof=mesh.n_dof,
            n_loadcases=len(self.loadcases),
            fill_ratio=float(feat["fill_ratio"]),
            is_cuda=is_cuda_active,
            pardiso_available=is_pardiso_available(),
        )
        solver_rankings = [
            c.to_dict()
            for c in recommend_solvers(
                mesh_type="structured_h8",
                matrix_type="spd",
                nx=mesh.nx,
                ny=mesh.ny,
                nz=mesh.nz,
                dx=mesh.dx,
                dy=mesh.dy,
                dz=mesh.dz,
                n_dof=mesh.n_dof,
                n_elems=mesh.n_elems,
                n_loadcases=max(len(self.loadcases), 1),
                fill_ratio=float(feat["fill_ratio"]),
                has_subcell_vol_frac=bool(feat["has_subcell_vol_frac"]),
                has_nonplanar_bc=has_nonplanar_bc,
                has_spcd_lc=has_spcd_lc,
                is_free_free=bool(feat["is_free_free"]),
                use_beyond_esl=use_beyond_esl,
                use_nlopt=use_nlopt,
                min_freq_hz=min_freq_hz,
                max_stress_mpa=max_stress_mpa,
                is_cuda=is_cuda_active,
                pardiso_available=is_pardiso_available(),
            ).candidates
        ]
        effective_solver: Literal["fem_3d", "hidenn_td", "hidenn_pcg"] = solver_plan.effective_solver
        use_rb_recycle_eff = bool(solver_plan.use_pc_rb)
        use_itd_bc_eff = bool(solver_plan.use_itd_bc)
        eff_precond_pcg: Literal["block_jacobi", "gmg"] = (
            "gmg" if solver_plan.effective_preconditioner == "gmg" else "block_jacobi"
        )
        eff_gmg_config = gmg_config
        if eff_gmg_config is None and eff_precond_pcg == "gmg" and is_cuda_active:
            eff_gmg_config = GMGConfig(device=self.compute_context.active_device, use_warp_kernels=True)
        in_final_polish: bool = False

        pgd_cfg = resolve_pgd_preset(
            pgd_preset,
            pgd_refined=pgd_refined,
            inn_enhanced=inn_enhanced,
            pgd_n_modes=pgd_n_modes,
            pgd_tol=pgd_tol,
        )
        pgd_refined_eff = bool(pgd_cfg["inn_enhanced"])
        pgd_modes_cfg = int(pgd_cfg["max_modes"])
        pgd_tol_cfg = float(pgd_cfg["pgd_tol"])
        pgd_adaptive_cap = bool(pgd_cfg["adaptive_mode_cap"])
        pgd_bf_passes = int(pgd_cfg["backfit_passes"])
        pgd_bf_top_k = int(pgd_cfg["backfit_top_k"])
        pgd_preset_name = pgd_cfg["preset_name"]

        use_pgd_td = effective_solver == "hidenn_td"
        use_hybrid_td = effective_solver == "hidenn_pcg"
        itd_active = bool(use_itd_bc_eff and (use_hybrid_td or use_pgd_td))
        itd_blending_cache: dict[str, ITDBlendingField] = {}
        last_itd_leakage: float = 0.0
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
        prev_cp_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        prev_td_modes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        rb_spaces: dict[str, OnTheFlyRBSpace] = {}
        total_pcg_iters: int = 0
        total_rb_matvecs: int = 0
        rb_fast_accepts: int = 0
        rb_total_solves: int = 0
        pcg_iters_history: list[int] = []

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
            lu_loc = factorize_sparse(K_ff_loc, matrix_type="spd")

            rf = rho_field_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)

            dyn_cases = [lc for lc in self.loadcases if isinstance(lc, DynamicMBDLoadCase)]
            static_cases = [c for c in solver_cases_cur if c["kind"] != "spcd" and not c.get("is_esl", False)]
            all_weights = [float(lc.weight) for lc in dyn_cases] + [float(c["weight"]) for c in static_cases]
            w_sum = max(sum(all_weights), 1e-18)

            obj_total = 0.0
            grad_total = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
            cc_map: dict[str, float] = {}
            max_daf_cur = 1.0

            for lc in dyn_cases:
                ts_lc = lc.axis_scaled_timeseries()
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
                                ts_lc,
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
                        ts_lc,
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
                                ts_lc,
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
                        ts_lc,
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
            spcd_list_aux: list[np.ndarray | None] = []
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
                spcd_list_aux.append(None)
                if not cspec.get("is_esl", False):
                    w_sc = float(cspec["weight"]) / w_sum
                    c_sc = float(np.sum(E_el * ce))
                    obj_total += w_sc * c_sc
                    grad_total += w_sc * (-dE_dr * ce).reshape(mesh.nx, mesh.ny, mesh.nz)
                    cc_map[cspec["name"]] = c_sc

            field_aux["K_full"] = K_loc
            field_aux["spcd_dofs_list"] = spcd_list_aux
            field_aux["u_list"] = u_list
            daf_val = max_daf_cur
            field_aux["u_list"] = u_list
            return float(obj_total), grad_total, e_rep, md_rep, cc_map, K_ff_loc, lu_loc, u_list, kin_list

        def _eval_field(
            rho_field_3d: np.ndarray,
            solver_cases_cur: list[dict[str, Any]],
            total_w_cur: float,
        ) -> tuple[float, np.ndarray, np.ndarray, float, dict[str, float], Any, Any, list[np.ndarray], list[dict[str, np.ndarray] | None]]:
            nonlocal last_cp_rel_err, last_cp_rank, last_pgd_modes, last_pcg_iters, last_backfit_accepted
            nonlocal td_solver, td_solver_p1, p1_switched, last_itd_leakage, prev_cp_factors
            nonlocal total_pcg_iters, total_rb_matvecs, rb_fast_accepts, rb_total_solves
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
                prev_cp_factors = None
                prev_td_modes.clear()
                p1_switched = True
            active_chidenn = bool(use_chidenn and (not p1_switched))
            has_spcd = any(c["kind"] == "spcd" for c in solver_cases_cur)
            all_spcd = bool(solver_cases_cur) and all(c["kind"] == "spcd" for c in solver_cases_cur)
            need_nlopt_direct = bool(use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None))
            need_fem = (
                (not (use_pgd_td or use_hybrid_td))
                or (has_spcd and not itd_active)
                or need_nlopt_direct
            )
            skip_free_lu = bool(
                (use_pgd_td or use_hybrid_td)
                and has_spcd
                and (not itd_active)
                and all_spcd
                and (not need_nlopt_direct)
            )
            K_loc = None
            K_ff_loc = None
            lu_loc = None
            if need_fem:
                K_loc = mesh.assemble_K(rho_field_3d, penal=penal)
                if not skip_free_lu:
                    K_ff_loc = K_loc[free_dofs][:, free_dofs].tocsc()
                    lu_loc = factorize_sparse(K_ff_loc, matrix_type="spd")

            rf = rho_field_3d.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)
            E_3d = E_el.reshape(mesh.nx, mesh.ny, mesh.nz)
            if itd_active and self.elem_vol_frac is not None:
                _vf_sub = np.asarray(self.elem_vol_frac, dtype=np.float64).ravel()
                E_el_eff = E_el * _vf_sub
                dE_dr_eff = dE_dr * _vf_sub
            else:
                E_el_eff = E_el
                dE_dr_eff = dE_dr

            op_td = None
            if (use_pgd_td or use_hybrid_td) and td_solver is not None:
                op_needed = bool(use_pgd_td and not itd_active)
                if op_needed:
                    op_td = td_solver.build_separated_operator(
                        E_3d,
                        rank_rho=12,
                        max_rank=32 if use_pgd_td else 24,
                        adaptive_tol=(0.04 if fast_iter else 0.02) if use_pgd_td else (0.08 if fast_iter else 0.05),
                        n_als_cp=(6 if prev_cp_factors is not None else (8 if fast_iter else 15)) if use_pgd_td else (8 if fast_iter else 15),
                        init_factors=prev_cp_factors if use_pgd_td else None,
                    )
                    if use_pgd_td and op_td.cp_factors is not None:
                        prev_cp_factors = op_td.cp_factors
                    last_cp_rel_err = round(float(op_td.cp_rel_err), 5)
                    last_cp_rank = int(op_td.effective_rank or op_td.R)

            c_l: list[float] = []
            dc_l: list[np.ndarray] = []
            e_l: list[np.ndarray] = []
            u_list: list[np.ndarray] = []
            kin_list: list[dict[str, np.ndarray] | None] = []
            spcd_list_aux: list[np.ndarray | None] = []
            md = 0.0
            cc: dict[str, float] = {}

            # Lazily construct and reuse a single GMG hierarchy across non-SPCD loadcases in this TO evaluation.
            shared_gmg_std: GeometricMultigridPreconditioner3D | None = None
            shared_gmg_itd: GeometricMultigridPreconditioner3D | None = None
            n_non_spcd = sum(1 for _cs in solver_cases_cur if _cs["kind"] != "spcd")
            use_lazy_shared_gmg = bool(
                use_hybrid_td and eff_precond_pcg == "gmg" and td_solver is not None and n_non_spcd > 1
            )

            def _get_shared_gmg_itd() -> GeometricMultigridPreconditioner3D:
                nonlocal shared_gmg_itd
                if shared_gmg_itd is None:
                    assert td_solver is not None
                    bl_def = itd_blending_cache.get("__default_fixed__")
                    if bl_def is None:
                        bl_def = build_itd_blending_from_fixed_dofs(
                            fixed_dofs,
                            mesh.nnx,
                            mesh.nny,
                            mesh.nnz,
                            mesh.coords,
                            delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                            profile="tanh",
                            elem_vol_frac=self.elem_vol_frac,
                        )
                        itd_blending_cache["__default_fixed__"] = bl_def
                    e_eff_gmg = (
                        E_3d * np.asarray(bl_def.elem_vol_frac, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
                        if bl_def.elem_vol_frac is not None
                        else E_3d
                    )
                    shared_gmg_itd = GeometricMultigridPreconditioner3D(
                        td_solver, e_eff_gmg, phi_3d=bl_def.phi_3d, config=eff_gmg_config
                    )
                return shared_gmg_itd

            def _get_shared_gmg_std() -> GeometricMultigridPreconditioner3D:
                nonlocal shared_gmg_std
                if shared_gmg_std is None:
                    assert td_solver is not None
                    fx_mask_gmg = np.zeros(mesh.n_dof, dtype=bool)
                    if fixed_dofs.size > 0:
                        fx_mask_gmg[np.asarray(fixed_dofs, dtype=np.int64)] = True
                    shared_gmg_std = GeometricMultigridPreconditioner3D(
                        td_solver, E_3d, fixed_mask=fx_mask_gmg, config=eff_gmg_config
                    )
                return shared_gmg_std

            try:
              for cspec in solver_cases_cur:
                kin = cspec.get("inertia_kinematics")
                if kin is not None:
                    f_tot = cspec["f_base"] + compute_dalembert_nodal_forces(mesh, rho_field_3d, **kin)
                else:
                    f_tot = cspec["f_base"]
                if itd_active and td_solver is not None:
                    if cspec["kind"] == "spcd":
                        cache_key = f"spcd::{cspec['name']}"
                        blending_case = itd_blending_cache.get(cache_key)
                        if blending_case is None:
                            spcd_map = {
                                int(d): float(v)
                                for d, v in zip(cspec["spcd_dofs"], cspec["spcd_vals"])
                            }
                            blending_case = build_itd_blending_from_fixed_dofs(
                                cspec["spcd_dofs"],
                                mesh.nnx,
                                mesh.nny,
                                mesh.nnz,
                                mesh.coords,
                                delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                                spcd_values=spcd_map,
                                profile="tanh",
                                elem_vol_frac=self.elem_vol_frac,
                            )
                            itd_blending_cache[cache_key] = blending_case
                    else:
                        blending_case = itd_blending_cache.get("__default_fixed__")
                        if blending_case is None:
                            blending_case = build_itd_blending_from_fixed_dofs(
                                fixed_dofs,
                                mesh.nnx,
                                mesh.nny,
                                mesh.nnz,
                                mesh.coords,
                                delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                                profile="tanh",
                                elem_vol_frac=self.elem_vol_frac,
                            )
                            itd_blending_cache["__default_fixed__"] = blending_case
                    if use_pgd_td:
                        itd_sol = solve_itd_pure_pgd_als(
                            td_solver,
                            E_3d,
                            f_tot,
                            blending_case,
                            max_modes=min(pgd_modes_cfg, 8) if fast_iter else pgd_modes_cfg,
                            n_als=min(pgd_n_als, 3) if fast_iter else pgd_n_als,
                            pgd_tol=max(pgd_tol_cfg, 1e-3) if fast_iter else pgd_tol_cfg,
                            backfit_passes=pgd_bf_passes,
                            backfit_top_k=pgd_bf_top_k,
                            inn_enhanced=pgd_refined_eff,
                            init_modes=prev_td_modes.get(cspec["name"]),
                        )
                        u = itd_sol.reconstruct_u_glob()
                        last_cp_rel_err = 0.0
                        last_cp_rank = 0
                        last_pgd_modes = int(itd_sol.n_modes)
                        last_backfit_accepted = int(itd_sol.backfit_accepted)
                        last_pcg_iters = 0
                        if itd_sol.n_modes > 0:
                            prev_td_modes[cspec["name"]] = (itd_sol.X_modes, itd_sol.Y_modes, itd_sol.Z_modes)
                        prev_u_cache[cspec["name"]] = u
                    else:
                        u_prev_case = prev_u_cache.get(cspec["name"])
                        is_final_polish = bool(in_final_polish or global_it >= total_iters - 2)
                        if fast_iter and not is_final_polish:
                            max_it_pcg = 250
                            pcg_tol_eff = 1e-5
                        elif is_final_polish:
                            max_it_pcg = (400 if u_prev_case is not None else 700) if active_chidenn else 1000
                            pcg_tol_eff = 1e-7
                        else:
                            max_it_pcg = (350 if u_prev_case is not None else 600) if active_chidenn else 900
                            pcg_tol_eff = 1e-6
                        rb_free_mask = blending_case.phi_3d.ravel() > 0.0
                        rb_obj: OnTheFlyRBSpace | None = None
                        defl_mat_itd: np.ndarray | None = None
                        defl_acc_tol_itd: float | None = None
                        if use_rb_recycle_eff and cspec["kind"] != "spcd":
                            rb_obj = rb_spaces.setdefault(cspec["name"], OnTheFlyRBSpace(max_basis=rb_max_basis))
                            rb_total_solves += 1
                            defl_mat_itd = rb_obj.get_basis_matrix()
                            if defl_mat_itd is not None:
                                total_rb_matvecs += int(defl_mat_itd.shape[0])
                                defl_acc_tol_itd = min(rb_tol, 1e-5) if is_final_polish else rb_tol
                        itd_sol = solve_itd_blended_pcg(
                            td_solver,
                            E_3d,
                            f_tot,
                            blending_case,
                            pcg_tol=pcg_tol_eff,
                            max_pcg_iter=max_it_pcg,
                            u_init=u_prev_case,
                            deflation_basis=defl_mat_itd,
                            deflation_accept_tol=defl_acc_tol_itd,
                            preconditioner=eff_precond_pcg,
                            gmg_config=eff_gmg_config,
                            gmg_factory=(_get_shared_gmg_itd if (use_lazy_shared_gmg and cspec["kind"] != "spcd") else None),
                        )
                        u = itd_sol.reconstruct_u_glob()
                        last_pcg_iters = int(itd_sol.pcg_iters)
                        total_pcg_iters += last_pcg_iters
                        pcg_iters_history.append(last_pcg_iters)
                        if rb_obj is not None:
                            if last_pcg_iters == 0 and defl_mat_itd is not None:
                                rb_fast_accepts += 1
                            else:
                                rb_obj.push(u, rb_free_mask)
                        prev_u_cache[cspec["name"]] = u
                    mask_c = blending_case.phi_3d.ravel() <= 0.0
                    if np.any(mask_c):
                        leak_c = float(np.max(np.abs(u[mask_c] - blending_case.lift_g_3d.ravel()[mask_c])))
                        last_itd_leakage = max(last_itd_leakage, leak_c)
                elif cspec["kind"] == "spcd":
                    u, _ = solve_with_enforced_displacement(K_loc, f_tot, cspec["spcd_dofs"], cspec["spcd_vals"])
                elif use_pgd_td and td_solver is not None and op_td is not None:
                    pgd_sol = td_solver.solve_pure_pgd_als(
                        op_td,
                        f_tot,
                        max_modes=min(pgd_modes_cfg, 8) if fast_iter else pgd_modes_cfg,
                        n_als=min(pgd_n_als, 3) if fast_iter else pgd_n_als,
                        pgd_tol=max(pgd_tol_cfg, 1e-3) if fast_iter else pgd_tol_cfg,
                        fixed_dofs=None if is_default_x0_fixed else fixed_dofs,
                        inn_enhanced=pgd_refined_eff,
                        adaptive_mode_cap=pgd_adaptive_cap,
                        backfit_passes=pgd_bf_passes,
                        backfit_top_k=pgd_bf_top_k,
                        init_modes=prev_td_modes.get(cspec["name"]),
                    )
                    u = pgd_sol.reconstruct_u_glob()
                    if pgd_sol.n_modes > 0:
                        prev_td_modes[cspec["name"]] = (pgd_sol.X_modes, pgd_sol.Y_modes, pgd_sol.Z_modes)
                    last_pgd_modes = int(pgd_sol.n_modes)
                    last_backfit_accepted = int(pgd_sol.backfit_accepted)
                elif use_hybrid_td and td_solver is not None:
                    u_prev_case = prev_u_cache.get(cspec["name"])
                    is_final_polish = bool(in_final_polish or global_it >= total_iters - 2)
                    if fast_iter and not is_final_polish:
                        max_it_pcg = 200
                        pcg_tol_eff = 1e-4
                    else:
                        max_it_pcg = (300 if u_prev_case is not None else 500) if active_chidenn else 800
                        pcg_tol_eff = 1e-6 if (fast_iter and is_final_polish) else (1e-5 if active_chidenn else 1e-6)
                    rb_free_mask_h = np.ones(mesh.n_dof, dtype=bool)
                    rb_free_mask_h[fixed_dofs] = False
                    rb_obj_h: OnTheFlyRBSpace | None = None
                    defl_mat: np.ndarray | None = None
                    defl_acc_tol: float | None = None
                    pgd_modes_eff = 0
                    if use_rb_recycle_eff:
                        rb_obj_h = rb_spaces.setdefault(cspec["name"], OnTheFlyRBSpace(max_basis=rb_max_basis))
                        rb_total_solves += 1
                        defl_mat = rb_obj_h.get_basis_matrix()
                        if defl_mat is not None:
                            total_rb_matvecs += int(defl_mat.shape[0])
                            defl_acc_tol = min(rb_tol, 1e-5) if is_final_polish else rb_tol
                    hyb_sol = td_solver.solve_hybrid_pgd_pcg(
                        E_3d,
                        f_tot,
                        op=op_td,
                        fixed_dofs=fixed_dofs,
                        inn_enhanced=inn_enhanced,
                        pgd_modes=pgd_modes_eff,
                        pgd_als=pgd_n_als,
                        pcg_tol=pcg_tol_eff,
                        max_pcg_iter=max_it_pcg,
                        u_init=u_prev_case,
                        deflation_basis=defl_mat,
                        deflation_accept_tol=defl_acc_tol,
                        preconditioner=eff_precond_pcg,
                        gmg_config=eff_gmg_config,
                        gmg_factory=(_get_shared_gmg_std if use_lazy_shared_gmg else None),
                    )
                    u = hyb_sol.reconstruct_u_glob()
                    if hyb_sol.n_modes > 0:
                        last_pgd_modes = int(hyb_sol.n_modes)
                    last_pcg_iters = int(hyb_sol.pcg_iters)
                    total_pcg_iters += last_pcg_iters
                    pcg_iters_history.append(last_pcg_iters)
                    last_backfit_accepted = int(hyb_sol.backfit_accepted)
                    if rb_obj_h is not None:
                        if last_pcg_iters == 0 and defl_mat is not None:
                            rb_fast_accepts += 1
                        else:
                            rb_obj_h.push(u, rb_free_mask_h)
                    prev_u_cache[cspec["name"]] = u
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
                c_val = float(np.sum(E_el_eff * ce))
                if cspec["kind"] == "spcd":
                    # Exact compliance derivative for fixed Dirichlet displacement u_p is +dE_dr * u_e^T Ke0 u_e.
                    dc_case = +dE_dr_eff * ce
                else:
                    dc_case = -dE_dr_eff * ce
                if include_inertia_sensitivity and kin is not None:
                    dc_case = dc_case + 2.0 * compute_dalembert_sensitivity_u_dot_df(
                        mesh, rho_field_3d, u, **kin
                    )
                c_l.append(c_val)
                dc_l.append(dc_case)
                e_l.append(E_el_eff * ce)
                u_list.append(u)
                kin_list.append(kin)
                spcd_list_aux.append(cspec["spcd_dofs"] if cspec["kind"] == "spcd" else None)
                cc[cspec["name"]] = c_val
            finally:
                if shared_gmg_std is not None:
                    shared_gmg_std.close()
                if shared_gmg_itd is not None:
                    shared_gmg_itd.close()

            field_aux["K_full"] = K_loc
            field_aux["spcd_dofs_list"] = spcd_list_aux
            field_aux["u_list"] = u_list

            if normalize_loadcases and len(c_l) > 1:
                for cspec_k, c_val_k in zip(solver_cases_cur, c_l):
                    nm_k = cspec_k["name"]
                    if nm_k not in case_ref_compliances:
                        case_ref_compliances[nm_k] = max(float(c_val_k), 1e-12)
                c_eff_l = [c_k / case_ref_compliances[cspec_k["name"]] for cspec_k, c_k in zip(solver_cases_cur, c_l)]
                dc_eff_l = [dc_k / case_ref_compliances[cspec_k["name"]] for cspec_k, dc_k in zip(solver_cases_cur, dc_l)]
            else:
                c_eff_l = c_l
                dc_eff_l = dc_l

            if aggregation == "ks_minmax" and len(c_eff_l) > 1:
                c_arr = np.asarray(c_eff_l, dtype=np.float64)
                if ks_scale_ref["val"] <= 0.0:
                    ks_scale_ref["val"] = max(float(np.max(c_arr)), 1e-18)
                c_scale = ks_scale_ref["val"]
                ks_val, ks_w = ks_aggregation_with_grad(c_arr / c_scale, kappa=ks_kappa, conservative=True)
                oc = ks_val * c_scale
                dcf = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_w, dc_eff_l))
                eel = sum(float(w_k) * e_k for w_k, e_k in zip(ks_w, e_l))
            else:
                weights = [c["weight"] / total_w_cur for c in solver_cases_cur]
                oc = sum(w * c for w, c in zip(weights, c_eff_l))
                dcf = sum(w * dc for w, dc in zip(weights, dc_eff_l))
                eel = sum(w * ek for w, ek in zip(weights, e_l))
            return float(oc), dcf.reshape(mesh.nx, mesh.ny, mesh.nz), eel, md, cc, K_ff_loc, lu_loc, u_list, kin_list

        case_ref_compliances: dict[str, float] = {}
        field_aux: dict[str, Any] = {"K_full": None, "spcd_dofs_list": None, "u_list": []}
        ks_scale_ref: dict[str, float] = {"val": 0.0}
        robust_scale_ref: dict[str, float] = {"val": 0.0}
        stress_c_k: float = float(continue_state.get("last_stress_c_k", 1.0)) if continue_state else 1.0
        cancelled_flag: bool = False
        best_state_track: dict[str, Any] = {"obj": float("inf"), "rho_phys": None, "rho_design": None, "elem_energy": None}
        eval_step_counter: int = 0
        outer_esl_history: list[OuterESLCycleRecord] = []
        prev_modal_corr: dict[str, np.ndarray] | None = None
        prev_f_stack: np.ndarray | None = None
        prev_rho_phys: np.ndarray | None = None
        rho_phys = rho.copy()
        global_it = iter_offset
        last_beta_used: float = float(prev_beta_cont) if prev_beta_cont is not None else float(reg.beta_init)
        last_c_scale_used: float = float(prev_c_scale_cont)
        nlopt_total_evals = 0
        last_freq_g: float | None = None
        last_stress_g: float | None = None
        last_sigma_pn: float | None = None
        last_maxdim_g: float | None = None
        solver_cases: list[dict[str, Any]] = []
        extracted_records: list[dict[str, Any]] = []
        rbe_err = 0.0
        daf_val = 1.0
        ts_preview: dict[str, Any] = {"t_ms": [0.0], "Fx": [0.0], "Fy": [0.0], "Fz": [0.0], "Mx_Nm": [0.0], "My_Nm": [0.0], "Mz_Nm": [0.0], "esl_t_ms": []}
        nonvoid_mask = ~self.void_mask
        n_nonvoid = max(int(np.sum(nonvoid_mask)), 1)
        dg_vol_phys = np.where(nonvoid_mask, 1.0 / n_nonvoid, 0.0).astype(np.float64)
        stress_active_mask = design_mask if exclude_non_design_stress else nonvoid_mask

        for outer_m, n_inner in enumerate(cycle_counts):
            if n_inner <= 0:
                continue
            if cancel_event is not None and cancel_event.is_set():
                cancelled_flag = True
                break
            rho_cur_phys = _project_rho_preview(rho, global_it)
            if (not use_beyond_esl) or outer_m == 0:
                solver_cases, extracted_records, rbe_err, daf_val, ts_preview, esl_diag = self._compile_solver_cases(
                    vol_frac,
                    rho_current=rho_cur_phys,
                    penal=penal,
                    esl_n_modes=esl_n_modes,
                    K_ff=K_final if outer_m >= 1 else None,
                    lu_ff=lu_final if outer_m >= 1 else None,
                    prev_modal_corr=prev_modal_corr,
                    esl_damping=esl_damping if outer_m >= 1 else 1.0,
                )
                prev_modal_corr = esl_diag["modal_corr_map"]
            case_ref_compliances.clear()
            ks_scale_ref["val"] = 0.0
            robust_scale_ref["val"] = 0.0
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

            # Check ESL convergence right after re-extraction on outer_m >= 1 (avoids wasted extra inner cycle).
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

            cycle_start_it = global_it
            if use_nlopt:
                if not reg.enable_beta_continuation:
                    beta_stage = reg.beta_init
                elif prev_beta_cont is not None:
                    beta_start_cont = float(min(reg.beta_max, max(reg.beta_init, prev_beta_cont)))
                    if n_outer == 1:
                        beta_stage = beta_start_cont
                    else:
                        beta_hi = float(min(reg.beta_max, max(beta_start_cont, reg.beta_init * (2.0 ** min(4, n_outer)))))
                        beta_stage = float(beta_start_cont * ((beta_hi / beta_start_cont) ** (outer_m / max(n_outer - 1, 1))))
                elif n_outer == 1:
                    if warm_start_rho is not None and total_iters == 1:
                        # +1 continuation: keep the previous converged sharpness instead of dropping beta.
                        beta_stage = float(reg.beta_max)
                    elif use_beyond_esl and warm_start_rho is not None:
                        beta_stage = float(min(reg.beta_max, 8.0))
                    else:
                        beta_stage = float(min(reg.beta_max, 4.0))
                else:
                    # Gentle staged continuation: cap jump per outer stage so beta=1 never leaps straight to 16.
                    beta_hi = float(min(reg.beta_max, reg.beta_init * (2.0 ** min(4, n_outer))))
                    beta_stage = float(reg.beta_init * ((beta_hi / reg.beta_init) ** (outer_m / max(n_outer - 1, 1))))
                last_beta_used = float(beta_stage)

                cache: dict[str, Any] = {"key": None, "state": None}
                c_scale_box: dict[str, float] = {
                    "val": float(prev_c_scale_cont) if (outer_m == 0 and prev_c_scale_cont > 0.0) else 0.0
                }
                des_idx_count = int(np.sum(design_mask))
                x0 = np.clip(rho[design_mask].astype(np.float64), rho_min, 1.0)
                lb = np.full(des_idx_count, rho_min, dtype=np.float64)
                ub = np.ones(des_idx_count, dtype=np.float64)

                def _preview_phys_vol(x_vec: np.ndarray, _beta_stage: float = beta_stage) -> float:
                    rho_tmp = np.full((mesh.nx, mesh.ny, mesh.nz), rho_min, dtype=np.float64)
                    rho_tmp[design_mask] = np.clip(x_vec, rho_min, 1.0)
                    rho_tmp[self.non_design_mask] = 1.0
                    rho_tmp[self.void_mask] = rho_min
                    rt_t, _ = _filter_forward_and_vjp(rho_tmp)
                    if reg.enable_robust_projection:
                        rp_raw_t, drp_raw_t = robust_three_field_projections(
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
                        rp_raw_t, drp_raw_t, _ = heaviside_project_with_eta_deriv(rt_t, beta=_beta_stage, eta=eta_t)
                    else:
                        rp_raw_t, drp_raw_t = rt_t, np.ones_like(rt_t)
                    rp_t, _ = _affine_floor(rp_raw_t, drp_raw_t)
                    return float(np.mean(rp_t[nonvoid_mask]))

                # Ensure NLopt starts strictly volume-feasible (using lo_s=rho_min and gentle scaling on continuation jumps)
                if outer_m == 0 and warm_start_rho is None and _preview_phys_vol(x0) > vol_frac - 1e-4:
                    lo_s, hi_s = rho_min, 0.99
                    for _ in range(28):
                        mid_s = 0.5 * (lo_s + hi_s)
                        if _preview_phys_vol(np.full(des_idx_count, mid_s, dtype=np.float64)) > vol_frac - 1e-4:
                            hi_s = mid_s
                        else:
                            lo_s = mid_s
                    x0 = np.full(des_idx_count, lo_s, dtype=np.float64)
                    rho[design_mask] = x0
                elif not (warm_start_is_design and outer_m == 0 and _preview_phys_vol(x0) <= vol_frac + 1e-3) and _preview_phys_vol(x0) > vol_frac - 1e-4:
                    lo_s, hi_s = 0.05, 1.0
                    for _ in range(24):
                        mid_s = 0.5 * (lo_s + hi_s)
                        cand = np.clip(x0 * mid_s, rho_min, 1.0)
                        if _preview_phys_vol(cand) > vol_frac - 1e-4:
                            hi_s = mid_s
                        else:
                            lo_s = mid_s
                    x0 = np.clip(x0 * lo_s, rho_min, 1.0)
                    rho[design_mask] = x0

                def _forward_and_eval(
                    x_in: np.ndarray,
                    _beta_stage: float = beta_stage,
                    _cache: dict[str, Any] = cache,
                    _eval_fn: Any = eval_fn,
                    _solver_cases: list[dict[str, Any]] = solver_cases,
                    _total_w: float = total_w,
                    _elem_energy_init: np.ndarray = elem_energy,
                    _lu_final_ref: Any = lu_final,
                ) -> dict[str, Any]:
                    nonlocal rho_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final
                    key = (x_in + 0.0).tobytes()
                    if _cache["key"] == key and _cache["state"] is not None:
                        return _cache["state"]

                    rho_full = np.full((mesh.nx, mesh.ny, mesh.nz), rho_min, dtype=np.float64)
                    rho_full[design_mask] = np.clip(x_in, rho_min, 1.0)
                    rho_full[self.non_design_mask] = 1.0
                    rho_full[self.void_mask] = rho_min

                    rt, filter_vjp = _filter_forward_and_vjp(rho_full)
                    eta_vp_info: tuple[float, np.ndarray] | None = None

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
                        k_full_m = None
                        spcd_m = None
                        u_l_m: list[np.ndarray] = []
                        kin_l_m: list[dict[str, np.ndarray] | None] = []
                        for fname in ("eroded", "intermediate", "dilated"):
                            rf_raw, drf_raw = fields[fname]
                            rf_3d, drf_3d = _affine_floor(rf_raw, drf_raw)
                            oc_f, dc_f, eel_f, md_f, cc_f, kff_f, lu_f, ul_f, kl_f = _eval_fn(
                                rf_3d, _solver_cases, _total_w
                            )
                            r_objs.append(oc_f)
                            r_dcs_t.append(dc_f * drf_3d)
                            if fname == "intermediate":
                                rp_mid, drp_mid = rf_3d, drf_3d
                                eel_m, md_m, cc_m = eel_f, md_f, cc_f
                                kff_m, lu_m, u_l_m, kin_l_m = kff_f, lu_f, ul_f, kl_f
                                k_full_m = field_aux["K_full"]
                                spcd_m = field_aux["spcd_dofs_list"]
                            else:
                                _free_lu(lu_f)
                        r_arr = np.asarray(r_objs, dtype=np.float64)
                        if robust_scale_ref["val"] <= 0.0:
                            robust_scale_ref["val"] = max(float(np.max(r_arr)), 1e-18)
                        r_scale = robust_scale_ref["val"]
                        ks_r, ks_rw = ks_aggregation_with_grad(
                            r_arr / r_scale, kappa=reg.robust_ks_kappa, conservative=True
                        )
                        oc_val = float(ks_r * r_scale)
                        dc_t_override = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_rw, r_dcs_t))
                        st = {
                            "rho_phys": rp_mid, "drho_bar": drp_mid, "obj_c": oc_val,
                            "dc_phys": None, "dc_tilde_override": dc_t_override,
                            "filter_vjp": filter_vjp, "eta_vp_info": None,
                            "elem_energy": eel_m, "max_disp": md_m, "case_comp": cc_m,
                            "K_ff": kff_m, "lu_ff": lu_m, "u_list": u_l_m, "kin_list": kin_l_m,
                            "K_full": k_full_m, "spcd_dofs_list": spcd_m,
                        }
                    elif reg.enable_heaviside_projection:
                        eta_eff = (
                            volume_preserving_eta(rt, beta=_beta_stage, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rp_raw, drp_raw, drp_deta_raw = heaviside_project_with_eta_deriv(rt, beta=_beta_stage, eta=eta_eff)
                        rp_3d, drp_3d = _affine_floor(rp_raw, drp_raw)
                        if reg.enable_volume_preserving_eta and 0.025 < eta_eff < 0.975:
                            drp_deta_eff = (1.0 - rho_min) * drp_deta_raw
                            drp_deta_eff[self.non_design_mask | self.void_mask] = 0.0
                            sum_deta = float(np.sum(drp_deta_eff[design_mask]))
                            if abs(sum_deta) > 1e-12:
                                eta_vp_info = (sum_deta, drp_deta_eff)
                        oc_val, dc_p, eel_v, md_v, cc_v, kff_v, lu_v, ul_v, kl_v = _eval_fn(
                            rp_3d, _solver_cases, _total_w
                        )
                        st = {
                            "rho_phys": rp_3d, "drho_bar": drp_3d, "obj_c": oc_val,
                            "dc_phys": dc_p, "dc_tilde_override": None,
                            "filter_vjp": filter_vjp, "eta_vp_info": eta_vp_info,
                            "elem_energy": eel_v, "max_disp": md_v, "case_comp": cc_v,
                            "K_ff": kff_v, "lu_ff": lu_v, "u_list": ul_v, "kin_list": kl_v,
                            "K_full": field_aux["K_full"], "spcd_dofs_list": field_aux["spcd_dofs_list"],
                        }
                    else:
                        rp_3d, drp_3d = _affine_floor(rt, np.ones_like(rt))
                        oc_val, dc_p, eel_v, md_v, cc_v, kff_v, lu_v, ul_v, kl_v = _eval_fn(
                            rp_3d, _solver_cases, _total_w
                        )
                        st = {
                            "rho_phys": rp_3d, "drho_bar": drp_3d, "obj_c": oc_val,
                            "dc_phys": dc_p, "dc_tilde_override": None,
                            "filter_vjp": filter_vjp, "eta_vp_info": None,
                            "elem_energy": eel_v, "max_disp": md_v, "case_comp": cc_v,
                            "K_ff": kff_v, "lu_ff": lu_v, "u_list": ul_v, "kin_list": kl_v,
                            "K_full": field_aux["K_full"], "spcd_dofs_list": field_aux["spcd_dofs_list"],
                        }

                    old_st = _cache["state"]
                    if old_st is not None:
                        old_lu = old_st.get("lu_ff")
                        if old_lu is not None and old_lu is not st.get("lu_ff") and old_lu is not _lu_final_ref:
                            _free_lu(old_lu)
                    _cache["key"] = key
                    _cache["state"] = st
                    return st

                def _pullback_tilde(dg_t: np.ndarray, filter_vjp_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
                    return filter_vjp_fn(dg_t)[design_mask].astype(np.float64)

                def _pullback_phys(dg_phys: np.ndarray, st: dict[str, Any]) -> np.ndarray:
                    dg_t = dg_phys * st["drho_bar"]
                    vp_info = st.get("eta_vp_info")
                    if vp_info is not None:
                        sum_deta, drp_deta_eff = vp_info
                        # Implicit differentiation rank-1 correction for volume_preserving_eta
                        num_eta = float(np.sum(dg_phys[design_mask] * drp_deta_eff[design_mask]))
                        dg_t = dg_t.copy()
                        dg_t[design_mask] += (num_eta / sum_deta) * ((1.0 - rho_min) - st["drho_bar"][design_mask])
                    return _pullback_tilde(dg_t, st["filter_vjp"])

                def _obj_fn(x_in: np.ndarray, _c_scale_box: dict[str, float] = c_scale_box, _beta_stage: float = beta_stage, _om: int = outer_m) -> tuple[float, np.ndarray]:
                    nonlocal eval_step_counter, cancelled_flag
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_flag = True
                        import nlopt as _nlopt

                        raise _nlopt.ForcedStop("Cancelled by user")
                    st = _forward_and_eval(x_in)
                    oc_val = float(st["obj_c"])
                    if _c_scale_box["val"] <= 0.0:
                        _c_scale_box["val"] = max(oc_val, 1e-12)
                    comp_history.append(oc_val)
                    eval_step_counter += 1
                    vf_cur = float(np.mean(st["rho_phys"][nonvoid_mask]))
                    is_best = False
                    if vf_cur <= vol_frac + 1e-3 and oc_val < best_state_track["obj"]:
                        best_state_track["obj"] = oc_val
                        best_state_track["rho_phys"] = st["rho_phys"].copy()
                        rho_best_des = np.full((mesh.nx, mesh.ny, mesh.nz), rho_min, dtype=np.float64)
                        rho_best_des[design_mask] = np.clip(x_in, rho_min, 1.0)
                        rho_best_des[self.non_design_mask] = 1.0
                        rho_best_des[self.void_mask] = rho_min
                        best_state_track["rho_design"] = rho_best_des
                        best_state_track["elem_energy"] = st["elem_energy"].copy()
                        is_best = True
                    if on_step is not None:
                        on_step({
                            "outer_cycle": _om,
                            "eval_idx": eval_step_counter,
                            "beta": _beta_stage,
                            "obj": oc_val,
                            "vf": vf_cur,
                            "mnd": compute_grayness_mnd(st["rho_phys"], design_mask),
                            "is_best": is_best,
                            "rho_phys_flat": st["rho_phys"].ravel().copy(),
                            "val_flat": st["elem_energy"].copy(),
                        })
                    scale_factor = float(mma_obj_scale) / _c_scale_box["val"]
                    if st["dc_tilde_override"] is not None:
                        g_vec = _pullback_tilde(st["dc_tilde_override"], st["filter_vjp"]) * scale_factor
                    else:
                        g_vec = _pullback_phys(st["dc_phys"], st) * scale_factor
                    return oc_val * scale_factor, g_vec

                def _vol_fn(x_in: np.ndarray) -> tuple[float, np.ndarray]:
                    st = _forward_and_eval(x_in)
                    g_val = float(np.mean(st["rho_phys"][nonvoid_mask]) - vol_frac)
                    return g_val, _pullback_phys(dg_vol_phys, st)

                ineq_list = [_vol_fn]
                if maxdim_mm is not None:
                    max_rad_vox = max(1.0, float(round(float(maxdim_mm) / (2.0 * max(min(mesh.dx, mesh.dy, mesh.dz), 1e-9)))))

                    def _maxdim_fn(x_in: np.ndarray, _r_vox: float = max_rad_vox) -> tuple[float, np.ndarray]:
                        # Constraint: Guest/Lazarov local-volume penalty <= _MAXDIM_PENALTY_TOL,
                        # with effective box half-width r_vox = max(1, round(maxdim_mm / (2*min_h))).
                        st = _forward_and_eval(x_in)
                        pen_val, pen_grad = compute_maxdim_penalty_with_grad(
                            st["rho_phys"], max_radius_voxels=_r_vox
                        )
                        return float(pen_val - _MAXDIM_PENALTY_TOL), _pullback_phys(pen_grad, st)

                    ineq_list.append(_maxdim_fn)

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
                        return gf, _pullback_phys(dgf, st)
                    ineq_list.append(_freq_fn)

                if max_stress_mpa is not None:
                    def _stress_fn(x_in: np.ndarray, _ck: float = stress_c_k) -> tuple[float, np.ndarray]:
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
                            active_mask=stress_active_mask,
                            penal=penal,
                            p_norm=stress_p_norm,
                            q_relax=stress_q_relax,
                            include_inertia_sensitivity=include_inertia_sensitivity,
                            stress_scale_factor=_ck,
                            spcd_dofs_list=st.get("spcd_dofs_list"),
                            K_full=st.get("K_full"),
                        )
                        return gs, _pullback_phys(dgs, st)
                    ineq_list.append(_stress_fn)

                algo_name = "LD_CCSAQ" if optimizer_eff == "nlopt_ccsaq" else "LD_MMA"
                is_intermediate_stage = outer_m < n_outer - 1
                nlopt_maxeval = (n_inner + 1) if (warm_start_applied and outer_m == 0) else max(1, n_inner)
                opt_nl = NLoptMMAOptimizer(
                    n_vars=des_idx_count,
                    algorithm=algo_name,
                    maxeval=nlopt_maxeval,
                    xtol_rel=nlopt_xtol_rel,
                    ftol_rel=0.0 if is_intermediate_stage else nlopt_ftol_rel,
                    initial_step=0.18 if des_idx_count > 1 else None,
                    inner_maxeval=3 if algo_name == "LD_CCSAQ" else None,
                )
                try:
                    x_opt = opt_nl.optimize(x0, lb, ub, _obj_fn, ineq_list)
                except BaseException:
                    if cache["state"] is not None:
                        c_lu = cache["state"].get("lu_ff")
                        if c_lu is not None and c_lu is not lu_final:
                            _free_lu(c_lu)
                        cache["state"]["lu_ff"] = None
                    _free_lu(lu_final)
                    lu_final = None
                    raise
                nlopt_total_evals += opt_nl.last_eval_count
                if c_scale_box["val"] > 0.0:
                    last_c_scale_used = float(c_scale_box["val"])
                rho[design_mask] = np.clip(x_opt, rho_min, 1.0)
                rho[self.non_design_mask] = 1.0
                rho[self.void_mask] = rho_min

                if cancelled_flag:
                    global_it += max(1, int(opt_nl.last_eval_count))
                    break

                in_final_polish = True
                try:
                    st_final = _forward_and_eval(rho[design_mask])
                finally:
                    in_final_polish = False
                rho_phys = st_final["rho_phys"]
                elem_energy = st_final["elem_energy"]
                max_disp_mm = st_final["max_disp"]
                case_compliances = st_final["case_comp"]
                K_final = st_final["K_ff"]
                new_lu_fin = st_final["lu_ff"]
                if lu_final is not None and lu_final is not new_lu_fin:
                    _free_lu(lu_final)
                lu_final = new_lu_fin
                if cache["state"] is not None:
                    c_lu = cache["state"].get("lu_ff")
                    if c_lu is not None and c_lu is not lu_final:
                        _free_lu(c_lu)
                    cache["state"]["lu_ff"] = None
                final_obj_c = float(st_final["obj_c"])
                if not comp_history or abs(comp_history[-1] - final_obj_c) > 1e-9:
                    comp_history.append(final_obj_c)
                if maxdim_mm is not None:
                    max_rad_vox = max(1.0, float(round(float(maxdim_mm) / (2.0 * max(min(mesh.dx, mesh.dy, mesh.dz), 1e-9)))))
                    pen_v_f, _ = compute_maxdim_penalty_with_grad(rho_phys, max_radius_voxels=max_rad_vox)
                    last_maxdim_g = float(pen_v_f - _MAXDIM_PENALTY_TOL)
                if min_freq_hz is not None:
                    last_freq_g, _, _, _ = evaluate_eigenfreq_constraint(
                        mesh, rho_phys, free_dofs, edofs, float(min_freq_hz),
                        penal=penal, n_modes=freq_n_modes, ks_kappa=freq_ks_kappa,
                        K_ff=K_final, lu_ff=lu_final,
                    )
                if max_stress_mpa is not None:
                    last_stress_g, _, last_sigma_pn, vm_env_3d = evaluate_pnorm_stress_constraint(
                        mesh, rho_phys, free_dofs, edofs, lu_final,
                        st_final["u_list"], st_final["kin_list"], float(max_stress_mpa),
                        active_mask=stress_active_mask, penal=penal, p_norm=stress_p_norm, q_relax=stress_q_relax,
                        include_inertia_sensitivity=include_inertia_sensitivity,
                        stress_scale_factor=stress_c_k,
                        spcd_dofs_list=st_final.get("spcd_dofs_list"),
                        K_full=st_final.get("K_full"),
                    )
                    if adaptive_stress_scale and last_sigma_pn is not None and last_sigma_pn > 1e-12:
                        raw_pn = last_sigma_pn / max(stress_c_k, 1e-12)
                        vm_max = float(np.max(vm_env_3d[stress_active_mask]))
                        ratio_c = np.clip(vm_max / max(raw_pn, 1e-12), 0.5, 5.0)
                        stress_c_k = float(0.6 * ratio_c + 0.4 * stress_c_k)
                global_it += n_inner
                if cancelled_flag:
                    break
            else:
                for it in range(n_inner):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_flag = True
                        break
                    rho_tilde, filter_vjp_oc = _filter_forward_and_vjp(rho)

                    beta = (
                        beta_continuation_value(global_it, beta_total_ref, beta_min=reg.beta_init, beta_max=reg.beta_max)
                        if reg.enable_beta_continuation
                        else reg.beta_init
                    )
                    if reg.enable_beta_continuation and prev_beta_cont is not None:
                        beta = float(min(reg.beta_max, max(beta, prev_beta_cont)))
                    last_beta_used = float(beta)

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
                            rf_raw, drf_raw = fields[fname]
                            rf_3d, drf_3d = _affine_floor(rf_raw, drf_raw)
                            oc_f, dc_f, eel_f, md_f, cc_f, kff_f, lu_f, _, _ = _eval_field(
                                rf_3d, solver_cases, total_w
                            )
                            r_objs.append(oc_f)
                            r_dcs_tilde.append(dc_f * drf_3d)
                            if fname == "intermediate":
                                rho_phys = rf_3d
                                drho_bar_vol = drf_3d
                                elem_energy, max_disp_mm, case_compliances = eel_f, md_f, cc_f
                                if lu_final is not None and lu_final is not lu_f:
                                    _free_lu(lu_final)
                                K_final, lu_final = kff_f, lu_f
                            else:
                                _free_lu(lu_f)
                        r_arr = np.asarray(r_objs, dtype=np.float64)
                        if robust_scale_ref["val"] <= 0.0:
                            robust_scale_ref["val"] = max(float(np.max(r_arr)), 1e-18)
                        r_scale = robust_scale_ref["val"]
                        ks_r, ks_rw = ks_aggregation_with_grad(
                            r_arr / r_scale, kappa=reg.robust_ks_kappa, conservative=True
                        )
                        obj_c = ks_r * r_scale
                        dc_tilde = sum(float(w_k) * dc_k for w_k, dc_k in zip(ks_rw, r_dcs_tilde))
                        eta_oc = reg.eta_intermediate
                    elif reg.enable_heaviside_projection:
                        eta_eff = (
                            volume_preserving_eta(rho_tilde, beta=beta, design_mask=design_mask)
                            if reg.enable_volume_preserving_eta
                            else reg.eta_projection
                        )
                        rp_raw, drho_bar_raw, drp_deta_raw = heaviside_project_with_eta_deriv(rho_tilde, beta=beta, eta=eta_eff)
                        rho_phys, drho_bar = _affine_floor(rp_raw, drho_bar_raw)
                        _free_lu(lu_final)
                        lu_final = None
                        obj_c, dc_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final, _, _ = _eval_field(
                            rho_phys, solver_cases, total_w
                        )
                        dc_tilde = dc_phys * drho_bar
                        if reg.enable_volume_preserving_eta and 0.025 < eta_eff < 0.975:
                            drp_deta_eff = (1.0 - rho_min) * drp_deta_raw
                            drp_deta_eff[self.non_design_mask | self.void_mask] = 0.0
                            sum_deta = float(np.sum(drp_deta_eff[design_mask]))
                            if abs(sum_deta) > 1e-12:
                                num_eta = float(np.sum(dc_phys[design_mask] * drp_deta_eff[design_mask]))
                                dc_tilde = dc_tilde.copy()
                                dc_tilde[design_mask] += (num_eta / sum_deta) * ((1.0 - rho_min) - drho_bar[design_mask])
                        drho_bar_vol = drho_bar
                        eta_oc = eta_eff
                    else:
                        rho_phys, drho_bar = _affine_floor(rho_tilde, np.ones_like(rho_tilde))
                        _free_lu(lu_final)
                        lu_final = None
                        obj_c, dc_phys, elem_energy, max_disp_mm, case_compliances, K_final, lu_final, _, _ = _eval_field(
                            rho_phys, solver_cases, total_w
                        )
                        dc_tilde = dc_phys * drho_bar
                        drho_bar_vol = drho_bar
                        eta_oc = reg.eta_projection

                    comp_history.append(float(obj_c))
                    eval_step_counter += 1
                    vf_cur_oc = float(np.mean(rho_phys[nonvoid_mask]))
                    is_best_oc = False
                    if obj_c < best_state_track["obj"]:
                        best_state_track["obj"] = float(obj_c)
                        best_state_track["rho_phys"] = rho_phys.copy()
                        best_state_track["rho_design"] = rho.copy()
                        best_state_track["elem_energy"] = elem_energy.copy()
                        is_best_oc = True
                    if on_step is not None:
                        on_step({
                            "outer_cycle": outer_m,
                            "eval_idx": eval_step_counter,
                            "beta": beta,
                            "obj": float(obj_c),
                            "vf": vf_cur_oc,
                            "mnd": compute_grayness_mnd(rho_phys, design_mask),
                            "is_best": is_best_oc,
                            "rho_phys_flat": rho_phys.ravel().copy(),
                            "val_flat": elem_energy.copy(),
                        })

                    # Exact unified pullback H^T o S^T o P^T for OC dc_3d (matches NLopt & dv_3d).
                    dc_3d = filter_vjp_oc(dc_tilde)
                    dc_3d[self.void_mask] = 0.0
                    if (
                        reg.enable_robust_projection
                        or (reg.enable_heaviside_projection and (not reg.enable_volume_preserving_eta))
                    ):
                        def _oc_project(cand_rho: np.ndarray, _beta: float = beta, _eta: float = eta_oc) -> np.ndarray:
                            rt_c, _ = _filter_forward_and_vjp(cand_rho)
                            rp_c_raw, drp_c_raw, _ = heaviside_project_with_eta_deriv(rt_c, beta=_beta, eta=_eta)
                            rp_c, _ = _affine_floor(rp_c_raw, drp_c_raw)
                            return rp_c

                        dv_t = dg_vol_phys * drho_bar_vol
                        dv_3d = filter_vjp_oc(dv_t)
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
                        rho[self.void_mask] = rho_min
                        if it == n_inner - 1:
                            rho_phys = _oc_project(rho)
                            _free_lu(lu_final)
                            lu_final = None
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
                            is_best_post = False
                            if obj_c_post < best_state_track["obj"]:
                                best_state_track["obj"] = float(obj_c_post)
                                best_state_track["rho_phys"] = rho_phys.copy()
                                best_state_track["rho_design"] = rho.copy()
                                best_state_track["elem_energy"] = elem_energy.copy()
                                is_best_post = True
                            if on_step is not None:
                                on_step({
                                    "outer_cycle": outer_m,
                                    "eval_idx": eval_step_counter,
                                    "beta": beta,
                                    "obj": float(obj_c_post),
                                    "vf": float(np.mean(rho_phys[nonvoid_mask])),
                                    "mnd": compute_grayness_mnd(rho_phys, design_mask),
                                    "is_best": is_best_post,
                                    "rho_phys_flat": rho_phys.ravel().copy(),
                                    "val_flat": elem_energy.copy(),
                                    "replace_last": True,
                                })
                    else:
                        rho = oc_update_step(
                            rho,
                            dc_3d,
                            vol_frac=vol_frac,
                            non_design_mask=self.non_design_mask,
                            void_mask=self.void_mask,
                            move=0.18,
                        )
                        rho[self.void_mask] = rho_min
                        if it == n_inner - 1:
                            rho_phys = _project_rho_preview(rho, global_it)
                            _free_lu(lu_final)
                            lu_final = None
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
                            is_best_post = False
                            if obj_c_post < best_state_track["obj"]:
                                best_state_track["obj"] = float(obj_c_post)
                                best_state_track["rho_phys"] = rho_phys.copy()
                                best_state_track["rho_design"] = rho.copy()
                                best_state_track["elem_energy"] = elem_energy.copy()
                                is_best_post = True
                            if on_step is not None:
                                on_step({
                                    "outer_cycle": outer_m,
                                    "eval_idx": eval_step_counter,
                                    "beta": beta,
                                    "obj": float(obj_c_post),
                                    "vf": float(np.mean(rho_phys[nonvoid_mask])),
                                    "mnd": compute_grayness_mnd(rho_phys, design_mask),
                                    "is_best": is_best_post,
                                    "rho_phys_flat": rho_phys.ravel().copy(),
                                    "val_flat": elem_energy.copy(),
                                    "replace_last": True,
                                })
                    global_it += 1
                if cancelled_flag:
                    break

            if esl_diag["modal_freqs_hz"]:
                cycle_f1 = float(esl_diag["modal_freqs_hz"][0])
            elif K_final is not None and lu_final is not None:
                cycle_f1 = _estimate_f1_hz_rayleigh(K_final, mesh.lumped_mass_vector(rho_phys)[free_dofs], lu_final)
            elif (effective_solver in ("hidenn_pcg", "hidenn_td")) and (not has_dynamic) and td_solver is not None:
                E_3d_mf = (E_min + (rho_phys.ravel() ** penal) * (mesh.E0 - E_min)).reshape(mesh.nx, mesh.ny, mesh.nz)
                if self.elem_vol_frac is not None and itd_active:
                    E_3d_mf = E_3d_mf * np.asarray(self.elem_vol_frac, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
                f1_prec_mf: Literal["block_jacobi", "gmg"] = (
                    "gmg"
                    if (
                        use_hybrid_td
                        and eff_precond_pcg == "gmg"
                        and solver_plan.gmg_eligible
                        and getattr(td_solver, "_ke_h8_24", None) is not None
                    )
                    else "block_jacobi"
                )
                cycle_f1 = _estimate_f1_hz_matrix_free(
                    td_solver,
                    E_3d_mf,
                    mesh.lumped_mass_vector(
                        rho_phys, elem_vol_frac=(self.elem_vol_frac if itd_active else None)
                    ),
                    fixed_dofs,
                    preconditioner=f1_prec_mf,
                    gmg_config=eff_gmg_config,
                )
            else:
                k_tmp_c = mesh.assemble_K(rho_phys, penal=penal)[free_dofs][:, free_dofs].tocsc()
                lu_tmp_c = factorize_sparse(k_tmp_c, matrix_type="spd")
                transferred = False
                try:
                    cycle_f1 = _estimate_f1_hz_rayleigh(k_tmp_c, mesh.lumped_mass_vector(rho_phys)[free_dofs], lu_tmp_c)
                    if outer_m == len(cycle_counts) - 1:
                        if lu_final is not None and lu_final is not lu_tmp_c:
                            _free_lu(lu_final)
                        K_final, lu_final = k_tmp_c, lu_tmp_c
                        transferred = True
                finally:
                    if not transferred:
                        _free_lu(lu_tmp_c)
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

        if cancelled_flag and best_state_track["rho_phys"] is not None:
            rho_phys = best_state_track["rho_phys"]
            if best_state_track["rho_design"] is not None:
                rho = best_state_track["rho_design"]
            elem_energy = best_state_track["elem_energy"]
            _free_lu(lu_final)
            K_final = None
            lu_final = None

        cp_rel_err: float | None = last_cp_rel_err
        if effective_solver == "hidenn_td" and (not itd_active) and cp_rel_err is None:
            td = CHiDeNNTDSolver3D(nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=bool(use_chidenn))
            E_3d = E_min + (rho_phys**penal) * (mesh.E0 - E_min)
            op = td.build_separated_operator(E_3d, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
            cp_rel_err = round(float(op.cp_rel_err), 5)
            last_cp_rank = int(op.effective_rank or op.R)

        if K_final is None or lu_final is None:
            if (effective_solver in ("hidenn_pcg", "hidenn_td")) and (not has_dynamic) and td_solver is not None:
                if outer_esl_history and outer_esl_history[-1].f1_hz > 0.0 and not cancelled_flag:
                    f1_hz = float(outer_esl_history[-1].f1_hz)
                else:
                    E_3d_mf = (E_min + (rho_phys.ravel() ** penal) * (mesh.E0 - E_min)).reshape(mesh.nx, mesh.ny, mesh.nz)
                    if self.elem_vol_frac is not None and itd_active:
                        E_3d_mf = E_3d_mf * np.asarray(self.elem_vol_frac, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
                    f1_prec_mf: Literal["block_jacobi", "gmg"] = (
                        "gmg"
                        if (
                            use_hybrid_td
                            and eff_precond_pcg == "gmg"
                            and solver_plan.gmg_eligible
                            and getattr(td_solver, "_ke_h8_24", None) is not None
                        )
                        else "block_jacobi"
                    )
                    f1_hz = _estimate_f1_hz_matrix_free(
                        td_solver,
                        E_3d_mf,
                        mesh.lumped_mass_vector(
                            rho_phys, elem_vol_frac=(self.elem_vol_frac if itd_active else None)
                        ),
                        fixed_dofs,
                        preconditioner=f1_prec_mf,
                        gmg_config=eff_gmg_config,
                    )
            else:
                K_tmp = mesh.assemble_K(rho_phys, penal=penal)
                K_final = K_tmp[free_dofs][:, free_dofs].tocsc()
                lu_final = factorize_sparse(K_final, matrix_type="spd")
                try:
                    m_vec = mesh.lumped_mass_vector(rho_phys)
                    if free_dofs.size > 4:
                        omegas_fin, _, _ = compute_structural_eigenmodes(
                            mesh, rho_phys, free_dofs, n_modes=2, penal=penal, K_ff=K_final, lu_ff=lu_final
                        )
                        f1_hz = float(omegas_fin[0] / (2.0 * np.pi))
                    else:
                        f1_hz = _estimate_f1_hz_rayleigh(K_final, m_vec[free_dofs], lu_final)
                finally:
                    lu_final.free_memory()
                    lu_final = None
        else:
            try:
                m_vec = mesh.lumped_mass_vector(rho_phys)
                if free_dofs.size > 4:
                    omegas_fin, _, _ = compute_structural_eigenmodes(
                        mesh, rho_phys, free_dofs, n_modes=2, penal=penal, K_ff=K_final, lu_ff=lu_final
                    )
                    f1_hz = float(omegas_fin[0] / (2.0 * np.pi))
                else:
                    f1_hz = _estimate_f1_hz_rayleigh(K_final, m_vec[free_dofs], lu_final)
            finally:
                lu_final.free_memory()
                lu_final = None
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
        load_arrows = [
            {
                "origin": self.arrow_origin,
                "force": c["arrow_vec"],
                "moment": c.get("arrow_moment", [0.0, 0.0, 0.0]),
                "label": c["name"],
            }
            for c in solver_cases
        ]

        nonlocal_itd_ref = last_itd_leakage  # capture scalar snapshot for metadata
        dyn_durations_ms = [
            float(lc.timeseries.t[-1] - lc.timeseries.t[0]) * 1000.0
            for lc in self.loadcases
            if isinstance(lc, DynamicMBDLoadCase) and lc.timeseries.t.size >= 2
        ]
        min_dyn_duration_ms = min(dyn_durations_ms) if dyn_durations_ms else None
        void_ratio = float(np.mean(self.void_mask))
        router_advisories = _build_stage0_router_advisories(
            nu=float(mesh.nu),
            use_chidenn=bool(use_chidenn),
            effective_solver=effective_solver,
            inn_enhanced=bool(inn_enhanced),
            itd_active=itd_active,
            void_ratio=void_ratio,
            max_stress_mpa=max_stress_mpa,
            min_freq_hz=min_freq_hz,
            has_dynamic=has_dynamic,
            dynamic_method=dynamic_method,
            daf_val=float(daf_val),
            min_dyn_duration_ms=min_dyn_duration_ms,
            total_iters=int(total_iters),
            warm_start_applied=bool(warm_start_applied),
        )

        u_list_final = field_aux.get("u_list") or []
        u_glob_final: np.ndarray | None = None
        f_rep_glob: np.ndarray | None = None
        if u_list_final:
            best_idx = int(max(range(len(u_list_final)), key=lambda idx: float(np.max(np.abs(u_list_final[idx])))))
            u_glob_final = np.asarray(u_list_final[best_idx], dtype=np.float64).copy()
            if best_idx < len(solver_cases):
                cs_rep = solver_cases[best_idx]
                if cs_rep.get("kind") != "spcd":
                    kin_rep = cs_rep.get("inertia_kinematics")
                    f_rep_glob = (
                        cs_rep["f_base"] + compute_dalembert_nodal_forces(mesh, rho_phys, **kin_rep)
                        if kin_rep is not None
                        else np.asarray(cs_rep["f_base"], dtype=np.float64).copy()
                    )
        if f_rep_glob is None and u_glob_final is None and solver_cases:
            for cs_cand in solver_cases:
                if cs_cand.get("kind") != "spcd" and cs_cand.get("f_base") is not None:
                    f_rep_glob = np.asarray(cs_cand["f_base"], dtype=np.float64).copy()
                    break

        res_out = OptimizationResult(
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
            u_glob=u_glob_final,
            rho_design_3d=rho.copy(),
            fixed_dofs=fixed_dofs.copy(),
            representative_force_glob=f_rep_glob,
            metadata={
                "aggregation": aggregation,
                "symmetry": sym,
                "process_constraint": proc,
                "solver_mode": solver_mode,
                "effective_solver": effective_solver,
                "effective_solver_mode": effective_solver,
                "effective_preconditioner": solver_plan.effective_preconditioner,
                "direct_backend": solver_plan.direct_backend,
                "router_decision": solver_plan.to_dict(),
                "smart_suggestions": solver_plan.smart_suggestions,
                "solver_rankings": solver_rankings,
                "pgd_preset": pgd_preset_name,
                "pgd_refined": pgd_refined_eff,
                "inn_enhanced": pgd_refined_eff,
                "use_chidenn": bool(use_chidenn),
                "chidenn_p1_finish": bool(chidenn_p1_finish),
                "use_itd_bc": bool(itd_active),
                "has_subcell_vol_frac": bool(self.elem_vol_frac is not None),
                "itd_bc_leakage": float(nonlocal_itd_ref),
                "router_advisories": router_advisories,
                "filter_mode": "helmholtz" if reg.enable_helmholtz_filter else "none",
                "robust_projection": reg.enable_robust_projection,
                "regularization": reg.to_dict(),
                "grayness_mnd_pct": round(compute_grayness_mnd(rho_phys, (~self.void_mask) & (~self.non_design_mask)), 2),
                "cp_rel_err": cp_rel_err,
                "effective_cp_rank": last_cp_rank,
                "pgd_modes": last_pgd_modes,
                "pgd_pcg_iters": last_pcg_iters,
                "use_pc_rb": bool(use_rb_recycle_eff),
                "use_rb_recycle": bool(use_rb_recycle_eff),
                "auto_crossover_dof": int(solver_plan.auto_crossover_dof),
                "total_pcg_iters": int(total_pcg_iters),
                "total_rb_matvecs": int(total_rb_matvecs),
                "rb_fast_accepts": int(rb_fast_accepts),
                "rb_total_solves": int(rb_total_solves),
                "pcg_iters_history": list(pcg_iters_history),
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
                "normalize_loadcases": bool(normalize_loadcases),
                "initial_density": None if initial_density is None else float(initial_density),
                "initial_density_effective": float(init_vf_effective),
                "warm_start_applied": warm_start_applied,
                "continue_state": {
                    "completed_iters": int(global_it),
                    "total_iters_ref": int(beta_total_ref),
                    "last_beta": float(last_beta_used),
                    "last_c_scale": float(last_c_scale_used),
                    "last_stress_c_k": float(stress_c_k),
                },
                "case_ref_compliances": {k: round(float(v), 6) for k, v in case_ref_compliances.items()},
                "outer_esl_history": [rec.to_dict() for rec in outer_esl_history],
                "cancelled": bool(cancelled_flag),
                "process_axis": int(eff_proc_axis),
                "mindim_voxels": int(self.mindim_voxels),
                "mindim_filter_radius_voxels": 0 if self.mindim_voxels <= 1 else max(1, int(self.mindim_voxels) // 2),
                "constraints": {
                    "optimizer": optimizer_eff,
                    "penal": float(penal),
                    "mma_obj_scale": float(mma_obj_scale),
                    "nlopt_evals": int(nlopt_total_evals),
                    "vol_frac_target": float(vol_frac),
                    "vol_frac_actual_pre_clean": round(float(np.mean(rho_phys[nonvoid_mask])), 5),
                    "min_freq_hz": None if min_freq_hz is None else float(min_freq_hz),
                    "freq_constraint_val": None if last_freq_g is None else round(float(last_freq_g), 5),
                    "max_stress_mpa": None if max_stress_mpa is None else float(max_stress_mpa),
                    "sigma_pnorm_mpa": None if last_sigma_pn is None else round(float(last_sigma_pn), 3),
                    "stress_constraint_val": None if last_stress_g is None else round(float(last_stress_g), 5),
                    "stress_scale_factor": round(float(stress_c_k), 4),
                    "maxdim_mm": None if maxdim_mm is None else float(maxdim_mm),
                    "maxdim_penalty_tol": float(_MAXDIM_PENALTY_TOL),
                    "maxdim_constraint_val": None if last_maxdim_g is None else round(float(last_maxdim_g), 5),
                },
            },
            fixed_nodes=self.fixed_nodes.copy(),
            load_nodes=self.load_nodes.copy(),
            non_design_mask=self.non_design_mask.copy(),
        )
        if auto_verify_kratos_binary and is_kratos_available() and fixed_dofs.size >= 6:
            kr_rep = res_out.verify_with_kratos(
                n_modes=4,
                penal=penal,
                material_mode="binary",
                solid_threshold=float(kratos_solid_threshold),
                run_static=(f_rep_glob is not None),
                force_glob=f_rep_glob,
            )
            kr_dict = kr_rep.to_dict()
            res_out.kratos_verification = kr_dict
            res_out.metadata["kratos_binary_verification"] = kr_dict
        return res_out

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
        symmetry: str | None = None,
        process_constraint: str | None = None,
        process_axis: int | None = None,
        draw_reverse: bool = False,
        split_index: int | None = None,
        cyclic_order: int = 4,
        cyclic_axis: int = 0,
    ) -> dict[str, Any]:
        """Verify analytical sensitivities (compliance or Beyond-ESL dynamic, plus optional constraints) against Central FD.

        The verified chain mirrors ``solve()`` exactly: Helmholtz → symmetry →
        process (draw/extrusion/AM) → MINDIM opening → Heaviside, with pullback
        ``M^T ∘ P^T ∘ S^T ∘ H^T``. ``symmetry``/``process_constraint=None`` falls
        back to the problem's ``set_manufacturing`` state.
        """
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

        sym_chk = self.symmetry if symmetry is None else symmetry
        proc_chk = self.process_constraint if process_constraint is None else process_constraint
        if process_axis is not None:
            eff_axis_chk = int(process_axis)
        elif proc_chk == "radial_draw":
            eff_axis_chk = 0
        elif proc_chk == "extrusion":
            eff_axis_chk = 1
        else:
            eff_axis_chk = 2

        def _eval_all(rho_in: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
            rt = helm.forward(rho_in) if reg.enable_helmholtz_filter else rho_in.copy()
            if sym_chk != "none":
                rt = apply_symmetry_3d(rt, mode=sym_chk, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
            proc_vjp_chk: Callable[[np.ndarray], np.ndarray] | None = None
            if proc_chk == "single_draw":
                rt, proc_vjp_chk = single_draw_forward_and_vjp(rt, axis=eff_axis_chk, reverse=draw_reverse)
            elif proc_chk == "split_draw":
                rt, proc_vjp_chk = split_draw_forward_and_vjp(rt, axis=eff_axis_chk, split_index=split_index)
            elif proc_chk == "radial_draw":
                rt, proc_vjp_chk = radial_draw_forward_and_vjp(rt, axis=eff_axis_chk)
            elif proc_chk == "extrusion":
                from wht_hto.optimization.manufacturing_filters import apply_extrusion_3d

                rt = apply_extrusion_3d(rt, axis=eff_axis_chk)
                proc_vjp_chk = lambda g: apply_extrusion_adjoint_3d(g, axis=eff_axis_chk)
            elif proc_chk == "am_overhang":
                rt, proc_vjp_chk = am_overhang_forward_and_vjp(rt, build_axis=eff_axis_chk)
            mindim_vjp_chk: Callable[[np.ndarray], np.ndarray] | None = None
            if self.mindim_voxels > 1:
                rt, mindim_vjp_chk = mindim_opening_forward_and_vjp(rt, self.mindim_voxels)
            if reg.enable_heaviside_projection:
                rp_raw, drp_raw, _ = heaviside_project_with_eta_deriv(rt, beta=beta, eta=reg.eta_projection)
            else:
                rp_raw, drp_raw = rt.copy(), np.ones_like(rt)
            rho_min_chk = 1e-3
            rp = rho_min_chk + (1.0 - rho_min_chk) * rp_raw
            drp = (1.0 - rho_min_chk) * drp_raw
            rp[self.non_design_mask] = 1.0
            rp[self.void_mask] = rho_min_chk
            drp[self.non_design_mask | self.void_mask] = 0.0

            K = mesh.assemble_K(rp, penal=penal)
            K_ff = K[free_dofs][:, free_dofs].tocsc()
            rf = rp.ravel()
            E_el = E_min + (rf**penal) * (mesh.E0 - E_min)
            dE_dr = penal * (rf ** (penal - 1.0)) * (mesh.E0 - E_min)

            obj = 0.0
            dc_phys_3d = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
            u_list: list[np.ndarray] = []
            kin_list: list[dict[str, np.ndarray] | None] = []
            with factorize_sparse(K_ff, matrix_type="spd") as lu:
                if use_beyond_chk:
                    static_only = [c for c in force_cases if not c.get("is_esl", False)]
                    w_all_chk = max(sum(float(lc.weight) for lc in dyn_cases_chk) + sum(float(c["weight"]) for c in static_only), 1e-18)
                    for lc in dyn_cases_chk:
                        ts_chk = lc.axis_scaled_timeseries()
                        w_lc = float(lc.weight) / w_all_chk
                        if dynamic_method == "modal_adjoint":
                            mc = modal_adjoint_config or ModalTransientAdjointConfig(
                                n_modes=min(12, max(2, free_dofs.size - 2)),
                                damping_zeta=lc.damping_zeta,
                                include_inertia=lc.include_inertia,
                                warn_mode_accel_ratio=1.0,
                            )
                            mr = evaluate_modal_transient_objective_and_grad(
                                mesh, rp, self.load_nodes, self.fixed_nodes, ts_chk, mc,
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
                                mesh, rp, self.load_nodes, self.fixed_nodes, ts_chk, dc_cfg,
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
                    if mindim_vjp_chk is not None:
                        gt = mindim_vjp_chk(gt)
                    if proc_vjp_chk is not None:
                        gt = proc_vjp_chk(gt)
                    if sym_chk != "none":
                        gt = apply_symmetry_adjoint_3d(gt, mode=sym_chk, cyclic_order=cyclic_order, cyclic_axis=cyclic_axis)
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
        ts = dynamic_case.axis_scaled_timeseries()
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
                "compliance_Nmm": res.compliance_history[-1] if res.compliance_history else 0.0,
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

        c_meta = meta.get("constraints", {}) if isinstance(meta.get("constraints"), dict) else {}
        target_vf = float(c_meta.get("vol_frac_target", meta.get("vol_frac", result.actual_vol_frac)))
        penal = float(c_meta.get("penal", meta.get("penal", 3.0)))
        beta = float(self.regularization.beta_max)
        pre_c = float(result.compliance_history[-1]) if result.compliance_history else 0.0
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
