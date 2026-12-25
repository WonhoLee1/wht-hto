"""Fair ablation runner comparing Single-Static-Peak TO vs Dynamic-ESL Multi-Load TO under real MBD motion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_implicit_dynamic_verification
from wht_hto.kratos_adapter.mdpa_bridge import is_kratos_available
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification
from wht_hto.loadcases import DynamicMBDLoadCase

if TYPE_CHECKING:
    from wht_hto.api import DesignProblem


@dataclass
class StaticVsDynamicProof:
    """Quantitative comparison between Single-Static-Peak TO and Dynamic-ESL TO."""

    static_to_peak_vm_p99_mpa: float
    dynamic_to_peak_vm_p99_mpa: float
    static_to_peak_u_mm: float
    dynamic_to_peak_u_mm: float
    static_to_f1_hz: float
    dynamic_to_f1_hz: float
    profile_name: str = ""
    static_to_peak_vm_max_mpa: float = 0.0
    dynamic_to_peak_vm_max_mpa: float = 0.0
    static_to_daf: float = 1.0
    dynamic_to_daf: float = 1.0
    static_to_mass_g: float = 0.0
    dynamic_to_mass_g: float = 0.0
    static_to_connected: bool = True
    dynamic_to_connected: bool = True
    vm_p99_reduction_pct: float = 0.0
    disp_reduction_pct: float = 0.0
    f1_gain_pct: float = 0.0
    kratos_verified: bool = False
    static_surrogate_f1_gap_pct: float = 0.0
    dynamic_surrogate_f1_gap_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize proof metrics into a JSON-compatible dictionary."""
        return asdict(self)


def run_static_vs_dynamic_kratos_proof(
    problem: DesignProblem,
    dynamic_case: DynamicMBDLoadCase,
    *,
    vol_frac: float = 0.38,
    n_iter: int = 10,
    penal: float = 3.0,
    kratos_max_steps: int = 50,
    n_modes: int = 6,
    material_mode: Literal["simp", "binary"] = "simp",
    solid_threshold: float = 0.45,
    use_kratos: bool = True,
    profile_name: str = "",
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "oc",
    min_freq_hz: float | None = None,
    max_stress_mpa: float | None = None,
) -> tuple[StaticVsDynamicProof, dict[str, Any]]:
    """Run Static Peak TO vs Dynamic ESL TO and cross-verify both in Kratos 10.4.4.

    Args:
        problem: Geometry and manufacturing specification (`DesignProblem`).
        dynamic_case: Dynamic MBD load case providing the full time history.
        vol_frac: Target design volume fraction for both optimizations.
        n_iter: Number of optimization iterations for each run.
        penal: SIMP penalization exponent `p`.
        kratos_max_steps: Maximum implicit Bossak time steps covering `[t[0], t[-1]]`.
        n_modes: Number of Kratos eigenvalues to compute per topology.
        material_mode: `"simp"` or `"binary"` for Kratos material mapping.
        solid_threshold: Threshold for solid von Mises statistics.
        use_kratos: Run live Kratos 10.4.4 modal and implicit dynamic verification when installed.
        profile_name: Label stored in `StaticVsDynamicProof.profile_name`.

    Returns:
        Tuple `(proof, details)` where `details` holds both `OptimizationResult` objects and
        live Kratos modal/transient results (or `None` when Kratos is disabled/unavailable).
    """
    cmp = problem.compare_static_vs_dynamic(
        dynamic_case,
        vol_frac=vol_frac,
        n_iter=n_iter,
        penal=penal,
        optimizer=optimizer,
        min_freq_hz=min_freq_hz,
        max_stress_mpa=max_stress_mpa,
    )
    res_static = cmp["static_result"]
    res_dynamic = cmp["dynamic_result"]
    label = profile_name or dynamic_case.name

    if use_kratos and is_kratos_available():
        ts_scaled = dynamic_case.axis_scaled_timeseries()
        kr_st_modal = run_kratos_eigenvalue_verification(
            problem.mesh,
            res_static.cleaned_rho_3d,
            n_modes=n_modes,
            penal=penal,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            fixed_nodes=problem.fixed_nodes,
            fixed_dofs=problem.fixed_dofs,
        )
        kr_dy_modal = run_kratos_eigenvalue_verification(
            problem.mesh,
            res_dynamic.cleaned_rho_3d,
            n_modes=n_modes,
            penal=penal,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            fixed_nodes=problem.fixed_nodes,
            fixed_dofs=problem.fixed_dofs,
        )
        st_f1_f2 = (
            kr_st_modal.frequencies_hz[0],
            kr_st_modal.frequencies_hz[1] if len(kr_st_modal.frequencies_hz) > 1 else 1.5 * kr_st_modal.frequencies_hz[0],
        )
        dy_f1_f2 = (
            kr_dy_modal.frequencies_hz[0],
            kr_dy_modal.frequencies_hz[1] if len(kr_dy_modal.frequencies_hz) > 1 else 1.5 * kr_dy_modal.frequencies_hz[0],
        )
        kr_st_dyn = run_kratos_implicit_dynamic_verification(
            problem.mesh,
            res_static.cleaned_rho_3d,
            ts_scaled,
            penal=penal,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            damping_zeta=dynamic_case.damping_zeta,
            include_inertia=dynamic_case.include_inertia,
            load_scale=dynamic_case.load_scale,
            max_steps=kratos_max_steps,
            fixed_nodes=problem.fixed_nodes,
            fixed_dofs=problem.fixed_dofs,
            load_nodes=problem.load_nodes,
            f1_f2_hz=st_f1_f2,
        )
        kr_dy_dyn = run_kratos_implicit_dynamic_verification(
            problem.mesh,
            res_dynamic.cleaned_rho_3d,
            ts_scaled,
            penal=penal,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            damping_zeta=dynamic_case.damping_zeta,
            include_inertia=dynamic_case.include_inertia,
            load_scale=dynamic_case.load_scale,
            max_steps=kratos_max_steps,
            fixed_nodes=problem.fixed_nodes,
            fixed_dofs=problem.fixed_dofs,
            load_nodes=problem.load_nodes,
            f1_f2_hz=dy_f1_f2,
        )
        st_vm_p99 = kr_st_dyn.peak_vm_p99_mpa
        dy_vm_p99 = kr_dy_dyn.peak_vm_p99_mpa
        st_vm_max = kr_st_dyn.peak_vm_max_mpa
        dy_vm_max = kr_dy_dyn.peak_vm_max_mpa
        st_u = kr_st_dyn.peak_disp_mm
        dy_u = kr_dy_dyn.peak_disp_mm
        st_f1 = st_f1_f2[0]
        dy_f1 = dy_f1_f2[0]
        st_daf = kr_st_dyn.kratos_daf
        dy_daf = kr_dy_dyn.kratos_daf
        st_gap_f1 = 100.0 * abs(res_static.f1_hz - st_f1) / max(abs(st_f1), 1e-12)
        dy_gap_f1 = 100.0 * abs(res_dynamic.f1_hz - dy_f1) / max(abs(dy_f1), 1e-12)
        kratos_verified = True
        details: dict[str, Any] = {
            "static_result": res_static,
            "dynamic_result": res_dynamic,
            "kratos_static_modal": kr_st_modal,
            "kratos_dynamic_modal": kr_dy_modal,
            "kratos_static_transient": kr_st_dyn,
            "kratos_dynamic_transient": kr_dy_dyn,
        }
    else:
        st_vm_p99 = 0.0
        dy_vm_p99 = 0.0
        st_vm_max = 0.0
        dy_vm_max = 0.0
        st_u = res_static.max_disp_mm
        dy_u = res_dynamic.max_disp_mm
        st_f1 = res_static.f1_hz
        dy_f1 = res_dynamic.f1_hz
        st_daf = res_static.daf
        dy_daf = res_dynamic.daf
        st_gap_f1 = 0.0
        dy_gap_f1 = 0.0
        kratos_verified = False
        details = {
            "static_result": res_static,
            "dynamic_result": res_dynamic,
            "kratos_static_modal": None,
            "kratos_dynamic_modal": None,
            "kratos_static_transient": None,
            "kratos_dynamic_transient": None,
        }

    vm_red = 100.0 * (st_vm_p99 - dy_vm_p99) / max(st_vm_p99, 1e-12) if kratos_verified else 0.0
    u_red = 100.0 * (st_u - dy_u) / max(st_u, 1e-12)
    f1_gain = 100.0 * (dy_f1 - st_f1) / max(st_f1, 1e-12)

    proof = StaticVsDynamicProof(
        static_to_peak_vm_p99_mpa=float(st_vm_p99),
        dynamic_to_peak_vm_p99_mpa=float(dy_vm_p99),
        static_to_peak_u_mm=float(st_u),
        dynamic_to_peak_u_mm=float(dy_u),
        static_to_f1_hz=float(st_f1),
        dynamic_to_f1_hz=float(dy_f1),
        profile_name=label,
        static_to_peak_vm_max_mpa=float(st_vm_max),
        dynamic_to_peak_vm_max_mpa=float(dy_vm_max),
        static_to_daf=float(st_daf),
        dynamic_to_daf=float(dy_daf),
        static_to_mass_g=float(res_static.mass_g),
        dynamic_to_mass_g=float(res_dynamic.mass_g),
        static_to_connected=bool(
            res_static.connectivity.n_components_26 == 1 and res_static.connectivity.hubs_connected_26
        ),
        dynamic_to_connected=bool(
            res_dynamic.connectivity.n_components_26 == 1 and res_dynamic.connectivity.hubs_connected_26
        ),
        vm_p99_reduction_pct=float(vm_red),
        disp_reduction_pct=float(u_red),
        f1_gain_pct=float(f1_gain),
        kratos_verified=kratos_verified,
        static_surrogate_f1_gap_pct=float(st_gap_f1),
        dynamic_surrogate_f1_gap_pct=float(dy_gap_f1),
    )
    return proof, details
