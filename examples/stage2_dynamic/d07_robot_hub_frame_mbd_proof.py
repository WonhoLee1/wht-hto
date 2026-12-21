"""Stage 2 [D07]: High-Resolution Dual-Cylinder-Hub Robot Frame — 70 kgf Jump Landing 3-Way Proof."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    DynamicMBDLoadCase,
    ForceLoadCase,
    MaterialConfig,
    ModalTransientAdjointConfig,
    TopologyPanelSpec,
    is_kratos_available,
)
from wht_hto.kratos_adapter import (
    run_kratos_eigenvalue_verification,
    run_kratos_implicit_dynamic_verification,
)
from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles


def _build_hub_frame(nx: int, ny: int, nz: int, Lx: float, Ly: float, Lz: float) -> DesignProblem:
    """Create the high-resolution Dual-Cylinder-Hub Robot Frame ``DesignProblem``."""
    return (
        DesignProblem.from_robot_hub_link(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
    )


def _ensure_profile(repo_root: Path, profile_name: str) -> Path:
    prof_dir = repo_root / "data" / "profiles"
    prof_path = prof_dir / profile_name
    if not prof_path.exists():
        generate_default_70kg_profiles(prof_dir)
    return prof_path


def _safe_rho(rho_3d: np.ndarray, void_mask: np.ndarray) -> np.ndarray:
    return np.where(void_mask, 1e-3, np.asarray(rho_3d, dtype=np.float64))


def _verify_kratos_case(
    prob: DesignProblem,
    rho_3d: np.ndarray,
    dyn_case: DynamicMBDLoadCase,
    *,
    kratos_max_steps: int,
    n_modes: int = 6,
) -> dict[str, Any]:
    rho_clean = _safe_rho(rho_3d, prob.void_mask)
    kr_modal = run_kratos_eigenvalue_verification(
        prob.mesh,
        rho_clean,
        n_modes=n_modes,
        penal=3.0,
        material_mode="simp",
        fixed_nodes=prob.fixed_nodes,
    )
    f1 = float(kr_modal.frequencies_hz[0])
    f2 = float(kr_modal.frequencies_hz[1]) if len(kr_modal.frequencies_hz) > 1 else 1.5 * f1
    kr_tr = run_kratos_implicit_dynamic_verification(
        prob.mesh,
        rho_clean,
        dyn_case.timeseries,
        penal=3.0,
        material_mode="simp",
        scheme="bossak",
        damping_zeta=dyn_case.damping_zeta,
        include_inertia=True,
        max_steps=kratos_max_steps,
        fixed_nodes=prob.fixed_nodes,
        load_nodes=prob.load_nodes,
        f1_f2_hz=(f1, f2),
    )
    vm_masked = np.where(prob.void_mask, 0.0, kr_tr.peak_elem_vm_3d)
    solid = (rho_clean >= 0.45) & (~prob.void_mask)
    vm_vals = vm_masked[solid] if np.any(solid) else vm_masked.ravel()
    return {
        "modal": kr_modal,
        "transient": kr_tr,
        "f1_hz": f1,
        "vm_p99_mpa": float(np.percentile(vm_vals, 99.0)),
        "vm_max_mpa": float(np.max(vm_vals)),
        "peak_disp_mm": float(kr_tr.peak_disp_mm),
        "daf": float(kr_tr.kratos_daf),
        "vm_3d": vm_masked,
        "elapsed_s": float(kr_modal.elapsed_s + kr_tr.elapsed_s),
    }


def run_d07(
    *,
    nx: int = 36,
    ny: int = 8,
    nz: int = 12,
    Lx: float = 360.0,
    Ly: float = 80.0,
    Lz: float = 120.0,
    vol_frac: float = 0.40,
    n_iter: int = 20,
    kratos_max_steps: int = 28,
    profile_name: str = "leg_jump_landing_70kg.csv",
    use_kratos: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 3-way 70 kgf jump landing TO proof on Dual-Cylinder-Hub Robot Frame."""
    repo_root = Path(__file__).resolve().parents[2]
    target_dir = out_dir or (repo_root / "outputs" / "stage2")
    target_dir.mkdir(parents=True, exist_ok=True)
    prof_path = _ensure_profile(repo_root, profile_name)

    dyn_case = DynamicMBDLoadCase.from_csv(
        prof_path,
        name=prof_path.stem,
        input_units="mm_N_s",
        max_esl_cases=4,
        include_inertia=True,
    )
    prob_ref = _build_hub_frame(nx, ny, nz, Lx, Ly, Lz)
    active_elems = int(np.sum(~prob_ref.void_mask))
    print(
        f"[D07] Dual-Cylinder-Hub Robot Frame {nx}x{ny}x{nz} ({Lx:.0f}x{Ly:.0f}x{Lz:.0f} mm) | "
        f"active={active_elems}/{prob_ref.mesh.n_elems}, DoF={prob_ref.mesh.n_dof:,} | {profile_name}"
    )

    # 1. Static Peak TO
    t0 = time.perf_counter()
    ts_dyn = dyn_case.timeseries
    i_peak = int(np.argmax(np.linalg.norm(ts_dyn.force_B, axis=1)))
    static_peak = ForceLoadCase(
        name=f"{dyn_case.name}_StaticPeak",
        force_N=tuple((ts_dyn.force_B[i_peak] * dyn_case.load_scale).tolist()),  # type: ignore[arg-type]
        moment_Nmm=tuple((ts_dyn.moment_B[i_peak] * dyn_case.load_scale).tolist()),  # type: ignore[arg-type]
    )
    prob_st = _build_hub_frame(nx, ny, nz, Lx, Ly, Lz)
    prob_st.add_loadcase(static_peak)
    res_st = prob_st.solve(vol_frac=vol_frac, n_iter=n_iter, optimizer="nlopt_ccsaq")
    t_st = time.perf_counter() - t0

    # 2. Dynamic Outer ESL TO
    t0 = time.perf_counter()
    prob_esl = _build_hub_frame(nx, ny, nz, Lx, Ly, Lz)
    prob_esl.add_loadcase(dyn_case)
    res_esl = prob_esl.solve(
        vol_frac=vol_frac,
        n_iter=n_iter,
        optimizer="nlopt_ccsaq",
        dynamic_method="esl",
    )
    t_esl = time.perf_counter() - t0

    # 3. Beyond-ESL Modal Transient Adjoint TO (2-Stage ESL Warm-Start)
    t0 = time.perf_counter()
    prob_adj = _build_hub_frame(nx, ny, nz, Lx, Ly, Lz)
    prob_adj.add_loadcase(dyn_case)
    res_adj = prob_adj.solve(
        vol_frac=vol_frac,
        n_iter=n_iter,
        optimizer="nlopt_ccsaq",
        dynamic_method="modal_adjoint",
        two_stage_esl_warmstart=True,
        modal_adjoint_config=ModalTransientAdjointConfig(
            n_modes=18,
            damping_zeta=dyn_case.damping_zeta,
            include_mode_acceleration=True,
            include_inertia=True,
        ),
    )
    t_adj = time.perf_counter() - t0

    # 4. Independent Kratos 10.4.4 Modal + Bossak Implicit Dynamic verification
    kratos_ok = bool(use_kratos and is_kratos_available())
    if kratos_ok:
        print(f"[D07] Running Kratos 10.4.4 Modal + Bossak (max_steps={kratos_max_steps}) for all 3 designs...")
        kr_st = _verify_kratos_case(prob_ref, res_st.cleaned_rho_3d, dyn_case, kratos_max_steps=kratos_max_steps)
        kr_esl = _verify_kratos_case(prob_ref, res_esl.cleaned_rho_3d, dyn_case, kratos_max_steps=kratos_max_steps)
        kr_adj = _verify_kratos_case(prob_ref, res_adj.cleaned_rho_3d, dyn_case, kratos_max_steps=kratos_max_steps)
        cbar_label = "Kratos Bossak Peak von Mises Stress (MPa)"
    else:
        kr_st = kr_esl = kr_adj = None
        cbar_label = "Element Strain Energy (N·mm)"

    # Export CAD STL for Beyond-ESL design
    stl_path = target_dir / "d07_robot_hub_beyond_esl.stl"
    res_adj.export_stl(stl_path, threshold=0.45, smooth_iters=2, binary=True)

    def _entry(res: Any, kr: dict[str, Any] | None, elapsed: float) -> dict[str, Any]:
        return {
            "mass_g": round(float(res.mass_g), 2),
            "actual_vf": round(float(res.actual_vol_frac), 4),
            "surrogate_f1_hz": round(float(res.f1_hz), 3),
            "kratos_f1_hz": round(kr["f1_hz"], 3) if kr else None,
            "vm_p99_mpa": round(kr["vm_p99_mpa"], 3) if kr else None,
            "vm_max_mpa": round(kr["vm_max_mpa"], 3) if kr else None,
            "peak_disp_mm": round(kr["peak_disp_mm"], 4) if kr else round(float(res.max_disp_mm), 4),
            "daf": round(kr["daf"], 4) if kr else round(float(res.daf), 4),
            "connected_26": bool(res.connectivity.hubs_connected_26),
            "opt_elapsed_s": round(elapsed, 3),
            "kratos_elapsed_s": round(kr["elapsed_s"], 3) if kr else 0.0,
        }

    e_st = _entry(res_st, kr_st, t_st)
    e_esl = _entry(res_esl, kr_esl, t_esl)
    e_adj = _entry(res_adj, kr_adj, t_adj)

    def _plot_bossak(ax: Any) -> None:
        if kr_st and kr_esl and kr_adj:
            ax.plot(kr_st["transient"].t_s * 1000.0, kr_st["transient"].max_disp_history_mm, lw=1.6, color="#64748B", label="Static Peak TO")
            ax.plot(kr_esl["transient"].t_s * 1000.0, kr_esl["transient"].max_disp_history_mm, lw=1.6, color="#0F766E", label="Outer ESL TO")
            ax.plot(kr_adj["transient"].t_s * 1000.0, kr_adj["transient"].max_disp_history_mm, lw=1.8, ls="--", color="#2563EB", label="Beyond-ESL Adjoint")
            ax.set_ylabel("Kratos max |u(t)| (mm)")
            ax.set_title("Kratos Bossak 과도 응답 (70 kgf 점프 착지)")
        else:
            ax.plot([0.0, 1.0], [0.0, 0.0], label="No Kratos")
        ax.set_xlabel("Time (ms)")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, fontsize=7.2)

    def _fmt(v: float | None, fmt: str) -> str:
        return format(v, fmt) if v is not None else "-"

    rows = [
        ["Static Peak TO", _fmt(e_st["kratos_f1_hz"], ".1f"), _fmt(e_st["vm_p99_mpa"], ".2f"), f"{e_st['peak_disp_mm']:.3f}", f"{e_st['daf']:.2f}×", f"{e_st['mass_g']:.1f}", "OK" if e_st["connected_26"] else "WARN", f"{t_st:.1f}/{e_st['kratos_elapsed_s']:.1f}s"],
        ["Outer ESL TO", _fmt(e_esl["kratos_f1_hz"], ".1f"), _fmt(e_esl["vm_p99_mpa"], ".2f"), f"{e_esl['peak_disp_mm']:.3f}", f"{e_esl['daf']:.2f}×", f"{e_esl['mass_g']:.1f}", "OK" if e_esl["connected_26"] else "WARN", f"{t_esl:.1f}/{e_esl['kratos_elapsed_s']:.1f}s"],
        ["Beyond-ESL Adjoint", _fmt(e_adj["kratos_f1_hz"], ".1f"), _fmt(e_adj["vm_p99_mpa"], ".2f"), f"{e_adj['peak_disp_mm']:.3f}", f"{e_adj['daf']:.2f}×", f"{e_adj['mass_g']:.1f}", "OK" if e_adj["connected_26"] else "WARN", f"{t_adj:.1f}/{e_adj['kratos_elapsed_s']:.1f}s"],
    ]

    png_path = target_dir / "d07_robot_hub_dynamic_dashboard.png"
    f_st = kr_st["vm_3d"] if kr_st else res_st.elem_energy_3d
    f_esl = kr_esl["vm_3d"] if kr_esl else res_esl.elem_energy_3d
    f_adj = kr_adj["vm_3d"] if kr_adj else res_adj.elem_energy_3d
    BenchmarkDashboardBuilder().render_dashboard(
        png_path,
        suptitle=f"Stage 2 [D07] 이중 원통 허브 로봇 프레임 3-Way 동적 실증 — {profile_name}",
        subtitle=f"{nx}×{ny}×{nz} ({Lx:.0f}×{Ly:.0f}×{Lz:.0f} mm · active {active_elems:,} el) · vf={vol_frac} · n_iter={n_iter} · Kratos Bossak · pasteljet",
        panels=[
            TopologyPanelSpec(
                "Static Peak TO",
                f"f1={e_st['kratos_f1_hz'] or e_st['surrogate_f1_hz']:.1f} Hz · P99={_fmt(e_st['vm_p99_mpa'], '.2f')} MPa · u={e_st['peak_disp_mm']:.3f} mm",
                prob_ref.mesh,
                res_st.cleaned_rho_3d,
                f_st,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                "Dynamic Outer ESL TO",
                f"f1={e_esl['kratos_f1_hz'] or e_esl['surrogate_f1_hz']:.1f} Hz · P99={_fmt(e_esl['vm_p99_mpa'], '.2f')} MPa · u={e_esl['peak_disp_mm']:.3f} mm",
                prob_ref.mesh,
                res_esl.cleaned_rho_3d,
                f_esl,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                "Beyond-ESL Modal Adjoint",
                f"f1={e_adj['kratos_f1_hz'] or e_adj['surrogate_f1_hz']:.1f} Hz · P99={_fmt(e_adj['vm_p99_mpa'], '.2f')} MPa · u={e_adj['peak_disp_mm']:.3f} mm",
                prob_ref.mesh,
                res_adj.cleaned_rho_3d,
                f_adj,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
        ],
        cbar_label=cbar_label,
        table_title="Kratos 10.4.4 모달 · Bossak 과도 응답 3-Way 정량 비교",
        table_headers=["Method", "f1 (Hz)", "vmP99 (MPa)", "Peak |u| (mm)", "DAF", "Mass (g)", "Conn26", "TO/Kratos"],
        table_rows=rows,
        plot_callback=_plot_bossak,
        cmap_name="pasteljet",
        col_widths=[0.20, 0.10, 0.12, 0.13, 0.09, 0.10, 0.09, 0.17],
        table_fontsize=7.2,
    )

    summary: dict[str, Any] = {
        "profile": profile_name,
        "mesh": {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "Lx": Lx,
            "Ly": Ly,
            "Lz": Lz,
            "n_elems_total": prob_ref.mesh.n_elems,
            "n_elems_active": active_elems,
            "n_dof": prob_ref.mesh.n_dof,
            "vol_frac": vol_frac,
            "n_iter": n_iter,
        },
        "kratos_verified": kratos_ok,
        "kratos_max_steps": kratos_max_steps,
        "cases": {
            "static_peak": e_st,
            "outer_esl": e_esl,
            "beyond_esl_modal_adjoint": e_adj,
        },
        "outputs": {
            "dashboard_png": png_path.name,
            "stl": stl_path.name,
            "stl_bytes": int(stl_path.stat().st_size),
        },
    }
    json_path = target_dir / "d07_robot_hub_dynamic_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[D07] Done | Static/ESL/Adjoint saved | {png_path} | STL={stl_path.stat().st_size/1024:.0f} KB")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="D07 Dual-Cylinder-Hub Robot Frame MBD 3-Way Proof")
    parser.add_argument("--nx", type=int, default=36)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--vol-frac", type=float, default=0.40)
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--kratos-steps", type=int, default=28)
    parser.add_argument("--no-kratos", action="store_true")
    args = parser.parse_args()
    run_d07(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        vol_frac=args.vol_frac,
        n_iter=args.n_iter,
        kratos_max_steps=args.kratos_steps,
        use_kratos=not args.no_kratos,
    )


if __name__ == "__main__":
    main()
