"""Stage 2 [D02]: Half-Sine Transient Impact Pulse Outer ESL TO vs Kratos 10.4.4 Implicit Dynamic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    DynamicMBDLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    is_kratos_available,
    run_static_vs_dynamic_kratos_proof,
)
from wht_hto.mbd.base_adapter import MBDTimeSeries


def _build_half_sine_pulse_case(
    peak_fz_n: float = -1500.0,
    pulse_dur_s: float = 0.020,
    total_dur_s: float = 0.150,
    dt_s: float = 0.001,
) -> DynamicMBDLoadCase:
    t = np.arange(0.0, total_dur_s + 0.5 * dt_s, dt_s, dtype=np.float64)
    pulse = np.where((t >= 0.005) & (t <= 0.005 + pulse_dur_s), np.sin(np.pi * (t - 0.005) / pulse_dur_s), 0.0)
    force_b = np.column_stack([np.zeros_like(t), np.zeros_like(t), peak_fz_n * pulse])
    zeros = np.zeros_like(force_b)
    gravity_b = np.tile(np.array([0.0, 0.0, -9810.0], dtype=np.float64), (t.size, 1))
    ts = MBDTimeSeries(
        t=t,
        force_B=force_b,
        moment_B=zeros,
        a_G_B=zeros,
        omega_B=zeros,
        alpha_B=zeros,
        gravity_B=gravity_b,
        frame="body",
    )
    return DynamicMBDLoadCase(
        name="HalfSine20ms",
        timeseries=ts,
        damping_zeta=0.03,
        include_inertia=False,
        max_esl_cases=4,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 [D02] Half-Sine Transient Pulse ESL Benchmark")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--vol-frac", type=float, default=0.42)
    parser.add_argument("--n-iter", type=int, default=30)
    parser.add_argument("--kratos-steps", type=int, default=30)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 Bossak verification")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    dyn_case = _build_half_sine_pulse_case()
    prob = (
        DesignProblem.from_box(
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            Lx=400.0,
            Ly=80.0,
            Lz=120.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
    )

    print(
        f"=== Stage 2 [D02] Half-Sine 20 ms Pulse ESL TO "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, kratos={use_kratos}) ==="
    )
    proof, details = run_static_vs_dynamic_kratos_proof(
        prob,
        dyn_case,
        vol_frac=args.vol_frac,
        n_iter=args.n_iter,
        kratos_max_steps=args.kratos_steps,
        use_kratos=use_kratos,
        profile_name="half_sine_20ms_1500N",
        optimizer="nlopt_ccsaq",
    )
    res_st = details["static_result"]
    res_dy = details["dynamic_result"]

    summary: dict[str, Any] = {
        "proof": proof.to_dict(),
        "static_summary": res_st.summary(),
        "dynamic_summary": res_dy.summary(),
        "outer_esl_history": res_dy.metadata.get("outer_esl_history", []),
    }

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d02_transient_pulse_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    kr_st_dyn = details["kratos_static_transient"]
    kr_dy_dyn = details["kratos_dynamic_transient"]
    if kr_st_dyn is not None and kr_dy_dyn is not None:
        field_st = kr_st_dyn.peak_elem_vm_3d
        field_dy = kr_dy_dyn.peak_elem_vm_3d
        cbar_label = "Kratos Peak von Mises Stress (MPa)"
    else:
        field_st = res_st.elem_energy_3d
        field_dy = res_dy.elem_energy_3d
        cbar_label = "Element Strain Energy (N·mm)"

    def _plot_transient(ax) -> None:
        if kr_st_dyn is not None and kr_dy_dyn is not None:
            ax.plot(kr_st_dyn.t_s * 1000.0, kr_st_dyn.max_disp_history_mm, lw=1.6, color="#0F766E", label="Static Peak TO")
            ax.plot(kr_dy_dyn.t_s * 1000.0, kr_dy_dyn.max_disp_history_mm, lw=1.6, color="#2563EB", label="Dynamic ESL TO")
            esl_ms = summary["outer_esl_history"][-1]["esl_times_ms"] if summary["outer_esl_history"] else []
            for t_ms in esl_ms:
                ax.axvline(t_ms, color="#DC2626", ls="--", lw=1.0, alpha=0.75)
            ax.set_ylabel("Kratos max |u(t)| (mm)")
            ax.set_title("Kratos Bossak 과도 변위 이력 & ESL 시점")
        else:
            ax.plot(dyn_case.timeseries.t * 1000.0, dyn_case.timeseries.force_B[:, 2], lw=1.6, color="#0F766E", label="Pulse Fz(t)")
            ax.set_ylabel("Force Fz (N)")
            ax.set_title("20 ms 반사인 충격 하중 이력")
        ax.set_xlabel("Time (ms)")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.6)

    dash_path = out_dir / "d02_transient_pulse_dashboard.png"
    st_thr = 0.45 if proof.static_to_connected else 0.35
    dy_thr = 0.45 if proof.dynamic_to_connected else 0.35
    BenchmarkDashboardBuilder().render_dashboard(
        dash_path,
        suptitle="Stage 2 [D02] 20 ms 반사인 충격파 — Outer ESL vs Kratos Implicit Dynamic 대시보드",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (400×80×120 mm) · vf={args.vol_frac} · n_iter={args.n_iter} · Fz_peak=-1500 N · Outer ESL {len(summary['outer_esl_history'])} cycles",
        panels=[
            TopologyPanelSpec(
                title="Static Peak TO",
                subtitle=f"f1={proof.static_to_f1_hz:.1f} Hz, vmP99={proof.static_to_peak_vm_p99_mpa:.2f} MPa, Conn={'OK' if proof.static_to_connected else 'WARN (raw ≥0.35)'}",
                mesh=res_st.mesh,
                rho_3d=res_st.rho_3d,
                field_3d=field_st,
                solid_threshold=st_thr,
            ),
            TopologyPanelSpec(
                title="Dynamic ESL TO",
                subtitle=f"f1={proof.dynamic_to_f1_hz:.1f} Hz ({proof.f1_gain_pct:+.1f}%), vmP99={proof.dynamic_to_peak_vm_p99_mpa:.2f} MPa, Conn={'OK' if proof.dynamic_to_connected else 'WARN (raw ≥0.35)'}",
                mesh=res_dy.mesh,
                rho_3d=res_dy.rho_3d,
                field_3d=field_dy,
                solid_threshold=dy_thr,
            ),
        ],
        cbar_label=cbar_label,
        table_title="Kratos 10.4.4 Bossak 과도 응답 비교 요약",
        table_headers=["Mode", "f1 (Hz)", "Peak |u| (mm)", "vm P99 (MPa)", "DAF", "Mass (g)", "Conn"],
        table_rows=[
            ["Static Peak", f"{proof.static_to_f1_hz:.1f}", f"{proof.static_to_peak_u_mm:.4f}", f"{proof.static_to_peak_vm_p99_mpa:.2f}", f"{proof.static_to_daf:.3f}", f"{proof.static_to_mass_g:.0f}", "OK" if proof.static_to_connected else "WARN"],
            ["Dynamic ESL", f"{proof.dynamic_to_f1_hz:.1f}", f"{proof.dynamic_to_peak_u_mm:.4f}", f"{proof.dynamic_to_peak_vm_p99_mpa:.2f}", f"{proof.dynamic_to_daf:.3f}", f"{proof.dynamic_to_mass_g:.0f}", "OK" if proof.dynamic_to_connected else "WARN"],
            ["Delta (Dyn vs St)", f"{proof.f1_gain_pct:+.1f}%", f"{proof.disp_reduction_pct:+.1f}%", f"{proof.vm_p99_reduction_pct:+.2f}%", "-", "-", f"{len(summary['outer_esl_history'])} cyc"],
        ],
        plot_callback=_plot_transient,
        col_widths=[0.20, 0.12, 0.16, 0.16, 0.11, 0.13, 0.12],
    )

    print(
        f"  Static Peak: f1={proof.static_to_f1_hz:.1f}Hz, u={proof.static_to_peak_u_mm:.4f}mm, "
        f"vmP99={proof.static_to_peak_vm_p99_mpa:.2f}MPa, DAF={proof.static_to_daf:.3f}, Conn={proof.static_to_connected}"
    )
    print(
        f"  Dynamic ESL: f1={proof.dynamic_to_f1_hz:.1f}Hz, u={proof.dynamic_to_peak_u_mm:.4f}mm, "
        f"vmP99={proof.dynamic_to_peak_vm_p99_mpa:.2f}MPa, DAF={proof.dynamic_to_daf:.3f}, Conn={proof.dynamic_to_connected}"
    )
    print(
        f"  Delta      : dP99={proof.vm_p99_reduction_pct:+.2f}%, du={proof.disp_reduction_pct:+.2f}%, "
        f"df1={proof.f1_gain_pct:+.2f}%, outer_cycles={len(summary['outer_esl_history'])}"
    )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_d02_guide

    guide_path = build_d02_guide(repo_root)
    print(f"Saved: {out_path} | {dash_path} | {guide_path}")


if __name__ == "__main__":
    main()
