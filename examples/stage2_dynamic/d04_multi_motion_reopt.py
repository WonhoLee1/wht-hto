"""Stage 2 [D04]: Multi-Motion Unified TO & WarmStartBank Fast Re-Optimization on Unseen OOD Profile."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import FuncFormatter

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    DynamicMBDLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    WarmStartBank,
    is_kratos_available,
)
from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles

TRAIN_PROFILES = [
    "shank_walking_70kg.csv",
    "shank_running_70kg.csv",
    "leg_jump_landing_70kg.csv",
]
OOD_PROFILE = "ankle_multigait_70kg.csv"


def _make_problem(nx: int, ny: int, nz: int) -> DesignProblem:
    return (
        DesignProblem.from_robot_hub_link(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=384.0,
            Ly=80.0,
            Lz=120.0,
            r_sleeve=42.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 [D04] Multi-Motion Unified TO & Warm-Start Re-Opt")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--vol-frac", type=float, default=0.40)
    parser.add_argument("--kratos-steps", type=int, default=20)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 verification")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    prof_dir = repo_root / "data" / "profiles"
    if not (prof_dir / TRAIN_PROFILES[0]).exists():
        generate_default_70kg_profiles(prof_dir, body_mass_kg=70.0)

    use_kratos = (not args.no_kratos) and is_kratos_available()
    print(
        f"=== Stage 2 [D04] Multi-Motion Unified TO & WarmStartBank Re-Opt "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, kratos={use_kratos}) ==="
    )

    # Stage A1: Train individual basis profiles for WarmStartBank
    train_cases: list[DynamicMBDLoadCase] = []
    solved_pairs: list[tuple[Any, np.ndarray]] = []
    basis_records: list[dict[str, Any]] = []
    for fname in TRAIN_PROFILES:
        lc = DynamicMBDLoadCase.from_csv(prof_dir / fname, name=Path(fname).stem, max_esl_cases=3)
        train_cases.append(lc)
        prob = _make_problem(args.nx, args.ny, args.nz).add_loadcase(lc)
        t0 = time.perf_counter()
        res = prob.solve(vol_frac=args.vol_frac, n_iter=20, beta_max=8.0, optimizer="nlopt_ccsaq")
        dt_s = time.perf_counter() - t0
        solved_pairs.append((lc.timeseries, res.rho_3d))
        basis_records.append({
            "profile": fname,
            "elapsed_s": round(dt_s, 3),
            "compliance_Nmm": round(float(res.compliance_history[-1]), 3),
            "f1_hz": round(float(res.f1_hz), 2),
            "connected": bool(res.connectivity.hubs_connected_26),
            "connected_6": bool(res.connectivity.hubs_connected),
        })
        print(f"  [Basis: {fname:26s}] t={dt_s:5.2f}s | C={res.compliance_history[-1]:9.2f} | f1={res.f1_hz:5.1f} Hz")

    bank = WarmStartBank.from_solved_cases(solved_pairs)

    # Stage A2: Multi-motion unified TO (KS Min-Max across 3 motions)
    prob_unified = _make_problem(args.nx, args.ny, args.nz)
    for lc in train_cases:
        prob_unified.add_loadcase(lc)
    t0 = time.perf_counter()
    res_unified = prob_unified.solve(
        vol_frac=args.vol_frac,
        n_iter=24,
        beta_max=8.0,
        aggregation="ks_minmax",
        optimizer="nlopt_ccsaq",
    )
    t_unified = time.perf_counter() - t0
    print(f"  [Unified 3-Motion KS Min-Max    ] t={t_unified:5.2f}s | C={res_unified.compliance_history[-1]:9.2f} | f1={res_unified.f1_hz:5.1f} Hz")

    # Stage B: Unseen OOD profile (ankle_multigait_70kg.csv) comparison
    ood_lc = DynamicMBDLoadCase.from_csv(prof_dir / OOD_PROFILE, name=Path(OOD_PROFILE).stem, max_esl_cases=3)
    seed_rho = bank.predict_seed_for_timeseries(ood_lc.timeseries, temperature=0.25)

    # B1: Cold start (FEM 3D, NLopt LD_CCSAQ, 24 iters, 2-stage continuation)
    t0 = time.perf_counter()
    res_cold = _make_problem(args.nx, args.ny, args.nz).add_loadcase(ood_lc).solve(
        vol_frac=args.vol_frac, n_iter=24, beta_max=8.0, outer_esl_iters=2, optimizer="nlopt_ccsaq"
    )
    t_cold = time.perf_counter() - t0

    # B2: Warm-start seed + fast FEM re-opt (NLopt LD_CCSAQ, 8 iters, single stage polish)
    t0 = time.perf_counter()
    res_warm_fem = _make_problem(args.nx, args.ny, args.nz).add_loadcase(ood_lc).solve(
        vol_frac=args.vol_frac, n_iter=8, beta_max=8.0, outer_esl_iters=1, optimizer="nlopt_ccsaq", warm_start_rho=seed_rho
    )
    t_warm_fem = time.perf_counter() - t0

    # B3: Warm-start seed + Matrix-Free HiDeNN-PCG re-opt (0 B 3D K, OC, 6 iters)
    t0 = time.perf_counter()
    res_warm_pgd = _make_problem(args.nx, args.ny, args.nz).add_loadcase(ood_lc).solve(
        vol_frac=args.vol_frac, n_iter=6, beta_max=8.0, outer_esl_iters=1, solver_mode="hidenn_pcg", use_chidenn=False, optimizer="oc", warm_start_rho=seed_rho
    )
    t_warm_pgd = time.perf_counter() - t0

    speedup_fem = t_cold / max(t_warm_fem, 1e-6)
    speedup_pgd = t_cold / max(t_warm_pgd, 1e-6)

    kr_checks: dict[str, Any] = {}
    if use_kratos:
        for label, res_obj, lc_eval in (
            ("unified_on_jump", res_unified, train_cases[2]),
            ("ood_cold", res_cold, ood_lc),
            ("ood_warm_fem", res_warm_fem, ood_lc),
            ("ood_warm_pgd", res_warm_pgd, ood_lc),
        ):
            kr_rep = res_obj.verify_with_kratos(lc_eval, n_modes=3, max_steps=args.kratos_steps)
            kr_checks[label] = kr_rep.to_dict()

    summary: dict[str, Any] = {
        "train_profiles": TRAIN_PROFILES,
        "ood_profile": OOD_PROFILE,
        "basis_runs": basis_records,
        "unified_multimotion": {
            "elapsed_s": round(t_unified, 3),
            "objective_Nmm": round(float(res_unified.compliance_history[-1]), 3),
            "f1_hz": round(float(res_unified.f1_hz), 2),
            "connected": bool(res_unified.connectivity.hubs_connected_26),
            "connected_6": bool(res_unified.connectivity.hubs_connected),
            "actual_vol_frac": round(float(res_unified.actual_vol_frac), 4),
        },
        "ood_comparison": {
            "cold_nlopt_30": {
                "elapsed_s": round(t_cold, 3),
                "compliance_Nmm": round(float(res_cold.compliance_history[-1]), 3),
                "f1_hz": round(float(res_cold.f1_hz), 2),
                "connected": bool(res_cold.connectivity.hubs_connected_26),
                "connected_6": bool(res_cold.connectivity.hubs_connected),
            },
            "warm_nlopt_10": {
                "elapsed_s": round(t_warm_fem, 3),
                "speedup_vs_cold": round(speedup_fem, 2),
                "compliance_Nmm": round(float(res_warm_fem.compliance_history[-1]), 3),
                "f1_hz": round(float(res_warm_fem.f1_hz), 2),
                "connected": bool(res_warm_fem.connectivity.hubs_connected_26),
                "connected_6": bool(res_warm_fem.connectivity.hubs_connected),
            },
            "warm_pgd_6": {
                "elapsed_s": round(t_warm_pgd, 3),
                "speedup_vs_cold": round(speedup_pgd, 2),
                "compliance_Nmm": round(float(res_warm_pgd.compliance_history[-1]), 3),
                "f1_hz": round(float(res_warm_pgd.f1_hz), 2),
                "connected": bool(res_warm_pgd.connectivity.hubs_connected_26),
                "connected_6": bool(res_warm_pgd.connectivity.hubs_connected),
                "cp_rel_err": res_warm_pgd.metadata.get("cp_rel_err"),
            },
        },
        "kratos_verification": kr_checks if kr_checks else None,
    }

    out_dir = repo_root / "outputs" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d04_multi_motion_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    dash_path = out_dir / "d04_multi_motion_dashboard.png"

    def _plot_speedup(ax) -> None:
        labels = ["Cold\nNLopt-24", "Warm\nNLopt-8", "Warm\nPCG-6"]
        times = [t_cold, t_warm_fem, t_warm_pgd]
        bars = ax.bar(labels, times, color=["#64748B", "#0F766E", "#2563EB"], width=0.55)
        ax.set_yscale("log")
        ax.set_ylim(0.05, 65.0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}s" if v >= 0.01 else ""))
        ax.set_ylabel("Wall Time (s, log)")
        ax.set_title(f"OOD 전환 시간 비교 (Warm NLopt {speedup_fem:.2f}× 가속)")
        ax.grid(True, axis="y", which="both", ls=":", alpha=0.45)
        for bar, tv in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width() / 2.0, tv * 1.25, f"{tv:.2f}s", ha="center", va="bottom", fontsize=7.6)

    def _kr_row(label: str, key: str, t_s: float, f1_v: float, conn_b: bool, sp_str: str) -> list[str]:
        if key in kr_checks:
            d_k = kr_checks[key]
            gap_f1 = f"{d_k['surrogate_gap']['freq_gap_pct']:.2f}%"
            vm_s = f"{d_k['transient']['peak_vm_p99_mpa']:.2f}" if d_k["transient"] else "-"
        else:
            gap_f1 = "-"
            vm_s = "-"
        return [label, f"{t_s:.2f}s", sp_str, f"{f1_v:.1f}", gap_f1, vm_s, "OK" if conn_b else "WARN"]

    BenchmarkDashboardBuilder().render_multi_topology_dashboard(
        dash_path,
        suptitle="Stage 2 [D04] 이중 원통 허브 로봇 프레임 — 다중 동작 통합 TO & WarmStartBank OOD 재최적화",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (384×80×120 mm · 이중 원통 허브) · vf={args.vol_frac} · 학습 3종 → OOD(ankle_multigait) · pasteljet",
        panels=[
            TopologyPanelSpec(
                title="Unified 3-Motion KS Min-Max",
                subtitle=f"f1={res_unified.f1_hz:.1f} Hz, Conn={'OK' if res_unified.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=res_unified.mesh,
                rho_3d=res_unified.cleaned_rho_3d,
                field_3d=res_unified.cleaned_rho_3d,
                void_mask=res_unified.void_mask,
                solid_threshold=0.45 if res_unified.connectivity.hubs_connected_26 else 0.35,
            ),
            TopologyPanelSpec(
                title="OOD Cold NLopt-24",
                subtitle=f"t={t_cold:.2f}s, f1={res_cold.f1_hz:.1f} Hz, Conn={'OK' if res_cold.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=res_cold.mesh,
                rho_3d=res_cold.cleaned_rho_3d,
                field_3d=res_cold.cleaned_rho_3d,
                void_mask=res_cold.void_mask,
                solid_threshold=0.45 if res_cold.connectivity.hubs_connected_26 else 0.35,
            ),
            TopologyPanelSpec(
                title="OOD Warm NLopt-8",
                subtitle=f"t={t_warm_fem:.2f}s ({speedup_fem:.2f}×), f1={res_warm_fem.f1_hz:.1f} Hz, Conn={'OK' if res_warm_fem.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=res_warm_fem.mesh,
                rho_3d=res_warm_fem.cleaned_rho_3d,
                field_3d=res_warm_fem.cleaned_rho_3d,
                void_mask=res_warm_fem.void_mask,
                solid_threshold=0.45 if res_warm_fem.connectivity.hubs_connected_26 else 0.35,
            ),
            TopologyPanelSpec(
                title="OOD Warm HiDeNN-PCG-6",
                subtitle=f"t={t_warm_pgd:.2f}s (0 B K), f1={res_warm_pgd.f1_hz:.1f} Hz, Conn={'OK' if res_warm_pgd.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=res_warm_pgd.mesh,
                rho_3d=res_warm_pgd.cleaned_rho_3d,
                field_3d=res_warm_pgd.cleaned_rho_3d,
                void_mask=res_warm_pgd.void_mask,
                solid_threshold=0.45 if res_warm_pgd.connectivity.hubs_connected_26 else 0.35,
            ),
        ],
        cbar_label="Element Density ρ",
        table_title="Kratos 10.4.4 검증 및 가속 배수 요약",
        table_headers=["Case", "Time", "Speedup", "f1", "Gap", "vmP99", "Conn"],
        table_rows=[
            _kr_row("Unified", "unified_on_jump", t_unified, res_unified.f1_hz, res_unified.connectivity.hubs_connected_26, "-"),
            _kr_row("Cold-24", "ood_cold", t_cold, res_cold.f1_hz, res_cold.connectivity.hubs_connected_26, "1.00×"),
            _kr_row("Warm-NL8", "ood_warm_fem", t_warm_fem, res_warm_fem.f1_hz, res_warm_fem.connectivity.hubs_connected_26, f"{speedup_fem:.2f}×"),
            _kr_row("Warm-PCG6", "ood_warm_pgd", t_warm_pgd, res_warm_pgd.f1_hz, res_warm_pgd.connectivity.hubs_connected_26, f"{speedup_pgd:.2f}×"),
        ],
        plot_callback=_plot_speedup,
        cmap_name="pasteljet",
        col_widths=[0.19, 0.13, 0.14, 0.12, 0.13, 0.15, 0.14],
        table_fontsize=7.0,
    )

    print(f"  [OOD Cold NLopt-24 ] t={t_cold:5.2f}s | C={res_cold.compliance_history[-1]:9.2f} | f1={res_cold.f1_hz:5.1f} Hz")
    print(f"  [OOD Warm NLopt-8  ] t={t_warm_fem:5.2f}s ({speedup_fem:.2f}x) | C={res_warm_fem.compliance_history[-1]:9.2f} | f1={res_warm_fem.f1_hz:5.1f} Hz")
    print(f"  [OOD Warm PCG-6    ] t={t_warm_pgd:5.2f}s ({speedup_pgd:.2f}x) | C={res_warm_pgd.compliance_history[-1]:9.2f} | f1={res_warm_pgd.f1_hz:5.1f} Hz")
    import sys

    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_d04_guide

    guide_path = build_d04_guide(repo_root)
    print(f"Saved: {out_path} | {dash_path} | {guide_path}")


if __name__ == "__main__":
    main()
