"""Master runner & integrated scorecard generator for Stage P (P01~P12)."""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_mech_doe import STAGE_P_DEFAULT_OUT, save_stage_p_json, setup_stage_p_matplotlib
from p01_cantilever_sizing import run_p01
from p02_simply_supported_girder import run_p02
from p03_lbracket_corner_stress import run_p03
from p04_perforated_plate_hole import run_p04
from p05_hollow_torsion_shaft import run_p05
from p06_ibeam_section_sizing import run_p06
from p07_rib_stiffened_plate import run_p07
from p08_bimaterial_sandwich_beam import run_p08
from p09_lame_cylinder_housing import run_p09
from p10_robot_arm_modal_sizing import run_p10
from p11_vibration_mount_frf import run_p11
from p12_robot_hub_link_70kg import run_p12

REGISTRY: list[tuple[str, Callable[[Path], dict[str, Any]]]] = [
    ("P01", run_p01),
    ("P02", run_p02),
    ("P03", run_p03),
    ("P04", run_p04),
    ("P05", run_p05),
    ("P06", run_p06),
    ("P07", run_p07),
    ("P08", run_p08),
    ("P09", run_p09),
    ("P10", run_p10),
    ("P11", run_p11),
    ("P12", run_p12),
]


def _count_gates(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = {"Go": 0, "Conditional-Go": 0, "No-Go": 0}
    for it in items:
        g = str(it["gates"][key])
        counts[g] = counts.get(g, 0) + 1
    return counts


def render_scorecard_png(png_path: Path, results: list[dict[str, Any]]) -> Path:
    """Render 3-panel Stage P integrated summary chart (accuracy, speedup, opt parity)."""
    setup_stage_p_matplotlib(9)
    ids = [r["bench_id"] for r in results]
    x = np.arange(len(ids))
    id_err = [float(r["doe_summary"]["id_max_rel_err_pct"]) for r in results]
    ood_err = [float(r["doe_summary"]["ood_max_rel_err_pct"]) for r in results]
    on_spd = [float(r["doe_summary"]["online_speedup"]) for r in results]
    opt_spd = [float(r["opt_summary"]["opt_only_speedup"]) for r in results]
    opt_diff = [float(r["opt_summary"]["max_param_diff_pct"]) for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)

    w = 0.36
    axes[0].bar(x - w / 2, id_err, width=w, color="#2563eb", label="ID 최대 오차 (%)")
    axes[0].bar(x + w / 2, ood_err, width=w, color="#10b981", label="OOD(보정 후) 최대 오차 (%)")
    axes[0].axhline(1.0, color="#16a34a", linestyle="--", linewidth=1.0, label="Go 기준 (1%)")
    axes[0].axhline(3.0, color="#f59e0b", linestyle=":", linewidth=1.0, label="Cond 기준 (3%)")
    axes[0].set_xticks(x, ids, rotation=35, fontsize=8)
    axes[0].set_ylabel("최대 상대오차 (%)")
    axes[0].set_title("① DOE 정확도 (ID & OOD)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5)

    axes[1].bar(x - w / 2, on_spd, width=w, color="#0ea5e9", label="DOE 온라인 가속비 (×)")
    axes[1].bar(x + w / 2, opt_spd, width=w, color="#6366f1", label="Opt 구간 가속비 (×)")
    axes[1].set_yscale("log")
    axes[1].axhline(20.0, color="#16a34a", linestyle="--", linewidth=1.0, label="Go 기준 (20×)")
    axes[1].set_xticks(x, ids, rotation=35, fontsize=8)
    axes[1].set_ylabel("가속비 (×, log)")
    axes[1].set_title("② 온라인 추론 · 최적화 가속비")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5)

    colors = ["#10b981" if r["opt_summary"]["cons_surr_verified_ok"] else "#ef4444" for r in results]
    axes[2].bar(x, opt_diff, color=colors, label="최적해 변수 편차 (%)")
    axes[2].axhline(2.0, color="#16a34a", linestyle="--", linewidth=1.0, label="Go 기준 (2%)")
    axes[2].axhline(5.0, color="#f59e0b", linestyle=":", linewidth=1.0, label="Cond 기준 (5%)")
    axes[2].set_xticks(x, ids, rotation=35, fontsize=8)
    axes[2].set_ylabel("최대 정규화 편차 (%)")
    axes[2].set_title("③ SLSQP 최적해 정합도 (녹색=제약 PASS)")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.5)

    fig.suptitle("Stage P — 대표 기구 설계 12종 (P01~P12) DOE · 최적화 통합 스코어카드", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    return png_path


def write_scorecard_md(md_path: Path, scorecard: dict[str, Any]) -> Path:
    """Write Stage P integrated Markdown scorecard strictly in UTF-8 without BOM."""
    ac = scorecard["accuracy_opt_counts"]
    ov = scorecard["overall_counts"]
    lines = [
        "# Stage P — 대표 기구 설계 12종 (`P01~P12`) 통합 스코어카드",
        "",
        f"> **총 실행 시간**: `{scorecard['total_elapsed_s']:.1f}s` | **정확도·최적화 Gate**: `Go {ac['Go']} · Cond {ac['Conditional-Go']} · No-Go {ac['No-Go']}` | **종합 Gate(경제성 포함)**: `Go {ov['Go']} · Cond {ov['Conditional-Go']} · No-Go {ov['No-Go']}`",
        "",
        "![Stage P 12종 통합 스코어카드](stage_p_scorecard.png)",
        "",
        "| ID | 예제명 | 4대 축 | 주력 트랙 | ID 최대오차 | OOD(보정) | $R^2$ | 온라인 가속 | $N_{be}$ | Opt 편차 | 제약 | Opt 가속 | 정확/최적 Gate | 종합 Gate |",
        "| :---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |",
    ]
    for r in scorecard["benchmarks"]:
        ds, os_, g = r["doe_summary"], r["opt_summary"], r["gates"]
        nbe = "∞" if ds["n_break_even"] is None else f"{ds['n_break_even']:.0f}"
        ok = "PASS" if os_["cons_surr_verified_ok"] else "FAIL"
        lines.append(
            f"| **{r['bench_id']}** | {r['title']} | {', '.join(r['axis_tags'])} | {r['track_label']} "
            f"| {ds['id_max_rel_err_pct']:.3f}% | {ds['ood_max_rel_err_pct']:.3f}% | {ds['r2_all']:.5f} "
            f"| {ds['online_speedup']:.1f}× | {nbe} | {os_['max_param_diff_pct']:.2f}% | {ok} "
            f"| {os_['opt_only_speedup']:.1f}× | `{g['accuracy_opt_gate']}` | `{g['overall_gate']}` |"
        )
    lines.extend([
        "",
        "## 보고서 바로가기",
        "",
        "| ID | Report A (DOE) | Report B (최적화) | Kratos 10.4.4 |",
        "| :---: | --- | --- | --- |",
    ])
    for r in scorecard["benchmarks"]:
        art = r["artifacts"]
        kr = r.get("kratos_check")
        kr_s = f"`u_L2={kr['u_l2_vs_fem']:.2e}`" if kr else "-"
        lines.append(f"| **{r['bench_id']}** | [{art['doe_md']}]({art['doe_md']}) | [{art['opt_md']}]({art['opt_md']}) | {kr_s} |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_suite(output_dir: Path = STAGE_P_DEFAULT_OUT, only: set[str] | None = None) -> dict[str, Any]:
    """Execute Stage P benchmarks and write integrated JSON/PNG/MD scorecards."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    for bid, fn in REGISTRY:
        if only and bid not in only:
            continue
        t0 = time.perf_counter()
        res = fn(output_dir)
        dt = time.perf_counter() - t0
        ds, os_, g = res["doe_summary"], res["opt_summary"], res["gates"]
        print(
            f"[{bid}] {dt:5.1f}s | acc={g['accuracy_opt_gate']:14s} ov={g['overall_gate']:14s} "
            f"| ID={ds['id_max_rel_err_pct']:.3f}% OOD={ds['ood_max_rel_err_pct']:.3f}% "
            f"sp={ds['online_speedup']:.1f}x Nbe={ds['n_break_even']} "
            f"| opt_diff={os_['max_param_diff_pct']:.2f}% ok={os_['cons_surr_verified_ok']} opt_sp={os_['opt_only_speedup']:.1f}x",
            flush=True,
        )
        results.append(res)

    scorecard = {
        "suite": "Stage P (P01~P12)",
        "total_elapsed_s": float(time.perf_counter() - t_all),
        "n_benchmarks": len(results),
        "accuracy_opt_counts": _count_gates(results, "accuracy_opt_gate"),
        "overall_counts": _count_gates(results, "overall_gate"),
        "benchmarks": results,
    }
    save_stage_p_json(output_dir / "stage_p_scorecard.json", scorecard)
    render_scorecard_png(output_dir / "stage_p_scorecard.png", results)
    write_scorecard_md(output_dir / "stage_p_scorecard.md", scorecard)
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage P (P01~P12) mechanical design DOE & Opt suite.")
    parser.add_argument("--only", type=str, default="", help="Comma-separated IDs (e.g., P01,P02).")
    args = parser.parse_args()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()} if args.only else None
    sc = run_suite(only=only)
    print(f"DONE Stage P ({sc['n_benchmarks']} benchmarks) in {sc['total_elapsed_s']:.1f}s | acc={sc['accuracy_opt_counts']} | ov={sc['overall_counts']}")


if __name__ == "__main__":
    main()
