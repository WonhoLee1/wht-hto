"""Master runner & integrated scorecard for Stage T (parametric load/support TO transfer, T01~T06)."""
from __future__ import annotations

import argparse
import json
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

from common_param_to import STAGE_T_DEFAULT_OUT
from t01_load_angle_transfer import run_t01
from t02_load_magnitude_stress import run_t02
from t03_bend_torsion_ratio import run_t03
from t04_load_position_shift import run_t04
from t05_support_bc_change import run_t05
from t06_ge_bracket_2d_load_bc import run_t06

from wht_hto.visualization.benchmark_dashboard import configure_matplotlib_korean
from wht_hto.visualization.solid_voxel_plot import register_pasteljet_colormap

REGISTRY: list[tuple[str, str, Callable[..., dict[str, Any]]]] = [
    ("T01", "load_angle_transfer", run_t01),
    ("T02", "load_magnitude_stress", run_t02),
    ("T03", "bend_torsion_ratio", run_t03),
    ("T04", "load_position_shift", run_t04),
    ("T05", "support_bc_change", run_t05),
    ("T06", "ge_bracket_2d_load_bc", run_t06),
]


def _render_scorecard_png(png_path: Path, results: list[dict[str, Any]]) -> Path:
    register_pasteljet_colormap()
    configure_matplotlib_korean(9)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    ids = [r["bench_id"] for r in results]
    x = np.arange(len(ids))
    w = 0.34
    id_iou_zs = [
        float(np.mean([q["methods"]["zero_shot"]["iou_vs_fem_pct"] for q in r["queries"] if q["regime"] == "ID"]))
        for r in results
    ]
    id_iou_wm = [
        float(np.mean([q["methods"]["warm_rb_to"]["iou_vs_fem_pct"] for q in r["queries"] if q["regime"] == "ID"]))
        for r in results
    ]
    id_err_zs = [
        float(np.mean([q["methods"]["zero_shot"]["c_kratos_rel_err_pct"] for q in r["queries"] if q["regime"] == "ID"]))
        for r in results
    ]
    id_err_wm = [
        float(np.mean([q["methods"]["warm_rb_to"]["c_kratos_rel_err_pct"] for q in r["queries"] if q["regime"] == "ID"]))
        for r in results
    ]
    id_sp_wm = [
        float(np.mean([q["methods"]["warm_rb_to"]["speedup_vs_cold_fem"] for q in r["queries"] if q["regime"] == "ID"]))
        for r in results
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=130)
    try:
        axes[0].bar(x - w / 2, id_iou_zs, width=w, color="#F59E0B", label="Zero-Shot INN-TD (0회)")
        axes[0].bar(x + w / 2, id_iou_wm, width=w, color="#2563EB", label="Warm+RB-TO (보정)")
        axes[0].axhline(85.0, color="#16A34A", linestyle="--", lw=1.0, label="Go 기준 (85%)")
        axes[0].set_xticks(x, ids)
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel("ID 평균 IoU vs Cold fem_3d (%)")
        axes[0].set_title("① 위상 일치도 (ID 평균)")
        axes[0].grid(True, axis="y", alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].bar(x - w / 2, id_err_zs, width=w, color="#F59E0B", label="Zero-Shot INN-TD")
        axes[1].bar(x + w / 2, id_err_wm, width=w, color="#2563EB", label="Warm+RB-TO")
        axes[1].set_xticks(x, ids)
        axes[1].set_ylabel("ID 평균 C_Kratos 상대오차 (%)")
        axes[1].set_title("② Kratos 강성 오차 (ID 평균)")
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].legend(fontsize=8)

        axes[2].bar(x, id_sp_wm, width=0.52, color="#0F766E", label="Warm+RB-TO 가속비")
        axes[2].axhline(1.5, color="#16A34A", linestyle="--", lw=1.0, label="Go 기준 (1.5×)")
        axes[2].set_xticks(x, ids)
        axes[2].set_ylabel("Cold fem_3d 대비 온라인 가속비 (×)")
        axes[2].set_title("③ 온라인 재최적화 가속비 (ID 평균)")
        axes[2].grid(True, axis="y", alpha=0.3)
        axes[2].legend(fontsize=8)

        ver_label = "Kratos 10.4.4" if all(r.get("kratos_verified", False) for r in results) else "Python 3D FEM"
        fig.suptitle(
            f"Stage T [T01~T06] 하중·고정부 변화 파라메트릭 TO 전이 통합 스코어카드 ({ver_label})",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(png_path, dpi=130)
        return png_path
    finally:
        plt.close(fig)


def _write_scorecard_md(md_path: Path, sc: dict[str, Any]) -> Path:
    ver_label = "Kratos 10.4.4" if all(r.get("kratos_verified", False) for r in sc["benchmarks"]) else "Python 3D FEM"
    lines = [
        "# Stage T [`T01~T06`] 하중·고정부 변화 파라메트릭 TO 전이 통합 스코어카드",
        "",
        f"> **총 실행 시간**: `{sc['total_elapsed_s']:.1f}s` | **비교**: `Cold fem_3d` vs `Zero-Shot INN-TD` vs `Warm+RB-TO` vs `Cold RB-TO` | **검증**: `{ver_label}`",
        f"> **Dual Gate 집계**: Zero-Shot (`Go {sc['zs_counts']['Go']} · Cond {sc['zs_counts']['Conditional-Go']} · No-Go {sc['zs_counts']['No-Go']}`) | Warm+RB-TO (`Go {sc['wm_counts']['Go']} · Cond {sc['wm_counts']['Conditional-Go']} · No-Go {sc['wm_counts']['No-Go']}`)",
        "",
        "![Stage T 통합 스코어카드](stage_t_scorecard.png)",
        "",
        "| ID | 변화 축 | 격자 | ZS Gate | Warm Gate | ID 평균 ZS (IoU / Err) | ID 평균 Warm (IoU / Err / 가속비) | N_be |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sc["benchmarks"]:
        id_q = [q for q in r["queries"] if q["regime"] == "ID"]
        zs_iou = float(np.mean([q["methods"]["zero_shot"]["iou_vs_fem_pct"] for q in id_q]))
        zs_err = float(np.mean([q["methods"]["zero_shot"]["c_kratos_rel_err_pct"] for q in id_q]))
        wm_iou = float(np.mean([q["methods"]["warm_rb_to"]["iou_vs_fem_pct"] for q in id_q]))
        wm_err = float(np.mean([q["methods"]["warm_rb_to"]["c_kratos_rel_err_pct"] for q in id_q]))
        wm_sp = float(np.mean([q["methods"]["warm_rb_to"]["speedup_vs_cold_fem"] for q in id_q]))
        lines.append(
            f"| **{r['bench_id']}** | {r['axis_label']} | `{r['mesh']}` "
            f"| `{r['zero_shot_gate']}` | **`{r['warm_rb_gate']}`** "
            f"| {zs_iou:.1f}% / {zs_err:.1f}% "
            f"| **{wm_iou:.1f}% / {wm_err:.2f}% / {wm_sp:.1f}×** "
            f"| {r['avg_n_be_warm'] if r['avg_n_be_warm'] > 0 else 'N/A'} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_suite(
    output_dir: Path = STAGE_T_DEFAULT_OUT,
    *,
    only: set[str] | None = None,
    use_kratos: bool = True,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    for bid, slug, fn in REGISTRY:
        if only and bid not in only:
            existing_json = output_dir / f"{bid.lower()}_{slug}_summary.json"
            if existing_json.exists():
                results.append(json.loads(existing_json.read_text(encoding="utf-8")))
            continue
        results.append(fn(output_dir=output_dir, use_kratos=use_kratos))

    zs_counts = {"Go": 0, "Conditional-Go": 0, "No-Go": 0}
    wm_counts = {"Go": 0, "Conditional-Go": 0, "No-Go": 0}
    for r in results:
        zs_counts[r["zero_shot_gate"]] += 1
        wm_counts[r["warm_rb_gate"]] += 1

    sc = {
        "suite": "Stage T Parametric Load/BC TO Transfer (T01~T06)",
        "total_elapsed_s": round(float(time.perf_counter() - t_all), 1),
        "n_benchmarks": len(results),
        "zs_counts": zs_counts,
        "wm_counts": wm_counts,
        "benchmarks": results,
    }
    (output_dir / "stage_t_scorecard.json").write_text(
        json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _render_scorecard_png(output_dir / "stage_t_scorecard.png", results)
    _write_scorecard_md(output_dir / "stage_t_scorecard.md", sc)
    return sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage T parametric TO transfer suite (T01~T06).")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--no-kratos", action="store_true")
    args = parser.parse_args()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()} if args.only else None
    sc = run_suite(only=only, use_kratos=not args.no_kratos)
    print(f"DONE Stage T ({sc['n_benchmarks']} benchmarks) in {sc['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
