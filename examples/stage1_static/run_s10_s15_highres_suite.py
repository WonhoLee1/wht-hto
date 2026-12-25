"""Master runner & integrated scorecard for high-resolution 3-way TO suite (S10~S15)."""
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

from common_to_highres import STAGE1_DEFAULT_OUT
from s10_3d_table_canopy import run_s10
from s11_3d_ge_jet_bracket import run_s11
from s12_3d_void_torsion_frame import run_s12
from s13_3d_cframe_press import run_s13
from s14_3d_bellcrank_rocker import run_s14
from s15_3d_portal_gantry import run_s15

from wht_hto.visualization.benchmark_dashboard import configure_matplotlib_korean
from wht_hto.visualization.solid_voxel_plot import register_pasteljet_colormap

REGISTRY: list[tuple[str, Callable[..., dict[str, Any]]]] = [
    ("S10", run_s10),
    ("S11", run_s11),
    ("S12", run_s12),
    ("S13", run_s13),
    ("S14", run_s14),
    ("S15", run_s15),
]


def _render_scorecard_png(png_path: Path, results: list[dict[str, Any]]) -> Path:
    register_pasteljet_colormap()
    configure_matplotlib_korean(9)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    ids = [r["bench_id"] for r in results]
    x = np.arange(len(ids))
    w = 0.28
    iou_td = [r["solvers"]["hidenn_td_inn"]["iou_vs_fem_pct"] for r in results]
    iou_pcg = [r["solvers"]["hidenn_pcg_rb"]["iou_vs_fem_pct"] for r in results]
    err_td = [r["solvers"]["hidenn_td_inn"]["c_kratos_rel_err_pct"] for r in results]
    err_pcg = [r["solvers"]["hidenn_pcg_rb"]["c_kratos_rel_err_pct"] for r in results]
    t_fem = [r["solvers"]["fem_3d"]["elapsed_s"] for r in results]
    t_td = [r["solvers"]["hidenn_td_inn"]["elapsed_s"] for r in results]
    t_pcg = [r["solvers"]["hidenn_pcg_rb"]["elapsed_s"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=130)
    axes[0].bar(x - w / 2, iou_td, width=w, color="#0F766E", label="hidenn_td (INN=ON)")
    axes[0].bar(x + w / 2, iou_pcg, width=w, color="#2563EB", label="hidenn_pcg (RB-TO)")
    axes[0].set_xticks(x, ids)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("IoU vs fem_3d (%)")
    axes[0].set_title("① 위상 일치도 (IoU)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, err_td, width=w, color="#0F766E", label="hidenn_td (INN=ON)")
    axes[1].bar(x + w / 2, err_pcg, width=w, color="#2563EB", label="hidenn_pcg (RB-TO)")
    axes[1].set_xticks(x, ids)
    axes[1].set_ylabel("C_Kratos 상대오차 (%)")
    axes[1].set_title("② Kratos 강성 오차")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].bar(x - w, t_fem, width=w, color="#1E3A8A", label="fem_3d")
    axes[2].bar(x, t_td, width=w, color="#0F766E", label="hidenn_td (INN=ON)")
    axes[2].bar(x + w, t_pcg, width=w, color="#2563EB", label="hidenn_pcg (RB-TO)")
    axes[2].set_xticks(x, ids)
    axes[2].set_ylabel("소요 시간 (s, CPU)")
    axes[2].set_title("③ 3-Way 소요 시간 비교")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(f"Stage 1 [S10~S15] 고해상도 3-Way 위상최적화 통합 스코어카드 ({'Kratos 10.4.4' if all(r.get('kratos_verified', False) for r in results) else 'Python 3D FEM'})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    return png_path


def _write_scorecard_md(md_path: Path, sc: dict[str, Any]) -> Path:
    ver_label = "Kratos 10.4.4" if all(r.get("kratos_verified", False) for r in sc["benchmarks"]) else "Python 3D FEM"
    lines = [
        "# Stage 1 [`S10~S15`] 고해상도 3-Way 위상최적화 통합 스코어카드",
        "",
        f"> **총 실행 시간**: `{sc['total_elapsed_s']:.1f}s` | **비교**: `fem_3d` vs `hidenn_td (INN=ON)` vs `hidenn_pcg (Deflated RB-TO + ITD)` | **검증**: `{ver_label}`",
        "",
        "![S10-S15 통합 스코어카드](s10_s15_highres_scorecard.png)",
        "",
        "| ID | 프리셋 | 격자 (요소수) | fem_3d C_Kr / Time | TD(INN=ON) C_Kr (오차) / IoU / Time | PCG(RB-TO) C_Kr (오차) / IoU / Time | 연결성 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sc["benchmarks"]:
        sf, st, sp = r["solvers"]["fem_3d"], r["solvers"]["hidenn_td_inn"], r["solvers"]["hidenn_pcg_rb"]
        conn_s = f"{'OK' if sf['connected_26'] else 'W'}/{'OK' if st['connected_26'] else 'W'}/{'OK' if sp['connected_26'] else 'W'}"
        lines.append(
            f"| **{r['bench_id']}** | `{r['model_id']}` | `{r['mesh']}` ({r['n_elems']:,}) "
            f"| {sf['c_kratos_Nmm']:.1f} / {sf['elapsed_s']:.1f}s "
            f"| {st['c_kratos_Nmm']:.1f} ({st['c_kratos_rel_err_pct']:.2f}%) / {st['iou_vs_fem_pct']:.1f}% / {st['elapsed_s']:.1f}s "
            f"| {sp['c_kratos_Nmm']:.1f} ({sp['c_kratos_rel_err_pct']:.2f}%) / {sp['iou_vs_fem_pct']:.1f}% / {sp['elapsed_s']:.1f}s "
            f"| {conn_s} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_suite(
    output_dir: Path = STAGE1_DEFAULT_OUT,
    *,
    only: set[str] | None = None,
    n_iter: int = 28,
    use_kratos: bool = True,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    slug_map = {
        "S10": "table_canopy",
        "S11": "ge_jet_bracket",
        "S12": "void_torsion_frame",
        "S13": "cframe_press",
        "S14": "bellcrank_rocker",
        "S15": "portal_gantry",
    }
    for bid, fn in REGISTRY:
        if only and bid not in only:
            existing_json = output_dir / f"{bid.lower()}_{slug_map[bid]}_summary.json"
            if existing_json.exists():
                results.append(json.loads(existing_json.read_text(encoding="utf-8")))
            continue
        results.append(fn(output_dir=output_dir, use_kratos=use_kratos, n_iter=n_iter))
    total_s = sum(sum(s["elapsed_s"] for s in r["solvers"].values()) for r in results) if only else (time.perf_counter() - t_all)
    sc = {
        "suite": "Stage 1 High-Res 3-Way TO (S10~S15)",
        "total_elapsed_s": round(float(total_s), 1),
        "n_benchmarks": len(results),
        "benchmarks": results,
    }
    (output_dir / "s10_s15_highres_scorecard.json").write_text(
        json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _render_scorecard_png(output_dir / "s10_s15_highres_scorecard.png", results)
    _write_scorecard_md(output_dir / "s10_s15_highres_scorecard.md", sc)
    return sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S10~S15 high-res 3-way TO suite.")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--n-iter", type=int, default=28)
    parser.add_argument("--no-kratos", action="store_true")
    args = parser.parse_args()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()} if args.only else None
    sc = run_suite(only=only, n_iter=args.n_iter, use_kratos=not args.no_kratos)
    print(f"DONE S10~S15 ({sc['n_benchmarks']} benchmarks) in {sc['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
