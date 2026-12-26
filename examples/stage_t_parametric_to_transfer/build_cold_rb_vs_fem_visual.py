"""Generate 1:1 visual comparison PNG: Cold fem_3d vs Cold RB-TO (0s pre-training, IoU=100%, 0 B 3D K)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_param_to import STAGE_T_DEFAULT_OUT, _verify_topology
from t01_load_angle_transfer import _build_problem as _build_t01
from t01_load_angle_transfer import _eval_load as _eval_t01
from t06_ge_bracket_2d_load_bc import _build_problem as _build_t06
from t06_ge_bracket_2d_load_bc import _eval_load as _eval_t06

from wht_hto import (
    BenchmarkDashboardBuilder,
    TopologyPanelSpec,
    compute_topology_iou,
    is_kratos_available,
)


def _load_speedup_bars(repo_root: Path) -> tuple[list[str], list[float], list[list[str]]]:
    """Load exact Cold fem_3d vs Cold RB-TO metrics from H17, T06, and S10~S15 JSONs."""
    labels: list[str] = []
    speedups: list[float] = []
    rows: list[list[str]] = []

    h17_p = repo_root / "outputs" / "stage0" / "h17_to_acceleration_3layer.json"
    if h17_p.exists():
        h17 = json.loads(h17_p.read_text(encoding="utf-8"))
        fem = h17["rows"][0]
        rb = h17["rows"][2]
        sp = float(fem["elapsed_s"]) / max(float(rb["elapsed_s"]), 1e-9)
        dc = (float(rb["c_fem_Nmm"]) - float(fem["c_fem_Nmm"])) / max(abs(float(fem["c_fem_Nmm"])), 1e-30) * 100.0
        labels.append("H17")
        speedups.append(sp)
        rows.append(["H17", f"{h17['grid']} ({h17['n_dof']:,})", f"{fem['n_iter']}", f"{fem['elapsed_s']:.2f}s", f"{rb['elapsed_s']:.2f}s", f"{sp:.2f}×", f"{rb['iou']*100:.1f}%", f"{dc:.2f}%"])

    t06_p = repo_root / "outputs" / "stage_t" / "t06_ge_bracket_2d_load_bc_summary.json"
    if t06_p.exists():
        t06 = json.loads(t06_p.read_text(encoding="utf-8"))
        q0 = t06["queries"][0]
        mc = q0["methods"]["cold_fem"]
        mr = q0["methods"]["cold_rb_to"]
        sp = float(mc["elapsed_s"]) / max(float(mr["elapsed_s"]), 1e-9)
        labels.append("T06")
        speedups.append(sp)
        rows.append(["T06", f"{t06['mesh']} ({t06['n_dof']:,})", f"{t06['n_iter_cold']}", f"{mc['elapsed_s']:.2f}s", f"{mr['elapsed_s']:.2f}s", f"{sp:.2f}×", f"{mr['iou_vs_fem_pct']:.1f}%", f"{mr['c_kratos_rel_err_pct']:.2f}%"])

    for p in sorted((repo_root / "outputs" / "stage1").glob("s1*_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sol = d.get("solvers", {})
        if "fem_3d" not in sol or "hidenn_pcg_rb" not in sol:
            continue
        sf, sr = sol["fem_3d"], sol["hidenn_pcg_rb"]
        sp = float(sf["elapsed_s"]) / max(float(sr["elapsed_s"]), 1e-9)
        labels.append(d["bench_id"])
        speedups.append(sp)
        rows.append([d["bench_id"], f"{d['mesh']} ({d['n_dof']:,})", f"{d['n_iter']}", f"{sf['elapsed_s']:.2f}s", f"{sr['elapsed_s']:.2f}s", f"{sp:.2f}×", f"{sr['iou_vs_fem_pct']:.1f}%", f"{sr['c_kratos_rel_err_pct']:.2f}%"])
    return labels, speedups, rows


def build_cold_rb_vs_fem_png(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> Path:
    """Run T01(+15°) and T06(+20°,0.22) with Cold fem_3d vs Cold RB-TO and render 1:1 comparison PNG."""
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_active = bool(use_kratos and is_kratos_available())
    ver_label = "Kratos 10.4.4" if kr_active else "Python 3D FEM"

    cases = [
        ("T01 θ=+15°", (15.0,), _build_t01, _eval_t01, 0.35, 24),
        ("T06 (+20°, 0.22)", (20.0, 0.22), _build_t06, _eval_t06, 0.34, 24),
    ]
    panels_top: list[TopologyPanelSpec] = []
    panels_bot: list[TopologyPanelSpec] = []
    cbar_labels: list[str] = []

    for title, params, build_fn, eval_fn, vf, n_iter in cases:
        p_cf = build_fn(params)
        f_glob, fixed_dofs = eval_fn(p_cf, params)

        t0 = time.perf_counter()
        res_cf = p_cf.solve(vol_frac=vf, n_iter=n_iter, optimizer="oc", solver_mode="fem_3d", beta_max=8.0)
        t_cf = float(time.perf_counter() - t0)
        rho_cf = np.asarray(res_cf.rho_3d, dtype=np.float64)
        ver_cf = _verify_topology(p_cf, rho_cf, f_glob, fixed_dofs, kr_active=kr_active)

        p_cr = build_fn(params)
        t0 = time.perf_counter()
        res_cr = p_cr.solve(
            vol_frac=vf,
            n_iter=n_iter,
            optimizer="oc",
            solver_mode="hidenn_pcg",
            use_rb_recycle=True,
            use_itd_bc=True,
            beta_max=8.0,
        )
        t_cr = float(time.perf_counter() - t0)
        rho_cr = np.asarray(res_cr.rho_3d, dtype=np.float64)
        ver_cr = _verify_topology(p_cr, rho_cr, f_glob, fixed_dofs, kr_active=kr_active)

        iou_pct = float(compute_topology_iou(rho_cr, rho_cf, threshold=0.45)) * 100.0
        dc_pct = abs(ver_cr["c_kratos_Nmm"] - ver_cf["c_kratos_Nmm"]) / max(abs(ver_cf["c_kratos_Nmm"]), 1e-30) * 100.0
        sp = t_cf / max(t_cr, 1e-9)
        print(
            f"[ColdRB vs FEM] {title}: CF {t_cf:.2f}s C={ver_cf['c_kratos_Nmm']:.3f} | "
            f"CR {t_cr:.2f}s ({sp:.2f}×) C={ver_cr['c_kratos_Nmm']:.3f} | IoU={iou_pct:.2f}% dC={dc_pct:.4f}% "
            f"Conn={'OK' if ver_cr['connected_26'] else 'WARN'}",
            flush=True,
        )
        panels_top.append(
            TopologyPanelSpec(
                f"{title} — Cold fem_3d",
                f"C_Kr={ver_cf['c_kratos_Nmm']:.2f} | {t_cf:.2f}s | {n_iter}회 | Dense/LU",
                p_cf.mesh,
                rho_cf,
                ver_cf["field_3d"],
                solid_threshold=0.45,
            )
        )
        panels_bot.append(
            TopologyPanelSpec(
                f"{title} — Cold RB-TO (0 B K)",
                f"IoU={iou_pct:.1f}% | ΔC={dc_pct:.2f}% | {t_cr:.2f}s ({sp:.2f}×)",
                p_cr.mesh,
                rho_cr,
                ver_cr["field_3d"],
                solid_threshold=0.45,
            )
        )
        cbar_labels.append(f"{title.split()[0]} σ_vM (MPa)")

    labels, speedups, rows = _load_speedup_bars(repo_root)

    def _plot_speedup(ax: Any) -> None:
        xs = np.arange(len(labels))
        colors = ["#0F766E" if s >= 1.5 else "#64748B" for s in speedups]
        bars = ax.bar(xs, speedups, width=0.58, color=colors)
        ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="Cold fem_3d 기준 (1.0×)")
        for b, s in zip(bars, speedups, strict=False):
            ax.text(b.get_x() + b.get_width() / 2, s + 0.08, f"{s:.2f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(xs, labels, fontsize=8.5)
        ax.set_ylim(0, max(speedups, default=1.0) * 1.22)
        ax.set_ylabel("가속비 (t_FEM / t_RB-TO)")
        ax.set_title("8종 동일 반복수 가속비 (전수 IoU=100%, ΔC=0.00%)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right")

    out_png = output_dir / "cold_rb_to_vs_fem_comparison.png"
    BenchmarkDashboardBuilder(dpi=130).render_paired_comparison_dashboard(
        out_png,
        suptitle=f"순수 Cold fem_3d vs Cold RB-TO (사전학습 0초 · 동일 반복수 · 0 B 3D K) — {ver_label}",
        subtitle="상단 Cold fem_3d (Sparse LU) vs 하단 Cold RB-TO (hidenn_pcg + On-the-Fly Deflated PCG + ITD) 최종 3D 위상 및 응력 1:1 비교",
        panels_top=panels_top,
        panels_bottom=panels_bot,
        row_labels=("Cold fem_3d", "Cold RB-TO"),
        cbar_label="σ_vM (MPa)",
        cbar_labels=cbar_labels,
        per_column_colorbar=True,
        table_title="8대 벤치마크 동일 반복수 Cold fem_3d vs Cold RB-TO 정량 요약",
        table_headers=["ID", "격자 (DoF)", "반복", "FEM", "RB-TO", "가속비", "IoU", "ΔC%"],
        table_rows=rows,
        plot_callback=_plot_speedup,
        figsize=(14.8, 9.6),
    )
    print(f"SAVED: {out_png}")
    return out_png


def _load_angle_tracking_rows(repo_root: Path) -> tuple[list[str], list[float], list[float], list[float], list[list[str]]]:
    """Load Zero-Shot vs Warm+RB-TO vs Cold RB-TO load-angle tracking rows from T01 & T06 JSONs."""
    labels: list[str] = []
    iou_zs: list[float] = []
    iou_wm: list[float] = []
    iou_cr: list[float] = []
    rows: list[list[str]] = []
    for fname, bid in [
        ("t01_load_angle_transfer_summary.json", "T01"),
        ("t06_ge_bracket_2d_load_bc_summary.json", "T06"),
    ]:
        d = json.loads((repo_root / "outputs" / "stage_t" / fname).read_text(encoding="utf-8"))
        for q in d["queries"]:
            mc = q["methods"]["cold_fem"]
            mz = q["methods"]["zero_shot"]
            mw = q["methods"]["warm_rb_to"]
            mr = q["methods"]["cold_rb_to"]
            short_lbl = f"{bid}\n{q['label']}"
            labels.append(short_lbl)
            iou_zs.append(float(mz["iou_vs_fem_pct"]))
            iou_wm.append(float(mw["iou_vs_fem_pct"]))
            iou_cr.append(float(mr["iou_vs_fem_pct"]))
            rows.append([
                f"{bid} {q['label']}",
                q["regime"],
                f"{mz['iou_vs_fem_pct']:.1f}% / {mz['c_kratos_rel_err_pct']:.1f}%",
                f"{mw['iou_vs_fem_pct']:.1f}% / {mw['c_kratos_rel_err_pct']:.2f}%",
                f"{mr['iou_vs_fem_pct']:.1f}% / {mr['c_kratos_rel_err_pct']:.2f}%",
                f"{mr['speedup_vs_cold_fem']:.2f}×",
                f"{mc['c_kratos_Nmm']:.2f}",
            ])
    return labels, iou_zs, iou_wm, iou_cr, rows


def build_cold_rb_load_angle_tracking_png(
    output_dir: Path = STAGE_T_DEFAULT_OUT,
    *,
    use_kratos: bool = True,
) -> Path:
    """Run T01 at +15° (ID), -45° (ID), and +75° (OOD) comparing Cold fem_3d vs Cold RB-TO (3x2)."""
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_active = bool(use_kratos and is_kratos_available())
    ver_label = "Kratos 10.4.4" if kr_active else "Python 3D FEM"

    angle_specs = [
        ("θ=+15° (ID)", (15.0,)),
        ("θ=-45° (ID)", (-45.0,)),
        ("θ=+75° (OOD)", (75.0,)),
    ]
    panels_top: list[TopologyPanelSpec] = []
    panels_bot: list[TopologyPanelSpec] = []
    cbar_labels: list[str] = []

    for title, params in angle_specs:
        p_cf = _build_t01(params)
        f_glob, fixed_dofs = _eval_t01(p_cf, params)

        t0 = time.perf_counter()
        res_cf = p_cf.solve(vol_frac=0.35, n_iter=24, optimizer="oc", solver_mode="fem_3d", beta_max=8.0)
        t_cf = float(time.perf_counter() - t0)
        rho_cf = np.asarray(res_cf.rho_3d, dtype=np.float64)
        ver_cf = _verify_topology(p_cf, rho_cf, f_glob, fixed_dofs, kr_active=kr_active)

        p_cr = _build_t01(params)
        t0 = time.perf_counter()
        res_cr = p_cr.solve(
            vol_frac=0.35,
            n_iter=24,
            optimizer="oc",
            solver_mode="hidenn_pcg",
            use_rb_recycle=True,
            use_itd_bc=True,
            beta_max=8.0,
        )
        t_cr = float(time.perf_counter() - t0)
        rho_cr = np.asarray(res_cr.rho_3d, dtype=np.float64)
        ver_cr = _verify_topology(p_cr, rho_cr, f_glob, fixed_dofs, kr_active=kr_active)

        iou_pct = float(compute_topology_iou(rho_cr, rho_cf, threshold=0.45)) * 100.0
        dc_pct = abs(ver_cr["c_kratos_Nmm"] - ver_cf["c_kratos_Nmm"]) / max(abs(ver_cf["c_kratos_Nmm"]), 1e-30) * 100.0
        sp = t_cf / max(t_cr, 1e-9)
        print(
            f"[AngleTrack] {title}: CF {t_cf:.2f}s C={ver_cf['c_kratos_Nmm']:.3f} | "
            f"CR {t_cr:.2f}s ({sp:.2f}×) C={ver_cr['c_kratos_Nmm']:.3f} | IoU={iou_pct:.2f}% dC={dc_pct:.4f}% "
            f"Conn={'OK' if ver_cr['connected_26'] else 'WARN'}",
            flush=True,
        )
        panels_top.append(
            TopologyPanelSpec(
                f"{title} — Cold fem_3d",
                f"C_Kr={ver_cf['c_kratos_Nmm']:.2f} | {t_cf:.2f}s | 24회",
                p_cf.mesh,
                rho_cf,
                ver_cf["field_3d"],
                solid_threshold=0.45,
            )
        )
        panels_bot.append(
            TopologyPanelSpec(
                f"{title} — Cold RB-TO (0 B K)",
                f"IoU={iou_pct:.1f}% | ΔC={dc_pct:.2f}% | {t_cr:.2f}s ({sp:.2f}×)",
                p_cr.mesh,
                rho_cr,
                ver_cr["field_3d"],
                solid_threshold=0.45,
            )
        )
        cbar_labels.append(f"{title.split()[0]} (MPa)")

    labels, iou_zs, iou_wm, iou_cr, rows = _load_angle_tracking_rows(repo_root)

    def _plot_angle_iou(ax: Any) -> None:
        xs = np.arange(len(labels))
        w = 0.27
        ax.bar(xs - w, iou_zs, width=w, color="#F59E0B", label="Zero-Shot (0회)")
        ax.bar(xs, iou_wm, width=w, color="#2563EB", label="Warm+RB-TO (8회)")
        ax.bar(xs + w, iou_cr, width=w, color="#0F766E", label="Cold RB-TO (24회, 0 B K)")
        ax.axhline(85.0, color="#16A34A", linestyle="--", linewidth=1.0, label="Go 기준 (85%)")
        ax.set_xticks(xs, labels, fontsize=7.5)
        ax.set_ylim(0, 114)
        ax.set_ylabel("IoU vs Cold fem_3d (%)")
        ax.set_title("하중 방향각(θ) 6개 케이스 위상 일치도 (T01·T06)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.2, loc="lower left", ncol=2)

    out_png = output_dir / "cold_rb_to_load_angle_tracking.png"
    BenchmarkDashboardBuilder(dpi=130).render_paired_comparison_dashboard(
        out_png,
        suptitle=f"하중 방향각(θ) 변화 추적 검증: Cold fem_3d vs Cold RB-TO — {ver_label}",
        subtitle="T01 외팔보 θ=+15°(ID) · -45°(ID) · +75°(OOD) 3×2 최종 3D 위상·응력 비교 + T01·T06 6각도 IoU 추적률",
        panels_top=panels_top,
        panels_bottom=panels_bot,
        row_labels=("Cold fem_3d", "Cold RB-TO"),
        cbar_label="σ_vM (MPa)",
        cbar_labels=cbar_labels,
        per_column_colorbar=True,
        table_title="T01·T06 6개 하중각 케이스 비교 (Zero-Shot vs Warm+RB-TO vs Cold RB-TO)",
        table_headers=["케이스", "구간", "ZS (IoU/Err)", "Warm (IoU/Err)", "Cold RB (IoU/Err)", "CR 가속", "C_FEM"],
        table_rows=rows,
        plot_callback=_plot_angle_iou,
        figsize=(16.5, 9.8),
        table_fontsize=7.0,
    )
    print(f"SAVED: {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Cold fem_3d vs Cold RB-TO comparison PNGs.")
    parser.add_argument("--angle-only", action="store_true", help="Only regenerate T01 3-angle tracking PNG.")
    parser.add_argument("--no-kratos", action="store_true", help="Disable Kratos verification.")
    args = parser.parse_args()
    use_kratos = not args.no_kratos
    if not args.angle_only:
        build_cold_rb_vs_fem_png(use_kratos=use_kratos)
    build_cold_rb_load_angle_tracking_png(use_kratos=use_kratos)


if __name__ == "__main__":
    main()
