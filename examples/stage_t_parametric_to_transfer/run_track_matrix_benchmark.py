"""Unified 13-Track x 4-Query TO Comparison Benchmark (T01 ID/OOD, T06 ID/OOD, Kratos 10.4.4)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_param_to import STAGE_T_DEFAULT_OUT, _verify_topology
from t01_load_angle_transfer import _build_problem as _build_t01
from t01_load_angle_transfer import _eval_load as _eval_t01
from t06_ge_bracket_2d_load_bc import _build_problem as _build_t06
from t06_ge_bracket_2d_load_bc import _eval_load as _eval_t06

from wht_hto import (
    ParametricTOSurrogate,
    compute_topology_iou,
    is_kratos_available,
)
from wht_hto.visualization.benchmark_dashboard import configure_matplotlib_korean
from wht_hto.visualization.solid_voxel_plot import register_pasteljet_colormap, render_voxel_blocks_3d

TRACK_SPECS: list[dict[str, Any]] = [
    {"key": "track_fem", "name": "Track FEM", "short": "FEM", "kind": "cold", "solver_mode": "fem_3d", "inn": False, "pgd_preset": None, "rb": False, "itd": False, "n_iter": 24, "origin": "기준 정답선 (Sparse LU)"},
    {"key": "track_a_td_off", "name": "Track A (TD-Base)", "short": "TD\nBase", "kind": "cold", "solver_mode": "hidenn_td", "inn": False, "pgd_preset": "base", "rb": False, "itd": False, "n_iter": 24, "origin": "원 논문 Li et al. (2023)"},
    {"key": "track_a_td_bal", "name": "Track A (TD-Balanced)", "short": "TD\nBal", "kind": "cold", "solver_mode": "hidenn_td", "inn": True, "pgd_preset": "balanced", "rb": False, "itd": False, "n_iter": 24, "origin": "PGD 3단 프리셋 (M<=16, 1×Top-3)"},
    {"key": "track_a_td_on", "name": "Track A (TD-Refined)", "short": "TD\nRef", "kind": "cold", "solver_mode": "hidenn_td", "inn": True, "pgd_preset": "refined", "rb": False, "itd": False, "n_iter": 24, "origin": "PGD 최고 정밀 (M<=24, 2×Top-6)"},
    {"key": "track_a_td_bal_itd", "name": "Track A (TD-Bal)+ITD", "short": "TD-Bal\n+ITD", "kind": "cold", "solver_mode": "hidenn_td", "inn": True, "pgd_preset": "balanced", "rb": False, "itd": True, "n_iter": 24, "origin": "정확 비조립 +ITD PGD (M≤16, 1×Top-3)"},
    {"key": "track_a_td_high_itd", "name": "Track A (TD-High48)+ITD", "short": "TD-48\n+ITD", "kind": "cold", "solver_mode": "hidenn_td", "inn": True, "pgd_preset": None, "pgd_n_modes": 48, "pgd_n_als": 3, "pgd_tol": 1e-4, "pgd_refined": True, "rb": False, "itd": True, "n_iter": 24, "origin": "고모드 정확 +ITD PGD (M≤48, 2×Top-6)"},
    {"key": "track_a_pcg", "name": "Track A (PCG)", "short": "A-PCG", "kind": "cold", "solver_mode": "hidenn_pcg", "inn": False, "pgd_preset": None, "rb": False, "itd": False, "n_iter": 24, "origin": "1D 비조립 + Jacobi PCG"},
    {"key": "track_a_pcg_itd", "name": "Track A (PCG)+ITD", "short": "A-PCG\n+ITD", "kind": "cold", "solver_mode": "hidenn_pcg", "inn": False, "pgd_preset": None, "rb": False, "itd": True, "n_iter": 24, "origin": "Zhang et al. (2026) +ITD"},
    {"key": "track_a_de", "name": "Track A+PC+RB", "short": "A+PC\n+RB", "kind": "cold", "solver_mode": "hidenn_pcg", "inn": False, "pgd_preset": None, "rb": True, "itd": False, "n_iter": 24, "origin": "직교 최속 (+PC+RB, 구 A+D+E)"},
    {"key": "track_a_de_itd", "name": "Track A+PC+RB+ITD", "short": "A+PC\n+RB+ITD", "kind": "cold", "solver_mode": "hidenn_pcg", "inn": False, "pgd_preset": None, "rb": True, "itd": True, "n_iter": 24, "origin": "범용 1순위 (구 A+D+E+ITD)"},
    {"key": "track_b_zs", "name": "Track B (INN-TD)", "short": "B\nINN-TD", "kind": "zs", "solver_mode": "inn_td", "inn": True, "pgd_preset": None, "rb": False, "itd": False, "n_iter": 0, "origin": "원 논문 Park/Guo (2025)"},
    {"key": "track_b_ade", "name": "Track B+PC+RB", "short": "B+PC\n+RB", "kind": "warm", "solver_mode": "hidenn_pcg", "inn": True, "pgd_preset": None, "rb": True, "itd": False, "n_iter": 8, "origin": "Track B 시드 + A+PC+RB"},
    {"key": "track_b_ade_itd", "name": "Track B+PC+RB+ITD", "short": "B+PC+RB\n+ITD", "kind": "warm", "solver_mode": "hidenn_pcg", "inn": True, "pgd_preset": None, "rb": True, "itd": True, "n_iter": 8, "origin": "ID 반복 2순위 (구 B+A+D+E+ITD)"},
]

NOT_DIRECT_TO_TRACKS: list[dict[str, str]] = [
    {"name": "Track B+ITD", "scope": "FE/형상 변화(H04, H08)", "reason": "고정 배경 격자 POD + SDF 경계 강제(단독 TO에서는 BC 시드 보간 전용 — 본 표의 Track B+PC+RB+ITD로 결합 검증)"},
    {"name": "Track C", "scope": "FE 아핀 1D/2D (H07~09, H13~14, P01~P12)", "reason": "요소별 N_e차원 SIMP 밀도는 아핀 저차원 분리가 수학적으로 불가(스냅샷 0회 기구설계 전용)"},
    {"name": "Track C+ITD", "scope": "FE 아핀+곡면/홀 (H04, H08 s_x)", "reason": "아핀 형상/재료 4D/5D + SDF 경계 강제(자유 위상 SIMP TO에는 적용 불가)"},
]


def _fit_surrogate(
    grids: list[np.ndarray],
    build_fn: Any,
    vol_frac: float,
    n_iter_cold: int,
) -> tuple[ParametricTOSurrogate, float]:
    t0 = time.perf_counter()
    g_shape = tuple(int(g.size) for g in grids)
    p0 = build_fn(tuple(float(g[0]) for g in grids))
    snaps = np.zeros((*g_shape, p0.mesh.nx, p0.mesh.ny, p0.mesh.nz), dtype=np.float64)
    for midx in np.ndindex(*g_shape):
        pt = tuple(float(grids[a][midx[a]]) for a in range(len(grids)))
        res = build_fn(pt).solve(
            vol_frac=vol_frac,
            n_iter=n_iter_cold,
            optimizer="oc",
            solver_mode="hidenn_pcg",
            use_rb_recycle=True,
            use_itd_bc=True,
            beta_max=8.0,
        )
        snaps[midx] = np.asarray(res.rho_3d, dtype=np.float64)
    surr = ParametricTOSurrogate().fit(
        grids, snaps, void_mask=p0.void_mask, non_design_mask=p0.non_design_mask, interp_kind="chidenn_1d"
    )
    return surr, float(time.perf_counter() - t0)


def _render_matrix_png(
    out_png: Path,
    t06_id_panels: list[dict[str, Any]],
    all_queries: list[dict[str, Any]],
    ver_label: str,
) -> Path:
    register_pasteljet_colormap()
    configure_matplotlib_korean(9)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    vmax = max(float(np.max(p["field_3d"])) for p in t06_id_panels)
    vmax = max(vmax, 1e-6)
    fig = plt.figure(figsize=(16.5, 10.6), dpi=130)
    try:
        gs = gridspec.GridSpec(3, 3, height_ratios=[1.12, 1.12, 0.92], hspace=0.34, wspace=0.14)
        for idx, p in enumerate(t06_id_panels[:6]):
            r, c = divmod(idx, 3)
            ax = fig.add_subplot(gs[r, c], projection="3d")
            mesh = p["mesh"]
            render_voxel_blocks_3d(
                ax,
                p["rho_3d"] >= 0.45,
                p["field_3d"],
                mesh.xs,
                mesh.ys,
                mesh.zs,
                vmax,
                cmap_name="pasteljet",
            )
            ax.set_box_aspect((mesh.Lx, mesh.Ly, mesh.Lz))
            ax.set_xlabel("X", fontsize=7.5, labelpad=-2)
            ax.set_ylabel("Y", fontsize=7.5, labelpad=-2)
            ax.set_zlabel("Z", fontsize=7.5, labelpad=-2)
            ax.tick_params(labelsize=6.5)
            ax.set_title(f"{p['title']}\n{p['subtitle']}", fontsize=8.8, fontweight="bold", pad=2)

        cax = fig.add_axes([0.925, 0.40, 0.014, 0.46])
        sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax), cmap="pasteljet")
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"von Mises 응력 (MPa, {ver_label})", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)

        # Bottom row: left = IoU comparison on T06 ID & OOD, right = Speedup on T06 ID & OOD
        t06_id = next(q for q in all_queries if q["query_id"] == "T06_ID")
        t06_ood = next(q for q in all_queries if q["query_id"] == "T06_OOD")
        short_lbls = [sp["short"] for sp in TRACK_SPECS]
        xs = np.arange(len(TRACK_SPECS))
        w = 0.36

        ax_iou = fig.add_axes([0.055, 0.065, 0.41, 0.215])
        iou_id = [t06_id["tracks"][sp["key"]]["iou_vs_fem_pct"] for sp in TRACK_SPECS]
        iou_ood = [t06_ood["tracks"][sp["key"]]["iou_vs_fem_pct"] for sp in TRACK_SPECS]
        ax_iou.bar(xs - w / 2, iou_id, width=w, color="#0F766E", label="T06 ID (+20°, 0.22)")
        ax_iou.bar(xs + w / 2, iou_ood, width=w, color="#F59E0B", label="T06 OOD (+60°, 0.40)")
        ax_iou.axhline(85.0, color="#16A34A", linestyle="--", lw=0.9, label="85% 기준")
        ax_iou.set_xticks(xs, short_lbls, fontsize=6.1)
        ax_iou.set_ylim(0, 114)
        ax_iou.set_ylabel("IoU vs Track FEM (%)")
        ax_iou.set_title(f"① {len(TRACK_SPECS)}-Track 위상 일치도 (T06 ID vs OOD)", fontsize=9.5, fontweight="bold")
        ax_iou.grid(True, axis="y", alpha=0.3)
        ax_iou.legend(fontsize=7.2, loc="lower left", ncol=3)

        ax_sp = fig.add_axes([0.52, 0.065, 0.39, 0.215])
        sp_id = [min(float(t06_id["tracks"][sp["key"]]["speedup_vs_fem"]), 6.0) for sp in TRACK_SPECS]
        sp_ood = [min(float(t06_ood["tracks"][sp["key"]]["speedup_vs_fem"]), 6.0) for sp in TRACK_SPECS]
        ax_sp.bar(xs - w / 2, sp_id, width=w, color="#2563EB", label="T06 ID (+20°, 0.22)")
        ax_sp.bar(xs + w / 2, sp_ood, width=w, color="#7C3AED", label="T06 OOD (+60°, 0.40)")
        ax_sp.axhline(1.0, color="#DC2626", linestyle="--", lw=0.9, label="FEM 기준 (1.0×)")
        for i, sp in enumerate(TRACK_SPECS):
            if sp["key"] == "track_b_zs":
                ax_sp.text(i, 5.75, ">6×\n(~2ms)", ha="center", va="top", fontsize=6.0, fontweight="bold", color="#1E3A8A")
        ax_sp.set_xticks(xs, short_lbls, fontsize=6.1)
        ax_sp.set_ylim(0, 6.2)
        ax_sp.set_ylabel("가속비 (t_FEM / t_Track, cap 6×)")
        ax_sp.set_title(f"② {len(TRACK_SPECS)}-Track 온라인 가속비 (T06 ID vs OOD)", fontsize=9.5, fontweight="bold")
        ax_sp.grid(True, axis="y", alpha=0.3)
        ax_sp.legend(fontsize=7.2, loc="upper left", ncol=3)

        fig.suptitle(
            f"통일 Track 체계 {len(TRACK_SPECS)}종 동일 조건 TO 비교 (T06 GE 브래킷 24×8×10, {ver_label})",
            fontsize=12.5,
            fontweight="bold",
            y=0.968,
        )
        fig.text(
            0.5,
            0.935,
            f"상·중단: T06 ID (+20°, 0.22) 핵심 6개 Track 최종 3D 위상·응력 비교 (동일 MPa 컬러바) | 하단: 전 {len(TRACK_SPECS)}-Track IoU · 가속비",
            ha="center",
            fontsize=9.0,
            color="#475569",
        )
        fig.subplots_adjust(left=0.03, right=0.905, top=0.89, bottom=0.34)
        fig.savefig(out_png, dpi=130)
        return out_png
    finally:
        plt.close(fig)


def _write_md(md_path: Path, data: dict[str, Any]) -> Path:
    lines = [
        f"# 통일 Track 체계 {len(TRACK_SPECS)}종 동일 조건 TO 비교 벤치마크 (`T01` · `T06` ID/OOD)",
        "",
        f"> **총 실행 시간**: `{data['total_elapsed_s']:.1f}s` | **검증**: `{data['verification_backend']}` | **원본**: `track_matrix_comparison_summary.json`",
        "",
        f"![{len(TRACK_SPECS)}-Track 비교 대시보드](track_matrix_comparison.png)",
        "",
    ]
    for q in data["queries"]:
        lines.extend([
            f"## {q['label']} (`{q['mesh']}`, `{q['n_dof']:,}` DoF, `vf={q['vol_frac']}`)",
            "",
            "| Track | 반복 | 시간 (가속비) | `C_Kratos` | `ΔC%` | `IoU` | `σ_vM P99` | `Mnd` | `3D K` | BC 누설 | PCG | Conn |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sp in TRACK_SPECS:
            m = q["tracks"][sp["key"]]
            t_str = f"{m['elapsed_ms']:.2f}ms" if m["elapsed_s"] < 0.1 else f"{m['elapsed_s']:.2f}s"
            k_str = f"{m['k_mem_mb']:.1f} MB" if m["k_mem_mb"] > 0 else "0 B"
            lines.append(
                f"| **`{sp['name']}`** | {m['n_iter']} | {t_str} ({m['speedup_vs_fem']:.2f}×) | {m['c_kratos_Nmm']:.3f} "
                f"| {m['dc_signed_pct']:+.2f}% | {m['iou_vs_fem_pct']:.1f}% | {m['vm_p99_mpa']:.3f} | {m['grayness_mnd_pct']:.1f}% "
                f"| {k_str} | {m['itd_bc_leakage']:.1e} | {m['total_pcg_iters']} | {'OK' if m['connected_26'] else 'W'} |"
            )
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_track_matrix(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> dict[str, Any]:
    t_all = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_active = bool(use_kratos and is_kratos_available())
    ver_label = "Kratos 10.4.4" if kr_active else "Python 3D FEM"

    print(f"=== Fitting T01 (5 pts) & T06 (9 pts) surrogates (kratos={kr_active}) ===", flush=True)
    surr_t01, off_t01 = _fit_surrogate([np.array([-60.0, -30.0, 0.0, 30.0, 60.0])], _build_t01, 0.35, 24)
    surr_t06, off_t06 = _fit_surrogate([np.array([-45.0, 0.0, 45.0]), np.array([0.15, 0.25, 0.35])], _build_t06, 0.34, 24)
    print(f"  Offline T01={off_t01:.2f}s, T06={off_t06:.2f}s", flush=True)

    query_defs = [
        {"query_id": "T01_ID", "label": "T01 θ=+15° (ID)", "bench_id": "T01", "regime": "ID", "params": (15.0,), "build": _build_t01, "eval": _eval_t01, "vf": 0.35, "surr": surr_t01, "off_s": off_t01},
        {"query_id": "T01_OOD", "label": "T01 θ=+75° (OOD)", "bench_id": "T01", "regime": "OOD", "params": (75.0,), "build": _build_t01, "eval": _eval_t01, "vf": 0.35, "surr": surr_t01, "off_s": off_t01},
        {"query_id": "T06_ID", "label": "T06 (+20°, 0.22) (ID)", "bench_id": "T06", "regime": "ID", "params": (20.0, 0.22), "build": _build_t06, "eval": _eval_t06, "vf": 0.34, "surr": surr_t06, "off_s": off_t06},
        {"query_id": "T06_OOD", "label": "T06 (+60°, 0.40) (OOD)", "bench_id": "T06", "regime": "OOD", "params": (60.0, 0.40), "build": _build_t06, "eval": _eval_t06, "vf": 0.34, "surr": surr_t06, "off_s": off_t06},
    ]

    png_keys = ["track_fem", "track_a_td_off", "track_a_td_on", "track_a_td_high_itd", "track_a_de_itd", "track_b_ade_itd"]
    t06_id_panels: list[dict[str, Any]] = []
    queries_out: list[dict[str, Any]] = []

    for qd in query_defs:
        print(f"--- Query {qd['label']} ---", flush=True)
        p_ref = qd["build"](qd["params"])
        f_glob, fixed_dofs = qd["eval"](p_ref, qd["params"])
        rho_fem: np.ndarray | None = None
        c_fem = 1.0
        t_fem = 1.0
        tracks_out: dict[str, dict[str, Any]] = {}

        for sp in TRACK_SPECS:
            p = qd["build"](qd["params"])
            res_obj: Any | None = None
            if sp["kind"] == "cold":
                t0 = time.perf_counter()
                res_obj = p.solve(
                    vol_frac=qd["vf"],
                    n_iter=sp["n_iter"],
                    optimizer="oc",
                    solver_mode=sp["solver_mode"],
                    pgd_preset=sp["pgd_preset"] if sp["solver_mode"] == "hidenn_td" else None,
                    pgd_refined=sp.get("pgd_refined"),
                    inn_enhanced=sp["inn"],
                    use_rb_recycle=sp["rb"],
                    use_itd_bc=sp["itd"],
                    beta_max=8.0,
                    pgd_n_modes=int(sp.get("pgd_n_modes", 12)),
                    pgd_n_als=int(sp.get("pgd_n_als", 4)),
                    pgd_tol=float(sp.get("pgd_tol", 1e-4)),
                )
                elapsed = float(time.perf_counter() - t0)
                rho = np.asarray(res_obj.rho_3d, dtype=np.float64)
            elif sp["kind"] == "zs":
                rho, elapsed = qd["surr"].predict_zero_shot(qd["params"], vol_frac=qd["vf"])
            else:
                t0 = time.perf_counter()
                res_obj, _, _ = qd["surr"].solve_warm_reopt(
                    p,
                    qd["params"],
                    vol_frac=qd["vf"],
                    n_iter_warm=sp["n_iter"],
                    optimizer="oc",
                    solver_mode="hidenn_pcg",
                    use_rb_recycle=sp["rb"],
                    use_itd_bc=sp["itd"],
                    beta_init=3.0,
                    beta_max=8.0,
                )
                elapsed = float(time.perf_counter() - t0)
                rho = np.asarray(res_obj.rho_3d, dtype=np.float64)

            ver = _verify_topology(p, rho, f_glob, fixed_dofs, kr_active=kr_active)
            k_mb = 0.0
            if sp["key"] == "track_fem":
                rho_fem = rho
                c_fem = ver["c_kratos_Nmm"]
                t_fem = elapsed
                k_csc = p.mesh.assemble_K(rho, penal=3.0)[np.setdiff1d(np.arange(p.mesh.n_dof), fixed_dofs)][:, np.setdiff1d(np.arange(p.mesh.n_dof), fixed_dofs)].tocsc()
                k_mb = float(k_csc.data.nbytes + k_csc.indices.nbytes + k_csc.indptr.nbytes) / (1024.0**2)

            assert rho_fem is not None
            iou_pct = 100.0 if sp["key"] == "track_fem" else float(compute_topology_iou(rho, rho_fem, threshold=0.45)) * 100.0
            dc_signed = 0.0 if sp["key"] == "track_fem" else (ver["c_kratos_Nmm"] - c_fem) / max(abs(c_fem), 1e-30) * 100.0
            sp_ratio = t_fem / max(elapsed, 1e-6)
            leak = float(res_obj.metadata.get("itd_bc_leakage", 0.0)) if res_obj is not None else 0.0
            pcg_it = int(res_obj.metadata.get("total_pcg_iters", 0)) if res_obj is not None else 0

            rec = {
                "name": sp["name"],
                "n_iter": sp["n_iter"],
                "elapsed_s": round(elapsed, 4 if elapsed < 0.1 else 2),
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "speedup_vs_fem": round(sp_ratio, 2),
                "c_kratos_Nmm": ver["c_kratos_Nmm"],
                "dc_signed_pct": round(dc_signed, 2),
                "iou_vs_fem_pct": round(iou_pct, 2),
                "vm_p99_mpa": ver["vm_p99_mpa"],
                "grayness_mnd_pct": ver["grayness_mnd_pct"],
                "connected_26": ver["connected_26"],
                "k_mem_mb": round(k_mb, 2),
                "itd_bc_leakage": leak,
                "total_pcg_iters": pcg_it,
                "pgd_modes": int(res_obj.metadata.get("pgd_modes") or 0) if res_obj is not None else 0,
                "backfit_accepted": int(res_obj.metadata.get("backfit_accepted") or 0) if res_obj is not None else 0,
                "u_rel_err_py": ver["u_rel_err_py"],
            }
            tracks_out[sp["key"]] = rec
            t_disp = f"{rec['elapsed_ms']:6.2f}ms" if elapsed < 0.1 else f"{rec['elapsed_s']:6.2f}s "
            print(
                f"  {sp['name']:19s} | {t_disp} ({sp_ratio:5.2f}×) | C={rec['c_kratos_Nmm']:6.3f} ({dc_signed:+7.2f}%) "
                f"| IoU={iou_pct:5.1f}% | Mnd={rec['grayness_mnd_pct']:4.1f}% | {'OK' if rec['connected_26'] else 'W'}",
                flush=True,
            )
            if qd["query_id"] == "T06_ID" and sp["key"] in png_keys:
                t06_id_panels.append({
                    "title": f"{sp['name']} ({sp['n_iter']}회)",
                    "subtitle": f"IoU={iou_pct:.1f}% | ΔC={dc_signed:+.2f}% | {t_disp.strip()} ({sp_ratio:.2f}×)",
                    "mesh": p.mesh,
                    "rho_3d": rho,
                    "field_3d": ver["field_3d"],
                })

        queries_out.append({
            "query_id": qd["query_id"],
            "label": qd["label"],
            "bench_id": qd["bench_id"],
            "regime": qd["regime"],
            "mesh": f"{p_ref.mesh.nx}×{p_ref.mesh.ny}×{p_ref.mesh.nz}",
            "n_dof": p_ref.mesh.n_dof,
            "vol_frac": qd["vf"],
            "offline_s": round(qd["off_s"], 2),
            "tracks": tracks_out,
        })

    out_json = output_dir / "track_matrix_comparison_summary.json"
    out_png = output_dir / "track_matrix_comparison.png"
    out_md = output_dir / "track_matrix_comparison.md"
    payload = {
        "suite": f"Unified {len(TRACK_SPECS)}-Track x 4-Query TO Matrix (T01/T06 ID & OOD)",
        "verification_backend": ver_label,
        "total_elapsed_s": round(float(time.perf_counter() - t_all), 1),
        "track_specs": [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS],
        "not_direct_to_tracks": NOT_DIRECT_TO_TRACKS,
        "queries": queries_out,
        "artifacts": {
            "json": out_json.name,
            "png": out_png.name,
            "md": out_md.name,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_matrix_png(out_png, t06_id_panels, queries_out, ver_label)
    _write_md(out_md, payload)
    print(f"DONE Track Matrix in {payload['total_elapsed_s']:.1f}s -> {out_json}", flush=True)
    return payload


def render_from_existing_json(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> dict[str, Any]:
    """Load saved track_matrix_comparison_summary.json, recompute 6 T06_ID 3D panels, and emit PNG + MD."""
    output_dir = Path(output_dir)
    out_json = output_dir / "track_matrix_comparison_summary.json"
    out_png = output_dir / "track_matrix_comparison.png"
    out_md = output_dir / "track_matrix_comparison.md"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    name_map = {sp["key"]: sp["name"] for sp in TRACK_SPECS}
    for q in payload.get("queries", []):
        for tk, tval in q.get("tracks", {}).items():
            if tk in name_map:
                tval["name"] = name_map[tk]
    payload["track_specs"] = [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS]
    payload["not_direct_to_tracks"] = NOT_DIRECT_TO_TRACKS
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    kr_active = bool(use_kratos and is_kratos_available())
    ver_label = payload["verification_backend"]

    t06_id_rec = next(q for q in payload["queries"] if q["query_id"] == "T06_ID")
    png_keys = ["track_fem", "track_a_td_off", "track_a_td_on", "track_a_td_high_itd", "track_a_de_itd", "track_b_ade_itd"]
    spec_map = {sp["key"]: sp for sp in TRACK_SPECS}
    params = (20.0, 0.22)
    vf = 0.34
    p_ref = _build_t06(params)
    f_glob, fixed_dofs = _eval_t06(p_ref, params)

    surr_t06: ParametricTOSurrogate | None = None
    if "track_b_ade_itd" in png_keys:
        surr_t06, _ = _fit_surrogate([np.array([-45.0, 0.0, 45.0]), np.array([0.15, 0.25, 0.35])], _build_t06, vf, 24)

    t06_id_panels: list[dict[str, Any]] = []
    for key in png_keys:
        sp = spec_map[key]
        rec = t06_id_rec["tracks"][key]
        p = _build_t06(params)
        if sp["kind"] == "cold":
            res_obj = p.solve(
                vol_frac=vf,
                n_iter=sp["n_iter"],
                optimizer="oc",
                solver_mode=sp["solver_mode"],
                pgd_preset=sp["pgd_preset"] if sp["solver_mode"] == "hidenn_td" else None,
                pgd_refined=sp.get("pgd_refined"),
                inn_enhanced=sp["inn"],
                use_rb_recycle=sp["rb"],
                use_itd_bc=sp["itd"],
                beta_max=8.0,
                pgd_n_modes=int(sp.get("pgd_n_modes", 12)),
                pgd_n_als=int(sp.get("pgd_n_als", 4)),
                pgd_tol=float(sp.get("pgd_tol", 1e-4)),
            )
            rho = np.asarray(res_obj.rho_3d, dtype=np.float64)
        else:
            assert surr_t06 is not None
            res_obj, _, _ = surr_t06.solve_warm_reopt(
                p,
                params,
                vol_frac=vf,
                n_iter_warm=sp["n_iter"],
                optimizer="oc",
                solver_mode="hidenn_pcg",
                use_rb_recycle=sp["rb"],
                use_itd_bc=sp["itd"],
                beta_init=3.0,
                beta_max=8.0,
            )
            rho = np.asarray(res_obj.rho_3d, dtype=np.float64)
        ver = _verify_topology(p, rho, f_glob, fixed_dofs, kr_active=kr_active)
        t_disp = f"{rec['elapsed_ms']:.2f}ms" if rec["elapsed_s"] < 0.1 else f"{rec['elapsed_s']:.2f}s"
        t06_id_panels.append({
            "title": f"{sp['name']} ({sp['n_iter']}회)",
            "subtitle": f"IoU={rec['iou_vs_fem_pct']:.1f}% | ΔC={rec['dc_signed_pct']:+.2f}% | {t_disp} ({rec['speedup_vs_fem']:.2f}×)",
            "mesh": p.mesh,
            "rho_3d": rho,
            "field_3d": ver["field_3d"],
        })
        print(f"  [panel] {sp['name']} ready", flush=True)

    _render_matrix_png(out_png, t06_id_panels, payload["queries"], ver_label)
    _write_md(out_md, payload)
    print(f"SAVED: {out_png} & {out_md}", flush=True)
    return payload


def add_balanced_preset(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> dict[str, Any]:
    """Measure Track A (TD-Balanced) on all 4 queries, merge into JSON, and refresh PNG + MD."""
    output_dir = Path(output_dir)
    out_json = output_dir / "track_matrix_comparison_summary.json"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    name_map = {sp["key"]: sp["name"] for sp in TRACK_SPECS}
    for q in payload.get("queries", []):
        for tk, tval in q.get("tracks", {}).items():
            if tk in name_map:
                tval["name"] = name_map[tk]
    payload["track_specs"] = [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS]
    payload["not_direct_to_tracks"] = NOT_DIRECT_TO_TRACKS
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    kr_active = bool(use_kratos and is_kratos_available())

    q_builders = {
        "T01_ID": (_build_t01, _eval_t01, (15.0,), 0.35),
        "T01_OOD": (_build_t01, _eval_t01, (75.0,), 0.35),
        "T06_ID": (_build_t06, _eval_t06, (20.0, 0.22), 0.34),
        "T06_OOD": (_build_t06, _eval_t06, (60.0, 0.40), 0.34),
    }
    name_map = {sp["key"]: sp["name"] for sp in TRACK_SPECS}
    for q in payload["queries"]:
        # Normalize existing track display names to unified taxonomy
        for tk, tval in q["tracks"].items():
            if tk in name_map:
                tval["name"] = name_map[tk]

        build_fn, eval_fn, params, vf = q_builders[q["query_id"]]
        p_ref = build_fn(params)
        f_glob, fixed_dofs = eval_fn(p_ref, params)
        # Recompute Track FEM reference rho for exact IoU (same deterministic OC solve)
        res_fem = p_ref.solve(vol_frac=vf, n_iter=24, optimizer="oc", solver_mode="fem_3d", beta_max=8.0)
        rho_fem = np.asarray(res_fem.rho_3d, dtype=np.float64)
        c_fem = float(q["tracks"]["track_fem"]["c_kratos_Nmm"])
        t_fem = float(q["tracks"]["track_fem"]["elapsed_s"])

        p_bal = build_fn(params)
        t0 = time.perf_counter()
        res_bal = p_bal.solve(
            vol_frac=vf,
            n_iter=24,
            optimizer="oc",
            solver_mode="hidenn_td",
            pgd_preset="balanced",
            beta_max=8.0,
        )
        elapsed = float(time.perf_counter() - t0)
        rho_bal = np.asarray(res_bal.rho_3d, dtype=np.float64)
        ver = _verify_topology(p_bal, rho_bal, f_glob, fixed_dofs, kr_active=kr_active)
        iou_pct = float(compute_topology_iou(rho_bal, rho_fem, threshold=0.45)) * 100.0
        dc_signed = (ver["c_kratos_Nmm"] - c_fem) / max(abs(c_fem), 1e-30) * 100.0
        rec = {
            "name": "Track A (TD-Balanced)",
            "n_iter": 24,
            "elapsed_s": round(elapsed, 2),
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "speedup_vs_fem": round(t_fem / max(elapsed, 1e-6), 2),
            "c_kratos_Nmm": ver["c_kratos_Nmm"],
            "dc_signed_pct": round(dc_signed, 2),
            "iou_vs_fem_pct": round(iou_pct, 2),
            "vm_p99_mpa": ver["vm_p99_mpa"],
            "grayness_mnd_pct": ver["grayness_mnd_pct"],
            "connected_26": ver["connected_26"],
            "k_mem_mb": 0.0,
            "itd_bc_leakage": 0.0,
            "total_pcg_iters": 0,
            "u_rel_err_py": ver["u_rel_err_py"],
        }
        q["tracks"]["track_a_td_bal"] = rec
        print(
            f"[TD-Balanced] {q['label']:22s} | {rec['elapsed_s']:5.2f}s ({rec['speedup_vs_fem']:.2f}×) "
            f"| C={rec['c_kratos_Nmm']:.3f} ({rec['dc_signed_pct']:+.2f}%) | IoU={rec['iou_vs_fem_pct']:.1f}% | {'OK' if rec['connected_26'] else 'W'}",
            flush=True,
        )

    payload["suite"] = "Unified 11-Track x 4-Query TO Matrix (T01/T06 ID & OOD, incl. TD-Base/Balanced/Refined)"
    payload["track_specs"] = [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS]
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return render_from_existing_json(output_dir=output_dir, use_kratos=use_kratos)


def refresh_itd_tracks(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> dict[str, Any]:
    """Re-measure only +ITD tracks (after true Deflated PCG integration) across all 4 queries."""
    output_dir = Path(output_dir)
    out_json = output_dir / "track_matrix_comparison_summary.json"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    name_map = {sp["key"]: sp["name"] for sp in TRACK_SPECS}
    for q in payload.get("queries", []):
        for tk, tval in q.get("tracks", {}).items():
            if tk in name_map:
                tval["name"] = name_map[tk]
    payload["track_specs"] = [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS]
    payload["not_direct_to_tracks"] = NOT_DIRECT_TO_TRACKS
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    kr_active = bool(use_kratos and is_kratos_available())

    surr_t01, _ = _fit_surrogate([np.array([-60.0, -30.0, 0.0, 30.0, 60.0])], _build_t01, 0.35, 24)
    surr_t06, _ = _fit_surrogate([np.array([-45.0, 0.0, 45.0]), np.array([0.15, 0.25, 0.35])], _build_t06, 0.34, 24)
    q_builders = {
        "T01_ID": (_build_t01, _eval_t01, (15.0,), 0.35, surr_t01),
        "T01_OOD": (_build_t01, _eval_t01, (75.0,), 0.35, surr_t01),
        "T06_ID": (_build_t06, _eval_t06, (20.0, 0.22), 0.34, surr_t06),
        "T06_OOD": (_build_t06, _eval_t06, (60.0, 0.40), 0.34, surr_t06),
    }
    target_keys = ("track_a_pcg_itd", "track_a_de_itd", "track_b_ade_itd")
    spec_map = {sp["key"]: sp for sp in TRACK_SPECS}

    for q in payload["queries"]:
        build_fn, eval_fn, params, vf, surr = q_builders[q["query_id"]]
        p_ref = build_fn(params)
        f_glob, fixed_dofs = eval_fn(p_ref, params)
        res_fem = p_ref.solve(vol_frac=vf, n_iter=24, optimizer="oc", solver_mode="fem_3d", beta_max=8.0)
        rho_fem = np.asarray(res_fem.rho_3d, dtype=np.float64)
        c_fem = float(q["tracks"]["track_fem"]["c_kratos_Nmm"])
        t_fem = float(q["tracks"]["track_fem"]["elapsed_s"])

        for tk in target_keys:
            sp = spec_map[tk]
            p = build_fn(params)
            if sp["kind"] == "cold":
                t0 = time.perf_counter()
                res_obj = p.solve(
                    vol_frac=vf,
                    n_iter=sp["n_iter"],
                    optimizer="oc",
                    solver_mode=sp["solver_mode"],
                    use_rb_recycle=sp["rb"],
                    use_itd_bc=sp["itd"],
                    beta_max=8.0,
                    pgd_n_modes=12,
                )
                elapsed = float(time.perf_counter() - t0)
                rho = np.asarray(res_obj.rho_3d, dtype=np.float64)
            else:
                t0 = time.perf_counter()
                res_obj, _, _ = surr.solve_warm_reopt(
                    p,
                    params,
                    vol_frac=vf,
                    n_iter_warm=sp["n_iter"],
                    optimizer="oc",
                    solver_mode="hidenn_pcg",
                    use_rb_recycle=sp["rb"],
                    use_itd_bc=sp["itd"],
                    beta_init=3.0,
                    beta_max=8.0,
                )
                elapsed = float(time.perf_counter() - t0)
                rho = np.asarray(res_obj.rho_3d, dtype=np.float64)

            ver = _verify_topology(p, rho, f_glob, fixed_dofs, kr_active=kr_active)
            iou_pct = float(compute_topology_iou(rho, rho_fem, threshold=0.45)) * 100.0
            dc_signed = (ver["c_kratos_Nmm"] - c_fem) / max(abs(c_fem), 1e-30) * 100.0
            old_t = float(q["tracks"][tk]["elapsed_s"])
            rec = {
                "name": sp["name"],
                "n_iter": sp["n_iter"],
                "elapsed_s": round(elapsed, 2),
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "speedup_vs_fem": round(t_fem / max(elapsed, 1e-6), 2),
                "c_kratos_Nmm": ver["c_kratos_Nmm"],
                "dc_signed_pct": round(dc_signed, 2),
                "iou_vs_fem_pct": round(iou_pct, 2),
                "vm_p99_mpa": ver["vm_p99_mpa"],
                "grayness_mnd_pct": ver["grayness_mnd_pct"],
                "connected_26": ver["connected_26"],
                "k_mem_mb": 0.0,
                "itd_bc_leakage": float(res_obj.metadata.get("itd_bc_leakage", 0.0)),
                "total_pcg_iters": int(res_obj.metadata.get("total_pcg_iters", 0)),
                "u_rel_err_py": ver["u_rel_err_py"],
            }
            q["tracks"][tk] = rec
            print(
                f"[Refresh +ITD] {q['label']:22s} | {sp['name']:20s} | {old_t:5.2f}s -> {rec['elapsed_s']:5.2f}s "
                f"({rec['speedup_vs_fem']:.2f}× vs FEM) | pcg={rec['total_pcg_iters']} | IoU={rec['iou_vs_fem_pct']:.1f}% | ΔC={rec['dc_signed_pct']:+.2f}%",
                flush=True,
            )

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return render_from_existing_json(output_dir=output_dir, use_kratos=use_kratos)


def add_td_itd_tracks(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True) -> dict[str, Any]:
    """Measure Track A (TD-Bal)+ITD (M<=16) and Track A (TD-High48)+ITD (M<=48) on all 4 queries."""
    output_dir = Path(output_dir)
    out_json = output_dir / "track_matrix_comparison_summary.json"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    name_map = {sp["key"]: sp["name"] for sp in TRACK_SPECS}
    for q in payload.get("queries", []):
        for tk, tval in q.get("tracks", {}).items():
            if tk in name_map:
                tval["name"] = name_map[tk]
    kr_active = bool(use_kratos and is_kratos_available())

    q_builders = {
        "T01_ID": (_build_t01, _eval_t01, (15.0,), 0.35),
        "T01_OOD": (_build_t01, _eval_t01, (75.0,), 0.35),
        "T06_ID": (_build_t06, _eval_t06, (20.0, 0.22), 0.34),
        "T06_OOD": (_build_t06, _eval_t06, (60.0, 0.40), 0.34),
    }
    spec_map = {sp["key"]: sp for sp in TRACK_SPECS}
    target_keys = ("track_a_td_bal_itd", "track_a_td_high_itd")

    for q in payload["queries"]:
        build_fn, eval_fn, params, vf = q_builders[q["query_id"]]
        p_ref = build_fn(params)
        f_glob, fixed_dofs = eval_fn(p_ref, params)
        res_fem = p_ref.solve(vol_frac=vf, n_iter=24, optimizer="oc", solver_mode="fem_3d", beta_max=8.0)
        rho_fem = np.asarray(res_fem.rho_3d, dtype=np.float64)
        c_fem = float(q["tracks"]["track_fem"]["c_kratos_Nmm"])
        t_fem = float(q["tracks"]["track_fem"]["elapsed_s"])

        for tk in target_keys:
            sp = spec_map[tk]
            p = build_fn(params)
            t0 = time.perf_counter()
            res_obj = p.solve(
                vol_frac=vf,
                n_iter=sp["n_iter"],
                optimizer="oc",
                solver_mode=sp["solver_mode"],
                pgd_preset=sp["pgd_preset"],
                pgd_refined=sp.get("pgd_refined"),
                inn_enhanced=sp["inn"],
                use_rb_recycle=sp["rb"],
                use_itd_bc=sp["itd"],
                beta_max=8.0,
                pgd_n_modes=int(sp.get("pgd_n_modes", 12)),
                pgd_n_als=int(sp.get("pgd_n_als", 4)),
                pgd_tol=float(sp.get("pgd_tol", 1e-4)),
            )
            elapsed = float(time.perf_counter() - t0)
            rho = np.asarray(res_obj.rho_3d, dtype=np.float64)
            ver = _verify_topology(p, rho, f_glob, fixed_dofs, kr_active=kr_active)
            iou_pct = float(compute_topology_iou(rho, rho_fem, threshold=0.45)) * 100.0
            dc_signed = (ver["c_kratos_Nmm"] - c_fem) / max(abs(c_fem), 1e-30) * 100.0
            rec = {
                "name": sp["name"],
                "n_iter": sp["n_iter"],
                "elapsed_s": round(elapsed, 2),
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "speedup_vs_fem": round(t_fem / max(elapsed, 1e-6), 2),
                "c_kratos_Nmm": ver["c_kratos_Nmm"],
                "dc_signed_pct": round(dc_signed, 2),
                "iou_vs_fem_pct": round(iou_pct, 2),
                "vm_p99_mpa": ver["vm_p99_mpa"],
                "grayness_mnd_pct": ver["grayness_mnd_pct"],
                "connected_26": ver["connected_26"],
                "k_mem_mb": 0.0,
                "itd_bc_leakage": float(res_obj.metadata.get("itd_bc_leakage", 0.0)),
                "total_pcg_iters": 0,
                "pgd_modes": int(res_obj.metadata.get("pgd_modes") or 0),
                "backfit_accepted": int(res_obj.metadata.get("backfit_accepted") or 0),
                "u_rel_err_py": ver["u_rel_err_py"],
            }
            q["tracks"][tk] = rec
            print(
                f"[TD+ITD] {q['label']:22s} | {sp['name']:24s} | {rec['elapsed_s']:6.2f}s ({rec['speedup_vs_fem']:.2f}×) "
                f"| C={rec['c_kratos_Nmm']:.3f} ({rec['dc_signed_pct']:+.2f}%) | IoU={rec['iou_vs_fem_pct']:.1f}% "
                f"| M={rec['pgd_modes']} | leak={rec['itd_bc_leakage']:.1e} | {'OK' if rec['connected_26'] else 'W'}",
                flush=True,
            )

    payload["suite"] = "Unified 13-Track x 4-Query TO Matrix (T01/T06 ID & OOD, incl. TD-Bal/High48+ITD)"
    payload["track_specs"] = [{k: v for k, v in sp.items() if k != "short"} for sp in TRACK_SPECS]
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return render_from_existing_json(output_dir=output_dir, use_kratos=use_kratos)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified 13-track TO matrix benchmark.")
    parser.add_argument("--render-from-json", action="store_true", help="Render PNG/MD from existing summary JSON.")
    parser.add_argument("--add-balanced", action="store_true", help="Add Track A (TD-Balanced) to existing JSON and re-render.")
    parser.add_argument("--refresh-itd", action="store_true", help="Re-measure +ITD tracks with true Deflated PCG and re-render.")
    parser.add_argument("--add-td-itd", action="store_true", help="Add Track A (TD-Bal/High48)+ITD to existing JSON and re-render.")
    parser.add_argument("--no-kratos", action="store_true", help="Disable Kratos verification.")
    args = parser.parse_args()
    if args.add_td_itd:
        add_td_itd_tracks(use_kratos=not args.no_kratos)
    elif args.refresh_itd:
        refresh_itd_tracks(use_kratos=not args.no_kratos)
    elif args.add_balanced:
        add_balanced_preset(use_kratos=not args.no_kratos)
    elif args.render_from_json:
        render_from_existing_json(use_kratos=not args.no_kratos)
    else:
        run_track_matrix(use_kratos=not args.no_kratos)


if __name__ == "__main__":
    main()
