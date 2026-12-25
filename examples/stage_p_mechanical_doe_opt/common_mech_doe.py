"""Shared zero-mocking harness for Stage P (P01~P12) mechanical design DOE & optimization proofs.

Provides deterministic stratified DOE sampling, exact FP64 accuracy/ranking metrics,
SciPy SLSQP Direct-FEM vs HiDeNN-Surrogate optimization comparison with mandatory
final physical verification, standardized Korean dual-report Markdown writers
(``*_doe_report.md`` & ``*_opt_report.md``), and a 4-panel ``pasteljet`` dashboard renderer.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from wht_hto.visualization.benchmark_dashboard import configure_matplotlib_korean
from wht_hto.visualization.solid_voxel_plot import DEFAULT_CMAP_NAME, register_pasteljet_colormap

STAGE_P_DEFAULT_OUT = Path(__file__).resolve().parents[2] / "outputs" / "stage_p"


@dataclass(frozen=True)
class DesignVarSpec:
    """Single bounded mechanical design variable specification."""

    name: str
    symbol: str
    unit: str
    lower: float
    upper: float
    train_note: str = ""


@dataclass
class DOEEvalRecord:
    """Single DOE sample comparing real FEM reference against a HiDeNN prediction."""

    sample_id: str
    split: str  # "ID" or "OOD"
    params: list[float]
    ref_value: float
    pred_value: float
    raw_pred_value: float | None = None
    corrected: bool = False
    t_fem_ms: float = 0.0
    t_pred_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DOESummary:
    """Aggregate DOE accuracy, ranking correlation, and break-even economics summary."""

    n_id: int
    n_ood: int
    id_max_rel_err_pct: float
    id_mean_rel_err_pct: float
    ood_max_rel_err_pct: float
    r2_all: float
    spearman_rho: float
    top1_hit: bool
    top3_overlap: int
    t_offline_s: float
    t_fem_mean_ms: float
    t_pred_mean_ms: float
    online_speedup: float
    total_fem_s: float
    total_surr_s: float
    total_speedup: float
    n_break_even: float


@dataclass
class OptComparisonResult:
    """Comparison outcome between Direct-FEM and HiDeNN-accelerated SLSQP optimization."""

    x_fem: list[float]
    x_surr: list[float]
    f_fem: float
    f_surr_pred: float
    f_surr_verified: float
    cons_fem_ok: bool
    cons_surr_verified_ok: bool
    n_fem_calls_direct: int
    n_surr_calls: int
    n_fem_calls_verify: int
    t_direct_s: float
    t_surr_opt_s: float
    t_verify_s: float
    t_offline_s: float
    end_to_end_speedup: float
    opt_only_speedup: float
    max_param_diff_pct: float
    history_fem: list[float]
    history_surr: list[float]
    verified_metrics: dict[str, float]


def setup_stage_p_matplotlib(font_size: int = 9) -> str:
    """Configure Korean 9pt matplotlib defaults, ``dejavusans`` minus glyphs, and ``pasteljet``."""
    register_pasteljet_colormap()
    font = configure_matplotlib_korean(font_size)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    return font


def generate_doe_points(
    bounds: list[tuple[float, float]],
    n_id: int = 16,
    *,
    include_ood: bool = True,
    ood_margin_frac: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic stratified ID samples and OOD corner extrapolation samples.

    Uses a deterministic golden-ratio / Cranley-Patterson-free Van der Corput low-discrepancy
    sequence so runs are 100% reproducible without relying on random seeds.

    Args:
        bounds: List of ``(lower, upper)`` pairs for each design variable.
        n_id: Number of interior (ID) DOE evaluation points.
        include_ood: When ``True``, emit ``2**d`` corner extrapolation points outside ``bounds``.
        ood_margin_frac: Relative outward offset fraction for OOD corners.

    Returns:
        Tuple ``(id_pts, ood_pts)`` of float64 arrays with shapes ``(n_id, d)`` and ``(n_ood, d)``.
    """
    d = len(bounds)
    if d < 1 or n_id < 1:
        raise ValueError("bounds must be non-empty and n_id >= 1.")
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    if np.any(span <= 0.0):
        raise ValueError(f"Each bound must satisfy upper > lower, got {bounds}.")

    primes = (2, 3, 5, 7, 11, 13, 17, 19)

    def _halton(index: int, base: int) -> float:
        f = 1.0
        r = 0.0
        i = index
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    id_unit = np.empty((n_id, d), dtype=np.float64)
    for idx in range(n_id):
        for dim in range(d):
            # Stay strictly inside [0.05, 0.95] so ID points do not collide with training boundary knots
            id_unit[idx, dim] = 0.05 + 0.90 * _halton(idx + 1, primes[dim % len(primes)])
    id_pts = lo + id_unit * span

    if not include_ood:
        return id_pts, np.empty((0, d), dtype=np.float64)

    n_corners = 1 << d
    ood_pts = np.empty((n_corners, d), dtype=np.float64)
    for c_idx in range(n_corners):
        for dim in range(d):
            is_hi = (c_idx >> dim) & 1
            ood_pts[c_idx, dim] = hi[dim] + ood_margin_frac * span[dim] if is_hi else lo[dim] - ood_margin_frac * span[dim]
    return id_pts, ood_pts


def evaluate_doe_metrics(
    records: list[DOEEvalRecord],
    *,
    t_offline_s: float,
    minimize_rank: bool = True,
) -> DOESummary:
    """Compute aggregate accuracy, ranking fidelity, and wall-clock break-even economics."""
    if not records:
        raise ValueError("records must be non-empty.")
    refs = np.array([r.ref_value for r in records], dtype=np.float64)
    preds = np.array([r.pred_value for r in records], dtype=np.float64)
    is_id = np.array([r.split.upper() == "ID" for r in records], dtype=bool)
    is_ood = ~is_id

    rel_pct = np.abs(preds - refs) / np.maximum(np.abs(refs), 1e-30) * 100.0
    id_max = float(np.max(rel_pct[is_id])) if np.any(is_id) else 0.0
    id_mean = float(np.mean(rel_pct[is_id])) if np.any(is_id) else 0.0
    ood_max = float(np.max(rel_pct[is_ood])) if np.any(is_ood) else 0.0

    ss_res = float(np.sum((refs - preds) ** 2))
    ss_tot = float(np.sum((refs - np.mean(refs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else (1.0 if ss_res <= 1e-30 else 0.0)

    sp = spearmanr(refs, preds)
    rho_s = 1.0 if (not np.isfinite(float(sp.statistic)) and np.allclose(refs, preds)) else float(sp.statistic)
    if not np.isfinite(rho_s):
        rho_s = 0.0

    order_ref = np.argsort(refs if minimize_rank else -refs)
    order_pred = np.argsort(preds if minimize_rank else -preds)
    top1_hit = bool(order_ref[0] == order_pred[0])
    k_top = min(3, len(records))
    top3_overlap = len(set(order_ref[:k_top].tolist()) & set(order_pred[:k_top].tolist()))

    t_fem_ms = float(np.mean([r.t_fem_ms for r in records]))
    t_pred_ms = float(np.mean([r.t_pred_ms for r in records]))
    total_fem_s = float(np.sum([r.t_fem_ms for r in records]) / 1000.0)
    total_surr_s = float(t_offline_s + np.sum([r.t_pred_ms for r in records]) / 1000.0)
    dt_save = (t_fem_ms - t_pred_ms) / 1000.0
    n_be = float(np.ceil(t_offline_s / dt_save)) if dt_save > 1e-12 else float("inf")

    return DOESummary(
        n_id=int(np.sum(is_id)),
        n_ood=int(np.sum(is_ood)),
        id_max_rel_err_pct=id_max,
        id_mean_rel_err_pct=id_mean,
        ood_max_rel_err_pct=ood_max,
        r2_all=r2,
        spearman_rho=rho_s,
        top1_hit=top1_hit,
        top3_overlap=top3_overlap,
        t_offline_s=float(t_offline_s),
        t_fem_mean_ms=t_fem_ms,
        t_pred_mean_ms=t_pred_ms,
        online_speedup=t_fem_ms / max(t_pred_ms, 1e-9),
        total_fem_s=total_fem_s,
        total_surr_s=total_surr_s,
        total_speedup=total_fem_s / max(total_surr_s, 1e-9),
        n_break_even=n_be,
    )


def make_raw_diff_row(
    item: str,
    unit: str,
    ref_label: str,
    ref_val: float,
    test_label: str,
    test_val: float,
    cause: str,
    *,
    fmt: str = ".4f",
) -> dict[str, Any]:
    """Build a canonical 1:1 raw physical value comparison row strictly from real numbers."""
    rf, tf = float(ref_val), float(test_val)
    if not (np.isfinite(rf) and np.isfinite(tf)):
        raise ValueError(f"Non-finite value in raw diff row {item!r}: ref={rf}, test={tf}")
    delta = tf - rf
    rel_pct = abs(delta) / max(abs(rf), 1e-30) * 100.0
    return {
        "item": str(item),
        "unit": str(unit),
        "ref_label": str(ref_label),
        "ref_val": rf,
        "test_label": str(test_label),
        "test_val": tf,
        "delta": delta,
        "rel_err_pct": rel_pct,
        "accuracy_pct": max(0.0, 100.0 - rel_pct),
        "cause": str(cause),
        "fmt": str(fmt),
    }


def _format_raw_table_md(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 비교 항목 (물리량 · 단위) | 기준값 Ref | 비교값 Test | 절대차 Δ (Test - Ref) | 상대오차 / 정확도 | 차이 원인 요약 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        fmt = str(r.get("fmt", ".4f"))
        unit = str(r.get("unit", ""))
        item_lbl = f"{r['item']} ({unit})" if unit else str(r["item"])
        rel_p = float(r["rel_err_pct"])
        acc_p = float(r["accuracy_pct"])
        err_s = f"{rel_p:.2e}% ({acc_p:.4f}%)" if (0.0 < rel_p < 1e-3) else f"{rel_p:.3f}% ({acc_p:.2f}%)"
        dfmt = f"+{fmt}" if not fmt.startswith("+") else fmt
        lines.append(
            f"| {item_lbl} | {r['ref_label']}: {format(float(r['ref_val']), fmt)} "
            f"| {r['test_label']}: {format(float(r['test_val']), fmt)} "
            f"| {format(float(r['delta']), dfmt)} | {err_s} | {r['cause']} |"
        )
    return lines


def run_parametric_opt_comparison(
    obj_fem: Callable[[np.ndarray], float],
    cons_fem: Callable[[np.ndarray], np.ndarray],
    obj_surr: Callable[[np.ndarray], float],
    cons_surr: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple[float, float]],
    x0: np.ndarray,
    verify_fn: Callable[[np.ndarray], tuple[float, bool, dict[str, float]]],
    *,
    t_offline_s: float = 0.0,
    maxiter: int = 30,
    ftol: float = 1e-6,
    cons_tol: float = 1e-3,
) -> OptComparisonResult:
    """Compare Direct-FEM SLSQP against HiDeNN-Surrogate SLSQP with mandatory FEM verification.

    Inequality constraints follow SciPy SLSQP convention: ``cons(x) >= 0`` means feasible.
    """
    x0_arr = np.asarray(x0, dtype=np.float64)
    hist_fem: list[float] = []
    hist_surr: list[float] = []
    n_fem_calls = 0
    n_surr_calls = 0

    def _f_fem(x: np.ndarray) -> float:
        nonlocal n_fem_calls
        n_fem_calls += 1
        val = float(obj_fem(np.asarray(x, dtype=np.float64)))
        hist_fem.append(val)
        return val

    def _f_surr(x: np.ndarray) -> float:
        nonlocal n_surr_calls
        n_surr_calls += 1
        val = float(obj_surr(np.asarray(x, dtype=np.float64)))
        hist_surr.append(val)
        return val

    t0 = time.perf_counter()
    res_fem = minimize(
        _f_fem,
        x0_arr,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": lambda x: np.asarray(cons_fem(x), dtype=np.float64)}],
        options={"maxiter": maxiter, "ftol": ftol, "eps": 1e-4},
    )
    t_direct_s = float(time.perf_counter() - t0)
    x_fem = np.asarray(res_fem.x, dtype=np.float64)
    f_fem = float(obj_fem(x_fem))
    c_fem_vals = np.asarray(cons_fem(x_fem), dtype=np.float64)
    cons_fem_ok = bool(np.all(c_fem_vals >= -cons_tol))

    t1 = time.perf_counter()
    res_surr = minimize(
        _f_surr,
        x0_arr,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": lambda x: np.asarray(cons_surr(x), dtype=np.float64)}],
        options={"maxiter": maxiter, "ftol": ftol, "eps": 1e-4},
    )
    t_surr_opt_s = float(time.perf_counter() - t1)
    x_surr = np.asarray(res_surr.x, dtype=np.float64)
    f_surr_pred = float(obj_surr(x_surr))

    # Mandatory final physical verification (never trust unverified surrogate optimum)
    t2 = time.perf_counter()
    f_surr_ver, cons_surr_ver_ok, ver_metrics = verify_fn(x_surr)
    t_verify_s = float(time.perf_counter() - t2)

    span = np.maximum(np.array([hi - lo for lo, hi in bounds], dtype=np.float64), 1e-12)
    max_diff_pct = float(np.max(np.abs(x_surr - x_fem) / span) * 100.0)
    t_total_surr = t_offline_s + t_surr_opt_s + t_verify_s

    return OptComparisonResult(
        x_fem=x_fem.tolist(),
        x_surr=x_surr.tolist(),
        f_fem=f_fem,
        f_surr_pred=f_surr_pred,
        f_surr_verified=float(f_surr_ver),
        cons_fem_ok=cons_fem_ok,
        cons_surr_verified_ok=bool(cons_surr_ver_ok),
        n_fem_calls_direct=n_fem_calls,
        n_surr_calls=n_surr_calls,
        n_fem_calls_verify=1,
        t_direct_s=t_direct_s,
        t_surr_opt_s=t_surr_opt_s,
        t_verify_s=t_verify_s,
        t_offline_s=float(t_offline_s),
        end_to_end_speedup=t_direct_s / max(t_total_surr, 1e-9),
        opt_only_speedup=t_direct_s / max(t_surr_opt_s + t_verify_s, 1e-9),
        max_param_diff_pct=max_diff_pct,
        history_fem=hist_fem,
        history_surr=hist_surr,
        verified_metrics=dict(ver_metrics),
    )


def save_stage_p_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write Stage P JSON strictly in UTF-8 without BOM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_stage_p_doe_report(
    md_path: Path,
    *,
    bench_id: str,
    title: str,
    track_label: str,
    design_vars: list[DesignVarSpec],
    doe_summary: DOESummary,
    raw_rows: list[dict[str, Any]],
    png_rel_name: str,
    gate_status: str,
    notes: list[str] | None = None,
) -> Path:
    """Write standardized Report A (``*_doe_report.md``) in UTF-8 without BOM."""
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# [{bench_id}] {title} — Report A: 파라메트릭 DOE 비교 보고서",
        "",
        f"> **비교 트랙**: {track_label} | **Exit Gate**: `{gate_status}` | **출처**: 실측 FP64 솔버 (Zero-Mocking)",
        "",
        "## 1. 설계 변수 정의",
        "",
        "| 변수명 | 기호 | 단위 | 하한 | 상한 | 학습 매듭 안내 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in design_vars:
        lines.append(f"| {v.name} | `{v.symbol}` | {v.unit} | {v.lower:.4g} | {v.upper:.4g} | {v.train_note} |")
    lines.extend([
        "",
        "## 2. DOE 집계 정확도 · 순위 일치도 · 속도 요약",
        "",
        f"- **검증 샘플 수**: ID `{doe_summary.n_id}`점 / OOD `{doe_summary.n_ood}`점 (학습 매듭과 엄격 분리)",
        f"- **정확도**: ID 최대 `{doe_summary.id_max_rel_err_pct:.3f}%` (평균 `{doe_summary.id_mean_rel_err_pct:.3f}%`), OOD 최대 `{doe_summary.ood_max_rel_err_pct:.3f}%`, $R^2 = {doe_summary.r2_all:.6f}$",
        f"- **설계 순위 일치도**: Spearman $\\rho_s = {doe_summary.spearman_rho:.5f}$, Top-1 일치 `{'OK' if doe_summary.top1_hit else 'MISS'}`, Top-3 겹침 `{doe_summary.top3_overlap}/3`",
        f"- **연산 속도 & 경제성**: 단일 온라인 **`{doe_summary.online_speedup:.1f}×`** (`{doe_summary.t_pred_mean_ms:.3f} ms` vs FEM `{doe_summary.t_fem_mean_ms:.2f} ms`), 총 DOE 시간 `{doe_summary.total_surr_s:.3f}s` vs `{doe_summary.total_fem_s:.3f}s` (**`{doe_summary.total_speedup:.2f}×`**), 손익분기 $N_{{\\text{{be}}}} = {doe_summary.n_break_even:.0f}$",
        "",
        "## 3. 원시 물리량 1:1 대조표 (기준값 FEM vs HiDeNN vs 절대차 Δ)",
        "",
        *_format_raw_table_md(raw_rows),
        "",
        "## 4. 통합 4패널 비교 대시보드",
        "",
        f"![{bench_id} DOE & 최적화 대시보드]({png_rel_name})",
        "",
    ])
    if notes:
        lines.extend(["## 5. 해석 및 주의 사항", ""])
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def save_stage_p_opt_report(
    md_path: Path,
    *,
    bench_id: str,
    title: str,
    objective_desc: str,
    constraints_desc: str,
    design_vars: list[DesignVarSpec],
    opt_res: OptComparisonResult,
    raw_rows: list[dict[str, Any]],
    png_rel_name: str,
    gate_status: str,
    notes: list[str] | None = None,
) -> Path:
    """Write standardized Report B (``*_opt_report.md``) in UTF-8 without BOM."""
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# [{bench_id}] {title} — Report B: 파라메트릭 최적화 비교 보고서",
        "",
        f"> **목적함수**: {objective_desc} | **제약조건**: {constraints_desc} | **Exit Gate**: `{gate_status}`",
        "",
        "## 1. 최적 설계 변수 1:1 비교 (Direct FEM Opt vs HiDeNN-Accelerated Opt)",
        "",
        "| 설계 변수 | 단위 | Direct FEM 최적값 | HiDeNN 최적값 | 절대차 Δ |",
        "| --- | --- | --- | --- | --- |",
    ]
    for v, xf, xs in zip(design_vars, opt_res.x_fem, opt_res.x_surr):
        lines.append(f"| {v.name} (`{v.symbol}`) | {v.unit} | {xf:.5f} | {xs:.5f} | {xs - xf:+.5f} |")
    lines.extend([
        "",
        "## 2. 최적화 성능 · 호출 절감 · 최종 물리 검증",
        "",
        f"- **최적 목적값**: Direct FEM `{opt_res.f_fem:.5f}` vs HiDeNN 예측 `{opt_res.f_surr_pred:.5f}` → **FEM 최종 재검증 `{opt_res.f_surr_verified:.5f}`**",
        f"- **제약 만족 여부**: Direct FEM `{'PASS' if opt_res.cons_fem_ok else 'FAIL'}` / HiDeNN(최종 FEM 재검증) `{'PASS' if opt_res.cons_surr_verified_ok else 'FAIL'}`",
        f"- **FEM 호출 수**: Direct `{opt_res.n_fem_calls_direct}`회 vs HiDeNN(최종 검증만) `{opt_res.n_fem_calls_verify}`회 (서로게이트 `{opt_res.n_surr_calls}`회)",
        f"- **속도 비교**: 최적화 구간 전용 **`{opt_res.opt_only_speedup:.2f}×`** (`{opt_res.t_surr_opt_s + opt_res.t_verify_s:.3f}s` vs `{opt_res.t_direct_s:.3f}s`), 오프라인 포함 End-to-End **`{opt_res.end_to_end_speedup:.2f}×`**",
        f"- **최대 변수 편차 (정규화)**: `{opt_res.max_param_diff_pct:.3f}%`",
        "",
        "## 3. 최적해 원시 물리량 1:1 대조표 (재검증 기준)",
        "",
        *_format_raw_table_md(raw_rows),
        "",
        "## 4. 통합 4패널 비교 대시보드",
        "",
        f"![{bench_id} DOE & 최적화 대시보드]({png_rel_name})",
        "",
    ])
    if notes:
        lines.extend(["## 5. 해석 및 주의 사항", ""])
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def render_stage_p_dashboard(
    png_path: Path,
    *,
    title: str,
    records: list[DOEEvalRecord],
    doe_summary: DOESummary,
    opt_res: OptComparisonResult,
    metric_label: str,
    draw_geom_fn: Callable[[Any], None] | None = None,
) -> Path:
    """Render standardized 4-panel ``pasteljet`` dashboard PNG for Stage P examples."""
    setup_stage_p_matplotlib(9)
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.0, 8.2), dpi=130)
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # Panel 1: Geometry / physics preview
    if draw_geom_fn is not None:
        ax1 = fig.add_subplot(gs[0, 0], projection="3d")
        draw_geom_fn(ax1)
    else:
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.axis("off")
        ax1.text(0.5, 0.5, f"{title}\n(colormap: {DEFAULT_CMAP_NAME})", ha="center", va="center", fontsize=11)

    # Panel 2: DOE parity scatter (ID vs OOD)
    ax2 = fig.add_subplot(gs[0, 1])
    id_recs = [r for r in records if r.split.upper() == "ID"]
    ood_recs = [r for r in records if r.split.upper() != "ID"]
    if id_recs:
        ax2.scatter([r.ref_value for r in id_recs], [r.pred_value for r in id_recs], s=42, color="#2563eb", label=f"ID ({len(id_recs)})")
    if ood_recs:
        ax2.scatter([r.ref_value for r in ood_recs], [r.pred_value for r in ood_recs], s=55, marker="^", color="#ef4444", label=f"OOD ({len(ood_recs)})")
    all_v = [r.ref_value for r in records] + [r.pred_value for r in records]
    lo_v, hi_v = min(all_v), max(all_v)
    pad = 0.05 * max(hi_v - lo_v, 1e-6)
    ax2.plot([lo_v - pad, hi_v + pad], [lo_v - pad, hi_v + pad], "k--", linewidth=1.1, label="y = x (완벽 일치)")
    ax2.set_xlabel(f"FEM Ref — {metric_label}")
    ax2.set_ylabel(f"HiDeNN Pred — {metric_label}")
    ax2.set_title(f"② DOE Parity (R²={doe_summary.r2_all:.5f}, ρ_s={doe_summary.spearman_rho:.4f})")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    # Panel 3: Wall-clock comparison bars (DOE & Opt)
    ax3 = fig.add_subplot(gs[1, 0])
    cats = ["DOE\n(Direct FEM)", "DOE\n(Off + HiDeNN)", "Opt\n(Direct FEM)", "Opt\n(HiDeNN + 검증)"]
    vals = [
        doe_summary.total_fem_s,
        doe_summary.total_surr_s,
        opt_res.t_direct_s,
        opt_res.t_surr_opt_s + opt_res.t_verify_s,
    ]
    colors = ["#64748b", "#0ea5e9", "#475569", "#10b981"]
    ax3.bar(np.arange(4), vals, color=colors)
    ax3.set_xticks(np.arange(4), cats, fontsize=8.5)
    ax3.set_ylabel("소요 시간 (s)")
    ax3.set_title(f"③ 시간 비교 (온라인 {doe_summary.online_speedup:.1f}× / Opt {opt_res.opt_only_speedup:.1f}×)")
    ax3.grid(True, axis="y", alpha=0.3)

    # Panel 4: Optimization convergence history
    ax4 = fig.add_subplot(gs[1, 1])
    if opt_res.history_fem:
        ax4.plot(np.arange(1, len(opt_res.history_fem) + 1), opt_res.history_fem, "o-", markersize=3, label="Direct FEM SLSQP")
    if opt_res.history_surr:
        ax4.plot(np.arange(1, len(opt_res.history_surr) + 1), opt_res.history_surr, "--", linewidth=1.4, label="HiDeNN Surrogate SLSQP")
    ax4.axhline(opt_res.f_surr_verified, color="#10b981", linestyle=":", linewidth=1.4, label=f"최종 FEM 검증={opt_res.f_surr_verified:.4g}")
    ax4.set_xlabel("평가 횟수")
    ax4.set_ylabel("목적함수 값")
    ax4.set_title(f"④ 최적화 수렴 (변수 최대 편차 {opt_res.max_param_diff_pct:.2f}%)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.10)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    return png_path
