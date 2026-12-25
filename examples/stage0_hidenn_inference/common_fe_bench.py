"""Shared real-physics metrics, scorecard evaluator, JSON/MD writers, and plot helpers for Stage 0."""
from __future__ import annotations

import json
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu
from scipy.stats import spearmanr
from stage0_intent_catalog import STAGE0_INTENT_CATALOG, render_stage0_intent_markdown

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.visualization.benchmark_dashboard import configure_matplotlib_korean
from wht_hto.visualization.solid_voxel_plot import DEFAULT_CMAP_NAME, register_pasteljet_colormap

STAGE0_DEFAULT_OUT = Path(__file__).resolve().parents[2] / "outputs" / "stage0"


def setup_stage0_matplotlib(font_size: int = 9) -> str:
    """Configure Korean matplotlib fonts (9pt default) and register global pasteljet colormap."""
    import matplotlib.pyplot as plt

    register_pasteljet_colormap()
    font = configure_matplotlib_korean(font_size)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    return font


def make_raw_comparison_row(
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
    """Build a canonical 1:1 raw physical value comparison row strictly from real solver outputs.

    Args:
        item: Physical quantity description (Korean/symbol).
        unit: Physical unit string (e.g., ``"mm"``, ``"N·mm"``, ``"MPa"``, ``"Hz"``, ``"N"``).
        ref_label: Label identifying the reference solver/analytical solution.
        ref_val: Real FP64 reference value.
        test_label: Label identifying the evaluated track/method.
        test_val: Real FP64 evaluated value.
        cause: Concise physical or numerical explanation for the observed difference.
        fmt: Python format specifier used when rendering ``ref_val``, ``test_val``, and ``delta``.

    Returns:
        Dictionary containing exact FP64 raw values, signed ``delta``, ``rel_err_pct``, and ``accuracy_pct``.
    """
    ref_f = float(ref_val)
    test_f = float(test_val)
    if not (np.isfinite(ref_f) and np.isfinite(test_f)):
        raise ValueError(f"Non-finite raw comparison value for {item!r}: ref={ref_f}, test={test_f}")
    delta = test_f - ref_f
    denom = max(abs(ref_f), 1e-30)
    rel_err_pct = abs(delta) / denom * 100.0
    accuracy_pct = max(0.0, 100.0 - rel_err_pct)
    return {
        "item": str(item),
        "unit": str(unit),
        "ref_label": str(ref_label),
        "ref_val": ref_f,
        "test_label": str(test_label),
        "test_val": test_f,
        "delta": delta,
        "rel_err_pct": rel_err_pct,
        "accuracy_pct": accuracy_pct,
        "cause": str(cause),
        "fmt": str(fmt),
    }


def get_default_cmap_name() -> str:
    """Return global default colormap name (``pasteljet``)."""
    register_pasteljet_colormap()
    return DEFAULT_CMAP_NAME


def relative_l2_error(pred: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm error ``||pred - ref||_2 / max(||ref||_2, 1e-30)``."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    return float(np.linalg.norm(p - r) / max(float(np.linalg.norm(r)), 1e-30))


def max_abs_rel_error(pred: np.ndarray, ref: np.ndarray) -> float:
    """Return relative max-norm error ``max|pred - ref| / max(max|ref|, 1e-30)``."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    return float(np.max(np.abs(p - r)) / max(float(np.max(np.abs(r))), 1e-30))


def compliance_rel_error(c_pred: float, c_ref: float) -> float:
    """Return relative compliance error ``|c_pred - c_ref| / max(|c_ref|, 1e-30)``."""
    return float(abs(float(c_pred) - float(c_ref)) / max(abs(float(c_ref)), 1e-30))


def von_mises_metrics(vm_pred: np.ndarray, vm_ref: np.ndarray) -> dict[str, float]:
    """Compute P99, max, and relative L2 von Mises stress error metrics."""
    p = np.asarray(vm_pred, dtype=np.float64).ravel()
    r = np.asarray(vm_ref, dtype=np.float64).ravel()
    p99_p = float(np.percentile(p, 99.0))
    p99_r = float(np.percentile(r, 99.0))
    max_p = float(np.max(p))
    max_r = float(np.max(r))
    return {
        "p99_pred_mpa": p99_p,
        "p99_ref_mpa": p99_r,
        "p99_rel_err": float(abs(p99_p - p99_r) / max(abs(p99_r), 1e-30)),
        "max_pred_mpa": max_p,
        "max_ref_mpa": max_r,
        "max_rel_err": float(abs(max_p - max_r) / max(abs(max_r), 1e-30)),
        "field_rel_l2": relative_l2_error(p, r),
    }


def sensitivity_metrics(grad_pred: np.ndarray, grad_ref: np.ndarray) -> dict[str, float]:
    """Compute cosine similarity, relative L2 error, and top-10% magnitude Spearman correlation."""
    gp = np.asarray(grad_pred, dtype=np.float64).ravel()
    gr = np.asarray(grad_ref, dtype=np.float64).ravel()
    n_p = float(np.linalg.norm(gp))
    n_r = float(np.linalg.norm(gr))
    cos_sim = 0.0 if (n_p <= 1e-30 or n_r <= 1e-30) else float(np.dot(gp, gr) / (n_p * n_r))
    rel_l2 = relative_l2_error(gp, gr)
    k_top = max(5, int(np.ceil(0.10 * gr.size)))
    top_idx = np.argsort(-np.abs(gr))[:k_top]
    sp_res = spearmanr(gp[top_idx], gr[top_idx])
    sp_val = 0.0 if not np.isfinite(float(sp_res.statistic)) else float(sp_res.statistic)
    return {
        "cos_sim": cos_sim,
        "rel_l2": rel_l2,
        "spearman_top10": sp_val,
    }


def modal_mac(mode_a: np.ndarray, mode_b: np.ndarray) -> float:
    """Compute Modal Assurance Criterion ``|a^T b|^2 / ((a^T a)(b^T b))`` in ``[0, 1]``."""
    a = np.asarray(mode_a, dtype=np.float64).ravel()
    b = np.asarray(mode_b, dtype=np.float64).ravel()
    denom = float(np.dot(a, a) * np.dot(b, b))
    if denom <= 1e-30:
        return 0.0
    num = float(np.dot(a, b)) ** 2
    return float(np.clip(num / denom, 0.0, 1.0))


def measure_peak_memory_bytes(fn: Callable[[], Any]) -> tuple[Any, int]:
    """Execute ``fn()`` under ``tracemalloc`` and return ``(result, peak_bytes)``."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return out, int(peak)


def solve_fem_3d_static_ref(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    penal: float = 3.0,
) -> tuple[np.ndarray, float, int]:
    """Solve reference Full 3D H8 FEM static system returning ``(u_glob, compliance, sparse_bytes)``."""
    fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fd] = False
    free_dofs = np.flatnonzero(free_mask)
    k_glob = mesh.assemble_K(rho_3d, penal=penal).tocsc()
    sparse_bytes = int(k_glob.data.nbytes + k_glob.indices.nbytes + k_glob.indptr.nbytes)
    k_ff = k_glob[free_dofs][:, free_dofs].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = splu(k_ff).solve(np.asarray(f_glob, dtype=np.float64).ravel()[free_dofs])
    comp = float(np.asarray(f_glob, dtype=np.float64).ravel() @ u)
    return u, comp, sparse_bytes


def sparse_matrix_bytes(mat: Any) -> int:
    """Return total buffer bytes occupied by a SciPy sparse matrix."""
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def save_stage0_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write Stage 0 benchmark JSON strictly in UTF-8 without BOM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return path


def _escape_md_cell(val: Any) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ")


def save_stage0_markdown_report(
    path: Path,
    *,
    bench_id: str,
    title: str,
    subtitle: str,
    gate_status: str,
    summary_lines: list[str],
    table_headers: list[str],
    table_rows: list[list[Any]],
    figure_rel_paths: list[tuple[str, str]],
    notes: list[str] | None = None,
    extra_sections: list[tuple[str, str]] | None = None,
) -> Path:
    """Write a Korean Markdown visual comparison report strictly in UTF-8 without BOM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"# [{bench_id}] {title}",
        "",
        f"> **{subtitle}**  ",
        f"> **Exit Gate 판정**: `{gate_status}` | **출처**: 실측 솔버 실행 결과 (Zero-Mocking)",
        "",
    ]
    if bench_id in STAGE0_INTENT_CATALOG:
        lines.append(render_stage0_intent_markdown(bench_id).rstrip())
        lines.append("")
    lines.extend([
        "## 1. 핵심 요약",
        "",
    ])
    for s in summary_lines:
        lines.append(f"- {s}")
    lines.extend(["", "## 2. 시각적 비교 대시보드", ""])
    for caption, rel_png in figure_rel_paths:
        lines.append(f"### {caption}")
        lines.append("")
        lines.append(f"![{caption}]({rel_png})")
        lines.append("")
    lines.extend(["## 3. 정량 비교 결과표", ""])
    lines.append("| " + " | ".join(_escape_md_cell(h) for h in table_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(table_headers)) + " |")
    for row in table_rows:
        lines.append("| " + " | ".join(_escape_md_cell(c) for c in row) + " |")
    lines.append("")
    if extra_sections:
        for heading, body in extra_sections:
            lines.extend([f"## {heading}", "", body.strip(), ""])
    if notes:
        lines.extend(["## 4. 해석 및 주의 사항", ""])
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def evaluate_stage0_exit_gate(category: str, metrics: dict[str, float]) -> str:
    """Evaluate canonical Stage 0 Go / Conditional-Go / No-Go Exit Gate thresholds.

    Matches `docs/MASTER_PLAN_PRD_TDD.md` §4.5 and `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md` §4.
    """
    cat = category.lower()
    if cat == "static":
        u_l2 = metrics.get("u_rel_l2", 0.0)
        u_max = metrics.get("u_max_rel", 0.0)
        c_err = metrics.get("c_rel_err", 0.0)
        if u_l2 <= 0.01 and u_max <= 0.02 and c_err <= 0.01:
            return "Go"
        if u_l2 <= 0.05 and u_max <= 0.08 and c_err <= 0.05:
            return "Conditional-Go"
        return "No-Go"

    if cat == "stress":
        p99 = metrics.get("p99_rel_err", 0.0)
        mx = metrics.get("max_rel_err", 0.0)
        if p99 <= 0.03 and mx <= 0.05:
            return "Go"
        if p99 <= 0.10 and mx <= 0.15:
            return "Conditional-Go"
        return "No-Go"

    if cat == "sensitivity":
        cos_s = metrics.get("cos_sim", 0.0)
        rel_l2 = metrics.get("rel_l2", 1.0)
        sp = metrics.get("spearman_top10", 0.0)
        if cos_s >= 0.995 and rel_l2 <= 0.05 and sp >= 0.98:
            return "Go"
        if cos_s >= 0.97 and rel_l2 <= 0.15:
            return "Conditional-Go"
        return "No-Go"

    if cat == "modal":
        f1 = metrics.get("f1_rel_err", 1.0)
        f23 = metrics.get("f23_rel_err", 0.0)
        mac = metrics.get("mac_min", 1.0)
        if f1 <= 0.01 and f23 <= 0.02 and mac >= 0.98:
            return "Go"
        if f1 <= 0.03 and f23 <= 0.05 and mac >= 0.93:
            return "Conditional-Go"
        return "No-Go"

    if cat == "transient":
        e_err = metrics.get("energy_rel_err", 1.0)
        p_err = metrics.get("peak_disp_rel_err", 1.0)
        t_steps = metrics.get("peak_step_diff", 0.0)
        if e_err <= 0.01 and p_err <= 0.02 and t_steps <= 1.0:
            return "Go"
        if e_err <= 0.05 and p_err <= 0.06 and t_steps <= 3.0:
            return "Conditional-Go"
        return "No-Go"

    if cat == "parametric_1d":
        id_err = metrics.get("id_u_rel_l2", 1.0)
        ood_err = metrics.get("ood_u_rel_l2", 0.0)
        speedup = metrics.get("speedup", 1.0)
        n_be = metrics.get("n_be", float("inf"))
        if id_err <= 0.01 and ood_err <= 0.05 and speedup >= 20.0 and n_be <= 15.0:
            return "Go"
        if id_err <= 0.03 and speedup >= 5.0 and n_be <= 50.0:
            return "Conditional-Go"
        return "No-Go"

    if cat == "to_loop":
        iou = metrics.get("iou", 0.0)
        c_kr = metrics.get("c_kr_rel_err", 1.0)
        conn_ok = bool(metrics.get("connected_26", False))
        if conn_ok and iou >= 0.90 and c_kr <= 0.02:
            return "Go"
        if conn_ok and iou >= 0.80 and c_kr <= 0.08:
            return "Conditional-Go"
        return "No-Go"

    raise ValueError(f"Unknown Stage 0 gate category={category!r}.")


def worst_gate_status(statuses: list[str]) -> str:
    """Aggregate multiple gate verdicts returning the most conservative status."""
    rank = {"Go": 0, "Conditional-Go": 1, "No-Go": 2}
    if not statuses:
        return "No-Go"
    return max(statuses, key=lambda s: rank.get(s, 2))
