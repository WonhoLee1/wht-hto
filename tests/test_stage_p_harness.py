"""Unit tests for Stage P shared mechanical design DOE & optimization harness."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_STAGE_P_DIR = Path(__file__).resolve().parents[1] / "examples" / "stage_p_mechanical_doe_opt"
if str(_STAGE_P_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE_P_DIR))

from common_mech_doe import (
    DesignVarSpec,
    DOEEvalRecord,
    classify_stage_p_gate,
    evaluate_doe_metrics,
    generate_doe_points,
    make_raw_diff_row,
    render_stage_p_dashboard,
    run_parametric_opt_comparison,
    save_stage_p_doe_report,
    save_stage_p_opt_report,
)


def test_stage_p_harness_doe_opt_and_dual_reports(tmp_path: Path) -> None:
    """Exercise deterministic DOE sampling, SLSQP opt parity, and BOM-free dual reports."""
    bounds = [(0.8, 1.2), (0.7, 1.3)]
    id_pts, ood_pts = generate_doe_points(bounds, n_id=12, include_ood=True)
    assert id_pts.shape == (12, 2)
    assert ood_pts.shape == (4, 2)
    assert np.all(id_pts[:, 0] > 0.8) and np.all(id_pts[:, 0] < 1.2)
    assert np.any(ood_pts[:, 0] < 0.8) and np.any(ood_pts[:, 0] > 1.2)

    # Real analytic Euler-Bernoulli cantilever beam sizing: w = P*L^3 / (3*E*b*h^3/12), mass ~ L*b*h
    p_n, e_mpa, l0, b0, h0, w_allow = 1000.0, 70_000.0, 200.0, 30.0, 40.0, 0.25

    def _beam_eval(x: np.ndarray) -> tuple[float, float]:
        sx, sh = float(x[0]), float(x[1])
        length, height = l0 * sx, h0 * sh
        iy = b0 * (height**3) / 12.0
        w_tip = p_n * (length**3) / (3.0 * e_mpa * iy)
        mass = length * b0 * height * 2.7e-3
        return mass, w_tip

    records = [
        DOEEvalRecord(
            sample_id=f"ID_{i}",
            split="ID",
            params=pt.tolist(),
            ref_value=_beam_eval(pt)[1],
            pred_value=_beam_eval(pt)[1] * 1.001,
            t_fem_ms=10.0,
            t_pred_ms=0.2,
        )
        for i, pt in enumerate(id_pts)
    ]
    doe_sum = evaluate_doe_metrics(records, t_offline_s=0.05)
    assert doe_sum.r2_all > 0.9999
    assert doe_sum.spearman_rho > 0.999
    assert doe_sum.top1_hit is True
    assert doe_sum.online_speedup == pytest.approx(50.0, rel=1e-12)

    opt_res = run_parametric_opt_comparison(
        obj_fem=lambda x: _beam_eval(x)[0],
        cons_fem=lambda x: np.array([w_allow - _beam_eval(x)[1]]),
        obj_surr=lambda x: _beam_eval(x)[0],
        cons_surr=lambda x: np.array([w_allow - _beam_eval(x)[1] * 1.001]),
        bounds=bounds,
        x0=np.array([1.0, 1.0]),
        verify_fn=lambda x: (_beam_eval(x)[0], _beam_eval(x)[1] <= w_allow + 1e-4, {"w_tip": _beam_eval(x)[1]}),
        t_offline_s=0.02,
    )
    assert opt_res.cons_fem_ok and opt_res.cons_surr_verified_ok
    assert opt_res.max_param_diff_pct < 1.0

    dvars = [
        DesignVarSpec("길이 스케일", "s_x", "-", 0.8, 1.2, "5매듭"),
        DesignVarSpec("높이 스케일", "s_h", "-", 0.7, 1.3, "5매듭"),
    ]
    raw_rows = [make_raw_diff_row("끝단 처짐 w", "mm", "Ref", records[0].ref_value, "Test", records[0].pred_value, "검증")]
    png_p = render_stage_p_dashboard(tmp_path / "p00.png", title="P00 Test", records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="w (mm)")
    doe_md = save_stage_p_doe_report(
        tmp_path / "p00_doe.md", bench_id="P00", title="테스트 빔", track_label="Test",
        design_vars=dvars, doe_summary=doe_sum, raw_rows=raw_rows, png_rel_name=png_p.name, gate_status="Go",
    )
    opt_md = save_stage_p_opt_report(
        tmp_path / "p00_opt.md", bench_id="P00", title="테스트 빔", objective_desc="최소 질량",
        constraints_desc="w <= 0.25 mm", design_vars=dvars, opt_res=opt_res, raw_rows=raw_rows, png_rel_name=png_p.name, gate_status="Go",
    )
    for f in (png_p, doe_md, opt_md):
        assert f.exists() and not f.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "Report A: 파라메트릭 DOE 비교 보고서" in doe_md.read_text(encoding="utf-8")
    assert "Report B: 파라메트릭 최적화 비교 보고서" in opt_md.read_text(encoding="utf-8")
    gates = classify_stage_p_gate(doe_sum, opt_res)
    assert gates["accuracy_opt_gate"] == "Go"
    assert gates["overall_gate"] == "Go"


def test_stage_p_suite_artifacts_integrity() -> None:
    """Verify all 12 Stage P benchmark JSON/MD/PNG outputs and master scorecard are valid and BOM-free."""
    import json
    import math

    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "stage_p"
    sc_path = out_dir / "stage_p_scorecard.json"
    if not sc_path.exists():
        pytest.skip("outputs/stage_p/stage_p_scorecard.json not generated yet.")

    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    assert sc["n_benchmarks"] == 12
    assert len(sc["benchmarks"]) == 12
    for fname in ("stage_p_scorecard.json", "stage_p_scorecard.md", "stage_p_scorecard.png"):
        p = out_dir / fname
        assert p.exists() and not p.read_bytes().startswith(b"\xef\xbb\xbf")

    for b in sc["benchmarks"]:
        art = b["artifacts"]
        for key in ("json", "png", "doe_md", "opt_md"):
            fp = out_dir / art[key]
            assert fp.exists(), f"Missing Stage P artifact {fp}"
            assert not fp.read_bytes().startswith(b"\xef\xbb\xbf"), f"Unexpected BOM in {fp}"
        assert len(b["raw_doe_rows"]) >= 3
        assert len(b["raw_opt_rows"]) >= 2
        for row in b["raw_doe_rows"] + b["raw_opt_rows"]:
            assert math.isfinite(float(row["ref_val"]))
            assert math.isfinite(float(row["test_val"]))
            assert math.isfinite(float(row["delta"]))
        assert b["opt_summary"]["cons_surr_verified_ok"] is True
        assert math.isfinite(float(b["doe_summary"]["r2_all"]))
