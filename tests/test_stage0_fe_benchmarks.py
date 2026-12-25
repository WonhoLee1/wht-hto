"""Regression & artifact-integrity tests for Stage 0 (H01~H10) FE inference benchmark suite."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

_STAGE0_DIR = Path(__file__).resolve().parents[1] / "examples" / "stage0_hidenn_inference"
if str(_STAGE0_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE0_DIR))

from common_fe_bench import (
    compliance_rel_error,
    evaluate_stage0_exit_gate,
    max_abs_rel_error,
    modal_mac,
    relative_l2_error,
    save_stage0_json,
    save_stage0_markdown_report,
    sensitivity_metrics,
    von_mises_metrics,
    worst_gate_status,
)


def test_stage0_common_metrics_and_exit_gates(tmp_path: Path) -> None:
    """Verify exact Stage 0 metric formulas, exit-gate thresholds, and BOM-free JSON/MD writers."""
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    assert relative_l2_error(a, a) == 0.0
    assert max_abs_rel_error(a, a) == 0.0
    assert compliance_rel_error(100.0, 100.0) == 0.0
    assert modal_mac(a, 2.5 * a) == pytest.approx(1.0, abs=1e-12)

    s_met = sensitivity_metrics(a, 1.5 * a)
    assert s_met["cos_sim"] == pytest.approx(1.0, abs=1e-12)
    assert s_met["spearman_top10"] == pytest.approx(1.0, abs=1e-12)

    vm_met = von_mises_metrics(a, a * 1.01)
    assert vm_met["p99_rel_err"] == pytest.approx(0.01, abs=1e-4)

    assert evaluate_stage0_exit_gate("static", {"u_rel_l2": 0.005, "u_max_rel": 0.01, "c_rel_err": 0.005}) == "Go"
    assert evaluate_stage0_exit_gate("static", {"u_rel_l2": 0.03, "u_max_rel": 0.05, "c_rel_err": 0.02}) == "Conditional-Go"
    assert evaluate_stage0_exit_gate("static", {"u_rel_l2": 0.09, "u_max_rel": 0.12, "c_rel_err": 0.08}) == "No-Go"
    assert evaluate_stage0_exit_gate("sensitivity", {"cos_sim": 0.998, "rel_l2": 0.02, "spearman_top10": 0.99}) == "Go"
    assert evaluate_stage0_exit_gate("sensitivity", {"cos_sim": 0.95, "rel_l2": 0.20, "spearman_top10": 0.80}) == "No-Go"
    assert evaluate_stage0_exit_gate("to_loop", {"iou": 0.92, "c_kr_rel_err": 0.01, "connected_26": True}) == "Go"
    assert evaluate_stage0_exit_gate("to_loop", {"iou": 0.95, "c_kr_rel_err": 0.00, "connected_26": False}) == "No-Go"
    assert worst_gate_status(["Go", "Conditional-Go", "Go"]) == "Conditional-Go"

    jp = save_stage0_json(tmp_path / "m.json", {"bench_id": "T", "한글": True})
    assert not jp.read_bytes().startswith(b"\xef\xbb\xbf")
    mp = save_stage0_markdown_report(
        tmp_path / "m.md",
        bench_id="T",
        title="테스트",
        subtitle="부제",
        gate_status="Go",
        summary_lines=["요약"],
        table_headers=["A", "B"],
        table_rows=[["1", "2"]],
        figure_rel_paths=[("그림", "m.png")],
    )
    assert not mp.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "![그림](m.png)" in mp.read_text(encoding="utf-8")


def test_stage0_generated_artifacts_png_md_json() -> None:
    """Verify all 10 Stage 0 reports + scorecard exist with valid PNGs, BOM-free MD/JSON, and live links."""
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "outputs" / "stage0"
    if not (out_dir / "stage0_scorecard.json").exists():
        pytest.skip("outputs/stage0/ not generated yet.")

    slugs = [
        "h01_patch_and_beam_scaling",
        "h02_high_contrast_sensitivity",
        "h03_nonplanar_bc_and_lbracket",
        "h04_unstructured_and_radaptivity",
        "h05_modal_1d_td_vs_kratos",
        "h06_spacetime_pgd_vs_kratos",
        "h07_param_1d_material_inn_td",
        "h08_param_1d_geometry_morphing",
        "h09_param_1d_load_and_frf_sweep",
        "h10_to_loop_surrogate_gate",
        "h11_cooks_membrane_and_twisted_beam",
        "h12_lame_3d_cylinder_exact",
        "h13_thin_plate_and_incompressible_locking",
        "h14_param_2d_inn_vs_5d_apriori",
        "h15_track_d_hub_parametric_sweep",
        "h16_track_e_greedy_rb_vs_uniform",
        "h17_to_acceleration_3layer",
        "stage0_scorecard",
    ]
    img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    for slug in slugs:
        jp = out_dir / f"{slug}.json"
        pp = out_dir / f"{slug}.png"
        mp = out_dir / f"{slug}.md"
        assert jp.exists() and not jp.read_bytes().startswith(b"\xef\xbb\xbf"), f"Missing/BOM JSON: {jp}"
        assert pp.exists() and pp.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and pp.stat().st_size > 10_000, f"Invalid PNG: {pp}"
        assert mp.exists() and not mp.read_bytes().startswith(b"\xef\xbb\xbf"), f"Missing/BOM MD: {mp}"
        md_text = mp.read_text(encoding="utf-8")
        refs = img_re.findall(md_text)
        assert refs, f"No embedded PNG image in {mp}"
        for ref in refs:
            assert (out_dir / ref).exists(), f"Broken PNG link {ref!r} in {mp}"
        if slug != "stage0_scorecard":
            import json

            jdata = json.loads(jp.read_text(encoding="utf-8"))
            raw_rows = jdata.get("raw_comparisons")
            assert isinstance(raw_rows, list) and len(raw_rows) >= 4, f"Missing raw_comparisons in {jp}"
            for r in raw_rows:
                for k in ("ref_val", "test_val", "delta", "rel_err_pct", "accuracy_pct"):
                    assert np.isfinite(float(r[k])), f"Non-finite {k} in {jp}: {r}"
                for k in ("item", "ref_label", "test_label", "cause"):
                    assert str(r.get(k, "")).strip(), f"Empty {k} in {jp}: {r}"
            assert "## 3-0. 원시 물리량 1:1 대조표" in md_text, f"Missing raw comparison table in {mp}"

    h15_html = out_dir / "h15_track_d_sweep_guide.html"
    assert h15_html.exists()
    assert "원시 물리량 1:1 대조표" in h15_html.read_text(encoding="utf-8")


@pytest.mark.kratos
def test_stage0_h01_patch_test_kratos_parity() -> None:
    """Verify H01 3D patch test and Kratos static parity via real solver execution."""
    import h01_patch_and_beam_scaling as h01

    p = h01._run_patch_test()
    assert p["fem_u_rel_l2"] < 1e-12
    assert p["track_a_pcg_p1_u_rel_l2"] < 1e-10
    assert p["track_a_pcg_p2_u_rel_l2"] < 1e-10
