"""Tests for WHT-HTO Studio v4.6: standalone static/dynamic analysis, A01~A05, A/B compare, health/reports & importmap."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from app.server import (
    AnalysisCompareRequest,
    StandaloneAnalysisRequest,
    get_analysis_models,
    get_models,
    get_portal_reports,
    health_check,
    run_analysis_compare_endpoint,
    run_standalone_analysis_endpoint,
)
from wht_hto.examples_catalog import preview_model_geometry


def test_analysis_models_catalog_and_previews() -> None:
    """Verify A01~A05 dedicated 3D analysis models produce valid voided previews while M01~M14 stay at 14."""
    models_resp = get_models()
    assert len(models_resp["models"]) == 14
    assert len(models_resp["analysis_models"]) == 5

    ana_only = get_analysis_models()["analysis_models"]
    ids = [m["id"] for m in ana_only]
    assert ids == ["A01", "A02", "A03", "A04", "A05"]

    for m in ana_only:
        mid = m["id"]
        # Use modest resolution for fast preview verification
        nx = max(8, min(14, int(m["nx"] * 0.6)))
        ny = max(4, min(6, int(m["ny"] * 0.75)))
        nz = max(6, min(12, int(m["nz"] * 0.6)))
        prev = preview_model_geometry(mid, nx=nx, ny=ny, nz=nz)
        total = nx * ny * nz
        assert 0 < len(prev["voxels"]) < total, f"{mid} should have real void cutouts"
        assert len(prev["fixed_points"]) >= 2, f"{mid} missing fixed points"
        assert len(prev["load_points"]) >= 2, f"{mid} missing load points"
        assert prev["metrics"]["mass_g"] > 0.0


def test_standalone_static_analysis_fem_vs_pcg_on_lbracket() -> None:
    """Verify standalone static analysis & vs_fem comparison on A01 ribbed L-bracket."""
    res = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01",
            analysis_type="static",
            nx=10,
            ny=4,
            nz=10,
            solver_mode="track_fem",
        )
    )
    assert res["is_standalone_analysis"] is True
    assert len(res["audit_checks"]) == 5
    assert res["metrics"]["compliance_Nmm"] > 0.0
    assert res["metrics"]["max_disp_mm"] > 0.0
    assert res["metrics"]["vm_p99_mpa"] > 0.0
    assert res["metrics"]["bc_leakage"] == 0.0
    assert "vm_norm" in res["voxels"][0] and "disp_norm" in res["voxels"][0]

    # Compare FEM vs PCG vs +ITD vs TD-Balanced on A01
    cmp_out = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A01",
            analysis_type="static",
            compare_mode="vs_fem",
            algorithms=["track_fem", "track_a_pcg", "track_a_pcg_itd", "track_a_td_balanced"],
            nx=10,
            ny=4,
            nz=10,
            preconditioner="block_jacobi",
        )
    )
    by_k = {r["track_key"]: r for r in cmp_out["results"]}
    assert list(by_k.keys()) == ["track_fem", "track_a_pcg", "track_a_pcg_itd", "track_a_td_balanced"]
    assert by_k["track_a_pcg"]["u_rel_l2_pct"] < 0.1
    assert by_k["track_a_pcg_itd"]["u_rel_l2_pct"] < 0.1
    assert by_k["track_a_pcg_itd"]["bc_leakage"] == 0.0
    assert by_k["track_a_pcg"]["k_mem_mb"] == 0.0
    assert by_k["track_a_td_balanced"]["k_mem_mb"] == 0.0
    assert by_k["track_a_td_balanced"]["compliance_Nmm"] > 0.0


def test_standalone_static_spcd_analysis() -> None:
    """Verify SPCD enforced-displacement standalone static analysis on A02 holed plate."""
    res = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A02",
            analysis_type="static",
            nx=10,
            ny=4,
            nz=6,
            solver_mode="track_fem",
            static_loadcases=[
                {
                    "name": "SPCD-1",
                    "weight": 1.0,
                    "bc_type": "displacement",
                    "disp_mm": [0.5, 0.0, -0.2],
                    "rot_deg": [0.0, 0.0, 0.0],
                }
            ],
        )
    )
    assert len(res["audit_checks"]) == 5
    assert res["metrics"]["max_disp_mm"] >= 0.45
    assert res["metrics"]["vm_p99_mpa"] > 0.0
    assert res["metrics"]["bc_leakage"] == 0.0


def test_standalone_dynamic_analysis_and_comparison() -> None:
    """Verify standalone dynamic analysis & FEM vs CMS vs 1D-TD modal vs ESL vs ST-PGD on A05."""
    short_pulse = [
        {
            "t": float(k) * 0.004,
            "Fx": -400.0 * np.sin(np.pi * k / 16.0) if k <= 16 else 0.0,
            "Fy": 0.0,
            "Fz": -800.0 * np.sin(np.pi * k / 16.0) if k <= 16 else 0.0,
            "Mx": 0.0,
            "My": 0.0,
            "Mz": 0.0,
        }
        for k in range(33)
    ]
    res = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A05",
            analysis_type="dynamic",
            nx=10,
            ny=4,
            nz=4,
            dynamic_algo="dyn_fem_modal",
            custom_table=short_pulse,
            damping_zeta=0.03,
            n_modes=4,
        )
    )
    assert res["metrics"]["f1_hz"] > 0.0
    assert len(res["audit_checks"]) == 5
    assert "dynamic_response" in res and len(res["dynamic_response"]["t_ms"]) == 33

    cmp_d = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A05",
            analysis_type="dynamic",
            compare_mode="vs_fem",
            algorithms=["dyn_fem_modal", "dyn_cms", "dyn_td_modal", "dyn_esl_peak", "dyn_spacetime_pgd"],
            nx=10,
            ny=4,
            nz=4,
            custom_table=short_pulse,
            damping_zeta=0.03,
            n_modes=4,
        )
    )
    by_k = {r["track_key"]: r for r in cmp_d["results"]}
    assert set(by_k.keys()) == {"dyn_fem_modal", "dyn_cms", "dyn_td_modal", "dyn_esl_peak", "dyn_spacetime_pgd"}
    f1_fem = by_k["dyn_fem_modal"]["f1_hz"]
    f1_cms = by_k["dyn_cms"]["f1_hz"]
    assert f1_fem > 0.0 and f1_cms > 0.0
    assert abs(f1_cms - f1_fem) / f1_fem < 0.05
    assert by_k["dyn_td_modal"]["k_mem_mb"] == 0.0
    assert by_k["dyn_spacetime_pgd"]["k_mem_mb"] == 0.0
    assert "dynamic_response" in cmp_d and len(cmp_d["dynamic_response"]["series"]) == 5


def test_pairwise_ab_comparison_and_diff_field() -> None:
    """Verify non-FEM 1:1 pair_ab comparison returns pairwise_summary and |B-A| diff_viewer_payload."""
    out = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A03",
            analysis_type="static",
            compare_mode="pair_ab",
            algo_a="track_a_pcg",
            algo_b="track_a_pcg_itd",
            nx=10,
            ny=4,
            nz=4,
        )
    )
    assert out["compare_mode"] == "pair_ab"
    assert [r["track_key"] for r in out["results"]] == ["track_a_pcg", "track_a_pcg_itd"]
    ps = out["pairwise_summary"]
    assert ps["algo_a"] == "track_a_pcg"
    assert ps["algo_b"] == "track_a_pcg_itd"
    assert ps["u_diff_l2_pct"] < 0.1
    assert "diff_viewer_payload" in out
    dvp = out["diff_viewer_payload"]
    assert dvp["analysis_type"] == "diff_field"
    assert len(dvp["voxels"]) > 0
    assert len(dvp["audit_checks"]) == 5


def test_health_portal_reports_and_importmap_integrity() -> None:
    """Verify /api/health, /api/portal/reports (>=60 HTML), and every importmap target exists on disk."""
    hc = health_check()
    assert hc["status"] == "ok"
    assert hc["backend"] == "fastapi"

    rep = get_portal_reports()
    assert rep["count"] >= 60
    assert len(rep["reports"]) == rep["count"]
    assert all(r["url"].startswith("/portal/") for r in rep["reports"])

    static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<script\s+type="importmap">\s*(\{.*?\})\s*</script>', html, flags=re.DOTALL)
    assert m is not None, "Missing importmap in index.html"
    importmap = json.loads(m.group(1))["imports"]

    # Resolve every bare import in viewer3d.js against the importmap and verify real files exist!
    viewer_js = (static_dir / "js" / "viewer3d.js").read_text(encoding="utf-8")
    imports = re.findall(r'from\s+["\']([^"\']+)["\']', viewer_js)
    assert len(imports) >= 2
    for spec in imports:
        resolved = None
        if spec in importmap:
            resolved = importmap[spec]
        else:
            # Longest prefix match per browser importmap specification
            prefixes = sorted((k for k in importmap if k.endswith("/") and spec.startswith(k)), key=len, reverse=True)
            if prefixes:
                resolved = importmap[prefixes[0]] + spec[len(prefixes[0]):]
        assert resolved is not None, f"Unmapped import specifier in viewer3d.js: {spec}"
        target = (static_dir / resolved.lstrip("./")).resolve()
        assert target.exists(), f"Import specifier {spec!r} resolved to missing file: {target}"


if __name__ == "__main__":
    test_analysis_models_catalog_and_previews()
    test_standalone_static_analysis_fem_vs_pcg_on_lbracket()
    test_standalone_static_spcd_analysis()
    test_standalone_dynamic_analysis_and_comparison()
    test_pairwise_ab_comparison_and_diff_field()
    test_health_portal_reports_and_importmap_integrity()
    print("All standalone analysis tests passed.")
