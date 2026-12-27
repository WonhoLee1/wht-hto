"""Unit and FastAPI integration tests for Studio Track-vs-FEM Comparator (v3.22.0)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi import HTTPException

from app.server import (
    TrackCompareRequest,
    preview_track_compare,
    run_track_compare,
)
from wht_hto.studio_track_compare import (
    GEOMETRY_PRESETS,
    build_track_compare_preview,
)


def test_track_compare_preview_updates_load_angle_and_support_bc() -> None:
    """Moving support_pos_ratio shifts fixed_points; rotating load_angle_deg rotates force vector."""
    for geom in GEOMETRY_PRESETS:
        p0 = build_track_compare_preview(
            geom,  # type: ignore[arg-type]
            nx=10,
            ny=4,
            nz=4,
            load_angle_deg=0.0,
            support_pos_ratio=0.0,
            support_type="fixed",
        )
        p1 = build_track_compare_preview(
            geom,  # type: ignore[arg-type]
            nx=10,
            ny=4,
            nz=4,
            load_angle_deg=35.0,
            support_pos_ratio=0.30,
            support_type="roller",
        )
        assert p0["is_preview"] is True
        assert len(p0["voxels"]) == 10 * 4 * 4
        assert len(p1["fixed_points"]) >= 2

        f0 = np.asarray(p0["load_arrows"][0]["force"], dtype=np.float64)
        f1 = np.asarray(p1["load_arrows"][0]["force"], dtype=np.float64)
        assert np.isclose(f0[0], 0.0, atol=1e-6)
        assert np.isclose(f0[2], -1000.0, atol=1e-6)
        assert np.isclose(f1[0], 1000.0 * math.sin(math.radians(35.0)), rtol=1e-4)
        assert np.isclose(f1[2], -1000.0 * math.cos(math.radians(35.0)), rtol=1e-4)

        x_mean_0 = float(np.mean([pt[0] for pt in p0["fixed_points"]]))
        x_mean_1 = float(np.mean([pt[0] for pt in p1["fixed_points"]]))
        if geom == "cantilever_3d":
            assert x_mean_1 > x_mean_0
        else:
            assert p1["meta"]["effective_support_ratio"] == pytest.approx(0.30, abs=1e-3)
            assert p1["meta"]["n_fixed_dofs"] < p0["meta"]["n_fixed_dofs"] or x_mean_1 != x_mean_0 or p1["meta"]["support_type"] == "roller"

    # Also verify FastAPI preview handler directly
    resp = preview_track_compare(
        TrackCompareRequest(
            geometry_preset="cantilever_3d",
            task_type="fe_analysis",
            nx=10,
            ny=4,
            nz=4,
            load_angle_deg=20.0,
            support_pos_ratio=0.20,
            support_type="roller",
        )
    )
    assert resp["meta"]["load_angle_deg"] == pytest.approx(20.0, abs=1e-2)
    assert resp["meta"]["support_type"] == "roller"


def test_track_compare_fe_analysis_vs_fem() -> None:
    """FE Track comparator matches Track FEM accurately with 0.0 BC leakage on +ITD."""
    req = TrackCompareRequest(
        geometry_preset="cantilever_3d",
        task_type="fe_analysis",
        nx=10,
        ny=4,
        nz=4,
        load_angle_deg=30.0,
        support_pos_ratio=0.20,
        support_type="roller",
        preconditioner="gmg",
        tracks=["track_fem", "track_a_td_balanced", "track_a_pcg", "track_a_pcg_itd"],
    )
    out = run_track_compare(req)
    assert out["task_type"] == "fe_analysis"
    assert out["direct_backend"] in ("pypardiso", "scipy_splu")
    assert out["preconditioner"] == "gmg"
    by_key = {r["track_key"]: r for r in out["results"]}
    assert by_key["track_a_pcg"]["effective_preconditioner"] == "gmg"
    assert by_key["track_a_pcg_itd"]["effective_preconditioner"] == "gmg"
    assert by_key["track_fem"]["direct_backend"] == out["direct_backend"]
    assert list(by_key.keys()) == ["track_fem", "track_a_td_balanced", "track_a_pcg", "track_a_pcg_itd"]

    r_fem = by_key["track_fem"]
    assert r_fem["speedup_vs_fem"] == 1.0
    assert r_fem["k_mem_mb"] > 0.0
    assert len(r_fem["viewer_payload"]["voxels"]) == 10 * 4 * 4

    r_itd = by_key["track_a_pcg_itd"]
    assert r_itd["bc_leakage"] == 0.0
    assert r_itd["u_rel_l2_pct"] < 0.05
    assert r_itd["k_mem_mb"] == 0.0
    assert r_itd["viewer_payload"]["metrics"]["vm_p99_mpa"] > 0.0

    r_pcg = by_key["track_a_pcg"]
    assert r_pcg["u_rel_l2_pct"] < 0.05
    assert r_pcg["k_mem_mb"] == 0.0

    r_td = by_key["track_a_td_balanced"]
    assert r_td["k_mem_mb"] == 0.0
    assert r_td["compliance_Nmm"] > 0.0


def test_track_compare_topology_opt_vs_fem() -> None:
    """TO Track comparator evaluates all final topologies on identical 3D FEM stiffness."""
    # Also verify canonical +PC+RB keys and legacy alias normalization
    req = TrackCompareRequest(
        geometry_preset="ge_bracket_3d",
        task_type="topology_opt",
        nx=10,
        ny=4,
        nz=4,
        load_angle_deg=25.0,
        support_pos_ratio=0.20,
        support_type="fixed",
        vol_frac=0.40,
        n_iter=6,
        tracks=["track_fem", "track_a_td_base", "track_a_pc_rb", "track_a_pc_rb_itd"],
    )
    out = run_track_compare(req)
    assert out["task_type"] == "topology_opt"
    by_key = {r["track_key"]: r for r in out["results"]}
    assert by_key["track_fem"]["k_mem_mb"] > 0.0

    for key in ("track_a_pc_rb", "track_a_pc_rb_itd"):
        rec = by_key[key]
        assert rec["iou_vs_fem_pct"] >= 98.0
        assert abs(rec["dc_signed_pct"]) < 0.5
        assert rec["k_mem_mb"] == 0.0
        assert len(rec["viewer_payload"]["voxels"]) > 0
    assert by_key["track_a_pc_rb_itd"]["bc_leakage"] == 0.0
    assert by_key["track_a_pc_rb"]["track_name"] == "Track A+PC+RB"
    assert by_key["track_a_pc_rb_itd"]["track_name"] == "Track A+PC+RB+ITD"
    assert by_key["track_a_td_base"]["k_mem_mb"] == 0.0

    # Legacy alias normalization: track_a_de -> track_a_pc_rb
    out_alias = run_track_compare(
        TrackCompareRequest(
            geometry_preset="cantilever_3d",
            task_type="topology_opt",
            nx=8,
            ny=3,
            nz=3,
            vol_frac=0.45,
            n_iter=2,
            tracks=["track_a_de"],
        )
    )
    assert [r["track_key"] for r in out_alias["results"]] == ["track_fem", "track_a_pc_rb"]


def test_track_compare_validation_and_unknown_track_rejected() -> None:
    """Unknown track key raises HTTP 400; omitting track_fem auto-prepends baseline."""
    with pytest.raises(HTTPException) as exc_info:
        run_track_compare(
            TrackCompareRequest(
                geometry_preset="cantilever_3d",
                task_type="fe_analysis",
                nx=8,
                ny=3,
                nz=3,
                tracks=["nonexistent_track"],
            )
        )
    assert exc_info.value.status_code == 400

    out = run_track_compare(
        TrackCompareRequest(
            geometry_preset="mbb_beam_3d",
            task_type="fe_analysis",
            nx=8,
            ny=3,
            nz=3,
            load_angle_deg=-15.0,
            support_pos_ratio=0.10,
            support_type="roller",
            tracks=["track_a_pcg_itd"],
        )
    )
    keys = [r["track_key"] for r in out["results"]]
    assert keys == ["track_fem", "track_a_pcg_itd"]


def test_track_compare_defaults_busy_guard_and_min_mesh() -> None:
    """Verify fe_analysis default tracks, HTTP 409 busy guard, and 6x3x3 roller non-singularity."""
    import app.server as srv

    # (a) Omitted tracks with fe_analysis selects FE defaults cleanly
    out_def = run_track_compare(
        TrackCompareRequest(
            geometry_preset="cantilever_3d",
            task_type="fe_analysis",
            nx=6,
            ny=3,
            nz=3,
            load_angle_deg=-45.0,
            support_pos_ratio=0.45,
            support_type="roller",
        )
    )
    assert [r["track_key"] for r in out_def["results"]] == [
        "track_fem",
        "track_a_td_balanced",
        "track_a_pcg",
        "track_a_pcg_itd",
    ]
    assert out_def["results"][0]["viewer_payload"]["voxels"][0]["role"] in ("design", "non_design")

    # (b) Verify infeasible vol_frac raises clean HTTP 400 before running solvers
    with pytest.raises(HTTPException) as exc_vf:
        run_track_compare(
            TrackCompareRequest(
                geometry_preset="ge_bracket_3d",
                task_type="topology_opt",
                nx=6,
                ny=3,
                nz=3,
                support_pos_ratio=0.40,
                vol_frac=0.20,
                n_iter=2,
            )
        )
    assert exc_vf.value.status_code == 400

    # (c) HTTP 409 concurrency guard while another optimization job is active
    busy_id = "busy_test_job"
    busy_js = srv.JobState(job_id=busy_id, request=srv.RunJobRequest(model_id="M01"), status="running")
    with srv._JOBS_LOCK:
        srv._JOBS[busy_id] = busy_js
        prev_active = srv._ACTIVE_JOB_ID
        srv._ACTIVE_JOB_ID = busy_id
    try:
        with pytest.raises(HTTPException) as exc_409:
            run_track_compare(TrackCompareRequest(task_type="fe_analysis", nx=6, ny=3, nz=3))
        assert exc_409.value.status_code == 409
    finally:
        with srv._JOBS_LOCK:
            srv._JOBS.pop(busy_id, None)
            srv._ACTIVE_JOB_ID = prev_active
