"""Tests for Studio v4.0 All-in-One features: /portal mount, Direct Adjoint, and Track D/E runner."""
from __future__ import annotations

from app.server import (
    ParametricSweepRequest,
    RunJobRequest,
    _execute_request_core,
    app,
    get_portal_summary,
    run_parametric_sweep,
)


def test_portal_summary_and_static_mount() -> None:
    """Studio mounts outputs/ at /portal and exposes live portal summary metadata."""
    route_paths = {getattr(r, "path", "") for r in app.routes}
    assert "/portal" in route_paths

    summary = get_portal_summary()
    assert summary["index_url"] == "/portal/index.html"
    assert summary["h17_url"] == "/portal/stage0/h17_to_accel_3layer_guide.html"
    assert isinstance(summary["n_html"], int)
    if summary["available"]:
        assert summary["n_html"] >= 60
        assert summary["n_stage0_benchmarks"] >= 17
        assert summary["n_stage_p_benchmarks"] >= 12


def test_studio_rb_recycle_flag() -> None:
    """Studio forwards canonical use_pc_rb and legacy use_rb_recycle alias through RunJobRequest."""
    req_legacy = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=3,
        nz=3,
        n_iter=3,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        use_rb_recycle=True,
    )
    payload_l, res_l, _ = _execute_request_core(req_legacy)
    assert payload_l["solver_info"]["use_pc_rb"] is True
    assert payload_l["solver_info"]["use_rb_recycle"] is True
    assert res_l.metadata["use_pc_rb"] is True
    assert res_l.metadata["use_rb_recycle"] is True
    assert payload_l["solver_info"]["total_pcg_iters"] > 0

    req_new = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=3,
        nz=3,
        n_iter=2,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="hidenn_pcg",
        use_pc_rb=True,
    )
    payload_n, res_n, _ = _execute_request_core(req_new)
    assert payload_n["solver_info"]["use_pc_rb"] is True
    assert payload_n["solver_info"]["use_rb_recycle"] is True
    assert res_n.metadata["use_pc_rb"] is True


def test_studio_direct_adjoint_dynamic_method() -> None:
    """Studio accepts dynamic_method='direct_adjoint' and preserves len(audit_checks) == 5."""
    short_table = [
        {"t": float(k) * 0.002, "Fx": -200.0 * (k / 10.0), "Fy": 0.0, "Fz": -500.0 * (k / 10.0), "Mx": 0.0, "My": 0.0, "Mz": 0.0}
        for k in range(11)
    ]
    req = RunJobRequest(
        model_id="M05",
        analysis_type="dynamic",
        custom_table=short_table,
        nx=6,
        ny=2,
        nz=2,
        n_iter=2,
        outer_esl_iters=1,
        inner_esl_iters=2,
        vol_frac=0.45,
        optimizer="nlopt_ccsaq",
        dynamic_method="direct_adjoint",
        mma_obj_scale=1.0,
    )
    payload, res_obj, _ = _execute_request_core(req)
    assert payload["solver_info"]["dynamic_method"] == "direct_adjoint"
    assert res_obj.metadata["dynamic_method"] == "direct_adjoint"
    assert len(payload["audit_checks"]) == 5


def test_studio_parametric_sweep_track_e_and_track_d() -> None:
    """POST /api/parametric/sweep executes real Track E (Greedy RB) and Track D (+ITD) inference."""
    res_e = run_parametric_sweep(
        ParametricSweepRequest(method="track_e", nx=10, ny=3, nz=3, nu_query=0.33, residual_tol=1e-3)
    )
    assert res_e["method"] == "track_e"
    assert res_e["orthonormality_err"] < 1e-13
    assert res_e["u_rel_l2"] < 1e-3
    assert res_e["n_basis"] >= 2
    assert res_e["portal_url"].endswith("h16_greedy_rb_guide.html")

    res_d = run_parametric_sweep(
        ParametricSweepRequest(
            method="track_d",
            nx=10,
            ny=3,
            nz=3,
            sx_query=1.1,
            nu_query=0.36,
            residual_tol=1e-3,
            perturb_stiffness=True,
        )
    )
    assert res_d["method"] == "track_d"
    assert res_d["corrected"] is True
    assert res_d["pcg_iters"] > 0
    assert res_d["rel_res_after"] < 1e-6
    assert res_d["bc_leakage_after"] == 0.0
    assert res_d["u_rel_l2_after"] < 1e-4
    assert res_d["portal_url"].endswith("h15_track_d_sweep_guide.html")


def test_studio_pgd_preset_forwarding() -> None:
    """Studio forwards pgd_preset='balanced' when solver_mode='hidenn_td'."""
    req = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=6,
        ny=3,
        nz=3,
        n_iter=2,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="hidenn_td",
        pgd_preset="balanced",
    )
    payload, res_obj, _ = _execute_request_core(req)
    assert payload["solver_info"]["effective_solver"] == "hidenn_td"
    assert payload["solver_info"]["pgd_preset"] == "balanced"
    assert payload["solver_info"]["pgd_refined"] is True
    assert res_obj.metadata["pgd_preset"] == "balanced"
