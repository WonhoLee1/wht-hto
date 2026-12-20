"""End-to-end verification of all 7 representative TO models (M01-M07) and custom dynamic table input."""
from __future__ import annotations

from wht_hto.examples_catalog import MODEL_CATALOG, list_models, run_interactive_to_job


def test_catalog_contains_7_representative_models():
    models = list_models()
    assert len(models) == 7
    assert set(MODEL_CATALOG.keys()) == {"M01", "M02", "M03", "M04", "M05", "M06", "M07"}


def test_all_7_models_run_real_physics_end_to_end():
    for mid, preset in MODEL_CATALOG.items():
        res = run_interactive_to_job(
            model_id=mid,
            analysis_type=preset.category,
            n_iter=3,
            vol_frac=preset.default_vol_frac,
        )
        assert res["metrics"]["solid_voxels"] > 0
        assert res["metrics"]["final_compliance_Nmm"] > 0.0
        assert res["metrics"]["rbe_equilibrium_err"] < 1e-8
        assert res["metrics"]["n_components"] >= 1


def test_custom_dynamic_table_and_am_overhang_mode():
    table = [
        {"t": 0.00, "Fx": 0.0, "Fy": 0.0, "Fz": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0},
        {"t": 0.05, "Fx": -1500.0, "Fy": 0.0, "Fz": -300.0, "Mx": 0.0, "My": 120000.0, "Mz": 0.0},
        {"t": 0.10, "Fx": -600.0, "Fy": 0.0, "Fz": 150.0, "Mx": 0.0, "My": 30000.0, "Mz": 0.0},
    ]
    res = run_interactive_to_job(
        model_id="M05",
        analysis_type="dynamic",
        n_iter=3,
        custom_table=table,
        process_constraint="am_overhang",
    )
    assert res["metrics"]["solid_voxels"] > 0
    assert res["metrics"]["n_esl_loadcases"] >= 1


def test_static_multiload_6dof_force_and_spcd_displacement():
    res = run_interactive_to_job(
        model_id="M04",
        analysis_type="static",
        n_iter=3,
        static_loadcases=[
            {"name": "LC-Force", "weight": 1.0, "bc_type": "force", "force_N": [0.0, 0.0, -1000.0], "moment_Nmm": [50000.0, 0.0, 0.0]},
            {"name": "LC-SPCD", "weight": 0.5, "bc_type": "displacement", "disp_mm": [0.0, 0.5, -1.0], "rot_deg": [1.0, 0.0, 0.0]},
        ],
    )
    assert res["metrics"]["n_esl_loadcases"] == 2
    assert len(res["extracted_esl_loadcases"]) == 2
    assert res["extracted_esl_loadcases"][1]["mode"] == "SPCD"
    assert res["metrics"]["solid_voxels"] > 0


def test_dynamic_csv_preset_returns_detailed_esl_loadcases():
    res = run_interactive_to_job(
        model_id="M05",
        analysis_type="dynamic",
        dynamic_source="shank_running_70kg.csv",
        n_iter=3,
    )
    esls = res["extracted_esl_loadcases"]
    assert len(esls) >= 2
    assert all(e["mode"] == "ESL-Dynamic" and e["t_ms"] >= 0.0 for e in esls)
    assert any(abs(e["Fx_N"]) > 500.0 for e in esls)


def test_engineering_audit_checks_f1_daf_and_security_guards():
    res = run_interactive_to_job(
        model_id="M07",
        analysis_type="dynamic",
        dynamic_source="leg_jump_landing_70kg.csv",
        n_iter=3,
    )
    assert res["metrics"]["f1_hz"] > 0.0
    assert res["metrics"]["daf"] >= 0.5
    assert len(res["audit_checks"]) == 5
    assert all("rho" in v for v in res["voxels"])

    # Path traversal guard
    try:
        run_interactive_to_job(model_id="M05", analysis_type="dynamic", dynamic_source="../README.md", n_iter=2)
        blocked = False
    except ValueError:
        blocked = True
    assert blocked

    # Non-monotonic custom_table guard
    try:
        run_interactive_to_job(
            model_id="M05",
            analysis_type="dynamic",
            custom_table=[{"t": 0.1, "Fx": -100}, {"t": 0.05, "Fx": -200}],
            n_iter=2,
        )
        blocked_t = False
    except ValueError:
        blocked_t = True
    assert blocked_t
