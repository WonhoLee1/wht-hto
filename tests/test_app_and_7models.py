"""End-to-end verification of all 14 representative TO models (M01-M14) and custom dynamic table input."""
from __future__ import annotations

from wht_hto.examples_catalog import MODEL_CATALOG, list_models, run_interactive_to_job


def test_catalog_contains_7_representative_models():
    models = list_models()
    assert len(models) == 14
    assert set(MODEL_CATALOG.keys()) == {f"M{i:02d}" for i in range(1, 15)}


def test_all_7_models_run_real_physics_end_to_end():
    for mid, preset in MODEL_CATALOG.items():
        # Use compact test grid for high-res M09-M14 presets to keep unit-test runtime fast.
        dims = {"nx": 12, "ny": 6, "nz": 6} if preset.geometry_kind != "box" else {}
        res = run_interactive_to_job(
            model_id=mid,
            analysis_type=preset.category,
            n_iter=3,
            vol_frac=preset.default_vol_frac,
            symmetry=preset.default_symmetry,
            **dims,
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


def test_web_app_index_js_escapes_csv_newlines():
    from pathlib import Path

    main_js = (Path(__file__).resolve().parents[1] / "app" / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert 'Mz_Nmm,inertia_norm_N\\n";' in main_js
    assert '.join("\\n");' in main_js


def test_preview_model_geometry_all_presets():
    from wht_hto.examples_catalog import preview_model_geometry

    for mid, preset in MODEL_CATALOG.items():
        prev = preview_model_geometry(mid)
        assert prev["preview"] is True
        assert prev["model"]["id"] == mid
        assert len(prev["rbe_origin"]) == 3
        assert len(prev["load_points"]) > 0
        assert len(prev["voxels"]) > 0
        assert all(v["elem_idx"] is not None and v["region"] in ("load", "bc", "non_design", "design") for v in prev["voxels"])
        assert any(v["region"] == "load" for v in prev["voxels"])
        assert any(v["region"] == "bc" for v in prev["voxels"])
        voxels = prev["voxels"]
        assert len(voxels) > 0
        roles = {v["role"] for v in voxels}
        assert roles == {"design", "non_design"}
        if preset.l_bracket_cutout or preset.robot_hub_link or preset.has_void:
            assert len(voxels) < preset.nx * preset.ny * preset.nz
        else:
            assert len(voxels) == preset.nx * preset.ny * preset.nz


def test_web_app_n_iter_unlimited_default_20():
    from pathlib import Path

    import pytest
    from pydantic import ValidationError

    from app.server import RunJobRequest

    req = RunJobRequest()
    assert req.n_iter == 20
    assert req.analysis_type == "static"
    req_hi = RunJobRequest(n_iter=500)
    assert req_hi.n_iter == 500
    with pytest.raises(ValidationError):
        RunJobRequest(n_iter=0)

    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="nIter" type="number" min="1" step="1" value="20"' in html


def test_custom_voxel_counts_preview_and_run():
    from app.server import RunJobRequest
    from wht_hto.examples_catalog import preview_model_geometry

    prev = preview_model_geometry("M05", nx=10, ny=3, nz=4)
    assert prev["model"]["nx"] == 10 and prev["model"]["ny"] == 3 and prev["model"]["nz"] == 4
    assert len(prev["voxels"]) == 120

    prev_l = preview_model_geometry("M03", nx=8, ny=2, nz=8)
    assert len(prev_l["voxels"]) < 8 * 2 * 8

    req = RunJobRequest(nx=24, ny=8, nz=8)
    assert (req.nx, req.ny, req.nz) == (24, 8, 8)

    res = run_interactive_to_job(model_id="M01", analysis_type="static", nx=8, ny=3, nz=3, n_iter=2)
    assert (res["model"]["nx"], res["model"]["ny"], res["model"]["nz"]) == (8, 3, 3)
    assert res["metrics"]["solid_voxels"] > 0


def test_default_optimizer_mma_and_solver_controls():
    from pathlib import Path

    from app.server import RunJobRequest

    req = RunJobRequest()
    assert req.model_id == "M01"
    assert req.optimizer == "nlopt_mma"
    assert req.solver_mode == "auto"
    assert req.dynamic_method == "esl"
    assert req.use_chidenn is False

    res = run_interactive_to_job(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=3,
        nz=3,
        n_iter=3,
        optimizer="nlopt_mma",
        solver_mode="hidenn_pcg",
    )
    assert res["solver_info"]["optimizer"] == "nlopt_mma"
    assert res["solver_info"]["effective_solver"] == "hidenn_pcg"
    assert res["metrics"]["solid_voxels"] > 0

    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert '<option value="nlopt_mma" selected>NLopt MMA</option>' in html


def test_assemble_K_csc_cache_parity_and_m08_fast_hidenn_pcg():
    import numpy as np
    from scipy import sparse

    from wht_hto.geometry.mesh_model import StructuredHexMesh3D

    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=4, Lx=160.0, Ly=60.0, Lz=80.0)
    rng = np.random.default_rng(0)
    rho1 = rng.uniform(0.1, 1.0, size=(8, 3, 4))
    rho2 = rng.uniform(0.1, 1.0, size=(8, 3, 4))

    K1 = mesh.assemble_K(rho1, penal=3.0)
    K2 = mesh.assemble_K(rho2, penal=3.0)

    # Direct reference COO assembly for rho2
    E_min = mesh.e_min_ratio * mesh.E0
    E_elem = E_min + (rho2.ravel() ** 3.0) * (mesh.E0 - E_min)
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (E_elem[:, None, None] * mesh.Ke_unit[None, :, :]).ravel()
    K2_ref = sparse.csc_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof))

    assert K1.shape == K2.shape == K2_ref.shape
    rel_err = np.max(np.abs((K2 - K2_ref).data)) / np.max(np.abs(K2_ref.data))
    assert rel_err < 1e-14

    res = run_interactive_to_job(
        model_id="M08",
        analysis_type="dynamic",
        nx=20,
        ny=4,
        nz=8,
        n_iter=3,
        optimizer="nlopt_mma",
        solver_mode="hidenn_pcg",
        fast_iter=True,
    )
    assert res["solver_info"]["optimizer"] == "nlopt_mma"
    assert res["solver_info"]["effective_solver"] == "hidenn_pcg"
    assert res["solver_info"]["fast_iter"] is True
    assert res["metrics"]["solid_voxels"] > 0






