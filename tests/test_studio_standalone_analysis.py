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
    get_model_preview,
    get_models,
    get_portal_reports,
    health_check,
    run_analysis_compare_endpoint,
    run_standalone_analysis_endpoint,
)
from wht_hto.examples_catalog import preview_model_geometry
from wht_hto.geometry.cad_tet_mesher import (
    compute_surface_mesh_volume,
    generate_tet4_from_surface_mesh,
    solve_tet4_static,
)
from wht_hto.geometry.surface_mesh_io import load_surface_mesh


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


def test_cad_assets_and_three_mesh_previews() -> None:
    """Verify all 5 CAD A01~A05 STL/MSH assets exist and previews work in itd_hex, tet4, and voxel modes."""
    repo_root = Path(__file__).resolve().parents[1]
    cad_dir = repo_root / "data" / "cad"
    expected_stems = [
        "a01_ribbed_lbracket",
        "a02_holed_clevis",
        "a03_stepped_ibeam",
        "a04_arch_portal",
        "a05_hollow_robot_arm",
    ]
    for stem in expected_stems:
        assert (cad_dir / f"{stem}.stl").exists(), f"Missing STL for {stem}"
        assert (cad_dir / f"{stem}_tet4.msh").exists(), f"Missing prebuilt Gmsh Tet4 MSH for {stem}"

    p_itd = get_model_preview("A01", nx=20, ny=8, nz=20, mesh_mode="itd_hex", n_sub=2)
    assert p_itd["mesh_mode"] == "itd_hex"
    assert p_itd["has_cad"] is True and "cad_overlay" in p_itd
    assert p_itd["metrics"]["n_cut_cells"] > 0
    assert p_itd["metrics"]["vol_err_pct"] < 5.0

    p_tet = get_model_preview("A01", nx=20, ny=8, nz=20, mesh_mode="tet4", n_sub=2)
    assert p_tet["mesh_mode"] == "tet4"
    assert p_tet["surface_mesh"]["n_tets"] > 500
    assert p_tet["surface_mesh"]["n_bnd_faces"] > 100
    assert p_tet["metrics"]["vol_err_pct"] < 5.0

    p_vox = get_model_preview("A01", nx=20, ny=8, nz=20, mesh_mode="voxel", n_sub=2)
    assert p_vox["mesh_mode"] == "voxel"
    assert p_vox["has_cad"] is True and "cad_overlay" in p_vox
    assert p_vox["metrics"]["n_cut_cells"] == 0


def test_runtime_gmsh_tet4_mesher_and_static_solve() -> None:
    """Verify runtime open-source Gmsh Tet4 meshing (with & without stl_path) and static FE solve."""
    stl_p = Path(__file__).resolve().parents[1] / "data" / "cad" / "a02_holed_clevis.stl"
    verts, faces = load_surface_mesh(stl_p)
    cad_vol = compute_surface_mesh_volume(verts, faces)

    tet_direct = generate_tet4_from_surface_mesh(verts, faces, target_h=24.0, stl_path=stl_p)
    assert tet_direct.n_elems > 200 and np.all(tet_direct.elem_volumes > 0.0)
    err_direct = abs(float(np.sum(tet_direct.elem_volumes)) - cad_vol) / cad_vol * 100.0
    assert err_direct < 2.0

    tet_mem = generate_tet4_from_surface_mesh(verts, faces, target_h=24.0, stl_path=None)
    assert tet_mem.n_elems > 200 and np.all(tet_mem.elem_volumes > 0.0)
    err_mem = abs(float(np.sum(tet_mem.elem_volumes)) - cad_vol) / cad_vol * 100.0
    assert err_mem < 2.0

    c = tet_direct.coords
    fixed = np.flatnonzero(c[:, 0] <= float(c[:, 0].min()) + 0.5)
    load = np.flatnonzero(c[:, 0] >= float(c[:, 0].max()) - 0.5)
    sol = solve_tet4_static(tet_direct, fixed, load, np.array([1500.0, 0.0, -600.0]))
    assert sol["compliance_Nmm"] > 0.0
    assert sol["max_disp_mm"] > 0.0
    assert sol["vm_p99_mpa"] > 0.0
    assert sol["bc_leakage"] == 0.0


def test_itd_hex_subcell_consistency_no_double_scaling() -> None:
    """Guard against double-multiplying elem_vol_frac between assemble_K and solve_itd_blended_pcg."""
    cmp_out = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A01",
            analysis_type="static",
            compare_mode="vs_fem",
            mesh_mode="itd_hex",
            algorithms=["track_fem", "track_a_pcg_itd"],
            nx=12,
            ny=6,
            nz=12,
            preconditioner="block_jacobi",
        )
    )
    by_k = {r["track_key"]: r for r in cmp_out["results"]}
    assert cmp_out["mesh_mode"] == "itd_hex"
    assert by_k["track_a_pcg_itd"]["u_rel_l2_pct"] < 0.05
    assert by_k["track_a_pcg_itd"]["bc_leakage"] < 1e-12


def test_cross_mesh_static_and_dynamic_comparison_endpoint() -> None:
    """Verify cross_mesh compares Gmsh Tet4 vs ITD sub-cell hex vs 0/1 voxel in static & dynamic modes."""
    cmp_s = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A01",
            analysis_type="static",
            compare_mode="cross_mesh",
        )
    )
    assert cmp_s["compare_mode"] == "cross_mesh"
    assert cmp_s["same_mesh"] is False
    keys_s = [r["track_key"] for r in cmp_s["results"]]
    assert "tet4::tet4_fem" in keys_s
    assert "itd_hex::track_a_pcg_itd" in keys_s
    assert "voxel::track_fem" in keys_s
    by_s = {r["track_key"]: r for r in cmp_s["results"]}
    assert "surface_mesh" in by_s["tet4::tet4_fem"]["viewer_payload"]
    assert len(by_s["itd_hex::track_a_pcg_itd"]["viewer_payload"]["voxels"]) > 0
    assert by_s["itd_hex::track_a_pcg_itd"]["u_rel_l2_pct"] is None
    assert by_s["tet4::tet4_fem"]["vol_err_pct"] < 2.0
    for r in cmp_s["results"]:
        assert r["max_disp_mm"] > 0.0 and r["vm_p99_mpa"] > 0.0

    short_pulse = [
        {
            "t": float(k) * 0.004,
            "Fx": -400.0 * float(np.sin(np.pi * k / 16.0)) if k <= 16 else 0.0,
            "Fy": 0.0,
            "Fz": -800.0 * float(np.sin(np.pi * k / 16.0)) if k <= 16 else 0.0,
            "Mx": 0.0,
            "My": 0.0,
            "Mz": 0.0,
        }
        for k in range(33)
    ]
    cmp_d = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A05",
            analysis_type="dynamic",
            compare_mode="cross_mesh",
            custom_table=short_pulse,
            damping_zeta=0.03,
            n_modes=4,
        )
    )
    keys_d = [r["track_key"] for r in cmp_d["results"]]
    assert "tet4::dyn_tet4_modal" in keys_d
    assert "itd_hex::dyn_fem_modal" in keys_d
    assert "voxel::dyn_fem_modal" in keys_d
    for r in cmp_d["results"]:
        assert r["f1_hz"] > 0.0 and r["max_disp_mm"] > 0.0


def test_heterogeneous_pair_ab_tet4_vs_itd_hex() -> None:
    """Verify heterogeneous 1:1 pair_ab compares Gmsh Tet4 vs ITD hex cleanly without diff field."""
    out = run_analysis_compare_endpoint(
        AnalysisCompareRequest(
            model_id="A01",
            analysis_type="static",
            compare_mode="pair_ab",
            algo_a="tet4::tet4_fem",
            algo_b="itd_hex::track_a_pcg_itd",
        )
    )
    assert out["same_mesh"] is False
    assert out["diff_viewer_payload"] is None
    ps = out["pairwise_summary"]
    assert ps["same_mesh"] is False
    assert ps["algo_a"] == "tet4::tet4_fem"
    assert ps["algo_b"] == "itd_hex::track_a_pcg_itd"
    assert ps["u_diff_l2_pct"] is None
    assert "vol_err_a_pct" in ps and "vol_err_b_pct" in ps


def test_deformation_displacement_vectors_hex_tet4_and_to() -> None:
    """Verify exact nodal displacement fields (grid_node_disp_b64 + ux/uy/uz + Tet4 node_disp) and UI."""
    import base64

    from wht_hto import DesignProblem, ForceLoadCase

    # 1. Standalone ITD hex static analysis
    res_hex = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01",
            analysis_type="static",
            mesh_mode="itd_hex",
            nx=10,
            ny=4,
            nz=10,
            solver_mode="track_fem",
        )
    )
    assert res_hex["has_displacement"] is True
    assert res_hex["grid_shape"] == [10, 4, 10]
    u_hex_b64 = np.frombuffer(base64.b64decode(res_hex["grid_node_disp_b64"]), dtype="<f4")
    assert u_hex_b64.size == 3 * 11 * 5 * 11
    assert np.all(np.isfinite(u_hex_b64)) and float(np.max(np.abs(u_hex_b64))) > 0.0
    norms_hex = [float(np.linalg.norm([v["ux"], v["uy"], v["uz"]])) for v in res_hex["voxels"]]
    assert all(np.isfinite(norms_hex)) and max(norms_hex) > 0.0

    # 2. Standalone Gmsh Tet4 static analysis
    res_tet = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="A01",
            analysis_type="static",
            mesh_mode="tet4",
            solver_mode="tet4_fem",
        )
    )
    assert res_tet["has_displacement"] is True
    nd = res_tet["surface_mesh"]["node_disp"]
    assert len(nd) == 3 * res_tet["surface_mesh"]["n_nodes"]
    assert np.all(np.isfinite(nd)) and float(np.max(np.abs(nd))) > 0.0

    # 3. Topology optimization result web payload
    prob = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=60.0, Ly=30.0, Lz=30.0)
    prob.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0)))
    to_res = prob.solve(vol_frac=0.45, n_iter=2, solver_mode="fem_3d")
    wp = to_res.to_web_payload({"id": "BOX", "name": "Box"}, "static")
    assert wp["has_displacement"] is True
    assert wp["grid_shape"] == [6, 3, 3]
    u_to_b64 = np.frombuffer(base64.b64decode(wp["grid_node_disp_b64"]), dtype="<f4")
    assert u_to_b64.size == 3 * 7 * 4 * 4
    assert np.all(np.isfinite(u_to_b64)) and float(np.max(np.abs(u_to_b64))) > 0.0
    # Fixed x=0 plane nodes (i=0) must remain identically 0.0 mm
    u_to_grid = u_to_b64.reshape(7, 4, 4, 3)
    assert float(np.max(np.abs(u_to_grid[0]))) == 0.0
    norms_to = [float(np.linalg.norm([v["ux"], v["uy"], v["uz"]])) for v in wp["voxels"]]
    assert all(np.isfinite(norms_to)) and max(norms_to) > 0.0

    # 4. Studio UI deformation scaling controls present
    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    for token in ('id="slDeformPct"', 'id="deformFactor"', 'id="btnDeformZero"', 'id="btnDeformTrue"', 'id="btnDeformAuto"', 'id="chkUndeformed"', 'id="slOpacity"', 'id="btnOpacitySolid"', 'id="btnOpacityXray"'):
        assert token in html, f"Missing deformation control token: {token}"


def test_standalone_static_pgd_preset_and_chidenn_wiring() -> None:
    """Verify pgd_preset and use_chidenn routing and honest solver_info reporting across modes."""
    r_base = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="M01",
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            solver_mode="hidenn_td",
            pgd_preset="base",
            use_chidenn=True,
        )
    )
    assert r_base["solver_info"]["effective_solver_key"] == "track_a_td_base"
    assert r_base["solver_info"]["pgd_preset"] == "base"
    assert r_base["solver_info"]["use_chidenn"] is True

    r_ref = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="M01",
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            solver_mode="hidenn_td",
            pgd_preset="refined",
            use_chidenn=False,
        )
    )
    assert r_ref["solver_info"]["effective_solver_key"] == "track_a_td_refined"
    assert r_ref["solver_info"]["pgd_preset"] == "refined"
    assert r_ref["solver_info"]["use_chidenn"] is False

    # auto + use_chidenn=True must promote off track_fem and report honestly
    r_auto_ch = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="M01",
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            solver_mode="auto",
            use_chidenn=True,
        )
    )
    assert r_auto_ch["solver_info"]["effective_solver_key"] != "track_fem"
    assert r_auto_ch["solver_info"]["use_chidenn"] is True
    assert r_auto_ch["solver_info"]["pgd_preset"] is None

    # fem_3d ignores both pgd_preset and use_chidenn and must report False/None
    r_fem = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="M01",
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            solver_mode="fem_3d",
            pgd_preset="refined",
            use_chidenn=True,
        )
    )
    assert r_fem["solver_info"]["effective_solver_key"] == "track_fem"
    assert r_fem["solver_info"]["use_chidenn"] is False
    assert r_fem["solver_info"]["pgd_preset"] is None

    # hidenn_td + use_itd_bc=True honors pgd_preset
    r_td_itd = run_standalone_analysis_endpoint(
        StandaloneAnalysisRequest(
            model_id="M01",
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            solver_mode="hidenn_td",
            pgd_preset="base",
            use_itd_bc=True,
        )
    )
    assert r_td_itd["solver_info"]["effective_solver_key"] == "track_a_td_bal_itd"
    assert r_td_itd["solver_info"]["pgd_preset"] == "base"


if __name__ == "__main__":
    test_analysis_models_catalog_and_previews()
    test_standalone_static_analysis_fem_vs_pcg_on_lbracket()
    test_standalone_static_spcd_analysis()
    test_standalone_dynamic_analysis_and_comparison()
    test_pairwise_ab_comparison_and_diff_field()
    test_health_portal_reports_and_importmap_integrity()
    test_cad_assets_and_three_mesh_previews()
    test_runtime_gmsh_tet4_mesher_and_static_solve()
    test_itd_hex_subcell_consistency_no_double_scaling()
    test_cross_mesh_static_and_dynamic_comparison_endpoint()
    test_heterogeneous_pair_ab_tet4_vs_itd_hex()
    test_deformation_displacement_vectors_hex_tet4_and_to()
    test_standalone_static_pgd_preset_and_chidenn_wiring()
    print("All standalone analysis tests passed.")
