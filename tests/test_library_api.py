"""Comprehensive tests for the complete `wht_hto` High-Level Python Library API."""
from __future__ import annotations

from pathlib import Path

from wht_hto import (
    ComputeConfig,
    DesignProblem,
    DynamicMBDLoadCase,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    MaterialConfig,
)


def test_library_api_mixed_static_spcd_and_dynamic_mbd_multiload():
    repo_root = Path(__file__).resolve().parents[1]
    csv_walk = repo_root / "data" / "profiles" / "shank_walking_70kg.csv"

    prob = DesignProblem.from_preset("M05", material=MaterialConfig(E_mpa=70000.0, density_kg_m3=2700.0))
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name="StaticBend", force_N=(0.0, 0.0, -900.0), weight=1.0))
    prob.add_loadcase(EnforcedMotionLoadCase(name="TwistSPCD", rot_deg=(1.0, 0.0, 0.0), weight=0.5))
    prob.add_loadcase(DynamicMBDLoadCase.from_csv(csv_walk, name="Walk70kg", weight=1.5, max_esl_cases=3))

    res = prob.solve(vol_frac=0.35, n_iter=3, aggregation="weighted_sum", solver_mode="c_hidenn_td")
    s = res.summary()
    assert s["n_esl_loadcases"] >= 4
    assert s["solid_voxels"] > 0
    assert s["f1_hz"] > 0.0
    assert s["rbe_equilibrium_err"] < 1e-8
    assert s["cp_rel_err"] is not None and s["cp_rel_err"] >= 0.0


def test_library_api_from_box_masks_ks_minmax_and_exports(tmp_path):
    prob = DesignProblem.from_box(nx=8, ny=3, nz=4, Lx=240.0, Ly=60.0, Lz=80.0, compute=ComputeConfig(device="cpu"))
    prob.add_void_box((100.0, 140.0), (-15.0, 15.0), (-15.0, 15.0))
    prob.add_non_design_box((0.0, 30.0), (-30.0, 30.0), (-40.0, 40.0))
    prob.add_loadcase(ForceLoadCase(name="LC-A", force_N=(0.0, 0.0, -1000.0)))
    prob.add_loadcase(ForceLoadCase(name="LC-B", force_N=(0.0, 800.0, 0.0), moment_Nmm=(50000.0, 0.0, 0.0)))
    prob.add_loadcase(ForceLoadCase(name="LC-TEMP", force_N=(-500.0, 0.0, 0.0)))
    assert prob.remove_loadcase("LC-TEMP") is True

    res = prob.solve(vol_frac=0.35, n_iter=3, aggregation="ks_minmax")
    assert set(res.case_compliances.keys()) == {"LC-A", "LC-B"}

    # High-level exports: Kratos 10.4.4, VTK, JSON report, 3D solid PNG, Surrogate gap check
    k_files = res.export_kratos_case(tmp_path / "kratos_out", case_stem="box_test")
    assert k_files["mdpa"].exists() and k_files["eigen_params"].exists() and k_files["implicit_dynamic_params"].exists()
    assert res.export_vtk(tmp_path / "box.vtk").exists()
    assert res.export_report_json(tmp_path / "report.json").exists()
    assert res.plot_3d(tmp_path / "box_3d.png").exists()
    gap = res.evaluate_surrogate_gap(res.max_disp_mm * 1.02, res.f1_hz * 0.99)
    assert not gap.requires_kratos_polish


def test_library_api_compare_static_vs_dynamic_and_pareto_sweep():
    repo_root = Path(__file__).resolve().parents[1]
    csv_run = repo_root / "data" / "profiles" / "shank_running_70kg.csv"

    prob = DesignProblem.from_config(repo_root / "configs" / "windows_cpu_fallback.yaml", model_id="M05")
    dyn = DynamicMBDLoadCase.from_csv(csv_run, name="Run70kg", max_esl_cases=3)
    cmp = prob.compare_static_vs_dynamic(dyn, vol_frac=0.35, n_iter=2)
    assert cmp["static_peak_summary"]["solid_voxels"] > 0
    assert cmp["dynamic_esl_summary"]["n_esl_loadcases"] >= 2

    prob.add_loadcase(ForceLoadCase(name="Bend", force_N=(0.0, 0.0, -1000.0)))
    pareto = prob.pareto_sweep(vol_fracs=(0.25, 0.40), n_iter=2)
    assert len(pareto) == 2
    assert pareto[1]["mass_g"] > pareto[0]["mass_g"]


def test_package_metadata_cli_and_all_configs():
    """Verify package version consistency, py.typed marker, CLI info, __all__ exports, and YAML configs."""
    import tomllib
    from pathlib import Path

    import wht_hto
    from wht_hto.cli import print_info

    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == wht_hto.__version__
    assert (repo_root / "src" / "wht_hto" / "py.typed").exists()

    for sym in wht_hto.__all__:
        assert hasattr(wht_hto, sym), f"Missing exported symbol in wht_hto: {sym}"

    print_info()

    for yaml_path in sorted((repo_root / "configs").glob("*.yaml")):
        cfg = wht_hto.load_config(yaml_path)
        prob = wht_hto.DesignProblem.from_config(cfg)
        assert prob.mesh.n_elems > 0
