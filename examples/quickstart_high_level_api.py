"""WHT-HTO v3.26.0 High-Level Python Library Quickstart.

Demonstrates end-to-end usage of the unified top-level `wht_hto` API:
  1. Custom 3D box domain (18x8x8) with void region and manufacturing constraints
  2. Mixed multi-loadcase setup (6-DoF Force + SPCD Enforced Motion + 70 kgf Dynamic MBD/ESL)
  3. Zero-config Smart Auto-Router (`solver_mode="auto"`, `preconditioner="auto"`,
     `use_itd_bc=None`, automatic `PyPARDISO mtype=2` / `SciPy splu` direct backend)
  4. KS Min-Max optimization, Static vs Dynamic comparison, and Pareto volume sweep
  5. Persistent 3D dashboard PNG, JSON summary, friendly HTML guide, and temp exports check

Tip: After `res = problem.solve(...)`, inspect:
  - `res.metadata["router_decision"]` (selected solver, preconditioner, +PC+RB, +ITD, rationale)
  - `res.metadata["smart_suggestions"]` (actionable speed/accuracy tips S01~S04)
  - `res.metadata["direct_backend"]` (`"pypardiso"` or `"scipy_splu"`)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    DynamicMBDLoadCase,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    __version__,
    is_kratos_available,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    print(f"=== WHT-HTO v{__version__} High-Level API Quickstart (Kratos={is_kratos_available()}) ===")

    # 1. Load a built-in 70 kgf running profile into a DynamicMBDLoadCase
    profile_csv = repo_root / "data" / "profiles" / "shank_running_70kg.csv"
    dyn_case = DynamicMBDLoadCase.from_csv(profile_csv, name="LC3_ShankRun", max_esl_cases=3)

    # 2. Build a custom 3D design problem (18x8x8) with mixed static + SPCD + dynamic MBD loadcases
    problem = (
        DesignProblem.from_box(
            nx=18,
            ny=8,
            nz=8,
            Lx=240.0,
            Ly=80.0,
            Lz=80.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .add_void_box(x_range=(80.0, 150.0), y_range=(-15.0, 15.0), z_range=(-15.0, 15.0))
        .set_manufacturing(symmetry="1-pln-y", process_constraint="none", mindim_voxels=1)
        .add_loadcase(ForceLoadCase(name="LC1_Bend", force_N=(0.0, 0.0, -1000.0), moment_Nmm=(0.0, 30_000.0, 0.0)))
        .add_loadcase(EnforcedMotionLoadCase(name="LC2_SPCD", disp_mm=(0.0, 0.0, -0.4), weight=0.4))
        .add_loadcase(dyn_case)
    )

    # 3. Solve with KS Min-Max aggregation across all loadcases.
    #    Smart Auto-Router (`solver_mode="auto"`, `preconditioner="auto"`, `use_itd_bc=None`)
    #    automatically picks PyPARDISO/SuperLU for <6k DoF or Matrix-Free +PC+RB (+GMG/+ITD) for large grids.
    #    Here we keep explicit `solver_mode="fem_3d"` (backed by PyPARDISO when installed) for baseline parity.
    res = problem.solve(vol_frac=0.40, n_iter=18, beta_max=8.0, aggregation="ks_minmax", solver_mode="fem_3d")
    rd = res.metadata.get("router_decision", {})
    print(f"Solve summary: {res.summary()} | backend={res.metadata.get('direct_backend')} | router={rd.get('reason')}")

    # 4. Compare Static Peak vs Dynamic ESL on preset M05 (70 kgf Robot Shank)
    shank_prob = DesignProblem.from_preset("M05").add_loadcase(dyn_case)
    cmp = shank_prob.compare_static_vs_dynamic(dyn_case, vol_frac=0.40, n_iter=12)
    st = cmp["static_peak_summary"]
    dy = cmp["dynamic_esl_summary"]
    res_m05_dyn = shank_prob.solve(vol_frac=0.40, n_iter=12, beta_max=8.0, optimizer="oc")
    print(
        f"Static vs Dynamic (M05): static_f1={st['f1_hz']:.1f} Hz, "
        f"dynamic_f1={dy['f1_hz']:.1f} Hz, dynamic_DAF={dy['daf']:.3f}"
    )

    # 5. Pareto volume fraction sweep
    pareto = shank_prob.pareto_sweep(vol_fracs=[0.28, 0.36, 0.44], n_iter=10)
    for row in pareto:
        print(
            f"  Pareto vol={row['vol_frac_target']:.2f} -> mass={row['mass_g']:.1f} g, "
            f"compliance={row['compliance_Nmm']:.3e} N*mm, f1={row['f1_hz']:.1f} Hz"
        )

    # 6. Persistent dashboard PNG + JSON summary
    out_dir = repo_root / "outputs" / "quickstart"
    out_dir.mkdir(parents=True, exist_ok=True)
    dash_png = out_dir / "quickstart_dashboard.png"
    json_path = out_dir / "quickstart_summary.json"

    summary_data = {
        "version": __version__,
        "kratos_available": bool(is_kratos_available()),
        "custom_box": {
            "mesh": "18x8x8",
            "domain_mm": [240.0, 80.0, 80.0],
            "summary": res.summary(),
            "connected_26": bool(res.connectivity.hubs_connected_26),
        },
        "m05_comparison": {
            "mesh": f"{shank_prob.mesh.nx}x{shank_prob.mesh.ny}x{shank_prob.mesh.nz}",
            "static_peak_summary": st,
            "dynamic_esl_summary": dy,
            "m05_dyn_connected_26": bool(res_m05_dyn.connectivity.hubs_connected_26),
        },
        "pareto": pareto,
    }
    json_path.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _plot_pareto(ax) -> None:
        masses = [float(r["mass_g"]) for r in pareto]
        comps = [float(r["compliance_Nmm"]) for r in pareto]
        f1s = [float(r["f1_hz"]) for r in pareto]
        ax.plot(masses, comps, marker="o", lw=1.8, color="#0F766E", label="Compliance (N·mm)")
        ax.set_xlabel("Mass (g)")
        ax.set_ylabel("Compliance (N·mm)", color="#0F766E")
        ax.tick_params(axis="y", labelcolor="#0F766E")
        ax.grid(True, ls=":", alpha=0.45)
        ax2 = ax.twinx()
        ax2.plot(masses, f1s, marker="s", ls="--", lw=1.6, color="#2563EB", label="f1 (Hz)")
        ax2.set_ylabel("1st Eigenfreq f1 (Hz)", color="#2563EB")
        ax2.tick_params(axis="y", labelcolor="#2563EB")
        ax.set_title("M05 Pareto 체적비 스윕 (질량 vs 강성/f1)")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.6)

    BenchmarkDashboardBuilder().render_dashboard(
        dash_png,
        suptitle=f"WHT-HTO v{__version__} Quickstart — 고수준 API 통합 예제 대시보드",
        subtitle="18×8×8 혼합 하중(Force+SPCD+70kg MBD KS Min-Max) · M05 정적 vs 동적 · Pareto 스윕",
        panels=[
            TopologyPanelSpec(
                title="18×8×8 혼합 다중 하중 TO (Void 포함)",
                subtitle=f"vf={res.actual_vol_frac:.3f}, Mnd={res.metadata.get('grayness_mnd_pct')}%, f1={res.f1_hz:.1f} Hz, Conn={'OK' if res.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=problem.mesh,
                rho_3d=res.rho_3d,
                field_3d=res.rho_3d,
                void_mask=problem.void_mask,
                solid_threshold=0.45 if res.connectivity.hubs_connected_26 else 0.35,
            ),
            TopologyPanelSpec(
                title="M05 (70 kgf 로봇 종아리) 동적 ESL TO",
                subtitle=f"vf={res_m05_dyn.actual_vol_frac:.3f}, f1={res_m05_dyn.f1_hz:.1f} Hz, DAF={res_m05_dyn.daf:.2f}×, Conn={'OK' if res_m05_dyn.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=shank_prob.mesh,
                rho_3d=res_m05_dyn.rho_3d,
                field_3d=res_m05_dyn.rho_3d,
                solid_threshold=0.45 if res_m05_dyn.connectivity.hubs_connected_26 else 0.35,
            ),
        ],
        cbar_label="Element Density ρ",
        table_title="Quickstart 핵심 지표 및 Pareto 스윕 요약",
        table_headers=["Case", "vf", "Mass (g)", "C (N·mm)", "f1 (Hz)", "Conn / DAF"],
        table_rows=[
            ["18×8×8 Mixed KS", f"{res.actual_vol_frac:.3f}", f"{res.mass_g:.1f}", f"{res.compliance_history[-1]:.1f}", f"{res.f1_hz:.1f}", f"{'OK' if res.connectivity.hubs_connected_26 else 'WARN'} / {res.daf:.2f}×"],
            ["M05 Static Peak", f"{st['actual_vol_frac']:.3f}", f"{st['mass_g']:.1f}", f"{st['final_compliance_Nmm']:.1f}", f"{st['f1_hz']:.1f}", f"DAF {st['daf']:.2f}×"],
            ["M05 Dynamic ESL", f"{dy['actual_vol_frac']:.3f}", f"{dy['mass_g']:.1f}", f"{dy['final_compliance_Nmm']:.1f}", f"{dy['f1_hz']:.1f}", f"DAF {dy['daf']:.2f}×"],
            *[
                [f"Pareto vf={r['vol_frac_target']:.2f}", f"{r['vol_frac_target']:.2f}", f"{r['mass_g']:.1f}", f"{r['compliance_Nmm']:.1f}", f"{r['f1_hz']:.1f}", "-"]
                for r in pareto
            ],
        ],
        plot_callback=_plot_pareto,
        cmap_name="pasteljet",
        col_widths=[0.24, 0.10, 0.14, 0.17, 0.13, 0.22],
    )

    # 7. Export deliverables check (VTK, Kratos 10.4.4, JSON report, 3D solid PNG)
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        vtk_p = res.export_vtk(tmp_dir / "design.vtk")
        kratos_files = res.export_kratos_case(tmp_dir / "kratos")
        rep_p = res.export_report_json(tmp_dir / "report.json")
        png_p = res.plot_3d(save_path=tmp_dir / "design_3d.png")
        print(
            f"Exports OK: vtk={vtk_p.name}, json={rep_p.name}, png={png_p.name if png_p else None}, "
            f"kratos={sorted(kratos_files.keys())}"
        )

    # 8. Friendly HTML guide
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_quickstart_guide

    html_path = build_quickstart_guide(repo_root)
    print(f"Saved: {json_path} | {dash_png} | {html_path}")


if __name__ == "__main__":
    main()
