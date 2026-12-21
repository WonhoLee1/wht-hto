"""Stage 1 [S04]: 3D Multi-Load Bend+Torsion Box (RBE3 6-DoF, weighted_sum vs KS Min-Max)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    is_kratos_available,
)
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification


def _build_multiload_problem(nx: int, ny: int, nz: int) -> DesignProblem:
    return (
        DesignProblem.from_box(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=420.0,
            Ly=100.0,
            Lz=120.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .add_loadcase(ForceLoadCase(name="LC1_Bend", force_N=(0.0, 0.0, -900.0), moment_Nmm=(0.0, 40_000.0, 0.0), weight=1.0))
        .add_loadcase(ForceLoadCase(name="LC2_Torsion", force_N=(0.0, 0.0, 0.0), moment_Nmm=(80_000.0, 0.0, 0.0), weight=1.0))
        .add_loadcase(ForceLoadCase(name="LC3_AxialLat", force_N=(-500.0, 300.0, 0.0), moment_Nmm=(0.0, 0.0, 0.0), weight=1.0))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 [S04] 3D Multi-Load RBE Box Benchmark")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--vol-frac", type=float, default=0.40)
    parser.add_argument("--n-iter", type=int, default=32)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 modal check")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    print(
        f"=== Stage 1 [S04] 3D Multi-Load RBE Box "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, n_iter={args.n_iter}, kratos={use_kratos}) ==="
    )

    records: list[dict[str, Any]] = []
    results_map: dict[str, Any] = {}
    for agg in ("weighted_sum", "ks_minmax"):
        prob = _build_multiload_problem(args.nx, args.ny, args.nz)
        t0 = time.perf_counter()
        res = prob.solve(
            vol_frac=args.vol_frac,
            n_iter=args.n_iter,
            beta_max=8.0,
            aggregation=agg,  # type: ignore[arg-type]
            optimizer="nlopt_ccsaq",
        )
        elapsed_s = time.perf_counter() - t0
        cc = {k: round(float(v), 3) for k, v in res.case_compliances.items()}
        worst_c = max(float(v) for v in res.case_compliances.values())
        rec: dict[str, Any] = {
            "aggregation": agg,
            "elapsed_s": round(elapsed_s, 3),
            "objective_Nmm": round(float(res.compliance_history[-1]), 3),
            "worst_case_compliance_Nmm": round(worst_c, 3),
            "case_compliances_Nmm": cc,
            "rbe_equilibrium_err": float(f"{res.rbe_equilibrium_err:.3e}"),
            "actual_vol_frac": round(float(res.actual_vol_frac), 4),
            "f1_hz": round(float(res.f1_hz), 2),
            "connected": bool(res.connectivity.hubs_connected_26),
            "connected_6": bool(res.connectivity.hubs_connected),
            "kratos_modal_hz": None,
        }
        if use_kratos:
            kr_mod = run_kratos_eigenvalue_verification(
                prob.mesh,
                res.cleaned_rho_3d,
                n_modes=3,
                lumped_mass=False,
                fixed_nodes=prob.fixed_nodes,
            )
            rec["kratos_modal_hz"] = [round(float(f), 2) for f in kr_mod.frequencies_hz]
        records.append(rec)
        results_map[agg] = res
        print(
            f"  [{agg:12s}] t={elapsed_s:5.2f}s | worst_C={worst_c:9.2f} | cases={cc} "
            f"| RBE_err={res.rbe_equilibrium_err:.1e} | Conn={rec['connected']}"
        )

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s04_multiload_summary.json"
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    panels = []
    for rec in records:
        agg = rec["aggregation"]
        res_obj = results_map[agg]
        thr = 0.45 if rec["connected"] else 0.35
        conn_tag = "OK" if rec["connected"] else "WARN (raw ≥0.35)"
        panels.append(
            TopologyPanelSpec(
                title=f"Multi-Load — {agg}",
                subtitle=f"worst_C={rec['worst_case_compliance_Nmm']:.1f} N·mm, vf={rec['actual_vol_frac']:.3f}, Conn={conn_tag}",
                mesh=res_obj.mesh,
                rho_3d=res_obj.rho_3d,
                field_3d=res_obj.elem_energy_3d,
                solid_threshold=thr,
            )
        )

    def _plot_case_bars(ax) -> None:
        lc_names = ["LC1_Bend", "LC2_Torsion", "LC3_AxialLat"]
        x = np.arange(len(lc_names))
        w = 0.35
        v_ws = [records[0]["case_compliances_Nmm"][k] for k in lc_names]
        v_ks = [records[1]["case_compliances_Nmm"][k] for k in lc_names]
        ax.bar(x - w / 2, v_ws, width=w, color="#0F766E", label="weighted_sum")
        ax.bar(x + w / 2, v_ks, width=w, color="#2563EB", label="ks_minmax")
        ax.set_xticks(x)
        ax.set_xticklabels(lc_names)
        ax.set_ylabel("Compliance (N·mm)")
        ax.set_title("하중 케이스별 컴플라이언스 비교")
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.8)

    table_rows = []
    for rec in records:
        kr_str = ", ".join(f"{f:.0f}" for f in rec["kratos_modal_hz"]) if rec["kratos_modal_hz"] else "-"
        table_rows.append([
            rec["aggregation"],
            f"{rec['elapsed_s']:.2f} s",
            f"{rec['worst_case_compliance_Nmm']:.1f}",
            f"{rec['rbe_equilibrium_err']:.1e}",
            f"{rec['f1_hz']:.1f} Hz",
            kr_str,
            "OK" if rec["connected"] else "WARN",
        ])

    png_path = out_dir / "s04_multiload_dashboard.png"
    BenchmarkDashboardBuilder().render_dashboard(
        png_path,
        suptitle="Stage 1 [S04] 3D Multi-Load RBE Box — 굽힘·비틀림·축력 집계 비교 대시보드",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (420×100×120 mm) · vf={args.vol_frac} · n_iter={args.n_iter} · NLopt LD_CCSAQ · 3종 6-DoF RBE 하중",
        panels=panels,
        cbar_label="Element Strain Energy (N·mm)",
        table_title="다중 하중 집계 방식 및 Kratos 10.4.4 모달 검증 요약",
        table_headers=["Aggregation", "Time", "Worst C", "RBE err", "f1 (est)", "Kratos f1..f3 (Hz)", "Conn"],
        table_rows=table_rows,
        plot_callback=_plot_case_bars,
        col_widths=[0.18, 0.10, 0.12, 0.11, 0.12, 0.27, 0.10],
    )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s04_guide

    guide_path = build_s04_guide(repo_root)
    print(f"Saved: {out_path} | {png_path} | {guide_path}")


if __name__ == "__main__":
    main()
