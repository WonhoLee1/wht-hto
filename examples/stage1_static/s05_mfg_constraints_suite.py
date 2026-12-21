"""Stage 1 [S05]: Manufacturing Constraints Suite (Symmetry, Single Draw, Extrusion, AM Overhang)."""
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
)


def _count_unsupported_overhang(rho_interior: np.ndarray, solid_threshold: float = 0.45) -> int:
    """Count solid voxels at z >= 1 lacking any solid support in their 3x3 base footprint at z-1."""
    solid = rho_interior >= solid_threshold
    nx, ny, nz = solid.shape
    unsupported = 0
    for k in range(1, nz):
        prev = np.pad(solid[:, :, k - 1], 1, mode="constant", constant_values=False)
        supported = np.zeros((nx, ny), dtype=bool)
        for di in range(3):
            for dj in range(3):
                supported |= prev[di : di + nx, dj : dj + ny]
        unsupported += int(np.sum(solid[:, :, k] & (~supported)))
    return unsupported


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 [S05] Manufacturing Constraints Suite")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--vol-frac", type=float, default=0.42)
    parser.add_argument("--n-iter", type=int, default=40)
    parser.add_argument("--no-kratos", action="store_true", help="Accepted for CLI consistency across benchmarks")
    args = parser.parse_args()

    cases: list[tuple[str, str, str]] = [
        ("none", "none", "none"),
        ("1-pln-y", "1-pln-y", "none"),
        ("single_draw", "none", "single_draw"),
        ("extrusion", "none", "extrusion"),
        ("am_overhang", "none", "am_overhang"),
    ]

    print(
        f"=== Stage 1 [S05] Manufacturing Constraints Suite "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, n_iter={args.n_iter}) ==="
    )

    records: list[dict[str, Any]] = []
    panels: list[TopologyPanelSpec] = []
    base_c: float | None = None
    for label, sym, proc in cases:
        prob = (
            DesignProblem.from_box(
                nx=args.nx,
                ny=args.ny,
                nz=args.nz,
                Lx=360.0,
                Ly=100.0,
                Lz=120.0,
                material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
            )
            .set_manufacturing(symmetry=sym, process_constraint=proc)
            .add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -1000.0)))
        )
        t0 = time.perf_counter()
        res = prob.solve(vol_frac=args.vol_frac, n_iter=args.n_iter, beta_max=8.0, optimizer="oc")
        elapsed_s = time.perf_counter() - t0
        c_val = float(res.compliance_history[-1])
        if base_c is None:
            base_c = c_val
        tradeoff_pct = 100.0 * (c_val - base_c) / max(base_c, 1e-12)

        rho_d = res.rho_3d[1:-1, :, :]
        sym_err = float(np.max(np.abs(rho_d - rho_d[:, ::-1, :])))
        undercut_cnt = int(np.sum(np.diff(rho_d, axis=2) > 1e-6))
        extr_spread = float(np.max(np.ptp(rho_d, axis=1)))
        # Measure AM overhang on the full domain so solid fixed/load endplates count as real supports
        overhang_cnt = _count_unsupported_overhang(res.rho_3d, solid_threshold=0.45)

        rec: dict[str, Any] = {
            "constraint": label,
            "elapsed_s": round(elapsed_s, 3),
            "compliance_Nmm": round(c_val, 3),
            "tradeoff_pct": round(tradeoff_pct, 2),
            "actual_vol_frac": round(float(res.actual_vol_frac), 4),
            "connected": bool(res.connectivity.hubs_connected_26),
            "connected_6": bool(res.connectivity.hubs_connected),
            "sym_err_y": float(f"{sym_err:.3e}"),
            "draw_undercut_count": undercut_cnt,
            "extrusion_max_spread_y": float(f"{extr_spread:.3e}"),
            "am_unsupported_count": overhang_cnt,
        }
        records.append(rec)
        panels.append(
            TopologyPanelSpec(
                title=f"제조 제약: {label}",
                subtitle=f"C={c_val:.1f} N·mm ({tradeoff_pct:+.1f}%), Conn={'OK' if rec['connected'] else 'WARN'}",
                mesh=res.mesh,
                rho_3d=res.rho_3d,
                field_3d=res.rho_3d,
                solid_threshold=0.45 if rec["connected"] else 0.35,
            )
        )
        print(
            f"  [{label:11s}] t={elapsed_s:4.2f}s | C={c_val:8.2f} ({tradeoff_pct:+5.2f}%) "
            f"| sym={sym_err:.1e} | undercuts={undercut_cnt} | extr_sp={extr_spread:.1e} | overh={overhang_cnt}"
        )

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s05_mfg_summary.json"
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    table_rows = [
        [
            r["constraint"],
            f"{r['compliance_Nmm']:.0f}",
            f"{r['tradeoff_pct']:+.1f}%",
            f"{r['sym_err_y']:.0e}",
            str(r["draw_undercut_count"]),
            f"{r['extrusion_max_spread_y']:.0e}",
            str(r["am_unsupported_count"]),
        ]
        for r in records
    ]
    png_path = out_dir / "s05_mfg_dashboard.png"
    BenchmarkDashboardBuilder().render_multi_topology_dashboard(
        png_path,
        suptitle="Stage 1 [S05] 제조 공정 제약 통합 검증 스위트 (5종 3D 위상 & 위반율 감사)",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (360×100×120 mm) · vf={args.vol_frac} · n_iter={args.n_iter} · OC · Fz=-1000 N",
        panels=panels,
        cbar_label="Element Density ρ",
        table_title="공정 제약 위반율 및 컴플라이언스 트레이드오프",
        table_headers=["제약", "C", "ΔC%", "sym", "undercut", "extr", "overh"],
        table_rows=table_rows,
        cmap_name="pasteljet",
        col_widths=[0.22, 0.14, 0.14, 0.12, 0.14, 0.12, 0.12],
        table_fontsize=7.2,
    )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s05_guide

    guide_path = build_s05_guide(repo_root)
    print(f"Saved: {out_path} | {png_path} | {guide_path}")


if __name__ == "__main__":
    main()
