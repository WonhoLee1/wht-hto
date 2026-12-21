"""Stage 1 [S02]: 3D MBB Beam (1-pln-y Symmetry, MINDIM, OC vs NLopt LD_CCSAQ vs LD_MMA)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    is_kratos_available,
)
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification


def _build_rbe_load_vector(prob: DesignProblem, force_N: tuple[float, float, float], moment_Nmm: tuple[float, float, float]) -> np.ndarray:
    """Assemble global nodal load vector (N) from a 6-DoF joint load via RBE3 distribution."""
    f_rbe = distribute_6dof_rbe_load(
        prob.mesh.coords,
        prob.load_nodes,
        np.asarray(force_N, dtype=np.float64),
        np.asarray(moment_Nmm, dtype=np.float64),
    )
    f_glob = np.zeros(prob.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
    return f_glob


def _solve_fem_disp(prob: DesignProblem, rho_3d: np.ndarray, f_glob: np.ndarray, penal: float = 3.0) -> np.ndarray:
    """Compute exact 3D FEM displacement vector for static parity comparison."""
    fixed_dofs = np.concatenate([3 * prob.fixed_nodes + d for d in range(3)])
    free_mask = np.ones(prob.mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    K_ff = prob.mesh.assemble_K(rho_3d, penal=penal)[free_dofs][:, free_dofs].tocsc()
    u = np.zeros(prob.mesh.n_dof, dtype=np.float64)
    u[free_dofs] = splu(K_ff).solve(f_glob[free_dofs])
    return u


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 [S02] 3D MBB Symmetry & Optimizer Benchmark")
    parser.add_argument("--nx", type=int, default=28)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=10)
    parser.add_argument("--vol-frac", type=float, default=0.40)
    parser.add_argument("--n-iter", type=int, default=36)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 cross-check")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    force_n = (0.0, 0.0, -1200.0)
    moment_nmm = (0.0, 20000.0, 0.0)

    print(
        f"=== Stage 1 [S02] 3D MBB Symmetry Benchmark "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, n_iter={args.n_iter}, kratos={use_kratos}) ==="
    )

    records: list[dict[str, Any]] = []
    results_map: dict[str, Any] = {}
    for opt_name in ("oc", "nlopt_ccsaq", "nlopt_mma"):
        prob = (
            DesignProblem.from_box(
                nx=args.nx,
                ny=args.ny,
                nz=args.nz,
                Lx=480.0,
                Ly=120.0,
                Lz=160.0,
                material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
            )
            .set_manufacturing(symmetry="1-pln-y", mindim_voxels=1)
            .add_loadcase(ForceLoadCase(name="MBB_3pt", force_N=force_n, moment_Nmm=moment_nmm))
        )
        t0 = time.perf_counter()
        res = prob.solve(
            vol_frac=args.vol_frac,
            n_iter=args.n_iter,
            beta_max=8.0,
            optimizer=opt_name,  # type: ignore[arg-type]
        )
        elapsed_s = time.perf_counter() - t0
        sym_err = float(np.max(np.abs(res.rho_3d - res.rho_3d[:, ::-1, :])))

        rec: dict[str, Any] = {
            "optimizer": opt_name,
            "elapsed_s": round(elapsed_s, 3),
            "initial_compliance_Nmm": round(float(res.compliance_history[0]), 3),
            "final_compliance_Nmm": round(float(res.compliance_history[-1]), 3),
            "max_disp_mm": round(float(res.max_disp_mm), 5),
            "actual_vol_frac": round(float(res.actual_vol_frac), 4),
            "mass_g": round(float(res.mass_g), 1),
            "f1_hz": round(float(res.f1_hz), 2),
            "symmetry_err": float(f"{sym_err:.3e}"),
            "grayness_mnd_pct": res.metadata.get("grayness_mnd_pct"),
            "connected": bool(res.connectivity.hubs_connected_26),
            "connected_6": bool(res.connectivity.hubs_connected),
            "n_components": int(res.connectivity.n_components_26),
            "n_components_6": int(res.connectivity.n_components),
            "outer_stages": len(res.metadata.get("outer_esl_history", [])),
            "nlopt_evals": int(res.metadata.get("constraints", {}).get("nlopt_evals", 0)),
            "kratos": None,
        }

        if use_kratos:
            f_glob = _build_rbe_load_vector(prob, force_n, moment_nmm)
            u_fem = _solve_fem_disp(prob, res.cleaned_rho_3d, f_glob)
            kr_stat = run_kratos_static_verification(
                prob.mesh,
                res.cleaned_rho_3d,
                f_glob,
                fixed_nodes=prob.fixed_nodes,
            )
            u_rel_err = float(np.linalg.norm(kr_stat.u_glob - u_fem) / max(float(np.linalg.norm(u_fem)), 1e-18))
            kr_mod = run_kratos_eigenvalue_verification(
                prob.mesh,
                res.cleaned_rho_3d,
                n_modes=3,
                lumped_mass=False,
                fixed_nodes=prob.fixed_nodes,
            )
            rec["kratos"] = {
                "static_u_rel_err": float(f"{u_rel_err:.3e}"),
                "max_disp_mm": round(float(kr_stat.max_disp_mm), 5),
                "vm_p99_mpa": round(float(kr_stat.vm_p99_mpa), 3),
                "consistent_freqs_hz": [round(float(f), 2) for f in kr_mod.frequencies_hz],
            }

        records.append(rec)
        results_map[opt_name] = res
        kr_str = (
            f" | Kratos u_err={rec['kratos']['static_u_rel_err']:.2e}, f1={rec['kratos']['consistent_freqs_hz'][0]:.1f}Hz"
            if rec["kratos"]
            else ""
        )
        print(
            f"  [{opt_name:11s}] t={elapsed_s:5.2f}s | C={rec['final_compliance_Nmm']:9.2f} N*mm "
            f"| vf={rec['actual_vol_frac']:.4f} | sym_err={sym_err:.1e} "
            f"| Mnd={rec['grayness_mnd_pct']}% | Conn={rec['connected']}{kr_str}"
        )

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s02_mbb_summary.json"
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    panels: list[TopologyPanelSpec] = []
    for rec in records:
        opt_name = rec["optimizer"]
        res_obj = results_map[opt_name]
        thr = 0.45 if rec["connected"] else 0.35
        conn_tag = "OK" if rec["connected"] else "WARN (raw ≥0.35)"
        panels.append(
            TopologyPanelSpec(
                title=f"MBB — {opt_name}",
                subtitle=f"C={rec['final_compliance_Nmm']:.1f} N·mm, vf={rec['actual_vol_frac']:.3f}, Conn={conn_tag}",
                mesh=res_obj.mesh,
                rho_3d=res_obj.rho_3d,
                field_3d=res_obj.rho_3d,
                solid_threshold=thr,
            )
        )

    def _plot_conv(ax) -> None:
        for opt_name, col in (("oc", "#0F766E"), ("nlopt_ccsaq", "#2563EB"), ("nlopt_mma", "#D97706")):
            hist = results_map[opt_name].compliance_history
            ax.plot(range(1, len(hist) + 1), hist, marker="o", ms=3, lw=1.6, color=col, label=opt_name)
        ax.set_yscale("log")
        ax.set_xlabel("Iteration / Eval")
        ax.set_ylabel("Compliance (N·mm, log)")
        ax.set_title("수렴 이력 비교 (OC vs NLopt)")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, fontsize=7.6)

    table_rows = []
    for rec in records:
        kr_u = f"{rec['kratos']['static_u_rel_err']:.1e}" if rec["kratos"] else "-"
        kr_f1 = f"{rec['kratos']['consistent_freqs_hz'][0]:.1f}" if rec["kratos"] else "-"
        table_rows.append([
            rec["optimizer"],
            f"{rec['elapsed_s']:.2f} s",
            f"{rec['final_compliance_Nmm']:.1f}",
            f"{rec['actual_vol_frac']:.3f}",
            f"{rec['symmetry_err']:.1e}",
            f"{rec['grayness_mnd_pct']}%",
            "OK" if rec["connected"] else "WARN",
            f"{kr_u} / {kr_f1}",
        ])

    png_path = out_dir / "s02_mbb_dashboard.png"
    BenchmarkDashboardBuilder().render_dashboard(
        png_path,
        suptitle="Stage 1 [S02] 3D MBB Beam — 대칭 제약 & 옵티마이저 비교 대시보드",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (480×120×160 mm) · vf={args.vol_frac} · n_iter={args.n_iter} · 1-pln-y 대칭 · MINDIM=1",
        panels=panels,
        cbar_label="Element Density ρ",
        table_title="옵티마이저별 성능 및 Kratos 10.4.4 정합성 요약",
        table_headers=["Optimizer", "Time", "C (N·mm)", "vf", "sym_err", "Mnd", "Conn", "Kratos err / f1(Hz)"],
        table_rows=table_rows,
        plot_callback=_plot_conv,
        cmap_name="pasteljet",
        col_widths=[0.15, 0.09, 0.13, 0.09, 0.11, 0.09, 0.09, 0.25],
    )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s02_guide

    guide_path = build_s02_guide(repo_root)
    print(f"Saved: {out_path} | {png_path} | {guide_path}")


if __name__ == "__main__":
    main()
