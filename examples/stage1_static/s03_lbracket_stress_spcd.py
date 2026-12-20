"""Stage 1 [S03]: 3D L-Bracket (P-norm Stress Constraint, SPCD Enforced Displacement, Kratos Parity)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    TopologyPanelSpec,
    compute_element_von_mises_3d,
    evaluate_pnorm_stress_constraint,
    is_kratos_available,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.mbd.enforced_motion import solve_with_enforced_displacement
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d

FIGSIZE_STRESS: tuple[float, float] = (11.5, 4.8)


def _edofs(prob: DesignProblem) -> np.ndarray:
    mesh = prob.mesh
    ed = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        ed[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        ed[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        ed[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    return ed


def _free_fixed_dofs(prob: DesignProblem) -> tuple[np.ndarray, np.ndarray]:
    fixed_dofs = np.concatenate([3 * prob.fixed_nodes + d for d in range(3)])
    free_mask = np.ones(prob.mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    return np.flatnonzero(free_mask), fixed_dofs


def _assemble_tip_load(prob: DesignProblem, force_n: tuple[float, float, float]) -> np.ndarray:
    f_rbe = distribute_6dof_rbe_load(
        prob.mesh.coords,
        prob.load_nodes,
        np.asarray(force_n, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    f_glob = np.zeros(prob.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
    return f_glob


def _evaluate_stress_stats(
    prob: DesignProblem,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    *,
    penal: float = 3.0,
    solid_threshold: float = 0.45,
) -> dict[str, Any]:
    free_dofs, _ = _free_fixed_dofs(prob)
    edofs = _edofs(prob)
    K_ff = prob.mesh.assemble_K(rho_3d, penal=penal)[free_dofs][:, free_dofs].tocsc()
    lu = splu(K_ff)
    u = np.zeros(prob.mesh.n_dof, dtype=np.float64)
    u[free_dofs] = lu.solve(f_glob[free_dofs])
    vm, _, _ = compute_element_von_mises_3d(prob.mesh, u, edofs)
    nonvoid = ~prob.void_mask
    solid = (rho_3d >= solid_threshold) & nonvoid
    vm_3d = vm.reshape(prob.mesh.nx, prob.mesh.ny, prob.mesh.nz)
    _, _, sigma_pn, _ = evaluate_pnorm_stress_constraint(
        prob.mesh,
        rho_3d,
        free_dofs,
        edofs,
        lu,
        [u],
        [None],
        100.0,
        active_mask=nonvoid,
        penal=penal,
        p_norm=8.0,
        q_relax=0.5,
    )
    solid_vm = vm_3d[solid] if np.any(solid) else np.array([0.0], dtype=np.float64)
    return {
        "u": u,
        "vm_3d": vm_3d,
        "sigma_pnorm_mpa": float(sigma_pn),
        "vm_max_solid_mpa": float(np.max(solid_vm)),
        "vm_p99_solid_mpa": float(np.percentile(solid_vm, 99.0)),
    }


def _save_lbracket_stress_plot(
    out_path: Path,
    prob: DesignProblem,
    rho_base: np.ndarray,
    vm_base: np.ndarray,
    rho_stress: np.ndarray,
    vm_stress: np.ndarray,
    title_base: str,
    title_stress: str,
    solid_threshold: float = 0.45,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 9
    mesh = prob.mesh
    s_b = (rho_base >= solid_threshold) & (~prob.void_mask)
    s_s = (rho_stress >= solid_threshold) & (~prob.void_mask)
    vmax = max(
        float(np.max(vm_base[s_b])) if np.any(s_b) else 0.0,
        float(np.max(vm_stress[s_s])) if np.any(s_s) else 0.0,
        1e-12,
    )

    fig = plt.figure(figsize=FIGSIZE_STRESS, dpi=130)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    render_voxel_blocks_3d(ax1, s_b, vm_base, mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
    ax1.set_title(title_base)
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")

    mappable = render_voxel_blocks_3d(ax2, s_s, vm_stress, mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
    ax2.set_title(title_stress)
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_zlabel("Z (mm)")

    fig.suptitle("Stage 1 [S03] 3D L-Bracket — Baseline vs P-norm Stress-Constrained TO", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 0.90, 0.93))
    cax = fig.add_axes((0.91, 0.20, 0.018, 0.62))
    fig.colorbar(mappable, cax=cax, label="Element von Mises Stress (MPa)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _build_lbracket_problem(n: int = 14, ny: int = 6) -> DesignProblem:
    """Build a 3D L-Bracket ``n x ny x n`` (200x60x200 mm) matching M03 cutout geometry."""
    mesh = StructuredHexMesh3D(
        nx=n, ny=ny, nz=n, Lx=200.0, Ly=60.0, Lz=200.0, E0=70_000.0, nu=0.33, rho_mat=2700.0 * 1e-12
    )
    cut = int(0.45 * n)
    void_mask = np.zeros((n, ny, n), dtype=bool)
    void_mask[cut:, :, cut:] = True
    non_design = np.zeros((n, ny, n), dtype=bool)
    non_design[:cut, :, -1] = True
    non_design[-1, :, :cut] = True
    fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 2], mesh.zs[-1]) & (mesh.coords[:, 0] <= mesh.xs[cut] + 1e-6))
    load_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx) & (mesh.coords[:, 2] <= mesh.zs[cut] + 1e-6))
    return DesignProblem(
        mesh=mesh,
        void_mask=void_mask,
        non_design_mask=non_design,
        fixed_nodes=fixed_nodes,
        load_nodes=load_nodes,
        arrow_origin=[mesh.Lx, 0.0, -0.25 * mesh.Lz],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 [S03] 3D L-Bracket Stress & SPCD Benchmark")
    parser.add_argument("--n", type=int, default=14, help="X/Z voxel count (default: 14 -> 14x6x14)")
    parser.add_argument("--ny", type=int, default=6, help="Y-thickness voxel count (default: 6)")
    parser.add_argument("--vol-frac", type=float, default=0.42)
    parser.add_argument("--base-iter", type=int, default=36)
    parser.add_argument("--stress-iter", type=int, default=60)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 cross-check")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    force_n = (0.0, 0.0, -800.0)
    print(f"=== Stage 1 [S03] 3D L-Bracket ({args.n}x{args.ny}x{args.n}, P-norm Stress + SPCD, kratos={use_kratos}) ===")

    # (a) Baseline compliance TO
    prob_base = _build_lbracket_problem(args.n, args.ny)
    prob_base.set_manufacturing(symmetry="1-pln-y").add_loadcase(ForceLoadCase(name="TipZ", force_N=force_n))
    res_base = prob_base.solve(vol_frac=args.vol_frac, n_iter=args.base_iter, beta_max=8.0, optimizer="nlopt_ccsaq")
    f_glob = _assemble_tip_load(prob_base, force_n)
    st_base = _evaluate_stress_stats(prob_base, res_base.rho_3d, f_glob)
    sigma_limit = round(0.90 * st_base["sigma_pnorm_mpa"], 3)

    # (b) Stress-constrained TO (NLopt LD_CCSAQ + Le et al. 2010 qp-relaxed P-norm)
    prob_stress = _build_lbracket_problem(args.n, args.ny)
    prob_stress.set_manufacturing(symmetry="1-pln-y").add_loadcase(ForceLoadCase(name="TipZ", force_N=force_n))
    res_stress = prob_stress.solve(
        vol_frac=args.vol_frac,
        n_iter=args.stress_iter,
        beta_max=8.0,
        optimizer="nlopt_ccsaq",
        max_stress_mpa=sigma_limit,
    )
    st_stress = _evaluate_stress_stats(prob_stress, res_stress.rho_3d, f_glob)

    # (c) Enforced displacement (SPCD) TO & exact reaction force equilibrium check
    prob_spcd = _build_lbracket_problem(args.n, args.ny)
    prob_spcd.set_manufacturing(symmetry="1-pln-y").add_loadcase(
        EnforcedMotionLoadCase(name="SPCD_Z", disp_mm=(0.0, 0.0, -0.5))
    )
    res_spcd = prob_spcd.solve(vol_frac=args.vol_frac, n_iter=20, beta_max=8.0, optimizer="oc")
    _, fixed_dofs = _free_fixed_dofs(prob_spcd)
    spcd_dofs = np.concatenate([3 * prob_spcd.load_nodes + d for d in range(3)])
    spcd_vals = np.concatenate([
        np.zeros(prob_spcd.load_nodes.size, dtype=np.float64),
        np.zeros(prob_spcd.load_nodes.size, dtype=np.float64),
        np.full(prob_spcd.load_nodes.size, -0.5, dtype=np.float64),
    ])
    prescribed = np.concatenate([fixed_dofs, spcd_dofs])
    prescribed_vals = np.concatenate([np.zeros(fixed_dofs.size, dtype=np.float64), spcd_vals])
    K_spcd = prob_spcd.mesh.assemble_K(res_spcd.cleaned_rho_3d, penal=3.0)
    u_spcd, rxn = solve_with_enforced_displacement(K_spcd, np.zeros(prob_spcd.mesh.n_dof), prescribed, prescribed_vals)
    vm_spcd_flat, _, _ = compute_element_von_mises_3d(prob_spcd.mesh, u_spcd, _edofs(prob_spcd))
    vm_spcd_3d = vm_spcd_flat.reshape(prob_spcd.mesh.nx, prob_spcd.mesh.ny, prob_spcd.mesh.nz)
    solid_spcd = (res_spcd.rho_3d >= 0.45) & (~prob_spcd.void_mask)
    vm_spcd_max = float(np.max(vm_spcd_3d[solid_spcd])) if np.any(solid_spcd) else float(np.max(vm_spcd_3d))
    r_fix = rxn[: fixed_dofs.size].reshape(3, -1).sum(axis=1)
    r_spcd = rxn[fixed_dofs.size :].reshape(3, -1).sum(axis=1)
    spcd_eq_err = float(np.linalg.norm(r_fix + r_spcd) / max(float(np.linalg.norm(r_spcd)), 1e-12))

    # Optional Kratos 10.4.4 linear static parity check
    kr_out: dict[str, Any] | None = None
    if use_kratos:
        kr_b = run_kratos_static_verification(
            prob_base.mesh, res_base.rho_3d, f_glob, fixed_nodes=prob_base.fixed_nodes
        )
        kr_s = run_kratos_static_verification(
            prob_stress.mesh, res_stress.rho_3d, f_glob, fixed_nodes=prob_stress.fixed_nodes
        )
        err_b = float(np.linalg.norm(kr_b.u_glob - st_base["u"]) / max(float(np.linalg.norm(st_base["u"])), 1e-18))
        err_s = float(np.linalg.norm(kr_s.u_glob - st_stress["u"]) / max(float(np.linalg.norm(st_stress["u"])), 1e-18))
        kr_out = {
            "baseline_u_rel_err": float(f"{err_b:.3e}"),
            "baseline_vm_p99_mpa": round(float(kr_b.vm_p99_mpa), 3),
            "baseline_vm_max_mpa": round(float(kr_b.vm_max_mpa), 3),
            "stress_u_rel_err": float(f"{err_s:.3e}"),
            "stress_vm_p99_mpa": round(float(kr_s.vm_p99_mpa), 3),
            "stress_vm_max_mpa": round(float(kr_s.vm_max_mpa), 3),
        }

    pnorm_red_pct = 100.0 * (st_base["sigma_pnorm_mpa"] - st_stress["sigma_pnorm_mpa"]) / max(st_base["sigma_pnorm_mpa"], 1e-12)
    summary: dict[str, Any] = {
        "sigma_limit_mpa": sigma_limit,
        "baseline": {
            "compliance_Nmm": round(float(res_base.compliance_history[-1]), 3),
            "sigma_pnorm_mpa": round(st_base["sigma_pnorm_mpa"], 3),
            "vm_p99_solid_mpa": round(st_base["vm_p99_solid_mpa"], 3),
            "vm_max_solid_mpa": round(st_base["vm_max_solid_mpa"], 3),
            "actual_vol_frac": round(float(res_base.actual_vol_frac), 4),
            "connected": bool(res_base.connectivity.hubs_connected_26),
            "connected_6": bool(res_base.connectivity.hubs_connected),
        },
        "stress_constrained": {
            "compliance_Nmm": round(float(res_stress.compliance_history[-1]), 3),
            "sigma_pnorm_mpa": round(st_stress["sigma_pnorm_mpa"], 3),
            "vm_p99_solid_mpa": round(st_stress["vm_p99_solid_mpa"], 3),
            "vm_max_solid_mpa": round(st_stress["vm_max_solid_mpa"], 3),
            "actual_vol_frac": round(float(res_stress.actual_vol_frac), 4),
            "connected": bool(res_stress.connectivity.hubs_connected_26),
            "connected_6": bool(res_stress.connectivity.hubs_connected),
            "pnorm_reduction_pct": round(pnorm_red_pct, 2),
        },
        "spcd_case": {
            "compliance_Nmm": round(float(res_spcd.compliance_history[-1]), 3),
            "vm_max_solid_mpa": round(vm_spcd_max, 3),
            "actual_vol_frac": round(float(res_spcd.actual_vol_frac), 4),
            "connected": bool(res_spcd.connectivity.hubs_connected_26),
            "connected_6": bool(res_spcd.connectivity.hubs_connected),
            "reaction_fixed_N": [round(float(v), 3) for v in r_fix],
            "reaction_spcd_N": [round(float(v), 3) for v in r_spcd],
            "equilibrium_rel_err": float(f"{spcd_eq_err:.3e}"),
        },
        "kratos": kr_out,
    }

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "s03_lbracket_summary.json"
    png_path = out_dir / "s03_lbracket_stress_3d.png"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_lbracket_stress_plot(
        png_path,
        prob_base,
        res_base.rho_3d,
        st_base["vm_3d"],
        res_stress.rho_3d,
        st_stress["vm_3d"],
        title_base=f"Baseline\nPN={st_base['sigma_pnorm_mpa']:.2f} MPa, max={st_base['vm_max_solid_mpa']:.2f} MPa",
        title_stress=f"Stress-Constrained (lim={sigma_limit:.2f})\nPN={st_stress['sigma_pnorm_mpa']:.2f} MPa ({pnorm_red_pct:+.1f}%)",
    )

    dash_path = out_dir / "s03_lbracket_dashboard.png"

    def _plot_lbracket_diag(ax) -> None:
        h_b = res_base.compliance_history
        h_s = res_stress.compliance_history
        ax.plot(range(1, len(h_b) + 1), h_b, lw=1.6, marker="o", ms=3, color="#0F766E", label=f"Baseline (PN={st_base['sigma_pnorm_mpa']:.2f} MPa)")
        ax.plot(range(1, len(h_s) + 1), h_s, lw=1.6, marker="s", ms=3, color="#DC2626", label=f"Stress TO (PN={st_stress['sigma_pnorm_mpa']:.2f} MPa)")
        ax.set_xlabel("NLopt Evaluation")
        ax.set_ylabel("Compliance (N·mm)")
        ax.set_title(f"컴플라이언스 수렴 및 응력 완화 (PN {pnorm_red_pct:+.1f}%)")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=True, fontsize=7.6)

    kr_base_str = f"{kr_out['baseline_u_rel_err']:.1e}" if kr_out else "-"
    kr_str_str = f"{kr_out['stress_u_rel_err']:.1e}" if kr_out else "-"
    vm_base_norm = st_base["vm_3d"] / max(st_base["vm_max_solid_mpa"], 1e-12)
    vm_stress_norm = st_stress["vm_3d"] / max(st_stress["vm_max_solid_mpa"], 1e-12)
    vm_spcd_norm = vm_spcd_3d / max(vm_spcd_max, 1e-12)
    BenchmarkDashboardBuilder().render_dashboard(
        dash_path,
        suptitle="Stage 1 [S03] 3D L-Bracket — P-norm 응력 제약 & SPCD 대시보드",
        subtitle=f"M03 ({args.n}×{args.ny}×{args.n}, 200×60×200 mm) · vf={args.vol_frac} · 1-pln-y 대칭 · Fz=-800 N / SPCD -0.5 mm · σ_lim={sigma_limit:.2f} MPa",
        panels=[
            TopologyPanelSpec(
                title="Baseline 컴플라이언스 TO",
                subtitle=f"C={summary['baseline']['compliance_Nmm']:.1f}, PN={st_base['sigma_pnorm_mpa']:.2f}, max={st_base['vm_max_solid_mpa']:.2f} MPa",
                mesh=prob_base.mesh,
                rho_3d=res_base.rho_3d,
                field_3d=vm_base_norm,
                void_mask=prob_base.void_mask,
                solid_threshold=0.45,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                title="P-norm 응력 제약 TO (Le et al. 2010)",
                subtitle=f"C={summary['stress_constrained']['compliance_Nmm']:.1f}, PN={st_stress['sigma_pnorm_mpa']:.2f} ({pnorm_red_pct:+.1f}%), max={st_stress['vm_max_solid_mpa']:.2f} MPa",
                mesh=prob_stress.mesh,
                rho_3d=res_stress.rho_3d,
                field_3d=vm_stress_norm,
                void_mask=prob_stress.void_mask,
                solid_threshold=0.45,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                title="SPCD 강제 변위 TO (Uz = -0.5 mm)",
                subtitle=f"Rz={float(r_spcd[2])/1000:.1f} kN, eq={spcd_eq_err:.1e}, max={vm_spcd_max:.1f} MPa",
                mesh=prob_spcd.mesh,
                rho_3d=res_spcd.rho_3d,
                field_3d=vm_spcd_norm,
                void_mask=prob_spcd.void_mask,
                solid_threshold=0.45,
                elev=20.0,
                azim=-62.0,
            ),
        ],
        cbar_label="Normalized von Mises Stress (σ / σ_max)",
        table_title="L-Bracket 응력 제약 · SPCD · Kratos 10.4.4 검증 요약",
        table_headers=["Case", "C (N·mm)", "PN (MPa)", "vm_max (MPa)", "vf", "Conn", "Kratos u_err / Rz"],
        table_rows=[
            ["Baseline TO", f"{summary['baseline']['compliance_Nmm']:.2f}", f"{st_base['sigma_pnorm_mpa']:.2f}", f"{st_base['vm_max_solid_mpa']:.2f}", f"{res_base.actual_vol_frac:.3f}", "OK" if res_base.connectivity.hubs_connected_26 else "WARN", kr_base_str],
            ["Stress-Constr TO", f"{summary['stress_constrained']['compliance_Nmm']:.2f}", f"{st_stress['sigma_pnorm_mpa']:.2f}", f"{st_stress['vm_max_solid_mpa']:.2f}", f"{res_stress.actual_vol_frac:.3f}", "OK" if res_stress.connectivity.hubs_connected_26 else "WARN", kr_str_str],
            ["SPCD (-0.5 mm)", f"{summary['spcd_case']['compliance_Nmm']:.1f}", "-", f"{vm_spcd_max:.1f} (eq:{spcd_eq_err:.1e})", f"{res_spcd.actual_vol_frac:.3f}", "OK" if res_spcd.connectivity.hubs_connected_26 else "WARN", "Rz=" + f"{float(r_spcd[2])/1000:.1f}kN"],
        ],
        plot_callback=_plot_lbracket_diag,
        col_widths=[0.20, 0.12, 0.10, 0.21, 0.08, 0.08, 0.21],
    )

    print(
        f"  Baseline: C={summary['baseline']['compliance_Nmm']:.2f}, PN={st_base['sigma_pnorm_mpa']:.2f} MPa, "
        f"vmMax={st_base['vm_max_solid_mpa']:.2f} MPa"
    )
    print(
        f"  StressTO: C={summary['stress_constrained']['compliance_Nmm']:.2f}, PN={st_stress['sigma_pnorm_mpa']:.2f} MPa "
        f"({pnorm_red_pct:+.2f}%), vmMax={st_stress['vm_max_solid_mpa']:.2f} MPa"
    )
    print(f"  SPCD    : eq_err={spcd_eq_err:.2e}, R_spcd={summary['spcd_case']['reaction_spcd_N']}")
    if kr_out:
        print(f"  Kratos  : base_u_err={kr_out['baseline_u_rel_err']:.2e}, stress_u_err={kr_out['stress_u_rel_err']:.2e}")
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s03_guide

    guide_path = build_s03_guide(repo_root)
    print(f"Saved: {json_path} | {png_path} | {dash_path} | {guide_path}")


if __name__ == "__main__":
    main()
