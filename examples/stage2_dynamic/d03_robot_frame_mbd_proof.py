"""Stage 2 [D03]: Robot Frame MBD 6-DoF + D'Alembert Inertia + Kratos 10.4.4 Static vs Dynamic ESL Proof."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    DynamicMBDLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    is_kratos_available,
    run_static_vs_dynamic_kratos_proof,
)
from wht_hto.dynamics.esl_extractor import select_esl_peak_timesteps
from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load, verify_nodal_resultant
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv
from wht_hto.mbd.inertia_loads import compute_dalembert_nodal_forces
from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d

DEFAULT_PROFILES = [
    "data/profiles/shank_walking_70kg.csv",
    "data/profiles/shank_running_70kg.csv",
    "data/profiles/thigh_running_70kg.csv",
    "data/profiles/ankle_multigait_70kg.csv",
    "data/profiles/leg_jump_landing_70kg.csv",
]

FIGSIZE_COMPARE: tuple[float, float] = (12.0, 4.8)


def run_single_profile_verification(
    mesh: StructuredHexMesh3D,
    profile_path: Path,
    *,
    load_nodes: np.ndarray | None = None,
    void_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Run fast RBE equilibrium, D'Alembert inertia, ESL extraction, and connectivity check on one CSV."""
    ts = load_mbd_csv(profile_path, frame="body", input_units="mm_N_s")
    dt = float(ts.t[1] - ts.t[0])
    i_peak = int(np.argmax(np.linalg.norm(ts.force_B, axis=1)))
    ld_nodes = mesh.axis_B_nodes if load_nodes is None else np.asarray(load_nodes, dtype=np.int64)

    # 1. 6-DoF RBE distribution & exact static equilibrium check at peak load
    f_rbe = distribute_6dof_rbe_load(
        mesh.coords, ld_nodes, ts.force_B[i_peak], ts.moment_B[i_peak]
    )
    F_chk, M_chk = verify_nodal_resultant(mesh.coords, ld_nodes, f_rbe)
    df_err = float(np.linalg.norm(F_chk - ts.force_B[i_peak]))
    dm_err = float(np.linalg.norm(M_chk - ts.moment_B[i_peak]))

    # 2. 3D D'Alembert inertia nodal force at peak acceleration
    rho = np.full((mesh.nx, mesh.ny, mesh.nz), 0.35, dtype=np.float64)
    if void_mask is not None:
        rho[np.asarray(void_mask, dtype=bool)] = 1e-3
    i_acc = int(np.argmax(np.linalg.norm(ts.a_G_B, axis=1)))
    f_inert = compute_dalembert_nodal_forces(
        mesh, rho, ts.a_G_B[i_acc], ts.omega_B[i_acc], ts.alpha_B[i_acc], ts.gravity_B[i_acc]
    )

    # 3. Modal Newmark-beta transient integration & ESL critical timestep extraction
    omegas = 2.0 * np.pi * np.array([95.0, 240.0, 480.0], dtype=np.float64)
    p_modal = np.vstack([
        ts.force_B[:, 0] * 1e-3,
        ts.moment_B[:, 1] * 1e-6,
        ts.force_B[:, 2] * 1e-3,
    ])
    _, _, U_dyn = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=0.03)
    esl_idx = select_esl_peak_timesteps(U_dyn, ts.force_B, ts.moment_B, max_loadcases=5, min_sep=15)

    # 4. 3D connectivity gate check
    conn_rep = check_and_clean_connectivity(rho, solid_threshold=0.3)

    return {
        "profile": profile_path.name,
        "steps": len(ts.t),
        "max_Fx_N": float(np.max(np.abs(ts.force_B[:, 0]))),
        "max_My_Nm": float(np.max(np.abs(ts.moment_B[:, 1])) / 1000.0),
        "max_a_g": float(np.max(np.abs(ts.a_G_B[:, 0])) / 9810.0),
        "inertia_N": float(np.linalg.norm(f_inert)),
        "rbe_err": max(df_err, dm_err),
        "esl_ms": [round(float(ts.t[i] * 1000.0), 1) for i in esl_idx],
        "connected": conn_rep.hubs_connected_26,
        "connected_6": conn_rep.hubs_connected,
    }


def _save_side_by_side_stress_plot(
    out_path: Path,
    profile_name: str,
    res_static: Any,
    res_dynamic: Any,
    kr_st_dyn: Any | None,
    kr_dy_dyn: Any | None,
    solid_threshold: float = 0.45,
) -> Path:
    """Render side-by-side exposed-face solid 3D voxel blocks with a single shared colorbar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 9
    mesh = res_dynamic.mesh
    solid_st = (res_static.cleaned_rho_3d >= solid_threshold) & (~res_static.void_mask)
    solid_dy = (res_dynamic.cleaned_rho_3d >= solid_threshold) & (~res_dynamic.void_mask)

    if kr_st_dyn is not None and kr_dy_dyn is not None:
        field_st = np.where(res_static.void_mask, 0.0, kr_st_dyn.peak_elem_vm_3d)
        field_dy = np.where(res_dynamic.void_mask, 0.0, kr_dy_dyn.peak_elem_vm_3d)
        cbar_label = "Kratos Peak von Mises Stress (MPa)"
        title_st = (
            f"Static Peak TO\n"
            f"vmP99={kr_st_dyn.peak_vm_p99_mpa:.1f} MPa, u={kr_st_dyn.peak_disp_mm:.3f} mm, DAF={kr_st_dyn.kratos_daf:.2f}"
        )
        title_dy = (
            f"Dynamic ESL TO\n"
            f"vmP99={kr_dy_dyn.peak_vm_p99_mpa:.1f} MPa, u={kr_dy_dyn.peak_disp_mm:.3f} mm, DAF={kr_dy_dyn.kratos_daf:.2f}"
        )
    else:
        field_st = res_static.elem_energy_3d
        field_dy = res_dynamic.elem_energy_3d
        cbar_label = "Element Strain Energy (N*mm)"
        title_st = f"Static Peak TO\nu={res_static.max_disp_mm:.3f} mm, f1={res_static.f1_hz:.1f} Hz"
        title_dy = f"Dynamic ESL TO\nu={res_dynamic.max_disp_mm:.3f} mm, f1={res_dynamic.f1_hz:.1f} Hz"

    vmax_st = float(np.max(field_st[solid_st])) if np.any(solid_st) else 0.0
    vmax_dy = float(np.max(field_dy[solid_dy])) if np.any(solid_dy) else 0.0
    vmax = max(vmax_st, vmax_dy, 1e-12)

    fig = plt.figure(figsize=FIGSIZE_COMPARE, dpi=130)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    render_voxel_blocks_3d(ax1, solid_st, field_st, mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
    ax1.set_title(title_st)
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")

    mappable = render_voxel_blocks_3d(ax2, solid_dy, field_dy, mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
    ax2.set_title(title_dy)
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_zlabel("Z (mm)")

    fig.suptitle(f"D03 Static Peak TO vs Dynamic ESL TO — {profile_name}", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 0.90, 0.93))
    cax = fig.add_axes((0.91, 0.20, 0.018, 0.62))
    fig.colorbar(mappable, cax=cax, label=cbar_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_full_d03_profile_proof(
    profile_path: Path,
    *,
    nx: int = 16,
    ny: int = 4,
    nz: int = 6,
    vol_frac: float = 0.38,
    n_iter: int = 30,
    kratos_max_steps: int = 30,
    use_kratos: bool = True,
    optimizer: str = "nlopt_ccsaq",
    min_freq_hz: float | None = None,
    max_stress_mpa: float | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full D03 Static Peak vs Dynamic ESL proof with Kratos 10.4.4 cross-verification."""
    prob = (
        DesignProblem.from_robot_hub_link(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=384.0,
            Ly=80.0,
            Lz=120.0,
            r_sleeve=42.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
    )
    mbd_check = run_single_profile_verification(
        prob.mesh,
        profile_path,
        load_nodes=prob.load_nodes,
        void_mask=prob.void_mask,
    )

    dyn_case = DynamicMBDLoadCase.from_csv(
        profile_path,
        name=profile_path.stem,
        input_units="mm_N_s",
        max_esl_cases=4,
        include_inertia=True,
    )

    proof, details = run_static_vs_dynamic_kratos_proof(
        prob,
        dyn_case,
        vol_frac=vol_frac,
        n_iter=n_iter,
        kratos_max_steps=kratos_max_steps,
        n_modes=6,
        material_mode="simp",
        use_kratos=use_kratos,
        profile_name=profile_path.name,
        optimizer=optimizer,  # type: ignore[arg-type]
        min_freq_hz=min_freq_hz,
        max_stress_mpa=max_stress_mpa,
    )

    res_static = details["static_result"]
    res_dynamic = details["dynamic_result"]
    kr_st_modal = details["kratos_static_modal"]
    kr_dy_modal = details["kratos_dynamic_modal"]
    kr_st_dyn = details["kratos_static_transient"]
    kr_dy_dyn = details["kratos_dynamic_transient"]

    record: dict[str, Any] = {
        "profile": profile_path.name,
        "mbd_baseline": mbd_check,
        "proof": proof.to_dict(),
        "static_summary": res_static.summary(),
        "dynamic_summary": res_dynamic.summary(),
        "kratos": None,
    }
    if proof.kratos_verified and kr_st_modal and kr_dy_modal and kr_st_dyn and kr_dy_dyn:
        record["kratos"] = {
            "static_modal_hz": [round(f, 3) for f in kr_st_modal.frequencies_hz],
            "dynamic_modal_hz": [round(f, 3) for f in kr_dy_modal.frequencies_hz],
            "static_transient": {
                "peak_disp_mm": round(kr_st_dyn.peak_disp_mm, 4),
                "peak_disp_time_s": round(kr_st_dyn.peak_disp_time_s, 4),
                "peak_vm_p99_mpa": round(kr_st_dyn.peak_vm_p99_mpa, 3),
                "peak_vm_max_mpa": round(kr_st_dyn.peak_vm_max_mpa, 3),
                "peak_vm_time_s": round(kr_st_dyn.peak_vm_time_s, 4),
                "quasi_static_peak_disp_mm": round(kr_st_dyn.quasi_static_peak_disp_mm, 4),
                "kratos_daf": round(kr_st_dyn.kratos_daf, 4),
                "n_steps": kr_st_dyn.n_steps,
                "stride": kr_st_dyn.stride,
                "elapsed_s": round(kr_st_dyn.elapsed_s, 3),
            },
            "dynamic_transient": {
                "peak_disp_mm": round(kr_dy_dyn.peak_disp_mm, 4),
                "peak_disp_time_s": round(kr_dy_dyn.peak_disp_time_s, 4),
                "peak_vm_p99_mpa": round(kr_dy_dyn.peak_vm_p99_mpa, 3),
                "peak_vm_max_mpa": round(kr_dy_dyn.peak_vm_max_mpa, 3),
                "peak_vm_time_s": round(kr_dy_dyn.peak_vm_time_s, 4),
                "quasi_static_peak_disp_mm": round(kr_dy_dyn.quasi_static_peak_disp_mm, 4),
                "kratos_daf": round(kr_dy_dyn.kratos_daf, 4),
                "n_steps": kr_dy_dyn.n_steps,
                "stride": kr_dy_dyn.stride,
                "elapsed_s": round(kr_dy_dyn.elapsed_s, 3),
            },
        }

    if out_dir is not None:
        pdir = out_dir / profile_path.stem
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "d03_report.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _save_side_by_side_stress_plot(
            pdir / "static_vs_dynamic_stress_3d.png",
            profile_path.name,
            res_static,
            res_dynamic,
            kr_st_dyn,
            kr_dy_dyn,
        )
        field_st = np.where(res_static.void_mask, 0.0, kr_st_dyn.peak_elem_vm_3d) if kr_st_dyn is not None else res_static.elem_energy_3d
        field_dy = np.where(res_dynamic.void_mask, 0.0, kr_dy_dyn.peak_elem_vm_3d) if kr_dy_dyn is not None else res_dynamic.elem_energy_3d
        cbar_lbl = "Kratos Peak von Mises Stress (MPa)" if kr_dy_dyn is not None else "Element Strain Energy (N·mm)"

        def _plot_d03_trans(ax) -> None:
            if kr_st_dyn is not None and kr_dy_dyn is not None:
                ax.plot(kr_st_dyn.t_s * 1000.0, kr_st_dyn.max_disp_history_mm, lw=1.6, color="#0F766E", label="Static Peak TO")
                ax.plot(kr_dy_dyn.t_s * 1000.0, kr_dy_dyn.max_disp_history_mm, lw=1.6, color="#2563EB", label="Dynamic ESL TO")
                for t_ms in mbd_check["esl_ms"]:
                    ax.axvline(float(t_ms), color="#DC2626", ls="--", lw=0.9, alpha=0.7)
                ax.set_ylabel("Kratos max |u(t)| (mm)")
                ax.set_title("Kratos Bossak 과도 변위 이력 & ESL 추출 시점")
            else:
                ax.plot([0.0, 1.0], [0.0, 0.0], label="No Kratos")
            ax.set_xlabel("Time (ms)")
            ax.grid(True, ls=":", alpha=0.45)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.6)

        pf_d = record["proof"]
        BenchmarkDashboardBuilder().render_dashboard(
            pdir / "d03_dashboard.png",
            suptitle=f"Stage 2 [D03] 70 kgf MBD 정적 피크 vs 동적 ESL 대시보드 — {profile_path.name}",
            subtitle=f"{nx}×{ny}×{nz} (384×80×120 mm · 이중 원통 허브) · opt={optimizer} · vf={vol_frac} · n_iter={n_iter} · RBE_err={mbd_check['rbe_err']:.1e}",
            panels=[
                TopologyPanelSpec(
                    title="Static Peak TO",
                    subtitle=f"f1={pf_d['static_to_f1_hz']:.1f} Hz, u={pf_d['static_to_peak_u_mm']:.3f} mm, vmP99={pf_d['static_to_peak_vm_p99_mpa']:.2f} MPa",
                    mesh=res_static.mesh,
                    rho_3d=res_static.cleaned_rho_3d,
                    field_3d=field_st,
                    void_mask=res_static.void_mask,
                    solid_threshold=0.45,
                ),
                TopologyPanelSpec(
                    title="Dynamic ESL TO",
                    subtitle=f"f1={pf_d['dynamic_to_f1_hz']:.1f} Hz, u={pf_d['dynamic_to_peak_u_mm']:.3f} mm, vmP99={pf_d['dynamic_to_peak_vm_p99_mpa']:.2f} MPa",
                    mesh=res_dynamic.mesh,
                    rho_3d=res_dynamic.cleaned_rho_3d,
                    field_3d=field_dy,
                    void_mask=res_dynamic.void_mask,
                    solid_threshold=0.45,
                ),
            ],
            cbar_label=cbar_lbl,
            table_title="Kratos 10.4.4 Implicit Dynamic 교차검증 요약",
            table_headers=["Mode", "f1 (Hz)", "|u| (mm)", "vmP99", "vmMax", "DAF", "Conn", "f1 Gap"],
            table_rows=[
                ["Static Peak", f"{pf_d['static_to_f1_hz']:.1f}", f"{pf_d['static_to_peak_u_mm']:.4f}", f"{pf_d['static_to_peak_vm_p99_mpa']:.2f}", f"{pf_d['static_to_peak_vm_max_mpa']:.2f}", f"{pf_d['static_to_daf']:.3f}", "OK" if pf_d["static_to_connected"] else "WARN", f"{pf_d['static_surrogate_f1_gap_pct']:.2f}%"],
                ["Dynamic ESL", f"{pf_d['dynamic_to_f1_hz']:.1f}", f"{pf_d['dynamic_to_peak_u_mm']:.4f}", f"{pf_d['dynamic_to_peak_vm_p99_mpa']:.2f}", f"{pf_d['dynamic_to_peak_vm_max_mpa']:.2f}", f"{pf_d['dynamic_to_daf']:.3f}", "OK" if pf_d["dynamic_to_connected"] else "WARN", f"{pf_d['dynamic_surrogate_f1_gap_pct']:.2f}%"],
                ["Delta", f"{pf_d['f1_gain_pct']:+.2f}%", f"{pf_d['disp_reduction_pct']:+.2f}%", f"{pf_d['vm_p99_reduction_pct']:+.2f}%", "-", "-", "-", f"{mbd_check['max_a_g']:.1f} g"],
            ],
            plot_callback=_plot_d03_trans,
            col_widths=[0.17, 0.11, 0.13, 0.11, 0.11, 0.10, 0.11, 0.16],
        )
        res_dynamic.export_kratos_case(
            pdir / "kratos_dynamic",
            case_stem=profile_path.stem,
            n_modes=6,
            end_time_s=float(dyn_case.timeseries.t[-1] - dyn_case.timeseries.t[0]),
            dt_s=float(kr_dy_dyn.dt_s if kr_dy_dyn is not None else 0.001),
        )

    record["_viz_dynamic_panel"] = TopologyPanelSpec(
        title=profile_path.stem,
        subtitle=f"f1={record['proof']['dynamic_to_f1_hz']:.1f}Hz, vmP99={record['proof']['dynamic_to_peak_vm_p99_mpa']:.2f}MPa, dP99={record['proof']['vm_p99_reduction_pct']:+.1f}%",
        mesh=res_dynamic.mesh,
        rho_3d=res_dynamic.cleaned_rho_3d,
        field_3d=(np.where(res_dynamic.void_mask, 0.0, kr_dy_dyn.peak_elem_vm_3d) if kr_dy_dyn is not None else res_dynamic.elem_energy_3d),
        void_mask=res_dynamic.void_mask,
        solid_threshold=0.45,
    )
    return record


def _build_markdown_report(records: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# Stage 2 [D03] 70 kgf 5-Profile Static Peak TO vs Dynamic ESL TO Report",
        "",
        f"- Mesh: `{args.nx}x{args.ny}x{args.nz}` (`384x80x120 mm`, dual-cylinder actuator hubs, Al `E=70,000 MPa`, `nu=0.33`, `2700 kg/m^3`)",
        f"- Settings: `optimizer={args.optimizer}`, `vol_frac={args.vol_frac}`, `n_iter={args.n_iter}`, `min_freq_hz={args.min_freq_hz}`, `max_stress_mpa={args.max_stress_mpa}`, `kratos_max_steps={args.kratos_steps}`, `symmetry=1-pln-y`",
        f"- Kratos 10.4.4 Live Verification: `{not args.no_kratos and is_kratos_available()}`",
        "",
        "| Profile | Mode | f1 (Hz) | Peak \\|u\\| (mm) | vm P99 (MPa) | vm Max (MPa) | DAF | Mass (g) | Conn | f1 Gap (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in records:
        p = r["proof"]
        st_conn = "OK" if p["static_to_connected"] else "WARN"
        dy_conn = "OK" if p["dynamic_to_connected"] else "WARN"
        lines.append(
            f"| `{r['profile']}` | Static Peak | {p['static_to_f1_hz']:.1f} | {p['static_to_peak_u_mm']:.4f} | "
            f"{p['static_to_peak_vm_p99_mpa']:.2f} | {p['static_to_peak_vm_max_mpa']:.2f} | {p['static_to_daf']:.3f} | "
            f"{p['static_to_mass_g']:.1f} | {st_conn} | {p['static_surrogate_f1_gap_pct']:.2f} |"
        )
        lines.append(
            f"| `{r['profile']}` | Dynamic ESL | {p['dynamic_to_f1_hz']:.1f} | {p['dynamic_to_peak_u_mm']:.4f} | "
            f"{p['dynamic_to_peak_vm_p99_mpa']:.2f} | {p['dynamic_to_peak_vm_max_mpa']:.2f} | {p['dynamic_to_daf']:.3f} | "
            f"{p['dynamic_to_mass_g']:.1f} | {dy_conn} | {p['dynamic_surrogate_f1_gap_pct']:.2f} |"
        )
    lines.append("")
    lines.append("## Delta Summary (Dynamic ESL vs Static Peak)")
    lines.append("")
    lines.append("| Profile | Kratos Verified | vm P99 Reduction (%) | Peak \\|u\\| Reduction (%) | f1 Gain (%) | RBE err | ESL (ms) |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | :--- |")
    for r in records:
        p = r["proof"]
        mb = r["mbd_baseline"]
        lines.append(
            f"| `{r['profile']}` | {p['kratos_verified']} | {p['vm_p99_reduction_pct']:+.2f} | "
            f"{p['disp_reduction_pct']:+.2f} | {p['f1_gain_pct']:+.2f} | {mb['rbe_err']:.1e} | {mb['esl_ms']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 [D03] 70 kgf MBD profile verification suite")
    parser.add_argument("--profile", type=str, default=None, help="Optional single CSV profile path")
    parser.add_argument("--vol-frac", type=float, default=0.40, help="Target volume fraction")
    parser.add_argument("--n-iter", type=int, default=24, help="Optimization iterations per run")
    parser.add_argument("--kratos-steps", type=int, default=20, help="Max Kratos implicit dynamic steps")
    parser.add_argument("--optimizer", choices=("oc", "nlopt_ccsaq", "nlopt_mma"), default="nlopt_ccsaq")
    parser.add_argument("--min-freq-hz", type=float, default=None, help="Optional f1 lower bound (Hz)")
    parser.add_argument("--max-stress-mpa", type=float, default=None, help="Optional P-norm von Mises limit (MPa)")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default="outputs/stage2", help="Output report directory")
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 cross-verification")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    prof_dir = repo_root / "data" / "profiles"
    if not (prof_dir / "shank_walking_70kg.csv").exists():
        generate_default_70kg_profiles(prof_dir, body_mass_kg=70.0)

    targets = [Path(args.profile)] if args.profile else [repo_root / p for p in DEFAULT_PROFILES]
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = repo_root / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    use_kratos = (not args.no_kratos) and is_kratos_available()
    print(
        f"=== Stage 2 [D03] 70 kgf MBD Static vs Dynamic ESL Proof "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, opt={args.optimizer}, kratos={use_kratos}, steps={args.kratos_steps}) ==="
    )

    records: list[dict[str, Any]] = []
    agg_panels: list[TopologyPanelSpec] = []
    for p in targets:
        rec = run_full_d03_profile_proof(
            p,
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            vol_frac=args.vol_frac,
            n_iter=args.n_iter,
            kratos_max_steps=args.kratos_steps,
            use_kratos=use_kratos,
            optimizer=args.optimizer,
            min_freq_hz=args.min_freq_hz,
            max_stress_mpa=args.max_stress_mpa,
            out_dir=out_root,
        )
        panel_obj = rec.pop("_viz_dynamic_panel", None)
        if panel_obj is not None:
            agg_panels.append(panel_obj)
        records.append(rec)
        pf = rec["proof"]
        mb = rec["mbd_baseline"]
        print(
            f"  [{pf['profile_name']:26s}] RBE={mb['rbe_err']:.1e} "
            f"| Static(f1={pf['static_to_f1_hz']:5.1f}Hz, u={pf['static_to_peak_u_mm']:.3f}mm, "
            f"vmP99={pf['static_to_peak_vm_p99_mpa']:6.2f}MPa, DAF={pf['static_to_daf']:.2f}) "
            f"| DynESL(f1={pf['dynamic_to_f1_hz']:5.1f}Hz, u={pf['dynamic_to_peak_u_mm']:.3f}mm, "
            f"vmP99={pf['dynamic_to_peak_vm_p99_mpa']:6.2f}MPa, DAF={pf['dynamic_to_daf']:.2f}) "
            f"| dP99={pf['vm_p99_reduction_pct']:+5.1f}%, du={pf['disp_reduction_pct']:+5.1f}%, "
            f"df1={pf['f1_gain_pct']:+5.1f}%"
        )

    summary_json = out_root / "d03_all_profiles_summary.json"
    summary_md = out_root / "d03_all_profiles_report.md"
    summary_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md.write_text(_build_markdown_report(records, args), encoding="utf-8")
    agg_png_msg = ""
    if len(agg_panels) in (4, 5):
        agg_png = out_root / "d03_all_profiles_dashboard.png"
        agg_rows = [
            [
                r["profile"].replace("_70kg.csv", ""),
                f"{r['proof']['dynamic_to_f1_hz']:.1f}",
                f"{r['proof']['vm_p99_reduction_pct']:+.1f}%",
                f"{r['proof']['disp_reduction_pct']:+.1f}%",
                f"{r['proof']['f1_gain_pct']:+.1f}%",
                "OK" if (r["proof"]["static_to_connected"] and r["proof"]["dynamic_to_connected"]) else "WARN",
                f"{r['proof']['dynamic_surrogate_f1_gap_pct']:.2f}%",
            ]
            for r in records
        ]
        BenchmarkDashboardBuilder().render_multi_topology_dashboard(
            agg_png,
            suptitle="Stage 2 [D03] 70 kgf 5종 프로파일 — Dynamic ESL 3D 위상 & Kratos 10.4.4 통합 대시보드",
            subtitle=f"{args.nx}×{args.ny}×{args.nz} (384×80×120 mm · 이중 원통 허브) · opt={args.optimizer} · vf={args.vol_frac} · n_iter={args.n_iter} · Kratos Bossak {args.kratos_steps} steps · pasteljet",
            panels=agg_panels,
            cbar_label="Kratos Peak von Mises Stress (MPa)" if use_kratos else "Element Strain Energy (N·mm)",
            table_title="5종 프로파일 Kratos 델타 요약 (Dyn vs Static)",
            table_headers=["프로파일", "f1", "dP99", "du", "df1", "Conn", "Gap"],
            table_rows=agg_rows,
            col_widths=[0.27, 0.11, 0.13, 0.13, 0.13, 0.10, 0.13],
            table_fontsize=7.0,
        )
        agg_png_msg = f" | {agg_png}"
    import sys

    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_d03_guide

    guide_path = build_d03_guide(repo_root)
    print(f"Saved reports: {summary_json} | {summary_md}{agg_png_msg} | {guide_path}")


if __name__ == "__main__":
    main()
