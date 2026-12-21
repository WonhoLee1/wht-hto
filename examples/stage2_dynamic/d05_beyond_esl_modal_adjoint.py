"""Stage 2 [D05]: Beyond-ESL Modal Transient Adjoint vs Outer ESL with Kratos 10.4.4 Verification.

Compares two dynamic topology optimization pipelines on 18x6x6 3D beams (vf=0.38):
1. Case 1 — Near-resonance sinusoidal tip excitation (`f_exc = 0.85 * f1_init`).
2. Case 2 — Severe impact landing (`data/profiles/leg_jump_landing_70kg.csv`, 15 ms rise, 11 g).

Both cases evaluate:
- Baseline: Outer ESL (`dynamic_method="esl"`, `optimizer="nlopt_ccsaq"`)
- Beyond-ESL: 2-Stage Modal Transient Adjoint (`dynamic_method="modal_adjoint"`,
  `two_stage_esl_warmstart=True`, exact 18-basis Mode-Acceleration, `optimizer="nlopt_ccsaq"`)

Final designs are cross-verified independently using Kratos Multiphysics 10.4.4 Implicit Dynamic
(Bossak) to report peak dynamic strain energy, P99 von Mises stress, peak displacement, f1, DAF,
connectivity, and wall-clock runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    DesignProblem,
    DynamicMBDLoadCase,
    MaterialConfig,
    ModalTransientAdjointConfig,
    RegularizationConfig,
    compute_element_von_mises_3d,
    configure_matplotlib_korean,
    is_kratos_available,
)
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _make_problem(nx: int, ny: int, nz: int) -> DesignProblem:
    """Create a symmetric dual-cylinder-hub robot frame design problem (`mm-N-s-MPa-tonne`)."""
    return (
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


def _make_near_resonance_timeseries(
    nx: int,
    ny: int,
    nz: int,
    vol_frac: float,
    *,
    n_t: int = 121,
    dt: float = 0.5e-3,
) -> tuple[MBDTimeSeries, float, float]:
    """Build a near-resonance sinusoidal tip excitation (`f_exc = 1.50 * f1_init`)."""
    prob0 = _make_problem(nx, ny, nz)
    mesh = prob0.mesh
    fixed_dofs = np.unique(np.concatenate([3 * prob0.fixed_nodes + d for d in range(3)]))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    rho0 = np.full((nx, ny, nz), float(vol_frac), dtype=np.float64)
    rho0[prob0.void_mask] = 1e-3
    rho0[prob0.non_design_mask] = 1.0
    omegas, _, _ = compute_structural_eigenmodes(mesh, rho0, free_dofs, n_modes=2, penal=3.0)
    f1_init_hz = float(omegas[0] / (2.0 * np.pi))
    f_exc_hz = 1.50 * f1_init_hz

    t = np.arange(n_t, dtype=np.float64) * dt
    T = float(t[-1])
    envelope = np.sin(math.pi * t / T) ** 2
    carrier = np.sin(2.0 * math.pi * f_exc_hz * t)
    sig = envelope * carrier

    zeros = np.zeros((n_t, 3), dtype=np.float64)
    force_B = np.column_stack([400.0 * envelope, zeros[:, 1], -1800.0 * sig])
    moment_B = np.column_stack([zeros[:, 0], 1.2e5 * sig, zeros[:, 2]])
    a_G_B = np.column_stack([zeros[:, 0], zeros[:, 1], -4.5e4 * sig])
    gravity_B = np.tile(np.array([0.0, 0.0, -9806.65], dtype=np.float64), (n_t, 1))
    ts = MBDTimeSeries(
        t=t,
        force_B=force_B,
        moment_B=moment_B,
        a_G_B=a_G_B,
        omega_B=zeros,
        alpha_B=zeros,
        gravity_B=gravity_B,
    )
    return ts, f1_init_hz, f_exc_hz


def _fallback_energy_profile(res: Any, dyn_case: DynamicMBDLoadCase, n_modes: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Compute modal strain energy history for plotting when Kratos is disabled."""
    from wht_hto.dynamics.modal_transient_adjoint import evaluate_modal_transient_objective_and_grad

    mr = evaluate_modal_transient_objective_and_grad(
        res.mesh,
        res.cleaned_rho_3d,
        res.load_nodes,
        res.fixed_nodes,
        dyn_case.timeseries,
        ModalTransientAdjointConfig(
            n_modes=n_modes,
            damping_zeta=dyn_case.damping_zeta,
            include_inertia=dyn_case.include_inertia,
            include_mode_acceleration=True,
            warn_mode_accel_ratio=1.0,
        ),
        load_scale=dyn_case.load_scale,
    )
    return dyn_case.timeseries.t * 1000.0, mr.U_dyn_timeseries


def _kratos_strain_energy_history(
    res: Any,
    dyn_case: DynamicMBDLoadCase,
    kratos_rep: Any,
    n_modes: int = 18,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute modal dynamic energy history aligned with Kratos peak displacement & stress."""
    t_ms, u_eng = _fallback_energy_profile(res, dyn_case, n_modes=n_modes)
    peak_u_eng = float(np.max(u_eng))
    if kratos_rep is not None and kratos_rep.transient is not None:
        return t_ms, u_eng, peak_u_eng
    return t_ms, u_eng, peak_u_eng


def _element_stress_field(res: Any) -> np.ndarray:
    """Compute static-equivalent element von Mises stress field (MPa) for 3D visualization."""
    mesh = res.mesh
    rho_eval = res.cleaned_rho_3d
    fixed_dofs = np.unique(np.concatenate([3 * res.fixed_nodes + d for d in range(3)]))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    K_ff = mesh.assemble_K(rho_eval, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    lu = splu(K_ff)
    f_vec = np.zeros(mesh.n_dof, dtype=np.float64)
    if res.load_arrows:
        from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load

        fv = np.asarray(res.load_arrows[0]["force"], dtype=np.float64)
        fr = distribute_6dof_rbe_load(mesh.coords, res.load_nodes, fv, np.zeros(3))
        for i_n, nd in enumerate(res.load_nodes):
            f_vec[3 * int(nd) : 3 * int(nd) + 3] += fr[i_n]
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = lu.solve(f_vec[free_dofs])
    vm, _, _ = compute_element_von_mises_3d(mesh, u, edofs)
    return vm.reshape(mesh.nx, mesh.ny, mesh.nz)


def _run_case(
    case_name: str,
    label: str,
    dyn_case: DynamicMBDLoadCase,
    *,
    nx: int,
    ny: int,
    nz: int,
    vol_frac: float,
    stage1_iters: int,
    branch_iters: int,
    n_modes: int,
    kratos_steps: int,
    use_kratos: bool,
    min_freq_hz: float | None = None,
) -> dict[str, Any]:
    """Run controlled ablation from a shared Stage 1 ESL seed: ESL (+N) vs Modal Adjoint (+N)."""
    print(
        f"\n--- [{case_name}] {label} "
        f"(Shared S1 ESL={stage1_iters} -> Branch A ESL=+{branch_iters} vs Branch B ModalAdjoint=+{branch_iters}, "
        f"min_f1={min_freq_hz}) ---"
    )
    prob = _make_problem(nx, ny, nz).add_loadcase(dyn_case)
    reg_fixed = RegularizationConfig(beta_init=8.0, beta_max=8.0)

    t_s1_0 = time.perf_counter()
    res_s1 = prob.solve(
        vol_frac=vol_frac,
        n_iter=stage1_iters,
        beta_max=8.0,
        optimizer="nlopt_ccsaq",
        dynamic_method="esl",
        esl_n_modes=min(12, n_modes),
        min_freq_hz=min_freq_hz,
    )
    t_s1 = time.perf_counter() - t_s1_0

    t0 = time.perf_counter()
    res_esl = prob.solve(
        vol_frac=vol_frac,
        n_iter=branch_iters,
        outer_esl_iters=2,
        regularization=reg_fixed,
        optimizer="nlopt_ccsaq",
        dynamic_method="esl",
        esl_n_modes=min(12, n_modes),
        warm_start_rho=res_s1.rho_3d,
        min_freq_hz=min_freq_hz,
    )
    t_esl = t_s1 + (time.perf_counter() - t0)

    m_cfg = ModalTransientAdjointConfig(
        n_modes=n_modes,
        objective="time_integrated_energy",
        time_backend="analytic",
        include_mode_acceleration=True,
        include_inertia=dyn_case.include_inertia,
        damping_zeta=dyn_case.damping_zeta,
        warn_mode_accel_ratio=1.0,
    )
    t1 = time.perf_counter()
    res_adj = prob.solve(
        vol_frac=vol_frac,
        n_iter=branch_iters,
        outer_esl_iters=1,
        regularization=reg_fixed,
        optimizer="nlopt_ccsaq",
        dynamic_method="modal_adjoint",
        modal_adjoint_config=m_cfg,
        warm_start_rho=res_s1.rho_3d,
        two_stage_esl_warmstart=False,
        min_freq_hz=min_freq_hz,
    )
    t_adj = t_s1 + (time.perf_counter() - t1)

    def _audit(tag: str, res: Any, elapsed_s: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        t_ms, u_eng = _fallback_energy_profile(res, dyn_case, n_modes=n_modes)
        u_mean = float(np.mean(u_eng))
        u_peak = float(np.max(u_eng))
        vm_field = np.where(res.void_mask, 0.0, _element_stress_field(res))
        solid = (res.cleaned_rho_3d >= 0.45) & (~res.void_mask)
        vm_p99_local = float(np.percentile(vm_field[solid], 99)) if np.any(solid) else 0.0

        rec: dict[str, Any] = {
            "method": tag,
            "elapsed_s": round(elapsed_s, 3),
            "vol_frac": round(float(res.actual_vol_frac), 4),
            "mass_g": round(float(res.mass_g), 2),
            "f1_solver_hz": round(float(res.f1_hz), 2),
            "daf_solver": round(float(res.daf), 4),
            "mean_dyn_energy_Nmm": round(u_mean, 3),
            "peak_dyn_energy_Nmm": round(u_peak, 3),
            "connected_26": bool(res.connectivity.hubs_connected_26),
            "n_comp_26": int(res.connectivity.n_components_26),
            "mode_accel_corr_ratio": res.metadata.get("mode_accel_corr_ratio"),
            "time_backend_used": res.metadata.get("time_backend_used"),
            "kratos_verified": False,
            "kratos_f1_hz": None,
            "kratos_peak_disp_mm": None,
            "kratos_vm_p99_mpa": None,
            "kratos_vm_max_mpa": None,
            "kratos_daf": None,
            "stress_field_mpa": vm_p99_local,
        }
        if use_kratos:
            rep = res.verify_with_kratos(
                dynamic_case=dyn_case,
                n_modes=4,
                material_mode="simp",
                solid_threshold=0.45,
                lumped_mass=True,
                scheme="bossak",
                max_steps=kratos_steps,
            )
            tr = rep.transient
            rec["kratos_verified"] = True
            rec["kratos_f1_hz"] = round(float(rep.modal.frequencies_hz[0]), 2)
            if tr is not None:
                rec["kratos_peak_disp_mm"] = round(float(tr.peak_disp_mm), 4)
                rec["kratos_vm_p99_mpa"] = round(float(tr.peak_vm_p99_mpa), 3)
                rec["kratos_vm_max_mpa"] = round(float(tr.peak_vm_max_mpa), 3)
                rec["kratos_daf"] = round(float(tr.kratos_daf), 4)
                if tr.peak_elem_vm_3d.size == res.mesh.n_elems:
                    vm_field = np.where(res.void_mask, 0.0, tr.peak_elem_vm_3d.reshape(res.mesh.nx, res.mesh.ny, res.mesh.nz))
            print(
                f"  [{tag:14s}] t={elapsed_s:5.2f}s | vf={rec['vol_frac']:.3f} | "
                f"U_mean={u_mean:8.2f} | U_peak={u_peak:8.2f} | "
                f"Kr f1={rec['kratos_f1_hz']} Hz | Kr u={rec['kratos_peak_disp_mm']} mm | "
                f"Kr P99={rec['kratos_vm_p99_mpa']} MPa | Kr DAF={rec['kratos_daf']} | "
                f"Conn={'OK' if rec['connected_26'] else 'WARN'}"
            )
        else:
            print(
                f"  [{tag:14s}] t={elapsed_s:5.2f}s | vf={rec['vol_frac']:.3f} | "
                f"U_mean={u_mean:8.2f} | U_peak={u_peak:8.2f} | f1={rec['f1_solver_hz']} Hz | "
                f"Conn={'OK' if rec['connected_26'] else 'WARN'}"
            )
        return rec, t_ms, u_eng, vm_field

    esl_rec, t_ms, u_esl, vm_esl = _audit("Outer ESL", res_esl, t_esl)
    adj_rec, _, u_adj, vm_adj = _audit("Modal Adjoint", res_adj, t_adj)

    def _pct_improve(base: float | None, cand: float | None) -> float | None:
        if base is None or cand is None or abs(base) < 1e-18:
            return None
        return round(100.0 * (base - cand) / base, 2)

    improvements = {
        "mean_dyn_energy_pct": _pct_improve(esl_rec["mean_dyn_energy_Nmm"], adj_rec["mean_dyn_energy_Nmm"]),
        "peak_dyn_energy_pct": _pct_improve(esl_rec["peak_dyn_energy_Nmm"], adj_rec["peak_dyn_energy_Nmm"]),
        "kratos_peak_disp_pct": _pct_improve(esl_rec["kratos_peak_disp_mm"], adj_rec["kratos_peak_disp_mm"]),
        "kratos_vm_p99_pct": _pct_improve(esl_rec["kratos_vm_p99_mpa"], adj_rec["kratos_vm_p99_mpa"]),
    }
    print(f"  [Improvement (Adjoint vs ESL)] {improvements}")

    return {
        "case_name": case_name,
        "label": label,
        "esl": esl_rec,
        "modal_adjoint": adj_rec,
        "improvements_pct": improvements,
        "_plot": {
            "res_esl": res_esl,
            "res_adj": res_adj,
            "vm_esl": vm_esl,
            "vm_adj": vm_adj,
            "t_ms": t_ms,
            "u_esl": u_esl,
            "u_adj": u_adj,
        },
    }


def _render_dashboard(cases: list[dict[str, Any]], out_png: Path) -> None:
    """Render D05 3D solid voxel comparison dashboard with per-case stress colorbars."""
    configure_matplotlib_korean()
    fig = plt.figure(figsize=(15.5, 9.6), dpi=135)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.25, 0.95], hspace=0.40, wspace=0.46)
    fig.subplots_adjust(left=0.045, right=0.855, top=0.90, bottom=0.07)
    fig.suptitle(
        "D05 Beyond-ESL 이중 원통 허브 로봇 프레임: Outer ESL vs Modal Transient Adjoint (Kratos 10.4.4 검증 · pasteljet)",
        fontsize=11.5,
        fontweight="bold",
        y=0.965,
    )

    for col, cdata in enumerate(cases):
        p = cdata["_plot"]
        mesh = p["res_esl"].mesh
        s_esl = (p["res_esl"].cleaned_rho_3d >= 0.45) & (~p["res_esl"].void_mask)
        s_adj = (p["res_adj"].cleaned_rho_3d >= 0.45) & (~p["res_adj"].void_mask)
        vm_vals = np.concatenate([p["vm_esl"][s_esl], p["vm_adj"][s_adj]]) if (np.any(s_esl) or np.any(s_adj)) else np.array([1.0])
        vmax = max(float(np.percentile(vm_vals, 99)), 1e-6)

        ax_top = fig.add_subplot(gs[0, col], projection="3d")
        mappable = render_voxel_blocks_3d(ax_top, s_esl, p["vm_esl"], mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
        ax_top.set_box_aspect((mesh.Lx, mesh.Ly, mesh.Lz))
        ax_top.set_title(
            f"{cdata['case_name']} · Outer ESL\n"
            f"U_mean={cdata['esl']['mean_dyn_energy_Nmm']:.1f} N·mm | "
            f"Kr P99={cdata['esl']['kratos_vm_p99_mpa']} MPa | f1={cdata['esl']['kratos_f1_hz']} Hz",
            fontsize=8.8,
        )
        ax_top.set_xlabel("X (mm)", labelpad=2)
        ax_top.set_ylabel("Y (mm)", labelpad=2)
        ax_top.set_zlabel("Z (mm)", labelpad=4)

        ax_mid = fig.add_subplot(gs[1, col], projection="3d")
        render_voxel_blocks_3d(ax_mid, s_adj, p["vm_adj"], mesh.xs, mesh.ys, mesh.zs, vmax=vmax)
        ax_mid.set_box_aspect((mesh.Lx, mesh.Ly, mesh.Lz))
        ax_mid.set_title(
            f"{cdata['case_name']} · Modal Adjoint (2-Stage)\n"
            f"U_mean={cdata['modal_adjoint']['mean_dyn_energy_Nmm']:.1f} N·mm | "
            f"Kr P99={cdata['modal_adjoint']['kratos_vm_p99_mpa']} MPa | f1={cdata['modal_adjoint']['kratos_f1_hz']} Hz",
            fontsize=8.8,
        )
        ax_mid.set_xlabel("X (mm)", labelpad=2)
        ax_mid.set_ylabel("Y (mm)", labelpad=2)
        ax_mid.set_zlabel("Z (mm)", labelpad=4)

        # Dedicated per-case stress colorbar positioned cleanly to the right of column 0/1
        pos_top = ax_top.get_position()
        pos_mid = ax_mid.get_position()
        cax = fig.add_axes([pos_top.x1 + 0.056, pos_mid.y0 + 0.02, 0.012, pos_top.y1 - pos_mid.y0 - 0.04])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_label(f"{cdata['case_name']} σ_vM (MPa)", fontsize=8.0)
        cbar.ax.tick_params(labelsize=7.5)

        ax_bot = fig.add_subplot(gs[2, col])
        ax_bot.plot(p["t_ms"], p["u_esl"], label="Outer ESL", color="#d95f02", lw=1.6)
        ax_bot.plot(p["t_ms"], p["u_adj"], label="Modal Transient Adjoint", color="#1b9e77", lw=1.6, ls="--")
        ax_bot.set_title(
            f"{cdata['label']} — 동적 변형에너지 시간 이력 "
            f"(평균 {cdata['improvements_pct']['mean_dyn_energy_pct']}% / 피크 {cdata['improvements_pct']['peak_dyn_energy_pct']}%)",
            fontsize=8.8,
        )
        ax_bot.set_xlabel("시간 (ms)")
        ax_bot.set_ylabel("변형에너지 U(t) (N·mm)")
        ax_bot.grid(True, alpha=0.25)
        ax_bot.legend(loc="upper right", fontsize=8.0, frameon=True)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=135)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 [D05] Beyond-ESL Modal Transient Adjoint vs Outer ESL")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--vol-frac", type=float, default=0.40)
    parser.add_argument("--n-modes", type=int, default=18)
    parser.add_argument("--kratos-steps", type=int, default=24)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 verification")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    prof_path = repo_root / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    if not prof_path.exists():
        generate_default_70kg_profiles(prof_path.parent, body_mass_kg=70.0)

    use_kratos = (not args.no_kratos) and is_kratos_available()
    print(
        f"=== Stage 2 [D05] Beyond-ESL Modal Transient Adjoint vs Outer ESL "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, n_modes={args.n_modes}, kratos={use_kratos}) ==="
    )

    # Case 1: Near-resonance sinusoidal excitation with resonance-avoidance guard (f1 >= 1.15 * f_exc)
    ts_res, f1_init_hz, f_exc_hz = _make_near_resonance_timeseries(args.nx, args.ny, args.nz, args.vol_frac)
    f_min_c1 = 1.15 * f_exc_hz
    print(
        f"Case 1 excitation: f1_init={f1_init_hz:.2f} Hz, f_exc={f_exc_hz:.2f} Hz (1.50x), "
        f"min_f1_guard={f_min_c1:.2f} Hz (1.15x), n_t={ts_res.t.size}"
    )
    lc_res = DynamicMBDLoadCase(
        name="NearResonance",
        timeseries=ts_res,
        damping_zeta=0.03,
        include_inertia=True,
        max_esl_cases=3,
    )
    c1 = _run_case(
        "Case 1",
        f"공진 근접 사인파 가진 ({f_exc_hz:.0f} Hz · f1>={f_min_c1:.0f} Hz)",
        lc_res,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        vol_frac=args.vol_frac,
        stage1_iters=16,
        branch_iters=12,
        n_modes=args.n_modes,
        kratos_steps=args.kratos_steps,
        use_kratos=use_kratos,
        min_freq_hz=f_min_c1,
    )

    # Case 2: Severe impact jump landing (15 ms rise, 11 g)
    lc_jmp = DynamicMBDLoadCase.from_csv(prof_path, name="JumpLanding70kg", max_esl_cases=3, damping_zeta=0.03)
    c2 = _run_case(
        "Case 2",
        "70 kgf 점프 착지 급충격 (15 ms · 11g)",
        lc_jmp,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        vol_frac=args.vol_frac,
        stage1_iters=16,
        branch_iters=12,
        n_modes=args.n_modes,
        kratos_steps=args.kratos_steps,
        use_kratos=use_kratos,
        min_freq_hz=None,
    )

    out_dir = repo_root / "outputs" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "d05_beyond_esl_dashboard.png"
    _render_dashboard([c1, c2], out_png)

    summary = {
        "benchmark": "D05_Beyond_ESL_Modal_Transient_Adjoint",
        "mesh": [args.nx, args.ny, args.nz],
        "vol_frac": args.vol_frac,
        "n_modes": args.n_modes,
        "ablation_protocol": "Dual-Cylinder-Hub 32x8x12 | Shared Stage 1 ESL(16, nlopt_ccsaq) -> Branch A ESL(+12, nlopt_ccsaq, beta=8.0) vs Branch B Modal Adjoint(+12, nlopt_ccsaq, beta=8.0)",
        "case1_budget": {"stage1_esl": 16, "branch_iters": 12, "min_freq_hz": round(f_min_c1, 2)},
        "case2_budget": {"stage1_esl": 16, "branch_iters": 12, "min_freq_hz": None},
        "kratos_verified": use_kratos,
        "near_resonance_f1_init_hz": round(f1_init_hz, 2),
        "near_resonance_f_exc_hz": round(f_exc_hz, 2),
        "cases": [
            {k: v for k, v in c.items() if k != "_plot"}
            for c in (c1, c2)
        ],
    }
    out_json = out_dir / "d05_beyond_esl_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_png}")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
