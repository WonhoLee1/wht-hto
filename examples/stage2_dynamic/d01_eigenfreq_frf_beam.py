"""Stage 2 [D01]: Eigenfrequency Constrained TO (Pedersen 2000) & Modal FRF Sweep vs Kratos 10.4.4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    compute_modal_frf,
    is_kratos_available,
)
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification

FIGSIZE_FRF: tuple[float, float] = (8.8, 4.5)


def _free_dofs(prob: DesignProblem) -> np.ndarray:
    fixed_dofs = np.concatenate([3 * prob.fixed_nodes + d for d in range(3)])
    free_mask = np.ones(prob.mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    return np.flatnonzero(free_mask)


def _tip_load_vec(prob: DesignProblem, force_n: tuple[float, float, float]) -> np.ndarray:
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


def _save_frf_plot(
    out_path: Path,
    freqs_hz: np.ndarray,
    c_dyn_base: np.ndarray,
    c_dyn_freq: np.ndarray,
    f1_base: float,
    f1_freq: float,
    f_min_target: float,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 9
    fig, ax = plt.subplots(figsize=FIGSIZE_FRF, dpi=130)
    ax.semilogy(freqs_hz, np.maximum(c_dyn_base, 1e-12), label=f"Unconstrained TO (f1={f1_base:.1f} Hz)", linewidth=1.8)
    ax.semilogy(freqs_hz, np.maximum(c_dyn_freq, 1e-12), label=f"f1-Constrained TO (f1={f1_freq:.1f} Hz)", linewidth=1.8)
    ax.axvline(f_min_target, color="tab:red", linestyle="--", linewidth=1.2, label=f"f_min Target ({f_min_target:.1f} Hz)")
    ax.set_xlabel("Excitation Frequency (Hz)")
    ax.set_ylabel("Dynamic Compliance |f^T u(w)| (N*mm)")
    ax.set_title("Stage 2 [D01] Modal FRF Sweep (zeta = 0.03)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 [D01] Eigenfrequency & FRF Benchmark")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--vol-frac", type=float, default=0.42)
    parser.add_argument("--no-kratos", action="store_true", help="Skip live Kratos 10.4.4 modal parity check")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    force_n = (0.0, 0.0, -1000.0)
    print(f"=== Stage 2 [D01] Eigenfrequency & FRF Sweep (mesh={args.nx}x{args.ny}x{args.nz}, kratos={use_kratos}) ===")

    # (a) Unconstrained compliance TO
    prob_base = (
        DesignProblem.from_box(
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            Lx=400.0,
            Ly=80.0,
            Lz=120.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="TipZ", force_N=force_n))
    )
    res_base = prob_base.solve(vol_frac=args.vol_frac, n_iter=34, beta_max=8.0, optimizer="nlopt_ccsaq")
    free_dofs = _free_dofs(prob_base)
    w_base, phi_base, _ = compute_structural_eigenmodes(prob_base.mesh, res_base.cleaned_rho_3d, free_dofs, n_modes=6)
    f1_base = float(w_base[0] / (2.0 * np.pi))
    f_min_target = round(1.08 * f1_base, 1)

    # (b) Pedersen (2000) frequency-constrained TO
    prob_freq = (
        DesignProblem.from_box(
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            Lx=400.0,
            Ly=80.0,
            Lz=120.0,
            material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
        )
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="TipZ", force_N=force_n))
    )
    res_freq = prob_freq.solve(
        vol_frac=args.vol_frac,
        n_iter=40,
        beta_max=8.0,
        optimizer="nlopt_ccsaq",
        min_freq_hz=f_min_target,
    )
    w_freq, phi_freq, _ = compute_structural_eigenmodes(prob_freq.mesh, res_freq.cleaned_rho_3d, free_dofs, n_modes=6)
    f1_freq = float(w_freq[0] / (2.0 * np.pi))

    # Modal FRF sweep (10..600 Hz, 240 points)
    f_amp = _tip_load_vec(prob_base, force_n)
    freqs_sweep = np.linspace(10.0, 600.0, 240, dtype=np.float64)
    u_frf_base, c_frf_base = compute_modal_frf(w_base, phi_base, f_amp, freqs_sweep, zeta=0.03)
    u_frf_freq, c_frf_freq = compute_modal_frf(w_freq, phi_freq, f_amp, freqs_sweep, zeta=0.03)

    _, c_at_f1_base = compute_modal_frf(w_base, phi_base, f_amp, np.array([f1_base]), zeta=0.03)
    _, c_at_f1_freq = compute_modal_frf(w_freq, phi_freq, f_amp, np.array([f1_base]), zeta=0.03)
    peak_hz_base = float(freqs_sweep[int(np.argmax(c_frf_base))])
    peak_hz_freq = float(freqs_sweep[int(np.argmax(c_frf_freq))])
    c_ratio_at_f1 = float(c_at_f1_freq[0] / max(float(c_at_f1_base[0]), 1e-18))

    kr_out: dict[str, Any] | None = None
    if use_kratos:
        kr_b_lump = run_kratos_eigenvalue_verification(
            prob_base.mesh, res_base.cleaned_rho_3d, n_modes=3, lumped_mass=True, fixed_nodes=prob_base.fixed_nodes
        )
        kr_b_cons = run_kratos_eigenvalue_verification(
            prob_base.mesh, res_base.cleaned_rho_3d, n_modes=3, lumped_mass=False, fixed_nodes=prob_base.fixed_nodes
        )
        kr_f_lump = run_kratos_eigenvalue_verification(
            prob_freq.mesh, res_freq.cleaned_rho_3d, n_modes=3, lumped_mass=True, fixed_nodes=prob_freq.fixed_nodes
        )
        kr_f_cons = run_kratos_eigenvalue_verification(
            prob_freq.mesh, res_freq.cleaned_rho_3d, n_modes=3, lumped_mass=False, fixed_nodes=prob_freq.fixed_nodes
        )
        py_b_hz = w_base[:3] / (2.0 * np.pi)
        py_f_hz = w_freq[:3] / (2.0 * np.pi)
        err_b_lump = float(np.max(np.abs(np.asarray(kr_b_lump.frequencies_hz) - py_b_hz) / np.maximum(py_b_hz, 1e-12)))
        err_f_lump = float(np.max(np.abs(np.asarray(kr_f_lump.frequencies_hz) - py_f_hz) / np.maximum(py_f_hz, 1e-12)))
        kr_out = {
            "baseline_lumped_rel_err": float(f"{err_b_lump:.3e}"),
            "baseline_consistent_hz": [round(float(v), 2) for v in kr_b_cons.frequencies_hz],
            "constrained_lumped_rel_err": float(f"{err_f_lump:.3e}"),
            "constrained_consistent_hz": [round(float(v), 2) for v in kr_f_cons.frequencies_hz],
        }

    summary: dict[str, Any] = {
        "target_min_freq_hz": f_min_target,
        "baseline": {
            "f1_hz": round(f1_base, 3),
            "freqs_hz": [round(float(w / (2.0 * np.pi)), 2) for w in w_base[:3]],
            "compliance_Nmm": round(float(res_base.compliance_history[-1]), 3),
            "actual_vol_frac": round(float(res_base.actual_vol_frac), 4),
            "connected": bool(res_base.connectivity.hubs_connected_26),
            "connected_6": bool(res_base.connectivity.hubs_connected),
            "frf_peak_hz": round(peak_hz_base, 2),
            "frf_peak_disp_mm": round(float(np.max(u_frf_base)), 4),
            "frf_c_at_f1_base_Nmm": round(float(c_at_f1_base[0]), 2),
        },
        "freq_constrained": {
            "f1_hz": round(f1_freq, 3),
            "freqs_hz": [round(float(w / (2.0 * np.pi)), 2) for w in w_freq[:3]],
            "compliance_Nmm": round(float(res_freq.compliance_history[-1]), 3),
            "actual_vol_frac": round(float(res_freq.actual_vol_frac), 4),
            "connected": bool(res_freq.connectivity.hubs_connected_26),
            "connected_6": bool(res_freq.connectivity.hubs_connected),
            "frf_peak_hz": round(peak_hz_freq, 2),
            "frf_peak_disp_mm": round(float(np.max(u_frf_freq)), 4),
            "frf_c_at_f1_base_Nmm": round(float(c_at_f1_freq[0]), 2),
        },
        "f1_shift_pct": round(100.0 * (f1_freq - f1_base) / max(f1_base, 1e-12), 2),
        "dyn_compliance_ratio_at_f1_base": round(c_ratio_at_f1, 4),
        "kratos": kr_out,
    }

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "d01_eigenfreq_frf_summary.json"
    png_path = out_dir / "d01_frf_comparison.png"
    dash_path = out_dir / "d01_eigenfreq_frf_dashboard.png"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_frf_plot(png_path, freqs_sweep, c_frf_base, c_frf_freq, f1_base, f1_freq, f_min_target)

    def _plot_frf(ax) -> None:
        ax.semilogy(freqs_sweep, np.maximum(c_frf_base, 1e-12), lw=1.6, color="#0F766E", label=f"Unconstrained (f1={f1_base:.1f} Hz)")
        ax.semilogy(freqs_sweep, np.maximum(c_frf_freq, 1e-12), lw=1.6, color="#2563EB", label=f"f1-Constrained (f1={f1_freq:.1f} Hz)")
        ax.axvline(f_min_target, color="#DC2626", ls="--", lw=1.1, label=f"Target ({f_min_target:.1f} Hz)")
        ax.set_xlabel("Excitation Frequency (Hz)")
        ax.set_ylabel(r"Dynamic Compliance $|f^T u(\omega)|$ (N·mm)")
        ax.set_title(f"모달 FRF 스윕 (ζ=0.03, @f1_base 비율={c_ratio_at_f1:.3f})")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.4)

    kr_b_err = f"{kr_out['baseline_lumped_rel_err']:.1e}" if kr_out else "-"
    kr_f_err = f"{kr_out['constrained_lumped_rel_err']:.1e}" if kr_out else "-"
    kr_b_cons = ", ".join(f"{v:.0f}" for v in kr_out["baseline_consistent_hz"]) if kr_out else "-"
    kr_f_cons = ", ".join(f"{v:.0f}" for v in kr_out["constrained_consistent_hz"]) if kr_out else "-"
    BenchmarkDashboardBuilder().render_dashboard(
        dash_path,
        suptitle="Stage 2 [D01] 고유진동수 제약(Pedersen 2000) & 모달 FRF 대시보드",
        subtitle=f"{args.nx}×{args.ny}×{args.nz} (400×80×120 mm) · vf={args.vol_frac} · 1-pln-y 대칭 · f_min={f_min_target:.1f} Hz",
        panels=[
            TopologyPanelSpec(
                title="비제약 컴플라이언스 TO",
                subtitle=f"f1={f1_base:.1f} Hz, C={res_base.compliance_history[-1]:.1f} N·mm, Conn={'OK' if res_base.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=prob_base.mesh,
                rho_3d=res_base.rho_3d,
                field_3d=res_base.rho_3d,
                solid_threshold=0.45 if res_base.connectivity.hubs_connected_26 else 0.35,
            ),
            TopologyPanelSpec(
                title="f1 하한 제약 TO (Pedersen 2000)",
                subtitle=f"f1={f1_freq:.1f} Hz ({summary['f1_shift_pct']:+.1f}%), C={res_freq.compliance_history[-1]:.1f} N·mm, Conn={'OK' if res_freq.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=prob_freq.mesh,
                rho_3d=res_freq.rho_3d,
                field_3d=res_freq.rho_3d,
                solid_threshold=0.45 if res_freq.connectivity.hubs_connected_26 else 0.35,
            ),
        ],
        cbar_label="Element Density ρ",
        table_title="고유진동수 · FRF · Kratos 10.4.4 모달 정합성 요약",
        table_headers=["Case", "f1 (Hz)", "C (N·mm)", "FRF Peak", "Kratos err", "Consistent f1..f3", "Conn"],
        table_rows=[
            ["Unconstrained", f"{f1_base:.2f}", f"{res_base.compliance_history[-1]:.1f}", f"{peak_hz_base:.1f} Hz", kr_b_err, kr_b_cons, "OK" if res_base.connectivity.hubs_connected_26 else "WARN"],
            ["f1-Constrained", f"{f1_freq:.2f}", f"{res_freq.compliance_history[-1]:.1f}", f"{peak_hz_freq:.1f} Hz", kr_f_err, kr_f_cons, "OK" if res_freq.connectivity.hubs_connected_26 else "WARN"],
        ],
        plot_callback=_plot_frf,
        cmap_name="pasteljet",
        col_widths=[0.17, 0.10, 0.12, 0.12, 0.15, 0.24, 0.10],
    )

    print(
        f"  Baseline f1={f1_base:.2f} Hz | Target={f_min_target:.1f} Hz | Constrained f1={f1_freq:.2f} Hz "
        f"({summary['f1_shift_pct']:+.2f}%) | C_dyn ratio@f1_base={c_ratio_at_f1:.3f}"
    )
    if kr_out:
        print(
            f"  Kratos lumped err: base={kr_out['baseline_lumped_rel_err']:.2e}, "
            f"freq={kr_out['constrained_lumped_rel_err']:.2e}"
        )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_d01_guide

    guide_path = build_d01_guide(repo_root)
    print(f"Saved: {json_path} | {png_path} | {dash_path} | {guide_path}")


if __name__ == "__main__":
    main()
