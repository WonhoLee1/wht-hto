"""Stage 1 [S09]: High-Resolution Dual-Cylinder-Hub Robot Link — Hybrid PGD-PCG, Kratos Polish & CAD STL."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    MaterialConfig,
    PODReducedOrderModel,
    TopologyPanelSpec,
    UnstructuredMesh3D,
    compute_topology_iou,
    extract_voxel_surface_mesh,
    is_kratos_available,
)
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter import run_kratos_static_verification


def _signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Compute exact signed enclosed volume of a closed triangle mesh."""
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _check_watertight_edges(triangles: np.ndarray) -> tuple[bool, int]:
    """Return ``(is_watertight, n_non_manifold_edges)`` checking every undirected edge appears twice."""
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in triangles:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_counts[(u, v) if u < v else (v, u)] += 1
    bad = sum(1 for cnt in edge_counts.values() if cnt != 2)
    return bad == 0, bad


def _kratos_envelope_vm(
    prob: DesignProblem,
    rho_3d: np.ndarray,
    f_lc1: np.ndarray,
    f_lc2: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Evaluate Kratos 10.4.4 multi-loadcase envelope von Mises stress (MPa)."""
    rho_safe = np.where(prob.void_mask, 1e-3, np.asarray(rho_3d, dtype=np.float64))
    kr1 = run_kratos_static_verification(
        prob.mesh, rho_safe, f_lc1, fixed_nodes=prob.fixed_nodes
    )
    kr2 = run_kratos_static_verification(
        prob.mesh, rho_safe, f_lc2, fixed_nodes=prob.fixed_nodes
    )
    vm_env = np.where(prob.void_mask, 0.0, np.maximum(kr1.elem_vm_3d, kr2.elem_vm_3d))
    solid = (rho_safe >= 0.45) & (~prob.void_mask)
    vals = vm_env[solid] if np.any(solid) else vm_env.ravel()
    return vm_env, float(np.percentile(vals, 99.0)), float(np.max(vals))


def _run_track_b_static_checks(prob: DesignProblem, rho_snapshots: list[np.ndarray]) -> dict[str, Any]:
    """Run compact Track B checks: HiDeNN-FEM Hex8 r-adaptivity FD & POD/INN-TD surrogate."""
    from wht_hto.geometry.mesh_model import StructuredHexMesh3D

    # 1. HiDeNNFEMSolver3D Hex8 coordinate sensitivity FD check on a small 4x2x2 block
    sm = StructuredHexMesh3D(nx=4, ny=2, nz=2, Lx=80.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33, rho_mat=2.7e-9)
    umesh = UnstructuredMesh3D(
        coords=sm.coords.copy(),
        conn=sm.conn.astype(np.int64),
        cell_type="hex8",
        E0=sm.E0,
        nu=sm.nu,
        rho_mat=sm.rho_mat,
    )
    fix_nd = np.flatnonzero(np.isclose(sm.coords[:, 0], 0.0))
    fix_dofs = np.concatenate([3 * fix_nd + c for c in range(3)])
    tip_nd = np.flatnonzero(np.isclose(sm.coords[:, 0], sm.Lx))
    f_tip = np.zeros(sm.n_dof, dtype=np.float64)
    f_tip[3 * tip_nd + 2] = -500.0 / len(tip_nd)
    rho_h = np.ones(umesh.n_elems, dtype=np.float64)

    hfem = HiDeNNFEMSolver3D(umesh, fixed_dofs=fix_dofs, e_min_ratio=sm.e_min_ratio, penal=3.0)
    out_h = hfem.solve_static(rho_h, f_tip)
    dC_dX = hfem.compute_node_coordinate_sensitivity(rho_h, out_h["u_glob"])
    probe_nd = int(tip_nd[0])
    eps = 1e-2
    cp = umesh.coords.copy()
    cm = umesh.coords.copy()
    cp[probe_nd, 0] += eps
    cm[probe_nd, 0] -= eps
    c_plus = HiDeNNFEMSolver3D(
        UnstructuredMesh3D(cp, umesh.conn, "hex8", umesh.E0, umesh.nu, umesh.rho_mat),
        fixed_dofs=fix_dofs,
        e_min_ratio=sm.e_min_ratio,
        penal=3.0,
    ).solve_static(rho_h, f_tip)["compliance_Nmm"]
    c_minus = HiDeNNFEMSolver3D(
        UnstructuredMesh3D(cm, umesh.conn, "hex8", umesh.E0, umesh.nu, umesh.rho_mat),
        fixed_dofs=fix_dofs,
        e_min_ratio=sm.e_min_ratio,
        penal=3.0,
    ).solve_static(rho_h, f_tip)["compliance_Nmm"]
    fd_x = (c_plus - c_minus) / (2.0 * eps)
    ad_x = float(dC_dX[probe_nd, 0])
    radapt_fd_err = abs(ad_x - fd_x) / max(abs(fd_x), 1e-12)

    # 2. POD & INN-TD parametric warm-start check across actual optimization snapshots
    snaps = np.stack([r.ravel() for r in rho_snapshots], axis=0)
    pod = PODReducedOrderModel().fit(snaps, energy_tol=1e-6)
    pod_err = float(pod.reconstruction_error(snaps[-1]))

    g_vf = np.array([0.36, 0.40, 0.44], dtype=np.float64)
    g_w = np.array([0.0, 1.0], dtype=np.float64)
    grid = np.empty((len(g_vf), len(g_w), snaps.shape[1]), dtype=np.float64)
    for i, vf in enumerate(g_vf):
        for j, w in enumerate(g_w):
            base = snaps[min(j, len(snaps) - 1)]
            grid[i, j] = np.clip(base * (vf / 0.40) + 0.02 * w, 1e-3, 1.0)
    sur = INNTDParametricSurrogate().fit([g_vf, g_w], grid, max_spatial_modes=6, energy_tol=1e-8)
    knot_err = float(
        np.linalg.norm(sur.predict([0.40, 0.0]) - grid[1, 0]) / max(float(np.linalg.norm(grid[1, 0])), 1e-30)
    )
    warm_seed = sur.recommend_warm_start_rho([0.41, 0.5])

    return {
        "hidenn_fem_hex8_dCdX_fd_err": radapt_fd_err,
        "pod_energy_captured": float(pod.energy_captured),
        "pod_recon_err": pod_err,
        "inntd_knot_err": knot_err,
        "inntd_seed_mean_rho": float(np.mean(warm_seed[~prob.void_mask.ravel()])),
    }


def _build_hub_problem(nx: int, ny: int, nz: int, Lx: float, Ly: float, Lz: float) -> DesignProblem:
    """Create the high-resolution Dual-Cylinder-Hub Robot Link ``DesignProblem``."""
    prob = DesignProblem.from_robot_hub_link(
        nx=nx,
        ny=ny,
        nz=nz,
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(
        ForceLoadCase(
            name="LC1_Bending",
            force_N=(0.0, 0.0, -1800.0),
            moment_Nmm=(0.0, 85_000.0, 0.0),
            weight=1.0,
        )
    )
    prob.add_loadcase(
        ForceLoadCase(
            name="LC2_Torsion",
            force_N=(-900.0, 700.0, -600.0),
            moment_Nmm=(95_000.0, 0.0, 35_000.0),
            weight=0.8,
        )
    )
    return prob


def run_s09(
    *,
    nx: int = 40,
    ny: int = 8,
    nz: int = 12,
    Lx: float = 400.0,
    Ly: float = 80.0,
    Lz: float = 120.0,
    vol_frac: float = 0.42,
    n_iter: int = 24,
    kratos_polish_iters: int = 6,
    use_kratos: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run S09 high-res dual-cylinder-hub robot link benchmark, Kratos polish, and STL export."""
    repo_root = Path(__file__).resolve().parents[2]
    target_dir = out_dir or (repo_root / "outputs" / "stage1")
    target_dir.mkdir(parents=True, exist_ok=True)

    prob_ref = _build_hub_problem(nx, ny, nz, Lx, Ly, Lz)
    active_elems = int(np.sum(~prob_ref.void_mask))
    nd_elems = int(np.sum(prob_ref.non_design_mask))
    print(
        f"[S09] Dual-Cylinder-Hub Robot Link {nx}x{ny}x{nz} ({Lx:.0f}x{Ly:.0f}x{Lz:.0f} mm) | "
        f"active={active_elems}/{prob_ref.mesh.n_elems}, nd={nd_elems}, DoF={prob_ref.mesh.n_dof:,}"
    )

    # 1. FEM 3D baseline
    t0 = time.perf_counter()
    res_fem = _build_hub_problem(nx, ny, nz, Lx, Ly, Lz).solve(
        vol_frac=vol_frac, n_iter=n_iter, optimizer="nlopt_ccsaq", solver_mode="fem_3d"
    )
    t_fem = time.perf_counter() - t0

    # 2. Matrix-Free HiDeNN-PCG (0 B 3D global stiffness assembly)
    t0 = time.perf_counter()
    res_pcg = _build_hub_problem(nx, ny, nz, Lx, Ly, Lz).solve(
        vol_frac=vol_frac, n_iter=n_iter, optimizer="nlopt_ccsaq", solver_mode="hidenn_pcg", use_chidenn=False
    )
    t_pcg = time.perf_counter() - t0

    # 3. Closed-loop Kratos 10.4.4 auto-polish on HiDeNN-PCG result
    kratos_ok = bool(use_kratos and is_kratos_available())
    t0 = time.perf_counter()
    if kratos_ok:
        res_pol = _build_hub_problem(nx, ny, nz, Lx, Ly, Lz).polish_with_kratos(
            res_pcg, n_polish_iter=kratos_polish_iters, force=True, solid_threshold=0.45
        )
    else:
        res_pol = res_pcg
    t_pol = time.perf_counter() - t0

    # 4. Independent Kratos 10.4.4 static von Mises stress verification across all 3 designs
    f_lc1 = np.zeros(prob_ref.mesh.n_dof, dtype=np.float64)
    f_lc1_sub = distribute_6dof_rbe_load(
        prob_ref.mesh.coords, prob_ref.load_nodes, np.array([0.0, 0.0, -1800.0]), np.array([0.0, 85_000.0, 0.0])
    )
    f_lc1.reshape(-1, 3)[prob_ref.load_nodes] = f_lc1_sub.reshape(-1, 3)

    f_lc2 = np.zeros(prob_ref.mesh.n_dof, dtype=np.float64)
    f_lc2_sub = distribute_6dof_rbe_load(
        prob_ref.mesh.coords, prob_ref.load_nodes, np.array([-900.0, 700.0, -600.0]), np.array([95_000.0, 0.0, 35_000.0])
    )
    f_lc2.reshape(-1, 3)[prob_ref.load_nodes] = f_lc2_sub.reshape(-1, 3)
    if kratos_ok:
        vm_fem, p99_fem, max_fem = _kratos_envelope_vm(prob_ref, res_fem.cleaned_rho_3d, f_lc1, f_lc2)
        vm_pcg, p99_pcg, max_pcg = _kratos_envelope_vm(prob_ref, res_pcg.cleaned_rho_3d, f_lc1, f_lc2)
        vm_pol, p99_pol, max_pol = _kratos_envelope_vm(prob_ref, res_pol.cleaned_rho_3d, f_lc1, f_lc2)
        cbar_label = "Kratos Envelope von Mises Stress (MPa)"
    else:
        vm_fem = res_fem.elem_energy_3d
        vm_pcg = res_pcg.elem_energy_3d
        vm_pol = res_pol.elem_energy_3d
        p99_fem = float(np.percentile(vm_fem[~prob_ref.void_mask], 99.0))
        p99_pcg = float(np.percentile(vm_pcg[~prob_ref.void_mask], 99.0))
        p99_pol = float(np.percentile(vm_pol[~prob_ref.void_mask], 99.0))
        max_fem, max_pcg, max_pol = float(np.max(vm_fem)), float(np.max(vm_pcg)), float(np.max(vm_pol))
        cbar_label = "Element Strain Energy (N·mm)"

    iou_pcg_pct = 100.0 * compute_topology_iou(res_pcg.cleaned_rho_3d, res_fem.cleaned_rho_3d, threshold=0.45)
    iou_pol_pct = 100.0 * compute_topology_iou(res_pol.cleaned_rho_3d, res_fem.cleaned_rho_3d, threshold=0.45)

    # 5. Watertight CAD STL export + divergence-theorem volume check
    stl_path = target_dir / "s09_robot_hub_link.stl"
    res_pol.export_stl(stl_path, threshold=0.45, smooth_iters=2, binary=True)
    solid_pol = (res_pol.cleaned_rho_3d >= 0.45) & (~prob_ref.void_mask)
    exact_vox_vol = float(np.sum(solid_pol) * prob_ref.mesh.elem_vol)
    v0, t0_mesh = extract_voxel_surface_mesh(
        np.where(prob_ref.void_mask, 0.0, res_pol.cleaned_rho_3d),
        prob_ref.mesh.xs,
        prob_ref.mesh.ys,
        prob_ref.mesh.zs,
        threshold=0.45,
        smooth_iters=0,
    )
    vs, ts_mesh = extract_voxel_surface_mesh(
        np.where(prob_ref.void_mask, 0.0, res_pol.cleaned_rho_3d),
        prob_ref.mesh.xs,
        prob_ref.mesh.ys,
        prob_ref.mesh.zs,
        threshold=0.45,
        smooth_iters=2,
    )
    wt_raw, bad_raw = _check_watertight_edges(t0_mesh)
    wt_sm, bad_sm = _check_watertight_edges(ts_mesh)
    vol_err_raw = abs(_signed_volume(v0, t0_mesh) - exact_vox_vol) / max(exact_vox_vol, 1e-12)
    vol_err_sm = abs(_signed_volume(vs, ts_mesh) - exact_vox_vol) / max(exact_vox_vol, 1e-12)

    # 6. Track B compact validation
    track_b = _run_track_b_static_checks(prob_ref, [res_fem.cleaned_rho_3d, res_pcg.cleaned_rho_3d, res_pol.cleaned_rho_3d])

    # 7. Dashboard PNG (pasteljet + true physical 3D axis ratio)
    def _plot_conv(ax: Any) -> None:
        ax.plot(np.arange(1, len(res_fem.compliance_history) + 1), res_fem.compliance_history, lw=1.8, color="#0F766E", label="fem_3d")
        ax.plot(np.arange(1, len(res_pcg.compliance_history) + 1), res_pcg.compliance_history, lw=1.8, ls="--", color="#2563EB", label="hidenn_pcg (0 B K)")
        if kratos_ok and len(res_pol.compliance_history) > len(res_pcg.compliance_history):
            ax.plot(
                np.arange(1, len(res_pol.compliance_history) + 1),
                res_pol.compliance_history,
                lw=1.4,
                ls=":",
                color="#DC2626",
                label="Kratos Polish",
            )
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Weighted Compliance (N·mm)")
        ax.set_title("이중 원통 허브 로봇 링크 수렴 이력")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, fontsize=7.6)

    c_fem = float(res_fem.compliance_history[-1])
    c_pcg = float(res_pcg.compliance_history[-1])
    c_pol = float(res_pol.compliance_history[-1])
    rows = [
        [
            "fem_3d (기준)",
            f"{c_fem:.1f}",
            "100.0%",
            f"{p99_fem:.2f}",
            f"{res_fem.f1_hz:.1f}",
            f"{res_fem.mass_g:.1f}",
            "OK" if res_fem.connectivity.hubs_connected_26 else "WARN",
            f"{t_fem:.1f} s",
        ],
        [
            "hidenn_pcg (0 B K)",
            f"{c_pcg:.1f}",
            f"{iou_pcg_pct:.1f}%",
            f"{p99_pcg:.2f}",
            f"{res_pcg.f1_hz:.1f}",
            f"{res_pcg.mass_g:.1f}",
            "OK" if res_pcg.connectivity.hubs_connected_26 else "WARN",
            f"{t_pcg:.1f} s",
        ],
        [
            f"Kratos Polish (+{kratos_polish_iters})",
            f"{c_pol:.1f}",
            f"{iou_pol_pct:.1f}%",
            f"{p99_pol:.2f}",
            f"{res_pol.f1_hz:.1f}",
            f"{res_pol.mass_g:.1f}",
            "OK" if res_pol.connectivity.hubs_connected_26 else "WARN",
            f"+{t_pol:.1f} s",
        ],
        [
            "CAD STL (Taubin 2)",
            f"{len(ts_mesh):,} tris",
            f"WT={'OK' if wt_sm else f'BAD({bad_sm})'}",
            f"ΔV {vol_err_sm*100:.2f}%",
            f"raw {vol_err_raw:.1e}",
            f"r={track_b['hidenn_fem_hex8_dCdX_fd_err']:.1e}",
            f"INN {track_b['inntd_knot_err']:.1e}",
            f"{stl_path.stat().st_size/1024:.0f} KB",
        ],
    ]

    png_path = target_dir / "s09_robot_hub_dashboard.png"
    BenchmarkDashboardBuilder().render_dashboard(
        png_path,
        suptitle="Stage 1 [S09] 이중 원통 허브 로봇 링크 — Matrix-Free PCG · Kratos Polish · CAD STL",
        subtitle=(
            f"{nx}×{ny}×{nz} ({Lx:.0f}×{Ly:.0f}×{Lz:.0f} mm · active {active_elems:,} el) · "
            f"Ø{Lz:.0f}/Ø{0.44*Lz:.1f} mm 보어 · vf={vol_frac} · 6-DoF 2하중 · pasteljet"
        ),
        panels=[
            TopologyPanelSpec(
                "fem_3d 기준해",
                f"C={c_fem:.1f} · P99={p99_fem:.2f} MPa · f1={res_fem.f1_hz:.1f} Hz",
                prob_ref.mesh,
                res_fem.cleaned_rho_3d,
                vm_fem,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                "hidenn_pcg (3D K = 0 B)",
                f"C={c_pcg:.1f} · IoU={iou_pcg_pct:.1f}% · P99={p99_pcg:.2f} MPa",
                prob_ref.mesh,
                res_pcg.cleaned_rho_3d,
                vm_pcg,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
            TopologyPanelSpec(
                "Kratos Polish (Closed-Loop)",
                f"C={c_pol:.1f} · IoU={iou_pol_pct:.1f}% · STL {len(ts_mesh):,} tris",
                prob_ref.mesh,
                res_pol.cleaned_rho_3d,
                vm_pol,
                void_mask=prob_ref.void_mask,
                elev=20.0,
                azim=-62.0,
            ),
        ],
        cbar_label=cbar_label,
        table_title="솔버·Kratos Polish·Watertight STL·Track B 정량 요약",
        table_headers=["Case", "C / Tris", "IoU / WT", "P99 / ΔV", "f1 / raw", "Mass / dC/dX", "Conn / INN", "Time / Size"],
        table_rows=rows,
        plot_callback=_plot_conv,
        cmap_name="pasteljet",
        col_widths=[0.18, 0.11, 0.11, 0.11, 0.11, 0.13, 0.13, 0.12],
        table_fontsize=7.0,
    )

    summary: dict[str, Any] = {
        "mesh": {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "Lx": Lx,
            "Ly": Ly,
            "Lz": Lz,
            "n_elems_total": prob_ref.mesh.n_elems,
            "n_elems_active": active_elems,
            "n_elems_non_design": nd_elems,
            "n_dof": prob_ref.mesh.n_dof,
            "vol_frac": vol_frac,
            "n_iter": n_iter,
        },
        "kratos_verified": kratos_ok,
        "cases": {
            "fem_3d": {
                "compliance_Nmm": round(c_fem, 4),
                "f1_hz": round(res_fem.f1_hz, 3),
                "mass_g": round(res_fem.mass_g, 2),
                "actual_vf": round(res_fem.actual_vol_frac, 4),
                "vm_p99_mpa": round(p99_fem, 3),
                "vm_max_mpa": round(max_fem, 3),
                "connected_26": bool(res_fem.connectivity.hubs_connected_26),
                "elapsed_s": round(t_fem, 3),
            },
            "hidenn_pcg": {
                "compliance_Nmm": round(c_pcg, 4),
                "f1_hz": round(res_pcg.f1_hz, 3),
                "mass_g": round(res_pcg.mass_g, 2),
                "actual_vf": round(res_pcg.actual_vol_frac, 4),
                "iou_vs_fem_pct": round(iou_pcg_pct, 2),
                "vm_p99_mpa": round(p99_pcg, 3),
                "vm_max_mpa": round(max_pcg, 3),
                "connected_26": bool(res_pcg.connectivity.hubs_connected_26),
                "elapsed_s": round(t_pcg, 3),
            },
            "kratos_polished": {
                "compliance_Nmm": round(c_pol, 4),
                "f1_hz": round(res_pol.f1_hz, 3),
                "mass_g": round(res_pol.mass_g, 2),
                "actual_vf": round(res_pol.actual_vol_frac, 4),
                "iou_vs_fem_pct": round(iou_pol_pct, 2),
                "vm_p99_mpa": round(p99_pol, 3),
                "vm_max_mpa": round(max_pol, 3),
                "connected_26": bool(res_pol.connectivity.hubs_connected_26),
                "elapsed_s": round(t_pol, 3),
                "polish_iters": kratos_polish_iters,
                "kratos_polished_flag": bool(res_pol.metadata.get("kratos_polish", {}).get("triggered", False)),
            },
        },
        "stl": {
            "path": stl_path.name,
            "file_bytes": int(stl_path.stat().st_size),
            "n_tris_raw": len(t0_mesh),
            "n_tris_taubin2": len(ts_mesh),
            "watertight_raw": wt_raw,
            "non_manifold_raw": bad_raw,
            "watertight_taubin2": wt_sm,
            "non_manifold_taubin2": bad_sm,
            "vol_err_raw": vol_err_raw,
            "vol_err_taubin2": vol_err_sm,
            "exact_voxel_vol_mm3": round(exact_vox_vol, 2),
        },
        "track_b": track_b,
        "outputs": {
            "dashboard_png": png_path.name,
            "stl": stl_path.name,
        },
    }
    json_path = target_dir / "s09_robot_hub_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[S09] Done | fem C={c_fem:.1f}, pcg C={c_pcg:.1f} (IoU={iou_pcg_pct:.1f}%), "
        f"polish C={c_pol:.1f} | STL WT={wt_sm} ΔV={vol_err_sm*100:.2f}% | Saved {png_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="S09 Dual-Cylinder-Hub Robot Link Benchmark")
    parser.add_argument("--nx", type=int, default=40)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--vol-frac", type=float, default=0.42)
    parser.add_argument("--n-iter", type=int, default=24)
    parser.add_argument("--polish-iters", type=int, default=6)
    parser.add_argument("--no-kratos", action="store_true")
    args = parser.parse_args()
    run_s09(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        vol_frac=args.vol_frac,
        n_iter=args.n_iter,
        kratos_polish_iters=args.polish_iters,
        use_kratos=not args.no_kratos,
    )


if __name__ == "__main__":
    main()
