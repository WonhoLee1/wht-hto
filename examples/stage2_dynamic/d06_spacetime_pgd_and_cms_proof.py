"""Stage 2 [D06]: Higher-Resolution Space-Time PGD / Time-Slab PGD, Craig-Bampton CMS & 1D-TD Eigenmodes."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import eigsh, splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    CHiDeNNTDSolver3D,
    MorphedGrid1D,
    SpaceTimePGDConfig,
    TopologyPanelSpec,
    build_craig_bampton_cms,
    solve_3d_separated_td_eigenmodes,
    solve_spacetime_pgd_3d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _assemble_consistent_mass(mesh: StructuredHexMesh3D, rho_m_3d: np.ndarray) -> csc_matrix:
    """Assemble exact 3D H8 consistent mass matrix matching separated Kronecker products."""
    solver = CHiDeNNTDSolver3D(
        nx=mesh.nx,
        ny=mesh.ny,
        nz=mesh.nz,
        Lx=mesh.Lx,
        Ly=mesh.Ly,
        Lz=mesh.Lz,
        E0=mesh.E0,
        nu=mesh.nu,
        use_chidenn=False,
    )
    m_loc = np.kron(np.kron(solver.bx["Me"][0], solver.by["Me"][0]), solver.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc
    edofs = solver._edofs_h8
    assert edofs is not None
    rho_flat = np.asarray(rho_m_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (rho_flat[:, None, None] * me_24[None, :, :]).ravel()
    return coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def _solve_3d_fem_newmark(
    mesh: StructuredHexMesh3D,
    rho_m_3d: np.ndarray,
    times: np.ndarray,
    f_spatial: np.ndarray,
    g_time: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    alpha_m: float = 0.0,
    beta_k: float = 0.0,
    gamma: float = 0.5,
    beta: float = 0.25,
) -> np.ndarray:
    """Independent full 3D H8 FEM Newmark-beta reference solver returning `(N_t, n_dof)`."""
    K_3d = mesh.assemble_K(np.ones(mesh.n_elems, dtype=np.float64), penal=1.0).tocsc()
    M_3d = _assemble_consistent_mass(mesh, rho_m_3d)
    C_3d = (alpha_m * M_3d + beta_k * K_3d).tocsc()
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[np.asarray(fixed_dofs, dtype=np.int64)] = False
    free = np.flatnonzero(free_mask)
    K_ff = K_3d[free][:, free].tocsc()
    M_ff = M_3d[free][:, free].tocsc()
    C_ff = C_3d[free][:, free].tocsc()
    lu_m = splu(M_ff)

    dt = float(times[1] - times[0])
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)
    a6 = dt * (1.0 - gamma)
    a7 = gamma * dt
    lu_eff = splu((K_ff + a1 * C_ff + a0 * M_ff).tocsc())

    f_f = f_spatial[free]
    u_full = np.zeros((len(times), mesh.n_dof), dtype=np.float64)
    u = np.zeros(free.size, dtype=np.float64)
    v = np.zeros(free.size, dtype=np.float64)
    acc = lu_m.solve(g_time[0] * f_f)
    for n in range(len(times) - 1):
        rhs = (
            g_time[n + 1] * f_f
            + M_ff @ (a0 * u + a2 * v + a3 * acc)
            + C_ff @ (a1 * u + a4 * v + a5 * acc)
        )
        u_new = lu_eff.solve(rhs)
        acc_new = a0 * (u_new - u) - a2 * v - a3 * acc
        v_new = v + a6 * acc + a7 * acc_new
        u, v, acc = u_new, v_new, acc_new
        u_full[n + 1, free] = u
    return u_full


def _nodal_disp_to_elem_mag(mesh: StructuredHexMesh3D, u_nodal: np.ndarray) -> np.ndarray:
    """Compute element-mean displacement magnitude `(nx, ny, nz)` (mm)."""
    u_mag = np.linalg.norm(u_nodal.reshape(mesh.n_nodes, 3), axis=1)
    return np.mean(u_mag[mesh.conn], axis=1).reshape(mesh.nx, mesh.ny, mesh.nz)


def _make_tip_load(mesh: StructuredHexMesh3D, fz: float = -2400.0) -> tuple[np.ndarray, int]:
    """Return nodal tip force vector and center tip node index."""
    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    f[3 * tip_nodes + 2] = fz / len(tip_nodes)
    dists = np.hypot(mesh.coords[tip_nodes, 1], mesh.coords[tip_nodes, 2])
    probe_nd = int(tip_nodes[int(np.argmin(dists))])
    return f, probe_nd


def run_d06(
    *,
    nx: int = 16,
    ny: int = 6,
    nz: int = 6,
    Lx: float = 320.0,
    Ly: float = 120.0,
    Lz: float = 120.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute D06 Space-Time PGD, Time-Slab shock, 10k-step compression, CMS & 1D-TD eigenmodes."""
    repo_root = Path(__file__).resolve().parents[2]
    target_dir = out_dir or (repo_root / "outputs" / "stage2")
    target_dir.mkdir(parents=True, exist_ok=True)

    mesh = StructuredHexMesh3D(
        nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz, E0=70_000.0, nu=0.33, rho_mat=2.7e-9
    )
    solver = CHiDeNNTDSolver3D(
        nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz, E0=70_000.0, nu=0.33, use_chidenn=False
    )
    E_3d = np.full((nx, ny, nz), mesh.E0, dtype=np.float64)
    rho_m_3d = np.full((nx, ny, nz), mesh.rho_mat, dtype=np.float64)
    fix_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fix_dofs = np.concatenate([3 * fix_nodes + c for c in range(3)])
    f_tip, probe_nd = _make_tip_load(mesh, fz=-2400.0)
    probe_iy, probe_iz = ny // 2, nz // 2

    print(f"[D06] High-Res Beam {nx}x{ny}x{nz} ({Lx:.0f}x{Ly:.0f}x{Lz:.0f} mm, {mesh.n_dof:,} DoF)")

    # 1. Single-slab smooth pulse Space-Time PGD vs Full 3D FEM Newmark-beta
    t_smooth = np.linspace(0.0, 0.030, 61, dtype=np.float64)
    g_smooth = np.sin(np.pi * t_smooth / 0.030) ** 2
    t0 = time.perf_counter()
    u_ref_smooth = _solve_3d_fem_newmark(mesh, rho_m_3d, t_smooth, f_tip, g_smooth, fix_dofs)
    t_fem_smooth = time.perf_counter() - t0
    pgd_smooth = solve_spacetime_pgd_3d(
        solver,
        E_3d,
        rho_m_3d,
        t_smooth,
        f_tip,
        g_smooth,
        nu=mesh.nu,
        config=SpaceTimePGDConfig(max_modes_per_slab=10, n_als=4, pgd_tol=1e-4, n_slabs=1),
    )
    u_tip_ref_s = u_ref_smooth[:, 3 * probe_nd + 2]
    u_tip_pgd_s = pgd_smooth.evaluate_node_history(nx, probe_iy, probe_iz)[:, 2]
    tip_err_smooth = float(np.linalg.norm(u_tip_pgd_s - u_tip_ref_s) / max(float(np.linalg.norm(u_tip_ref_s)), 1e-30))
    peak_idx_s = int(np.argmax(np.abs(u_tip_pgd_s)))
    u_peak_smooth = pgd_smooth.reconstruct_u_at_step(peak_idx_s).reshape(mesh.n_dof)
    field_smooth = _nodal_disp_to_elem_mag(mesh, u_peak_smooth)

    # 2. 4-slab Time-Slab PGD sharp 12 ms half-sine shock vs Full 3D FEM
    t_shock = np.linspace(0.0, 0.020, 81, dtype=np.float64)
    g_shock = np.where(t_shock <= 0.012, np.sin(np.pi * t_shock / 0.012), 0.0)
    t0 = time.perf_counter()
    u_ref_shock = _solve_3d_fem_newmark(mesh, rho_m_3d, t_shock, f_tip, g_shock, fix_dofs)
    t_fem_shock = time.perf_counter() - t0
    pgd_shock = solve_spacetime_pgd_3d(
        solver,
        E_3d,
        rho_m_3d,
        t_shock,
        f_tip,
        g_shock,
        nu=mesh.nu,
        config=SpaceTimePGDConfig(max_modes_per_slab=10, n_als=4, pgd_tol=1e-4, n_slabs=4),
    )
    u_tip_ref_k = u_ref_shock[:, 3 * probe_nd + 2]
    u_tip_pgd_k = pgd_shock.evaluate_node_history(nx, probe_iy, probe_iz)[:, 2]
    tip_err_shock = float(np.linalg.norm(u_tip_pgd_k - u_tip_ref_k) / max(float(np.linalg.norm(u_tip_ref_k)), 1e-30))
    peak_idx_k = int(np.argmax(np.abs(u_tip_pgd_k)))
    u_peak_shock = pgd_shock.reconstruct_u_at_step(peak_idx_k).reshape(mesh.n_dof)
    field_shock = _nodal_disp_to_elem_mag(mesh, u_peak_shock)
    # Check inter-slab displacement jump continuity
    max_slab_jump = 0.0
    for s_idx in range(len(pgd_shock.slabs) - 1):
        b_step = pgd_shock.slabs[s_idx].step_end
        u_left = pgd_shock.slabs[s_idx].T_modes[:, :, -1]
        u_right = pgd_shock.slabs[s_idx + 1].T_modes[:, :, 0]
        rec_l = np.einsum("ma,mai,maj,mak->ijka", u_left, pgd_shock.slabs[s_idx].X_modes, pgd_shock.slabs[s_idx].Y_modes, pgd_shock.slabs[s_idx].Z_modes, optimize=True)
        rec_r = np.einsum("ma,mai,maj,mak->ijka", u_right, pgd_shock.slabs[s_idx + 1].X_modes, pgd_shock.slabs[s_idx + 1].Y_modes, pgd_shock.slabs[s_idx + 1].Z_modes, optimize=True)
        jump = float(np.linalg.norm(rec_r - rec_l) / max(float(np.linalg.norm(rec_l)), 1e-30))
        max_slab_jump = max(max_slab_jump, jump)
        _ = b_step

    # 3. 10,001-step MorphedGrid1D (20x6x6) ultra-low-memory scaling benchmark
    nx_m = 20
    xs_m = Lx * (np.linspace(0.0, 1.0, nx_m + 1) ** 1.15)
    ys_m = np.linspace(-0.5 * Ly, 0.5 * Ly, ny + 1)
    zs_m = np.linspace(-0.5 * Lz, 0.5 * Lz, nz + 1)
    mgrid = MorphedGrid1D(xs=xs_m, ys=ys_m, zs=zs_m)
    t_10k = np.linspace(0.0, 0.050, 10_001, dtype=np.float64)
    g_10k = np.where(t_10k <= 0.015, np.sin(np.pi * t_10k / 0.015), 0.0)
    nnx_m, nny_m, nnz_m = len(mgrid.xs), len(mgrid.ys), len(mgrid.zs)
    f_10k = np.zeros(nnx_m * nny_m * nnz_m * 3, dtype=np.float64)
    tip_count = nny_m * nnz_m
    for j in range(nny_m):
        for k in range(nnz_m):
            nid = nx_m * nny_m * nnz_m + j * nnz_m + k
            f_10k[3 * nid + 2] = -2400.0 / tip_count
    pgd_10k = solve_spacetime_pgd_3d(
        mgrid,
        np.full((nx_m, ny, nz), mesh.E0, dtype=np.float64),
        np.full((nx_m, ny, nz), mesh.rho_mat, dtype=np.float64),
        t_10k,
        f_10k,
        g_10k,
        nu=mesh.nu,
        config=SpaceTimePGDConfig(max_modes_per_slab=8, n_als=3, pgd_tol=1e-4, n_slabs=1),
    )

    # 4. Craig-Bampton CMS & 3D Separated 1D-TD Eigenmodes vs Full 3D FEM
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fix_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    K_ff = mesh.assemble_K(np.ones(mesh.n_elems, dtype=np.float64), penal=1.0)[free_dofs][:, free_dofs].tocsc()
    M_ff = _assemble_consistent_mass(mesh, rho_m_3d)[free_dofs][:, free_dofs].tocsc()
    ev_ref, _ = eigsh(K_ff, k=4, M=M_ff, sigma=0.0, which="LM", tol=1e-8)
    freqs_ref = np.sqrt(np.maximum(np.sort(ev_ref), 0.0)) / (2.0 * np.pi)

    tip_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    tip_glob_dofs = np.sort(np.concatenate([3 * tip_nodes + c for c in range(3)]))
    b_local = np.searchsorted(free_dofs, tip_glob_dofs)
    cb = build_craig_bampton_cms(K_ff, M_ff, b_local, n_fixed_modes=12)
    freqs_cb, _ = cb.solve_reduced_eigenmodes(n_modes=3)
    cb_freq_err = float(np.max(np.abs(freqs_cb - freqs_ref[:3]) / freqs_ref[:3]))
    # Guyan static check
    f_b = np.zeros(b_local.size, dtype=np.float64)
    f_b[2::3] = -100.0
    f_full = np.zeros(free_dofs.size, dtype=np.float64)
    f_full[b_local] = f_b
    u_full = splu(K_ff).solve(f_full)
    q_cb = np.zeros(cb.n_cb_dofs, dtype=np.float64)
    q_cb[: b_local.size] = np.linalg.solve(cb.K_cb[: b_local.size, : b_local.size], f_b)
    guyan_err = float(np.linalg.norm(cb.expand_to_full(q_cb) - u_full) / np.linalg.norm(u_full))

    sep_modal = solve_3d_separated_td_eigenmodes(
        solver, E_3d, rho_m_3d, n_modes=3, n_basis_modes=12, n_als=4
    )
    td_f1_err = abs(float(sep_modal.freqs_hz[0]) - float(freqs_ref[0])) / float(freqs_ref[0])
    mode0_u = sep_modal.reconstruct_mode_3d(0).reshape(mesh.n_dof)
    mode0_field = _nodal_disp_to_elem_mag(mesh, mode0_u)
    mode0_field = mode0_field / max(float(np.max(mode0_field)), 1e-12) * max(float(np.max(field_smooth)), 1e-12)

    solid_all = np.ones((nx, ny, nz), dtype=np.float64)

    def _plot_histories(ax: Any) -> None:
        ax.plot(t_smooth * 1000.0, u_tip_ref_s, lw=2.0, color="#0F766E", label="Smooth FEM")
        ax.plot(t_smooth * 1000.0, u_tip_pgd_s, lw=1.6, ls="--", color="#2563EB", label="Smooth ST-PGD")
        ax.plot(t_shock * 1000.0, u_tip_ref_k, lw=1.6, color="#9A3412", label="Shock FEM")
        ax.plot(t_shock * 1000.0, u_tip_pgd_k, lw=1.4, ls=":", color="#DC2626", label="Shock 4-Slab PGD")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Tip Z Displacement (mm)")
        ax.set_title("끝단 과도 변위 이력 비교 (Space-Time PGD vs 3D FEM)")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.5)

    rows = [
        ["ST-PGD Smooth (1-Slab)", f"{mesh.n_dof:,}", "0 B K/M", f"M={pgd_smooth.slabs[0].n_modes}", f"tip {tip_err_smooth:.2e}", f"{pgd_smooth.compression_ratio:.1f}×", f"{pgd_smooth.elapsed_s:.2f} s"],
        ["ST-PGD Shock (4-Slab)", f"{mesh.n_dof:,}", "0 B K/M", f"4×M={pgd_shock.slabs[0].n_modes}", f"tip {tip_err_shock:.2e}", f"jump {max_slab_jump:.1e}", f"{pgd_shock.elapsed_s:.2f} s"],
        ["Morphed 10,001 Steps", f"{nnx_m*nny_m*nnz_m*3:,}", "0 B K/M", f"M={pgd_10k.slabs[0].n_modes}", f"{pgd_10k.compressed_bytes/1e6:.2f} MB", f"vs {pgd_10k.full_dense_bytes/1e6:.1f} MB ({pgd_10k.compression_ratio:.1f}×)", f"{pgd_10k.elapsed_s:.2f} s"],
        ["Craig-Bampton CMS", f"{cb.n_full_dofs}→{cb.n_cb_dofs}", f"{cb.reduction_ratio:.2f}×", "12 fixed", f"Guyan {guyan_err:.1e}", f"f1..f3 {cb_freq_err:.2e}", "-"],
        ["1D-TD Eigenmodes", f"{mesh.n_dof:,}", "0 B K/M", "12 basis", f"f1={sep_modal.freqs_hz[0]:.2f} Hz", f"Ref {freqs_ref[0]:.2f} ({td_f1_err*100:.2f}%)", f"{sep_modal.elapsed_s:.2f} s"],
    ]

    png_path = target_dir / "d06_spacetime_cms_dashboard.png"
    BenchmarkDashboardBuilder().render_dashboard(
        png_path,
        suptitle="Stage 2 [D06] Space-Time PGD / Time-Slab 충격 · Craig-Bampton CMS · 1D-TD 고유모드",
        subtitle=f"{nx}×{ny}×{nz} ({Lx:.0f}×{Ly:.0f}×{Lz:.0f} mm · {mesh.n_dof:,} DoF) · Morphed {nx_m}×{ny}×{nz} 10,001-Step · pasteljet",
        panels=[
            TopologyPanelSpec(
                "ST-PGD Smooth Peak",
                f"tip err={tip_err_smooth:.2e} · t={t_smooth[peak_idx_s]*1000:.1f} ms",
                mesh,
                solid_all,
                field_smooth,
                elev=20.0,
                azim=-58.0,
            ),
            TopologyPanelSpec(
                "4-Slab Shock Peak",
                f"tip err={tip_err_shock:.2e} · jump={max_slab_jump:.1e}",
                mesh,
                solid_all,
                field_shock,
                elev=20.0,
                azim=-58.0,
            ),
            TopologyPanelSpec(
                "1D-TD 1차 고유모드 (정규화)",
                f"f1={sep_modal.freqs_hz[0]:.2f} vs {freqs_ref[0]:.2f} Hz ({td_f1_err*100:.2f}%)",
                mesh,
                solid_all,
                mode0_field,
                elev=20.0,
                azim=-58.0,
            ),
        ],
        cbar_label="Element-Mean Displacement |u| (mm) (Mode 1 scaled)",
        table_title="비조립 시공간 PGD · 압축률 · CMS · 분리형 고유치 정량 요약",
        table_headers=["Method", "DoF", "3D Matrix / Red", "Modes", "Accuracy / Mem", "Ref / Ratio", "Time"],
        table_rows=rows,
        plot_callback=_plot_histories,
        cmap_name="pasteljet",
        col_widths=[0.20, 0.11, 0.12, 0.10, 0.15, 0.22, 0.10],
        table_fontsize=7.0,
    )

    summary: dict[str, Any] = {
        "mesh": {"nx": nx, "ny": ny, "nz": nz, "Lx": Lx, "Ly": Ly, "Lz": Lz, "n_dof": mesh.n_dof},
        "smooth_pgd": {
            "n_steps": len(t_smooth),
            "n_modes": int(pgd_smooth.slabs[0].n_modes),
            "tip_rel_err": tip_err_smooth,
            "cp_err_k": float(pgd_smooth.cp_rel_err_k),
            "cp_err_m": float(pgd_smooth.cp_rel_err_m),
            "compression_ratio": float(pgd_smooth.compression_ratio),
            "pgd_elapsed_s": round(pgd_smooth.elapsed_s, 3),
            "fem_elapsed_s": round(t_fem_smooth, 3),
        },
        "shock_4slab": {
            "n_steps": len(t_shock),
            "n_slabs": 4,
            "tip_rel_err": tip_err_shock,
            "max_inter_slab_jump": max_slab_jump,
            "pgd_elapsed_s": round(pgd_shock.elapsed_s, 3),
            "fem_elapsed_s": round(t_fem_shock, 3),
        },
        "morphed_10k": {
            "nx": nx_m,
            "ny": ny,
            "nz": nz,
            "n_steps": len(t_10k),
            "compressed_mb": round(pgd_10k.compressed_bytes / 1e6, 3),
            "full_dense_mb": round(pgd_10k.full_dense_bytes / 1e6, 3),
            "compression_ratio": round(pgd_10k.compression_ratio, 2),
            "elapsed_s": round(pgd_10k.elapsed_s, 3),
        },
        "craig_bampton": {
            "n_full_dofs": int(cb.n_full_dofs),
            "n_cb_dofs": int(cb.n_cb_dofs),
            "reduction_ratio": round(cb.reduction_ratio, 3),
            "guyan_static_err": guyan_err,
            "max_freq_rel_err_3modes": cb_freq_err,
            "freqs_cb_hz": [round(float(x), 3) for x in freqs_cb],
            "freqs_ref_hz": [round(float(x), 3) for x in freqs_ref[:3]],
        },
        "separated_1d_td_modal": {
            "f1_td_hz": round(float(sep_modal.freqs_hz[0]), 3),
            "f1_ref_hz": round(float(freqs_ref[0]), 3),
            "f1_rel_err_pct": round(td_f1_err * 100.0, 4),
            "elapsed_s": round(sep_modal.elapsed_s, 3),
        },
        "outputs": {"dashboard_png": png_path.name},
    }
    json_path = target_dir / "d06_spacetime_cms_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[D06] Done | Smooth err={tip_err_smooth:.2e}, Shock4 err={tip_err_shock:.2e}, "
        f"10k comp={pgd_10k.compression_ratio:.1f}x, CB={cb.reduction_ratio:.2f}x, "
        f"TD f1 err={td_f1_err*100:.3f}% | Saved {png_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="D06 Space-Time PGD, CMS & 1D-TD Eigenmodes Proof")
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=6)
    parser.add_argument("--nz", type=int, default=6)
    args = parser.parse_args()
    run_d06(nx=args.nx, ny=args.ny, nz=args.nz)


if __name__ == "__main__":
    main()
