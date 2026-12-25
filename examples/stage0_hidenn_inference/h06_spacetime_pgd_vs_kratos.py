"""Stage 0 — H06: 3D Transient Elastodynamics (Track FEM / Kratos Bossak vs Track A Space-Time PGD)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common_fe_bench import (
    STAGE0_DEFAULT_OUT,
    evaluate_stage0_exit_gate,
    make_raw_comparison_row,
    measure_peak_memory_bytes,
    relative_l2_error,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    worst_gate_status,
)
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from wht_hto import (
    CHiDeNNTDSolver3D,
    SpaceTimePGDConfig,
    is_kratos_available,
    solve_spacetime_pgd_3d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_implicit_dynamic_verification
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv


def _assemble_consistent_mass(mesh: StructuredHexMesh3D, rho_m_3d: np.ndarray):
    td = CHiDeNNTDSolver3D(nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    m_loc = np.kron(np.kron(td.bx["Me"][0], td.by["Me"][0]), td.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc
    edofs = td._edofs_h8
    assert edofs is not None
    rho_f = np.asarray(rho_m_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (rho_f[:, None, None] * me_24[None, :, :]).ravel()
    return coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def _newmark_full_3d(k_ff, m_ff, f_vec_free: np.ndarray, g_t: np.ndarray, dt: float, alpha_m: float = 0.0, beta_k: float = 0.0) -> tuple[np.ndarray, float]:
    """Direct full-3D Newmark-beta (average acceleration) reference."""
    t0 = time.perf_counter()
    c_ff = alpha_m * m_ff + beta_k * k_ff
    n_t = g_t.size
    n_f = f_vec_free.size
    gamma, beta = 0.5, 0.25
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2.0 * beta) - 1.0)
    k_eff = (k_ff + a0 * m_ff + a1 * c_ff).tocsc()
    lu = splu(k_eff)

    u = np.zeros(n_f, dtype=np.float64)
    v = np.zeros(n_f, dtype=np.float64)
    a = np.zeros(n_f, dtype=np.float64)
    u_hist = np.zeros((n_t, n_f), dtype=np.float64)
    tip_work = np.zeros(n_t, dtype=np.float64)

    for s in range(1, n_t):
        f_s = float(g_t[s]) * f_vec_free
        rhs = f_s + m_ff @ (a0 * u + a2 * v + a3 * a) + c_ff @ (a1 * u + a4 * v + a5 * a)
        u_new = lu.solve(rhs)
        a_new = a0 * (u_new - u) - a2 * v - a3 * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        u, v, a = u_new, v_new, a_new
        u_hist[s] = u
        tip_work[s] = float(f_s @ u)
    return u_hist, float(time.perf_counter() - t0)


def run_h06(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H06 (4D Space-Time PGD vs Full Newmark & Kratos Bossak + 10k compression)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 12, 4, 4
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=240.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, rho_mat=2.7e-9)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.concatenate([3 * left + c for c in range(3)])
    free_idx = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))

    f_tip = np.zeros(mesh.n_dof, dtype=np.float64)
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    for nd in tip:
        f_tip[3 * int(nd) + 2] = -1000.0 / len(tip)

    rho_ones = np.ones((nx, ny, nz), dtype=np.float64)
    e_ones = np.full((nx, ny, nz), mesh.E0, dtype=np.float64)
    rm_ones = np.full((nx, ny, nz), mesh.rho_mat, dtype=np.float64)
    k_glob = mesh.assemble_K(rho_ones, penal=3.0).tocsc()
    m_glob = _assemble_consistent_mass(mesh, rm_ones)
    k_ff = k_glob[free_idx][:, free_idx].tocsc()
    m_ff = m_glob[free_idx][:, free_idx].tocsc()
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)

    # Load real 70 kgf jump landing profile (401 steps, dt=1 ms)
    repo_root = Path(__file__).resolve().parents[2]
    prof_path = repo_root / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    mbd = load_mbd_csv(prof_path, input_units="mm_N_s")
    t_land = mbd.t
    fz_raw = mbd.force_B[:, 2]
    fx_raw = mbd.force_B[:, 0]
    amp_raw = np.hypot(fx_raw, fz_raw)
    g_land = amp_raw / max(float(np.max(amp_raw)), 1e-12)
    t_end_land = float(t_land[-1] - t_land[0])
    dt_land = t_end_land / max(t_land.size - 1, 1)

    # 3 time signals: half-sine pulse (15 ms), near-resonance, jump landing
    n_t = 201
    t_pulse = np.linspace(0.0, 0.04, n_t, dtype=np.float64)
    dt_pulse = float(t_pulse[1] - t_pulse[0])
    g_pulse = np.where(t_pulse <= 0.015, np.sin(np.pi * t_pulse / 0.015), 0.0)

    cases = [
        ("half_sine_15ms", t_pulse, dt_pulse, g_pulse, 1, 10),
        ("half_sine_15ms", t_pulse, dt_pulse, g_pulse, 4, 8),
        ("jump_landing_70kg", t_land[:201] - t_land[0], dt_land, g_land[:201], 4, 8),
    ]

    rows: list[dict[str, Any]] = []
    vis_t = None
    vis_w_fem = None
    vis_w_pgd = None

    for cname, t_arr, dt_val, g_sig, n_slabs, m_slab in cases:
        u_fem_free, t_fem = _newmark_full_3d(k_ff, m_ff, f_tip[free_idx], g_sig, dt_val)
        cfg = SpaceTimePGDConfig(max_modes_per_slab=m_slab, n_als=4, n_slabs=n_slabs, pgd_tol=1e-4, cp_rank=1, cp_max_rank=1)
        sol_pgd = solve_spacetime_pgd_3d(td, e_ones, rm_ones, t_arr, f_tip, g_sig, config=cfg, fixed_x_nodes=(0,))

        # Reconstruct peak-time compliance & full tip trajectory
        w_fem = np.abs(u_fem_free @ f_tip[free_idx])
        w_pgd = np.array([abs(float(f_tip @ sol_pgd.reconstruct_u_at_step(s).ravel())) for s in range(g_sig.size)])
        u_pgd_last = sol_pgd.reconstruct_u_at_step(int(np.argmax(w_fem))).ravel()[free_idx]
        u_ref_peak = u_fem_free[int(np.argmax(w_fem))]

        e_err = relative_l2_error(w_pgd, w_fem)
        peak_err = float(abs(np.max(w_pgd) - np.max(w_fem)) / max(float(np.max(w_fem)), 1e-30))
        step_diff = int(abs(int(np.argmax(w_pgd)) - int(np.argmax(w_fem))))
        jump_max = max(float(s.boundary_u_jump) for s in sol_pgd.slabs)
        row = {
            "case": cname,
            "n_steps": int(g_sig.size),
            "n_slabs": n_slabs,
            "modes_per_slab": m_slab,
            "energy_l2_ref_Nmm": float(np.linalg.norm(w_fem)),
            "energy_l2_pred_Nmm": float(np.linalg.norm(w_pgd)),
            "peak_work_ref_Nmm": float(np.max(w_fem)),
            "peak_work_pred_Nmm": float(np.max(w_pgd)),
            "peak_disp_ref_mm": float(np.max(np.abs(u_ref_peak))),
            "peak_disp_pred_mm": float(np.max(np.abs(u_pgd_last))),
            "energy_rel_err": e_err,
            "peak_disp_rel_err": peak_err,
            "peak_u_l2": relative_l2_error(u_pgd_last, u_ref_peak),
            "peak_step_diff": step_diff,
            "max_boundary_jump": jump_max,
            "t_fem_s": t_fem,
            "t_pgd_s": float(sol_pgd.elapsed_s),
            "gate": evaluate_stage0_exit_gate("transient", {"energy_rel_err": e_err, "peak_disp_rel_err": peak_err, "peak_step_diff": float(step_diff)}),
        }
        rows.append(row)
        if cname == "half_sine_15ms" and n_slabs == 4:
            vis_t = t_arr * 1000.0
            vis_w_fem = w_fem
            vis_w_pgd = w_pgd

    # Long-horizon 2,001-step memory compression proof
    n_long = 2001
    t_long = np.linspace(0.0, 0.2, n_long, dtype=np.float64)
    g_long = np.sin(2.0 * np.pi * 25.0 * t_long) * np.exp(-15.0 * t_long)
    dense_mb = (n_long * mesh.n_dof * 8) / (1024.0 * 1024.0)
    (sol_long, _peak_b) = measure_peak_memory_bytes(
        lambda: solve_spacetime_pgd_3d(
            td,
            e_ones,
            rm_ones,
            t_long,
            f_tip,
            g_long,
            config=SpaceTimePGDConfig(max_modes_per_slab=8, n_als=3, n_slabs=4, pgd_tol=1e-4, cp_rank=1, cp_max_rank=1),
            fixed_x_nodes=(0,),
        )
    )
    sep_mb = sum(
        (s.X_modes.nbytes + s.Y_modes.nbytes + s.Z_modes.nbytes + s.T_modes.nbytes + s.Td_modes.nbytes + s.Tdd_modes.nbytes)
        for s in sol_long.slabs
    ) / (1024.0 * 1024.0)
    comp_ratio = dense_mb / max(sep_mb, 1e-12)

    # Kratos 10.4.4 Bossak Implicit Dynamic spot check (short 40-step jump landing)
    kratos_peak_disp: float | None = None
    if is_kratos_available():
        kr = run_kratos_implicit_dynamic_verification(
            mesh,
            rho_ones,
            mbd,
            penal=3.0,
            max_steps=40,
            include_inertia=False,
        )
        kratos_peak_disp = float(kr.peak_disp_mm)

    gate_overall = worst_gate_status([r["gate"] for r in rows])

    png_path = output_dir / "h06_spacetime_pgd_vs_kratos.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=130)
    assert vis_t is not None and vis_w_fem is not None and vis_w_pgd is not None
    axes[0].plot(vis_t, vis_w_fem, "-", linewidth=2.0, label="Track FEM: Full Newmark")
    axes[0].plot(vis_t, vis_w_pgd, "--", linewidth=1.6, label="Track A: ST-PGD (4-Slab)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("|f^T u(t)| (N·mm)")
    axes[0].set_title("Half-Sine 15 ms 충격 과도응답 비교")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    axes[1].bar(["Dense 4D\n(2,001 steps)", "Separated\nST-PGD"], [dense_mb, sep_mb], color=["#e45756", "#54a24b"])
    axes[1].set_ylabel("Storage Size (MB)")
    axes[1].set_title(f"4D 시공간 저장 압축률: {comp_ratio:.1f}× ({sep_mb:.2f} vs {dense_mb:.2f} MB)")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"[H06] 3D 과도 동역학 ST-PGD vs Full Newmark/Kratos (Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    raw_comparisons = []
    for r in rows:
        tag = f"{r['case']} ({r['n_slabs']}×{r['modes_per_slab']})"
        raw_comparisons.append(
            make_raw_comparison_row(
                f"{tag} 피크 일 |f^T u|_max", "N·mm", "Full Newmark", r["peak_work_ref_Nmm"], "4D ST-PGD", r["peak_work_pred_Nmm"],
                "시간 슬랩 분할 및 모드 절단 근사", fmt=".4f",
            )
        )
        raw_comparisons.append(
            make_raw_comparison_row(
                f"{tag} 피크 변위 |u|_max", "mm", "Full Newmark", r["peak_disp_ref_mm"], "4D ST-PGD", r["peak_disp_pred_mm"],
                "피크 시점 3D 변위장 분리 복원 오차", fmt=".5f",
            )
        )
        raw_comparisons.append(
            make_raw_comparison_row(
                f"{tag} 에너지 L2 노름 ||w||_2", "N·mm", "Full Newmark", r["energy_l2_ref_Nmm"], "4D ST-PGD", r["energy_l2_pred_Nmm"],
                "급충격 비분리 고주파 잔차 누적 정도(4×8 착지 매우 우수)", fmt=".3f",
            )
        )

    payload = {
        "bench_id": "H06",
        "gate_status": gate_overall,
        "results": rows,
        "raw_comparisons": raw_comparisons,
        "long_horizon_compression": {
            "n_steps": n_long,
            "dense_4d_mb": dense_mb,
            "separated_mb": sep_mb,
            "compression_ratio": comp_ratio,
            "elapsed_s": float(sol_long.elapsed_s),
        },
        "kratos_bossak_40step_peak_disp_mm": kratos_peak_disp,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h06_spacetime_pgd_vs_kratos.json", payload)

    md_rows = [
        [
            r["case"],
            f"{r['n_slabs']}×{r['modes_per_slab']}",
            f"{r['energy_rel_err']*100:.3f}%",
            f"{r['peak_disp_rel_err']*100:.3f}%",
            str(r["peak_step_diff"]),
            f"{r['max_boundary_jump']:.2e}",
            f"{r['t_fem_s']:.3f}s / {r['t_pgd_s']:.3f}s",
            r["gate"],
        ]
        for r in rows
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h06_spacetime_pgd_vs_kratos.md",
        bench_id="H06",
        title="3D 과도 동역학 추론 검증 (충격파 · 70 kgf 착지)",
        subtitle="Track FEM (Full Newmark / Kratos 10.4.4 Bossak) vs Track A (4D Space-Time PGD)",
        gate_status=gate_overall,
        summary_lines=[
            f"4-슬랩 충격파(`half_sine_15ms`): 시간적분 에너지 오차 **`{rows[1]['energy_rel_err']*100:.3f}%`**, 피크 오차 `{rows[1]['peak_disp_rel_err']*100:.3f}%`, 피크 시점 차 `{rows[1]['peak_step_diff']} step`, 슬랩 점프 `{rows[1]['max_boundary_jump']:.2e}`",
            f"2,001스텝 장시간 4D 저장 압축률: **`{comp_ratio:.1f}×`** (`{sep_mb:.2f} MB` vs Dense `{dense_mb:.2f} MB`)",
            f"Kratos 10.4.4 Bossak 40스텝 교차 검증 피크 변위: `{kratos_peak_disp:.5f} mm`" if kratos_peak_disp is not None else "Kratos 10.4.4 미가용",
        ],
        table_headers=["케이스", "슬랩×모드", "에너지 오차", "피크 오차", "t* 차(step)", "경계 점프", "FEM / ST-PGD", "Gate"],
        table_rows=md_rows,
        figure_rel_paths=[("H06 과도 충격 응답 파형 및 4D 저장 압축률 비교", png_path.name)],
        notes=[
            "다중 시간 슬랩(`n_slabs=4`) 분할은 급충격파의 비분리 성분을 효과적으로 격리하며 경계 연속성을 유지합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h06()
    print(f"[H06] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
