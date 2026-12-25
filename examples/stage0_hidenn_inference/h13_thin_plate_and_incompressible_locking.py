"""Stage 0 — H13: High-Slenderness Thin Plate Bending (L/t=20) & Near-Incompressible Locking (ν→0.495)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common_fe_bench import (
    STAGE0_DEFAULT_OUT,
    evaluate_stage0_exit_gate,
    get_default_cmap_name,
    make_raw_comparison_row,
    relative_l2_error,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    solve_fem_3d_static_ref,
    worst_gate_status,
)

from wht_hto import (
    AffineLoadTerm4D,
    AffineTerm4D,
    CHiDeNNTDSolver3D,
    is_kratos_available,
    solve_hybrid_pgd_pcg,
    solve_parametric_chidenn_td_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _timo_deflection(L: float, b: float, t: float, E0: float, nu: float, P: float) -> float:
    i_yy = b * t**3 / 12.0
    a_sec = b * t
    g_mod = E0 / (2.0 * (1.0 + nu))
    return (P * L**3) / (3.0 * E0 * i_yy) + (P * L) / ((5.0 / 6.0) * g_mod * a_sec)


def run_h13(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H13: Thin-strip shear locking (L/t=20) & volumetric locking (nu->0.495)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()
    kratos_ok = is_kratos_available()

    # (a) Thin plate/strip bending (L=200, b=40, t=10 mm, L/t=20)
    L_p, b_p, t_p, E0, nu_p, P_p = 200.0, 40.0, 10.0, 70_000.0, 0.30, 100.0
    w_timo = _timo_deflection(L_p, b_p, t_p, E0, nu_p, P_p)
    thin_rows: list[dict[str, Any]] = []
    vis_thin = None
    for nx, ny, nz in ((8, 2, 2), (16, 4, 2), (32, 4, 4)):
        mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=L_p, Ly=b_p, Lz=t_p, E0=E0, nu=nu_p)
        left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
        fd = np.concatenate([3 * left + c for c in range(3)])
        tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L_p))
        f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
        for nd in tip:
            f_glob[3 * int(nd) + 2] = -P_p / len(tip)
        rho = np.ones((nx, ny, nz), dtype=np.float64)
        e_3d = np.full((nx, ny, nz), E0, dtype=np.float64)

        u_fem, _, _ = solve_fem_3d_static_ref(mesh, rho, f_glob, fd)
        w_fem = float(np.mean(np.abs(u_fem[3 * tip + 2])))

        td_p2 = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=L_p, Ly=b_p, Lz=t_p, E0=E0, nu=nu_p, use_chidenn=True, p_order=2)
        op_p2 = td_p2.build_separated_operator(e_3d, rank_rho=1, adaptive_tol=None)
        sol_td = td_p2.solve_pure_pgd_als(op_p2, f_glob, max_modes=8, n_als=5, fixed_x_nodes=(0,), inn_enhanced=True, adaptive_mode_cap=False)
        w_td_p2 = float(np.mean(np.abs(sol_td.reconstruct_u_glob()[3 * tip + 2])))

        sol_pcg = solve_hybrid_pgd_pcg(td_p2, e_3d, f_glob, op=op_p2, pgd_modes=6, pgd_als=4, max_pcg_iter=600, pcg_tol=1e-7, fixed_x_nodes=(0,))
        u_pcg = sol_pcg.reconstruct_u_glob()
        w_pcg_p2 = float(np.mean(np.abs(u_pcg[3 * tip + 2])))

        thin_rows.append(
            {
                "mesh": f"{nx}×{ny}×{nz}",
                "h_x": L_p / nx,
                "n_dof": mesh.n_dof,
                "w_fem_mm": w_fem,
                "fem_ratio": w_fem / w_timo,
                "fem_err": abs(w_fem - w_timo) / w_timo,
                "w_td_p2_mm": w_td_p2,
                "td_p2_ratio": w_td_p2 / w_timo,
                "td_p2_err": abs(w_td_p2 - w_timo) / w_timo,
                "w_pcg_p2_mm": w_pcg_p2,
                "pcg_p2_ratio": w_pcg_p2 / w_timo,
                "pcg_p2_err": abs(w_pcg_p2 - w_timo) / w_timo,
            }
        )
        if nx == 32:
            umag = np.linalg.norm(u_pcg.reshape(-1, 3), axis=1)
            el_umag = np.array([float(np.mean(umag[mesh.conn[e]])) for e in range(mesh.n_elems)]).reshape(nx, ny, nz)
            vis_thin = (mesh, el_umag)

    hx = np.array([r["h_x"] for r in thin_rows])
    slope_fem = float(np.polyfit(np.log(hx), np.log([max(r["fem_err"], 1e-12) for r in thin_rows]), 1)[0])
    slope_p2 = float(np.polyfit(np.log(hx), np.log([max(r["pcg_p2_err"], 1e-12) for r in thin_rows]), 1)[0])

    # (b) Near-incompressible volumetric locking (16x4x4 cantilever, nu in [0.30..0.495])
    nx_v, ny_v, nz_v = 16, 4, 4
    L_v, b_v, t_v, P_v = 160.0, 40.0, 40.0, 1000.0
    nu_list = [0.30, 0.40, 0.45, 0.48, 0.49, 0.495]
    m0 = StructuredHexMesh3D(nx=nx_v, ny=ny_v, nz=nz_v, Lx=L_v, Ly=b_v, Lz=t_v, E0=E0, nu=0.30)
    left_v = np.flatnonzero(np.isclose(m0.coords[:, 0], 0.0))
    fd_v = np.concatenate([3 * left_v + c for c in range(3)])
    tip_v = np.flatnonzero(np.isclose(m0.coords[:, 0], L_v))
    f_v = np.zeros(m0.n_dof, dtype=np.float64)
    for nd in tip_v:
        f_v[3 * int(nd) + 2] = -P_v / len(tip_v)

    # Track C 4D A Priori trained on nu in [0.30, 0.495]
    td_c = CHiDeNNTDSolver3D(nx=nx_v, ny=ny_v, nz=nz_v, Lx=L_v, Ly=b_v, Lz=t_v, E0=E0, nu=0.30, use_chidenn=False)
    op_u = td_c.build_separated_operator(np.ones((nx_v, ny_v, nz_v)), rank_rho=1, adaptive_tol=None)
    nu_knots = np.array([0.30, 0.35, 0.40, 0.45, 0.48, 0.49, 0.495], dtype=np.float64)
    terms_nu = [
        AffineTerm4D(op_u, lambda v: E0 * v / ((1.0 + v) * (1.0 - 2.0 * v)), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm4D(op_u, lambda v: E0 / (2.0 * (1.0 + v)), c11=2.0, lam=0.0, mu=1.0),
    ]
    loads_nu = [AffineLoadTerm4D(f_v, lambda v: np.ones_like(v, dtype=np.float64))]
    sol_4d = solve_parametric_chidenn_td_4d(terms_nu, loads_nu, nu_knots, max_modes=12, n_als=5, fixed_x_nodes=(0,), use_chidenn_theta=True)

    vol_rows: list[dict[str, Any]] = []
    for nu_v in nu_list:
        mv = StructuredHexMesh3D(nx=nx_v, ny=ny_v, nz=nz_v, Lx=L_v, Ly=b_v, Lz=t_v, E0=E0, nu=nu_v)
        w_t = _timo_deflection(L_v, b_v, t_v, E0, nu_v, P_v)
        u_fem_v, _, _ = solve_fem_3d_static_ref(mv, np.ones((nx_v, ny_v, nz_v)), f_v, fd_v)
        w_fem_v = float(np.mean(np.abs(u_fem_v[3 * tip_v + 2])))

        td_vp2 = CHiDeNNTDSolver3D(nx=nx_v, ny=ny_v, nz=nz_v, Lx=L_v, Ly=b_v, Lz=t_v, E0=E0, nu=nu_v, use_chidenn=True, p_order=2)
        op_vp2 = td_vp2.build_separated_operator(np.full((nx_v, ny_v, nz_v), E0), rank_rho=1, adaptive_tol=None)
        sol_vp2 = solve_hybrid_pgd_pcg(td_vp2, np.full((nx_v, ny_v, nz_v), E0), f_v, op=op_vp2, pgd_modes=6, pgd_als=4, max_pcg_iter=600, pcg_tol=1e-7, fixed_x_nodes=(0,))
        w_p2_v = float(np.mean(np.abs(sol_vp2.reconstruct_u_glob()[3 * tip_v + 2])))

        u_4d = sol_4d.reconstruct_u_glob(nu_v)
        w_4d_v = float(np.mean(np.abs(u_4d[3 * tip_v + 2])))
        err_4d_vs_fem = relative_l2_error(u_4d, u_fem_v)

        kr_err = None
        if kratos_ok and nu_v in (0.30, 0.495):
            kr = run_kratos_static_verification(mv, np.ones((nx_v, ny_v, nz_v)), f_v, fixed_dofs=fd_v)
            kr_err = relative_l2_error(kr.u_glob, u_fem_v)

        vol_rows.append(
            {
                "nu": nu_v,
                "w_timo_mm": w_t,
                "w_fem_mm": w_fem_v,
                "fem_ratio": w_fem_v / w_t,
                "w_p2_mm": w_p2_v,
                "p2_ratio": w_p2_v / w_t,
                "w_4d_mm": w_4d_v,
                "c4d_vs_fem_l2": err_4d_vs_fem,
                "kratos_u_l2": kr_err,
            }
        )

    gate_thin = evaluate_stage0_exit_gate(
        "static", {"u_rel_l2": thin_rows[-1]["pcg_p2_err"], "u_max_rel": thin_rows[-1]["pcg_p2_err"], "c_rel_err": thin_rows[-1]["pcg_p2_err"]}
    )
    gate_lock = evaluate_stage0_exit_gate(
        "static", {"u_rel_l2": vol_rows[-1]["c4d_vs_fem_l2"], "u_max_rel": vol_rows[-1]["c4d_vs_fem_l2"], "c_rel_err": abs(vol_rows[-1]["fem_ratio"] - 1.0)}
    )
    gate_overall = worst_gate_status([gate_thin, gate_lock])

    # Render PNG
    png_path = output_dir / "h13_thin_plate_and_incompressible_locking.png"
    cmap_name = get_default_cmap_name()
    fig = plt.figure(figsize=(14.5, 6.8), dpi=130)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.05], wspace=0.28)

    assert vis_thin is not None
    mv_t, el_umag = vis_thin
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    sm1 = render_voxel_blocks_3d(ax1, np.ones_like(el_umag, dtype=bool), el_umag, mv_t.xs, mv_t.ys, mv_t.zs, vmax=float(np.max(el_umag)), cmap_name=cmap_name)
    ax1.set_title(f"Thin Strip L/t=20 (32×4×4)\nPCG p=2 = {thin_rows[-1]['pcg_p2_ratio']*100:.1f}% of Timoshenko")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    fig.colorbar(sm1, ax=ax1, shrink=0.65, pad=0.05, label="|u| (mm)")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.loglog(hx, [r["fem_err"] for r in thin_rows], "o-", label=f"P1 H8 FEM (slope={slope_fem:.2f})")
    ax2.loglog(hx, [r["pcg_p2_err"] for r in thin_rows], "s--", label=f"C-HiDeNN p=2 PCG (slope={slope_p2:.2f})")
    ax2.loglog(hx, [r["td_p2_err"] for r in thin_rows], "^:", label="C-HiDeNN p=2 TD")
    ax2.set_xlabel("Element size h_x (mm)")
    ax2.set_ylabel("Tip Deflection Rel Error vs Timoshenko")
    ax2.set_title("박판 L/t=20 h-수렴 & 전단 잠김 완화")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[0, 2])
    nus = [r["nu"] for r in vol_rows]
    ax3.plot(nus, [r["fem_ratio"] for r in vol_rows], "o-", label="P1 H8 FEM / Timoshenko")
    ax3.plot(nus, [r["p2_ratio"] for r in vol_rows], "s--", label="C-HiDeNN p=2 PCG / Timoshenko")
    ax3.axhline(1.0, color="gray", linestyle="--", label="No Locking = 1.0")
    ax3.set_xlabel("Poisson's Ratio ν")
    ax3.set_ylabel("w_num / w_Timoshenko")
    ax3.set_title("근비압축성(ν→0.495) 체적 잠김 거동")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle(f"[H13] 박판 굽힘(L/t=20) & 근비압축성(ν→0.495) 잠김 테스트 (Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.96, top=0.86, bottom=0.14)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    raw_comparisons = [
        make_raw_comparison_row("박판 L/t=20 (8×2×2) 끝단 처짐 w", "mm", "Timoshenko 이론", w_timo, "P1 H8 FEM", thin_rows[0]["w_fem_mm"], "거친 격자 + 고세장비 전단 잠김 심화", fmt=".5f"),
        make_raw_comparison_row("박판 L/t=20 (8×2×2) 끝단 처짐 w", "mm", "Timoshenko 이론", w_timo, "C-HiDeNN p=2 PCG", thin_rows[0]["w_pcg_p2_mm"], "이차 MLS 패치로 전단 잠김 대폭 완화", fmt=".5f"),
        make_raw_comparison_row("박판 L/t=20 (32×4×4) 끝단 처짐 w", "mm", "Timoshenko 이론", w_timo, "P1 H8 FEM", thin_rows[-1]["w_fem_mm"], "선형 P1 H8 잔여 전단 잠김", fmt=".5f"),
        make_raw_comparison_row("박판 L/t=20 (32×4×4) 끝단 처짐 w", "mm", "Timoshenko 이론", w_timo, "C-HiDeNN p=2 PCG", thin_rows[-1]["w_pcg_p2_mm"], "C-HiDeNN p=2 고차 굽힘 정확도 회복", fmt=".5f"),
        make_raw_comparison_row("근비압축성 ν=0.30 (16×4×4) 처짐 w", "mm", "Timoshenko 이론", vol_rows[0]["w_timo_mm"], "P1 H8 FEM", vol_rows[0]["w_fem_mm"], "금속 구간(ν=0.30) 체적 잠김 미미", fmt=".5f"),
        make_raw_comparison_row("근비압축성 ν=0.495 (16×4×4) 처짐 w", "mm", "Timoshenko 이론", vol_rows[-1]["w_timo_mm"], "P1 H8 FEM", vol_rows[-1]["w_fem_mm"], "완전 적분 변위 요소의 극한 체적 잠김", fmt=".5f"),
        make_raw_comparison_row("근비압축성 ν=0.495 (16×4×4) 처짐 w", "mm", "Timoshenko 이론", vol_rows[-1]["w_timo_mm"], "C-HiDeNN p=2 PCG", vol_rows[-1]["w_p2_mm"], "고차 p=2 기저가 체적 잠김 상당 부분 완화", fmt=".5f"),
        make_raw_comparison_row("근비압축성 ν=0.495 Track C 4D 처짐 w", "mm", "P1 H8 FEM", vol_rows[-1]["w_fem_mm"], "Track C 4D", vol_rows[-1]["w_4d_mm"], "동일 P1 이산화 기준 무데이터 4D 분리 정합", fmt=".5f"),
    ]

    payload = {
        "bench_id": "H13",
        "gate_status": gate_overall,
        "gate_breakdown": {"thin_plate": gate_thin, "incompressible_locking": gate_lock},
        "thin_plate": {"L_over_t": L_p / t_p, "w_timo_mm": w_timo, "rows": thin_rows, "h_slopes": {"fem_p1": slope_fem, "pcg_p2": slope_p2}},
        "volumetric_locking": {"rows": vol_rows},
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h13_thin_plate_and_incompressible_locking.json", payload)

    table_rows: list[list[str]] = [
        [
            "Thin L/t=20", r["mesh"], f"P1 {r['fem_ratio']*100:.1f}%", f"p=2 PCG {r['pcg_p2_ratio']*100:.1f}%",
            f"p=2 TD {r['td_p2_ratio']*100:.1f}%", f"err {r['pcg_p2_err']*100:.2f}%", "-", gate_thin,
        ]
        for r in thin_rows
    ] + [
        [
            f"VolLock ν={r['nu']:.3f}", "16×4×4", f"P1 {r['fem_ratio']*100:.1f}%", f"p=2 PCG {r['p2_ratio']*100:.1f}%",
            f"4D vs FEM {r['c4d_vs_fem_l2']*100:.2f}%", "-", f"{r['kratos_u_l2']:.2e}" if r["kratos_u_l2"] is not None else "-",
            evaluate_stage0_exit_gate("static", {"u_rel_l2": r["c4d_vs_fem_l2"], "u_max_rel": r["c4d_vs_fem_l2"], "c_rel_err": abs(r["fem_ratio"] - 1.0)}),
        ]
        for r in vol_rows
    ]

    md_path = save_stage0_markdown_report(
        output_dir / "h13_thin_plate_and_incompressible_locking.md",
        bench_id="H13",
        title="박판 굽힘(L/t=20) & 근비압축성(ν→0.495) 잠김 테스트",
        subtitle="전단·체적 잠김 극한 조건에서 P1 H8 FEM vs C-HiDeNN p=2(PCG/TD) vs Track C 4D A Priori",
        gate_status=gate_overall,
        summary_lines=[
            f"박판 `L/t=20` (`32×4×4`): P1 H8 회복률 **`{thin_rows[-1]['fem_ratio']*100:.1f}%`** vs C-HiDeNN `p=2` PCG **`{thin_rows[-1]['pcg_p2_ratio']*100:.1f}%`** (기울기: P1 `{slope_fem:.2f}` vs `p=2` `{slope_p2:.2f}`)",
            f"근비압축성 `ν=0.495` (`16×4×4`): P1 H8 `w/w_Timo = {vol_rows[-1]['fem_ratio']*100:.1f}%` vs C-HiDeNN `p=2` PCG **`{vol_rows[-1]['p2_ratio']*100:.1f}%`**, `Track C 4D` vs P1 FEM `u_L2 = {vol_rows[-1]['c4d_vs_fem_l2']*100:.2f}%`",
            f"Kratos `10.4.4` P1 정합: `ν=0.30` **`{vol_rows[0]['kratos_u_l2']:.2e}`**, `ν=0.495` **`{vol_rows[-1]['kratos_u_l2']:.2e}`**" if vol_rows[0]["kratos_u_l2"] is not None else "Kratos 미가용",
        ],
        table_headers=["케이스", "격자", "P1 H8 FEM", "C-HiDeNN p=2", "TD / 4D 비교", "오차", "Kratos u_L2", "Gate"],
        table_rows=table_rows,
        figure_rel_paths=[("H13 박판 굽힘(pasteljet) · h-수렴 기울기 · 근비압축성 잠김 곡선", png_path.name)],
        notes=[
            "고세장비 박판(`L/t=20`)에서 C-HiDeNN `p=2`는 동일 격자의 선형 P1 H8 대비 전단 잠김을 크게 완화합니다.",
            "비압축성 극한(`ν=0.495`)의 체적 잠김은 완전 적분 변위 기반 요소의 본질적 한계이므로, 고무·탄성체 해석 시 B-bar/혼합 정식화 또는 고차 `p≥2` 요소가 필요합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h13()
    print(f"[H13] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
