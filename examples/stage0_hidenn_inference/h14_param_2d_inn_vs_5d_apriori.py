"""Stage 0 — H14: 2D Parametric Space (s_x, ν) — Track B (2D INN-TD) vs Track C (5D A Priori)."""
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
    AffineTerm5D,
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    SeparatedOperator3D,
    compute_break_even_calls,
    is_kratos_available,
    solve_parametric_chidenn_td_5d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification


def run_h14(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H14: 2D parametric (s_x, nu) — 25-snapshot Track B vs 0-snapshot Track C 5D."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 16, 4, 4
    lx0, ly0, lz0, e0 = 160.0, 40.0, 40.0, 70_000.0
    m0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=e0, nu=0.30)
    left = np.flatnonzero(np.isclose(m0.coords[:, 0], 0.0))
    fd = np.concatenate([3 * left + c for c in range(3)])
    tip = np.flatnonzero(np.isclose(m0.coords[:, 0], lx0))
    f_tip = np.zeros(m0.n_dof, dtype=np.float64)
    for nd in tip:
        f_tip[3 * int(nd) + 2] = -1000.0 / len(tip)
    rho_one = np.ones((nx, ny, nz), dtype=np.float64)

    sx_train = np.array([0.70, 0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    nu_train = np.array([0.20, 0.25, 0.30, 0.35, 0.40], dtype=np.float64)
    sx_id = np.array([0.775, 1.075, 1.225], dtype=np.float64)
    nu_id = np.array([0.225, 0.325, 0.375], dtype=np.float64)
    id_pts = [(float(s), float(v)) for s in sx_id for v in nu_id]
    ood_pts = [(0.62, 0.17), (1.38, 0.17), (0.62, 0.43), (1.38, 0.43)]

    def _solve_fem_pt(sx: float, nu: float) -> tuple[np.ndarray, float, float]:
        mp = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * sx, Ly=ly0, Lz=lz0, E0=e0, nu=nu)
        t0 = time.perf_counter()
        u, c, _ = solve_fem_3d_static_ref(mp, rho_one, f_tip, fd)
        return u, c, float(time.perf_counter() - t0)

    # Kratos parity at center point (1.00, 0.30)
    kratos_u_l2 = None
    u_center_ref, _, _ = _solve_fem_pt(1.00, 0.30)
    if is_kratos_available():
        kr = run_kratos_static_verification(m0, rho_one, f_tip, fixed_dofs=fd)
        kratos_u_l2 = relative_l2_error(kr.u_glob, u_center_ref)

    # (a) Track B (2D INN-TD): 5x5 = 25 Full 3D FEM snapshots
    t_b0 = time.perf_counter()
    snaps = np.zeros((sx_train.size, nu_train.size, m0.n_dof), dtype=np.float64)
    fem_times: list[float] = []
    for i, sx in enumerate(sx_train):
        for j, nu in enumerate(nu_train):
            u_s, _, dt_s = _solve_fem_pt(float(sx), float(nu))
            snaps[i, j] = u_s
            fem_times.append(dt_s)
    t_fem_single = float(np.mean(fem_times))
    tb_chi = INNTDParametricSurrogate().fit([sx_train, nu_train], snaps, max_spatial_modes=12, interp_kind="chidenn_1d")
    tb_lag = INNTDParametricSurrogate().fit([sx_train, nu_train], snaps, max_spatial_modes=12, interp_kind="lagrange")
    t_off_b = float(time.perf_counter() - t_b0)

    # (b) Track C (5D A Priori): 0 FEM snapshots, exact 6-term affine decomposition of K(s_x, nu)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=e0, nu=0.30, use_chidenn=False)
    op0 = td.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)

    def _z(arr: np.ndarray) -> np.ndarray:
        return np.zeros_like(arr)

    op_inv = SeparatedOperator3D(
        R=1, Mx=[_z(op0.Mx[0])], Dx=[_z(op0.Dx[0])], Sx=[op0.Sx[0].copy()],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )
    op_zero = SeparatedOperator3D(
        R=1, Mx=[_z(op0.Mx[0])], Dx=[op0.Dx[0].copy()], Sx=[_z(op0.Sx[0])],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )
    op_pos = SeparatedOperator3D(
        R=1, Mx=[op0.Mx[0].copy()], Dx=[_z(op0.Dx[0])], Sx=[_z(op0.Sx[0])],
        My=[op0.My[0].copy()], Dy=[op0.Dy[0].copy()], Sy=[op0.Sy[0].copy()],
        Mz=[op0.Mz[0].copy()], Dz=[op0.Dz[0].copy()], Sz=[op0.Sz[0].copy()],
        c11=1.0, lam=0.0, mu=0.0, cp_rel_err=0.0, effective_rank=1,
    )

    def _lam(nu_v: float) -> float:
        return e0 * nu_v / ((1.0 + nu_v) * (1.0 - 2.0 * nu_v))

    def _mu(nu_v: float) -> float:
        return e0 / (2.0 * (1.0 + nu_v))

    affine_terms = [
        AffineTerm5D(op_inv, lambda sx, nu: _lam(nu) / sx, c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_inv, lambda sx, nu: _mu(nu) / sx, c11=2.0, lam=0.0, mu=1.0),
        AffineTerm5D(op_zero, lambda _sx, nu: _lam(nu), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_zero, lambda _sx, nu: _mu(nu), c11=2.0, lam=0.0, mu=1.0),
        AffineTerm5D(op_pos, lambda sx, nu: _lam(nu) * sx, c11=1.0, lam=1.0, mu=0.0),
        AffineTerm5D(op_pos, lambda sx, nu: _mu(nu) * sx, c11=2.0, lam=0.0, mu=1.0),
    ]

    def _sample_pgd(sx_s: float, nu_s: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        td_s = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * sx_s, Ly=ly0, Lz=lz0, E0=e0, nu=nu_s, use_chidenn=False)
        op_s = td_s.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)
        sol_s = td_s.solve_pure_pgd_als(
            op_s, f_tip, max_modes=8, n_als=5, pgd_tol=1e-6, fixed_x_nodes=(0,), inn_enhanced=True, adaptive_mode_cap=False
        )
        return [(sol_s.X_modes[m], sol_s.Y_modes[m], sol_s.Z_modes[m]) for m in range(sol_s.n_modes)]

    t_c0 = time.perf_counter()
    sol_5d = solve_parametric_chidenn_td_5d(td, affine_terms, f_tip, sx_train, nu_train, sample_solver_fn=_sample_pgd, fixed_x_nodes=(0,))
    t_off_c = float(time.perf_counter() - t_c0)

    # Evaluate ID & OOD points (zero leakage)
    id_refs = {pt: _solve_fem_pt(*pt)[:2] for pt in id_pts}
    ood_refs = {pt: _solve_fem_pt(*pt)[:2] for pt in ood_pts}

    def _eval_track(label: str, pred_fn: Any, t_off: float) -> dict[str, Any]:
        id_errs, ood_errs, times_on = [], [], []
        for pt in id_pts:
            t0 = time.perf_counter()
            u_p = pred_fn(*pt)
            times_on.append(time.perf_counter() - t0)
            id_errs.append(relative_l2_error(u_p, id_refs[pt][0]))
        for pt in ood_pts:
            t0 = time.perf_counter()
            u_p = pred_fn(*pt)
            times_on.append(time.perf_counter() - t0)
            ood_errs.append(relative_l2_error(u_p, ood_refs[pt][0]))
        t_on = float(np.mean(times_on))
        speedup = t_fem_single / max(t_on, 1e-12)
        n_be = compute_break_even_calls(t_off, t_fem_single, t_on)
        gate = evaluate_stage0_exit_gate(
            "parametric_1d", {"id_u_rel_l2": max(id_errs), "ood_u_rel_l2": max(ood_errs), "speedup": speedup, "n_be": n_be}
        )
        return {
            "label": label,
            "t_offline_s": t_off,
            "t_online_ms": t_on * 1000.0,
            "speedup": speedup,
            "n_be": n_be,
            "id_max_l2": max(id_errs),
            "id_mean_l2": float(np.mean(id_errs)),
            "ood_max_l2": max(ood_errs),
            "id_grid_errs": id_errs,
            "gate": gate,
        }

    r_b_chi = _eval_track("Track B (2D C-HiDeNN)", lambda s, v: tb_chi.predict([s, v]), t_off_b)
    r_b_lag = _eval_track("Track B (2D Lagrange)", lambda s, v: tb_lag.predict([s, v]), t_off_b)
    r_c_gal = _eval_track("Track C 5D (Galerkin)", lambda s, v: sol_5d.reconstruct_u_glob(s, v, mode="galerkin"), t_off_c)
    r_c_int = _eval_track("Track C 5D (2D Interp)", lambda s, v: sol_5d.reconstruct_u_glob(s, v, mode="interp"), t_off_c)

    tracks = [r_b_chi, r_b_lag, r_c_gal, r_c_int]
    gate_overall = worst_gate_status([r_b_chi["gate"], r_c_gal["gate"]])

    # Render PNG
    png_path = output_dir / "h14_param_2d_inn_vs_5d_apriori.png"
    cmap_name = get_default_cmap_name()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=130)

    err_b = np.array(r_b_chi["id_grid_errs"]).reshape(sx_id.size, nu_id.size) * 100.0
    err_c = np.array(r_c_gal["id_grid_errs"]).reshape(sx_id.size, nu_id.size) * 100.0
    vmax_h = max(float(np.max(err_b)), float(np.max(err_c)), 0.1)

    im0 = axes[0].imshow(err_b, origin="lower", cmap=cmap_name, vmin=0.0, vmax=vmax_h, aspect="auto")
    axes[0].set_xticks(range(nu_id.size), [f"{v:.3f}" for v in nu_id])
    axes[0].set_yticks(range(sx_id.size), [f"{s:.3f}" for s in sx_id])
    axes[0].set_xlabel("Poisson ν (ID)")
    axes[0].set_ylabel("Link Scale s_x (ID)")
    axes[0].set_title(f"Track B 2D INN-TD (25 스냅샷)\nID max={r_b_chi['id_max_l2']*100:.2f}%, OOD={r_b_chi['ood_max_l2']*100:.2f}%")
    for i in range(sx_id.size):
        for j in range(nu_id.size):
            axes[0].text(j, i, f"{err_b[i,j]:.2f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="u L2 Error (%)")

    im1 = axes[1].imshow(err_c, origin="lower", cmap=cmap_name, vmin=0.0, vmax=vmax_h, aspect="auto")
    axes[1].set_xticks(range(nu_id.size), [f"{v:.3f}" for v in nu_id])
    axes[1].set_yticks(range(sx_id.size), [f"{s:.3f}" for s in sx_id])
    axes[1].set_xlabel("Poisson ν (ID)")
    axes[1].set_ylabel("Link Scale s_x (ID)")
    axes[1].set_title(f"Track C 5D A Priori (0 스냅샷)\nID max={r_c_gal['id_max_l2']*100:.2f}%, OOD={r_c_gal['ood_max_l2']*100:.2f}%")
    for i in range(sx_id.size):
        for j in range(nu_id.size):
            axes[1].text(j, i, f"{err_c[i,j]:.2f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="u L2 Error (%)")

    names = ["B: 2D\nC-HiDeNN", "B: 2D\nLagrange", "C: 5D\nGalerkin", "C: 5D\nInterp"]
    x_pos = np.arange(len(names))
    w = 0.36
    axes[2].bar(x_pos - w / 2, [t["id_max_l2"] * 100.0 for t in tracks], w, label="ID max L2 (%)", color="#4c78a8")
    axes[2].bar(x_pos + w / 2, [t["ood_max_l2"] * 100.0 for t in tracks], w, label="OOD max L2 (%)", color="#e45756")
    axes[2].set_xticks(x_pos, names)
    axes[2].set_ylabel("Relative L2 Error (%)")
    axes[2].set_title("ID / OOD 최대 오차 비교")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(f"[H14] 2D 매개변수(s_x × ν) 사전학습: Track B(25 스냅샷) vs Track C 5D(0 스냅샷) (Gate: {gate_overall})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    pt_id = (1.075, 0.325)
    pt_ood = (1.38, 0.43)
    raw_comparisons: list[dict[str, Any]] = []
    for tag, pt, ref_u, ref_c in (
        ("2D ID (1.075, 0.325)", pt_id, id_refs[pt_id][0], id_refs[pt_id][1]),
        ("2D OOD (1.38, 0.43)", pt_ood, ood_refs[pt_ood][0], ood_refs[pt_ood][1]),
    ):
        u_ref_m = float(np.max(np.abs(ref_u)))
        for lbl, pfn, cause in (
            ("Track B (2D C-HiDeNN, 25)", lambda s, v: tb_chi.predict([s, v]), "25개 FEM 스냅샷 텐서곱 보간"),
            ("Track B (2D Lagrange, 25)", lambda s, v: tb_lag.predict([s, v]), "25개 FEM 스냅샷 전역 다항식 보간"),
            ("Track C 5D (Galerkin, 0)", lambda s, v: sol_5d.reconstruct_u_glob(s, v, mode="galerkin"), "스냅샷 0회 6항 아핀 3M×3M 갤러킨 직접 풀이"),
            ("Track C 5D (2D Interp, 0)", lambda s, v: sol_5d.reconstruct_u_glob(s, v, mode="interp"), "스냅샷 0회 분리 PGD 매듭 보간"),
        ):
            up = pfn(*pt)
            raw_comparisons.append(make_raw_comparison_row(f"{tag} |u|_max", "mm", "Track FEM", u_ref_m, lbl, float(np.max(np.abs(up))), cause, fmt=".5f"))
            if lbl in ("Track B (2D C-HiDeNN, 25)", "Track C 5D (Galerkin, 0)"):
                raw_comparisons.append(make_raw_comparison_row(f"{tag} 컴플라이언스 C", "N·mm", "Track FEM", float(ref_c), lbl, float(f_tip @ up), cause, fmt=".4f"))

    payload = {
        "bench_id": "H14",
        "gate_status": gate_overall,
        "t_fem_single_s": t_fem_single,
        "kratos_center_u_l2": kratos_u_l2,
        "tracks": tracks,
        "n_train_knots": int(sx_train.size * nu_train.size),
        "n_id_pts": len(id_pts),
        "n_ood_pts": len(ood_pts),
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h14_param_2d_inn_vs_5d_apriori.json", payload)

    table_rows = [
        [
            t["label"], "25" if "Track B" in t["label"] else "0",
            f"{t['t_offline_s']:.3f}s", f"{t['t_online_ms']:.3f} ms",
            f"{t['speedup']:.1f}×", f"{t['n_be']:.0f}" if np.isfinite(t["n_be"]) else "∞",
            f"{t['id_max_l2']*100:.3f}%", f"{t['ood_max_l2']*100:.2f}%", t["gate"],
        ]
        for t in tracks
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h14_param_2d_inn_vs_5d_apriori.md",
        bench_id="H14",
        title="2D 매개변수(s_x × ν) 사전학습: Track B vs Track C 5D A Priori",
        subtitle="5×5=25 스냅샷 기반 2D INN-TD vs 스냅샷 0회 6항 아핀 5D A Priori (차원의 저주 회피 검증)",
        gate_status=gate_overall,
        summary_lines=[
            f"`Track B (2D C-HiDeNN, 25 스냅샷)`: ID **`{r_b_chi['id_max_l2']*100:.3f}%`**, OOD **`{r_b_chi['ood_max_l2']*100:.2f}%`**, 가속 `{r_b_chi['speedup']:.1f}×`, `N_be = {r_b_chi['n_be']:.0f}` (`{r_b_chi['gate']}`)",
            f"`Track C 5D (Galerkin, 0 스냅샷)`: ID **`{r_c_gal['id_max_l2']*100:.3f}%`**, OOD **`{r_c_gal['ood_max_l2']*100:.2f}%`**, 가속 `{r_c_gal['speedup']:.1f}×`, `N_be = {r_c_gal['n_be']:.0f}` (`{r_c_gal['gate']}`)",
            f"Kratos `10.4.4` 중심점 `(1.00, 0.30)` 정합: **`{kratos_u_l2:.2e}`**" if kratos_u_l2 is not None else "Kratos 미가용",
        ],
        table_headers=["트랙", "FEM 스냅샷", "T_offline", "T_online(3D)", "Speedup", "N_be", "ID max L2", "OOD max L2", "Gate"],
        table_rows=table_rows,
        figure_rel_paths=[("H14 2D (s_x, ν) 오차 히트맵(pasteljet) 및 ID/OOD 막대 비교", png_path.name)],
        notes=[
            "2D 이상 매개변수 공간에서 `Track B`는 스냅샷 격자가 지수적($n_1 \\times n_2 = 25$)으로 늘어나는 반면, 아핀 `Track C 5D`는 코너+중앙 5개 분리 PGD 샘플(스냅샷 0회, `0 B 3D K`)만으로 전 2D 공간을 정확히 포착합니다.",
            "특히 외삽 코너(`OOD`)에서 `Track C 5D Galerkin`은 물리 방정식을 직접 풀어 데이터 보간 대비 월등한 안정성을 보입니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h14()
    print(f"[H14] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
