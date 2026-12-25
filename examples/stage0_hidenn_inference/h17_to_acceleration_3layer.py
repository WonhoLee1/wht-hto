"""Stage 0 — H17: 3-Layer TO Acceleration Proof (Track A PCG vs On-the-Fly RB-TO vs Warm+RB-TO)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common_fe_bench import (
    STAGE0_DEFAULT_OUT,
    compliance_rel_error,
    evaluate_stage0_exit_gate,
    get_default_cmap_name,
    make_raw_comparison_row,
    relative_l2_error,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    worst_gate_status,
)
from scipy.sparse.linalg import splu

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    INNTDParametricSurrogate,
    compute_topology_iou,
    is_kratos_available,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _eval_fem_static(mesh: StructuredHexMesh3D, rho_3d: np.ndarray, f_glob: np.ndarray, fixed_dofs: np.ndarray) -> tuple[np.ndarray, float, float]:
    free = np.ones(mesh.n_dof, dtype=bool)
    free[fixed_dofs] = False
    fi = np.flatnonzero(free)
    k_ff = mesh.assemble_K(rho_3d, penal=3.0)[fi][:, fi].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[fi] = splu(k_ff).solve(f_glob[fi])
    return u, float(f_glob[fi] @ u[fi]), float(np.max(np.abs(u)))


def run_h17(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H17: real 3D SIMP TO comparing 3-layer acceleration strategies + Kratos 10.4.4."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 24, 6, 8
    lx, ly, lz = 360.0, 60.0, 120.0
    vf_tgt = 0.40
    n_iter = 30
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=70_000.0, nu=0.33)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.concatenate([3 * left + c for c in range(3)])
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    f_glob[3 * tip + 2] = -1500.0 / tip.size

    def _make_prob() -> DesignProblem:
        return (
            DesignProblem(mesh=mesh)
            .set_manufacturing(symmetry="1-pln-y")
            .add_loadcase(ForceLoadCase(name="TipShear", force_N=(0.0, 0.0, -1500.0)))
        )

    # 1. Track FEM Reference (Sparse LU, 30 iters)
    t0 = time.perf_counter()
    res_fem = _make_prob().solve(vol_frac=vf_tgt, n_iter=n_iter, optimizer="oc", solver_mode="fem_3d")
    t_fem_s = float(time.perf_counter() - t0)

    # 2. Layer 1: Track A hidenn_pcg (0 B 3D K, 1-vec u_prev warm start)
    t0 = time.perf_counter()
    res_l1 = _make_prob().solve(
        vol_frac=vf_tgt, n_iter=n_iter, optimizer="oc", solver_mode="hidenn_pcg",
        use_chidenn=False, use_rb_recycle=False,
    )
    t_l1_s = float(time.perf_counter() - t0)

    # 3. Layer 1+2: Data-Free On-the-Fly Deflated/Recycled PCG RB-TO (Track D+E, use_rb_recycle=True)
    t0 = time.perf_counter()
    res_l12 = _make_prob().solve(
        vol_frac=vf_tgt, n_iter=n_iter, optimizer="oc", solver_mode="hidenn_pcg",
        use_chidenn=False, use_rb_recycle=True, rb_max_basis=10, rb_tol=1e-3,
    )
    t_l12_s = float(time.perf_counter() - t0)

    # 4. Layer 1+2+3: Track B 1D v_f Warm-Start + On-the-Fly RB-TO (12 physical iters)
    vf_train = np.array([0.25, 0.35, 0.45, 0.55], dtype=np.float64)
    t_off0 = time.perf_counter()
    snaps = [
        _make_prob().solve(vol_frac=float(v), n_iter=14, optimizer="oc", solver_mode="fem_3d").rho_3d
        for v in vf_train
    ]
    tb_vf = INNTDParametricSurrogate().fit([vf_train], np.stack(snaps, axis=0), max_spatial_modes=4, interp_kind="chidenn_1d")
    t_off_s = float(time.perf_counter() - t_off0)

    rho0 = np.clip(tb_vf.predict([vf_tgt]), 1e-3, 1.0)
    t0 = time.perf_counter()
    res_l123 = _make_prob().solve(
        vol_frac=vf_tgt, n_iter=12, optimizer="oc", solver_mode="hidenn_pcg",
        use_chidenn=False, use_rb_recycle=True, rb_max_basis=10, rb_tol=1e-3,
        warm_start_rho=rho0,
    )
    t_l123_s = float(time.perf_counter() - t0)

    # Independent exact Full 3D FEM evaluation on all 4 final topologies
    _, c_fem_ref, u_max_ref = _eval_fem_static(mesh, res_fem.rho_3d, f_glob, fd)
    _, c_l1, u_max_l1 = _eval_fem_static(mesh, res_l1.rho_3d, f_glob, fd)
    u_l12_fem, c_l12, u_max_l12 = _eval_fem_static(mesh, res_l12.rho_3d, f_glob, fd)
    _, c_l123, u_max_l123 = _eval_fem_static(mesh, res_l123.rho_3d, f_glob, fd)

    kratos_u_l2: float | None = None
    if is_kratos_available():
        kr = run_kratos_static_verification(mesh, res_l12.rho_3d, f_glob, penal=3.0, fixed_dofs=fd)
        kratos_u_l2 = relative_l2_error(kr.u_glob, u_l12_fem)

    def _row_dict(label: str, res_obj: Any, c_val: float, u_mx: float, elapsed: float, iters: int) -> dict[str, Any]:
        iou = float(compute_topology_iou(res_obj.rho_3d, res_fem.rho_3d))
        c_err = compliance_rel_error(c_val, c_fem_ref)
        conn = bool(res_obj.connectivity.hubs_connected_26)
        return {
            "label": label,
            "n_iter": iters,
            "c_fem_Nmm": c_val,
            "u_max_mm": u_mx,
            "c_rel_err": c_err,
            "iou": iou,
            "connected_26": conn,
            "elapsed_s": elapsed,
            "total_pcg_iters": int(res_obj.metadata.get("total_pcg_iters", 0)),
            "total_rb_matvecs": int(res_obj.metadata.get("total_rb_matvecs", 0)),
            "rb_fast_accepts": int(res_obj.metadata.get("rb_fast_accepts", 0)),
            "rb_total_solves": int(res_obj.metadata.get("rb_total_solves", 0)),
            "pcg_iters_history": list(res_obj.metadata.get("pcg_iters_history", [])),
            "gate": evaluate_stage0_exit_gate("to_loop", {"iou": iou, "c_kr_rel_err": c_err, "connected_26": conn}),
        }

    rows = [
        _row_dict("Track FEM (Ref)", res_fem, c_fem_ref, u_max_ref, t_fem_s, n_iter),
        _row_dict("L1: hidenn_pcg (1-vec)", res_l1, c_l1, u_max_l1, t_l1_s, n_iter),
        _row_dict("L1+2: On-the-Fly RB-TO", res_l12, c_l12, u_max_l12, t_l12_s, n_iter),
        _row_dict("L1+2+3: Warm+RB-TO", res_l123, c_l123, u_max_l123, t_l123_s, 12),
    ]
    r_l1, r_l12, r_l123 = rows[1], rows[2], rows[3]
    pcg_drop_pct = (1.0 - r_l12["total_pcg_iters"] / max(r_l1["total_pcg_iters"], 1)) * 100.0
    total_mv_l1 = r_l1["total_pcg_iters"]
    total_mv_l12 = r_l12["total_pcg_iters"] + r_l12["total_rb_matvecs"]
    primary_gate = r_l12["gate"]
    strict_gate = worst_gate_status([r["gate"] for r in rows])

    raw_comparisons = [
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (30)", c_fem_ref, "L1 hidenn_pcg", c_l1, "0 B 3D K 행렬-프리 PCG 직접 풀이", fmt=".4f"),
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (30)", c_fem_ref, "L1+2 On-the-Fly RB-TO", c_l12, "이전 반복 변위 기저 재활용 + 잔차 게이트 인증", fmt=".4f"),
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (30)", c_fem_ref, "L1+2+3 Warm+RB-TO", c_l123, "v_f Warm-Start 초기해 + 12회 RB-TO 마감", fmt=".4f"),
        make_raw_comparison_row("최종 최대 변위 |u|_max", "mm", "Track FEM (30)", u_max_ref, "L1+2 On-the-Fly RB-TO", u_max_l12, "동일 FEM 검증 기준 변위 일치도", fmt=".5f"),
        make_raw_comparison_row("최종 최대 변위 |u|_max", "mm", "Track FEM (30)", u_max_ref, "L1+2+3 Warm+RB-TO", u_max_l123, "물리 반복 12회 마감 후 변위 정합", fmt=".5f"),
        make_raw_comparison_row("총 PCG 반복수 (L1 vs L1+2)", "iters", "L1 hidenn_pcg", float(r_l1["total_pcg_iters"]), "L1+2 On-the-Fly RB-TO", float(r_l12["total_pcg_iters"]), "Deflated/Recycled PCG(Saad 2000)로 탐색 방향을 K-직교 유지해 반복수 절감", fmt=".0f"),
        make_raw_comparison_row("총 matvec 수 (L1 vs L1+2)", "mv", "L1 hidenn_pcg", float(total_mv_l1), "L1+2 On-the-Fly RB-TO", float(total_mv_l12), "PCG 반복 + Deflation 기저 matvec 합계 실측 비교", fmt=".0f"),
        make_raw_comparison_row("총 PCG 반복수 (L1 vs L1+2+3)", "iters", "L1 hidenn_pcg", float(r_l1["total_pcg_iters"]), "L1+2+3 Warm+RB-TO", float(r_l123["total_pcg_iters"]), "Warm-Start로 외부 반복 30→12 단축 + RB 재활용", fmt=".0f"),
        make_raw_comparison_row("온라인 벽시계 시간 (L1 vs L1+2)", "s", "L1 hidenn_pcg", t_l1_s, "L1+2 On-the-Fly RB-TO", t_l12_s, "PCG 반복 절감에 따른 CPU 실측 시간 단축", fmt=".3f"),
        make_raw_comparison_row("온라인 벽시계 시간 (L1 vs L1+2+3)", "s", "L1 hidenn_pcg", t_l1_s, "L1+2+3 Warm+RB-TO", t_l123_s, "3계층 통합 온라인 TO 시간(사전학습 별도 기록)", fmt=".3f"),
    ]

    # 4-panel dashboard PNG (pasteljet, true physical aspect ratio)
    png_path = output_dir / "h17_to_acceleration_3layer.png"
    fig = plt.figure(figsize=(14.2, 8.0), dpi=130)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25)
    cmap_name = get_default_cmap_name()

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    mappable = render_voxel_blocks_3d(ax1, res_l12.rho_3d >= 0.45, res_l12.rho_3d, mesh.xs, mesh.ys, mesh.zs, vmax=1.0, cmap_name=cmap_name)
    ax1.set_title(f"① L1+2 On-the-Fly RB-TO (24×6×8)\nIoU={r_l12['iou']*100:.1f}%, C오차={r_l12['c_rel_err']*100:.3f}%")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    fig.colorbar(mappable, ax=ax1, shrink=0.72, pad=0.04, label="Density ρ")

    ax2 = fig.add_subplot(gs[0, 1])
    h_l1 = r_l1["pcg_iters_history"]
    h_l12 = r_l12["pcg_iters_history"]
    ax2.plot(np.arange(1, len(h_l1) + 1), h_l1, "o-", color="#64748b", label=f"L1 hidenn_pcg (합 {r_l1['total_pcg_iters']})")
    ax2.plot(np.arange(1, len(h_l12) + 1), h_l12, "s-", color="#0ea5e9", label=f"L1+2 RB-TO (합 {r_l12['total_pcg_iters']}, 즉시통과 {r_l12['rb_fast_accepts']}회)")
    ax2.set_xlabel("TO 반복 단계 (outer/inner)")
    ax2.set_ylabel("PCG 반복 횟수")
    ax2.set_title(f"② 반복별 PCG 수렴 횟수 ({pcg_drop_pct:+.1f}% 절감)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(np.arange(1, len(res_fem.compliance_history) + 1), res_fem.compliance_history, "-", linewidth=2.0, label="Track FEM (30)")
    ax3.plot(np.arange(1, len(res_l1.compliance_history) + 1), res_l1.compliance_history, "--", label="L1 PCG (30)")
    ax3.plot(np.arange(1, len(res_l12.compliance_history) + 1), res_l12.compliance_history, ":", linewidth=2.0, label="L1+2 RB-TO (30)")
    ax3.plot(np.arange(1, len(res_l123.compliance_history) + 1), res_l123.compliance_history, "^-.", markersize=3.5, label="L1+2+3 Warm+RB (12)")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Compliance C (N·mm)")
    ax3.set_title("③ 컴플라이언스 수렴 곡선 비교")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    lbls = ["Track FEM\n(Sparse LU)", "L1\nhidenn_pcg", "L1+2\nRB-TO", "L1+2+3\nWarm+RB"]
    times = [t_fem_s, t_l1_s, t_l12_s, t_l123_s]
    cols = ["#475569", "#64748b", "#0ea5e9", "#10b981"]
    ax4.bar(np.arange(4), times, color=cols)
    ax4.set_xticks(np.arange(4), lbls, fontsize=8.5)
    ax4.set_ylabel("온라인 TO 시간 (s)")
    kr_note = f"Kratos u_L2={kratos_u_l2:.1e}" if kratos_u_l2 is not None else "Kratos N/A"
    ax4.set_title(f"④ 온라인 벽시계 시간 비교 ({kr_note})")
    ax4.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"[H17] 3계층 위상최적화(TO) 고속화 실증 — 24×6×8 외팔보 ({mesh.n_dof:,} DoF, Gate: {primary_gate})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.95, top=0.89, bottom=0.10)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    payload: dict[str, Any] = {
        "bench_id": "H17",
        "title": "3계층 TO 고속화 (On-the-Fly RB-TO Track D+E)",
        "gate_status": strict_gate,
        "primary_gate": primary_gate,
        "grid": f"{nx}×{ny}×{nz}",
        "n_dof": int(mesh.n_dof),
        "t_offline_track_b_s": t_off_s,
        "pcg_iter_reduction_pct": pcg_drop_pct,
        "total_matvecs_l1": total_mv_l1,
        "total_matvecs_l12": total_mv_l12,
        "kratos_u_l2_l12": kratos_u_l2,
        "rows": rows,
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h17_to_acceleration_3layer.json", payload)

    md_rows = [
        [
            r["label"], str(r["n_iter"]), f"{r['c_fem_Nmm']:.3f}", f"{r['c_rel_err']*100:.3f}%",
            f"{r['iou']*100:.1f}%", f"{r['total_pcg_iters']}", f"{r['rb_fast_accepts']}/{r['rb_total_solves']}",
            f"{r['elapsed_s']:.2f}s", "OK" if r["connected_26"] else "WARN", r["gate"],
        ]
        for r in rows
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h17_to_acceleration_3layer.md",
        bench_id="H17",
        title="3계층 위상최적화(TO) 고속화 실증 (On-the-Fly RB-TO)",
        subtitle="N_e차원 SIMP 한계 돌파: Track A (0 B) + Track D+E (On-the-Fly RB 재활용) + Track B (Warm-Start)",
        gate_status=primary_gate,
        summary_lines=[
            f"**핵심 비교 (`24×6×8`, `{mesh.n_dof:,}` DoF, 30회 TO)**: `L1 hidenn_pcg` 총 PCG **`{r_l1['total_pcg_iters']}`회**(`{t_l1_s:.2f}s`) → **`L1+2 On-the-Fly RB-TO`** 총 PCG **`{r_l12['total_pcg_iters']}`회**(`{t_l12_s:.2f}s`, **`{pcg_drop_pct:+.1f}%` 절감**, 잔차 게이트 즉시 통과 `{r_l12['rb_fast_accepts']}/{r_l12['rb_total_solves']}`회)",
            f"**최종 형상/강성 정합 (`L1+2`)**: `IoU = {r_l12['iou']*100:.1f}%`, `C_FEM` 오차 = **`{r_l12['c_rel_err']*100:.3f}%`**, `26-conn = {'OK' if r_l12['connected_26'] else 'WARN'}` (`{primary_gate}`)",
            f"**`L1+2+3 Warm+RB-TO` (온라인 12회)**: `IoU = {r_l123['iou']*100:.1f}%`, `C_FEM` 오차 = **`{r_l123['c_rel_err']*100:.3f}%`**, 총 PCG `{r_l123['total_pcg_iters']}`회, 온라인 `{t_l123_s:.2f}s` (사전학습 오프라인 `{t_off_s:.2f}s` 별도)",
            f"**Kratos `10.4.4` 정적 교차검증 (`L1+2`)**: `u_L2 = {kratos_u_l2:.2e}`" if kratos_u_l2 is not None else "Kratos 10.4.4 미가용",
        ],
        table_headers=["계층 / 방식", "TO 반복", "C_FEM (N·mm)", "C 오차", "IoU", "총 PCG", "RB 즉시통과", "시간", "26-conn", "Gate"],
        table_rows=md_rows,
        figure_rel_paths=[("H17 3계층 TO 고속화 3D 위상(pasteljet) · PCG 반복 절감 · 수렴 비교", png_path.name)],
        notes=[
            "자유 형상 SIMP 위상최적화는 요소별 N_e개 밀도를 개별 설계변수로 두므로, `Track C` 1D 아핀 사전학습 대신 **Layer 1(공간 1D 분리 `0 B`) + Layer 2(On-the-Fly RB-TO `Track D+E`) + Layer 3(`Track B` 외부 변수 Warm-Start)** 3계층 전략이 정석입니다.",
            "총 matvec 비교(`L1` vs `L1+2`): PCG 반복 + RB 투영 matvec을 합산한 실측치도 JSON에 투명하게 기록했습니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h17()
    print(f"[H17] primary={res['primary_gate']} strict={res['gate_status']} pcg_drop={res['pcg_iter_reduction_pct']:.1f}% -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
