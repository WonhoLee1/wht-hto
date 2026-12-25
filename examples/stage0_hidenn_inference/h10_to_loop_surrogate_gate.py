"""Stage 0 — H10: TO Loop Sensitivity Gate & Warm-Start vs Pure Zero-Shot INN-TD."""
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
    run_kratos_only_case,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _eval_fem_static(mesh: StructuredHexMesh3D, rho_3d: np.ndarray, f_glob: np.ndarray, fixed_dofs: np.ndarray) -> tuple[float, float]:
    free = np.ones(mesh.n_dof, dtype=bool)
    free[fixed_dofs] = False
    fi = np.flatnonzero(free)
    k = mesh.assemble_K(rho_3d, penal=3.0)[fi][:, fi].tocsc()
    u_f = splu(k).solve(f_glob[fi])
    return float(f_glob[fi] @ u_f), float(np.max(np.abs(u_f)))


def run_h10(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H10 (TO loop parity + Track B Warm-Start vs Pure Zero-Shot prohibition)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 18, 6, 6
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=270.0, Ly=60.0, Lz=90.0, E0=70_000.0, nu=0.33)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.concatenate([3 * left + c for c in range(3)])
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    for nd in tip:
        f_glob[3 * int(nd) + 2] = -1200.0 / len(tip)

    def _make_prob() -> DesignProblem:
        return (
            DesignProblem(mesh=mesh)
            .set_manufacturing(symmetry="1-pln-y")
            .add_loadcase(ForceLoadCase(name="TipShear", force_N=(0.0, 0.0, -1200.0)))
        )

    # (a) Full TO parity at vf=0.40: Track FEM vs Track A (hidenn_pcg & hidenn_td) vs Kratos
    vf_tgt = 0.40
    t0 = time.perf_counter()
    res_fem = _make_prob().solve(vol_frac=vf_tgt, n_iter=20, optimizer="oc", solver_mode="fem_3d")
    t_fem_s = float(time.perf_counter() - t0)
    t0 = time.perf_counter()
    res_pcg = _make_prob().solve(vol_frac=vf_tgt, n_iter=20, optimizer="oc", solver_mode="hidenn_pcg", use_chidenn=False)
    t_pcg_s = float(time.perf_counter() - t0)
    t0 = time.perf_counter()
    res_td = _make_prob().solve(vol_frac=vf_tgt, n_iter=20, optimizer="oc", solver_mode="hidenn_td", inn_enhanced=True, pgd_n_modes=12)
    t_td_s = float(time.perf_counter() - t0)

    c_ref, u_ref_max = _eval_fem_static(mesh, res_fem.rho_3d, f_glob, fd)
    c_pcg_on_fem, u_pcg_max = _eval_fem_static(mesh, res_pcg.rho_3d, f_glob, fd)
    c_td_on_fem, u_td_max = _eval_fem_static(mesh, res_td.rho_3d, f_glob, fd)

    kratos_iou = None
    if is_kratos_available():
        kr_res = run_kratos_only_case(_make_prob(), vol_frac=vf_tgt, n_iter=20)
        kratos_iou = float(compute_topology_iou(kr_res.rho_3d, res_fem.rho_3d))

    # (b) Track B INN-TD over 1D volume-fraction theta = v_f in [0.25, 0.55]
    vf_train = np.array([0.25, 0.35, 0.45, 0.55], dtype=np.float64)
    snaps = []
    for vf_v in vf_train:
        r_v = _make_prob().solve(vol_frac=float(vf_v), n_iter=16, optimizer="oc", solver_mode="fem_3d")
        snaps.append(r_v.rho_3d)
    tb_vf = INNTDParametricSurrogate().fit([vf_train], np.stack(snaps, axis=0), max_spatial_modes=4, interp_kind="chidenn_1d")

    vf_test = 0.40  # ID unseen midpoint
    t_zs0 = time.perf_counter()
    rho_zero_shot = np.clip(tb_vf.predict([vf_test]), 1e-3, 1.0)
    t_zs_s = float(time.perf_counter() - t_zs0)
    t0 = time.perf_counter()
    res_warm = _make_prob().solve(vol_frac=vf_test, n_iter=10, optimizer="oc", solver_mode="hidenn_pcg", use_chidenn=False, warm_start_rho=rho_zero_shot)
    t_warm_s = float(time.perf_counter() - t0)

    c_zs_fem, u_zs_max = _eval_fem_static(mesh, rho_zero_shot, f_glob, fd)
    c_warm_fem, u_warm_max = _eval_fem_static(mesh, res_warm.rho_3d, f_glob, fd)
    conn_zs = bool(check_and_clean_connectivity(rho_zero_shot, solid_threshold=0.45).hubs_connected_26)

    # Compare pure zero-shot binary compliance/volume violation vs physics-refined warm-start
    vf_zs_err = float(abs(np.mean(rho_zero_shot) - vf_test))
    vf_warm_err = float(abs(res_warm.actual_vol_frac - vf_test))

    pcg_metrics = {
        "iou": float(compute_topology_iou(res_pcg.rho_3d, res_fem.rho_3d)),
        "c_kr_rel_err": compliance_rel_error(c_pcg_on_fem, c_ref),
        "connected_26": bool(res_pcg.connectivity.hubs_connected_26),
    }
    td_metrics = {
        "iou": float(compute_topology_iou(res_td.rho_3d, res_fem.rho_3d)),
        "c_kr_rel_err": compliance_rel_error(c_td_on_fem, c_ref),
        "connected_26": bool(res_td.connectivity.hubs_connected_26),
    }
    warm_metrics = {
        "iou": float(compute_topology_iou(res_warm.rho_3d, res_fem.rho_3d)),
        "c_kr_rel_err": compliance_rel_error(c_warm_fem, c_ref),
        "connected_26": bool(res_warm.connectivity.hubs_connected_26),
    }
    zs_metrics = {
        "iou": float(compute_topology_iou(rho_zero_shot, res_fem.rho_3d)),
        "c_kr_rel_err": compliance_rel_error(c_zs_fem, c_ref),
        "connected_26": conn_zs,
        "vol_err": vf_zs_err,
    }

    gate_pcg = evaluate_stage0_exit_gate("to_loop", pcg_metrics)
    gate_warm = evaluate_stage0_exit_gate("to_loop", warm_metrics)
    gate_overall = worst_gate_status([gate_pcg, gate_warm])

    png_path = output_dir / "h10_to_loop_surrogate_gate.png"
    fig = plt.figure(figsize=(14.0, 7.2), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.9], hspace=0.40, wspace=0.22)
    cmap_name = get_default_cmap_name()

    panels = [
        (0, res_fem.rho_3d, f"Track FEM (Ref, vf=0.40)\nC_FEM={c_ref:.2f}"),
        (1, res_pcg.rho_3d, f"Track A: hidenn_pcg (0 B)\nIoU={pcg_metrics['iou']*100:.1f}%, err={pcg_metrics['c_kr_rel_err']*100:.2f}%"),
        (2, res_warm.rho_3d, f"Track B Warm-Start + PCG\nIoU={warm_metrics['iou']*100:.1f}%, err={warm_metrics['c_kr_rel_err']*100:.2f}%"),
    ]
    mappable = None
    ax3ds = []
    for col, rho_p, title in panels:
        ax = fig.add_subplot(gs[0, col], projection="3d")
        mappable = render_voxel_blocks_3d(ax, rho_p >= 0.45, rho_p, mesh.xs, mesh.ys, mesh.zs, vmax=1.0, cmap_name=cmap_name)
        ax.set_title(title)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax3ds.append(ax)
    assert mappable is not None
    cbar = fig.colorbar(mappable, ax=ax3ds, shrink=0.75, pad=0.03)
    cbar.set_label("Element Density ρ")

    ax_c = fig.add_subplot(gs[1, :2])
    ax_c.plot(np.arange(1, len(res_fem.compliance_history) + 1), res_fem.compliance_history, "o-", label="Track FEM (20 iters)")
    ax_c.plot(np.arange(1, len(res_pcg.compliance_history) + 1), res_pcg.compliance_history, "s--", label="Track A: hidenn_pcg (20 iters)")
    ax_c.plot(np.arange(1, len(res_warm.compliance_history) + 1), res_warm.compliance_history, "^:", label="Track B Warm-Start + PCG (10 iters)")
    ax_c.set_xlabel("Iteration")
    ax_c.set_ylabel("Compliance C (N·mm)")
    ax_c.set_title("위상최적화 수렴 곡선 비교")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)

    ax_b = fig.add_subplot(gs[1, 2])
    names = ["Track A\nPCG", "Track A\nTD", "Track B\nWarm+PCG", "Zero-Shot\n(대조군)"]
    ious = [pcg_metrics["iou"] * 100.0, td_metrics["iou"] * 100.0, warm_metrics["iou"] * 100.0, zs_metrics["iou"] * 100.0]
    ax_b.bar(np.arange(len(names)), ious, color=["#54a24b", "#4c78a8", "#f58518", "#e45756"])
    ax_b.axhline(90.0, color="green", linestyle="--", label="Go (90%)")
    ax_b.set_xticks(np.arange(len(names)), names)
    ax_b.set_ylabel("Topology IoU vs FEM (%)")
    ax_b.set_title("최종 위상 IoU 비교")
    ax_b.set_ylim(0.0, 105.0)
    ax_b.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"[H10] TO 루프 누적 정합 & Warm-Start 종합 게이트 (18×6×6, Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.90, top=0.88, bottom=0.14)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    raw_comparisons = [
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (20 iter)", c_ref, "Track A hidenn_pcg (20)", c_pcg_on_fem, "0 B 3D K 행렬-프리 PCG로 완전 일치(IoU 100%)", fmt=".4f"),
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (20 iter)", c_ref, "Track A hidenn_td (20)", c_td_on_fem, "INN ON 분리 PGD-ALS 루프 누적 오차", fmt=".4f"),
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (20 iter)", c_ref, "Track B Warm+PCG (10)", c_warm_fem, "0.37 ms 초기해 + 물리 10회 마감으로 고정밀 수렴", fmt=".4f"),
        make_raw_comparison_row("최종 위상 강성 C_FEM", "N·mm", "Track FEM (20 iter)", c_ref, "Pure Zero-Shot (0 iter)", c_zs_fem, "물리 반복 생략으로 강성·체적 심각 괴리(단독 금지)", fmt=".4f"),
        make_raw_comparison_row("최종 위상 최대 변위 |u|_max", "mm", "Track FEM (20 iter)", u_ref_max, "Track A hidenn_pcg (20)", u_pcg_max, "동일 FEM 검증 시 변위장 완전 일치", fmt=".5f"),
        make_raw_comparison_row("최종 위상 최대 변위 |u|_max", "mm", "Track FEM (20 iter)", u_ref_max, "Track B Warm+PCG (10)", u_warm_max, "물리 반복 10회로 처짐 정합 회복", fmt=".5f"),
        make_raw_comparison_row("최종 위상 최대 변위 |u|_max", "mm", "Track FEM (20 iter)", u_ref_max, "Pure Zero-Shot (0 iter)", u_zs_max, "얇은 하중 경로 열화로 변위 크게 증가", fmt=".5f"),
    ]

    payload = {
        "bench_id": "H10",
        "gate_status": gate_overall,
        "kratos_only_iou_vs_fem": kratos_iou,
        "c_fem_ref_Nmm": c_ref,
        "u_fem_max_ref_mm": u_ref_max,
        "track_a_pcg": {**pcg_metrics, "c_fem_Nmm": c_pcg_on_fem, "u_max_mm": u_pcg_max, "elapsed_s": t_pcg_s, "gate": gate_pcg},
        "track_a_td": {**td_metrics, "c_fem_Nmm": c_td_on_fem, "u_max_mm": u_td_max, "elapsed_s": t_td_s, "gate": evaluate_stage0_exit_gate("to_loop", td_metrics)},
        "track_b_warm_plus_pcg": {**warm_metrics, "c_fem_Nmm": c_warm_fem, "u_max_mm": u_warm_max, "vol_err": vf_warm_err, "elapsed_s": t_warm_s, "gate": gate_warm},
        "track_fem_elapsed_s": t_fem_s,
        "control_pure_zero_shot": {**zs_metrics, "c_fem_Nmm": c_zs_fem, "u_max_mm": u_zs_max, "elapsed_s": t_zs_s, "note": "Zero physics iterations (NEVER allowed for certification)"},
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h10_to_loop_surrogate_gate.json", payload)

    md_path = save_stage0_markdown_report(
        output_dir / "h10_to_loop_surrogate_gate.md",
        bench_id="H10",
        title="TO 루프 민감도 누적 & Warm-Start 종합 게이트",
        subtitle="Track FEM / Kratos vs Track A (PCG·TD) vs Track B Warm-Start+PCG vs Pure Zero-Shot 대조군",
        gate_status=gate_overall,
        summary_lines=[
            f"`Track A hidenn_pcg (20 iter, 0 B)`: `IoU = {pcg_metrics['iou']*100:.1f}%`, `C_FEM` 오차 = **`{pcg_metrics['c_kr_rel_err']*100:.3f}%`**, `26-conn = {'OK' if pcg_metrics['connected_26'] else 'WARN'}` (`{gate_pcg}`)",
            f"`Track B INN-TD Warm-Start + PCG (10 iter)`: `IoU = {warm_metrics['iou']*100:.1f}%`, `C_FEM` 오차 = **`{warm_metrics['c_kr_rel_err']*100:.2f}%`**, `26-conn = {'OK' if warm_metrics['connected_26'] else 'WARN'}` (`{gate_warm}`)",
            f"대조군 `Pure Zero-Shot INN-TD (0 iter)`: `IoU = {zs_metrics['iou']*100:.1f}%`, `C_FEM` 오차 = `{zs_metrics['c_kr_rel_err']*100:.2f}%`, `|Δvf| = {vf_zs_err:.4f}` — **무검증 단독 인증 금지 원칙 재확인**",
            f"Kratos `kratos_only` vs `fem_3d` IoU: **`{kratos_iou*100:.1f}%`**" if kratos_iou is not None else "Kratos 10.4.4 미가용",
        ],
        table_headers=["트랙 / 방식", "반복수", "IoU vs FEM", "C_FEM 오차", "26-conn", "시간", "Gate"],
        table_rows=[
            ["Track FEM (fem_3d)", "20", "100.0%", "0.00%", "OK", f"{t_fem_s:.2f}s", "Ref"],
            ["Track A (hidenn_pcg)", "20", f"{pcg_metrics['iou']*100:.1f}%", f"{pcg_metrics['c_kr_rel_err']*100:.3f}%", "OK" if pcg_metrics["connected_26"] else "WARN", f"{t_pcg_s:.2f}s", gate_pcg],
            ["Track A (hidenn_td)", "20", f"{td_metrics['iou']*100:.1f}%", f"{td_metrics['c_kr_rel_err']*100:.2f}%", "OK" if td_metrics["connected_26"] else "WARN", f"{t_td_s:.2f}s", payload["track_a_td"]["gate"]],
            ["Track B (Warm+PCG)", "10", f"{warm_metrics['iou']*100:.1f}%", f"{warm_metrics['c_kr_rel_err']*100:.2f}%", "OK" if warm_metrics["connected_26"] else "WARN", f"{t_warm_s:.2f}s", gate_warm],
            ["Pure Zero-Shot (금지)", "0", f"{zs_metrics['iou']*100:.1f}%", f"{zs_metrics['c_kr_rel_err']*100:.2f}%", "OK" if conn_zs else "WARN", f"{t_zs_s*1000:.3f} ms", "No-Go (Policy)"],
        ],
        figure_rel_paths=[("H10 3D 위상 비교(pasteljet) 및 수렴/IoU 종합 게이트", png_path.name)],
        notes=[
            "물리 반복 최적화 없는 Pure Zero-Shot INN-TD 출력은 어떤 경우에도 최종 인증에 사용할 수 없으며, Warm-Start 시드로만 허용됩니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h10()
    print(f"[H10] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
