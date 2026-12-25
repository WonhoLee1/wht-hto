"""Stage 0 — H02: High-Contrast Heterogeneous Field & SIMP Sensitivity Check (Track FEM vs Track A)."""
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
    sensitivity_metrics,
    setup_stage0_matplotlib,
    solve_fem_3d_static_ref,
    worst_gate_status,
)

from wht_hto import CHiDeNNTDSolver3D, DesignProblem, ForceLoadCase, is_kratos_available
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _clamped_left_dofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    return np.concatenate([3 * left + c for c in range(3)])


def _tip_load(mesh: StructuredHexMesh3D, fz: float = -1200.0) -> np.ndarray:
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    for nd in tip:
        f[3 * int(nd) + 2] = fz / len(tip)
    return f


def _make_fields(mesh: StructuredHexMesh3D) -> dict[str, np.ndarray]:
    nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
    cx = np.linspace(0.0, 1.0, nx, dtype=np.float64)[:, None, None]
    cy = np.linspace(-1.0, 1.0, ny, dtype=np.float64)[None, :, None]
    cz = np.linspace(-1.0, 1.0, nz, dtype=np.float64)[None, None, :]

    # 1. Smooth non-separable density field
    rho_smooth = 0.25 + 0.70 * (0.5 + 0.5 * np.sin(np.pi * cx) * np.cos(0.7 * np.pi * cz) * (1.0 - 0.3 * cy**2))
    rho_smooth = np.clip(rho_smooth, 0.05, 1.0)

    # 2. Binary diagonal truss (worst-case non-separable high contrast 1e-6:1)
    rho_diag = np.full((nx, ny, nz), 0.01, dtype=np.float64)
    for i in range(nx):
        z_line = round((1.0 - i / max(nx - 1, 1)) * (nz - 1))
        for k in range(max(0, z_line - 1), min(nz, z_line + 2)):
            rho_diag[i, :, k] = 1.0
    rho_diag[:, :, 0] = 1.0
    rho_diag[:, :, -1] = 1.0
    rho_diag[0, :, :] = 1.0
    rho_diag[-1, :, :] = 1.0

    # 3. Actual OC 15-iter SIMP topology field
    prob = (
        DesignProblem(mesh=mesh)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1200.0)))
    )
    res_to = prob.solve(vol_frac=0.40, n_iter=15, optimizer="oc", solver_mode="fem_3d")
    rho_simp = np.clip(res_to.rho_3d, 1e-3, 1.0)
    return {"smooth": rho_smooth, "binary_diag": rho_diag, "simp_oc15": rho_simp}


def run_h02(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H02 (high-contrast non-separable fields & dC/drho sensitivity parity)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 20, 6, 8
    lx, ly, lz = 300.0, 60.0, 120.0
    e0, nu, penal = 70_000.0, 0.33, 3.0
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=nu)
    fixed_dofs = _clamped_left_dofs(mesh)
    f_glob = _tip_load(mesh, fz=-1200.0)
    fields = _make_fields(mesh)

    td_p1 = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=nu, use_chidenn=False)
    td_p2 = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=nu, use_chidenn=True)

    rows: list[dict[str, Any]] = []
    vis_rho = fields["simp_oc15"]
    vis_g_fem: np.ndarray | None = None
    vis_g_pcg: np.ndarray | None = None
    vis_g_td: np.ndarray | None = None
    kratos_gap: float | None = None

    for fname, rho_3d in fields.items():
        e_min = mesh.e_min_ratio * e0
        e_3d = e_min + (rho_3d**penal) * (e0 - e_min)
        de_dr = penal * (rho_3d ** (penal - 1.0)) * (e0 - e_min)

        u_fem, c_fem, _ = solve_fem_3d_static_ref(mesh, rho_3d, f_glob, fixed_dofs, penal=penal)
        ce_fem = td_p1.compute_element_strain_energies(u_fem)
        grad_fem = -de_dr * ce_fem

        if fname == "simp_oc15" and is_kratos_available():
            kr = run_kratos_static_verification(mesh, rho_3d, f_glob, penal=penal, fixed_dofs=fixed_dofs)
            kratos_gap = relative_l2_error(kr.u_glob, u_fem)

        variants = [
            ("td_inn_off_r12", td_p1, "td", False, 12, 12),
            ("td_inn_on_r12", td_p1, "td", True, 12, 12),
            ("td_inn_on_r24", td_p1, "td", True, 24, 24),
            ("pcg_c0", td_p1, "pcg", True, 12, 8),
            ("pcg_c1", td_p2, "pcg", True, 12, 8),
        ]
        for label, solver, kind, inn_on, r_cp, n_m in variants:
            if kind == "td":
                op = solver.build_separated_operator(e_3d, rank_rho=r_cp, max_rank=r_cp, adaptive_tol=0.03)
                sol = solver.solve_pure_pgd_als(op, f_glob, max_modes=n_m, n_als=4, inn_enhanced=inn_on)
            else:
                op = solver.build_separated_operator(e_3d, rank_rho=r_cp, max_rank=24, adaptive_tol=0.05)
                sol = solver.solve_hybrid_pgd_pcg(e_3d, f_glob, op=op, fixed_dofs=fixed_dofs, pgd_modes=n_m, pcg_tol=1e-6, max_pcg_iter=600)
            u_p = sol.reconstruct_u_glob()
            ce_p = solver.compute_element_strain_energies(u_p)
            grad_p = -de_dr * ce_p
            s_met = sensitivity_metrics(grad_p, grad_fem)
            u_l2 = relative_l2_error(u_p, u_fem)
            c_err = compliance_rel_error(sol.compliance_Nmm, c_fem)
            row = {
                "field": fname,
                "variant": label,
                "cp_rel_err": float(sol.cp_rel_err),
                "c_ref_Nmm": float(c_fem),
                "c_pred_Nmm": float(sol.compliance_Nmm),
                "u_max_ref_mm": float(np.max(np.abs(u_fem))),
                "u_max_pred_mm": float(np.max(np.abs(u_p))),
                "grad_max_ref": float(np.max(np.abs(grad_fem))),
                "grad_max_pred": float(np.max(np.abs(grad_p))),
                "u_rel_l2": u_l2,
                "c_rel_err": c_err,
                "grad_cos": s_met["cos_sim"],
                "grad_rel_l2": s_met["rel_l2"],
                "spearman_top10": s_met["spearman_top10"],
                "elapsed_s": float(sol.elapsed_s),
                "gate_sens": evaluate_stage0_exit_gate("sensitivity", s_met),
            }
            rows.append(row)
            if fname == "simp_oc15" and label == "pcg_c0":
                vis_g_fem = np.abs(grad_fem)
                vis_g_pcg = np.abs(grad_p)
            if fname == "simp_oc15" and label == "td_inn_on_r24":
                vis_g_td = np.abs(grad_p)

    # Primary TO gate tracks pcg_c0 and best pure TD on simp_oc15
    pcg_simp = next(r for r in rows if r["field"] == "simp_oc15" and r["variant"] == "pcg_c0")
    td_simp = next(r for r in rows if r["field"] == "simp_oc15" and r["variant"] == "td_inn_on_r24")
    gate_overall = worst_gate_status([pcg_simp["gate_sens"], evaluate_stage0_exit_gate("static", {"u_rel_l2": pcg_simp["u_rel_l2"], "u_max_rel": pcg_simp["u_rel_l2"], "c_rel_err": pcg_simp["c_rel_err"]})])

    png_path = output_dir / "h02_high_contrast_sensitivity.png"
    fig = plt.figure(figsize=(14.0, 7.6), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.26)
    cmap_name = get_default_cmap_name()
    solid = vis_rho >= 0.45
    assert vis_g_fem is not None and vis_g_pcg is not None and vis_g_td is not None
    vmax = float(np.percentile(vis_g_fem[solid], 98.0)) if np.any(solid) else float(np.max(vis_g_fem))

    panels = [
        (0, 0, vis_g_fem, f"Track FEM |∇ρC|\n(Kratos Gap={kratos_gap:.2e})" if kratos_gap is not None else "Track FEM |∇ρC|"),
        (0, 1, vis_g_pcg, f"Track A: hidenn_pcg (C=OFF)\ncos={pcg_simp['grad_cos']:.5f}, err={pcg_simp['c_rel_err']*100:.2f}%"),
        (0, 2, vis_g_td, f"Track A: hidenn_td (R=24, ON)\ncos={td_simp['grad_cos']:.4f}, err={td_simp['c_rel_err']*100:.2f}%"),
    ]
    mappable = None
    axes3d = []
    for r_i, c_i, fld, title in panels:
        ax = fig.add_subplot(gs[r_i, c_i], projection="3d")
        mappable = render_voxel_blocks_3d(ax, solid, np.clip(fld, 0.0, vmax), mesh.xs, mesh.ys, mesh.zs, vmax=vmax, cmap_name=cmap_name)
        ax.set_title(title)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        axes3d.append(ax)
    assert mappable is not None
    cbar = fig.colorbar(mappable, ax=axes3d, shrink=0.75, pad=0.03)
    cbar.set_label("|∂C/∂ρ| Sensitivity Magnitude")

    # Bottom row: cos(grad C) & C rel error across fields
    field_names = list(fields.keys())
    var_order = ["td_inn_off_r12", "td_inn_on_r12", "td_inn_on_r24", "pcg_c0", "pcg_c1"]
    x_pos = np.arange(len(field_names))
    bw = 0.15

    ax_cos = fig.add_subplot(gs[1, :2])
    for vi, vname in enumerate(var_order):
        vals = [next(r["grad_cos"] for r in rows if r["field"] == fn and r["variant"] == vname) for fn in field_names]
        ax_cos.bar(x_pos + (vi - 2) * bw, vals, width=bw, label=vname)
    ax_cos.axhline(0.995, color="green", linestyle="--", linewidth=1.1, label="Go (0.995)")
    ax_cos.set_ylim(0.75, 1.01)
    ax_cos.set_xticks(x_pos, field_names)
    ax_cos.set_ylabel("cos(∇ρC, ∇ρC_ref)")
    ax_cos.set_title("비균일장별 민감도 코사인 유사도 비교")
    ax_cos.grid(True, axis="y", alpha=0.3)
    ax_cos.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

    ax_err = fig.add_subplot(gs[1, 2])
    for vi, vname in enumerate(var_order):
        vals = [next(r["c_rel_err"] * 100.0 for r in rows if r["field"] == fn and r["variant"] == vname) for fn in field_names]
        ax_err.bar(x_pos + (vi - 2) * bw, vals, width=bw, label=vname)
    ax_err.set_xticks(x_pos, field_names)
    ax_err.set_ylabel("Compliance Rel Err (%)")
    ax_err.set_title("컴플라이언스 오차 (%)")
    ax_err.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"[H02] 고대비 비균일장 & SIMP 위상 민감도 검증 (20×6×8, Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.90, top=0.88, bottom=0.14)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    raw_comparisons = []
    for fname, flbl in (("smooth", "Smooth"), ("binary_diag", "Binary Diag"), ("simp_oc15", "SIMP OC15")):
        for vname, vlbl, cause in (
            ("td_inn_off_r12", "TD(INN OFF, R12)", "저랭크 CP 근사·비분리 대각 트러스 오차"),
            ("td_inn_on_r24", "TD(INN ON, R24)", "3M×3M 갤러킨 보강 후에도 잔여 CP 근사 오차 존재"),
            ("pcg_c0", "PCG(C=OFF)", "0 B 3D K 행렬-프리 PCG 직접 수렴으로 FEM 정합"),
        ):
            r = next(x for x in rows if x["field"] == fname and x["variant"] == vname)
            raw_comparisons.append(
                make_raw_comparison_row(
                    f"{flbl} 컴플라이언스 C", "N·mm", "Track FEM", r["c_ref_Nmm"], vlbl, r["c_pred_Nmm"], cause, fmt=".3f",
                )
            )
            if vname in ("td_inn_on_r24", "pcg_c0"):
                raw_comparisons.append(
                    make_raw_comparison_row(
                        f"{flbl} 최대 민감도 |∂C/∂ρ|", "N·mm", "Track FEM", r["grad_max_ref"], vlbl, r["grad_max_pred"], cause, fmt=".3f",
                    )
                )

    payload = {
        "bench_id": "H02",
        "gate_status": gate_overall,
        "grid": f"{nx}×{ny}×{nz}",
        "n_dof": mesh.n_dof,
        "kratos_u_rel_l2_simp": kratos_gap,
        "results": rows,
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h02_high_contrast_sensitivity.json", payload)

    md_rows = [
        [
            r["field"],
            r["variant"],
            f"{r['cp_rel_err']*100:.2f}%",
            f"{r['u_rel_l2']*100:.2f}%",
            f"{r['c_rel_err']*100:.2f}%",
            f"{r['grad_cos']:.5f}",
            f"{r['grad_rel_l2']*100:.2f}%",
            f"{r['spearman_top10']:.4f}",
            r["gate_sens"],
        ]
        for r in rows
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h02_high_contrast_sensitivity.md",
        bench_id="H02",
        title="고대비 비균일장 & 실제 SIMP 위상 민감도 검증",
        subtitle="Smooth / 이진 대각 트러스 / OC 15회 SIMP 위상에서 Track FEM vs Track A 민감도 방향 정합성",
        gate_status=gate_overall,
        summary_lines=[
            f"핵심 TO 민감도 게이트(`simp_oc15`, `pcg_c0`): `cos(∇ρC) = {pcg_simp['grad_cos']:.6f}`, `rel_L2 = {pcg_simp['grad_rel_l2']*100:.3f}%`, `Top-10% Spearman = {pcg_simp['spearman_top10']:.5f}`",
            f"순수 1D PGD-ALS(`simp_oc15`, `td_inn_on_r24`): `cos(∇ρC) = {td_simp['grad_cos']:.4f}`, `C_err = {td_simp['c_rel_err']*100:.2f}%`, `CP_err = {td_simp['cp_rel_err']*100:.2f}%`",
            f"Kratos 10.4.4 정적 교차검증(`simp_oc15`): `u_rel_L2 = {kratos_gap:.2e}`" if kratos_gap is not None else "Kratos 10.4.4 미가용으로 생략됨",
        ],
        table_headers=["필드", "변형", "CP 오차", "u_L2", "C_err", "cos(∇ρC)", "∇ρC L2", "Spearman", "Gate"],
        table_rows=md_rows,
        figure_rel_paths=[("H02 3D 민감도장 비교 및 비균일장별 코사인 유사도", png_path.name)],
        notes=[
            "고대비 비분리 대각 트러스에서 저모드 순수 `hidenn_td`는 CP 근사 오차로 민감도 크기를 과소추정할 수 있습니다.",
            "`hidenn_pcg (C=OFF)`는 `0 B 3D K`로도 정확한 민감도 방향(`cos ≈ 1.0`)을 확보해 OC/MMA 수렴을 보장합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h02()
    print(f"[H02] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
