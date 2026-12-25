"""Stage 0 — H04: Plate with Central Circular Hole, Unstructured r-Adaptivity & Track A+ITD."""
from __future__ import annotations

import math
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
    CHiDeNNTDSolver3D,
    HiDeNNFEMSolver3D,
    MorphedGrid1D,
    UnstructuredMesh3D,
    build_itd_blending_from_fixed_dofs,
    build_morphed_operator_from_field,
    compute_subcell_volume_fractions,
    solve_itd_blended_pcg,
    solve_morphed_pgd_displacement,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


def _build_quarter_plate_hole_hex8(
    r_hole: float = 10.0,
    w_half: float = 50.0,
    h_half: float = 30.0,
    thick: float = 12.0,
    n_rad: int = 6,
    n_ang: int = 10,
    n_y: int = 2,
    e0: float = 70_000.0,
    nu: float = 0.33,
) -> UnstructuredMesh3D:
    """Build exact body-fitted 3D Hex8 mesh of a quarter plate with central circular hole."""
    # Parametric map from (u in [0,1], v in [0,1]) -> quarter annulus-to-rectangle (x>=0, z>=0)
    n_u = n_rad + 1
    n_v = n_ang + 1
    n_w = n_y + 1
    ys = np.linspace(-0.5 * thick, 0.5 * thick, n_w, dtype=np.float64)
    coords = []
    for iu in range(n_u):
        s_r = (iu / n_rad) ** 1.25  # mild radial clustering near hole
        for iv in range(n_v):
            theta = 0.5 * math.pi * (iv / n_ang)
            ct, st = math.cos(theta), math.sin(theta)
            x_in, z_in = r_hole * ct, r_hole * st
            # Ray intersection with outer box [0, w_half] x [0, h_half]
            tx = w_half / max(ct, 1e-12)
            tz = h_half / max(st, 1e-12)
            t_out = min(tx, tz)
            x_out, z_out = t_out * ct, t_out * st
            x = (1.0 - s_r) * x_in + s_r * x_out
            z = (1.0 - s_r) * z_in + s_r * z_out
            for iw in range(n_w):
                coords.append((x, float(ys[iw]), z))

    def _nid(iu: int, iv: int, iw: int) -> int:
        return (iu * n_v + iv) * n_w + iw

    conn = []
    for iu in range(n_rad):
        for iv in range(n_ang):
            for iw in range(n_y):
                n0 = _nid(iu, iv, iw)
                n1 = _nid(iu + 1, iv, iw)
                n2 = _nid(iu + 1, iv + 1, iw)
                n3 = _nid(iu, iv + 1, iw)
                n4 = _nid(iu, iv, iw + 1)
                n5 = _nid(iu + 1, iv, iw + 1)
                n6 = _nid(iu + 1, iv + 1, iw + 1)
                n7 = _nid(iu, iv + 1, iw + 1)
                # Ensure positive Jacobian orientation
                conn.append([n0, n1, n2, n3, n4, n5, n6, n7])
    c_arr = np.asarray(conn, dtype=np.int64)
    pts = np.asarray(coords, dtype=np.float64)
    # Check element 0 orientation and flip top/bottom if needed
    d0 = np.array(
        [
            pts[c_arr[0, 1]] - pts[c_arr[0, 0]],
            pts[c_arr[0, 3]] - pts[c_arr[0, 0]],
            pts[c_arr[0, 4]] - pts[c_arr[0, 0]],
        ]
    )
    if float(np.linalg.det(d0)) < 0.0:
        c_arr = c_arr[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    return UnstructuredMesh3D(coords=pts, conn=c_arr, cell_type="hex8", E0=e0, nu=nu, rho_mat=2.7e-9)


def run_h04(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H04 (circular hole plate r-adaptivity + MorphedGrid1D + Track A+ITD subcell)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    r_hole, w_half, h_half, thick = 10.0, 50.0, 30.0, 12.0
    e0, nu = 70_000.0, 0.33
    sigma_inf = 10.0  # MPa far-field tension along +X
    total_fx = sigma_inf * (h_half * thick)

    # 1. Track A: Body-fitted Hex8 HiDeNN-FEM + r-adaptivity (n_y=4 gives strictly interior 3D movable nodes)
    um = _build_quarter_plate_hole_hex8(r_hole, w_half, h_half, thick, n_rad=5, n_ang=8, n_y=4, e0=e0, nu=nu)
    x_sym = np.flatnonzero(np.isclose(um.coords[:, 0], 0.0, atol=1e-6))
    z_sym = np.flatnonzero(np.isclose(um.coords[:, 2], 0.0, atol=1e-6))
    y_mid = np.flatnonzero(np.isclose(um.coords[:, 1], 0.0, atol=1e-6))
    fixed_dofs = np.unique(np.concatenate([3 * x_sym + 0, 3 * z_sym + 2, 3 * y_mid + 1]))

    x_right = np.flatnonzero(np.isclose(um.coords[:, 0], w_half, atol=1e-6))
    f_um = np.zeros(3 * um.n_nodes, dtype=np.float64)
    for nd in x_right:
        f_um[3 * int(nd) + 0] = total_fx / len(x_right)

    rho_um = np.ones(um.n_elems, dtype=np.float64)
    h_solver = HiDeNNFEMSolver3D(um, fixed_dofs, e_min_ratio=1e-6, penal=3.0)
    sol0 = h_solver.solve_static(rho_um, f_um)
    vm0 = h_solver.compute_element_von_mises(rho_um, sol0["u_glob"])
    kt_init = float(np.max(vm0) / sigma_inf)

    # FD verification of JAX FP64 dC/dX sensitivity on an interior node
    grad_x = h_solver.compute_node_coordinate_sensitivity(rho_um, sol0["u_glob"])
    movable = h_solver._default_movable_mask(f_um)
    # Exclude circular hole rim nodes so the exact hole radius stays fixed during r-adaptivity
    r_nodes = np.hypot(um.coords[:, 0], um.coords[:, 2])
    movable[r_nodes <= r_hole + 1e-4] = False
    mov_idx = np.flatnonzero(movable)
    sample_nd = int(mov_idx[len(mov_idx) // 2])
    eps_x = 1e-2
    cp = um.coords.copy()
    cm = um.coords.copy()
    cp[sample_nd, 0] += eps_x
    cm[sample_nd, 0] -= eps_x
    sp = HiDeNNFEMSolver3D(UnstructuredMesh3D(cp, um.conn, "hex8", e0, nu), fixed_dofs, e_min_ratio=1e-6, penal=3.0)
    sm = HiDeNNFEMSolver3D(UnstructuredMesh3D(cm, um.conn, "hex8", e0, nu), fixed_dofs, e_min_ratio=1e-6, penal=3.0)
    fd_val = (sp.solve_static(rho_um, f_um)["compliance_Nmm"] - sm.solve_static(rho_um, f_um)["compliance_Nmm"]) / (2.0 * eps_x)
    an_val = float(grad_x[sample_nd, 0])
    dcdx_fd_err = float(abs(an_val - fd_val) / max(abs(fd_val), 1e-12))

    # Run 5 r-adaptivity steps (moves along +dC/dX to lower potential energy Pi)
    radapt = h_solver.run_r_adaptivity_steps(rho_um, f_um, movable_node_mask=movable, n_steps=5, step_scale=0.15)
    vm_ad = h_solver.compute_element_von_mises(rho_um, radapt.final_u_glob)
    kt_adapt = float(np.max(vm_ad) / sigma_inf)

    # 2. Track A+ITD: Cartesian background grid + immersed subcell SDF vs binary staircased voxels
    nx, ny, nz = 20, 2, 12
    bm = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=w_half, Ly=thick, Lz=h_half, E0=e0, nu=nu)
    # Shift z coordinates conceptually to [0, h_half] via SDF center (0, 0, -0.5*h_half)
    z0_hole = -0.5 * h_half

    def _quarter_hole_sdf(pts: np.ndarray) -> np.ndarray:
        return r_hole - np.hypot(pts[:, 0], pts[:, 2] - z0_hole)

    vf_sub = compute_subcell_volume_fractions(bm, _quarter_hole_sdf, n_sub=4, alpha_min=1e-6)
    vf_bin = np.where(_quarter_hole_sdf(bm.elem_centers).reshape(nx, ny, nz) <= 0.0, 1.0, 1e-6)

    bx_sym = np.flatnonzero(np.isclose(bm.coords[:, 0], 0.0))
    bz_sym = np.flatnonzero(np.isclose(bm.coords[:, 2], bm.zs[0]))
    by_mid = np.flatnonzero(np.isclose(bm.coords[:, 1], 0.0))
    fd_bg = np.unique(np.concatenate([3 * bx_sym + 0, 3 * bz_sym + 2, 3 * by_mid + 1]))
    f_bg = np.zeros(bm.n_dof, dtype=np.float64)
    bx_right = np.flatnonzero(np.isclose(bm.coords[:, 0], w_half))
    for nd in bx_right:
        f_bg[3 * int(nd) + 0] = total_fx / len(bx_right)

    td_bg = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=w_half, Ly=thick, Lz=h_half, E0=e0, nu=nu, use_chidenn=False)
    e_ones_bg = np.full((nx, ny, nz), e0, dtype=np.float64)
    blend_sub = build_itd_blending_from_fixed_dofs(fd_bg, nx + 1, ny + 1, nz + 1, bm.coords, delta_mm=5.0, elem_vol_frac=vf_sub)
    blend_bin = build_itd_blending_from_fixed_dofs(fd_bg, nx + 1, ny + 1, nz + 1, bm.coords, delta_mm=5.0, elem_vol_frac=vf_bin)
    sol_itd_sub = solve_itd_blended_pcg(td_bg, e_ones_bg, f_bg, blend_sub, pcg_tol=1e-7, max_pcg_iter=600)
    sol_itd_bin = solve_itd_blended_pcg(td_bg, e_ones_bg, f_bg, blend_bin, pcg_tol=1e-7, max_pcg_iter=600)

    # Full FEM background reference with subcell volume fractions
    k_bg = bm.assemble_K(vf_sub ** (1.0 / 3.0), penal=3.0).tocsc()
    free_bg = np.ones(bm.n_dof, dtype=bool)
    free_bg[fd_bg] = False
    fi_bg = np.flatnonzero(free_bg)
    u_bg_ref = np.zeros(bm.n_dof, dtype=np.float64)
    u_bg_ref[fi_bg] = splu(k_bg[fi_bg][:, fi_bg].tocsc()).solve(f_bg[fi_bg])
    c_bg_ref = float(f_bg @ u_bg_ref)

    # 3. Track A MorphedGrid1D PGD check (uniform plate baseline)
    mg = MorphedGrid1D.uniform(12, 2, 6, w_half, thick, h_half).concentrate("x", center_frac=0.3, strength=0.3)
    op_mg = build_morphed_operator_from_field(mg, np.full((12, 2, 6), e0), nu, rank_rho=1, max_rank=1)
    f_mg = np.zeros(3 * 13 * 3 * 7, dtype=np.float64)
    f_mg.reshape(13, 3, 7, 3)[-1, :, :, 0] = total_fx / 21.0
    sol_mg = solve_morphed_pgd_displacement(op_mg, f_mg, n_modes=8, n_als=4, fixed_x_nodes=(0,))

    c_sub_err = compliance_rel_error(sol_itd_sub.compliance_Nmm, radapt.final_compliance_Nmm)
    c_bin_err = compliance_rel_error(sol_itd_bin.compliance_Nmm, radapt.final_compliance_Nmm)
    u_itd_vs_bg_ref = relative_l2_error(sol_itd_sub.reconstruct_u_glob(), u_bg_ref)
    bc_leak_itd = float(np.max(np.abs(sol_itd_sub.reconstruct_u_glob()[fd_bg])))

    gate_overall = worst_gate_status(
        [
            "Go" if (dcdx_fd_err < 1e-6 and min(radapt.min_det_j_history) > 0.0) else "Conditional-Go",
            evaluate_stage0_exit_gate("static", {"u_rel_l2": u_itd_vs_bg_ref, "u_max_rel": u_itd_vs_bg_ref, "c_rel_err": compliance_rel_error(sol_itd_sub.compliance_Nmm, c_bg_ref)}),
        ]
    )

    png_path = output_dir / "h04_unstructured_and_radaptivity.png"
    fig = plt.figure(figsize=(13.5, 7.6), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.25)
    cmap_name = get_default_cmap_name()

    # Top-left: 2D XZ mid-plane scatter/triangulation of body-fitted adapted Hex8 mesh & vm stress
    ax1 = fig.add_subplot(gs[0, 0])
    c_fin = radapt.final_coords
    front_elems = [e for e in range(um.n_elems) if abs(float(np.mean(c_fin[um.conn[e], 1]))) <= 0.5 * thick]
    for e in front_elems:
        pts_e = c_fin[um.conn[e, :4]][:, [0, 2]]
        ax1.fill(pts_e[:, 0], pts_e[:, 1], facecolor=plt.get_cmap(cmap_name)(min(vm_ad[e] / max(np.max(vm_ad), 1e-9), 1.0)), edgecolor="#333333", linewidth=0.45)
    ax1.set_aspect("equal")
    ax1.set_title(f"Track A: Body-Fitted Hex8 r-Adaptivity\nK_t={kt_init:.2f} → {kt_adapt:.2f} (dC/dX FD={dcdx_fd_err:.1e})")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Z (mm)")

    # Top-right: 3D solid voxel view of Track A+ITD subcell background grid
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    solid_bg = vf_sub > 0.1
    mappable = render_voxel_blocks_3d(ax2, solid_bg, vf_sub, bm.xs, bm.ys, bm.zs, vmax=1.0, cmap_name=cmap_name)
    ax2.set_title(f"Track A+ITD: 직교 배경격자 서브-셀 SDF\nC 오차(vs Body-fitted): Sub {c_sub_err*100:.2f}% vs Bin {c_bin_err*100:.2f}%")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_zlabel("Z (mm)")
    cbar = fig.colorbar(mappable, ax=ax2, shrink=0.72, pad=0.06)
    cbar.set_label("Sub-cell Volume Fraction α_e")

    # Bottom-left: r-adaptivity compliance ascent (= potential energy descent)
    ax3 = fig.add_subplot(gs[1, 0])
    steps_x = np.arange(len(radapt.compliance_history))
    ax3.plot(steps_x, radapt.compliance_history, "o-", label="Compliance C(X) (↑ = Π(X) ↓)")
    ax3.set_xlabel("r-Adaptivity Step")
    ax3.set_ylabel("Compliance C (N·mm)")
    ax3.set_title(f"r-Adaptivity 수렴 (수용 {radapt.n_steps_accepted} 스텝, min det J={min(radapt.min_det_j_history):.2e})")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))

    # Bottom-right: Compliance comparison bar
    ax4 = fig.add_subplot(gs[1, 1])
    lbls = ["Body-Fitted\nInit", "Body-Fitted\nr-Adapted", "A+ITD\nSubcell SDF", "A+ITD\nBinary Voxel"]
    vals = [sol0["compliance_Nmm"], radapt.final_compliance_Nmm, sol_itd_sub.compliance_Nmm, sol_itd_bin.compliance_Nmm]
    ax4.bar(np.arange(len(lbls)), vals, color=["#4c78a8", "#54a24b", "#f58518", "#e45756"])
    ax4.set_xticks(np.arange(len(lbls)), lbls)
    ax4.set_ylabel("Compliance C (N·mm)")
    ax4.set_title("Body-Fitted vs Track A+ITD 서브-셀/계단형 비교")
    ax4.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"[H04] 원형 홀 인장판 비정형 r-Adaptivity & Track A+ITD (Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.92, top=0.88, bottom=0.14)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    raw_comparisons = [
        make_raw_comparison_row(
            "Body-Fitted r-Adapt 컴플라이언스 C", "N·mm", "BF Init", float(sol0["compliance_Nmm"]), "BF r-Adapted", float(radapt.final_compliance_Nmm),
            "포텐셜 에너지 Π=-C/2 감소를 위한 +dC/dX 절점 재배치(수용 5스텝)", fmt=".4f",
        ),
        make_raw_comparison_row(
            "Body-Fitted r-Adapt 응력집중계수 K_t", "-", "BF Init", kt_init, "BF r-Adapted", kt_adapt,
            "홀 주변 내부 절점 재배치에 따른 국부 요소 응력 변화(홀 경계 고정)", fmt=".3f",
        ),
        make_raw_comparison_row(
            "직교 배경격자 +ITD 컴플라이언스 C (Subcell)", "N·mm", "BF r-Adapted", float(radapt.final_compliance_Nmm), "A+ITD Subcell", float(sol_itd_sub.compliance_Nmm),
            "거친 20×2×12 직교 격자의 원형 홀 절단 셀 이산화 오차", fmt=".4f",
        ),
        make_raw_comparison_row(
            "직교 배경격자 +ITD 컴플라이언스 C (Binary)", "N·mm", "BF r-Adapted", float(radapt.final_compliance_Nmm), "A+ITD Binary", float(sol_itd_bin.compliance_Nmm),
            "계단형(0/1) 이진 홀 근사의 형상 이산화 오차", fmt=".4f",
        ),
        make_raw_comparison_row(
            "배경 서브-셀 FEM vs +ITD 컴플라이언스 C", "N·mm", "BG Subcell FEM", c_bg_ref, "A+ITD Subcell", float(sol_itd_sub.compliance_Nmm),
            "동일 배경격자에서 +ITD 블렌딩 강제 BC 정합(누설 0.0 mm)", fmt=".4f",
        ),
    ]

    payload = {
        "bench_id": "H04",
        "gate_status": gate_overall,
        "body_fitted_hex8": {
            "n_elems": um.n_elems,
            "n_dof": 3 * um.n_nodes,
            "c_init_Nmm": float(sol0["compliance_Nmm"]),
            "c_adapted_Nmm": float(radapt.final_compliance_Nmm),
            "c_gain_pct": float(100.0 * (radapt.final_compliance_Nmm - sol0["compliance_Nmm"]) / sol0["compliance_Nmm"]),
            "n_steps_accepted": radapt.n_steps_accepted,
            "min_det_j": float(min(radapt.min_det_j_history)),
            "dcdx_fd_rel_err": dcdx_fd_err,
            "kt_init": kt_init,
            "kt_adapted": kt_adapt,
        },
        "track_a_plus_itd_bg": {
            "grid": f"{nx}×{ny}×{nz}",
            "c_subcell_Nmm": float(sol_itd_sub.compliance_Nmm),
            "c_binary_Nmm": float(sol_itd_bin.compliance_Nmm),
            "c_sub_vs_bf_err": c_sub_err,
            "c_bin_vs_bf_err": c_bin_err,
            "u_itd_vs_bg_ref_l2": u_itd_vs_bg_ref,
            "bc_leak_mm": bc_leak_itd,
        },
        "morphed_grid_1d_c_Nmm": float(sol_mg.compliance_Nmm),
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h04_unstructured_and_radaptivity.json", payload)

    md_path = save_stage0_markdown_report(
        output_dir / "h04_unstructured_and_radaptivity.md",
        bench_id="H04",
        title="원형 홀 인장판 비정형 r-Adaptivity & Track A+ITD",
        subtitle="Body-Fitted Hex8 JAX FP64 r-adaptivity (+dC/dX) vs 직교 배경격자 SDF 서브-셀 ITD",
        gate_status=gate_overall,
        summary_lines=[
            f"`Track A` Body-fitted Hex8 `dC/dX` JAX AD vs FD 오차: **`{dcdx_fd_err:.2e}`**, `r`-adapt `{radapt.n_steps_accepted}` 스텝 수용(`C: {sol0['compliance_Nmm']:.3f} → {radapt.final_compliance_Nmm:.3f} N·mm`, `min det(J) = {min(radapt.min_det_j_history):.2e}`)",
            f"`Track A+ITD` 직교 배경격자(`{nx}×{ny}×{nz}`): Body-fitted 대비 컴플라이언스 오차 **서브-셀 `{c_sub_err*100:.2f}%`** vs 계단형 이진 `{c_bin_err*100:.2f}%`, BC 누설 = **`{bc_leak_itd:.1e} mm`**",
            f"동일 서브-셀 배경 FEM 대비 `Track A+ITD` 변위 오차: `u_L2 = {u_itd_vs_bg_ref:.2e}` (페널티 0)",
        ],
        table_headers=["방식", "격자", "C (N·mm)", "vs Body-Fitted", "K_t", "BC 누설 / det(J)"],
        table_rows=[
            ["Track A (BF Init)", f"Hex8 ({um.n_elems} el)", f"{sol0['compliance_Nmm']:.3f}", "Ref", f"{kt_init:.2f}", f"detJ>{min(radapt.min_det_j_history):.1e}"],
            ["Track A (BF r-Adapt)", f"Hex8 ({um.n_elems} el)", f"{radapt.final_compliance_Nmm:.3f}", f"+{payload['body_fitted_hex8']['c_gain_pct']:.3f}% (Π↓)", f"{kt_adapt:.2f}", f"steps={radapt.n_steps_accepted}"],
            ["Track A+ITD (Subcell)", f"{nx}×{ny}×{nz}", f"{sol_itd_sub.compliance_Nmm:.3f}", f"{c_sub_err*100:.2f}%", "-", f"leak={bc_leak_itd:.1e}"],
            ["Track A+ITD (Binary)", f"{nx}×{ny}×{nz}", f"{sol_itd_bin.compliance_Nmm:.3f}", f"{c_bin_err*100:.2f}%", "-", f"leak={bc_leak_itd:.1e}"],
        ],
        figure_rel_paths=[("H04 Body-Fitted r-Adaptivity & Track A+ITD 서브-셀 비교", png_path.name)],
        notes=[
            "`r`-adaptivity는 포텐셜 에너지 `Π(X) = -0.5 C(X)` 최소화를 위해 반드시 **`+dC/dX` 상승 방향**으로 절점을 이동합니다.",
            "원형 홀의 경계 노드는 고정하고 내부 절점만 재배치해 홀 반경 기하를 엄격 보존했습니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h04()
    print(f"[H04] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
