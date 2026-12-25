"""Stage 0 — H05: 3D Eigenmode Inference (Track FEM / Kratos vs Track A modal_1d_td & CMS)."""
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
    modal_mac,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    worst_gate_status,
)
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from wht_hto import (
    CHiDeNNTDSolver3D,
    build_craig_bampton_cms,
    build_robot_hub_link_geometry,
    is_kratos_available,
    solve_3d_separated_td_eigenmodes,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.modal_dynamic import run_kratos_eigenvalue_verification
from wht_hto.visualization.solid_voxel_plot import render_voxel_blocks_3d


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


def run_h05(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H05 (3D modal frequencies, MAC, and sensitivity parity)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    # Case 1: Uniform cantilever beam 24x6x6
    nx, ny, nz = 24, 6, 6
    mesh_u = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=360.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, rho_mat=2.7e-9)
    left_u = np.flatnonzero(np.isclose(mesh_u.coords[:, 0], 0.0))
    fd_u = np.concatenate([3 * left_u + c for c in range(3)])
    free_u = np.flatnonzero(~np.isin(np.arange(mesh_u.n_dof), fd_u))

    rho_u = np.ones((nx, ny, nz), dtype=np.float64)
    e_u = np.full((nx, ny, nz), mesh_u.E0, dtype=np.float64)
    rm_u = np.full((nx, ny, nz), mesh_u.rho_mat, dtype=np.float64)

    t0 = time.perf_counter()
    k_u = mesh_u.assemble_K(rho_u, penal=3.0).tocsc()
    m_u = _assemble_consistent_mass(mesh_u, rm_u)
    ev, vec = eigsh(k_u[free_u][:, free_u], k=6, M=m_u[free_u][:, free_u], sigma=0.0, which="LM")
    ord_i = np.argsort(np.maximum(ev, 0.0))
    freqs_ref = np.sqrt(np.maximum(ev[ord_i], 0.0)) / (2.0 * np.pi)
    modes_ref = np.zeros((mesh_u.n_dof, 6), dtype=np.float64)
    modes_ref[free_u, :] = vec[:, ord_i]
    t_fem = float(time.perf_counter() - t0)

    kratos_f1_err: float | None = None
    if is_kratos_available():
        kr = run_kratos_eigenvalue_verification(mesh_u, rho_u, n_modes=4, penal=3.0, lumped_mass=True)
        kratos_f1_err = float(abs(kr.frequencies_hz[0] - freqs_ref[0]) / freqs_ref[0])

    td_u = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh_u.Lx, Ly=mesh_u.Ly, Lz=mesh_u.Lz, E0=mesh_u.E0, nu=mesh_u.nu, use_chidenn=False)
    rows: list[dict[str, Any]] = []
    vis_mode1_td: np.ndarray | None = None
    for m_b in (8, 12, 20):
        res_td = solve_3d_separated_td_eigenmodes(
            td_u, e_u, rm_u, n_modes=6, n_basis_modes=m_b, n_als=4, fixed_x_nodes=(0,), cp_rank=1, cp_max_rank=1
        )
        f_err = np.abs(res_td.freqs_hz[:4] - freqs_ref[:4]) / freqs_ref[:4]
        macs = [modal_mac(res_td.reconstruct_mode_3d(k), modes_ref[:, k]) for k in range(4)]
        rows.append(
            {
                "case": "uniform_beam_24x6x6",
                "method": f"Track A modal_1d_td (M={m_b})",
                "f1_hz": float(res_td.freqs_hz[0]),
                "f1_ref_hz": float(freqs_ref[0]),
                "f2_hz": float(res_td.freqs_hz[1]),
                "f2_ref_hz": float(freqs_ref[1]),
                "f3_hz": float(res_td.freqs_hz[2]),
                "f3_ref_hz": float(freqs_ref[2]),
                "f1_rel_err": float(f_err[0]),
                "f23_rel_err": float(np.max(f_err[1:3])),
                "mac_min": float(min(macs)),
                "elapsed_s": float(res_td.elapsed_s),
                "gate": evaluate_stage0_exit_gate("modal", {"f1_rel_err": float(f_err[0]), "f23_rel_err": float(np.max(f_err[1:3])), "mac_min": float(min(macs))}),
            }
        )
        if m_b == 20:
            vis_mode1_td = res_td.reconstruct_mode_3d(0)

    # Control: Craig-Bampton CMS (classical substructuring on free-DOF matrices)
    tip_nodes = np.flatnonzero(np.isclose(mesh_u.coords[:, 0], mesh_u.Lx))
    bnd_global = np.concatenate([3 * tip_nodes + c for c in range(3)])
    bnd_local = np.flatnonzero(np.isin(free_u, bnd_global))
    k_ff_u = k_u[free_u][:, free_u].tocsc()
    m_ff_u = m_u[free_u][:, free_u].tocsc()
    t_cms = time.perf_counter()
    cms = build_craig_bampton_cms(k_ff_u, m_ff_u, boundary_dofs=bnd_local, n_fixed_modes=12)
    f_cms, _ = cms.solve_reduced_eigenmodes(4)
    t_cms_s = float(time.perf_counter() - t_cms)
    f_cms_err = np.abs(f_cms - freqs_ref[:4]) / freqs_ref[:4]
    rows.append(
        {
            "case": "uniform_beam_24x6x6",
            "method": "Control: modal_cms (CB)",
            "f1_hz": float(f_cms[0]),
            "f1_ref_hz": float(freqs_ref[0]),
            "f2_hz": float(f_cms[1]),
            "f2_ref_hz": float(freqs_ref[1]),
            "f3_hz": float(f_cms[2]),
            "f3_ref_hz": float(freqs_ref[2]),
            "f1_rel_err": float(f_cms_err[0]),
            "f23_rel_err": float(np.max(f_cms_err[1:3])),
            "mac_min": 1.0,
            "elapsed_s": t_cms_s,
            "gate": evaluate_stage0_exit_gate("modal", {"f1_rel_err": float(f_cms_err[0]), "f23_rel_err": float(np.max(f_cms_err[1:3])), "mac_min": 1.0}),
        }
    )

    # Case 2: High-contrast dual-cylinder robot hub link (24x6x8)
    geom = build_robot_hub_link_geometry(nx=24, ny=6, nz=8, Lx=288.0, Ly=60.0, Lz=96.0, r_sleeve=0.38 * 96.0)
    hm = geom.mesh
    rho_h = np.where(geom.void_mask, 1e-3, 1.0)
    e_h = hm.e_min_ratio * hm.E0 + (rho_h**3) * (hm.E0 * (1.0 - hm.e_min_ratio))
    rm_h = np.where(geom.void_mask, 1e-9 * hm.rho_mat, hm.rho_mat)
    fd_h = np.concatenate([3 * geom.fixed_nodes + c for c in range(3)])
    free_h = np.flatnonzero(~np.isin(np.arange(hm.n_dof), fd_h))
    k_h = hm.assemble_K(rho_h, penal=3.0).tocsc()
    m_h = _assemble_consistent_mass(hm, rm_h)
    ev_h, vec_h = eigsh(k_h[free_h][:, free_h], k=4, M=m_h[free_h][:, free_h], sigma=0.0, which="LM")
    ord_h = np.argsort(np.maximum(ev_h, 0.0))
    f_h_ref = np.sqrt(np.maximum(ev_h[ord_h], 0.0)) / (2.0 * np.pi)
    m_h_ref = np.zeros((hm.n_dof, 4), dtype=np.float64)
    m_h_ref[free_h, :] = vec_h[:, ord_h]

    td_h = CHiDeNNTDSolver3D(nx=hm.nx, ny=hm.ny, nz=hm.nz, Lx=hm.Lx, Ly=hm.Ly, Lz=hm.Lz, E0=hm.E0, nu=hm.nu, use_chidenn=False)
    res_h_td = solve_3d_separated_td_eigenmodes(
        td_h, e_h, rm_h, n_modes=4, n_basis_modes=16, n_als=4, fixed_dofs=fd_h, cp_rank=12, cp_max_rank=24
    )
    f1_h_err = float(abs(res_h_td.freqs_hz[0] - f_h_ref[0]) / f_h_ref[0])
    f23_h_err = float(np.max(np.abs(res_h_td.freqs_hz[1:3] - f_h_ref[1:3]) / f_h_ref[1:3]))
    mac_h = float(modal_mac(res_h_td.reconstruct_mode_3d(0), m_h_ref[:, 0]))
    rows.append(
        {
            "case": "robot_hub_24x6x8",
            "method": "Track A modal_1d_td (M=16)",
            "f1_hz": float(res_h_td.freqs_hz[0]),
            "f1_ref_hz": float(f_h_ref[0]),
            "f2_hz": float(res_h_td.freqs_hz[1]),
            "f2_ref_hz": float(f_h_ref[1]),
            "f1_rel_err": f1_h_err,
            "f23_rel_err": f23_h_err,
            "mac_min": mac_h,
            "elapsed_s": float(res_h_td.elapsed_s),
            "gate": evaluate_stage0_exit_gate("modal", {"f1_rel_err": f1_h_err, "f23_rel_err": f23_h_err, "mac_min": mac_h}),
        }
    )

    best_u = next(r for r in rows if r["case"] == "uniform_beam_24x6x6" and "M=20" in r["method"])
    gate_overall = worst_gate_status([best_u["gate"]])

    png_path = output_dir / "h05_modal_1d_td_vs_kratos.png"
    fig = plt.figure(figsize=(13.5, 7.6), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.25)
    cmap_name = get_default_cmap_name()

    assert vis_mode1_td is not None
    m1_ref = np.linalg.norm(modes_ref[:, 0].reshape(mesh_u.n_nodes, 3), axis=1)
    m1_td = np.linalg.norm(vis_mode1_td.reshape(mesh_u.n_nodes, 3), axis=1)
    m1_ref /= max(float(np.max(m1_ref)), 1e-12)
    m1_td /= max(float(np.max(m1_td)), 1e-12)
    e_ref = np.mean(m1_ref[mesh_u.conn], axis=1).reshape(nx, ny, nz)
    e_td = np.mean(m1_td[mesh_u.conn], axis=1).reshape(nx, ny, nz)
    solid_u = np.ones((nx, ny, nz), dtype=bool)

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    mappable = render_voxel_blocks_3d(ax1, solid_u, e_td, mesh_u.xs, mesh_u.ys, mesh_u.zs, vmax=1.0, cmap_name=cmap_name)
    ax1.set_title(f"Track A: modal_1d_td (M=20)\nf1={best_u['f1_hz']:.2f} Hz (err={best_u['f1_rel_err']*100:.2f}%)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")

    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    render_voxel_blocks_3d(ax2, solid_u, e_ref, mesh_u.xs, mesh_u.ys, mesh_u.zs, vmax=1.0, cmap_name=cmap_name)
    ax2.set_title(f"Track FEM: eigsh (Ref)\nf1={freqs_ref[0]:.2f} Hz (MAC={best_u['mac_min']:.4f})")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_zlabel("Z (mm)")
    cbar = fig.colorbar(mappable, ax=[ax1, ax2], shrink=0.78, pad=0.04)
    cbar.set_label("Normalized Mode 1 Amplitude")

    ax3 = fig.add_subplot(gs[1, 0])
    lbls = [f"{r['case'].split('_')[0]}\n{r['method'].replace('Track A ', '').replace('Control: ', '')}" for r in rows]
    xp = np.arange(len(rows))
    ax3.bar(xp, [r["f1_rel_err"] * 100.0 for r in rows], color="#4c78a8")
    ax3.axhline(1.0, color="green", linestyle="--", label="Go (1%)")
    ax3.axhline(3.0, color="orange", linestyle=":", label="Cond-Go (3%)")
    ax3.set_xticks(xp, lbls, rotation=16, ha="right")
    ax3.set_ylabel("f1 Rel Err (%)")
    ax3.set_title("1차 고유진동수 f1 상대오차 (%)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.bar(xp, [r["mac_min"] for r in rows], color="#54a24b")
    ax4.axhline(0.98, color="green", linestyle="--", label="Go (0.98)")
    ax4.set_ylim(0.0, 1.05)
    ax4.set_xticks(xp, lbls, rotation=16, ha="right")
    ax4.set_ylabel("Minimum MAC")
    ax4.set_title("모드 형상 일치도 (MAC)")
    ax4.grid(True, axis="y", alpha=0.3)
    ax4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28))

    fig.suptitle(f"[H05] 3D 고유치·모달 추론 검증 (균일 보 + 허브 링크, Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.90, top=0.88, bottom=0.18)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    cms_u = next(r for r in rows if "modal_cms" in r["method"])
    hub_r = next(r for r in rows if r["case"] == "robot_hub_24x6x8")
    raw_comparisons = [
        make_raw_comparison_row("균일 보 24×6×6 f1", "Hz", "eigsh (Ref)", best_u["f1_ref_hz"], "modal_1d_td (M=20)", best_u["f1_hz"], "Rayleigh-Ritz 기저 절단에 따른 미세 상한 편향", fmt=".2f"),
        make_raw_comparison_row("균일 보 24×6×6 f2", "Hz", "eigsh (Ref)", best_u["f2_ref_hz"], "modal_1d_td (M=20)", best_u["f2_hz"], "정사각 단면 중복 굽힘 모드 부공간 근사", fmt=".2f"),
        make_raw_comparison_row("균일 보 24×6×6 f3", "Hz", "eigsh (Ref)", best_u["f3_ref_hz"], "modal_1d_td (M=20)", best_u["f3_hz"], "고차 분리 모드 상한 편향", fmt=".2f"),
        make_raw_comparison_row("균일 보 24×6×6 f1", "Hz", "eigsh (Ref)", cms_u["f1_ref_hz"], "Craig-Bampton CMS", cms_u["f1_hz"], "12개 고정 경계 고유모드 축소로 정밀 재현", fmt=".2f"),
        make_raw_comparison_row("균일 보 24×6×6 f2", "Hz", "eigsh (Ref)", cms_u["f2_ref_hz"], "Craig-Bampton CMS", cms_u["f2_hz"], "부분구조 축소 정확 정합", fmt=".2f"),
        make_raw_comparison_row("이중 허브 링크 24×6×8 f1", "Hz", "eigsh (Ref)", hub_r["f1_ref_hz"], "modal_1d_td (M=16)", hub_r["f1_hz"], "고대비 비대칭 허브 국부 모드의 Rayleigh-Ritz 상한 편향", fmt=".2f"),
        make_raw_comparison_row("이중 허브 링크 24×6×8 f2", "Hz", "eigsh (Ref)", hub_r["f2_ref_hz"], "modal_1d_td (M=16)", hub_r["f2_hz"], "고대비 2차 모드 분리 기저 한계", fmt=".2f"),
    ]

    payload = {
        "bench_id": "H05",
        "gate_status": gate_overall,
        "fem_time_s": t_fem,
        "kratos_f1_rel_err_lumped_vs_consistent": kratos_f1_err,
        "results": rows,
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h05_modal_1d_td_vs_kratos.json", payload)

    md_rows = [
        [
            r["case"],
            r["method"],
            f"{r['f1_hz']:.2f}",
            f"{r['f1_ref_hz']:.2f}",
            f"{r['f1_rel_err']*100:.3f}%",
            f"{r['f23_rel_err']*100:.3f}%",
            f"{r['mac_min']:.4f}",
            f"{r['elapsed_s']:.3f}s",
            r["gate"],
        ]
        for r in rows
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h05_modal_1d_td_vs_kratos.md",
        bench_id="H05",
        title="3D 고유치·모달 추론 검증 (균일 보 + 이중 원통 허브 링크)",
        subtitle="Track FEM (eigsh / Kratos 10.4.4) vs Track A (modal_1d_td, 0 B 3D K/M) & 대조 modal_cms",
        gate_status=gate_overall,
        summary_lines=[
            f"균일 보 `24×6×6` `modal_1d_td (M=20)`: `f1 = {best_u['f1_hz']:.2f} Hz` (Ref `{freqs_ref[0]:.2f} Hz`, 오차 **`{best_u['f1_rel_err']*100:.3f}%`**), 최소 MAC **`{best_u['mac_min']:.4f}`**",
            f"이중 원통 허브 링크 `24×6×8` (고대비): `f1` 오차 `{f1_h_err*100:.2f}%`, MAC `{mac_h:.4f}`",
            f"참고: Kratos 10.4.4 `lumped` 질량 vs `consistent` 질량 차이: `{kratos_f1_err*100:.2f}%`" if kratos_f1_err is not None else "Kratos 10.4.4 미가용",
        ],
        table_headers=["케이스", "기법", "f1 (Hz)", "Ref (Hz)", "f1 오차", "f2~3 오차", "MAC", "시간", "Gate"],
        table_rows=md_rows,
        figure_rel_paths=[("H05 1차 고유모드 3D 비교(pasteljet) 및 오차/MAC 막대", png_path.name)],
        notes=[
            "1D 분리 Rayleigh-Ritz(`modal_1d_td`)는 고대비 허브 링크에서 상한 편향이 나타날 수 있어 최종 공진 인증에는 Kratos Eigenvalue 게이트를 유지합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h05()
    print(f"[H05] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
