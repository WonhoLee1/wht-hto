"""Stage 0 — H09: 1D Load Position & Resonance-Crossing FRF Pre-training (Track B vs Track C)."""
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
    relative_l2_error,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    solve_fem_3d_static_ref,
    worst_gate_status,
)
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from wht_hto import (
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    compute_break_even_calls,
    compute_modal_frf,
    solve_parametric_frf_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _load_at_x(mesh: StructuredHexMesh3D, x_frac: float, fz: float = -1000.0) -> np.ndarray:
    x_pos = float(x_frac) * mesh.Lx
    ix = int(np.clip(int(np.round(x_pos / mesh.dx)), 1, mesh.nx))
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], ix * mesh.dx))
    for nd in nodes:
        f[3 * int(nd) + 2] = fz / len(nodes)
    return f


def _smooth_load_at_x(mesh: StructuredHexMesh3D, x_frac: float, fz: float = -1000.0) -> np.ndarray:
    """Linearly distributed nodal load at continuous position ``x_frac * Lx``."""
    x_pos = float(x_frac) * mesh.Lx
    xs = np.linspace(0.0, mesh.Lx, mesh.nx + 1, dtype=np.float64)
    e = int(np.clip(int(np.searchsorted(xs, x_pos, side="right")) - 1, 0, mesh.nx - 1))
    w1 = (x_pos - xs[e]) / mesh.dx
    w0 = 1.0 - w1
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    for ix, wt in ((e, w0), (e + 1, w1)):
        nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], xs[ix]))
        for nd in nodes:
            f[3 * int(nd) + 2] += wt * fz / len(nodes)
    return f


def _assemble_consistent_mass(mesh: StructuredHexMesh3D):
    td = CHiDeNNTDSolver3D(nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    m_loc = np.kron(np.kron(td.bx["Me"][0], td.by["Me"][0]), td.bz["Me"][0])
    me_24 = np.zeros((24, 24), dtype=np.float64)
    for a in range(3):
        me_24[a::3, a::3] = m_loc
    edofs = td._edofs_h8
    assert edofs is not None
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (np.full(mesh.n_elems, mesh.rho_mat)[:, None, None] * me_24[None, :, :]).ravel()
    return coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def run_h09(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H09 (load X-position sweep & resonance-crossing FRF)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    nx, ny, nz = 16, 4, 4
    mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=320.0, Ly=60.0, Lz=60.0, E0=70_000.0, nu=0.33, rho_mat=2.7e-9)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.concatenate([3 * left + c for c in range(3)])
    free_idx = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    rho_ones = np.ones((nx, ny, nz), dtype=np.float64)

    # (a) Load X-position sweep theta_x
    th_x_tr = np.linspace(0.3, 0.9, 7, dtype=np.float64)
    th_x_id = np.linspace(0.35, 0.85, 6, dtype=np.float64)
    th_x_ood = np.array([0.2, 1.0], dtype=np.float64)

    t0 = time.perf_counter()
    snaps_x = [solve_fem_3d_static_ref(mesh, rho_ones, _smooth_load_at_x(mesh, float(x)), fd)[0] for x in th_x_tr]
    t_snap_x = float(time.perf_counter() - t0)
    t_fem_x = t_snap_x / len(th_x_tr)
    tb_x_chi = INNTDParametricSurrogate().fit([th_x_tr], np.stack(snaps_x, axis=0), max_spatial_modes=8, interp_kind="chidenn_1d")
    tb_x_lag = INNTDParametricSurrogate().fit([th_x_tr], np.stack(snaps_x, axis=0), max_spatial_modes=8, interp_kind="lagrange")

    id_x_chi, id_x_lag = [], []
    ood_x_chi, ood_x_lag = [], []
    x_id_raw: list[dict[str, float]] = []
    x_ood_raw: list[dict[str, float]] = []
    t_on_x_chi_list, t_on_x_lag_list = [], []
    for x in th_x_id:
        ur = solve_fem_3d_static_ref(mesh, rho_ones, _smooth_load_at_x(mesh, float(x)), fd)[0]
        ts = time.perf_counter()
        u_chi = tb_x_chi.predict([float(x)])
        t_on_x_chi_list.append(float(time.perf_counter() - ts))
        ts = time.perf_counter()
        u_lag = tb_x_lag.predict([float(x)])
        t_on_x_lag_list.append(float(time.perf_counter() - ts))
        id_x_chi.append(relative_l2_error(u_chi, ur))
        id_x_lag.append(relative_l2_error(u_lag, ur))
        x_id_raw.append({"x": float(x), "u_ref": float(np.max(np.abs(ur))), "u_chi": float(np.max(np.abs(u_chi))), "u_lag": float(np.max(np.abs(u_lag)))})
    for x in th_x_ood:
        ur = solve_fem_3d_static_ref(mesh, rho_ones, _smooth_load_at_x(mesh, float(x)), fd)[0]
        u_chi = tb_x_chi.predict([float(x)])
        u_lag = tb_x_lag.predict([float(x)])
        ood_x_chi.append(relative_l2_error(u_chi, ur))
        ood_x_lag.append(relative_l2_error(u_lag, ur))
        x_ood_raw.append({"x": float(x), "u_ref": float(np.max(np.abs(ur))), "u_chi": float(np.max(np.abs(u_chi))), "u_lag": float(np.max(np.abs(u_lag)))})
    t_on_b_x = float(np.mean(t_on_x_chi_list))
    t_on_b_x_lag = float(np.mean(t_on_x_lag_list))

    # (b) Resonance-crossing harmonic FRF (omega / omega_1 in [0.25, 1.75])
    f_tip = _load_at_x(mesh, 1.0, fz=-500.0)
    k_g = mesh.assemble_K(rho_ones, penal=3.0).tocsc()
    m_g = _assemble_consistent_mass(mesh)
    ev, vec = eigsh(k_g[free_idx][:, free_idx], k=6, M=m_g[free_idx][:, free_idx], sigma=0.0, which="LM")
    ord_i = np.argsort(np.maximum(ev, 0.0))
    om_m = np.sqrt(np.maximum(ev[ord_i], 0.0))
    phi_f = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    phi_f[free_idx, :] = vec[:, ord_i]
    om1 = float(om_m[0])
    zeta = 0.05
    alpha_m = 2.0 * zeta * om1

    r_tr = np.linspace(0.25, 1.75, 11, dtype=np.float64)
    r_id = np.linspace(0.30, 1.70, 25, dtype=np.float64)
    r_ood = np.array([0.15, 1.95], dtype=np.float64)

    _, frf_tr = compute_modal_frf(om_m, phi_f, f_tip, (r_tr * om1) / (2.0 * np.pi), zeta=zeta)
    _, frf_id_ref = compute_modal_frf(om_m, phi_f, f_tip, (r_id * om1) / (2.0 * np.pi), zeta=zeta)
    _, frf_ood_ref = compute_modal_frf(om_m, phi_f, f_tip, (r_ood * om1) / (2.0 * np.pi), zeta=zeta)

    # Track B: 11-knot Lagrange (Runge oscillation!) vs local 1D C-HiDeNN (real timed calls)
    tb_f_lag = INNTDParametricSurrogate().fit([r_tr], frf_tr[:, None], max_spatial_modes=1, interp_kind="lagrange")
    tb_f_chi = INNTDParametricSurrogate().fit([r_tr], frf_tr[:, None], max_spatial_modes=1, interp_kind="chidenn_1d")
    ts = time.perf_counter()
    pred_id_lag = np.array([float(tb_f_lag.predict([float(r)])[0]) for r in r_id])
    t_on_b_f_lag = float((time.perf_counter() - ts) / len(r_id))
    ts = time.perf_counter()
    pred_id_chi = np.array([float(tb_f_chi.predict([float(r)])[0]) for r in r_id])
    t_on_b_f_chi = float((time.perf_counter() - ts) / len(r_id))

    # Track C: Data-Free 4D separated complex FRF (0 B 3D K/M)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz, E0=mesh.E0, nu=mesh.nu, use_chidenn=False)
    frf_4d = solve_parametric_frf_4d(
        td,
        np.full((nx, ny, nz), mesh.E0),
        np.full((nx, ny, nz), mesh.rho_mat),
        f_tip,
        r_tr * om1,
        n_basis_modes=12,
        alpha_m=alpha_m,
        beta_k=0.0,
    )
    t0 = time.perf_counter()
    pred_id_c = np.array([abs(complex(f_tip @ frf_4d.reconstruct_u_glob(float(r * om1)))) for r in r_id])
    t_on_c = float((time.perf_counter() - t0) / len(r_id))
    pred_ood_c = np.array([abs(complex(f_tip @ frf_4d.reconstruct_u_glob(float(r * om1)))) for r in r_ood])

    err_lag_id = relative_l2_error(pred_id_lag, frf_id_ref)
    err_chi_id = relative_l2_error(pred_id_chi, frf_id_ref)
    err_c_id = relative_l2_error(pred_id_c, frf_id_ref)
    err_c_ood = relative_l2_error(pred_ood_c, frf_ood_ref)

    n_be_b = compute_break_even_calls(t_snap_x, t_fem_x, t_on_b_x)
    gate_x = evaluate_stage0_exit_gate("parametric_1d", {"id_u_rel_l2": float(np.max(id_x_chi)), "ood_u_rel_l2": float(np.max(ood_x_chi)), "speedup": t_fem_x / max(t_on_b_x, 1e-12), "n_be": n_be_b})
    gate_c_frf = "Go" if err_c_id <= 0.05 else ("Conditional-Go" if err_c_id <= 0.15 else "No-Go")
    gate_overall = worst_gate_status([gate_x, gate_c_frf])

    png_path = output_dir / "h09_param_1d_load_and_frf_sweep.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=130)

    px = np.concatenate([th_x_id, th_x_ood])
    ox = np.argsort(px)
    axes[0].semilogy(px[ox], np.maximum(np.array(id_x_chi + ood_x_chi)[ox] * 100.0, 1e-6), "o-", label="Track B (1D C-HiDeNN)")
    axes[0].semilogy(px[ox], np.maximum(np.array(id_x_lag + ood_x_lag)[ox] * 100.0, 1e-6), "s--", label="Track B (Lagrange)")
    axes[0].axvspan(0.3, 0.9, color="#d9f0d3", alpha=0.35, label="Train/ID 범위")
    axes[0].set_xlabel("Load X-Position Fraction θ_x")
    axes[0].set_ylabel("u Relative L2 Error (%)")
    axes[0].set_title("하중 X-위치 스윕: ID & OOD 오차")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    axes[1].semilogy(r_id, np.maximum(frf_id_ref, 1e-6), "-", linewidth=2.0, label="Track FEM (Modal FRF Ref)")
    axes[1].semilogy(r_id, np.maximum(pred_id_c, 1e-6), "^:", linewidth=1.6, label=f"Track C (4D FRF, err={err_c_id*100:.1f}%)")
    axes[1].semilogy(r_id, np.maximum(np.abs(pred_id_chi), 1e-6), "o--", markersize=3.5, label=f"Track B (C-HiDeNN, err={err_chi_id*100:.1f}%)")
    axes[1].semilogy(r_id, np.maximum(np.abs(pred_id_lag), 1e-6), "x-.", markersize=4.0, label=f"Track B (Lagrange 11매듭, err={err_lag_id*100:.1f}%)")
    axes[1].set_xlabel("Frequency Ratio ω / ω_1")
    axes[1].set_ylabel("|f^T u(ω)| (N·mm)")
    axes[1].set_title("공진 통과 FRF (11매듭 Lagrange Runge vs Track C)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.suptitle(f"[H09] 1D 하중 위치 & 공진 통과 FRF 추론 (Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.10, 1, 0.93])
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    xr_id = x_id_raw[len(x_id_raw) // 2]
    xr_ood = x_ood_raw[-1]
    pk_i = int(np.argmax(frf_id_ref))
    r_pk = float(r_id[pk_i])
    raw_comparisons = [
        make_raw_comparison_row(f"하중 위치 ID θ_x={xr_id['x']:.2f} |u|_max", "mm", "Track FEM", xr_id["u_ref"], "Track B (C-HiDeNN 1D)", xr_id["u_chi"], "국부 1D 패치 하중 위치 보간", fmt=".5f"),
        make_raw_comparison_row(f"하중 위치 OOD θ_x={xr_ood['x']:.2f} |u|_max", "mm", "Track FEM", xr_ood["u_ref"], "Track B (C-HiDeNN 1D)", xr_ood["u_chi"], "학습 범위 밖 외삽 오차(잔차 게이트 권장)", fmt=".5f"),
        make_raw_comparison_row(f"하중 위치 OOD θ_x={xr_ood['x']:.2f} |u|_max", "mm", "Track FEM", xr_ood["u_ref"], "Track B (Lagrange)", xr_ood["u_lag"], "전역 다항식 외삽 발산", fmt=".5f"),
        make_raw_comparison_row(f"공진 피크 FRF (ω/ω1={r_pk:.2f}) |f^T u|", "N·mm", "Exact Modal FRF", float(frf_id_ref[pk_i]), "Track B (Lagrange 11매듭)", float(np.abs(pred_id_lag[pk_i])), "극점 주변 Runge 진동 폭주", fmt=".3f"),
        make_raw_comparison_row(f"공진 피크 FRF (ω/ω1={r_pk:.2f}) |f^T u|", "N·mm", "Exact Modal FRF", float(frf_id_ref[pk_i]), "Track B (C-HiDeNN 1D)", float(np.abs(pred_id_chi[pk_i])), "Runge 진동은 억제하나 극점 정보 부재", fmt=".3f"),
        make_raw_comparison_row(f"공진 피크 FRF (ω/ω1={r_pk:.2f}) |f^T u|", "N·mm", "Exact Modal FRF", float(frf_id_ref[pk_i]), "Track C (4D Complex FRF)", float(pred_id_c[pk_i]), "방정식 극점 구조를 직접 품은 복소 갤러킨 해", fmt=".3f"),
        make_raw_comparison_row(f"공진 OOD FRF (ω/ω1={float(r_ood[-1]):.2f}) |f^T u|", "N·mm", "Exact Modal FRF", float(frf_ood_ref[-1]), "Track C (4D Complex FRF)", float(pred_ood_c[-1]), "주파수 외삽 영역 물리 정합", fmt=".4f"),
    ]

    payload = {
        "bench_id": "H09",
        "gate_status": gate_overall,
        "load_x_sweep": {
            "track_b_chidenn_id_max": float(np.max(id_x_chi)),
            "track_b_chidenn_ood_max": float(np.max(ood_x_chi)),
            "track_b_lagrange_id_max": float(np.max(id_x_lag)),
            "track_b_lagrange_ood_max": float(np.max(ood_x_lag)),
            "t_fem_single_s": t_fem_x,
            "t_on_b_x_chidenn_ms": t_on_b_x * 1000.0,
            "t_on_b_x_lagrange_ms": t_on_b_x_lag * 1000.0,
            "n_be_b": n_be_b,
            "gate": gate_x,
        },
        "frf_resonance_sweep": {
            "f1_hz": float(om1 / (2.0 * np.pi)),
            "track_b_lagrange_id_rel_l2": err_lag_id,
            "track_b_chidenn_id_rel_l2": err_chi_id,
            "track_b_lagrange_online_ms": t_on_b_f_lag * 1000.0,
            "track_b_chidenn_online_ms": t_on_b_f_chi * 1000.0,
            "track_c_4d_id_rel_l2": err_c_id,
            "track_c_4d_ood_rel_l2": err_c_ood,
            "track_c_offline_s": float(frf_4d.offline_elapsed_s),
            "track_c_online_ms": t_on_c * 1000.0,
            "gate": gate_c_frf,
        },
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h09_param_1d_load_and_frf_sweep.json", payload)

    md_path = save_stage0_markdown_report(
        output_dir / "h09_param_1d_load_and_frf_sweep.md",
        bench_id="H09",
        title="1D 하중 위치 & 공진 통과 주파수(FRF) 추론",
        subtitle="Track FEM (Modal FRF) vs Track B (1D C-HiDeNN vs Lagrange Runge) vs Track C (4D Complex FRF)",
        gate_status=gate_overall,
        summary_lines=[
            f"하중 X-위치 `θ_x` (`Track B C-HiDeNN 1D`): ID max `{max(id_x_chi)*100:.3f}%`, OOD max `{max(ood_x_chi)*100:.3f}%` (`{gate_x}`)",
            f"공진 통과 FRF (`f1={om1/(2*np.pi):.2f} Hz`): **`Track C (4D FRF)`** ID **`{err_c_id*100:.2f}%`** (OOD `{err_c_ood*100:.2f}%`) vs `Track B C-HiDeNN` `{err_chi_id*100:.1f}%` vs `Track B Lagrange 11매듭` **`{err_lag_id*100:.1f}%`**",
            "11매듭 전역 Lagrange는 공진 정점 인근에서 뚜렷한 Runge 진동 오차를 보이며, 물리 기반 `Track C (4D FRF)`가 공진 곡선을 정확히 재현합니다.",
        ],
        table_headers=["서브케이스", "트랙 / 보간", "ID 오차", "OOD 오차", "오프라인", "온라인", "Gate"],
        table_rows=[
            ["하중 위치 θ_x", "Track B (C-HiDeNN 1D)", f"{max(id_x_chi)*100:.3f}%", f"{max(ood_x_chi)*100:.3f}%", f"{t_snap_x:.3f}s", f"{t_on_b_x*1000:.3f} ms", gate_x],
            ["하중 위치 θ_x", "Track B (Lagrange)", f"{max(id_x_lag)*100:.3f}%", f"{max(ood_x_lag)*100:.3f}%", f"{t_snap_x:.3f}s", f"{t_on_b_x_lag*1000:.3f} ms", "-"],
            ["공진 FRF", "Track B (Lagrange 11매듭)", f"{err_lag_id*100:.2f}%", "-", f"{tb_f_lag.fit_elapsed_s*1000:.2f} ms", f"{t_on_b_f_lag*1000:.3f} ms", "-"],
            ["공진 FRF", "Track B (C-HiDeNN 1D)", f"{err_chi_id*100:.2f}%", "-", f"{tb_f_chi.fit_elapsed_s*1000:.2f} ms", f"{t_on_b_f_chi*1000:.3f} ms", "-"],
            ["공진 FRF", "Track C (4D Complex FRF)", f"{err_c_id*100:.2f}%", f"{err_c_ood*100:.2f}%", f"{frf_4d.offline_elapsed_s:.3f}s", f"{t_on_c*1000:.3f} ms", gate_c_frf],
        ],
        figure_rel_paths=[("H09 하중 위치 오차 및 공진 통과 FRF 곡선 비교", png_path.name)],
        notes=[
            "공진 피크처럼 급격한 국부 극점을 포함한 주파수 스윕에서는 단순 데이터 보간(`Track B`)보다 분리형 물리 Galerkin(`Track C 4D FRF`)이 월등히 정확합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h09()
    print(f"[H09] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
