"""Stage 0 — H07: 1D Material Parameter Pre-training (Track FEM vs A vs B vs C)."""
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
    INNTDParametricSurrogate,
    compute_break_even_calls,
    compute_relative_residual,
    solve_parametric_chidenn_td_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _clamped_dofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    return np.concatenate([3 * left + c for c in range(3)])


def _tip_load(mesh: StructuredHexMesh3D, fz: float = -1000.0) -> np.ndarray:
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx))
    for nd in tip:
        f[3 * int(nd) + 2] = fz / len(tip)
    return f


def _run_poisson_study() -> dict[str, Any]:
    nx, ny, nz = 16, 4, 4
    lx, ly, lz, e0 = 240.0, 60.0, 60.0, 70_000.0
    m0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33)
    fd = _clamped_dofs(m0)
    f_glob = _tip_load(m0)
    free_m = np.ones(m0.n_dof, dtype=bool)
    free_m[fd] = False
    rho_ones = np.ones((nx, ny, nz), dtype=np.float64)
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33, use_chidenn=False)

    th_train = np.linspace(0.20, 0.40, 7, dtype=np.float64)
    th_id = np.linspace(0.215, 0.385, 8, dtype=np.float64)
    th_ood = np.array([0.15, 0.18, 0.42, 0.45], dtype=np.float64)

    # Track FEM offline snapshots (strictly on th_train only!)
    t_snap0 = time.perf_counter()
    snaps = []
    fem_times = []
    for nu_v in th_train:
        ts = time.perf_counter()
        m_v = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=float(nu_v))
        u_v, _, _ = solve_fem_3d_static_ref(m_v, rho_ones, f_glob, fd)
        snaps.append(u_v)
        fem_times.append(float(time.perf_counter() - ts))
    t_snap_tot = float(time.perf_counter() - t_snap0)
    t_fem_single = float(np.mean(fem_times))
    snap_arr = np.stack(snaps, axis=0)

    # Track B: INN-TD (Lagrange vs 1D C-HiDeNN p=2)
    t0_b = time.perf_counter()
    tb_chi = INNTDParametricSurrogate().fit([th_train], snap_arr, max_spatial_modes=8, interp_kind="chidenn_1d")
    t_off_b_chi = t_snap_tot + float(time.perf_counter() - t0_b)

    t0_bl = time.perf_counter()
    tb_lag = INNTDParametricSurrogate().fit([th_train], snap_arr, max_spatial_modes=8, interp_kind="lagrange")
    t_off_b_lag = t_snap_tot + float(time.perf_counter() - t0_bl)

    # Track C: Data-Free 4D A Priori Parametric C-HiDeNN-TD (0 snapshots!)
    op_unit = td.build_separated_operator(np.ones((nx, ny, nz)), rank_rho=1, adaptive_tol=None)
    terms = [
        AffineTerm4D(op_unit, lambda v: e0 * v / ((1.0 + v) * (1.0 - 2.0 * v)), c11=1.0, lam=1.0, mu=0.0),
        AffineTerm4D(op_unit, lambda v: e0 / (2.0 * (1.0 + v)), c11=2.0, lam=0.0, mu=1.0),
    ]
    loads = [AffineLoadTerm4D(f_glob, lambda v: np.ones_like(v, dtype=np.float64))]
    tc_sol = solve_parametric_chidenn_td_4d(terms, loads, th_train, max_modes=12, n_als=5, pgd_tol=1e-6, fixed_x_nodes=(0,), use_chidenn_theta=True)
    f_proj_c = tc_sol.project_load_modes(f_glob)
    assert tb_chi.pod is not None and tb_chi.pod.basis is not None
    f_proj_b = tb_chi.pod.basis @ f_glob

    def _eval_split(pts: np.ndarray) -> dict[str, list[float]]:
        out = {
            "th": [float(x) for x in pts],
            "u_max_ref_mm": [],
            "u_max_b_chi_mm": [],
            "u_max_b_lag_mm": [],
            "u_max_c_4d_mm": [],
            "c_ref_Nmm": [],
            "c_b_chi_Nmm": [],
            "c_b_lag_Nmm": [],
            "c_c_4d_Nmm": [],
            "b_chi_u": [],
            "b_lag_u": [],
            "c_4d_u": [],
            "b_chi_r": [],
            "c_4d_r": [],
            "t_on_b_3d": [],
            "t_on_b_sc": [],
            "t_on_c_3d": [],
            "t_on_c_sc": [],
        }
        for nu_v in pts:
            m_ref = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=float(nu_v))
            u_ref, _, _ = solve_fem_3d_static_ref(m_ref, rho_ones, f_glob, fd)
            td_ref = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=float(nu_v), use_chidenn=False)
            e_ones = np.full((nx, ny, nz), e0, dtype=np.float64)

            t0 = time.perf_counter()
            u_bc = tb_chi.predict([float(nu_v)])
            out["t_on_b_3d"].append(float(time.perf_counter() - t0))
            t0 = time.perf_counter()
            _ = tb_chi.predict_scalar_projection([float(nu_v)], f_proj_b)
            out["t_on_b_sc"].append(float(time.perf_counter() - t0))

            u_bl = tb_lag.predict([float(nu_v)])

            t0 = time.perf_counter()
            u_c = tc_sol.reconstruct_u_glob(float(nu_v))
            out["t_on_c_3d"].append(float(time.perf_counter() - t0))
            t0 = time.perf_counter()
            _ = tc_sol.evaluate_compliance_fast(float(nu_v), f_proj_c)
            out["t_on_c_sc"].append(float(time.perf_counter() - t0))

            out["u_max_ref_mm"].append(float(np.max(np.abs(u_ref))))
            out["u_max_b_chi_mm"].append(float(np.max(np.abs(u_bc))))
            out["u_max_b_lag_mm"].append(float(np.max(np.abs(u_bl))))
            out["u_max_c_4d_mm"].append(float(np.max(np.abs(u_c))))
            out["c_ref_Nmm"].append(float(f_glob @ u_ref))
            out["c_b_chi_Nmm"].append(float(f_glob @ u_bc))
            out["c_b_lag_Nmm"].append(float(f_glob @ u_bl))
            out["c_c_4d_Nmm"].append(float(f_glob @ u_c))
            out["b_chi_u"].append(relative_l2_error(u_bc, u_ref))
            out["b_lag_u"].append(relative_l2_error(u_bl, u_ref))
            out["c_4d_u"].append(relative_l2_error(u_c, u_ref))
            out["b_chi_r"].append(compute_relative_residual(u_bc, lambda v, _t=td_ref, _e=e_ones: _t.matvec(_e, v), f_glob, fixed_mask=~free_m))
            out["c_4d_r"].append(compute_relative_residual(u_c, lambda v, _t=td_ref, _e=e_ones: _t.matvec(_e, v), f_glob, fixed_mask=~free_m))
        return out

    ev_id = _eval_split(th_id)
    ev_ood = _eval_split(th_ood)
    t_on_b_3d = float(np.mean(ev_id["t_on_b_3d"]))
    t_on_c_3d = float(np.mean(ev_id["t_on_c_3d"]))
    t_on_b_sc = float(np.mean(ev_id["t_on_b_sc"]))
    t_on_c_sc = float(np.mean(ev_id["t_on_c_sc"]))

    summary = {
        "t_fem_single_s": t_fem_single,
        "Track B (C-HiDeNN 1D)": {
            "t_offline_s": t_off_b_chi,
            "t_online_3d_ms": t_on_b_3d * 1000.0,
            "t_online_scalar_ms": t_on_b_sc * 1000.0,
            "speedup_3d": t_fem_single / max(t_on_b_3d, 1e-9),
            "n_be_3d": compute_break_even_calls(t_off_b_chi, t_fem_single, t_on_b_3d),
            "id_u_rel_l2_max": float(np.max(ev_id["b_chi_u"])),
            "ood_u_rel_l2_max": float(np.max(ev_ood["b_chi_u"])),
            "id_res_max": float(np.max(ev_id["b_chi_r"])),
            "ood_res_max": float(np.max(ev_ood["b_chi_r"])),
        },
        "Track B (Lagrange)": {
            "t_offline_s": t_off_b_lag,
            "t_online_3d_ms": t_on_b_3d * 1000.0,
            "speedup_3d": t_fem_single / max(t_on_b_3d, 1e-9),
            "n_be_3d": compute_break_even_calls(t_off_b_lag, t_fem_single, t_on_b_3d),
            "id_u_rel_l2_max": float(np.max(ev_id["b_lag_u"])),
            "ood_u_rel_l2_max": float(np.max(ev_ood["b_lag_u"])),
        },
        "Track C (4D A Priori)": {
            "t_offline_s": float(tc_sol.offline_elapsed_s),
            "t_online_3d_ms": t_on_c_3d * 1000.0,
            "t_online_scalar_ms": t_on_c_sc * 1000.0,
            "speedup_3d": t_fem_single / max(t_on_c_3d, 1e-9),
            "n_be_3d": compute_break_even_calls(float(tc_sol.offline_elapsed_s), t_fem_single, t_on_c_3d),
            "id_u_rel_l2_max": float(np.max(ev_id["c_4d_u"])),
            "ood_u_rel_l2_max": float(np.max(ev_ood["c_4d_u"])),
            "id_res_max": float(np.max(ev_id["c_4d_r"])),
            "ood_res_max": float(np.max(ev_ood["c_4d_r"])),
        },
    }
    return {"name": "poisson_nu", "summary": summary, "id": ev_id, "ood": ev_ood, "train": th_train.tolist()}


def _run_bimaterial_study() -> dict[str, Any]:
    nx, ny, nz = 16, 4, 4
    lx, ly, lz, e0 = 240.0, 60.0, 60.0, 70_000.0
    m0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33)
    fd = _clamped_dofs(m0)
    f_glob = _tip_load(m0)
    free_m = np.ones(m0.n_dof, dtype=bool)
    free_m[fd] = False
    td = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.33, use_chidenn=False)

    z1 = np.zeros((nx, ny, nz), dtype=np.float64)
    z1[: nx // 2, :, :] = 1.0
    z2 = 1.0 - z1

    th_train = np.linspace(-2.0, 0.0, 7, dtype=np.float64)
    th_id = np.linspace(-1.85, -0.15, 8, dtype=np.float64)
    th_ood = np.array([-2.3, 0.3], dtype=np.float64)

    t0 = time.perf_counter()
    snaps = []
    fem_times = []
    for la in th_train:
        ts = time.perf_counter()
        rho_eff = (z1 + (10.0 ** float(la)) * z2) ** (1.0 / 3.0)
        u_v, _, _ = solve_fem_3d_static_ref(m0, rho_eff, f_glob, fd, penal=3.0)
        snaps.append(u_v)
        fem_times.append(float(time.perf_counter() - ts))
    t_snap = float(time.perf_counter() - t0)
    t_fem_single = float(np.mean(fem_times))
    tb = INNTDParametricSurrogate().fit([th_train], np.stack(snaps, axis=0), max_spatial_modes=8, interp_kind="chidenn_1d")
    t_off_b = t_snap + tb.fit_elapsed_s

    op_z1 = td.build_separated_operator(z1, rank_rho=1, adaptive_tol=None)
    op_z2 = td.build_separated_operator(z2, rank_rho=1, adaptive_tol=None)
    terms = [
        AffineTerm4D(op_z1, lambda la: np.full_like(la, e0, dtype=np.float64)),
        AffineTerm4D(op_z2, lambda la: e0 * (10.0**la)),
    ]
    loads = [AffineLoadTerm4D(f_glob, lambda la: np.ones_like(la, dtype=np.float64))]
    tc_sol = solve_parametric_chidenn_td_4d(terms, loads, th_train, max_modes=16, n_als=5, pgd_tol=1e-6, fixed_x_nodes=(0,), use_chidenn_theta=True)

    id_b, id_c, id_c_comp = [], [], []
    ood_b, ood_c = [], []
    id_raw_bi: list[dict[str, float]] = []
    ood_raw_bi: list[dict[str, float]] = []
    t_on_b, t_on_c = [], []
    for la in th_id:
        rho_eff = (z1 + (10.0 ** float(la)) * z2) ** (1.0 / 3.0)
        u_ref, c_ref, _ = solve_fem_3d_static_ref(m0, rho_eff, f_glob, fd, penal=3.0)
        t0 = time.perf_counter()
        ub = tb.predict([float(la)])
        t_on_b.append(float(time.perf_counter() - t0))
        t0 = time.perf_counter()
        uc = tc_sol.reconstruct_u_glob(float(la))
        t_on_c.append(float(time.perf_counter() - t0))
        id_b.append(relative_l2_error(ub, u_ref))
        id_c.append(relative_l2_error(uc, u_ref))
        id_c_comp.append(compliance_rel_error(float(f_glob @ uc), c_ref))
        id_raw_bi.append({"la": float(la), "u_ref": float(np.max(np.abs(u_ref))), "u_b": float(np.max(np.abs(ub))), "u_c": float(np.max(np.abs(uc))), "c_ref": float(c_ref), "c_b": float(f_glob @ ub), "c_c": float(f_glob @ uc)})
    for la in th_ood:
        rho_eff = (z1 + (10.0 ** float(la)) * z2) ** (1.0 / 3.0)
        u_ref, c_ref, _ = solve_fem_3d_static_ref(m0, rho_eff, f_glob, fd, penal=3.0)
        ub = tb.predict([float(la)])
        uc = tc_sol.reconstruct_u_glob(float(la))
        ood_b.append(relative_l2_error(ub, u_ref))
        ood_c.append(relative_l2_error(uc, u_ref))
        ood_raw_bi.append({"la": float(la), "u_ref": float(np.max(np.abs(u_ref))), "u_b": float(np.max(np.abs(ub))), "u_c": float(np.max(np.abs(uc))), "c_ref": float(c_ref), "c_b": float(f_glob @ ub), "c_c": float(f_glob @ uc)})

    tb_on = float(np.mean(t_on_b))
    tc_on = float(np.mean(t_on_c))
    return {
        "name": "bimaterial_log10_alpha",
        "train": th_train.tolist(),
        "id_pts": th_id.tolist(),
        "ood_pts": th_ood.tolist(),
        "id_b_u": id_b,
        "id_c_u": id_c,
        "ood_b_u": ood_b,
        "ood_c_u": ood_c,
        "id_raw_sample": id_raw_bi[len(id_raw_bi) // 2],
        "ood_raw_sample": ood_raw_bi[0],
        "summary": {
            "t_fem_single_s": t_fem_single,
            "Track B (C-HiDeNN 1D)": {
                "t_offline_s": t_off_b,
                "t_online_3d_ms": tb_on * 1000.0,
                "speedup_3d": t_fem_single / max(tb_on, 1e-9),
                "n_be_3d": compute_break_even_calls(t_off_b, t_fem_single, tb_on),
                "id_u_rel_l2_max": float(np.max(id_b)),
                "ood_u_rel_l2_max": float(np.max(ood_b)),
            },
            "Track C (4D A Priori)": {
                "t_offline_s": float(tc_sol.offline_elapsed_s),
                "t_online_3d_ms": tc_on * 1000.0,
                "speedup_3d": t_fem_single / max(tc_on, 1e-9),
                "n_be_3d": compute_break_even_calls(float(tc_sol.offline_elapsed_s), t_fem_single, tc_on),
                "id_u_rel_l2_max": float(np.max(id_c)),
                "id_c_rel_err_max": float(np.max(id_c_comp)),
                "ood_u_rel_l2_max": float(np.max(ood_c)),
            },
        },
    }


def run_h07(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H07 (1D material parameter pre-training: Track B vs Track C)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    p_res = _run_poisson_study()
    b_res = _run_bimaterial_study()

    sb = p_res["summary"]["Track B (C-HiDeNN 1D)"]
    sc = p_res["summary"]["Track C (4D A Priori)"]
    gate_b = evaluate_stage0_exit_gate("parametric_1d", {"id_u_rel_l2": sb["id_u_rel_l2_max"], "ood_u_rel_l2": sb["ood_u_rel_l2_max"], "speedup": sb["speedup_3d"], "n_be": sb["n_be_3d"]})
    gate_c = evaluate_stage0_exit_gate("parametric_1d", {"id_u_rel_l2": sc["id_u_rel_l2_max"], "ood_u_rel_l2": sc["ood_u_rel_l2_max"], "speedup": sc["speedup_3d"], "n_be": sc["n_be_3d"]})
    gate_overall = worst_gate_status([gate_b, gate_c])

    png_path = output_dir / "h07_param_1d_material_inn_td.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=130)

    # Left: Poisson ID + OOD relative L2 error
    pts_all = p_res["id"]["th"] + p_res["ood"]["th"]
    ord_p = np.argsort(pts_all)
    x_nu = np.array(pts_all)[ord_p]
    b_chi_all = np.array(p_res["id"]["b_chi_u"] + p_res["ood"]["b_chi_u"])[ord_p] * 100.0
    b_lag_all = np.array(p_res["id"]["b_lag_u"] + p_res["ood"]["b_lag_u"])[ord_p] * 100.0
    c_4d_all = np.array(p_res["id"]["c_4d_u"] + p_res["ood"]["c_4d_u"])[ord_p] * 100.0
    axes[0].semilogy(x_nu, np.maximum(b_chi_all, 1e-6), "o-", label="Track B (1D C-HiDeNN)")
    axes[0].semilogy(x_nu, np.maximum(b_lag_all, 1e-6), "s--", label="Track B (Lagrange)")
    axes[0].semilogy(x_nu, np.maximum(c_4d_all, 1e-6), "^:", label="Track C (4D A Priori, 0 snap)")
    axes[0].axvspan(0.20, 0.40, color="#d9f0d3", alpha=0.35, label="Train/ID 범위")
    axes[0].set_xlabel("Poisson's Ratio ν")
    axes[0].set_ylabel("u Relative L2 Error (%)")
    axes[0].set_title("포아송비 ν: ID 보간 & OOD 외삽 오차")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    # Right: Bimaterial log10(E2/E1)
    b_all = b_res["id_pts"] + b_res["ood_pts"]
    ob = np.argsort(b_all)
    xb = np.array(b_all)[ob]
    yb = np.array(b_res["id_b_u"] + b_res["ood_b_u"])[ob] * 100.0
    yc = np.array(b_res["id_c_u"] + b_res["ood_c_u"])[ob] * 100.0
    axes[1].semilogy(xb, np.maximum(yb, 1e-6), "o-", label="Track B (1D C-HiDeNN)")
    axes[1].semilogy(xb, np.maximum(yc, 1e-6), "^:", label="Track C (4D A Priori, 0 snap)")
    axes[1].axvspan(-2.0, 0.0, color="#d9f0d3", alpha=0.35, label="Train/ID 범위")
    axes[1].set_xlabel("log10(E2 / E1)")
    axes[1].set_ylabel("u Relative L2 Error (%)")
    axes[1].set_title("2-영역 이종재료 강성비: ID & OOD 오차")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.suptitle(f"[H07] 1D 재료/물성 매개변수 사전학습 (Track B vs Track C, Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    id_p = p_res["id"]
    ood_p = p_res["ood"]
    i_mid = len(id_p["th"]) // 2
    o_hi = len(ood_p["th"]) - 1
    bi_id = b_res["id_raw_sample"]
    bi_ood = b_res["ood_raw_sample"]
    raw_comparisons = [
        make_raw_comparison_row(f"포아송비 ID ν={id_p['th'][i_mid]:.3f} |u|_max", "mm", "Track FEM", id_p["u_max_ref_mm"][i_mid], "Track B (C-HiDeNN 1D)", id_p["u_max_b_chi_mm"][i_mid], "국부 1D C-HiDeNN 패치 POD 보간 정합", fmt=".5f"),
        make_raw_comparison_row(f"포아송비 ID ν={id_p['th'][i_mid]:.3f} |u|_max", "mm", "Track FEM", id_p["u_max_ref_mm"][i_mid], "Track C (4D A Priori)", id_p["u_max_c_4d_mm"][i_mid], "스냅샷 0회 + 3M×3M 갤러킨 재투영 보정", fmt=".5f"),
        make_raw_comparison_row(f"포아송비 ID ν={id_p['th'][i_mid]:.3f} 컴플라이언스 C", "N·mm", "Track FEM", id_p["c_ref_Nmm"][i_mid], "Track B (C-HiDeNN 1D)", id_p["c_b_chi_Nmm"][i_mid], "7매듭 스냅샷 보간 정확도", fmt=".4f"),
        make_raw_comparison_row(f"포아송비 ID ν={id_p['th'][i_mid]:.3f} 컴플라이언스 C", "N·mm", "Track FEM", id_p["c_ref_Nmm"][i_mid], "Track C (4D A Priori)", id_p["c_c_4d_Nmm"][i_mid], "무데이터 아핀 4D 분리 해", fmt=".4f"),
        make_raw_comparison_row(f"포아송비 OOD ν={ood_p['th'][o_hi]:.2f} |u|_max", "mm", "Track FEM", ood_p["u_max_ref_mm"][o_hi], "Track B (C-HiDeNN 1D)", ood_p["u_max_b_chi_mm"][o_hi], "비압축성 근접 외삽 보간 오차", fmt=".5f"),
        make_raw_comparison_row(f"포아송비 OOD ν={ood_p['th'][o_hi]:.2f} |u|_max", "mm", "Track FEM", ood_p["u_max_ref_mm"][o_hi], "Track C (4D A Priori)", ood_p["u_max_c_4d_mm"][o_hi], "물리 약형식 직접 풀이에 따른 외삽 거동", fmt=".5f"),
        make_raw_comparison_row(f"이종재료 ID log10(α)={bi_id['la']:.2f} |u|_max", "mm", "Track FEM", bi_id["u_ref"], "Track B (C-HiDeNN 1D)", bi_id["u_b"], "고대비 이종재료 스냅샷 보간", fmt=".5f"),
        make_raw_comparison_row(f"이종재료 ID log10(α)={bi_id['la']:.2f} |u|_max", "mm", "Track FEM", bi_id["u_ref"], "Track C (4D A Priori)", bi_id["u_c"], "고대비 2영역 4D 분리 근사 한계", fmt=".5f"),
        make_raw_comparison_row(f"이종재료 OOD log10(α)={bi_ood['la']:.2f} C", "N·mm", "Track FEM", bi_ood["c_ref"], "Track B (C-HiDeNN 1D)", bi_ood["c_b"], "강성비 200배 외삽 오차", fmt=".3f"),
    ]

    payload = {
        "bench_id": "H07",
        "gate_status": gate_overall,
        "gate_track_b_poisson": gate_b,
        "gate_track_c_poisson": gate_c,
        "poisson_nu": p_res,
        "bimaterial": b_res,
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h07_param_1d_material_inn_td.json", payload)

    md_rows = [
        ["Poisson ν", "Track B (C-HiDeNN 1D)", f"{sb['t_offline_s']:.3f}s", f"{sb['t_online_3d_ms']:.3f} ms", f"{sb['speedup_3d']:.1f}×", f"{sb['n_be_3d']:.0f}", f"{sb['id_u_rel_l2_max']*100:.3f}%", f"{sb['ood_u_rel_l2_max']*100:.2f}%"],
        ["Poisson ν", "Track B (Lagrange)", f"{p_res['summary']['Track B (Lagrange)']['t_offline_s']:.3f}s", f"{p_res['summary']['Track B (Lagrange)']['t_online_3d_ms']:.3f} ms", f"{p_res['summary']['Track B (Lagrange)']['speedup_3d']:.1f}×", f"{p_res['summary']['Track B (Lagrange)']['n_be_3d']:.0f}", f"{p_res['summary']['Track B (Lagrange)']['id_u_rel_l2_max']*100:.3f}%", f"{p_res['summary']['Track B (Lagrange)']['ood_u_rel_l2_max']*100:.2f}%"],
        ["Poisson ν", "Track C (4D A Priori)", f"{sc['t_offline_s']:.3f}s", f"{sc['t_online_3d_ms']:.3f} ms", f"{sc['speedup_3d']:.1f}×", f"{sc['n_be_3d']:.0f}", f"{sc['id_u_rel_l2_max']*100:.3f}%", f"{sc['ood_u_rel_l2_max']*100:.2f}%"],
        ["Bimaterial", "Track B (C-HiDeNN 1D)", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['t_offline_s']:.3f}s", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['t_online_3d_ms']:.3f} ms", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['speedup_3d']:.1f}×", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['n_be_3d']:.0f}", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['id_u_rel_l2_max']*100:.3f}%", f"{b_res['summary']['Track B (C-HiDeNN 1D)']['ood_u_rel_l2_max']*100:.2f}%"],
        ["Bimaterial", "Track C (4D A Priori)", f"{b_res['summary']['Track C (4D A Priori)']['t_offline_s']:.3f}s", f"{b_res['summary']['Track C (4D A Priori)']['t_online_3d_ms']:.3f} ms", f"{b_res['summary']['Track C (4D A Priori)']['speedup_3d']:.1f}×", f"{b_res['summary']['Track C (4D A Priori)']['n_be_3d']:.0f}", f"{b_res['summary']['Track C (4D A Priori)']['id_u_rel_l2_max']*100:.3f}%", f"{b_res['summary']['Track C (4D A Priori)']['ood_u_rel_l2_max']*100:.2f}%"],
    ]
    md_path = save_stage0_markdown_report(
        output_dir / "h07_param_1d_material_inn_td.md",
        bench_id="H07",
        title="1D 재료/물성 매개변수 사전학습 (포아송비 ν · 이종재료 α)",
        subtitle="Track FEM 대비 Track B (Data-Driven 1D C-HiDeNN / Lagrange) vs Track C (Data-Free 4D A Priori)",
        gate_status=gate_overall,
        summary_lines=[
            f"포아송비 ν — `Track B (C-HiDeNN 1D)`: ID `{sb['id_u_rel_l2_max']*100:.3f}%`, OOD `{sb['ood_u_rel_l2_max']*100:.2f}%`, **`{sb['speedup_3d']:.0f}×`**, `N_be={sb['n_be_3d']:.0f}` (`{gate_b}`)",
            f"포아송비 ν — `Track C (4D A Priori, 스냅샷 0회)`: ID `{sc['id_u_rel_l2_max']*100:.3f}%`, OOD `{sc['ood_u_rel_l2_max']*100:.2f}%`, **`{sc['speedup_3d']:.0f}×`**, `N_be={sc['n_be_3d']:.0f}` (`{gate_c}`)",
            f"이종재료 `log10(E2/E1)` — `Track B` ID `{b_res['summary']['Track B (C-HiDeNN 1D)']['id_u_rel_l2_max']*100:.2f}%` vs `Track C` ID `{b_res['summary']['Track C (4D A Priori)']['id_u_rel_l2_max']*100:.2f}%`",
        ],
        table_headers=["파라미터", "트랙", "T_offline", "T_online(3D)", "Speedup", "N_be", "ID max L2", "OOD max L2"],
        table_rows=md_rows,
        figure_rel_paths=[("H07 포아송비 ν & 이종재료 ID/OOD 오차 비교", png_path.name)],
        notes=[
            "학습 매듭(`Θ_train`)·보간(`Θ_ID`)·외삽(`Θ_OOD`) 분할을 엄격히 분리해 데이터 누수를 차단했습니다.",
            "`Track C`는 Full FEM 스냅샷 0회로 4D 아핀 약형식을 직접 풀이하며, 비선형 극점 외삽(`ν=0.42~0.45`)에서는 잔차 게이트 보정이 권장됩니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h07()
    print(f"[H07] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
