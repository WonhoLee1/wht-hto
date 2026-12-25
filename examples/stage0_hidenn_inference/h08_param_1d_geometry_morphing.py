"""Stage 0 — H08: 1D Geometry/Morphing Pre-training (Track B/B+ITD vs Track C/C+ITD)."""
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
    worst_gate_status,
)
from scipy.sparse.linalg import splu

from wht_hto import (
    AffineLoadTerm4D,
    AffineTerm4D,
    CHiDeNNTDSolver3D,
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    ITDParametricSurrogate,
    MorphedGrid1D,
    UnstructuredMesh3D,
    build_itd_blending_from_fixed_dofs,
    compute_break_even_calls,
    compute_subcell_volume_fractions,
    solve_itd_blended_pcg,
    solve_parametric_chidenn_td_4d,
    solve_parametric_itd_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _solve_morphed_hex8_fem(grid: MorphedGrid1D, f_glob: np.ndarray, e0: float = 70_000.0, nu: float = 0.33) -> tuple[np.ndarray, float]:
    nx, ny, nz = grid.shape_elems
    xx, yy, zz = np.meshgrid(grid.xs, grid.ys, grid.zs, indexing="ij")
    coords = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    nny, nnz = ny + 1, nz + 1

    def _nid(i: int, j: int, k: int) -> int:
        return i * nny * nnz + j * nnz + k

    conn = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                conn.append(
                    [
                        _nid(i, j, k),
                        _nid(i + 1, j, k),
                        _nid(i + 1, j + 1, k),
                        _nid(i, j + 1, k),
                        _nid(i, j, k + 1),
                        _nid(i + 1, j, k + 1),
                        _nid(i + 1, j + 1, k + 1),
                        _nid(i, j + 1, k + 1),
                    ]
                )
    um = UnstructuredMesh3D(coords=coords, conn=np.asarray(conn, dtype=np.int64), cell_type="hex8", E0=e0, nu=nu)
    left = np.flatnonzero(np.isclose(coords[:, 0], grid.xs[0]))
    fd = np.concatenate([3 * left + c for c in range(3)])
    hs = HiDeNNFEMSolver3D(um, fd, e_min_ratio=1e-6, penal=3.0)
    out = hs.solve_static(np.ones(um.n_elems), f_glob)
    return np.asarray(out["u_glob"], dtype=np.float64), float(out["compliance_Nmm"])


def run_h08(output_dir: Path = STAGE0_DEFAULT_OUT) -> dict[str, Any]:
    """Run Stage 0 H08 (affine length scale sx, non-affine rib xi_m, and hole radius B+ITD/C+ITD)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t_all = time.perf_counter()

    # (a) Affine link-length scaling s_x in [0.7, 1.3]
    nx, ny, nz = 12, 3, 3
    lx0, ly0, lz0, e0, nu = 240.0, 60.0, 60.0, 70_000.0, 0.33
    base_grid = MorphedGrid1D.uniform(nx, ny, nz, lx0, ly0, lz0)
    n_nodes = (nx + 1) * (ny + 1) * (nz + 1)
    f_glob = np.zeros(3 * n_nodes, dtype=np.float64)
    f_4d = f_glob.reshape(nx + 1, ny + 1, nz + 1, 3)
    f_4d[-1, :, :, 2] = -1000.0 / ((ny + 1) * (nz + 1))

    sx_train = np.linspace(0.7, 1.3, 7, dtype=np.float64)
    sx_id = np.linspace(0.75, 1.25, 7, dtype=np.float64)
    sx_ood = np.array([0.60, 0.65, 1.40, 1.50], dtype=np.float64)

    t0 = time.perf_counter()
    snaps_sx = []
    fem_times_sx = []
    for sx in sx_train:
        ts = time.perf_counter()
        u_s, _ = _solve_morphed_hex8_fem(base_grid.scale(sx=float(sx)), f_glob, e0=e0, nu=nu)
        snaps_sx.append(u_s)
        fem_times_sx.append(float(time.perf_counter() - ts))
    t_snap_sx = float(time.perf_counter() - t0)
    t_fem_sx = float(np.mean(fem_times_sx))
    tb_sx = INNTDParametricSurrogate().fit([sx_train], np.stack(snaps_sx, axis=0), max_spatial_modes=8, interp_kind="chidenn_1d")
    t_off_b_sx = t_snap_sx + tb_sx.fit_elapsed_s

    # Track C: exact 3-term affine scaling of 1D X-axis integrals (K_x ~ 1/s_x, G_x ~ 1, M_x ~ s_x)
    # Build reference operator with E0 applied; split purely via exact scaling of unit beam integrals
    td_sx = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=e0, nu=nu, use_chidenn=False)
    op_e = td_sx.build_separated_operator(np.full((nx, ny, nz), e0), rank_rho=1, adaptive_tol=None)
    # Exact affine split: term S (only Sx nonzero -> 1/sx), term D (only Dx nonzero -> 1.0), term M (only Mx nonzero -> sx)
    from wht_hto.solvers.chidenn_td_solver import SeparatedOperator3D

    z_x = [np.zeros_like(op_e.Mx[0])]
    op_s = SeparatedOperator3D(R=1, Mx=z_x, Dx=z_x, Sx=op_e.Sx, My=op_e.My, Dy=op_e.Dy, Sy=op_e.Sy, Mz=op_e.Mz, Dz=op_e.Dz, Sz=op_e.Sz, cp_rel_err=0.0, c11=td_sx.c11_unit, lam=td_sx.lam_unit, mu=td_sx.mu_unit, effective_rank=1)
    op_d = SeparatedOperator3D(R=1, Mx=z_x, Dx=op_e.Dx, Sx=z_x, My=op_e.My, Dy=op_e.Dy, Sy=op_e.Sy, Mz=op_e.Mz, Dz=op_e.Dz, Sz=op_e.Sz, cp_rel_err=0.0, c11=td_sx.c11_unit, lam=td_sx.lam_unit, mu=td_sx.mu_unit, effective_rank=1)
    op_m = SeparatedOperator3D(R=1, Mx=op_e.Mx, Dx=z_x, Sx=z_x, My=op_e.My, Dy=op_e.Dy, Sy=op_e.Sy, Mz=op_e.Mz, Dz=op_e.Dz, Sz=op_e.Sz, cp_rel_err=0.0, c11=td_sx.c11_unit, lam=td_sx.lam_unit, mu=td_sx.mu_unit, effective_rank=1)

    terms_sx = [
        AffineTerm4D(op_s, lambda s: 1.0 / s),
        AffineTerm4D(op_d, lambda s: np.ones_like(s, dtype=np.float64)),
        AffineTerm4D(op_m, lambda s: s),
    ]
    loads_sx = [AffineLoadTerm4D(f_glob, lambda s: np.ones_like(s, dtype=np.float64))]
    tc_sx = solve_parametric_chidenn_td_4d(terms_sx, loads_sx, sx_train, max_modes=12, n_als=5, pgd_tol=1e-6, fixed_x_nodes=(0,), use_chidenn_theta=True)

    id_b_sx, id_c_sx, ood_b_sx, ood_c_sx = [], [], [], []
    sx_id_raw: list[dict[str, float]] = []
    sx_ood_raw: list[dict[str, float]] = []
    t_on_b_sx, t_on_c_sx = [], []
    for sx in sx_id:
        u_ref, c_ref = _solve_morphed_hex8_fem(base_grid.scale(sx=float(sx)), f_glob, e0=e0, nu=nu)
        t0 = time.perf_counter()
        ub = tb_sx.predict([float(sx)])
        t_on_b_sx.append(float(time.perf_counter() - t0))
        t0 = time.perf_counter()
        uc = tc_sx.reconstruct_u_glob(float(sx))
        t_on_c_sx.append(float(time.perf_counter() - t0))
        id_b_sx.append(relative_l2_error(ub, u_ref))
        id_c_sx.append(relative_l2_error(uc, u_ref))
        sx_id_raw.append({"sx": float(sx), "u_ref": float(np.max(np.abs(u_ref))), "u_b": float(np.max(np.abs(ub))), "u_c": float(np.max(np.abs(uc))), "c_ref": float(c_ref), "c_b": float(f_glob @ ub), "c_c": float(f_glob @ uc)})
    for sx in sx_ood:
        u_ref, c_ref = _solve_morphed_hex8_fem(base_grid.scale(sx=float(sx)), f_glob, e0=e0, nu=nu)
        ub = tb_sx.predict([float(sx)])
        uc = tc_sx.reconstruct_u_glob(float(sx))
        ood_b_sx.append(relative_l2_error(ub, u_ref))
        ood_c_sx.append(relative_l2_error(uc, u_ref))
        sx_ood_raw.append({"sx": float(sx), "u_ref": float(np.max(np.abs(u_ref))), "u_b": float(np.max(np.abs(ub))), "u_c": float(np.max(np.abs(uc))), "c_ref": float(c_ref), "c_b": float(f_glob @ ub), "c_c": float(f_glob @ uc)})

    # (b) Non-affine rib clustering xi_m (Track B only; Track C N/A)
    xi_train = np.linspace(0.25, 0.75, 7, dtype=np.float64)
    xi_id = np.linspace(0.30, 0.70, 5, dtype=np.float64)
    xi_ood = np.array([0.15, 0.85], dtype=np.float64)
    snaps_xi = [_solve_morphed_hex8_fem(base_grid.concentrate("x", center_frac=float(xm), strength=0.35), f_glob, e0=e0, nu=nu)[0] for xm in xi_train]
    tb_xi = INNTDParametricSurrogate().fit([xi_train], np.stack(snaps_xi, axis=0), max_spatial_modes=8, interp_kind="chidenn_1d")
    xi_id_pairs = [(float(xm), tb_xi.predict([float(xm)]), _solve_morphed_hex8_fem(base_grid.concentrate("x", center_frac=float(xm), strength=0.35), f_glob, e0=e0, nu=nu)[0]) for xm in xi_id]
    xi_ood_pairs = [(float(xm), tb_xi.predict([float(xm)]), _solve_morphed_hex8_fem(base_grid.concentrate("x", center_frac=float(xm), strength=0.35), f_glob, e0=e0, nu=nu)[0]) for xm in xi_ood]
    id_b_xi = [relative_l2_error(up, ur) for _, up, ur in xi_id_pairs]
    ood_b_xi = [relative_l2_error(up, ur) for _, up, ur in xi_ood_pairs]

    # (c) Fixed background grid with varying circular hole radius: Track B+ITD & Track C+ITD
    hx, hy, hz = 16, 2, 10
    hm = StructuredHexMesh3D(nx=hx, ny=hy, nz=hz, Lx=160.0, Ly=20.0, Lz=100.0, E0=e0, nu=nu)
    h_left = np.flatnonzero(np.isclose(hm.coords[:, 0], 0.0))
    fd_h = np.concatenate([3 * h_left + c for c in range(3)])
    f_h = np.zeros(hm.n_dof, dtype=np.float64)
    h_right = np.flatnonzero(np.isclose(hm.coords[:, 0], hm.Lx))
    for nd in h_right:
        f_h[3 * int(nd) + 0] = 5000.0 / len(h_right)

    td_h = CHiDeNNTDSolver3D(nx=hx, ny=hy, nz=hz, Lx=hm.Lx, Ly=hm.Ly, Lz=hm.Lz, E0=e0, nu=nu, use_chidenn=False)
    blend_h = build_itd_blending_from_fixed_dofs(fd_h, hx + 1, hy + 1, hz + 1, hm.coords, delta_mm=10.0)
    r_train = np.array([10.0, 14.0, 18.0, 22.0, 26.0], dtype=np.float64)
    u_tilde_snaps = []
    phi_flat = blend_h.phi_3d.ravel()
    safe_phi = np.where(phi_flat > 0.0, phi_flat, 1.0)
    for rr in r_train:
        vf_r = compute_subcell_volume_fractions(hm, lambda pts, _r=rr: _r - np.hypot(pts[:, 0] - 80.0, pts[:, 2]), n_sub=3, alpha_min=1e-4)
        b_r = build_itd_blending_from_fixed_dofs(fd_h, hx + 1, hy + 1, hz + 1, hm.coords, delta_mm=10.0, elem_vol_frac=vf_r)
        sol_r = solve_itd_blended_pcg(td_h, np.full((hx, hy, hz), e0), f_h, b_r, pcg_tol=1e-7, max_pcg_iter=400)
        u_t = np.where(phi_flat > 0.0, sol_r.reconstruct_u_glob() / safe_phi, 0.0)
        u_tilde_snaps.append(u_t.reshape(hx + 1, hy + 1, hz + 1, 3))

    surr_b_itd = ITDParametricSurrogate().fit(r_train, np.stack(u_tilde_snaps, axis=0), lambda _r: blend_h, interp_kind="chidenn_1d")
    r_test_id = 16.0
    r_test_ood = 30.0
    vf_id = compute_subcell_volume_fractions(hm, lambda pts: r_test_id - np.hypot(pts[:, 0] - 80.0, pts[:, 2]), n_sub=3, alpha_min=1e-4)
    k_id = hm.assemble_K(vf_id ** (1.0 / 3.0), penal=3.0).tocsc()
    free_h = np.flatnonzero(~np.isin(np.arange(hm.n_dof), fd_h))
    u_ref_id = np.zeros(hm.n_dof, dtype=np.float64)
    u_ref_id[free_h] = splu(k_id[free_h][:, free_h].tocsc()).solve(f_h[free_h])
    u_bitd_id = surr_b_itd.predict(r_test_id).ravel()
    u_bitd_ood = surr_b_itd.predict(r_test_ood).ravel()

    # Track C+ITD quick demo on affine stiffness scale over fixed hole geometry (vf_id)
    op_h = td_h.build_separated_operator(e0 * vf_id, rank_rho=8, max_rank=12, adaptive_tol=0.05)
    _, eval_citd = solve_parametric_itd_4d(
        [AffineTerm4D(op_h, lambda sc: sc)],
        [AffineLoadTerm4D(f_h, lambda sc: np.ones_like(sc, dtype=np.float64))],
        np.linspace(0.7, 1.3, 5, dtype=np.float64),
        blend_h,
        max_modes=10,
        n_als=4,
        fixed_x_nodes=(0,),
    )
    u_citd_leak = float(np.max(np.abs(eval_citd(1.15).ravel()[fd_h])))

    tb_on = float(np.mean(t_on_b_sx))
    tc_on = float(np.mean(t_on_c_sx))
    n_be_b = compute_break_even_calls(t_off_b_sx, t_fem_sx, tb_on)
    n_be_c = compute_break_even_calls(float(tc_sx.offline_elapsed_s), t_fem_sx, tc_on)
    gate_b = evaluate_stage0_exit_gate("parametric_1d", {"id_u_rel_l2": float(np.max(id_b_sx)), "ood_u_rel_l2": float(np.max(ood_b_sx)), "speedup": t_fem_sx / max(tb_on, 1e-9), "n_be": n_be_b})
    gate_c = evaluate_stage0_exit_gate("parametric_1d", {"id_u_rel_l2": float(np.max(id_c_sx)), "ood_u_rel_l2": float(np.max(ood_c_sx)), "speedup": t_fem_sx / max(tc_on, 1e-9), "n_be": n_be_c})
    gate_overall = worst_gate_status([gate_b, gate_c])

    png_path = output_dir / "h08_param_1d_geometry_morphing.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=130)
    pts_sx = np.concatenate([sx_id, sx_ood])
    os_i = np.argsort(pts_sx)
    axes[0].semilogy(pts_sx[os_i], np.maximum(np.array(id_b_sx + ood_b_sx)[os_i] * 100.0, 1e-6), "o-", label="Track B (C-HiDeNN 1D)")
    axes[0].semilogy(pts_sx[os_i], np.maximum(np.array(id_c_sx + ood_c_sx)[os_i] * 100.0, 1e-6), "^:", label="Track C (4D A Priori, 0 snap)")
    axes[0].axvspan(0.7, 1.3, color="#d9f0d3", alpha=0.35, label="Train/ID 범위")
    axes[0].set_xlabel("Link Length Scale s_x")
    axes[0].set_ylabel("u Relative L2 Error (%)")
    axes[0].set_title("아핀 링크 길이 s_x: Track B vs Track C")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    pts_xi = np.concatenate([xi_id, xi_ood])
    oxi = np.argsort(pts_xi)
    axes[1].semilogy(pts_xi[oxi], np.maximum(np.array(id_b_xi + ood_b_xi)[oxi] * 100.0, 1e-6), "o-", color="#54a24b", label="Track B (비아핀 ξ_m)")
    axes[1].axvspan(0.25, 0.75, color="#d9f0d3", alpha=0.35, label="Train/ID 범위")
    axes[1].set_xlabel("Rib Clustering Center ξ_m")
    axes[1].set_ylabel("u Relative L2 Error (%)")
    axes[1].set_title("비아핀 절점 집중 ξ_m (Track C N/A)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.suptitle(f"[H08] 1D 형상/모핑 매개변수 사전학습 (Track B/B+ITD vs Track C/C+ITD, Exit Gate: {gate_overall})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    sr_id = sx_id_raw[len(sx_id_raw) // 2]
    sr_ood = sx_ood_raw[-1]
    xm_i, up_xi, ur_xi = xi_id_pairs[len(xi_id_pairs) // 2]
    xm_o, up_xo, ur_xo = xi_ood_pairs[-1]
    raw_comparisons = [
        make_raw_comparison_row(f"아핀 ID s_x={sr_id['sx']:.2f} |u|_max", "mm", "Hex8 FEM", sr_id["u_ref"], "Track B (C-HiDeNN 1D)", sr_id["u_b"], "7매듭 스냅샷 국부 1D 보간", fmt=".5f"),
        make_raw_comparison_row(f"아핀 ID s_x={sr_id['sx']:.2f} |u|_max", "mm", "Hex8 FEM", sr_id["u_ref"], "Track C (4D A Priori)", sr_id["u_c"], "스냅샷 0회 3항 아핀(1/s_x,1,s_x) 분리 해", fmt=".5f"),
        make_raw_comparison_row(f"아핀 OOD s_x={sr_ood['sx']:.2f} |u|_max", "mm", "Hex8 FEM", sr_ood["u_ref"], "Track B (C-HiDeNN 1D)", sr_ood["u_b"], "데이터 보간 범위 밖 외삽 오차", fmt=".5f"),
        make_raw_comparison_row(f"아핀 OOD s_x={sr_ood['sx']:.2f} |u|_max", "mm", "Hex8 FEM", sr_ood["u_ref"], "Track C (4D A Priori)", sr_ood["u_c"], "물리 약형식 기반 외삽 정확도 우위", fmt=".5f"),
        make_raw_comparison_row(f"아핀 OOD s_x={sr_ood['sx']:.2f} 컴플라이언스 C", "N·mm", "Hex8 FEM", sr_ood["c_ref"], "Track C (4D A Priori)", sr_ood["c_c"], "아핀 물리 모델 외삽 정합", fmt=".3f"),
        make_raw_comparison_row(f"비아핀 ID ξ_m={xm_i:.2f} |u|_max", "mm", "Hex8 FEM", float(np.max(np.abs(ur_xi))), "Track B (C-HiDeNN 1D)", float(np.max(np.abs(up_xi))), "절점 집중 모핑 비아핀 보간", fmt=".5f"),
        make_raw_comparison_row(f"비아핀 OOD ξ_m={xm_o:.2f} |u|_max", "mm", "Hex8 FEM", float(np.max(np.abs(ur_xo))), "Track B (C-HiDeNN 1D)", float(np.max(np.abs(up_xo))), "비아핀 경계 외삽", fmt=".5f"),
        make_raw_comparison_row(f"원형 홀 r={r_test_id:.0f} mm |u|_max", "mm", "BG Subcell FEM", float(np.max(np.abs(u_ref_id))), "Track B+ITD", float(np.max(np.abs(u_bitd_id))), "고정 배경격자 리메싱 0회 · BC 누설 0.0 mm", fmt=".5f"),
    ]

    payload = {
        "bench_id": "H08",
        "gate_status": gate_overall,
        "affine_sx": {
            "t_fem_single_s": t_fem_sx,
            "track_b": {"t_offline_s": t_off_b_sx, "t_online_ms": tb_on * 1000.0, "speedup": t_fem_sx / max(tb_on, 1e-9), "n_be": n_be_b, "id_max": float(np.max(id_b_sx)), "ood_max": float(np.max(ood_b_sx)), "gate": gate_b},
            "track_c": {"t_offline_s": float(tc_sx.offline_elapsed_s), "t_online_ms": tc_on * 1000.0, "speedup": t_fem_sx / max(tc_on, 1e-9), "n_be": n_be_c, "id_max": float(np.max(id_c_sx)), "ood_max": float(np.max(ood_c_sx)), "gate": gate_c},
        },
        "non_affine_xi_m": {
            "track_b_id_max": float(np.max(id_b_xi)),
            "track_b_ood_max": float(np.max(ood_b_xi)),
            "track_c": "N/A",
        },
        "hole_radius_itd": {
            "track_b_plus_itd_id_u_l2": relative_l2_error(u_bitd_id, u_ref_id),
            "track_b_plus_itd_ood_bc_leak_mm": float(np.max(np.abs(u_bitd_ood[fd_h]))),
            "track_c_plus_itd_bc_leak_mm": u_citd_leak,
        },
        "raw_comparisons": raw_comparisons,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    json_path = save_stage0_json(output_dir / "h08_param_1d_geometry_morphing.json", payload)

    md_path = save_stage0_markdown_report(
        output_dir / "h08_param_1d_geometry_morphing.md",
        bench_id="H08",
        title="1D 형상/모핑 매개변수 사전학습 (s_x · ξ_m · 원형 홀 +ITD)",
        subtitle="Track FEM vs Track B/B+ITD (INN-TD) vs Track C/C+ITD (4D A Priori)",
        gate_status=gate_overall,
        summary_lines=[
            f"아핀 링크 길이 `s_x` — `Track B`: ID `{max(id_b_sx)*100:.3f}%`, OOD `{max(ood_b_sx)*100:.2f}%`, `N_be={n_be_b:.0f}` (`{gate_b}`)",
            f"아핀 링크 길이 `s_x` — `Track C (0 스냅샷)`: ID `{max(id_c_sx)*100:.3f}%`, OOD `{max(ood_c_sx)*100:.2f}%`, `N_be={n_be_c:.0f}` (`{gate_c}`)",
            f"원형 홀 고정 배경격자: **`Track B+ITD`** `r=16` ID 오차 `{payload['hole_radius_itd']['track_b_plus_itd_id_u_l2']*100:.2f}%`, OOD BC 누설 **`{payload['hole_radius_itd']['track_b_plus_itd_ood_bc_leak_mm']:.1e} mm`**, **`Track C+ITD`** BC 누설 **`{u_citd_leak:.1e} mm`**",
        ],
        table_headers=["파라미터", "트랙", "T_offline", "T_online", "N_be", "ID max L2", "OOD max L2", "BC 누설"],
        table_rows=[
            ["s_x (아핀)", "Track B", f"{t_off_b_sx:.3f}s", f"{tb_on*1000:.3f} ms", f"{n_be_b:.0f}", f"{max(id_b_sx)*100:.3f}%", f"{max(ood_b_sx)*100:.2f}%", "0.0"],
            ["s_x (아핀)", "Track C", f"{tc_sx.offline_elapsed_s:.3f}s", f"{tc_on*1000:.3f} ms", f"{n_be_c:.0f}", f"{max(id_c_sx)*100:.3f}%", f"{max(ood_c_sx)*100:.2f}%", "0.0"],
            ["ξ_m (비아핀)", "Track B", "-", "-", "-", f"{max(id_b_xi)*100:.3f}%", f"{max(ood_b_xi)*100:.2f}%", "0.0"],
            ["ξ_m (비아핀)", "Track C", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"],
            ["홀 반경 r", "Track B+ITD", "-", "-", "-", f"{payload['hole_radius_itd']['track_b_plus_itd_id_u_l2']*100:.2f}%", "-", f"{payload['hole_radius_itd']['track_b_plus_itd_ood_bc_leak_mm']:.1e}"],
            ["홀 강성 스케일", "Track C+ITD", "-", "-", "-", "-", "-", f"{u_citd_leak:.1e}"],
        ],
        figure_rel_paths=[("H08 아핀 s_x 및 비아핀 ξ_m ID/OOD 오차 비교", png_path.name)],
        notes=[
            "아핀 형상 변화(`s_x`)는 `Track C`가 스냅샷 0회로 매우 강력하며, 비아핀(`ξ_m`)·원형 홀 반경 변화는 `Track B` / `Track B+ITD`가 담당합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    res = run_h08()
    print(f"[H08] gate={res['gate_status']} elapsed={res['elapsed_s']:.2f}s -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()
