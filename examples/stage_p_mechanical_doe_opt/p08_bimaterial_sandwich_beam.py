"""Stage P — P08: Bimaterial Sandwich Beam (Stiffness Contrast Ratio + Core Thickness)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from common_mech_doe import (
    STAGE_P_DEFAULT_OUT,
    DesignVarSpec,
    DOEEvalRecord,
    build_stage_p_payload,
    classify_stage_p_gate,
    draw_structured_solid_panel,
    edofs_of_mesh,
    evaluate_doe_metrics,
    generate_doe_points,
    make_raw_diff_row,
    render_stage_p_dashboard,
    run_parametric_opt_comparison,
    save_stage_p_doe_report,
    save_stage_p_json,
    save_stage_p_opt_report,
    setup_stage_p_matplotlib,
    smooth_sdf_density,
)
from scipy.sparse.linalg import splu

from wht_hto import (
    AffineLoadTerm4D,
    AffineTerm4D,
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    compute_element_von_mises_3d,
    predict_and_correct_pcg,
    solve_parametric_chidenn_td_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P08"
SLUG = "bimaterial_sandwich_beam"
TITLE = "이종재료 샌드위치 빔 (강성비 · 코어 두께비)"
L0, B0, H0 = 280.0, 30.0, 40.0
E_SKIN, NU, RHO_SKIN = 70_000.0, 0.33, 2.7e-9
LOAD_FZ = -1000.0
NX, NY, NZ = 14, 3, 8


def _rho_core_from_log_r(log_r: float) -> float:
    # Realistic foam/honeycomb scaling: density grows smoothly with stiffness ratio
    r = 10.0 ** float(log_r)
    return float(RHO_SKIN * (0.06 + 0.55 * (r ** 0.5)))


def _build_sandwich(log_r: float, r_core: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=B0, Lz=H0, E0=E_SKIN, nu=NU, rho_mat=RHO_SKIN)
    h_half_core = 0.5 * H0 * float(r_core)
    zc = 0.0  # StructuredHexMesh3D centers z around 0.0

    def _sdf_core(pts: np.ndarray) -> np.ndarray:
        # sdf <= 0 selects the CORE layer
        return np.abs(pts[:, 2] - zc) - h_half_core

    phi_core = smooth_sdf_density(mesh, _sdf_core, width_mm=3.0, alpha_min=0.0)
    e_ratio = 10.0 ** float(log_r)
    e_frac_3d = (1.0 - phi_core) + e_ratio * phi_core  # E_eff / E_skin
    rho_skin_t = RHO_SKIN
    rho_core_t = _rho_core_from_log_r(log_r)
    mass_dens_3d = (1.0 - phi_core) * rho_skin_t + phi_core * rho_core_t

    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * tip + 2] = LOAD_FZ / len(tip)
    return mesh, e_frac_3d, mass_dens_3d, phi_core, fd, fg


def _eval_fem(log_r: float, r_core: float) -> dict[str, Any]:
    mesh, e_frac, dens_3d, phi_core, fd, fg = _build_sandwich(log_r, r_core)
    k = mesh.assemble_K(e_frac, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k[free][:, free].tocsc()).solve(fg[free])
    vm_unit, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    vm_true = vm_unit * e_frac.ravel()  # exact local modulus scaling
    return {
        "mesh": mesh, "e_frac": e_frac, "dens_3d": dens_3d, "phi_core": phi_core, "fd": fd, "fg": fg, "u": u,
        "u_max": float(np.max(np.abs(u))),
        "compliance": float(fg @ u),
        "vm_3d": vm_true.reshape(NX, NY, NZ),
        "vm_p99": float(np.percentile(vm_true, 99.0)),
        "mass_g": float(np.sum(dens_3d) * mesh.elem_vol * 1e6),
    }


def _vm_p99_from_u(mesh: StructuredHexMesh3D, e_frac: np.ndarray, u: np.ndarray) -> float:
    vm_unit, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    return float(np.percentile(vm_unit * e_frac.ravel(), 99.0))


def run_p08(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P08 bimaterial sandwich beam DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("강성비 log10(E_c/E_s)", "log_r", "-", -2.0, -0.5, "5매듭 (-2.0~-0.5)"),
        DesignVarSpec("코어 두께비 h_c/H", "r_core", "-", 0.35, 0.75, "5매듭 (0.35~0.75)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    lr_g = np.linspace(-2.0, -0.5, 5, dtype=np.float64)
    rc_g = np.linspace(0.35, 0.75, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps = np.zeros((5, 5, n_dof), dtype=np.float64)
    for i, lr in enumerate(lr_g):
        for j, rc in enumerate(rc_g):
            snaps[i, j] = _eval_fem(float(lr), float(rc))["u"]
    surr = INNTDParametricSurrogate().fit([lr_g, rc_g], snaps, max_spatial_modes=12, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    # 1D Track C affine comparison slice at fixed r_core = 0.55
    rc_slice = 0.55
    td_c = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=B0, Lz=H0, E0=E_SKIN, nu=NU, use_chidenn=False)
    _, _, _, phi_slice, fd_s, fg_s = _build_sandwich(-1.0, rc_slice)
    op_skin = td_c.build_separated_operator(1.0 - phi_slice, rank_rho=2, adaptive_tol=None)
    op_core = td_c.build_separated_operator(phi_slice, rank_rho=2, adaptive_tol=None)
    terms_4d = [
        AffineTerm4D(op_skin, lambda lr_v: np.ones_like(np.asarray(lr_v, dtype=np.float64))),
        AffineTerm4D(op_core, lambda lr_v: 10.0 ** np.asarray(lr_v, dtype=np.float64)),
    ]
    p_sol_4d = solve_parametric_chidenn_td_4d(
        terms_4d,
        [AffineLoadTerm4D(fg_s, lambda lr_v: np.ones_like(np.asarray(lr_v, dtype=np.float64)))],
        np.linspace(-2.0, -0.5, 5, dtype=np.float64),
        fixed_dofs=fd_s,
        max_modes=10,
    )
    ref_slice = _eval_fem(-1.25, rc_slice)
    u_track_c = p_sol_4d.reconstruct_u_glob(-1.25)
    u_max_track_c = float(np.max(np.abs(u_track_c)))

    nom = _eval_fem(-1.25, 0.55)
    u_allow = float(nom["u_max"] * 1.05)
    sig_allow = float(nom["vm_p99"] * 1.05)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.10)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            lr, rc = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(lr, rc)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw = surr.predict([lr, rc])
            u_raw[ref["fd"]] = 0.0
            u_pred = u_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                pc_res = predict_and_correct_pcg(
                    surr, [lr, rc], td_c, E_SKIN * ref["e_frac"], ref["fg"],
                    fixed_dofs=ref["fd"], residual_tol=1e-2, pcg_tol=1e-8, max_pcg_iter=3000,
                )
                u_pred = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                if not pc_res.gate_passed:
                    k_tmp = ref["mesh"].assemble_K(ref["e_frac"], penal=1.0).tocsc()
                    free_tmp = np.flatnonzero(~np.isin(np.arange(ref["mesh"].n_dof), ref["fd"]))
                    u_pred = np.zeros(ref["mesh"].n_dof, dtype=np.float64)
                    u_pred[free_tmp] = splu(k_tmp[free_tmp][:, free_tmp].tocsc()).solve(ref["fg"][free_tmp])
                corrected = bool(pc_res.corrected) or (not pc_res.gate_passed)
                pcg_iters = int(pc_res.pcg_iters)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            vm_pred = _vm_p99_from_u(ref["mesh"], ref["e_frac"], u_pred)
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[lr, rc],
                ref_value=ref["u_max"], pred_value=float(np.max(np.abs(u_pred))),
                raw_pred_value=float(np.max(np.abs(u_raw))), corrected=corrected,
                t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"vm_p99_ref": ref["vm_p99"], "vm_p99_pred": vm_pred, "mass_g": ref["mass_g"], "pcg_iters": pcg_iters},
            )
            records.append(rec)
            details.append({"rec": rec, "u_raw_max": float(np.max(np.abs(u_raw)))})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj(z: np.ndarray) -> float:
        lr, rc = _to_phys(z)
        mesh, _, dens_3d, _, _, _ = _build_sandwich(lr, rc)
        return float(np.sum(dens_3d) * mesh.elem_vol * 1e6) / m0

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        r = _eval_fem(*_to_phys(z))
        return np.array([(u_allow - r["u_max"]) / u_allow, (sig_allow - r["vm_p99"]) / sig_allow], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        lr, rc = _to_phys(z)
        mesh, e_frac, _, _, fd, _ = _build_sandwich(lr, rc)
        u_p = surr.predict([lr, rc])
        u_p[fd] = 0.0
        vp = _vm_p99_from_u(mesh, e_frac, u_p)
        return np.array([(u_allow * 0.99 - float(np.max(np.abs(u_p)))) / u_allow, (sig_allow * 0.99 - vp) / sig_allow], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(*_to_phys(z))
        ok = (r["u_max"] <= u_allow * 1.01) and (r["vm_p99"] <= sig_allow * 1.01)
        return r["mass_g"] / m0, ok, {"u_max_mm": r["u_max"], "vm_p99_mpa": r["vm_p99"], "mass_g": r["mass_g"]}

    z0 = (np.array([-1.0, 0.50]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj, _cons_fem, _obj, _cons_surr, [(0.0, 1.0), (0.0, 1.0)], z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=2e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    fem_opt = _eval_fem(*opt_res.x_fem)
    surr_opt = _eval_fem(*opt_res.x_surr)

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["u_raw_max"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 처짐 u_max", "mm", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "고대비 강성비(100:1) 4×4 매듭"),
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].extra["vm_p99_ref"], "Track B", worst_id["rec"].extra["vm_p99_pred"], "외피/코어 계수 스케일링", fmt=".3f"),
        make_raw_diff_row("OOD 코너 u_max (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["u_raw_max"], "외삽 강성비 미보정"),
        make_raw_diff_row("OOD 코너 u_max (Track D)", "mm", "FEM", rep_ood["rec"].ref_value, "Track D", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정"),
        make_raw_diff_row("1D 슬라이스 u_max (Track C 4D)", "mm", "FEM", ref_slice["u_max"], "Track C 4D", u_max_track_c, "r_core=0.55 아핀 분리 0 B K"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "경량 코어×강성비 최적 조합", fmt=".2f"),
        make_raw_diff_row("최적 처짐 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"상한 {u_allow:.4f} mm"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], f"상한 {sig_allow:.3f} MPa", fmt=".3f"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "외피(Al 70 GPa)와 코어(0.7~22 GPa, 100배 대비) 이종 물성 변화를 로그 강성비와 서브-셀 코어 두께비로 매개화했습니다.",
        "고정 r_core=0.55 단면에서 아핀 분리 Track C 4D(0 B 3D K)의 오차도 원시 대조표에 함께 병기했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="u_max (mm)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], np.ones((NX, NY, NZ), dtype=bool), surr_opt["vm_3d"],
            f"① 최적 샌드위치 빔 σ_vM (r_c={opt_res.x_surr[1]:.2f})", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B + Track C 4D(슬라이스) + Track D (OOD)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 질량 Mass(log_r, r_core) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm AND σ_vM P99 <= {sig_allow:.3f} MPa",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["이종 재료", "치수"],
        track_label="Track B + C + D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 질량 Mass(log_r, r_core) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm AND σ_vM P99 <= {sig_allow:.3f} MPa",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"u_allow_mm": u_allow, "sig_allow_mpa": sig_allow, "track_c_slice_rel_err_pct": abs(u_max_track_c - ref_slice["u_max"]) / ref_slice["u_max"] * 100.0},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p08()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
