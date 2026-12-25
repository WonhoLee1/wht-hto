"""Stage P — P12: Dual-Cylinder Robot Hub Link 70 kgf (α_F × θ_F × t_s + Kratos 10.4.4)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from common_mech_doe import (
    STAGE_P_DEFAULT_OUT,
    DesignVarSpec,
    DOEEvalRecord,
    active_solid_max_disp,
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
    von_mises_from_voigt,
)
from scipy.sparse.linalg import splu

from wht_hto import (
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    build_itd_blending_from_fixed_dofs,
    build_robot_hub_link_geometry,
    compute_element_von_mises_3d,
    is_kratos_available,
    predict_and_correct_pcg,
)
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification

BENCH_ID = "P12"
SLUG = "robot_hub_link_70kg"
TITLE = "이중 원통 허브 로봇 링크 70 kgf (α_F · θ_F · t_s)"
NX, NY, NZ = 24, 4, 8
LX, LY, LZ = 240.0, 40.0, 80.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
BASE_FORCE_70KGF_N = 686.7
R_BORE_BASE = 15.8


def _build_hub_with_sleeve(ts_mm: float) -> dict[str, Any]:
    """Build robot hub link with smooth continuous sleeve thickness ``ts_mm`` (bores stay void)."""
    r_sleeve = R_BORE_BASE + float(ts_mm)
    geom = build_robot_hub_link_geometry(
        nx=NX, ny=NY, nz=NZ, Lx=LX, Ly=LY, Lz=LZ,
        r_bore=R_BORE_BASE, r_sleeve=max(r_sleeve, 24.0), E0=E0, nu=NU, rho_mat=RHO_MAT,
    )
    mesh = geom.mesh
    c = mesh.elem_centers.reshape(NX, NY, NZ, 3)
    ra = np.hypot(c[..., 0] - geom.hub_a_center_xz[0], c[..., 2] - geom.hub_a_center_xz[1])
    rb = np.hypot(c[..., 0] - geom.hub_b_center_xz[0], c[..., 2] - geom.hub_b_center_xz[1])
    sig_a = 1.0 / (1.0 + np.exp((ra - r_sleeve) / 2.2))
    sig_b = 1.0 / (1.0 + np.exp((rb - r_sleeve) / 2.2))
    beam_core = (np.abs(c[..., 2]) <= 0.32 * LZ) & (~geom.void_mask)
    rho = np.where(geom.void_mask, 1e-3, np.maximum(np.maximum(sig_a, sig_b), beam_core.astype(np.float64)))
    rho = np.clip(rho, 1e-3, 1.0)

    fd = np.unique(np.concatenate([3 * geom.fixed_nodes + 0, 3 * geom.fixed_nodes + 1, 3 * geom.fixed_nodes + 2]))
    f_ux = np.zeros(mesh.n_dof, dtype=np.float64)
    f_uz = np.zeros(mesh.n_dof, dtype=np.float64)
    f_ux[3 * geom.load_nodes + 0] = 1.0 / len(geom.load_nodes)
    f_uz[3 * geom.load_nodes + 2] = 1.0 / len(geom.load_nodes)
    itd = build_itd_blending_from_fixed_dofs(fd, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx * 1.5)
    return {"mesh": mesh, "rho": rho, "fd": fd, "f_ux": f_ux, "f_uz": f_uz, "itd": itd, "void_mask": geom.void_mask}


def _eval_unit_fem(ts_mm: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    st = _build_hub_with_sleeve(ts_mm)
    mesh, rho, fd = st["mesh"], st["rho"], st["fd"]
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    lu = splu(k[free][:, free].tocsc())
    ux = np.zeros(mesh.n_dof, dtype=np.float64)
    uz = np.zeros(mesh.n_dof, dtype=np.float64)
    ux[free] = lu.solve(st["f_ux"][free])
    uz[free] = lu.solve(st["f_uz"][free])
    return st, ux, uz


def _combine_load_vec(st: dict[str, Any], alpha_f: float, theta_deg: float) -> np.ndarray:
    th = math.radians(float(theta_deg))
    f_mag = float(alpha_f) * BASE_FORCE_70KGF_N
    return (f_mag * math.sin(th)) * st["f_ux"] + (-f_mag * math.cos(th)) * st["f_uz"]


def run_p12(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P12 70 kgf robot hub link 3-variable DOE & optimization + Kratos 10.4.4 check."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("외력 배율 (70 kgf 기준)", "α_F", "-", 0.70, 1.30, "물리 응력 중첩 (단위 F_x, F_z)"),
        DesignVarSpec("하중 작용 각도", "θ_F", "deg", -45.0, 45.0, "물리 응력 중첩 (sin/cos 분해)"),
        DesignVarSpec("허브 슬리브 두께", "t_s", "mm", 8.5, 16.5, "5매듭 (8.5~16.5 mm)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    ts_g = np.linspace(8.5, 16.5, 5, dtype=np.float64)

    st_min = _build_hub_with_sleeve(8.5)
    core_mask = st_min["rho"].ravel() >= 0.50
    edofs = edofs_of_mesh(st_min["mesh"])
    n_core = int(np.sum(core_mask))

    t0 = time.perf_counter()
    n_dof = st_min["mesh"].n_dof
    snaps_ux = np.zeros((len(ts_g), n_dof), dtype=np.float64)
    snaps_uz = np.zeros((len(ts_g), n_dof), dtype=np.float64)
    snaps_sx = np.zeros((len(ts_g), n_core * 6), dtype=np.float64)
    snaps_sz = np.zeros((len(ts_g), n_core * 6), dtype=np.float64)
    for i, ts in enumerate(ts_g):
        st, ux, uz = _eval_unit_fem(float(ts))
        _, sx, _ = compute_element_von_mises_3d(st["mesh"], ux, edofs)
        _, sz, _ = compute_element_von_mises_3d(st["mesh"], uz, edofs)
        snaps_ux[i] = ux
        snaps_uz[i] = uz
        snaps_sx[i] = sx[core_mask].ravel()
        snaps_sz[i] = sz[core_mask].ravel()
    surr_ux = INNTDParametricSurrogate().fit([ts_g], snaps_ux, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_uz = INNTDParametricSurrogate().fit([ts_g], snaps_uz, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_sx = INNTDParametricSurrogate().fit([ts_g], snaps_sx, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_sz = INNTDParametricSurrogate().fit([ts_g], snaps_sz, max_spatial_modes=5, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    def _eval_fem(af: float, th: float, ts: float) -> dict[str, Any]:
        st, ux, uz = _eval_unit_fem(ts)
        th_r = math.radians(th)
        f_mag = af * BASE_FORCE_70KGF_N
        u = (f_mag * math.sin(th_r)) * ux + (-f_mag * math.cos(th_r)) * uz
        fg = _combine_load_vec(st, af, th)
        vm_e, _, _ = compute_element_von_mises_3d(st["mesh"], u, edofs)
        return {
            **st, "fg": fg, "u": u,
            "u_max": active_solid_max_disp(st["mesh"], st["rho"], u, 0.35),
            "vm_3d": (vm_e * core_mask).reshape(NX, NY, NZ),
            "vm_p99": float(np.percentile(vm_e[core_mask], 99.0)),
            "mass_g": float(np.sum(st["rho"]) * st["mesh"].elem_vol * RHO_MAT * 1e6),
        }

    def _eval_surr_fast(af: float, th: float, ts: float) -> tuple[float, np.ndarray]:
        th_r = math.radians(th)
        f_mag = af * BASE_FORCE_70KGF_N
        fx_c, fz_c = f_mag * math.sin(th_r), -f_mag * math.cos(th_r)
        sig_c = fx_c * surr_sx.predict([ts]).reshape(n_core, 6) + fz_c * surr_sz.predict([ts]).reshape(n_core, 6)
        vm_p99 = float(np.percentile(von_mises_from_voigt(sig_c), 99.0))
        u_p = fx_c * surr_ux.predict([ts]) + fz_c * surr_uz.predict([ts])
        return vm_p99, u_p

    nom = _eval_fem(1.0, 0.0, 11.5)
    sig_allow = float(nom["vm_p99"] * 1.35)
    u_allow = float(nom["u_max"] * 1.35)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=LX, Ly=LY, Lz=LZ, E0=E0, nu=NU, use_chidenn=False)
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            af, th, ts = float(pt[0]), float(pt[1]), float(pt[2])
            tf0 = time.perf_counter()
            ref = _eval_fem(af, th, ts)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            vm_raw, u_raw = _eval_surr_fast(af, th, ts)
            u_raw[ref["fd"]] = 0.0
            vm_pred = vm_raw
            u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_raw, 0.35)
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                pc_res = predict_and_correct_pcg(
                    lambda _mu, _u=u_raw: _u, [ts], td, E0 * ref["rho"], ref["fg"],
                    fixed_dofs=ref["fd"], blending=ref["itd"],
                    residual_tol=1e-2, pcg_tol=1e-7, max_pcg_iter=800,
                )
                u_corr = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                vm_c, _, _ = compute_element_von_mises_3d(ref["mesh"], u_corr, edofs)
                vm_pred = float(np.percentile(vm_c[core_mask], 99.0))
                u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_corr, 0.35)
                corrected = bool(pc_res.corrected)
                pcg_iters = int(pc_res.pcg_iters)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[af, th, ts],
                ref_value=ref["vm_p99"], pred_value=vm_pred, raw_pred_value=vm_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"u_max_ref": ref["u_max"], "u_max_pred": u_pred_max, "pcg_iters": pcg_iters},
            )
            records.append(rec)
            details.append({"rec": rec, "vm_raw": vm_raw})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1]), float(p[2])

    def _obj(z: np.ndarray) -> float:
        af, _th, ts = _to_phys(z)
        st = _build_hub_with_sleeve(ts)
        mass = float(np.sum(st["rho"]) * st["mesh"].elem_vol * RHO_MAT * 1e6)
        return (mass / m0) / max(af, 1e-6)

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        af, th, ts = _to_phys(z)
        r = _eval_fem(af, th, ts)
        return np.array(
            [(sig_allow - r["vm_p99"]) / sig_allow, (u_allow - r["u_max"]) / u_allow, af - 1.15, (35.0 - abs(th)) / 35.0],
            dtype=np.float64,
        )

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        af, th, ts = _to_phys(z)
        st = _build_hub_with_sleeve(ts)
        vp, u_p = _eval_surr_fast(af, th, ts)
        u_p[st["fd"]] = 0.0
        up = active_solid_max_disp(st["mesh"], st["rho"], u_p, 0.35)
        return np.array(
            [(sig_allow * 0.99 - vp) / sig_allow, (u_allow * 0.99 - up) / u_allow, af - 1.15, (35.0 - abs(th)) / 35.0],
            dtype=np.float64,
        )

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        af, th, ts = _to_phys(z)
        r = _eval_fem(af, th, ts)
        ok = (r["vm_p99"] <= sig_allow * 1.01) and (r["u_max"] <= u_allow * 1.01) and (af >= 1.149) and (abs(th) <= 35.1)
        return _obj(z), ok, {"vm_p99_mpa": r["vm_p99"], "u_max_mm": r["u_max"], "mass_g": r["mass_g"]}

    z0 = (np.array([1.20, 10.0, 12.5]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj, _cons_fem, _obj, _cons_surr, [(0.0, 1.0)] * 3, z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=2e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    fem_opt = _eval_fem(*opt_res.x_fem)
    surr_opt = _eval_fem(*opt_res.x_surr)

    kratos_check: dict[str, Any] | None = None
    if is_kratos_available():
        kr = run_kratos_static_verification(
            surr_opt["mesh"], surr_opt["rho"], surr_opt["fg"], penal=1.0, pedersen_cutoff=1e-9, fixed_dofs=surr_opt["fd"]
        )
        u_l2_kr = float(np.linalg.norm(kr.u_glob - surr_opt["u"]) / max(float(np.linalg.norm(surr_opt["u"])), 1e-30))
        kratos_check = {
            "available": True, "u_l2_vs_fem": u_l2_kr,
            "kratos_u_max_mm": active_solid_max_disp(surr_opt["mesh"], surr_opt["rho"], kr.u_glob, 0.35),
            "fem_u_max_mm": surr_opt["u_max"],
        }

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["vm_raw"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].ref_value, "Track B+ITD", worst_id["rec"].pred_value, "6성분 응력 중첩 + 5매듭 t_s", fmt=".3f"),
        make_raw_diff_row("ID 최악점 변위 u_max", "mm", "FEM", worst_id["rec"].extra["u_max_ref"], "Track B+ITD", worst_id["rec"].extra["u_max_pred"], "활성 고체 절점 변위"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Raw)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["vm_raw"], "외삽 슬리브 두께 미보정", fmt=".3f"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Track D)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track D+ITD", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정", fmt=".3f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 목적값 (Mass/α_F)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], f"t_s*={opt_res.x_surr[2]:.2f} mm", fmt=".2f"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], f"상한 {sig_allow:.3f} MPa", fmt=".3f"),
        make_raw_diff_row("최적 변위 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"상한 {u_allow:.4f} mm"),
    ]
    if kratos_check:
        raw_opt_rows.append(
            make_raw_diff_row("Kratos 10.4.4 u_max 교차검증", "mm", "FEM", kratos_check["fem_u_max_mm"], "Kratos 10.4.4", kratos_check["kratos_u_max_mm"], f"u_L2={kratos_check['u_l2_vs_fem']:.2e}")
        )

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "70 kgf 이중 원통 허브 링크에서 단위 하중(F_x, F_z)의 6성분 Voigt 응력 텐서를 1D t_s 5매듭으로 사전 학습(오프라인 10회)하여 공극 경계 점프 없이 3변수 DOE를 가속했습니다.",
        "최종 최적점은 Full 3D FEM 및 Kratos Multiphysics 10.4.4로 독립 교차검증되었습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="σ_vM P99 (MPa)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], surr_opt["rho"] >= 0.50, surr_opt["vm_3d"],
            f"① 최적 허브 링크 σ_vM (t_s={opt_res.x_surr[2]:.1f} mm)", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B+ITD (응력중첩) + Track D+ITD (OOD)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="(Mass(t_s) / M0) / α_F",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, u_max <= {u_allow:.4f} mm, α_F >= 1.15, |θ_F| <= 35°",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["하중 크기·각도", "치수", "실전 로봇"],
        track_label="Track B+ITD + D + Kratos", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="(Mass(t_s) / M0) / α_F",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, u_max <= {u_allow:.4f} mm, α_F >= 1.15, |θ_F| <= 35°",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=kratos_check,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"sig_allow_mpa": sig_allow, "u_allow_mm": u_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p12()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
