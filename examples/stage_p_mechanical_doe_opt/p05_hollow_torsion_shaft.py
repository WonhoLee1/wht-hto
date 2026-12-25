"""Stage P — P05: Hollow Shaft Combined Torsion & Bending (Load Magnitude + Wall Thickness)."""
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
    smooth_sdf_density,
    von_mises_from_voigt,
)
from scipy.sparse.linalg import splu

from wht_hto import (
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    compute_element_von_mises_3d,
    predict_and_correct_pcg,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P05"
SLUG = "hollow_torsion_shaft"
TITLE = "중공 샤프트 복합하중 설계 (M_x · F_z · t_w)"
L0, W0, H0 = 240.0, 60.0, 60.0
E0, NU, RHO_MAT = 210_000.0, 0.30, 7.85e-9
NX, NY, NZ = 12, 6, 6


def _build_shaft(tw: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, rho_mat=RHO_MAT)
    yc, zc = 0.0, 0.0
    half_in_y = max(1.0, 0.5 * W0 - float(tw))
    half_in_z = max(1.0, 0.5 * H0 - float(tw))

    def _sdf(pts: np.ndarray) -> np.ndarray:
        # sdf <= 0 is SOLID (outer wall), sdf > 0 is VOID (inner hollow bore)
        return -np.maximum(np.abs(pts[:, 1] - yc) - half_in_y, np.abs(pts[:, 2] - zc) - half_in_z)

    rho = smooth_sdf_density(mesh, _sdf, width_mm=3.5, alpha_min=1e-3)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))

    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    dy_t = mesh.coords[tip, 1] - yc
    dz_t = mesh.coords[tip, 2] - zc
    j_sum = float(np.sum(dy_t**2 + dz_t**2))
    f_unit_m = np.zeros(mesh.n_dof, dtype=np.float64)
    f_unit_m[3 * tip + 1] = -1000.0 * dz_t / j_sum
    f_unit_m[3 * tip + 2] = +1000.0 * dy_t / j_sum
    f_unit_f = np.zeros(mesh.n_dof, dtype=np.float64)
    f_unit_f[3 * tip + 2] = -1.0 / len(tip)
    return mesh, rho, fd, f_unit_m, f_unit_f


def _twist_angle_deg(mesh: StructuredHexMesh3D, u: np.ndarray) -> float:
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    dy, dz = mesh.coords[tip, 1], mesh.coords[tip, 2]
    r2 = dy**2 + dz**2
    mask = r2 > 1e-6
    u_tan = (-dz[mask] * u[3 * tip[mask] + 1] + dy[mask] * u[3 * tip[mask] + 2]) / r2[mask]
    return float(abs(np.mean(u_tan)) * 180.0 / math.pi)


def _eval_unit_fem(tw: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mesh, rho, fd, fm, ff = _build_shaft(tw)
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    lu = splu(k[free][:, free].tocsc())
    um = np.zeros(mesh.n_dof, dtype=np.float64)
    uf = np.zeros(mesh.n_dof, dtype=np.float64)
    um[free] = lu.solve(fm[free])
    uf[free] = lu.solve(ff[free])
    return mesh, rho, fd, fm, ff, um, uf


def run_p05(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P05 hollow shaft combined loading DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("비틀림 토크", "M_x", "N·m", 40.0, 140.0, "물리 응력 중첩 (단위 토크)"),
        DesignVarSpec("굽힘 전단력", "F_z", "N", 400.0, 1400.0, "물리 응력 중첩 (단위 전단)"),
        DesignVarSpec("중공 벽두께", "t_w", "mm", 8.0, 20.0, "5매듭 (8~20 mm)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    tw_g = np.linspace(8.0, 20.0, 5, dtype=np.float64)

    # Identify outer solid core elements that remain solid across ALL t_w >= 8.0 mm
    mesh_min, rho_min, _, _, _ = _build_shaft(8.0)
    core_mask = rho_min.ravel() >= 0.50
    edofs = edofs_of_mesh(mesh_min)

    t0 = time.perf_counter()
    n_dof = mesh_min.n_dof
    n_core = int(np.sum(core_mask))
    snaps_um = np.zeros((len(tw_g), n_dof), dtype=np.float64)
    snaps_uf = np.zeros((len(tw_g), n_dof), dtype=np.float64)
    snaps_sm = np.zeros((len(tw_g), n_core * 6), dtype=np.float64)
    snaps_sf = np.zeros((len(tw_g), n_core * 6), dtype=np.float64)
    snaps_tw = np.zeros((len(tw_g), 2), dtype=np.float64)  # [twist_M, twist_F]
    snaps_u_m = np.zeros((len(tw_g), 1), dtype=np.float64)
    for i, tw in enumerate(tw_g):
        mesh, _rho, _fd, _fm, _ff, um, uf = _eval_unit_fem(float(tw))
        _, sm, _ = compute_element_von_mises_3d(mesh, um, edofs)
        _, sf, _ = compute_element_von_mises_3d(mesh, uf, edofs)
        snaps_um[i] = um
        snaps_uf[i] = uf
        snaps_sm[i] = sm[core_mask].ravel()
        snaps_sf[i] = sf[core_mask].ravel()
        snaps_tw[i] = [_twist_angle_deg(mesh, um), _twist_angle_deg(mesh, uf)]
        snaps_u_m[i, 0] = active_solid_max_disp(mesh, rho_min, um, 0.35)

    surr_um = INNTDParametricSurrogate().fit([tw_g], snaps_um, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_uf = INNTDParametricSurrogate().fit([tw_g], snaps_uf, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_sm = INNTDParametricSurrogate().fit([tw_g], snaps_sm, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_sf = INNTDParametricSurrogate().fit([tw_g], snaps_sf, max_spatial_modes=5, interp_kind="chidenn_1d")
    surr_tw = INNTDParametricSurrogate().fit([tw_g], snaps_tw, max_spatial_modes=2, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    def _eval_fem_combined(mx: float, fz: float, tw: float) -> dict[str, Any]:
        mesh, rho, fd, fm, ff, um, uf = _eval_unit_fem(tw)
        u = mx * um + fz * uf
        vm_all, _, _ = compute_element_von_mises_3d(mesh, u, edofs)
        vm_core = vm_all[core_mask]
        return {
            "mesh": mesh, "rho": rho, "fd": fd, "fg": mx * fm + fz * ff, "u": u,
            "u_max": active_solid_max_disp(mesh, rho, u, 0.35),
            "twist_deg": _twist_angle_deg(mesh, u),
            "vm_3d": (vm_all * core_mask).reshape(NX, NY, NZ),
            "vm_p99": float(np.percentile(vm_core, 99.0)),
            "mass_g": float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6),
        }

    def _eval_surr_vm_and_twist(mx: float, fz: float, tw: float) -> tuple[float, float]:
        sig_c = mx * surr_sm.predict([tw]).reshape(n_core, 6) + fz * surr_sf.predict([tw]).reshape(n_core, 6)
        vm_c = von_mises_from_voigt(sig_c)
        tw_c = surr_tw.predict([tw])
        return float(np.percentile(vm_c, 99.0)), float(abs(mx * tw_c[0] + fz * tw_c[1]))

    nom = _eval_fem_combined(90.0, 900.0, 12.0)
    sig_allow = float(nom["vm_p99"] * 1.15)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, use_chidenn=False)
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            mx, fz, tw = float(pt[0]), float(pt[1]), float(pt[2])
            tf0 = time.perf_counter()
            ref = _eval_fem_combined(mx, fz, tw)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            vm_raw, twist_pred = _eval_surr_vm_and_twist(mx, fz, tw)
            vm_pred = vm_raw
            u_pred_max = ref["u_max"]
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                u_raw = mx * surr_um.predict([tw]) + fz * surr_uf.predict([tw])
                u_raw[ref["fd"]] = 0.0
                pc_res = predict_and_correct_pcg(
                    lambda _mu, _u=u_raw: _u, [tw], td, E0 * ref["rho"], ref["fg"],
                    fixed_dofs=ref["fd"], residual_tol=1e-2, pcg_tol=1e-7, max_pcg_iter=800,
                )
                u_corr = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                vm_c_all, _, _ = compute_element_von_mises_3d(ref["mesh"], u_corr, edofs)
                vm_pred = float(np.percentile(vm_c_all[core_mask], 99.0))
                twist_pred = _twist_angle_deg(ref["mesh"], u_corr)
                u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_corr, 0.35)
                corrected = bool(pc_res.corrected)
                pcg_iters = int(pc_res.pcg_iters)
            else:
                u_est = mx * surr_um.predict([tw]) + fz * surr_uf.predict([tw])
                u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_est, 0.35)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[mx, fz, tw],
                ref_value=ref["vm_p99"], pred_value=vm_pred, raw_pred_value=vm_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"twist_ref": ref["twist_deg"], "twist_pred": twist_pred, "u_max_ref": ref["u_max"], "u_max_pred": u_pred_max, "pcg_iters": pcg_iters},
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
        mx, fz, tw = _to_phys(z)
        mesh, rho, _, _, _ = _build_shaft(tw)
        mass = float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6)
        load_idx = 0.5 * (mx / 100.0) + 0.5 * (fz / 1000.0)
        return (mass / m0) / max(load_idx, 1e-6)

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        mx, fz, tw = _to_phys(z)
        r = _eval_fem_combined(mx, fz, tw)
        return np.array([(sig_allow - r["vm_p99"]) / sig_allow, (mx - 90.0) / 100.0, (fz - 900.0) / 1000.0], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        mx, fz, tw = _to_phys(z)
        vp, _ = _eval_surr_vm_and_twist(mx, fz, tw)
        return np.array([(sig_allow * 0.99 - vp) / sig_allow, (mx - 90.0) / 100.0, (fz - 900.0) / 1000.0], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        mx, fz, tw = _to_phys(z)
        r = _eval_fem_combined(mx, fz, tw)
        ok = (r["vm_p99"] <= sig_allow * 1.01) and (mx >= 89.9) and (fz >= 899.0)
        return _obj(z), ok, {"vm_p99_mpa": r["vm_p99"], "twist_deg": r["twist_deg"], "mass_g": r["mass_g"]}

    z0 = (np.array([100.0, 1000.0, 15.0]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj, _cons_fem, _obj, _cons_surr, [(0.0, 1.0)] * 3, z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=2e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    fem_opt = _eval_fem_combined(*opt_res.x_fem)
    surr_opt = _eval_fem_combined(*opt_res.x_surr)

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["vm_raw"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 복합 σ_vM P99", "MPa", "FEM", worst_id["rec"].ref_value, "Track B(응력중첩)", worst_id["rec"].pred_value, "6성분 Voigt 선형 중첩 후 비선형 σ_vM", fmt=".3f"),
        make_raw_diff_row("ID 최악점 비틀림각 θ_x", "deg", "FEM", worst_id["rec"].extra["twist_ref"], "Track B(중첩)", worst_id["rec"].extra["twist_pred"], "1D t_w 5매듭 보간", fmt=".4f"),
        make_raw_diff_row("ID 최악점 처짐 u_max", "mm", "FEM", worst_id["rec"].extra["u_max_ref"], "Track B(중첩)", worst_id["rec"].extra["u_max_pred"], "활성 고체 절점 변위"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Raw)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["vm_raw"], "외삽 두께 미보정", fmt=".3f"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Track D)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track D", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정", fmt=".3f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 목적값 (Mass/하중지수)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "복합하중 최소 두께", fmt=".2f"),
        make_raw_diff_row("최적 복합 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], f"허용치 {sig_allow:.3f} MPa", fmt=".3f"),
        make_raw_diff_row("최적 비틀림각 θ_x", "deg", "Direct FEM", fem_opt["twist_deg"], "HiDeNN 검증", surr_opt["twist_deg"], "최종 FEM 재평가", fmt=".4f"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "전 t_w 범위에서 항상 고체인 외곽 벽 요소의 6성분 Voigt 응력 텐서(σ_M, σ_F)를 1D t_w 5매듭으로 사전 학습(오프라인 10회)했습니다.",
        "임의 (M_x, F_z, t_w)에서 선형 응력 중첩 후 비선형 von Mises 식을 직접 계산하여 공극 경계 불연속 점프를 원천 차단했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="σ_vM P99 (MPa)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], surr_opt["rho"] >= 0.50, surr_opt["vm_3d"],
            f"① 최적 중공 샤프트 σ_vM (t_w={opt_res.x_surr[2]:.1f} mm)", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B (6성분 응력 중첩 + 1D C-HiDeNN) + Track D (OOD)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="(Mass / M0) / (0.5*M_x/100 + 0.5*F_z/1000)",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, M_x >= 90 N·m, F_z >= 900 N",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["하중 크기", "치수"],
        track_label="Track B(응력중첩) + D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="(Mass / M0) / (0.5*M_x/100 + 0.5*F_z/1000)",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, M_x >= 90 N·m, F_z >= 900 N",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start, extra={"sig_allow_mpa": sig_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p05()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
