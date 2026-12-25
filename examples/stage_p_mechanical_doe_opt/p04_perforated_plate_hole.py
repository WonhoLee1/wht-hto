"""Stage P — P04: Perforated Tension Plate (0-Remesh Sub-Cell Hole + ITD)."""
from __future__ import annotations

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
)
from scipy.sparse.linalg import splu

from wht_hto import (
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    build_itd_blending_from_fixed_dofs,
    compute_element_von_mises_3d,
    predict_and_correct_pcg,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P04"
SLUG = "perforated_plate_hole"
TITLE = "원형 경량화 홀 인장판 (0-리메싱 서브-셀)"
L0, T0, W0 = 200.0, 12.0, 120.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
TENSION_FX = 12_000.0
NX, NY, NZ = 16, 2, 12


def _build_plate(r_hole: float, sz: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray, Any]:
    w_val = W0 * float(sz)
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=T0, Lz=w_val, E0=E0, nu=NU, rho_mat=RHO_MAT)
    cx, cz = 0.5 * L0, 0.0
    rh = float(r_hole)

    def _sdf(pts: np.ndarray) -> np.ndarray:
        # sdf <= 0 is SOLID (outside hole), sdf > 0 is VOID (inside hole)
        return rh - np.hypot(pts[:, 0] - cx, pts[:, 2] - cz)

    rho = smooth_sdf_density(mesh, _sdf, width_mm=3.5, alpha_min=1e-3)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    right = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * right + 0] = TENSION_FX / len(right)
    itd = build_itd_blending_from_fixed_dofs(fd, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx * 1.5)
    return mesh, rho, fd, fg, itd


def _mass_g(mesh: StructuredHexMesh3D, rho: np.ndarray) -> float:
    return float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6)


def _postprocess(mesh: StructuredHexMesh3D, rho: np.ndarray, sz: float, u: np.ndarray) -> dict[str, Any]:
    vm_e, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    solid = rho.ravel() >= 0.30
    sig_nom = TENSION_FX / (T0 * W0 * sz)
    w = np.maximum(rho.ravel(), 0.0)
    scale = max(float(np.max(vm_e * solid)), 1e-12)
    vm_pn = scale * ((float(np.sum(w * (vm_e / scale) ** 8.0)) / max(float(np.sum(w)), 1e-12)) ** (1.0 / 8.0))
    return {
        "u_max": active_solid_max_disp(mesh, rho, u, threshold=0.35),
        "vm_3d": (vm_e * solid).reshape(NX, NY, NZ),
        "vm_p99": float(vm_pn),
        "kt_p99": float(vm_pn) / sig_nom,
    }


def _eval_fem(r_hole: float, sz: float) -> dict[str, Any]:
    mesh, rho, fd, fg, itd = _build_plate(r_hole, sz)
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k[free][:, free].tocsc()).solve(fg[free])
    post = _postprocess(mesh, rho, sz, u)
    return {"mesh": mesh, "rho": rho, "fd": fd, "fg": fg, "itd": itd, "u": u, "mass_g": _mass_g(mesh, rho), **post}


def run_p04(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P04 perforated tension plate DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("홀 반경", "r_hole", "mm", 12.0, 32.0, "5매듭 (12~32 mm)"),
        DesignVarSpec("판 폭 스케일", "s_z", "-", 0.85, 1.20, "5매듭 (0.85~1.20)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    rh_g = np.linspace(12.0, 32.0, 5, dtype=np.float64)
    sz_g = np.linspace(0.85, 1.20, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps_u = np.zeros((5, 5, n_dof), dtype=np.float64)
    snaps_umax = np.zeros((5, 5, 1), dtype=np.float64)
    snaps_vm = np.zeros((5, 5, 1), dtype=np.float64)
    for i, rh in enumerate(rh_g):
        for j, sz in enumerate(sz_g):
            r = _eval_fem(float(rh), float(sz))
            snaps_u[i, j] = r["u"]
            snaps_umax[i, j, 0] = r["u_max"]
            snaps_vm[i, j, 0] = r["vm_p99"]
    surr_u = INNTDParametricSurrogate().fit([rh_g, sz_g], snaps_u, max_spatial_modes=12, interp_kind="chidenn_1d")
    surr_umax = INNTDParametricSurrogate().fit([rh_g, sz_g], snaps_umax, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    surr_vm = INNTDParametricSurrogate().fit([rh_g, sz_g], snaps_vm, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    nom = _eval_fem(20.0, 1.00)
    sig_allow = float(nom["vm_p99"] * 1.10)
    u_allow = float(nom["u_max"] * 1.05)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            rh, sz = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(rh, sz)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw_max = float(surr_umax.predict([rh, sz])[0])
            vm_raw = float(surr_vm.predict([rh, sz])[0])
            u_pred_max, vm_pred = u_raw_max, vm_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=T0, Lz=W0 * sz, E0=E0, nu=NU, use_chidenn=False)
                pc_res = predict_and_correct_pcg(
                    surr_u, [rh, sz], td, E0 * ref["rho"], ref["fg"],
                    fixed_dofs=ref["fd"], blending=ref["itd"],
                    residual_tol=1e-2, pcg_tol=1e-7, max_pcg_iter=800,
                )
                u_corr = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                post_c = _postprocess(ref["mesh"], ref["rho"], sz, u_corr)
                u_pred_max, vm_pred = post_c["u_max"], post_c["vm_p99"]
                corrected = bool(pc_res.corrected)
                pcg_iters = int(pc_res.pcg_iters)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            sig_nom = TENSION_FX / (T0 * W0 * sz)
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[rh, sz],
                ref_value=ref["u_max"], pred_value=u_pred_max, raw_pred_value=u_raw_max,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={
                    "vm_p99_ref": ref["vm_p99"], "vm_p99_pred": vm_pred, "vm_p99_raw": vm_raw,
                    "kt_ref": ref["kt_p99"], "kt_pred": vm_pred / sig_nom,
                    "mass_g": ref["mass_g"], "pcg_iters": pcg_iters,
                },
            )
            records.append(rec)
            details.append({"rec": rec, "u_raw_max": u_raw_max})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj(z: np.ndarray) -> float:
        rh, sz = _to_phys(z)
        mesh, rho, _, _, _ = _build_plate(rh, sz)
        return _mass_g(mesh, rho) / m0

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        r = _eval_fem(*_to_phys(z))
        return np.array([(sig_allow - r["vm_p99"]) / sig_allow, (u_allow - r["u_max"]) / u_allow], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        rh, sz = _to_phys(z)
        up = float(surr_umax.predict([rh, sz])[0])
        vp = float(surr_vm.predict([rh, sz])[0])
        return np.array([(sig_allow * 0.99 - vp) / sig_allow, (u_allow * 0.99 - up) / u_allow], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(*_to_phys(z))
        ok = (r["vm_p99"] <= sig_allow * 1.01) and (r["u_max"] <= u_allow * 1.01)
        return r["mass_g"] / m0, ok, {"vm_p99_mpa": r["vm_p99"], "u_max_mm": r["u_max"], "kt_p99": r["kt_p99"], "mass_g": r["mass_g"]}

    z0 = (np.array([18.0, 1.05]) - lo) / span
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
        make_raw_diff_row("ID 최악점 연신 변위 u_max", "mm", "FEM", worst_id["rec"].ref_value, "Track B+ITD", worst_id["rec"].pred_value, "활성 고체 절점(ρ≥0.35)"),
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].extra["vm_p99_ref"], "Track B+ITD", worst_id["rec"].extra["vm_p99_pred"], "고체 요소(ρ≥0.50) 5×5 매듭", fmt=".3f"),
        make_raw_diff_row("ID 최악점 응력집중계수 K_t", "-", "FEM", worst_id["rec"].extra["kt_ref"], "Track B+ITD", worst_id["rec"].extra["kt_pred"], "σ_vM P99 / σ_nom", fmt=".3f"),
        make_raw_diff_row("OOD 코너 u_max (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["u_raw_max"], "외삽 코너 미보정"),
        make_raw_diff_row("OOD 코너 u_max (Track D+ITD)", "mm", "FEM", rep_ood["rec"].ref_value, "Track D+ITD", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "경량화 홀 반경 최적화", fmt=".2f"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], f"허용치 {sig_allow:.3f} MPa", fmt=".3f"),
        make_raw_diff_row("최적 변위 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"허용치 {u_allow:.4f} mm"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "고정 배경격자(16×2×12, alpha_min=1e-3)에서 원형 홀 반경 r_hole 변경 시 리메싱 0회로 활성 고체 절점·요소 응답을 평가했습니다.",
        f"최적 설계는 응력 허용치({sig_allow:.3f} MPa)와 변위 허용치({u_allow:.4f} mm)를 동시에 만족하는 r*={opt_res.x_surr[0]:.2f} mm, s_z*={opt_res.x_surr[1]:.3f}입니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="u_max (mm)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], surr_opt["rho"] >= 0.50, surr_opt["vm_3d"],
            f"① 최적 홀 인장판 σ_vM (r={opt_res.x_surr[0]:.1f} mm)", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B+ITD + Track D+ITD (OOD)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 질량 Mass(r_hole, s_z) / Mass_nom",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, u_max <= {u_allow:.4f} mm",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["치수", "0-리메싱"],
        track_label="Track B+ITD + D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 질량 Mass(r_hole, s_z) / Mass_nom",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, u_max <= {u_allow:.4f} mm",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"sig_allow_mpa": sig_allow, "u_allow_mm": u_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p04()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
