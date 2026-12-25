"""Stage P — P01: Tapered Cantilever Sizing & Shape Morphing (DOE + Optimization)."""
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
    build_stage_p_payload,
    classify_stage_p_gate,
    draw_unstructured_hex8_panel,
    evaluate_doe_metrics,
    generate_doe_points,
    make_raw_diff_row,
    render_stage_p_dashboard,
    run_parametric_opt_comparison,
    save_stage_p_doe_report,
    save_stage_p_json,
    save_stage_p_opt_report,
    setup_stage_p_matplotlib,
    solve_unstructured_static_fem,
    solve_unstructured_track_d,
)

from wht_hto import (
    INNTDParametricSurrogate,
    PODReducedOrderModel,
    UnstructuredMesh3D,
    is_kratos_available,
    run_kratos_unstructured_static_verification,
)

BENCH_ID = "P01"
SLUG = "cantilever_sizing"
TITLE = "테이퍼 외팔보 사이징 (형상 모핑)"
L0, B0, H0 = 240.0, 30.0, 48.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
TIP_FORCE_Z = -1000.0
NX, NY, NZ = 10, 3, 4


def _build_tapered_hex8(sx: float, sz: float, beta: float) -> tuple[UnstructuredMesh3D, np.ndarray, np.ndarray]:
    """Build a body-fitted tapered 3D Hex8 cantilever mesh with tip downward load."""
    lx = L0 * float(sx)
    h_root = H0 * float(sz)
    b_val = float(beta)
    xs = np.linspace(0.0, lx, NX + 1, dtype=np.float64)
    ys = np.linspace(0.0, B0, NY + 1, dtype=np.float64)
    xis = np.linspace(0.0, 1.0, NZ + 1, dtype=np.float64)

    nny, nnz = NY + 1, NZ + 1

    def _nid(i: int, j: int, k: int) -> int:
        return (i * nny + j) * nnz + k

    coords = np.zeros(((NX + 1) * nny * nnz, 3), dtype=np.float64)
    for i, xv in enumerate(xs):
        frac = xv / lx
        h_loc = h_root * (1.0 - (1.0 - b_val) * frac)
        z_bot = 0.5 * (h_root - h_loc)
        for j, yv in enumerate(ys):
            for k, kv in enumerate(xis):
                nid = _nid(i, j, k)
                coords[nid, 0] = xv
                coords[nid, 1] = yv
                coords[nid, 2] = z_bot + kv * h_loc

    conn = np.zeros((NX * NY * NZ, 8), dtype=np.int64)
    e = 0
    for i in range(NX):
        for j in range(NY):
            for k in range(NZ):
                conn[e] = [
                    _nid(i, j, k),
                    _nid(i + 1, j, k),
                    _nid(i + 1, j + 1, k),
                    _nid(i, j + 1, k),
                    _nid(i, j, k + 1),
                    _nid(i + 1, j, k + 1),
                    _nid(i + 1, j + 1, k + 1),
                    _nid(i, j + 1, k + 1),
                ]
                e += 1
    um = UnstructuredMesh3D(coords, conn, "hex8", E0=E0, nu=NU, rho_mat=RHO_MAT)
    left = np.flatnonzero(np.isclose(coords[:, 0], 0.0, atol=1e-9))
    fixed_dofs = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    tip = np.flatnonzero(np.isclose(coords[:, 0], lx, atol=1e-9))
    f_glob = np.zeros(um.n_dof, dtype=np.float64)
    f_glob[3 * tip + 2] = TIP_FORCE_Z / len(tip)
    return um, fixed_dofs, f_glob


def _mass_g(sx: float, sz: float, beta: float) -> float:
    vol_mm3 = (L0 * sx) * B0 * (H0 * sz) * 0.5 * (1.0 + beta)
    return float(vol_mm3 * RHO_MAT * 1e6)


def _eval_fem(sx: float, sz: float, beta: float) -> dict[str, Any]:
    um, fd, fg = _build_tapered_hex8(sx, sz, beta)
    u, comp, fem = solve_unstructured_static_fem(um, fg, fd)
    vm = fem.compute_element_von_mises(np.ones(um.n_elems, dtype=np.float64), u)
    return {
        "um": um,
        "fd": fd,
        "fg": fg,
        "u": u,
        "u_max": float(np.max(np.abs(u))),
        "compliance": comp,
        "vm": vm,
        "vm_p99": float(np.percentile(vm, 99.0)),
        "mass_g": _mass_g(sx, sz, beta),
    }


def _vm_from_u(um: UnstructuredMesh3D, fd: np.ndarray, u: np.ndarray) -> np.ndarray:
    from wht_hto import HiDeNNFEMSolver3D

    fem = HiDeNNFEMSolver3D(um, fd, e_min_ratio=1e-6, penal=1.0)
    return fem.compute_element_von_mises(np.ones(um.n_elems, dtype=np.float64), u)


def run_p01(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P01 tapered cantilever DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("길이 스케일", "s_x", "-", 0.85, 1.15, "3매듭 (0.85, 1.00, 1.15)"),
        DesignVarSpec("근단 높이 스케일", "s_z", "-", 0.80, 1.20, "4매듭 (0.80~1.20)"),
        DesignVarSpec("끝단 테이퍼비", "β_taper", "-", 0.55, 1.00, "3매듭 (0.55, 0.775, 1.00)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    sx_g = np.linspace(0.85, 1.15, 3, dtype=np.float64)
    sz_g = np.linspace(0.80, 1.20, 4, dtype=np.float64)
    bt_g = np.linspace(0.55, 1.00, 3, dtype=np.float64)

    t0 = time.perf_counter()
    snaps = np.zeros((3, 4, 3, (NX + 1) * (NY + 1) * (NZ + 1) * 3), dtype=np.float64)
    for i, sx in enumerate(sx_g):
        for j, sz in enumerate(sz_g):
            for k, bt in enumerate(bt_g):
                snaps[i, j, k] = _eval_fem(float(sx), float(sz), float(bt))["u"]
    surr = INNTDParametricSurrogate().fit(
        [sx_g, sz_g, bt_g], snaps, max_spatial_modes=12, interp_kind="chidenn_1d"
    )
    t_offline_s = float(time.perf_counter() - t0)
    assert surr.pod is not None and surr.pod.basis is not None
    pod_basis = surr.pod.basis

    # Nominal reference for constraint & Kratos spot check
    nom = _eval_fem(1.0, 1.0, 0.80)
    u_allow = float(nom["u_max"] * 0.90)

    # Track E (POD-Galerkin) spot comparison on an unseen interior point
    e_pt = (1.07, 1.11, 0.67)
    e_ref = _eval_fem(*e_pt)
    e_pod = PODReducedOrderModel().fit(snaps.reshape(-1, snaps.shape[-1]), max_modes=12)
    e_k = _build_tapered_hex8(*e_pt)
    from wht_hto import HiDeNNFEMSolver3D

    e_fem_obj = HiDeNNFEMSolver3D(e_k[0], e_k[1], e_min_ratio=1e-6, penal=1.0)
    u_track_e = e_pod.solve_galerkin(e_fem_obj.assemble_K(np.ones(e_k[0].n_elems)), e_k[2])
    u_max_track_e = float(np.max(np.abs(u_track_e)))

    # DOE: 12 ID + 8 OOD corners
    id_pts, ood_pts = generate_doe_points(bounds, n_id=12, include_ood=True, ood_margin_frac=0.10)
    records: list[DOEEvalRecord] = []
    raw_doe_details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            sx, sz, bt = float(pt[0]), float(pt[1]), float(pt[2])
            tf0 = time.perf_counter()
            ref = _eval_fem(sx, sz, bt)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw = surr.predict([sx, sz, bt])
            u_pred = u_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                u_pred, _rb, _ra, corrected, pcg_iters = solve_unstructured_track_d(
                    ref["um"], ref["fg"], ref["fd"], u_raw, pod_basis=pod_basis, res_tol=1e-2
                )
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            u_ref_max = ref["u_max"]
            u_raw_max = float(np.max(np.abs(u_raw)))
            u_pred_max = float(np.max(np.abs(u_pred)))
            vm_pred = _vm_from_u(ref["um"], ref["fd"], u_pred)
            c_pred = float(ref["fg"] @ u_pred)
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}",
                split=split,
                params=[sx, sz, bt],
                ref_value=u_ref_max,
                pred_value=u_pred_max,
                raw_pred_value=u_raw_max,
                corrected=corrected,
                t_fem_ms=t_fem_ms,
                t_pred_ms=t_pred_ms,
                extra={
                    "compliance_ref": ref["compliance"],
                    "compliance_pred": c_pred,
                    "vm_p99_ref": ref["vm_p99"],
                    "vm_p99_pred": float(np.percentile(vm_pred, 99.0)),
                    "mass_g": ref["mass_g"],
                    "pcg_iters": pcg_iters,
                },
            )
            records.append(rec)
            raw_doe_details.append({"rec": rec, "ref": ref, "u_raw_max": u_raw_max, "vm_pred_p99": rec.extra["vm_p99_pred"]})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    # Report B: SLSQP optimization (min mass s.t. u_max <= u_allow, s_x >= 1.00)
    def _obj_mass(x: np.ndarray) -> float:
        return _mass_g(float(x[0]), float(x[1]), float(x[2])) / _mass_g(1.0, 1.0, 0.80)

    def _cons_fem(x: np.ndarray) -> np.ndarray:
        r = _eval_fem(float(x[0]), float(x[1]), float(x[2]))
        return np.array([(u_allow - r["u_max"]) / u_allow, float(x[0]) - 1.00], dtype=np.float64)

    def _cons_surr(x: np.ndarray) -> np.ndarray:
        u_p = surr.predict([float(x[0]), float(x[1]), float(x[2])])
        u_allow_safe = u_allow * 0.99  # 1% surrogate safety margin before mandatory FEM verify
        return np.array([(u_allow_safe - float(np.max(np.abs(u_p)))) / u_allow, float(x[0]) - 1.00], dtype=np.float64)

    def _verify(x: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(float(x[0]), float(x[1]), float(x[2]))
        ok = (r["u_max"] <= u_allow * 1.005) and (float(x[0]) >= 1.00 - 1e-3)
        return (
            r["mass_g"] / _mass_g(1.0, 1.0, 0.80),
            ok,
            {"u_max_mm": r["u_max"], "compliance_Nmm": r["compliance"], "vm_p99_mpa": r["vm_p99"], "mass_g": r["mass_g"]},
        )

    opt_res = run_parametric_opt_comparison(
        _obj_mass,
        _cons_fem,
        _obj_mass,
        _cons_surr,
        bounds,
        np.array([1.05, 1.05, 0.85], dtype=np.float64),
        _verify,
        t_offline_s=t_offline_s,
        maxiter=30,
        ftol=1e-6,
        eps=1e-3,
    )
    fem_opt_eval = _eval_fem(*opt_res.x_fem)
    surr_opt_eval = _eval_fem(*opt_res.x_surr)

    # Kratos 10.4.4 cross-check at HiDeNN optimal geometry
    kratos_check: dict[str, Any] | None = None
    if is_kratos_available():
        kr = run_kratos_unstructured_static_verification(
            surr_opt_eval["um"], surr_opt_eval["fg"], fixed_dofs=surr_opt_eval["fd"]
        )
        u_l2_kr = float(
            np.linalg.norm(kr.u_glob - surr_opt_eval["u"]) / max(float(np.linalg.norm(surr_opt_eval["u"])), 1e-30)
        )
        kratos_check = {
            "available": True,
            "u_l2_vs_fem": u_l2_kr,
            "kratos_u_max_mm": float(np.max(np.abs(kr.u_glob))),
            "fem_u_max_mm": surr_opt_eval["u_max"],
        }

    # Build 1:1 raw comparison rows (strictly real numbers)
    id_only = [d for d in raw_doe_details if d["rec"].split == "ID"]
    ood_only = [d for d in raw_doe_details if d["rec"].split == "OOD"]
    worst_id = max(id_only, key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / max(abs(d["rec"].ref_value), 1e-30))
    rep_ood = max(ood_only, key=lambda d: abs(d["u_raw_max"] - d["rec"].ref_value) / max(abs(d["rec"].ref_value), 1e-30))

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 끝단 변위 u_max", "mm", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "3×4×3 C-HiDeNN 1D 보간"),
        make_raw_diff_row("ID 최악점 컴플라이언스 C", "N·mm", "FEM", worst_id["rec"].extra["compliance_ref"], "Track B", worst_id["rec"].extra["compliance_pred"], "3D 형상 모핑 에너지 응답", fmt=".2f"),
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].extra["vm_p99_ref"], "Track B", worst_id["rec"].extra["vm_p99_pred"], "예측 변위 기반 3D 변형률 텐서", fmt=".3f"),
        make_raw_diff_row("OOD 코너 u_max (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["u_raw_max"], "외삽 코너 미보정 오차"),
        make_raw_diff_row("OOD 코너 u_max (Track D 보정)", "mm", "FEM", rep_ood["rec"].ref_value, "Track D", rep_ood["rec"].pred_value, f"POD-Galerkin+PCG {rep_ood['rec'].extra['pcg_iters']}회"),
        make_raw_diff_row("미학습점 u_max (Track E 비교)", "mm", "FEM", e_ref["u_max"], "Track E POD", u_max_track_e, "12-모드 Galerkin 사영"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화 비)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt_eval["mass_g"], "HiDeNN 검증", surr_opt_eval["mass_g"], "테이퍼비 최적화 결과", fmt=".2f"),
        make_raw_diff_row("최적 변위 u_max", "mm", "Direct FEM", fem_opt_eval["u_max"], "HiDeNN 검증", surr_opt_eval["u_max"], f"허용치 {u_allow:.4f} mm"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt_eval["vm_p99"], "HiDeNN 검증", surr_opt_eval["vm_p99"], "최종 Full FEM 재평가", fmt=".3f"),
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
        f"Body-Fitted 3D Hex8({NX}×{NY}×{NZ}, {surr_opt_eval['um'].n_dof} DoF) 테이퍼 형상 모핑에 대해 3×4×3=36 매듭만 오프라인 학습했습니다.",
        "OOD 코너는 Track B Raw 단독 대비 잔차 기반 Track D(POD-Galerkin + Jacobi PCG) 보정을 거쳐 정확도를 확보했습니다.",
        f"목표 변위 제약 u_allow = {u_allow:.4f} mm, 최소 도달 거리 s_x >= 1.00 조건에서 HiDeNN 최적해는 FEM으로 독립 재검증되었습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name,
        title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records,
        doe_summary=doe_sum,
        opt_res=opt_res,
        metric_label="u_max (mm)",
        draw_geom_fn=lambda ax: draw_unstructured_hex8_panel(
            ax,
            surr_opt_eval["um"],
            surr_opt_eval["vm"],
            f"① 최적 테이퍼 보 σ_vM (β={opt_res.x_surr[2]:.2f})",
            cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name,
        bench_id=BENCH_ID,
        title=TITLE,
        track_label="Track B (C-HiDeNN 1D) + Track D (OOD PCG) + Track E 비교",
        design_vars=dvars,
        doe_summary=doe_sum,
        raw_rows=raw_doe_rows,
        png_rel_name=png_name,
        gate_status=gates["overall_gate"],
        notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name,
        bench_id=BENCH_ID,
        title=TITLE,
        objective_desc="최소 질량 Mass(s_x, s_z, β_taper) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm, s_x >= 1.00",
        design_vars=dvars,
        opt_res=opt_res,
        raw_rows=raw_opt_rows,
        png_rel_name=png_name,
        gate_status=gates["opt_gate"],
        notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID,
        slug=SLUG,
        title=TITLE,
        axis_tags=["치수", "형상 모핑"],
        track_label="Track B + D + E",
        design_vars=dvars,
        doe_summary=doe_sum,
        doe_records=records,
        opt_res=opt_res,
        objective_desc="최소 질량 Mass(s_x, s_z, β_taper) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm, s_x >= 1.00",
        raw_doe_rows=raw_doe_rows,
        raw_opt_rows=raw_opt_rows,
        kratos_check=kratos_check,
        gates=gates,
        artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes,
        elapsed_s=time.perf_counter() - t_start,
        extra={"u_allow_mm": u_allow, "track_e_spot_rel_err_pct": abs(u_max_track_e - e_ref["u_max"]) / e_ref["u_max"] * 100.0},
    )
    save_stage_p_json(output_dir / json_name, payload)
    _ = math.isfinite(u_allow)
    return payload


if __name__ == "__main__":
    out = run_p01()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
