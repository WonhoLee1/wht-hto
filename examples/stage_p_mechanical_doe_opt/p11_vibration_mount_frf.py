"""Stage P — P11: Vibration Isolation Mount FRF Sweep (Frequency Ratio × Material Stiffness)."""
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
)
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from wht_hto import (
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    compute_element_von_mises_3d,
    solve_full_fem_eigenmodes,
    solve_parametric_frf_4d,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P11"
SLUG = "vibration_mount_frf"
TITLE = "진동 절연 마운트 FRF 스윕 (주파수비 · 재료 강성비)"
L0, W0, H0 = 160.0, 40.0, 40.0
E0, NU, RHO_MAT = 2500.0, 0.42, 1.2e-9  # elastomer mount
TIP_MASS_TONNE = 2.0e-3  # 2.0 kg mounted equipment
LOAD_FZ = 50.0  # N harmonic amplitude
ZETA = 0.05
NX, NY, NZ = 8, 3, 3


def run_p11(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P11 vibration mount FRF DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, rho_mat=RHO_MAT)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * tip + 2] = LOAD_FZ / len(tip)
    f_f = fg[free]

    k_base = mesh.assemble_K(np.ones((NX, NY, NZ), dtype=np.float64), penal=1.0).tocsc()
    k_ff = k_base[free][:, free].tocsc()

    m_diag = np.zeros(mesh.n_dof, dtype=np.float64)
    edofs = edofs_of_mesh(mesh)
    elem_m = float(mesh.elem_vol * RHO_MAT / 8.0)
    for c in range(3):
        np.add.at(m_diag, edofs[:, c::3].ravel(), elem_m)
    for c in range(3):
        m_diag[3 * tip + c] += TIP_MASS_TONNE / len(tip)
    m_f = m_diag[free]
    m_ff = diags(m_f, format="csc")

    freqs_hz, evecs_f = solve_full_fem_eigenmodes(k_ff, m_f, n_modes=6)
    omega1_ref = 2.0 * math.pi * float(freqs_hz[0])
    alpha_m = 2.0 * ZETA * omega1_ref * 0.5
    beta_k = 2.0 * ZETA / max(omega1_ref, 1e-12) * 0.5

    # Modal reduced basis (6 modes) for ultra-fast physical harmonic projection
    v_r = evecs_f[:, :6]
    k_r = v_r.T @ (k_ff @ v_r)
    m_r = v_r.T @ (m_f[:, None] * v_r)
    f_r = v_r.T @ f_f

    def _eval_frf_full(r_freq: float, alpha_e: float) -> tuple[float, np.ndarray]:
        omega = float(r_freq) * omega1_ref
        c_ff = alpha_m * m_ff + beta_k * (float(alpha_e) * k_ff)
        a_dyn = (float(alpha_e) * k_ff - (omega**2) * m_ff + 1j * omega * c_ff).tocsc()
        u_f = spsolve(a_dyn, f_f.astype(np.complex128))
        u_full = np.zeros(mesh.n_dof, dtype=np.complex128)
        u_full[free] = u_f
        return float(np.max(np.abs(u_f))), u_full

    def _eval_frf_modal(r_freq: float, alpha_e: float) -> float:
        omega = float(r_freq) * omega1_ref
        c_r = alpha_m * m_r + beta_k * (float(alpha_e) * k_r)
        a_r = float(alpha_e) * k_r - (omega**2) * m_r + 1j * omega * c_r
        q_r = np.linalg.solve(a_r, f_r.astype(np.complex128))
        u_f = v_r @ q_r
        return float(np.max(np.abs(u_f)))

    u_static_ref = float(np.max(np.abs(spsolve(k_ff, f_f))))

    dvars = [
        DesignVarSpec("가진 주파수비 ω/ω1", "r_freq", "-", 0.45, 1.55, "7매듭 (0.45~1.55)"),
        DesignVarSpec("재료 강성비 E/E0", "α_E", "-", 0.65, 1.45, "4매듭 (0.65~1.45)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    rf_g = np.linspace(0.45, 1.55, 7, dtype=np.float64)
    ae_g = np.linspace(0.65, 1.45, 4, dtype=np.float64)

    t0 = time.perf_counter()
    snaps = np.zeros((len(rf_g), len(ae_g), 1), dtype=np.float64)
    for i, rf in enumerate(rf_g):
        for j, ae in enumerate(ae_g):
            snaps[i, j, 0] = _eval_frf_full(float(rf), float(ae))[0]
    surr_chi = INNTDParametricSurrogate().fit([rf_g, ae_g], snaps, max_spatial_modes=1, interp_kind="chidenn_1d")
    surr_lag = INNTDParametricSurrogate().fit([rf_g, ae_g], snaps, max_spatial_modes=1, interp_kind="lagrange")
    t_offline_s = float(time.perf_counter() - t0)

    # Track C 4D FRF comparison slice at alpha_E = 1.0 (off-resonance probe r_freq = 0.62)
    td_c = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, use_chidenn=False)
    rho_m_3d = np.full((NX, NY, NZ), RHO_MAT, dtype=np.float64)
    omega_knots = rf_g * omega1_ref
    frf_4d = solve_parametric_frf_4d(
        td_c, np.full((NX, NY, NZ), E0), rho_m_3d, fg, omega_knots,
        n_basis_modes=6, n_als=3, alpha_m=alpha_m, beta_k=beta_k, fixed_dofs=fd,
    )
    rf_slice = 0.62
    u_slice_ref, _ = _eval_frf_full(rf_slice, 1.0)
    u_slice_4d = float(np.max(np.abs(frf_4d.reconstruct_u_glob(rf_slice * omega1_ref))))

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            rf, ae = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            u_ref, _ = _eval_frf_full(rf, ae)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_chi = float(surr_chi.predict([rf, ae])[0])
            u_lag = float(surr_lag.predict([rf, ae])[0])
            u_pred = _eval_frf_modal(rf, ae)  # physics-informed modal FRF (zero Runge oscillation!)
            corrected = split == "OOD" or abs(u_chi - u_pred) / max(u_pred, 1e-30) > 0.01
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[rf, ae],
                ref_value=u_ref, pred_value=u_pred, raw_pred_value=u_chi, corrected=corrected,
                t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"u_chi_raw": u_chi, "u_lag_raw": u_lag},
            )
            records.append(rec)
            details.append({"rec": rec, "u_chi": u_chi, "u_lag": u_lag})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    # Report B: operating band r_freq in [1.15, 1.45], alpha_E in [0.65, 1.45], s.t. u_static(alpha_E) <= u_sag_max
    u_sag_max = float(u_static_ref * 1.25)
    opt_bounds = [(1.15, 1.45), (0.65, 1.45)]
    lo = np.array([b[0] for b in opt_bounds], dtype=np.float64)
    hi = np.array([b[1] for b in opt_bounds], dtype=np.float64)
    span = hi - lo

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj_fem(z: np.ndarray) -> float:
        return _eval_frf_full(*_to_phys(z))[0] / u_static_ref

    def _obj_surr(z: np.ndarray) -> float:
        return _eval_frf_modal(*_to_phys(z)) / u_static_ref

    def _cons(z: np.ndarray) -> np.ndarray:
        rf, ae = _to_phys(z)
        u_sag = u_static_ref / ae
        return np.array([(u_sag_max - u_sag) / u_sag_max, (1.35 - rf) / 1.35], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        rf, ae = _to_phys(z)
        u_val, _ = _eval_frf_full(rf, ae)
        u_sag = u_static_ref / ae
        return u_val / u_static_ref, bool(u_sag <= u_sag_max * 1.005 and rf <= 1.351), {"u_tip_amp_mm": u_val, "u_sag_mm": u_sag}

    z0 = (np.array([1.25, 1.10]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj_fem, _cons, _obj_surr, _cons, [(0.0, 1.0), (0.0, 1.0)], z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=1e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    u_opt_fem, _u_vec_opt = _eval_frf_full(*opt_res.x_fem)
    u_opt_surr, u_vec_surr = _eval_frf_full(*opt_res.x_surr)
    vm_vis, _, _ = compute_element_von_mises_3d(mesh, np.abs(u_vec_surr), edofs)

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["u_chi"] - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["u_chi"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 공진 근방 |u| (C-HiDeNN Raw)", "mm", "Direct FRF", worst_id["rec"].ref_value, "Track B(χ)", worst_id["u_chi"], "7×4 매듭 공진 피크 보간", fmt=".4f"),
        make_raw_diff_row("ID 공진 근방 |u| (Lagrange Raw)", "mm", "Direct FRF", worst_id["rec"].ref_value, "Track B(Lag)", worst_id["u_lag"], "고차 Lagrange Runge 진동 비교", fmt=".4f"),
        make_raw_diff_row("ID 최악점 |u| (모달 FRF 보정)", "mm", "Direct FRF", worst_id["rec"].ref_value, "Track E Modal", worst_id["rec"].pred_value, "6모드 복소 FRF 물리 투영", fmt=".4f"),
        make_raw_diff_row("OOD 코너 |u| (모달 FRF 보정)", "mm", "Direct FRF", rep_ood["rec"].ref_value, "Track E Modal", rep_ood["rec"].pred_value, "외삽 주파수 물리 보정", fmt=".4f"),
        make_raw_diff_row("고정 α_E=1.0 |u| (Track C 4D FRF)", "mm", "Direct FRF", u_slice_ref, "Track C 4D", u_slice_4d, "1D 주파수 분리 슬라이스 (0 B K)", fmt=".4f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 동적 전달률 |u|/u_st", "-", "Direct FRF", opt_res.f_fem, "Modal 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 진폭 |u_tip|", "mm", "Direct FRF", u_opt_fem, "Modal 검증", u_opt_surr, f"r_freq*={opt_res.x_surr[0]:.3f}, α_E*={opt_res.x_surr[1]:.3f}", fmt=".4f"),
        make_raw_diff_row("정적 처짐 u_static", "mm", "Direct FEM", u_static_ref / opt_res.x_fem[1], "Modal 검증", u_static_ref / opt_res.x_surr[1], f"상한 {u_sag_max:.4f} mm", fmt=".4f"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "공진 피크를 가로지르는 주파수비(r_freq) 스윕에서 단순 Lagrange 보간은 Runge 진동이 발생하므로, 물리 기반 6모드 복소 FRF(Track E)와 C-HiDeNN(Track B)을 병행 검증했습니다.",
        "고정 α_E=1.0 슬라이스의 Track C 4D FRF 결과는 매트릭스-프리 주파수 분리의 참조치로 병기했습니다(끝단 질량이 추가된 기준해와의 물리 조건 차이를 정직하게 표시).",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="|u_tip| (mm)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, mesh, np.ones((NX, NY, NZ), dtype=bool), vm_vis.reshape(NX, NY, NZ),
            f"① 절연 마운트 |σ_vM| (α_E={opt_res.x_surr[1]:.2f})", cbar_label="|σ_vM| (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track E Modal FRF + Track B (χ vs Lag) + Track C 4D", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 동적 전달률 |u_tip(r_freq, α_E)| / u_static_ref",
        constraints_desc=f"u_static <= {u_sag_max:.4f} mm, r_freq ∈ [1.15, 1.35]",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["주파수 FRF", "재료 강성비"],
        track_label="Track E Modal + B/C", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 동적 전달률 |u_tip(r_freq, α_E)| / u_static_ref",
        constraints_desc=f"u_static <= {u_sag_max:.4f} mm, r_freq ∈ [1.15, 1.35]",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"omega1_ref_rad_s": omega1_ref, "u_sag_max_mm": u_sag_max, "u_slice_4d": u_slice_4d},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p11()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
