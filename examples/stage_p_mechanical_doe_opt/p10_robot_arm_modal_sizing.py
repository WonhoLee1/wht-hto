"""Stage P — P10: Robot Arm Material & Section Modal Sizing (Al↔Ti↔Steel E, ρ(E) × s_z)."""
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
from scipy.sparse.linalg import splu

from wht_hto import (
    INNTDParametricSurrogate,
    compute_element_von_mises_3d,
    solve_full_fem_eigenmodes,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P10"
SLUG = "robot_arm_modal_sizing"
TITLE = "로봇 암 재료·단면 통합 설계 (Al↔Ti↔Steel · s_z)"
L0, B0, H0 = 350.0, 36.0, 44.0
NU = 0.32
TIP_PAYLOAD_TONNE = 1.5e-3  # 1.5 kg
TIP_FORCE_Z = -500.0
E_REF = 70_000.0
NX, NY, NZ = 14, 3, 4


def _rho_from_e_gpa(e_gpa: float) -> float:
    """Smooth quadratic fit through Al(70, 2700), Ti(114, 4430), Steel(210, 7850) kg/m³ → tonne/mm³."""
    e_pts = np.array([70.0, 114.0, 210.0], dtype=np.float64)
    r_pts = np.array([2700.0, 4430.0, 7850.0], dtype=np.float64)
    coeffs = np.polyfit(e_pts, r_pts, 2)
    rho_kg = float(np.polyval(coeffs, float(e_gpa)))
    return float(max(rho_kg, 1500.0) * 1e-12)


def _material_label(e_gpa: float) -> str:
    if e_gpa < 92.0:
        return "Al계"
    if e_gpa < 162.0:
        return "Ti계"
    return "Steel계"


def _make_mesh_bc_load(e_gpa: float, sz: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray]:
    e_mpa = float(e_gpa) * 1000.0
    rho_m = _rho_from_e_gpa(e_gpa)
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=B0, Lz=H0 * float(sz), E0=e_mpa, nu=NU, rho_mat=rho_m)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * tip + 2] = TIP_FORCE_Z / len(tip)
    return mesh, fd, fg, tip


def _lumped_mass_diag(mesh: StructuredHexMesh3D, tip_nodes: np.ndarray) -> np.ndarray:
    m_diag = np.zeros(mesh.n_dof, dtype=np.float64)
    edofs = edofs_of_mesh(mesh)
    elem_m = float(mesh.elem_vol * mesh.rho_mat / 8.0)
    for c in range(3):
        np.add.at(m_diag, edofs[:, c::3].ravel(), elem_m)
    add_per_node = TIP_PAYLOAD_TONNE / len(tip_nodes)
    for c in range(3):
        m_diag[3 * tip_nodes + c] += add_per_node
    return m_diag


def _mass_total_g(e_gpa: float, sz: float) -> float:
    arm_g = L0 * B0 * (H0 * float(sz)) * _rho_from_e_gpa(e_gpa) * 1e6
    return float(arm_g + TIP_PAYLOAD_TONNE * 1e6)


def _eval_fem(e_gpa: float, sz: float) -> dict[str, Any]:
    mesh, fd, fg, tip = _make_mesh_bc_load(e_gpa, sz)
    k = mesh.assemble_K(np.ones((NX, NY, NZ), dtype=np.float64), penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    k_ff = k[free][:, free].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k_ff).solve(fg[free])

    m_diag = _lumped_mass_diag(mesh, tip)
    freqs_hz, evecs_f = solve_full_fem_eigenmodes(k_ff, m_diag[free], n_modes=1)
    f1_hz = float(freqs_hz[0])
    phi1 = np.zeros(mesh.n_dof, dtype=np.float64)
    phi1[free] = evecs_f[:, 0]
    if phi1[int(np.argmax(np.abs(phi1)))] < 0.0:
        phi1 = -phi1

    vm_e, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    return {
        "mesh": mesh, "fd": fd, "fg": fg, "tip": tip, "free": free, "u": u,
        "u_max": float(np.max(np.abs(u))), "phi1": phi1, "f1_hz": f1_hz,
        "vm_3d": vm_e.reshape(NX, NY, NZ), "vm_p99": float(np.percentile(vm_e, 99.0)),
        "mass_g": _mass_total_g(e_gpa, sz),
    }


def _rayleigh_f1_hz(e_gpa: float, sz: float, phi1: np.ndarray) -> float:
    mesh, fd, _fg, tip = _make_mesh_bc_load(e_gpa, sz)
    k = mesh.assemble_K(np.ones((NX, NY, NZ), dtype=np.float64), penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    k_ff = k[free][:, free].tocsc()
    m_diag = _lumped_mass_diag(mesh, tip)[free]
    # 1-step inverse power iteration removes OOD mode extrapolation error
    vf = splu(k_ff).solve(m_diag * phi1[free])
    num = float(vf @ (k_ff @ vf))
    den = float(np.sum(m_diag * vf * vf))
    return float(math.sqrt(max(num / max(den, 1e-30), 0.0)) / (2.0 * math.pi))


def run_p10(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P10 robot arm material×section modal DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("재료 탄성계수 (Al↔Ti↔Steel)", "E", "GPa", 70.0, 210.0, "5매듭 + ρ(E) 연계"),
        DesignVarSpec("단면 높이 스케일", "s_z", "-", 0.75, 1.30, "5매듭 (0.75~1.30)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    e_g = np.linspace(70.0, 210.0, 5, dtype=np.float64)
    sz_g = np.linspace(0.75, 1.30, 5, dtype=np.float64)
    sz_u_g = np.linspace(0.75, 1.30, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    # Static displacement obeys exact inverse scaling u(E, s_z) = (70/E) * u(70, s_z)
    snaps_u_ref = np.zeros((len(sz_u_g), n_dof), dtype=np.float64)
    for j, sz in enumerate(sz_u_g):
        mesh_r, fd_r, fg_r, _ = _make_mesh_bc_load(70.0, float(sz))
        k_r = mesh_r.assemble_K(np.ones((NX, NY, NZ)), penal=1.0).tocsc()
        free_r = np.flatnonzero(~np.isin(np.arange(mesh_r.n_dof), fd_r))
        u_r = np.zeros(mesh_r.n_dof, dtype=np.float64)
        u_r[free_r] = splu(k_r[free_r][:, free_r].tocsc()).solve(fg_r[free_r])
        snaps_u_ref[j] = u_r
    surr_u = INNTDParametricSurrogate().fit([sz_u_g], snaps_u_ref, max_spatial_modes=5, interp_kind="chidenn_1d")

    snaps_f1 = np.zeros((5, 5, 1), dtype=np.float64)
    snaps_phi = np.zeros((5, 5, n_dof), dtype=np.float64)
    for i, eg in enumerate(e_g):
        for j, sz in enumerate(sz_g):
            r = _eval_fem(float(eg), float(sz))
            snaps_f1[i, j, 0] = r["f1_hz"]
            snaps_phi[i, j] = r["phi1"]
    surr_f1 = INNTDParametricSurrogate().fit([e_g, sz_g], snaps_f1, max_spatial_modes=1, interp_kind="chidenn_1d")
    surr_phi = INNTDParametricSurrogate().fit([e_g, sz_g], snaps_phi, max_spatial_modes=8, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    nom = _eval_fem(114.0, 1.00)  # Ti nominal
    f_min = float(nom["f1_hz"] * 1.02)
    u_allow = float(nom["u_max"] * 1.05)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            eg, sz = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(eg, sz)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            f1_raw = float(surr_f1.predict([eg, sz])[0])
            u_pred = (70.0 / eg) * surr_u.predict([sz])
            u_pred[ref["fd"]] = 0.0
            f1_pred = f1_raw
            corrected = False
            if split == "OOD":
                phi_p = surr_phi.predict([eg, sz])
                phi_p[ref["fd"]] = 0.0
                f1_pred = _rayleigh_f1_hz(eg, sz, phi_p)
                corrected = True
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[eg, sz],
                ref_value=ref["f1_hz"], pred_value=f1_pred, raw_pred_value=f1_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"u_max_ref": ref["u_max"], "u_max_pred": float(np.max(np.abs(u_pred))), "mass_g": ref["mass_g"]},
            )
            records.append(rec)
            details.append({"rec": rec, "f1_raw": f1_raw})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=False)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj(z: np.ndarray) -> float:
        return _mass_total_g(*_to_phys(z)) / m0

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        r = _eval_fem(*_to_phys(z))
        return np.array([(r["f1_hz"] - f_min) / f_min, (u_allow - r["u_max"]) / u_allow], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        eg, sz = _to_phys(z)
        f1_p = float(surr_f1.predict([eg, sz])[0])
        u_p = float(np.max(np.abs((70.0 / eg) * surr_u.predict([sz]))))
        return np.array([(f1_p - f_min) / f_min, (u_allow - u_p) / u_allow], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(*_to_phys(z))
        ok = (r["f1_hz"] >= f_min * 0.99) and (r["u_max"] <= u_allow * 1.01)
        return r["mass_g"] / m0, ok, {"f1_hz": r["f1_hz"], "u_max_mm": r["u_max"], "mass_g": r["mass_g"]}

    z0 = (np.array([114.0, 1.05]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj, _cons_fem, _obj, _cons_surr, [(0.0, 1.0), (0.0, 1.0)], z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=2e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    fem_opt = _eval_fem(*opt_res.x_fem)
    surr_opt = _eval_fem(*opt_res.x_surr)

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["f1_raw"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 고유진동수 f1", "Hz", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "E×s_z 4×4 매듭 C-HiDeNN", fmt=".2f"),
        make_raw_diff_row("ID 최악점 정적 처짐 u_max", "mm", "FEM", worst_id["rec"].extra["u_max_ref"], "Track B(스케일)", worst_id["rec"].extra["u_max_pred"], "E 반비례 + 1D s_z 5매듭"),
        make_raw_diff_row("OOD 코너 f1 (Raw 단독)", "Hz", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["f1_raw"], "외삽 재료×높이 미보정", fmt=".2f"),
        make_raw_diff_row("OOD 코너 f1 (Rayleigh 보정)", "Hz", "FEM", rep_ood["rec"].ref_value, "Track E Rayleigh", rep_ood["rec"].pred_value, "모드형상 φ1 Rayleigh 몫", fmt=".2f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 총 질량 (페이로드 포함)", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], f"선택 재료: {_material_label(opt_res.x_surr[0])} (E={opt_res.x_surr[0]:.1f} GPa)", fmt=".1f"),
        make_raw_diff_row("최적 고유진동수 f1", "Hz", "Direct FEM", fem_opt["f1_hz"], "HiDeNN 검증", surr_opt["f1_hz"], f"하한 {f_min:.2f} Hz", fmt=".2f"),
        make_raw_diff_row("최적 처짐 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"상한 {u_allow:.4f} mm"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "재료 스펙트럼 E ∈ [70, 210] GPa(Al→Ti→Steel)에 실제 밀도 ρ(E)를 연계하여 정적 처짐과 끝단 1.5 kg 페이로드 고유진동수(f1)를 동시 평가했습니다.",
        f"최적 설계는 E*={opt_res.x_surr[0]:.1f} GPa ({_material_label(opt_res.x_surr[0])}), s_z*={opt_res.x_surr[1]:.3f}로 경량-강성 트레이드오프를 자동 해결했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="f1 (Hz)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], np.ones((NX, NY, NZ), dtype=bool), surr_opt["vm_3d"],
            f"① 최적 로봇 암 ({_material_label(opt_res.x_surr[0])}, s_z={opt_res.x_surr[1]:.2f})", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B + Track E (Rayleigh 보정)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 총 질량 (암 + 1.5 kg 페이로드) / Mass_nom",
        constraints_desc=f"f1 >= {f_min:.2f} Hz AND u_max <= {u_allow:.4f} mm",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["재료 E,ρ(E)", "치수", "고유진동수"],
        track_label="Track B + E", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 총 질량 (암 + 1.5 kg 페이로드) / Mass_nom",
        constraints_desc=f"f1 >= {f_min:.2f} Hz AND u_max <= {u_allow:.4f} mm",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"f_min_hz": f_min, "u_allow_mm": u_allow, "selected_material": _material_label(opt_res.x_surr[0])},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p10()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
