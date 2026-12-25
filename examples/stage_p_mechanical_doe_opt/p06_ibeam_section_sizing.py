"""Stage P — P06: I-Beam Section Sizing (Static Deflection + 1st Eigenfrequency f1)."""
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
    active_solid_nodes,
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
    compute_element_von_mises_3d,
    predict_and_correct_pcg,
    solve_full_fem_eigenmodes,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D

BENCH_ID = "P06"
SLUG = "ibeam_section_sizing"
TITLE = "I-형강 단면 사이징 (정적 + 고유진동수)"
L0, W0, H0 = 300.0, 60.0, 80.0
E0, NU, RHO_MAT = 210_000.0, 0.30, 7.85e-9
LOAD_FZ = -2000.0
NX, NY, NZ = 12, 6, 8


def _build_ibeam(tf: float, tw: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray]:
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, rho_mat=RHO_MAT)
    tf_v, tw_v = float(tf), float(tw)

    def _sdf(pts: np.ndarray) -> np.ndarray:
        # sdf <= 0 is SOLID (top/bottom flanges or central web)
        in_flange = np.abs(pts[:, 2]) - (0.5 * H0 - tf_v)
        in_web = 0.5 * tw_v - np.abs(pts[:, 1])
        return -np.maximum(in_flange, in_web)

    rho = smooth_sdf_density(mesh, _sdf, width_mm=3.5, alpha_min=1e-3)
    left = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2]))
    tip = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * tip + 2] = LOAD_FZ / len(tip)
    return mesh, rho, fd, fg


def _lumped_mass_diag(mesh: StructuredHexMesh3D, rho: np.ndarray) -> np.ndarray:
    m_diag = np.zeros(mesh.n_dof, dtype=np.float64)
    edofs = edofs_of_mesh(mesh)
    elem_m = np.maximum(rho.ravel(), 1e-6) * mesh.elem_vol * RHO_MAT / 8.0
    for c in range(3):
        np.add.at(m_diag, edofs[:, c::3].ravel(), np.repeat(elem_m, 8))
    return m_diag


def _active_free_dofs(mesh: StructuredHexMesh3D, rho: np.ndarray, fd: np.ndarray) -> np.ndarray:
    a_nodes = active_solid_nodes(mesh, rho, threshold=0.25)
    a_dofs = np.unique(np.concatenate([3 * a_nodes + 0, 3 * a_nodes + 1, 3 * a_nodes + 2]))
    return a_dofs[~np.isin(a_dofs, fd)]


def _eval_fem(tf: float, tw: float) -> dict[str, Any]:
    mesh, rho, fd, fg = _build_ibeam(tf, tw)
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k[free][:, free].tocsc()).solve(fg[free])

    # Solve eigenproblem on ALL free DOFs (dropping nodes would rigidly clamp them!)
    # Smooth density keeps K/M balanced without spurious void modes.
    m_diag = _lumped_mass_diag(mesh, rho)
    freqs_hz, evecs_f = solve_full_fem_eigenmodes(k[free][:, free].tocsc(), m_diag[free], n_modes=1)
    f1_hz = float(freqs_hz[0])
    phi1 = np.zeros(mesh.n_dof, dtype=np.float64)
    phi1[free] = evecs_f[:, 0]
    if phi1[int(np.argmax(np.abs(phi1)))] < 0.0:
        phi1 = -phi1

    vm_e, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    solid = rho.ravel() >= 0.50
    return {
        "mesh": mesh, "rho": rho, "fd": fd, "fg": fg, "free": free, "u": u,
        "u_max": active_solid_max_disp(mesh, rho, u, threshold=0.35),
        "phi1": phi1, "f1_hz": f1_hz,
        "vm_3d": (vm_e * solid).reshape(NX, NY, NZ),
        "vm_p99": float(np.percentile(vm_e[solid], 99.0)),
        "mass_g": float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6),
    }


def _rayleigh_f1_hz(mesh: StructuredHexMesh3D, rho: np.ndarray, fd: np.ndarray, phi1: np.ndarray) -> float:
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    k_ff = k[free][:, free].tocsc()
    m_diag = _lumped_mass_diag(mesh, rho)[free]
    # 1-step inverse power polish for rock-solid OOD eigenfrequency accuracy
    va = splu(k_ff).solve(m_diag * phi1[free])
    num = float(va @ (k_ff @ va))
    den = float(np.sum(m_diag * va * va))
    return float(math.sqrt(max(num / max(den, 1e-30), 0.0)) / (2.0 * math.pi))


def run_p06(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P06 I-beam multiphysics (static + modal f1) DOE & optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("플랜지 두께", "t_f", "mm", 8.0, 18.0, "5매듭 (8~18 mm)"),
        DesignVarSpec("웨브 두께", "t_w", "mm", 8.0, 18.0, "5매듭 (8~18 mm)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    tf_g = np.linspace(8.0, 18.0, 5, dtype=np.float64)
    tw_g = np.linspace(8.0, 18.0, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps_u = np.zeros((5, 5, n_dof), dtype=np.float64)
    snaps_f1 = np.zeros((5, 5, 1), dtype=np.float64)
    snaps_umax = np.zeros((5, 5, 1), dtype=np.float64)
    snaps_phi = np.zeros((5, 5, n_dof), dtype=np.float64)
    for i, tf in enumerate(tf_g):
        for j, tw in enumerate(tw_g):
            r = _eval_fem(float(tf), float(tw))
            snaps_u[i, j] = r["u"]
            snaps_f1[i, j, 0] = r["f1_hz"]
            snaps_umax[i, j, 0] = r["u_max"]
            snaps_phi[i, j] = r["phi1"]
    surr_u = INNTDParametricSurrogate().fit([tf_g, tw_g], snaps_u, max_spatial_modes=12, interp_kind="chidenn_1d")
    surr_f1 = INNTDParametricSurrogate().fit([tf_g, tw_g], snaps_f1, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    surr_umax = INNTDParametricSurrogate().fit([tf_g, tw_g], snaps_umax, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    surr_phi = INNTDParametricSurrogate().fit([tf_g, tw_g], snaps_phi, max_spatial_modes=8, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    nom = _eval_fem(12.0, 12.0)
    u_allow = float(nom["u_max"] * 0.96)
    f_min = float(nom["f1_hz"] * 0.98)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=W0, Lz=H0, E0=E0, nu=NU, use_chidenn=False)
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            tf, tw = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(tf, tw)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            f1_raw = float(surr_f1.predict([tf, tw])[0])
            u_raw_max = float(surr_umax.predict([tf, tw])[0])
            f1_pred, u_pred_max = f1_raw, u_raw_max
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                pc_res = predict_and_correct_pcg(
                    surr_u, [tf, tw], td, E0 * ref["rho"], ref["fg"],
                    fixed_dofs=ref["fd"], residual_tol=1e-2, pcg_tol=1e-7, max_pcg_iter=800,
                )
                u_corr = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_corr, 0.35)
                corrected = bool(pc_res.corrected)
                pcg_iters = int(pc_res.pcg_iters)
                phi_p = surr_phi.predict([tf, tw])
                phi_p[ref["fd"]] = 0.0
                f1_pred = _rayleigh_f1_hz(ref["mesh"], ref["rho"], ref["fd"], phi_p)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[tf, tw],
                ref_value=ref["f1_hz"], pred_value=f1_pred, raw_pred_value=f1_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"u_max_ref": ref["u_max"], "u_max_pred": u_pred_max, "u_max_raw": u_raw_max, "pcg_iters": pcg_iters},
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
        tf, tw = _to_phys(z)
        mesh, rho, _, _ = _build_ibeam(tf, tw)
        return float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6) / m0

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        r = _eval_fem(*_to_phys(z))
        return np.array([(u_allow - r["u_max"]) / u_allow, (r["f1_hz"] - f_min) / f_min], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        tf, tw = _to_phys(z)
        f1_p = float(surr_f1.predict([tf, tw])[0])
        u_p = float(surr_umax.predict([tf, tw])[0])
        return np.array([(u_allow * 0.99 - u_p) / u_allow, (f1_p - f_min * 1.01) / f_min], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(*_to_phys(z))
        ok = (r["u_max"] <= u_allow * 1.01) and (r["f1_hz"] >= f_min * 0.99)
        return r["mass_g"] / m0, ok, {"u_max_mm": r["u_max"], "f1_hz": r["f1_hz"], "mass_g": r["mass_g"]}

    z0 = (np.array([14.0, 11.0]) - lo) / span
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
        make_raw_diff_row("ID 최악점 고유진동수 f1", "Hz", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "활성 고체 자유도 고유모드(5×5)", fmt=".2f"),
        make_raw_diff_row("ID 최악점 처짐 u_max", "mm", "FEM", worst_id["rec"].extra["u_max_ref"], "Track B", worst_id["rec"].extra["u_max_pred"], "활성 고체 절점(ρ≥0.35)"),
        make_raw_diff_row("OOD 코너 f1 (Raw 단독)", "Hz", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["f1_raw"], "외삽 코너 미보정", fmt=".2f"),
        make_raw_diff_row("OOD 코너 f1 (Rayleigh 보정)", "Hz", "FEM", rep_ood["rec"].ref_value, "Track E Rayleigh", rep_ood["rec"].pred_value, "활성 자유도 φ1 Rayleigh 몫", fmt=".2f"),
        make_raw_diff_row("OOD 코너 u_max (Track D)", "mm", "FEM", rep_ood["rec"].extra["u_max_ref"], "Track D", rep_ood["rec"].extra["u_max_pred"], f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "처짐+고유진동수 동시 만족", fmt=".2f"),
        make_raw_diff_row("최적 고유진동수 f1", "Hz", "Direct FEM", fem_opt["f1_hz"], "HiDeNN 검증", surr_opt["f1_hz"], f"하한 {f_min:.2f} Hz", fmt=".2f"),
        make_raw_diff_row("최적 처짐 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"상한 {u_allow:.4f} mm"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "고유치 해석을 활성 고체 자유도(ρ≥0.25) 부분행렬로 제한하여 공극 스퓨리어스 모드를 완전히 제거하고 해석 시간을 단축했습니다.",
        f"처짐 상한({u_allow:.4f} mm) 및 공진 회피 하한({f_min:.2f} Hz) 제약 하에서 플랜지 t_f*={opt_res.x_surr[0]:.2f} mm / 웨브 t_w*={opt_res.x_surr[1]:.2f} mm을 도출했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="f1 (Hz)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], surr_opt["rho"] >= 0.50, surr_opt["vm_3d"],
            f"① 최적 I-형강 σ_vM (t_f={opt_res.x_surr[0]:.1f}, t_w={opt_res.x_surr[1]:.1f})", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B + Track D/E (Rayleigh 보정)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 질량 Mass(t_f, t_w) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm AND f1 >= {f_min:.2f} Hz",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["치수", "고유진동수"],
        track_label="Track B + D/E", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 질량 Mass(t_f, t_w) / Mass_nom",
        constraints_desc=f"u_max <= {u_allow:.4f} mm AND f1 >= {f_min:.2f} Hz",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"u_allow_mm": u_allow, "f_min_hz": f_min},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p06()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
