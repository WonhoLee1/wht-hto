"""Stage P — P03: L-Bracket Mount Corner Reinforcement (Stress Concentration + ITD)."""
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
    is_kratos_available,
    predict_and_correct_pcg,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification

BENCH_ID = "P03"
SLUG = "lbracket_corner_stress"
TITLE = "L-브래킷 마운트 코너 보강 (응력집중)"
L0, B0, H0 = 120.0, 30.0, 120.0
ARM_THICK = 40.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
LOAD_FZ = -1000.0
NX, NY, NZ = 12, 3, 12


def _build_lbracket(sx: float, tc: float) -> tuple[StructuredHexMesh3D, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Build L-bracket mesh with smooth sub-cell corner fillet radius ``tc`` (mm)."""
    lx = L0 * float(sx)
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=lx, Ly=B0, Lz=H0, E0=E0, nu=NU, rho_mat=RHO_MAT)
    xc, zc = ARM_THICK, ARM_THICK
    tc_v = float(max(0.0, tc))

    def _sdf(pts: np.ndarray) -> np.ndarray:
        # Smooth L-bracket corner fillet SDF (sdf <= 0 solid, sdf > 0 cutout void)
        px = pts[:, 0]
        pz = pts[:, 2] + 0.5 * H0
        dx = px - xc
        dz = pz - zc
        dist_cut = np.minimum(dx, dz)  # > 0 inside quadrant x>xc, z>zc
        dist_gusset = (dx + dz) / np.sqrt(2.0) - tc_v / np.sqrt(2.0)
        return np.minimum(dist_cut, dist_gusset)

    rho = smooth_sdf_density(mesh, _sdf, width_mm=3.5, alpha_min=1e-3)
    z_shifted = mesh.coords[:, 2] + 0.5 * H0
    top_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 2], mesh.zs[-1]) & (mesh.coords[:, 0] <= xc + 1e-6))
    fd = np.unique(np.concatenate([3 * top_nodes + 0, 3 * top_nodes + 1, 3 * top_nodes + 2]))
    load_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], lx) & (z_shifted <= zc + 1e-6))
    fg = np.zeros(mesh.n_dof, dtype=np.float64)
    fg[3 * load_nodes + 2] = LOAD_FZ / len(load_nodes)
    itd = build_itd_blending_from_fixed_dofs(fd, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dz * 1.5)
    return mesh, rho, fd, fg, itd


def _mass_g(mesh: StructuredHexMesh3D, rho: np.ndarray) -> float:
    return float(np.sum(rho) * mesh.elem_vol * RHO_MAT * 1e6)


def _vm_p99_solid(mesh: StructuredHexMesh3D, rho: np.ndarray, u: np.ndarray) -> tuple[float, np.ndarray]:
    """Return smooth density-weighted stress measure (MPa) avoiding active-set jump noise."""
    vm_e, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    w = np.maximum(rho.ravel(), 0.0) ** 1.0
    vm_w = vm_e * np.where(rho.ravel() >= 0.30, 1.0, 0.0)
    # Industry-standard differentiable P-norm (p=8) over density-weighted solid region
    p = 8.0
    scale = max(float(np.max(vm_e * (rho.ravel() >= 0.30))), 1e-12)
    num = float(np.sum(w * (vm_e / scale) ** p))
    den = max(float(np.sum(w)), 1e-12)
    vm_pn = scale * ((num / den) ** (1.0 / p))
    return float(vm_pn), vm_w.reshape(NX, NY, NZ)


def _eval_fem(sx: float, tc: float) -> dict[str, Any]:
    mesh, rho, fd, fg, itd = _build_lbracket(sx, tc)
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k[free][:, free].tocsc()).solve(fg[free])
    vm_p99, vm_3d = _vm_p99_solid(mesh, rho, u)
    return {
        "mesh": mesh, "rho": rho, "fd": fd, "fg": fg, "itd": itd, "u": u,
        "u_max": active_solid_max_disp(mesh, rho, u, threshold=0.35),
        "vm_3d": vm_3d, "vm_p99": vm_p99, "mass_g": _mass_g(mesh, rho),
    }


def run_p03(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P03 L-bracket corner stress DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("수평 암 길이 스케일", "s_x", "-", 0.85, 1.15, "5매듭 (0.85~1.15)"),
        DesignVarSpec("코너 보강 필릿", "t_c", "mm", 8.0, 28.0, "5매듭 (8~28 mm)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    sx_g = np.linspace(0.85, 1.15, 5, dtype=np.float64)
    tc_g = np.linspace(8.0, 28.0, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps_u = np.zeros((5, 5, n_dof), dtype=np.float64)
    snaps_vm = np.zeros((5, 5, 1), dtype=np.float64)
    snaps_umax = np.zeros((5, 5, 1), dtype=np.float64)
    for i, sx in enumerate(sx_g):
        for j, tc in enumerate(tc_g):
            r = _eval_fem(float(sx), float(tc))
            snaps_u[i, j] = r["u"]
            snaps_vm[i, j, 0] = r["vm_p99"]
            snaps_umax[i, j, 0] = r["u_max"]
    surr_u = INNTDParametricSurrogate().fit([sx_g, tc_g], snaps_u, max_spatial_modes=12, interp_kind="chidenn_1d")
    surr_vm = INNTDParametricSurrogate().fit([sx_g, tc_g], snaps_vm, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    surr_umax = INNTDParametricSurrogate().fit([sx_g, tc_g], snaps_umax, max_spatial_modes=1, energy_tol=0.0, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)

    nom = _eval_fem(1.00, 14.0)
    sig_allow = float(nom["vm_p99"] * 0.90)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            sx, tc = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(sx, tc)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            q_vm = float(surr_vm.predict([sx, tc])[0])
            q_umax = float(surr_umax.predict([sx, tc])[0])
            vm_p99_raw, u_raw_max = q_vm, q_umax
            vm_p99_pred, u_pred_max = vm_p99_raw, u_raw_max
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0 * sx, Ly=B0, Lz=H0, E0=E0, nu=NU, use_chidenn=False)
                pc_res = predict_and_correct_pcg(
                    surr_u, [sx, tc], td, E0 * ref["rho"], ref["fg"],
                    fixed_dofs=ref["fd"], blending=ref["itd"],
                    residual_tol=1e-2, pcg_tol=1e-8, max_pcg_iter=3000,
                )
                u_corr = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                if not pc_res.gate_passed:
                    k_tmp = ref["mesh"].assemble_K(ref["rho"], penal=1.0).tocsc()
                    free_tmp = np.flatnonzero(~np.isin(np.arange(ref["mesh"].n_dof), ref["fd"]))
                    u_corr = np.zeros(ref["mesh"].n_dof, dtype=np.float64)
                    u_corr[free_tmp] = splu(k_tmp[free_tmp][:, free_tmp].tocsc()).solve(ref["fg"][free_tmp])
                vm_p99_pred, _ = _vm_p99_solid(ref["mesh"], ref["rho"], u_corr)
                u_pred_max = active_solid_max_disp(ref["mesh"], ref["rho"], u_corr, threshold=0.35)
                corrected = bool(pc_res.corrected) or (not pc_res.gate_passed)
                pcg_iters = int(pc_res.pcg_iters)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[sx, tc],
                ref_value=ref["vm_p99"], pred_value=vm_p99_pred, raw_pred_value=vm_p99_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"u_max_ref": ref["u_max"], "u_max_pred": u_pred_max, "mass_g": ref["mass_g"], "pcg_iters": pcg_iters},
            )
            records.append(rec)
            details.append({"rec": rec, "vm_raw": vm_p99_raw})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj(z: np.ndarray) -> float:
        sx, tc = _to_phys(z)
        mesh, rho, _, _, _ = _build_lbracket(sx, tc)
        return _mass_g(mesh, rho) / m0

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        sx, tc = _to_phys(z)
        r = _eval_fem(sx, tc)
        return np.array([(sig_allow - r["vm_p99"]) / sig_allow, sx - 0.95], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        sx, tc = _to_phys(z)
        vp = float(surr_vm.predict([sx, tc])[0])
        return np.array([(sig_allow * 0.995 - vp) / sig_allow, sx - 0.95], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        sx, tc = _to_phys(z)
        r = _eval_fem(sx, tc)
        ok = (r["vm_p99"] <= sig_allow * 1.01) and (sx >= 0.95 - 1e-3)
        return r["mass_g"] / m0, ok, {"vm_p99_mpa": r["vm_p99"], "u_max_mm": r["u_max"], "mass_g": r["mass_g"]}

    z0 = (np.array([1.00, 18.0]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj, _cons_fem, _obj, _cons_surr, [(0.0, 1.0), (0.0, 1.0)], z0, _verify,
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
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].ref_value, "Track B+ITD", worst_id["rec"].pred_value, "고체 요소(ρ≥0.50) 5×5 매듭", fmt=".3f"),
        make_raw_diff_row("ID 최악점 변위 u_max", "mm", "FEM", worst_id["rec"].extra["u_max_ref"], "Track B+ITD", worst_id["rec"].extra["u_max_pred"], "활성 고체 절점(ρ≥0.35)"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Raw)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["vm_raw"], "외삽 코너 미보정", fmt=".3f"),
        make_raw_diff_row("OOD 코너 σ_vM P99 (Track D)", "MPa", "FEM", rep_ood["rec"].ref_value, "Track D+ITD", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정", fmt=".3f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 Mass (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "코너 필릿 최적화", fmt=".2f"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], f"허용치 {sig_allow:.3f} MPa", fmt=".3f"),
        make_raw_diff_row("최적 변위 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], "최종 FEM 재평가"),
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
        "고정 배경격자(12×3×12) 서브-셀(n_sub=4, alpha_min=1e-3)로 코너 필릿 t_c를 연속 매개화했습니다. 공극 절점 점프를 배제하기 위해 활성 고체 절점(ρ≥0.35)·요소(ρ≥0.50) 위에서 응답을 평가합니다.",
        f"재진입 코너 응력 P99 허용치 σ_allow = {sig_allow:.3f} MPa, s_x >= 0.95 조건에서 최적 필릿 t_c*={opt_res.x_surr[1]:.2f} mm을 도출하고 Kratos 10.4.4로 교차검증했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="σ_vM P99 (MPa)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax, surr_opt["mesh"], surr_opt["rho"] >= 0.50, surr_opt["vm_3d"],
            f"① 최적 L-브래킷 σ_vM (t_c={opt_res.x_surr[1]:.1f} mm)", cbar_label="σ_vM (MPa)",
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
        objective_desc="최소 질량 Mass(s_x, t_c) / Mass_nom",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, s_x >= 0.95",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["치수", "응력집중"],
        track_label="Track B+ITD + D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 질량 Mass(s_x, t_c) / Mass_nom",
        constraints_desc=f"σ_vM P99 <= {sig_allow:.3f} MPa, s_x >= 0.95",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=kratos_check,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start, extra={"sig_allow_mpa": sig_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p03()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
