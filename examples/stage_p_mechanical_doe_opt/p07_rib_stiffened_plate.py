"""Stage P — P07: Rib-Stiffened Plate with MorphedGrid1D Mesh Morphing (DOE + Optimization)."""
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
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    MorphedGrid1D,
    UnstructuredMesh3D,
)

BENCH_ID = "P07"
SLUG = "rib_stiffened_plate"
TITLE = "보강 리브 플레이트 (메시 모핑 ξ_m · 리브 높이)"
L0, W0, H_PLATE = 240.0, 120.0, 10.0
RIB_HALF_W = 16.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
LOAD_FZ = -1200.0
NX, NY, NZ = 12, 6, 4


def _build_morphed_rib_plate(xi_m: float, h_r: float) -> tuple[UnstructuredMesh3D, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D Hex8 plate+rib mesh with ``MorphedGrid1D.concentrate`` around ``xi_m``."""
    base = MorphedGrid1D.uniform(NX, NY, NZ, L0, W0, H_PLATE + 30.0)
    grid = base.concentrate(axis="x", center_frac=float(xi_m), strength=0.45)
    # Set bottom plate layers up to H_PLATE and top 2 layers spanning H_PLATE..H_PLATE+h_r
    zs = np.array([0.0, 0.5 * H_PLATE, H_PLATE, H_PLATE + 0.5 * float(h_r), H_PLATE + float(h_r)], dtype=np.float64)
    xx, yy, zz = np.meshgrid(grid.xs, grid.ys, zs, indexing="ij")
    coords = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    nny, nnz = NY + 1, NZ + 1

    def _nid(i: int, j: int, k: int) -> int:
        return (i * nny + j) * nnz + k

    conn = np.zeros((NX * NY * NZ, 8), dtype=np.int64)
    rho = np.ones(NX * NY * NZ, dtype=np.float64)
    e = 0
    for i in range(NX):
        xc = 0.5 * (float(grid.xs[i]) + float(grid.xs[i + 1]))
        dx_rib = abs(xc - float(xi_m) * L0)
        # Smooth rib transition across width RIB_HALF_W so SLSQP finite diffs are smooth
        rib_fac = float(1.0 / (1.0 + np.exp((dx_rib - RIB_HALF_W) / 4.0)))
        for j in range(NY):
            for k in range(NZ):
                conn[e] = [
                    _nid(i, j, k), _nid(i + 1, j, k), _nid(i + 1, j + 1, k), _nid(i, j + 1, k),
                    _nid(i, j, k + 1), _nid(i + 1, j, k + 1), _nid(i + 1, j + 1, k + 1), _nid(i, j + 1, k + 1),
                ]
                if k >= 2:
                    rho[e] = max(1e-4, rib_fac)
                e += 1
    um = UnstructuredMesh3D(coords, conn, "hex8", E0=E0, nu=NU, rho_mat=RHO_MAT)
    left = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], 0.0))
    right = np.flatnonzero(np.isclose(coords[:, 0], L0) & np.isclose(coords[:, 2], 0.0))
    fd = np.unique(np.concatenate([3 * left + 0, 3 * left + 1, 3 * left + 2, 3 * right + 2]))
    # Eccentric patch load centered at x = 0.60 * L0 on top of base plate (z = H_PLATE)
    f_glob = np.zeros(um.n_dof, dtype=np.float64)
    plate_top = np.flatnonzero(np.isclose(coords[:, 2], H_PLATE))
    dists = np.abs(coords[plate_top, 0] - 0.60 * L0)
    wts = np.exp(-0.5 * (dists / (0.12 * L0)) ** 2)
    wts /= max(float(np.sum(wts)), 1e-30)
    f_glob[3 * plate_top + 2] = LOAD_FZ * wts
    return um, rho, fd, f_glob, grid.xs


def _mass_g(um: UnstructuredMesh3D, rho: np.ndarray) -> float:
    return float(np.sum(rho * um.elem_volumes) * RHO_MAT * 1e6)


def _eval_fem(xi_m: float, h_r: float) -> dict[str, Any]:
    um, rho, fd, fg, xs = _build_morphed_rib_plate(xi_m, h_r)
    u, comp, fem = solve_unstructured_static_fem(um, fg, fd, rho=rho, penal=1.0)
    vm = fem.compute_element_von_mises(rho, u)
    solid_mask = rho >= 0.25
    return {
        "um": um, "rho": rho, "fd": fd, "fg": fg, "xs": xs, "u": u,
        "w_max": float(np.max(np.abs(u[2::3]))),
        "compliance": comp, "vm": vm * solid_mask,
        "vm_p99": float(np.percentile(vm[solid_mask], 99.0)),
        "mass_g": _mass_g(um, rho),
    }


def run_p07(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P07 rib-stiffened morphed plate DOE & SLSQP optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("리브/모핑 집중 위치", "ξ_m", "-", 0.25, 0.75, "5매듭 (0.25~0.75)"),
        DesignVarSpec("보강 리브 높이", "h_r", "mm", 10.0, 30.0, "4매듭 (10~30 mm)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    xi_g = np.linspace(0.25, 0.75, 5, dtype=np.float64)
    hr_g = np.linspace(10.0, 30.0, 4, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps = np.zeros((5, 4, n_dof), dtype=np.float64)
    for i, xm in enumerate(xi_g):
        for j, hr in enumerate(hr_g):
            snaps[i, j] = _eval_fem(float(xm), float(hr))["u"]
    surr = INNTDParametricSurrogate().fit([xi_g, hr_g], snaps, max_spatial_modes=12, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)
    assert surr.pod is not None and surr.pod.basis is not None
    pod_basis = surr.pod.basis

    nom = _eval_fem(0.50, 20.0)
    mass_allow = float(nom["mass_g"] * 1.03)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.10)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            xm, hr = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(xm, hr)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw = surr.predict([xm, hr])
            u_raw[ref["fd"]] = 0.0
            u_pred = u_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                u_pred, _rb, _ra, corrected, pcg_iters = solve_unstructured_track_d(
                    ref["um"], ref["fg"], ref["fd"], u_raw, pod_basis=pod_basis,
                    rho=ref["rho"], penal=1.0, res_tol=1e-2,
                )
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            w_raw = float(np.max(np.abs(u_raw[2::3])))
            w_pred = float(np.max(np.abs(u_pred[2::3])))
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[xm, hr],
                ref_value=ref["w_max"], pred_value=w_pred, raw_pred_value=w_raw,
                corrected=corrected, t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={"mass_g": ref["mass_g"], "pcg_iters": pcg_iters},
            )
            records.append(rec)
            details.append({"rec": rec, "w_raw": w_raw})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    # Report B: minimize w_max s.t. mass <= mass_allow
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    w0_scale = nom["w_max"]

    def _to_phys(z: np.ndarray) -> tuple[float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1])

    def _obj_fem(z: np.ndarray) -> float:
        return _eval_fem(*_to_phys(z))["w_max"] / w0_scale

    def _obj_surr(z: np.ndarray) -> float:
        xm, hr = _to_phys(z)
        u_p = surr.predict([xm, hr])
        return float(np.max(np.abs(u_p[2::3]))) / w0_scale

    def _cons_mass(z: np.ndarray) -> np.ndarray:
        um, rho, _, _, _ = _build_morphed_rib_plate(*_to_phys(z))
        return np.array([(mass_allow - _mass_g(um, rho)) / mass_allow], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(*_to_phys(z))
        return r["w_max"] / w0_scale, bool(r["mass_g"] <= mass_allow * 1.005), {"w_max_mm": r["w_max"], "mass_g": r["mass_g"]}

    z0 = (np.array([0.45, 20.0]) - lo) / span
    opt_res = run_parametric_opt_comparison(
        _obj_fem, _cons_mass, _obj_surr, _cons_mass, [(0.0, 1.0), (0.0, 1.0)], z0, _verify,
        t_offline_s=t_offline_s, maxiter=25, ftol=1e-5, eps=2e-3,
    )
    opt_res.x_fem = (lo + np.array(opt_res.x_fem) * span).tolist()
    opt_res.x_surr = (lo + np.array(opt_res.x_surr) * span).tolist()
    fem_opt = _eval_fem(*opt_res.x_fem)
    surr_opt = _eval_fem(*opt_res.x_surr)

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["w_raw"] - d["rec"].ref_value) / d["rec"].ref_value)
    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 면외 처짐 w_max", "mm", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "비아핀 메시 모핑 5×4 매듭"),
        make_raw_diff_row("OOD 코너 w_max (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["w_raw"], "외삽 모핑 미보정 오차"),
        make_raw_diff_row("OOD 코너 w_max (Track D)", "mm", "FEM", rep_ood["rec"].ref_value, "Track D", rep_ood["rec"].pred_value, f"POD-Galerkin+PCG {rep_ood['rec'].extra['pcg_iters']}회"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 w_max (정규화)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 면외 처짐 w_max", "mm", "Direct FEM", fem_opt["w_max"], "HiDeNN 검증", surr_opt["w_max"], "편심 하중(0.60L) 대응 리브 배치"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], f"상한 {mass_allow:.2f} g", fmt=".2f"),
    ]

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "MorphedGrid1D.concentrate로 리브 위치 ξ_m 주변에 절점을 집중 모핑했습니다. 비아핀 모핑이므로 OOD 코너에서는 Track D 보정이 필수입니다.",
        f"편심 집중 하중(x=0.60L)에 대해 최적화는 리브를 ξ_m*={opt_res.x_surr[0]:.3f}로 자동 이동시켜 면외 처짐을 최소화했습니다.",
    ]

    fem_vis = HiDeNNFEMSolver3D(surr_opt["um"], surr_opt["fd"], e_min_ratio=1e-6, penal=1.0)
    vm_vis = fem_vis.compute_element_von_mises(surr_opt["rho"], surr_opt["u"])
    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="w_max (mm)",
        draw_geom_fn=lambda ax: draw_unstructured_hex8_panel(
            ax, surr_opt["um"], vm_vis * (surr_opt["rho"] >= 0.25),
            f"① 최적 리브 플레이트 (ξ_m={opt_res.x_surr[0]:.2f}, h_r={opt_res.x_surr[1]:.1f})", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Track B (모핑) + Track D (OOD PCG)", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="최소 면외 처짐 w_max(ξ_m, h_r) / w0",
        constraints_desc=f"Mass(h_r) <= {mass_allow:.2f} g",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["메시 모핑", "치수"],
        track_label="Track B + D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="최소 면외 처짐 w_max(ξ_m, h_r) / w0",
        constraints_desc=f"Mass(h_r) <= {mass_allow:.2f} g",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=None,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start, extra={"mass_allow_g": mass_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p07()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
