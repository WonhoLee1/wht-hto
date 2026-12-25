"""Stage P — P09: Lamé Thick-Walled Cylinder Housing (Pressure × Radius × Poisson vs Exact)."""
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
    HiDeNNFEMSolver3D,
    INNTDParametricSurrogate,
    UnstructuredMesh3D,
    is_kratos_available,
    run_kratos_unstructured_static_verification,
)
from wht_hto.solvers.hidenn_fem_solver import _isotropic_unit_d

BENCH_ID = "P09"
SLUG = "lame_cylinder_housing"
TITLE = "Lamé 압력용기 하우징 (내압 · 외반경 · 포아송비)"
A_IN, LZ, E0, RHO_MAT = 20.0, 20.0, 210_000.0, 7.85e-9
NR, NT, NZ = 6, 6, 2


def _lame_exact(r: np.ndarray, *, p_i: float, b: float, nu: float) -> dict[str, np.ndarray]:
    c = (A_IN**2 * p_i) / (b**2 - A_IN**2)
    sig_r = c * (1.0 - (b**2) / (r**2))
    sig_t = c * (1.0 + (b**2) / (r**2))
    sig_z = 2.0 * nu * c * np.ones_like(r)
    u_r = ((1.0 + nu) / E0) * c * ((1.0 - 2.0 * nu) * r + (b**2) / r)
    vm = np.sqrt(0.5 * ((sig_r - sig_t) ** 2 + (sig_t - sig_z) ** 2 + (sig_z - sig_r) ** 2))
    return {"u_r": u_r, "sig_r": sig_r, "sig_t": sig_t, "vm": vm}


def _build_lame_hex8(p_i: float, b: float, nu: float) -> tuple[UnstructuredMesh3D, np.ndarray, np.ndarray]:
    r_vals = np.linspace(A_IN, float(b), NR + 1, dtype=np.float64)
    t_vals = np.linspace(0.0, 0.5 * math.pi, NT + 1, dtype=np.float64)
    z_vals = np.linspace(0.0, LZ, NZ + 1, dtype=np.float64)

    def _nid(ir: int, it: int, iz: int) -> int:
        return (ir * (NT + 1) + it) * (NZ + 1) + iz

    coords = np.zeros(((NR + 1) * (NT + 1) * (NZ + 1), 3), dtype=np.float64)
    for ir, rv in enumerate(r_vals):
        for it, tv in enumerate(t_vals):
            for iz, zv in enumerate(z_vals):
                nid = _nid(ir, it, iz)
                coords[nid, 0] = rv * math.cos(tv)
                coords[nid, 1] = rv * math.sin(tv)
                coords[nid, 2] = zv

    conn = np.zeros((NR * NT * NZ, 8), dtype=np.int64)
    e = 0
    for ir in range(NR):
        for it in range(NT):
            for iz in range(NZ):
                conn[e] = [
                    _nid(ir, it, iz), _nid(ir + 1, it, iz), _nid(ir + 1, it + 1, iz), _nid(ir, it + 1, iz),
                    _nid(ir, it, iz + 1), _nid(ir + 1, it, iz + 1), _nid(ir + 1, it + 1, iz + 1), _nid(ir, it + 1, iz + 1),
                ]
                e += 1
    um = UnstructuredMesh3D(coords, conn, "hex8", E0=E0, nu=float(nu), rho_mat=RHO_MAT)
    x0 = np.flatnonzero(np.isclose(coords[:, 0], 0.0, atol=1e-9))
    y0 = np.flatnonzero(np.isclose(coords[:, 1], 0.0, atol=1e-9))
    z0 = np.flatnonzero(np.isclose(coords[:, 2], 0.0, atol=1e-9) | np.isclose(coords[:, 2], LZ, atol=1e-9))
    fd = np.unique(np.concatenate([3 * x0 + 0, 3 * y0 + 1, 3 * z0 + 2]))

    fg = np.zeros(um.n_dof, dtype=np.float64)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    for it in range(NT):
        t0, t1 = float(t_vals[it]), float(t_vals[it + 1])
        dt = t1 - t0
        for iz in range(NZ):
            z0v, z1v = float(z_vals[iz]), float(z_vals[iz + 1])
            dz = z1v - z0v
            fn = [_nid(0, it, iz), _nid(0, it + 1, iz), _nid(0, it + 1, iz + 1), _nid(0, it, iz + 1)]
            for xi in gp:
                th = 0.5 * (t0 + t1) + 0.5 * dt * xi
                nx_v, ny_v = math.cos(th), math.sin(th)
                for eta in gp:
                    n_s = [
                        0.25 * (1.0 - xi) * (1.0 - eta), 0.25 * (1.0 + xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 + eta), 0.25 * (1.0 - xi) * (1.0 + eta),
                    ]
                    d_a = (A_IN * 0.5 * dt) * (0.5 * dz)
                    for k_loc, nid in enumerate(fn):
                        fg[3 * nid + 0] += float(p_i) * nx_v * n_s[k_loc] * d_a
                        fg[3 * nid + 1] += float(p_i) * ny_v * n_s[k_loc] * d_a
    return um, fd, fg


def _inner_metrics(um: UnstructuredMesh3D, u: np.ndarray) -> dict[str, Any]:
    rn = np.hypot(um.coords[:, 0], um.coords[:, 1])
    in_mask = np.isclose(rn, A_IN, atol=1e-6)
    ur_inner = float(np.mean(np.hypot(u[0::3], u[1::3])[in_mask]))
    xi_n = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    et_n = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    zt_n = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    d_mat = um.E0 * _isotropic_unit_d(um.nu)
    dn_dxi = np.vstack([0.125 * xi_n, 0.125 * et_n, 0.125 * zt_n])
    u_mat = u.reshape(um.n_nodes, 3)
    vms = np.zeros(um.n_elems, dtype=np.float64)
    s_t = np.zeros(um.n_elems, dtype=np.float64)
    rs = np.zeros(um.n_elems, dtype=np.float64)
    for e in range(um.n_elems):
        cn = um.conn[e]
        xe = um.coords[cn]
        jac = dn_dxi @ xe
        dn_dx = np.linalg.solve(jac, dn_dxi)
        gu = u_mat[cn].T @ dn_dx.T
        eps = np.array([gu[0, 0], gu[1, 1], gu[2, 2], gu[0, 1] + gu[1, 0], gu[1, 2] + gu[2, 1], gu[0, 2] + gu[2, 0]])
        sig = d_mat @ eps
        sx, sy, sz, txy, tyz, tzx = sig
        vms[e] = math.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3.0 * (txy**2 + tyz**2 + tzx**2))
        cp = np.mean(xe, axis=0)
        rc = math.hypot(cp[0], cp[1])
        rs[e] = rc
        c, s = cp[0] / rc, cp[1] / rc
        s_t[e] = sx * s * s + sy * c * c - 2.0 * txy * c * s
    r_ring = float(np.min(rs))
    ring = np.isclose(rs, r_ring, atol=1e-6)
    return {"ur_inner": ur_inner, "sig_t_ring": float(np.mean(s_t[ring])), "vm_ring": float(np.mean(vms[ring])), "vm_all": vms, "r_ring": r_ring}


def _mass_g(b: float) -> float:
    return float(0.25 * math.pi * (float(b) ** 2 - A_IN**2) * LZ * RHO_MAT * 1e6)


def run_p09(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P09 Lamé thick-walled cylinder 3-variable DOE & optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("내압", "p_i", "MPa", 40.0, 140.0, "물리 선형 중첩 (기준 p=1 MPa)"),
        DesignVarSpec("외반경", "b", "mm", 32.0, 52.0, "5매듭 (32~52 mm)"),
        DesignVarSpec("포아송비", "ν", "-", 0.22, 0.40, "4매듭 (0.22~0.40)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    b_g = np.linspace(32.0, 52.0, 5, dtype=np.float64)
    nu_g = np.linspace(0.22, 0.40, 4, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NR + 1) * (NT + 1) * (NZ + 1) * 3
    snaps = np.zeros((5, 4, n_dof), dtype=np.float64)
    for i, bv in enumerate(b_g):
        for j, nuv in enumerate(nu_g):
            um, fd, fg = _build_lame_hex8(1.0, float(bv), float(nuv))
            snaps[i, j] = solve_unstructured_static_fem(um, fg, fd)[0]
    surr = INNTDParametricSurrogate().fit([b_g, nu_g], snaps, max_spatial_modes=12, interp_kind="chidenn_1d")
    t_offline_s = float(time.perf_counter() - t0)
    assert surr.pod is not None and surr.pod.basis is not None
    pod_basis = surr.pod.basis

    def _eval_fem(pi: float, b: float, nu: float) -> dict[str, Any]:
        um, fd, fg = _build_lame_hex8(pi, b, nu)
        u, comp, _ = solve_unstructured_static_fem(um, fg, fd)
        m = _inner_metrics(um, u)
        ex = _lame_exact(np.array([A_IN, m["r_ring"]]), p_i=pi, b=b, nu=nu)
        return {
            "um": um, "fd": fd, "fg": fg, "u": u, "compliance": comp,
            "mass_g": _mass_g(b), "ex_ur": float(ex["u_r"][0]), "ex_sigt_ring": float(ex["sig_t"][1]), "ex_vm_ring": float(ex["vm"][1]),
            **m,
        }

    nom = _eval_fem(100.0, 40.0, 0.30)
    vm_allow = float(nom["vm_ring"] * 0.92)
    ur_allow = float(nom["ur_inner"] * 0.95)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.08)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            pi, bv, nuv = float(pt[0]), float(pt[1]), float(pt[2])
            tf0 = time.perf_counter()
            ref = _eval_fem(pi, bv, nuv)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw = pi * surr.predict([bv, nuv])
            u_raw[ref["fd"]] = 0.0
            u_pred = u_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                u_pred, _rb, _ra, corrected, pcg_iters = solve_unstructured_track_d(
                    ref["um"], ref["fg"], ref["fd"], u_raw, pod_basis=pod_basis, res_tol=1e-2
                )
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            m_raw = _inner_metrics(ref["um"], u_raw)
            m_pred = _inner_metrics(ref["um"], u_pred)
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}", split=split, params=[pi, bv, nuv],
                ref_value=ref["ur_inner"], pred_value=m_pred["ur_inner"],
                raw_pred_value=m_raw["ur_inner"], corrected=corrected,
                t_fem_ms=t_fem_ms, t_pred_ms=t_pred_ms,
                extra={
                    "ex_ur": ref["ex_ur"], "sig_t_ref": ref["sig_t_ring"], "sig_t_pred": m_pred["sig_t_ring"],
                    "ex_sigt": ref["ex_sigt_ring"], "vm_ref": ref["vm_ring"], "vm_pred": m_pred["vm_ring"],
                    "pcg_iters": pcg_iters,
                },
            )
            records.append(rec)
            details.append({"rec": rec, "ur_raw": m_raw["ur_inner"]})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    m0 = nom["mass_g"]

    def _to_phys(z: np.ndarray) -> tuple[float, float, float]:
        p = lo + z * span
        return float(p[0]), float(p[1]), float(p[2])

    def _obj(z: np.ndarray) -> float:
        pi, bv, _nuv = _to_phys(z)
        return (_mass_g(bv) / m0) / max(pi / 100.0, 1e-6)

    def _cons_fem(z: np.ndarray) -> np.ndarray:
        pi, bv, nuv = _to_phys(z)
        r = _eval_fem(pi, bv, nuv)
        return np.array([(vm_allow - r["vm_ring"]) / vm_allow, (ur_allow - r["ur_inner"]) / ur_allow, (pi - 100.0) / 100.0], dtype=np.float64)

    def _cons_surr(z: np.ndarray) -> np.ndarray:
        pi, bv, nuv = _to_phys(z)
        um, fd, _ = _build_lame_hex8(pi, bv, nuv)
        u_p = pi * surr.predict([bv, nuv])
        u_p[fd] = 0.0
        mp = _inner_metrics(um, u_p)
        return np.array([(vm_allow - mp["vm_ring"]) / vm_allow, (ur_allow - mp["ur_inner"]) / ur_allow, (pi - 100.0) / 100.0], dtype=np.float64)

    def _verify(z: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        pi, bv, nuv = _to_phys(z)
        r = _eval_fem(pi, bv, nuv)
        ok = (r["vm_ring"] <= vm_allow * 1.01) and (r["ur_inner"] <= ur_allow * 1.01) and (pi >= 99.9)
        return _obj(z), ok, {"vm_ring_mpa": r["vm_ring"], "ur_inner_mm": r["ur_inner"], "mass_g": r["mass_g"]}

    z0 = (np.array([105.0, 44.0, 0.30]) - lo) / span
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
        kr = run_kratos_unstructured_static_verification(surr_opt["um"], surr_opt["fg"], fixed_dofs=surr_opt["fd"])
        u_l2_kr = float(np.linalg.norm(kr.u_glob - surr_opt["u"]) / max(float(np.linalg.norm(surr_opt["u"])), 1e-30))
        kratos_check = {
            "available": True, "u_l2_vs_fem": u_l2_kr,
            "kratos_u_max_mm": float(np.max(np.abs(kr.u_glob))), "fem_u_max_mm": float(np.max(np.abs(surr_opt["u"]))),
        }

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["ur_raw"] - d["rec"].ref_value) / d["rec"].ref_value)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 내벽 u_r(a) (vs FEM)", "mm", "FEM", worst_id["rec"].ref_value, "Track B", worst_id["rec"].pred_value, "내압 선형 중첩 + (b, ν) 5×4", fmt=".5f"),
        make_raw_diff_row("ID 최악점 내벽 u_r(a) (vs 엄밀해)", "mm", "Lamé 엄밀", worst_id["rec"].extra["ex_ur"], "Track B", worst_id["rec"].pred_value, "Body-Fitted Hex8 6×6×2 이산화", fmt=".5f"),
        make_raw_diff_row("ID 최악점 원주응력 σ_θ (vs 엄밀해)", "MPa", "Lamé 엄밀", worst_id["rec"].extra["ex_sigt"], "Track B", worst_id["rec"].extra["sig_t_pred"], "내측 링 요소 중심 평가", fmt=".2f"),
        make_raw_diff_row("OOD 코너 u_r(a) (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["ur_raw"], "외삽 코너 미보정", fmt=".5f"),
        make_raw_diff_row("OOD 코너 u_r(a) (Track E/D)", "mm", "FEM", rep_ood["rec"].ref_value, "Track E/D", rep_ood["rec"].pred_value, f"POD-Galerkin+PCG {rep_ood['rec'].extra['pcg_iters']}회", fmt=".5f"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 목적값 (Mass/내압)", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 외반경 질량 Mass (1/4)", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], f"b*={opt_res.x_surr[1]:.2f} mm", fmt=".2f"),
        make_raw_diff_row("최적 내측 링 σ_vM", "MPa", "Direct FEM", fem_opt["vm_ring"], "HiDeNN 검증", surr_opt["vm_ring"], f"상한 {vm_allow:.2f} MPa", fmt=".2f"),
        make_raw_diff_row("최적 내벽 u_r(a)", "mm", "Direct FEM", fem_opt["ur_inner"], "HiDeNN 검증", surr_opt["ur_inner"], f"상한 {ur_allow:.5f} mm", fmt=".5f"),
    ]
    if kratos_check:
        raw_opt_rows.append(
            make_raw_diff_row("Kratos 10.4.4 u_max 교차검증", "mm", "FEM", kratos_check["fem_u_max_mm"], "Kratos 10.4.4", kratos_check["kratos_u_max_mm"], f"u_L2={kratos_check['u_l2_vs_fem']:.2e}", fmt=".5f")
        )

    gates = classify_stage_p_gate(doe_sum, opt_res)
    png_name = f"{BENCH_ID.lower()}_{SLUG}_dashboard.png"
    doe_md_name = f"{BENCH_ID.lower()}_{SLUG}_doe_report.md"
    opt_md_name = f"{BENCH_ID.lower()}_{SLUG}_opt_report.md"
    json_name = f"{BENCH_ID.lower()}_{SLUG}.json"
    notes = [
        "하중(내압 p_i) × 치수(외반경 b) × 재료(포아송비 ν) 3변수를 엄밀 Lamé 해석해 및 Kratos 10.4.4와 3-Way 대조했습니다.",
        "내압은 선형 중첩으로 정확히 분리하고, (b, ν) 2D 공간만 5×4=20매듭으로 사전 학습했습니다.",
    ]

    _ = HiDeNNFEMSolver3D
    render_stage_p_dashboard(
        output_dir / png_name, title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records, doe_summary=doe_sum, opt_res=opt_res, metric_label="u_r(a) (mm)",
        draw_geom_fn=lambda ax: draw_unstructured_hex8_panel(
            ax, surr_opt["um"], surr_opt["vm_all"],
            f"① 최적 Lamé 원통 σ_vM (b={opt_res.x_surr[1]:.1f} mm)", cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name, bench_id=BENCH_ID, title=TITLE,
        track_label="Body-Fitted Track B + Track E/D (OOD) vs Lamé 엄밀해", design_vars=dvars,
        doe_summary=doe_sum, raw_rows=raw_doe_rows, png_rel_name=png_name,
        gate_status=gates["overall_gate"], notes=notes,
    )
    save_stage_p_opt_report(
        output_dir / opt_md_name, bench_id=BENCH_ID, title=TITLE,
        objective_desc="(Mass / M0) / (p_i / 100)",
        constraints_desc=f"σ_vM <= {vm_allow:.2f} MPa, u_r <= {ur_allow:.5f} mm, p_i >= 100 MPa",
        design_vars=dvars, opt_res=opt_res, raw_rows=raw_opt_rows,
        png_rel_name=png_name, gate_status=gates["opt_gate"], notes=notes,
    )
    payload = build_stage_p_payload(
        bench_id=BENCH_ID, slug=SLUG, title=TITLE, axis_tags=["하중 크기", "치수", "재료 ν"],
        track_label="Body-Fitted B + E/D", design_vars=dvars, doe_summary=doe_sum,
        doe_records=records, opt_res=opt_res,
        objective_desc="(Mass / M0) / (p_i / 100)",
        constraints_desc=f"σ_vM <= {vm_allow:.2f} MPa, u_r <= {ur_allow:.5f} mm, p_i >= 100 MPa",
        raw_doe_rows=raw_doe_rows, raw_opt_rows=raw_opt_rows, kratos_check=kratos_check,
        gates=gates, artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes, elapsed_s=time.perf_counter() - t_start,
        extra={"vm_allow_mpa": vm_allow, "ur_allow_mm": ur_allow},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p09()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
