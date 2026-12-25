"""Stage P — P02: Simply Supported Moving-Load Girder (Load Position + Height, Track B+ITD)."""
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
    CHiDeNNTDSolver3D,
    INNTDParametricSurrogate,
    build_itd_blending_from_fixed_dofs,
    compute_element_von_mises_3d,
    is_kratos_available,
    predict_and_correct_pcg,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification

BENCH_ID = "P02"
SLUG = "simply_supported_girder"
TITLE = "단순지지 이동하중 거더 (롤러 BC +ITD)"
L0, B0, H0 = 320.0, 40.0, 48.0
E0, NU, RHO_MAT = 70_000.0, 0.33, 2.7e-9
LOAD_FZ = -1500.0
NX, NY, NZ = 16, 3, 4


def _make_mesh_and_bc(sz: float) -> tuple[StructuredHexMesh3D, np.ndarray, Any]:
    mesh = StructuredHexMesh3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=B0, Lz=H0 * float(sz), E0=E0, nu=NU, rho_mat=RHO_MAT)
    pin = np.flatnonzero(np.isclose(mesh.coords[:, 0], 0.0) & np.isclose(mesh.coords[:, 2], mesh.zs[0]))
    roller = np.flatnonzero(np.isclose(mesh.coords[:, 0], L0) & np.isclose(mesh.coords[:, 2], mesh.zs[0]))
    fixed_dofs = np.unique(np.concatenate([3 * pin + 0, 3 * pin + 1, 3 * pin + 2, 3 * roller + 2]))
    itd = build_itd_blending_from_fixed_dofs(
        fixed_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords, delta_mm=mesh.dx * 1.5
    )
    return mesh, fixed_dofs, itd


def _moving_load(mesh: StructuredHexMesh3D, theta_x: float) -> np.ndarray:
    x_pos = float(np.clip(theta_x, 0.05, 0.95)) * mesh.Lx
    xs = np.linspace(0.0, mesh.Lx, mesh.nx + 1, dtype=np.float64)
    e = int(np.clip(int(np.searchsorted(xs, x_pos, side="right")) - 1, 0, mesh.nx - 1))
    w1 = (x_pos - xs[e]) / mesh.dx
    w0 = 1.0 - w1
    f = np.zeros(mesh.n_dof, dtype=np.float64)
    for ix, wt in ((e, w0), (e + 1, w1)):
        nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], xs[ix]) & np.isclose(mesh.coords[:, 2], mesh.zs[-1]))
        for nd in nodes:
            f[3 * int(nd) + 2] += wt * LOAD_FZ / len(nodes)
    return f


def _mass_g(sz: float) -> float:
    return float(L0 * B0 * (H0 * sz) * RHO_MAT * 1e6)


def _eval_fem(theta_x: float, sz: float) -> dict[str, Any]:
    mesh, fd, itd = _make_mesh_and_bc(sz)
    fg = _moving_load(mesh, theta_x)
    rho = np.ones((NX, NY, NZ), dtype=np.float64)
    k = mesh.assemble_K(rho, penal=1.0).tocsc()
    free = np.flatnonzero(~np.isin(np.arange(mesh.n_dof), fd))
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free] = splu(k[free][:, free].tocsc()).solve(fg[free])
    vm_e, _, _ = compute_element_von_mises_3d(mesh, u, edofs_of_mesh(mesh))
    return {
        "mesh": mesh,
        "fd": fd,
        "itd": itd,
        "fg": fg,
        "u": u,
        "u_max": float(np.max(np.abs(u))),
        "compliance": float(fg @ u),
        "vm_3d": vm_e.reshape(NX, NY, NZ),
        "vm_p99": float(np.percentile(vm_e, 99.0)),
        "mass_g": _mass_g(sz),
    }


def run_p02(output_dir: Path = STAGE_P_DEFAULT_OUT) -> dict[str, Any]:
    """Execute P02 simply supported moving-load girder DOE & optimization comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage_p_matplotlib(9)
    t_start = time.perf_counter()

    dvars = [
        DesignVarSpec("하중 위치비", "θ_x", "-", 0.25, 0.75, "5매듭 (0.25~0.75)"),
        DesignVarSpec("거더 높이 스케일", "s_z", "-", 0.75, 1.25, "5매듭 (0.75~1.25)"),
    ]
    bounds = [(v.lower, v.upper) for v in dvars]
    th_g = np.linspace(0.25, 0.75, 5, dtype=np.float64)
    sz_g = np.linspace(0.75, 1.25, 5, dtype=np.float64)

    t0 = time.perf_counter()
    n_dof = (NX + 1) * (NY + 1) * (NZ + 1) * 3
    snaps = np.zeros((len(th_g), len(sz_g), n_dof), dtype=np.float64)
    for i, th in enumerate(th_g):
        for j, sz in enumerate(sz_g):
            snaps[i, j] = _eval_fem(float(th), float(sz))["u"]
    surr = INNTDParametricSurrogate().fit(
        [th_g, sz_g], snaps, max_spatial_modes=12, interp_kind="chidenn_1d"
    )
    t_offline_s = float(time.perf_counter() - t0)

    # Nominal reference for constraint
    nom = _eval_fem(0.50, 1.00)
    u_allow = float(nom["u_max"] * 0.90)

    id_pts, ood_pts = generate_doe_points(bounds, n_id=16, include_ood=True, ood_margin_frac=0.10)
    records: list[DOEEvalRecord] = []
    details: list[dict[str, Any]] = []
    e_field = np.full((NX, NY, NZ), E0, dtype=np.float64)
    for split, pts in (("ID", id_pts), ("OOD", ood_pts)):
        for idx, pt in enumerate(pts):
            th, sz = float(pt[0]), float(pt[1])
            tf0 = time.perf_counter()
            ref = _eval_fem(th, sz)
            t_fem_ms = (time.perf_counter() - tf0) * 1000.0

            tp0 = time.perf_counter()
            u_raw = surr.predict([th, sz])
            u_raw[ref["fd"]] = 0.0  # +ITD hard enforcement
            u_pred = u_raw
            corrected = False
            pcg_iters = 0
            if split == "OOD":
                td = CHiDeNNTDSolver3D(nx=NX, ny=NY, nz=NZ, Lx=L0, Ly=B0, Lz=H0 * sz, E0=E0, nu=NU, use_chidenn=False)
                pc_res = predict_and_correct_pcg(
                    surr,
                    [th, sz],
                    td,
                    e_field,
                    ref["fg"],
                    fixed_dofs=ref["fd"],
                    blending=ref["itd"],
                    residual_tol=1e-2,
                    pcg_tol=1e-7,
                    max_pcg_iter=600,
                )
                u_pred = np.asarray(pc_res.u_out_glob, dtype=np.float64)
                corrected = bool(pc_res.corrected)
                pcg_iters = int(pc_res.pcg_iters)
            t_pred_ms = (time.perf_counter() - tp0) * 1000.0

            vm_p, _, _ = compute_element_von_mises_3d(ref["mesh"], u_pred, edofs_of_mesh(ref["mesh"]))
            bc_leak = float(np.max(np.abs(u_pred[ref["fd"]])))
            rec = DOEEvalRecord(
                sample_id=f"{split}_{idx + 1:02d}",
                split=split,
                params=[th, sz],
                ref_value=ref["u_max"],
                pred_value=float(np.max(np.abs(u_pred))),
                raw_pred_value=float(np.max(np.abs(u_raw))),
                corrected=corrected,
                t_fem_ms=t_fem_ms,
                t_pred_ms=t_pred_ms,
                extra={
                    "compliance_ref": ref["compliance"],
                    "compliance_pred": float(ref["fg"] @ u_pred),
                    "vm_p99_ref": ref["vm_p99"],
                    "vm_p99_pred": float(np.percentile(vm_p, 99.0)),
                    "bc_leak_mm": bc_leak,
                    "pcg_iters": pcg_iters,
                },
            )
            records.append(rec)
            details.append({"rec": rec, "u_raw_max": float(np.max(np.abs(u_raw)))})

    doe_sum = evaluate_doe_metrics(records, t_offline_s=t_offline_s, minimize_rank=True)

    # Report B: minimize mass/M0 + 0.25*(theta_x - 0.50)^2 s.t. u_max <= u_allow
    m0 = _mass_g(1.0)

    def _obj(x: np.ndarray) -> float:
        return _mass_g(float(x[1])) / m0 + 0.25 * (float(x[0]) - 0.50) ** 2

    def _cons_fem(x: np.ndarray) -> np.ndarray:
        r = _eval_fem(float(x[0]), float(x[1]))
        return np.array([(u_allow - r["u_max"]) / u_allow], dtype=np.float64)

    def _cons_surr(x: np.ndarray) -> np.ndarray:
        u_p = surr.predict([float(x[0]), float(x[1])])
        return np.array([(u_allow - float(np.max(np.abs(u_p)))) / u_allow], dtype=np.float64)

    def _verify(x: np.ndarray) -> tuple[float, bool, dict[str, float]]:
        r = _eval_fem(float(x[0]), float(x[1]))
        return (
            _obj(x),
            bool(r["u_max"] <= u_allow * 1.005),
            {"u_max_mm": r["u_max"], "vm_p99_mpa": r["vm_p99"], "mass_g": r["mass_g"]},
        )

    opt_res = run_parametric_opt_comparison(
        _obj,
        _cons_fem,
        _obj,
        _cons_surr,
        bounds,
        np.array([0.38, 1.12], dtype=np.float64),
        _verify,
        t_offline_s=t_offline_s,
        maxiter=30,
        ftol=1e-6,
        eps=1e-3,
    )
    fem_opt = _eval_fem(*opt_res.x_fem)
    surr_opt = _eval_fem(*opt_res.x_surr)

    kratos_check: dict[str, Any] | None = None
    if is_kratos_available():
        kr = run_kratos_static_verification(
            surr_opt["mesh"], np.ones((NX, NY, NZ)), surr_opt["fg"], penal=1.0, fixed_dofs=surr_opt["fd"]
        )
        u_l2_kr = float(np.linalg.norm(kr.u_glob - surr_opt["u"]) / max(float(np.linalg.norm(surr_opt["u"])), 1e-30))
        kratos_check = {
            "available": True,
            "u_l2_vs_fem": u_l2_kr,
            "kratos_u_max_mm": float(np.max(np.abs(kr.u_glob))),
            "fem_u_max_mm": surr_opt["u_max"],
        }

    worst_id = max([d for d in details if d["rec"].split == "ID"], key=lambda d: abs(d["rec"].pred_value - d["rec"].ref_value) / d["rec"].ref_value)
    rep_ood = max([d for d in details if d["rec"].split == "OOD"], key=lambda d: abs(d["u_raw_max"] - d["rec"].ref_value) / d["rec"].ref_value)
    max_bc_leak = max(r.extra["bc_leak_mm"] for r in records)

    raw_doe_rows = [
        make_raw_diff_row("ID 최악점 처짐 u_max", "mm", "FEM", worst_id["rec"].ref_value, "Track B+ITD", worst_id["rec"].pred_value, "5×5 매듭 C-HiDeNN 보간"),
        make_raw_diff_row("ID 최악점 컴플라이언스 C", "N·mm", "FEM", worst_id["rec"].extra["compliance_ref"], "Track B+ITD", worst_id["rec"].extra["compliance_pred"], "이동하중 에너지 응답", fmt=".2f"),
        make_raw_diff_row("ID 최악점 응력 σ_vM P99", "MPa", "FEM", worst_id["rec"].extra["vm_p99_ref"], "Track B+ITD", worst_id["rec"].extra["vm_p99_pred"], "3D 변형률 텐서 응력", fmt=".3f"),
        make_raw_diff_row("OOD 코너 u_max (Raw 단독)", "mm", "FEM", rep_ood["rec"].ref_value, "Track B Raw", rep_ood["u_raw_max"], "외삽 코너 미보정"),
        make_raw_diff_row("OOD 코너 u_max (Track D+ITD)", "mm", "FEM", rep_ood["rec"].ref_value, "Track D+ITD", rep_ood["rec"].pred_value, f"PCG {rep_ood['rec'].extra['pcg_iters']}회 보정"),
        make_raw_diff_row("롤러/핀 경계 누설 최대치", "mm", "목표", 0.0, "+ITD 최대", max_bc_leak, "비평면 롤러 BC 하드 강제", fmt=".2e"),
    ]
    raw_opt_rows = [
        make_raw_diff_row("최적 목적값", "-", "Direct FEM", opt_res.f_fem, "HiDeNN 검증", opt_res.f_surr_verified, f"변수 편차 {opt_res.max_param_diff_pct:.2f}%"),
        make_raw_diff_row("최적 질량 Mass", "g", "Direct FEM", fem_opt["mass_g"], "HiDeNN 검증", surr_opt["mass_g"], "변위 제한 최소 높이", fmt=".2f"),
        make_raw_diff_row("최적 처짐 u_max", "mm", "Direct FEM", fem_opt["u_max"], "HiDeNN 검증", surr_opt["u_max"], f"허용치 {u_allow:.4f} mm"),
        make_raw_diff_row("최적 응력 σ_vM P99", "MPa", "Direct FEM", fem_opt["vm_p99"], "HiDeNN 검증", surr_opt["vm_p99"], "최종 FEM 재평가", fmt=".3f"),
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
        f"비평면 단순지지 핀-롤러 경계조건에 +ITD 하드 블렌딩을 적용하여 전 {len(records)}개 DOE 점의 최대 BC 누설 {max_bc_leak:.2e} mm을 유지했습니다.",
        "이동하중 위치 θ_x 연속 선형 분배를 사용하여 25매듭 오프라인 학습만으로 ID/OOD 이동하중 스윕을 수행했습니다.",
    ]

    render_stage_p_dashboard(
        output_dir / png_name,
        title=f"[{BENCH_ID}] {TITLE} — DOE & 최적화 통합 대시보드",
        records=records,
        doe_summary=doe_sum,
        opt_res=opt_res,
        metric_label="u_max (mm)",
        draw_geom_fn=lambda ax: draw_structured_solid_panel(
            ax,
            surr_opt["mesh"],
            np.ones((NX, NY, NZ), dtype=bool),
            surr_opt["vm_3d"],
            f"① 최적 거더 σ_vM (θ_x={opt_res.x_surr[0]:.2f}, s_z={opt_res.x_surr[1]:.2f})",
            cbar_label="σ_vM (MPa)",
        ),
    )
    save_stage_p_doe_report(
        output_dir / doe_md_name,
        bench_id=BENCH_ID,
        title=TITLE,
        track_label="Track B+ITD + Track D+ITD (OOD)",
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
        objective_desc="Mass(s_z)/M0 + 0.25*(θ_x - 0.50)^2",
        constraints_desc=f"u_max <= {u_allow:.4f} mm",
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
        axis_tags=["하중 위치", "치수"],
        track_label="Track B+ITD + D",
        design_vars=dvars,
        doe_summary=doe_sum,
        doe_records=records,
        opt_res=opt_res,
        objective_desc="Mass(s_z)/M0 + 0.25*(θ_x - 0.50)^2",
        constraints_desc=f"u_max <= {u_allow:.4f} mm",
        raw_doe_rows=raw_doe_rows,
        raw_opt_rows=raw_opt_rows,
        kratos_check=kratos_check,
        gates=gates,
        artifacts={"json": json_name, "png": png_name, "doe_md": doe_md_name, "opt_md": opt_md_name},
        notes=notes,
        elapsed_s=time.perf_counter() - t_start,
        extra={"u_allow_mm": u_allow, "max_bc_leak_mm": max_bc_leak},
    )
    save_stage_p_json(output_dir / json_name, payload)
    return payload


if __name__ == "__main__":
    out = run_p02()
    print(f"[{BENCH_ID}] overall={out['gates']['overall_gate']} id_max={out['doe_summary']['id_max_rel_err_pct']:.3f}% opt_diff={out['opt_summary']['max_param_diff_pct']:.3f}% speedup={out['doe_summary']['online_speedup']:.1f}x")
