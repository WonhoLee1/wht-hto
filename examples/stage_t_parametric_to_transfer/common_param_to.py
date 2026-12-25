"""Shared 4-way benchmark harness for Stage T (parametric load/support TO transfer + Kratos 10.4.4)."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ParametricTOSurrogate,
    TopologyPanelSpec,
    compute_element_von_mises_3d,
    compute_topology_iou,
    is_kratos_available,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.optimization.regularization import compute_grayness_mnd
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity

STAGE_T_DEFAULT_OUT = Path(__file__).resolve().parents[2] / "outputs" / "stage_t"


@dataclass
class QuerySpec:
    """Single unseen evaluation query for Stage T transfer verification."""

    label: str
    regime: Literal["ID", "OOD", "BC_TYPE"]
    params: tuple[float, ...]
    build_problem: Callable[[tuple[float, ...]], DesignProblem]
    build_eval_load: Callable[[DesignProblem, tuple[float, ...]], tuple[np.ndarray, np.ndarray]]
    note: str = ""
    extra_solve_kwargs: dict[str, Any] = field(default_factory=dict)


def _edofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    conn = np.asarray(mesh.conn, dtype=np.int64)
    return np.stack([3 * conn + 0, 3 * conn + 1, 3 * conn + 2], axis=2).reshape(mesh.n_elems, 24)


def _fixed_dofs_of(prob: DesignProblem) -> np.ndarray:
    if prob.fixed_dofs is not None:
        return np.unique(np.asarray(prob.fixed_dofs, dtype=np.int64).ravel())
    return np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))


def assemble_rbe_force_vector(
    prob: DesignProblem,
    force_N: Sequence[float],
    moment_Nmm: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Assemble global nodal load matching ``DesignProblem.solve()`` centroid convention (``ref_point=None``)."""
    f_rbe = distribute_6dof_rbe_load(
        prob.mesh.coords,
        prob.load_nodes,
        np.asarray(force_N, dtype=np.float64),
        np.asarray(moment_Nmm, dtype=np.float64),
        ref_point=None,
    )
    f_glob = np.zeros(prob.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
    return f_glob


def _solve_py_static_and_vm(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    penal: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    k_ff = mesh.assemble_K(rho_3d, penal=penal)[free_dofs][:, free_dofs].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = splu(k_ff).solve(f_glob[free_dofs])
    vm, _, _ = compute_element_von_mises_3d(mesh, u, _edofs(mesh))
    vm_3d = vm.reshape(mesh.nx, mesh.ny, mesh.nz)
    solid = rho_3d >= 0.45
    vm_sol = vm_3d[solid] if np.any(solid) else vm
    u_norms = np.linalg.norm(u.reshape(mesh.n_nodes, 3), axis=1)
    return u, vm_3d, float(np.max(u_norms)), float(np.max(vm_sol)), float(np.percentile(vm_sol, 99.0))


def _raw_row(
    item: str,
    unit: str,
    ref_label: str,
    ref_val: float,
    test_label: str,
    test_val: float,
    cause: str,
    *,
    fmt: str = ".3f",
) -> dict[str, Any]:
    rf, tf = float(ref_val), float(test_val)
    delta = tf - rf
    rel_pct = abs(delta) / max(abs(rf), 1e-30) * 100.0 if abs(rf) > 1e-30 else (0.0 if abs(delta) <= 1e-30 else 100.0)
    return {
        "item": str(item),
        "unit": str(unit),
        "ref_label": str(ref_label),
        "ref_val": rf,
        "test_label": str(test_label),
        "test_val": tf,
        "delta": delta,
        "rel_err_pct": rel_pct,
        "accuracy_pct": max(0.0, 100.0 - rel_pct),
        "cause": str(cause),
        "fmt": fmt,
    }


def _classify_zs_gate(id_metrics: list[dict[str, Any]]) -> str:
    if not id_metrics:
        return "No-Go"
    if all(m["iou_vs_fem_pct"] >= 85.0 and m["c_kratos_rel_err_pct"] <= 5.0 and m["connected_26"] for m in id_metrics):
        return "Go"
    if all(m["iou_vs_fem_pct"] >= 70.0 and m["c_kratos_rel_err_pct"] <= 15.0 and m["connected_26"] for m in id_metrics):
        return "Conditional-Go"
    return "No-Go"


def _classify_warm_gate(id_metrics: list[dict[str, Any]]) -> str:
    if not id_metrics:
        return "No-Go"
    if all(
        m["iou_vs_fem_pct"] >= 85.0
        and m["c_kratos_rel_err_pct"] <= 3.0
        and m["connected_26"]
        and m["speedup_vs_cold_fem"] >= 1.5
        for m in id_metrics
    ):
        return "Go"
    if all(
        m["iou_vs_fem_pct"] >= 75.0
        and m["c_kratos_rel_err_pct"] <= 10.0
        and m["connected_26"]
        for m in id_metrics
    ):
        return "Conditional-Go"
    return "No-Go"


def _verify_topology(
    prob: DesignProblem,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    kr_active: bool,
    penal: float = 3.0,
) -> dict[str, Any]:
    mesh = prob.mesh
    u_py, vm_py_3d, u_py_max, vm_py_max, vm_py_p99 = _solve_py_static_and_vm(
        mesh, rho_3d, f_glob, fixed_dofs, penal=penal
    )
    c_py = float(f_glob @ u_py)
    hub_bc_elems = np.zeros(mesh.n_elems, dtype=bool)
    hub_bc_elems[mesh.elements_touching_nodes(prob.fixed_nodes)] = True
    hub_ld_elems = np.zeros(mesh.n_elems, dtype=bool)
    hub_ld_elems[mesh.elements_touching_nodes(prob.load_nodes)] = True
    hub_bc_mask = hub_bc_elems.reshape(mesh.nx, mesh.ny, mesh.nz) & (~prob.void_mask)
    hub_ld_mask = hub_ld_elems.reshape(mesh.nx, mesh.ny, mesh.nz) & (~prob.void_mask)
    conn = check_and_clean_connectivity(
        rho_3d, solid_threshold=0.45, hub_a_mask=hub_bc_mask, hub_b_mask=hub_ld_mask
    )
    design_mask = (~prob.void_mask) & (~prob.non_design_mask)
    mnd_pct = float(compute_grayness_mnd(rho_3d, design_mask))
    field_3d = vm_py_3d * (rho_3d >= 0.45)
    c_kr = c_py
    max_disp = u_py_max
    vm_max = vm_py_max
    vm_p99 = vm_py_p99
    u_rel_kr: float | None = None
    if kr_active:
        kr = run_kratos_static_verification(mesh, rho_3d, f_glob, penal=penal, fixed_dofs=fixed_dofs)
        u_rel_kr = float(np.linalg.norm(kr.u_glob - u_py) / max(float(np.linalg.norm(u_py)), 1e-18))
        field_3d = np.asarray(kr.elem_vm_3d, dtype=np.float64) * (rho_3d >= 0.45)
        c_kr = float(f_glob @ kr.u_glob)
        max_disp = float(kr.max_disp_mm)
        vm_max = float(kr.vm_max_mpa)
        vm_p99 = float(kr.vm_p99_mpa)
    return {
        "c_py_fem_Nmm": round(c_py, 3),
        "c_kratos_Nmm": round(c_kr, 3),
        "max_disp_mm": round(max_disp, 5),
        "vm_max_mpa": round(vm_max, 3),
        "vm_p99_mpa": round(vm_p99, 3),
        "grayness_mnd_pct": round(mnd_pct, 2),
        "connected_26": bool(conn.hubs_connected_26),
        "u_rel_err_py": None if u_rel_kr is None else float(f"{u_rel_kr:.3e}"),
        "field_3d": field_3d,
    }


def run_stage_t_benchmark(
    *,
    bench_id: str,
    slug: str,
    title: str,
    subtitle: str,
    axis_label: str,
    param_names: list[str],
    train_grids: list[np.ndarray],
    build_train_problem: Callable[[tuple[float, ...]], DesignProblem],
    query_specs: list[QuerySpec],
    vol_frac: float,
    n_iter_cold: int = 24,
    n_iter_warm: int = 8,
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "oc",
    train_solver_mode: Literal["fem_3d", "hidenn_pcg"] = "hidenn_pcg",
    use_itd_bc: bool = True,
    warm_beta_init: float = 3.0,
    beta_max: float = 8.0,
    extra_solve_kwargs: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    use_kratos: bool = True,
    output_dir: Path = STAGE_T_DEFAULT_OUT,
) -> dict[str, Any]:
    """Execute a complete 4-way parametric TO transfer benchmark with Kratos 10.4.4 verification."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_active = bool(use_kratos and is_kratos_available())
    ver_label = "Kratos 10.4.4 독립 검증" if kr_active else "Python 3D FEM 자체 검증"
    base_kw = dict(extra_solve_kwargs or {})

    # --- Offline Stage: solve training snapshot grid & fit ParametricTOSurrogate ---
    t_off0 = time.perf_counter()
    grids_arr = [np.asarray(g, dtype=np.float64).ravel() for g in train_grids]
    grid_shape = tuple(int(g.size) for g in grids_arr)
    prob_ref0 = build_train_problem(tuple(float(g[0]) for g in grids_arr))
    nx, ny, nz = prob_ref0.mesh.nx, prob_ref0.mesh.ny, prob_ref0.mesh.nz
    snaps = np.zeros((*grid_shape, nx, ny, nz), dtype=np.float64)

    print(
        f"=== [{bench_id}] {title} ({nx}×{ny}×{nz} = {prob_ref0.mesh.n_elems:,} el, "
        f"{prob_ref0.mesh.n_dof:,} DoF, train={math.prod(grid_shape)}, kratos={kr_active}) ===",
        flush=True,
    )
    for midx in np.ndindex(*grid_shape):
        p_tuple = tuple(float(grids_arr[a][midx[a]]) for a in range(len(grids_arr)))
        p_tr = build_train_problem(p_tuple)
        res_tr = p_tr.solve(
            vol_frac=vol_frac,
            n_iter=n_iter_cold,
            optimizer=optimizer,
            solver_mode=train_solver_mode,
            use_rb_recycle=(train_solver_mode == "hidenn_pcg"),
            use_itd_bc=(use_itd_bc and train_solver_mode == "hidenn_pcg"),
            beta_max=beta_max,
            **base_kw,
        )
        snaps[midx] = np.asarray(res_tr.rho_3d, dtype=np.float64)

    surrogate = ParametricTOSurrogate().fit(
        grids_arr,
        snaps,
        void_mask=prob_ref0.void_mask,
        non_design_mask=prob_ref0.non_design_mask,
        interp_kind="chidenn_1d",
    )
    t_offline_s = float(time.perf_counter() - t_off0)
    print(f"  [Offline] {surrogate.n_snapshots} snapshots + INN-TD fit in {t_offline_s:.2f}s", flush=True)

    # --- Online Stage: 4-way comparison on every unseen query ---
    queries_out: list[dict[str, Any]] = []
    panel_cache: dict[str, dict[str, Any]] = {}
    for q in query_specs:
        q_kw = {**base_kw, **q.extra_solve_kwargs}
        p_cf = q.build_problem(q.params)
        f_glob, fixed_dofs = q.build_eval_load(p_cf, q.params)

        # 1) Cold fem_3d (reference truth)
        t0 = time.perf_counter()
        res_cf = p_cf.solve(
            vol_frac=vol_frac,
            n_iter=n_iter_cold,
            optimizer=optimizer,
            solver_mode="fem_3d",
            beta_max=beta_max,
            **q_kw,
        )
        t_cf = float(time.perf_counter() - t0)
        rho_cf = np.asarray(res_cf.rho_3d, dtype=np.float64)
        ver_cf = _verify_topology(p_cf, rho_cf, f_glob, fixed_dofs, kr_active=kr_active)

        # 2) Zero-Shot INN-TD (0 physics iterations)
        p_zs = q.build_problem(q.params)
        rho_zs, t_zs = surrogate.predict_zero_shot(q.params, vol_frac=vol_frac)
        ver_zs = _verify_topology(p_zs, rho_zs, f_glob, fixed_dofs, kr_active=kr_active)

        # 3) Warm + Deflated RB-TO + ITD (Layer 1+2+3)
        p_wm = q.build_problem(q.params)
        t0 = time.perf_counter()
        res_wm, _, _ = surrogate.solve_warm_reopt(
            p_wm,
            q.params,
            vol_frac=vol_frac,
            n_iter_warm=n_iter_warm,
            optimizer=optimizer,
            solver_mode="hidenn_pcg" if use_itd_bc else "fem_3d",
            use_rb_recycle=use_itd_bc,
            use_itd_bc=use_itd_bc,
            beta_init=warm_beta_init,
            beta_max=beta_max,
            **q_kw,
        )
        t_wm = float(time.perf_counter() - t0)
        rho_wm = np.asarray(res_wm.rho_3d, dtype=np.float64)
        ver_wm = _verify_topology(p_wm, rho_wm, f_glob, fixed_dofs, kr_active=kr_active)

        # 4) Cold RB-TO + ITD (same cold iteration budget, 0 B 3D K)
        p_cr = q.build_problem(q.params)
        t0 = time.perf_counter()
        res_cr = p_cr.solve(
            vol_frac=vol_frac,
            n_iter=n_iter_cold,
            optimizer=optimizer,
            solver_mode="hidenn_pcg" if use_itd_bc else "fem_3d",
            use_rb_recycle=use_itd_bc,
            use_itd_bc=use_itd_bc,
            beta_max=beta_max,
            **q_kw,
        )
        t_cr = float(time.perf_counter() - t0)
        rho_cr = np.asarray(res_cr.rho_3d, dtype=np.float64)
        ver_cr = _verify_topology(p_cr, rho_cr, f_glob, fixed_dofs, kr_active=kr_active)

        c_ref = ver_cf["c_kratos_Nmm"]

        def _pack(
            label: str,
            elapsed: float,
            rho: np.ndarray,
            ver: dict[str, Any],
            res_obj: Any | None,
            _rho_cf: np.ndarray = rho_cf,
            _c_ref: float = c_ref,
            _t_cf: float = t_cf,
        ) -> dict[str, Any]:
            iou = 100.0 if label == "Cold fem_3d" else float(compute_topology_iou(rho, _rho_cf, threshold=0.45)) * 100.0
            c_err = 0.0 if label == "Cold fem_3d" else abs(ver["c_kratos_Nmm"] - _c_ref) / max(abs(_c_ref), 1e-30) * 100.0
            sp = _t_cf / max(elapsed, 1e-6)
            return {
                "label": label,
                "elapsed_s": round(elapsed, 4 if elapsed < 0.1 else 2),
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "c_opt_final_Nmm": round(float(res_obj.compliance_history[-1]), 3) if res_obj is not None else ver["c_py_fem_Nmm"],
                "c_py_fem_Nmm": ver["c_py_fem_Nmm"],
                "c_kratos_Nmm": ver["c_kratos_Nmm"],
                "c_kratos_rel_err_pct": round(c_err, 2),
                "iou_vs_fem_pct": round(iou, 2),
                "max_disp_mm": ver["max_disp_mm"],
                "vm_p99_mpa": ver["vm_p99_mpa"],
                "vm_max_mpa": ver["vm_max_mpa"],
                "grayness_mnd_pct": ver["grayness_mnd_pct"],
                "connected_26": ver["connected_26"],
                "u_rel_err_py": ver["u_rel_err_py"],
                "speedup_vs_cold_fem": round(sp, 2),
                "total_pcg_iters": int(res_obj.metadata.get("total_pcg_iters", 0)) if res_obj is not None else 0,
            }

        m_cf = _pack("Cold fem_3d", t_cf, rho_cf, ver_cf, res_cf)
        m_zs = _pack("Zero-Shot INN-TD", t_zs, rho_zs, ver_zs, None)
        m_wm = _pack("Warm+RB-TO", t_wm, rho_wm, ver_wm, res_wm)
        m_cr = _pack("Cold RB-TO", t_cr, rho_cr, ver_cr, res_cr)
        save_per_q = max(t_cf - t_wm, 1e-6)
        n_be_warm = math.ceil(t_offline_s / save_per_q) if t_cf > t_wm else -1

        q_record = {
            "label": q.label,
            "regime": q.regime,
            "params": [round(float(v), 4) for v in q.params],
            "note": q.note,
            "n_be_warm": n_be_warm,
            "methods": {
                "cold_fem": m_cf,
                "zero_shot": m_zs,
                "warm_rb_to": m_wm,
                "cold_rb_to": m_cr,
            },
        }
        queries_out.append(q_record)
        panel_cache[q.label] = {
            "mesh": p_cf.mesh,
            "rho_cf": rho_cf, "field_cf": ver_cf["field_3d"], "m_cf": m_cf,
            "rho_zs": rho_zs, "field_zs": ver_zs["field_3d"], "m_zs": m_zs,
            "rho_wm": rho_wm, "field_wm": ver_wm["field_3d"], "m_wm": m_wm,
            "regime": q.regime, "label": q.label,
        }
        print(
            f"  [{q.regime:7s}] {q.label:20s} | CF={t_cf:5.1f}s C={m_cf['c_kratos_Nmm']:7.2f} | "
            f"ZS={m_zs['elapsed_ms']:5.2f}ms IoU={m_zs['iou_vs_fem_pct']:5.1f}% Err={m_zs['c_kratos_rel_err_pct']:5.1f}% {'OK' if m_zs['connected_26'] else 'W'} | "
            f"WM={t_wm:5.1f}s({m_wm['speedup_vs_cold_fem']:4.1f}×) IoU={m_wm['iou_vs_fem_pct']:5.1f}% Err={m_wm['c_kratos_rel_err_pct']:4.1f}% {'OK' if m_wm['connected_26'] else 'W'}",
            flush=True,
        )

    id_zs = [q["methods"]["zero_shot"] for q in queries_out if q["regime"] == "ID"]
    id_wm = [q["methods"]["warm_rb_to"] for q in queries_out if q["regime"] == "ID"]
    zs_gate = _classify_zs_gate(id_zs)
    wm_gate = _classify_warm_gate(id_wm)
    valid_nbe = [q["n_be_warm"] for q in queries_out if q["regime"] == "ID" and q["n_be_warm"] > 0]
    avg_nbe = round(sum(valid_nbe) / len(valid_nbe)) if valid_nbe else -1

    # Raw 1:1 physical comparison table across all queries
    raw_comparisons: list[dict[str, Any]] = []
    for q in queries_out:
        mc = q["methods"]["cold_fem"]
        mz = q["methods"]["zero_shot"]
        mw = q["methods"]["warm_rb_to"]
        raw_comparisons.append(_raw_row(f"[{q['regime']}] {q['label']} C_Kratos (ZS vs CF)", "N·mm", "Cold fem_3d", mc["c_kratos_Nmm"], "Zero-Shot", mz["c_kratos_Nmm"], f"IoU {mz['iou_vs_fem_pct']:.1f}%, {mz['elapsed_ms']:.2f}ms", fmt=".2f"))
        raw_comparisons.append(_raw_row(f"[{q['regime']}] {q['label']} C_Kratos (Warm vs CF)", "N·mm", "Cold fem_3d", mc["c_kratos_Nmm"], "Warm+RB-TO", mw["c_kratos_Nmm"], f"IoU {mw['iou_vs_fem_pct']:.1f}%, {mw['speedup_vs_cold_fem']:.1f}×", fmt=".2f"))
        raw_comparisons.append(_raw_row(f"[{q['regime']}] {q['label']} σ_vM P99 (Warm vs CF)", "MPa", "Cold fem_3d", mc["vm_p99_mpa"], "Warm+RB-TO", mw["vm_p99_mpa"], ver_label, fmt=".3f"))

    # Select representative ID query and OOD/BC_TYPE query for 4-panel pasteljet MPa dashboard
    rep_id = next((q for q in queries_out if q["regime"] == "ID"), queries_out[0])
    rep_ood = next((q for q in queries_out if q["regime"] in ("BC_TYPE", "OOD")), queries_out[-1])
    pc_id = panel_cache[rep_id["label"]]
    pc_ood = panel_cache[rep_ood["label"]]

    png_name = f"{bench_id.lower()}_{slug}_dashboard.png"
    md_name = f"{bench_id.lower()}_{slug}_report.md"
    json_name = f"{bench_id.lower()}_{slug}_summary.json"

    def _plot_iou_bars(ax: Any) -> None:
        x = np.arange(len(queries_out))
        w = 0.27
        iou_z = [q["methods"]["zero_shot"]["iou_vs_fem_pct"] for q in queries_out]
        iou_w = [q["methods"]["warm_rb_to"]["iou_vs_fem_pct"] for q in queries_out]
        iou_c = [q["methods"]["cold_rb_to"]["iou_vs_fem_pct"] for q in queries_out]
        ax.bar(x - w, iou_z, width=w, color="#F59E0B", label="Zero-Shot (0회)")
        ax.bar(x, iou_w, width=w, color="#2563EB", label=f"Warm+RB-TO ({n_iter_warm}회)")
        ax.bar(x + w, iou_c, width=w, color="#0F766E", label=f"Cold RB-TO ({n_iter_cold}회)")
        ax.axhline(85.0, color="#16A34A", linestyle="--", linewidth=1.0, label="Go 기준 (85%)")
        ax.set_xticks(x, [f"{q['label']}\n({q['regime']})" for q in queries_out], fontsize=8)
        ax.set_ylim(0, 112)
        ax.set_ylabel("IoU vs Cold fem_3d (%)")
        ax.set_title("쿼리별 위상 일치도 (IoU) 비교")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")

    table_rows: list[list[str]] = []
    for q in queries_out:
        mc, mz, mw = q["methods"]["cold_fem"], q["methods"]["zero_shot"], q["methods"]["warm_rb_to"]
        table_rows.append([
            f"{q['label']} ({q['regime']})",
            f"{mc['c_kratos_Nmm']:.1f} / {mc['elapsed_s']:.1f}s",
            f"{mz['iou_vs_fem_pct']:.1f}% / {mz['c_kratos_rel_err_pct']:.1f}% / {mz['elapsed_ms']:.1f}ms",
            f"{mw['iou_vs_fem_pct']:.1f}% / {mw['c_kratos_rel_err_pct']:.1f}% / {mw['elapsed_s']:.1f}s",
            f"{mw['speedup_vs_cold_fem']:.1f}×",
            f"{'OK' if mz['connected_26'] else 'W'}/{'OK' if mw['connected_26'] else 'W'}",
        ])

    panels = [
        TopologyPanelSpec(f"ID Cold fem_3d ({pc_id['label']})", f"C_Kr={pc_id['m_cf']['c_kratos_Nmm']:.1f} | {pc_id['m_cf']['elapsed_s']:.1f}s", pc_id["mesh"], pc_id["rho_cf"], pc_id["field_cf"], solid_threshold=0.45),
        TopologyPanelSpec("ID Zero-Shot (0회)", f"IoU={pc_id['m_zs']['iou_vs_fem_pct']:.1f}% | Err={pc_id['m_zs']['c_kratos_rel_err_pct']:.1f}% | {pc_id['m_zs']['elapsed_ms']:.1f}ms", pc_id["mesh"], pc_id["rho_zs"], pc_id["field_zs"], solid_threshold=0.45),
        TopologyPanelSpec(f"ID Warm+RB-TO ({n_iter_warm}회)", f"IoU={pc_id['m_wm']['iou_vs_fem_pct']:.1f}% | Err={pc_id['m_wm']['c_kratos_rel_err_pct']:.1f}% | {pc_id['m_wm']['speedup_vs_cold_fem']:.1f}×", pc_id["mesh"], pc_id["rho_wm"], pc_id["field_wm"], solid_threshold=0.45),
        TopologyPanelSpec(f"{pc_ood['regime']} Warm+RB-TO ({pc_ood['label']})", f"IoU={pc_ood['m_wm']['iou_vs_fem_pct']:.1f}% | Err={pc_ood['m_wm']['c_kratos_rel_err_pct']:.1f}% | {'OK' if pc_ood['m_wm']['connected_26'] else 'W'}", pc_ood["mesh"], pc_ood["rho_wm"], pc_ood["field_wm"], solid_threshold=0.45),
    ]
    BenchmarkDashboardBuilder(dpi=130).render_multi_topology_dashboard(
        output_dir / png_name,
        suptitle=f"[{bench_id}] {title} — Zero-Shot vs Warm+RB-TO 전이 검증",
        subtitle=f"{axis_label} · {nx}×{ny}×{nz} ({prob_ref0.mesh.n_elems:,} el) · vf={vol_frac} · Offline={t_offline_s:.1f}s ({surrogate.n_snapshots}점) · {ver_label}",
        panels=panels,
        cbar_label="Element von Mises Stress (MPa)",
        table_title=f"4-Way 전이 요약 (ZS Gate: {zs_gate} / Warm Gate: {wm_gate})",
        table_headers=["Query (Regime)", "Cold FEM (C/t)", "ZS (IoU/Err/ms)", "Warm (IoU/Err/s)", "Speedup", "Conn(Z/W)"],
        table_rows=table_rows,
        plot_callback=_plot_iou_bars,
    )

    md_lines = [
        f"# [{bench_id}] {title} — 파라메트릭 TO 전이 검증 보고서",
        "",
        f"> **변화 축**: {axis_label} | **격자**: `{nx}×{ny}×{nz}` (`{prob_ref0.mesh.n_elems:,}` el) | **체적비**: `vf={vol_frac}` | **오프라인**: `{t_offline_s:.1f}s` (`{surrogate.n_snapshots}` 스냅샷) | **검증**: `{ver_label}`",
        f"> **Dual Exit Gate (ID 기준)**: `Zero-Shot = {zs_gate}` | `Warm+RB-TO = {wm_gate}` | `평균 손익분기 N_be = {avg_nbe if avg_nbe > 0 else 'N/A'}`",
        "",
        subtitle,
        "",
        "## 1. 시각적 비교 대시보드",
        "",
        f"![{bench_id} 대시보드]({png_name})",
        "",
        "## 2. 쿼리별 4-Way 정량 요약",
        "",
        "| Query (Regime) | Cold FEM (C_Kr / Time) | Zero-Shot (IoU / Err / ms) | Warm+RB-TO (IoU / Err / s) | Speedup | Conn (ZS/WM) |",
        "| --- | --- | --- | --- | ---: | :---: |",
    ]
    for r in table_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_lines.extend([
        "",
        "## 3. 원시 물리량 1:1 대조표",
        "",
        "| 비교 항목 (물리량 · 단위) | 기준값 Ref | 비교값 Test | 절대차 Δ | 상대오차 / 정확도 | 비고 |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for r in raw_comparisons:
        fmt = r["fmt"]
        dfmt = f"+{fmt}" if not fmt.startswith("+") else fmt
        md_lines.append(
            f"| {r['item']} ({r['unit']}) | {r['ref_label']}: {format(r['ref_val'], fmt)} "
            f"| {r['test_label']}: {format(r['test_val'], fmt)} | {format(r['delta'], dfmt)} "
            f"| {r['rel_err_pct']:.2f}% ({r['accuracy_pct']:.2f}%) | {r['cause']} |"
        )
    md_lines.append("")
    (output_dir / md_name).write_text("\n".join(md_lines), encoding="utf-8")

    payload: dict[str, Any] = {
        "bench_id": bench_id,
        "slug": slug,
        "title": title,
        "subtitle": subtitle,
        "axis_label": axis_label,
        "param_names": list(param_names),
        "mesh": f"{nx}×{ny}×{nz}",
        "n_elems": prob_ref0.mesh.n_elems,
        "n_dof": prob_ref0.mesh.n_dof,
        "vol_frac": vol_frac,
        "n_iter_cold": n_iter_cold,
        "n_iter_warm": n_iter_warm,
        "optimizer": optimizer,
        "n_train_snapshots": surrogate.n_snapshots,
        "offline_elapsed_s": round(t_offline_s, 2),
        "offline_fit_s": round(surrogate.offline_fit_s, 4),
        "avg_n_be_warm": avg_nbe,
        "zero_shot_gate": zs_gate,
        "warm_rb_gate": wm_gate,
        "kratos_verified": kr_active,
        "queries": queries_out,
        "raw_comparisons": raw_comparisons,
        "extra_metadata": dict(extra_metadata or {}),
        "artifacts": {"json": json_name, "png": png_name, "md": md_name},
    }
    (output_dir / json_name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
