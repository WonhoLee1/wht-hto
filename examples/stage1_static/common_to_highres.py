"""Shared 3-way high-resolution 3D TO benchmark runner (fem_3d vs hidenn_td INN=ON vs hidenn_pcg RB-TO)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    ForceLoadCase,
    TopologyPanelSpec,
    build_problem_from_preset,
    compute_element_von_mises_3d,
    compute_topology_iou,
    is_kratos_available,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity

STAGE1_DEFAULT_OUT = Path(__file__).resolve().parents[2] / "outputs" / "stage1"


def _edofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    conn = np.asarray(mesh.conn, dtype=np.int64)
    return np.stack([3 * conn + 0, 3 * conn + 1, 3 * conn + 2], axis=2).reshape(mesh.n_elems, 24)


def _sparse_nbytes(mat: Any) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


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
        "fmt": str(fmt),
    }


def _solve_py_static_and_vm(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    k_ff = mesh.assemble_K(rho_3d, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    k_mb = _sparse_nbytes(k_ff) / 1e6
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = splu(k_ff).solve(f_glob[free_dofs])
    vm_flat, _, _ = compute_element_von_mises_3d(mesh, u, _edofs(mesh))
    vm_3d = vm_flat.reshape(mesh.nx, mesh.ny, mesh.nz)
    solid = rho_3d >= 0.45
    vals = vm_3d[solid] if np.any(solid) else vm_3d.ravel()
    u_max = float(np.max(np.linalg.norm(u.reshape(mesh.n_nodes, 3), axis=1)))
    return u, vm_3d, u_max, float(np.max(vals)), float(np.percentile(vals, 99.0)), k_mb


def run_highres_3way_to_benchmark(
    *,
    bench_id: str,
    slug: str,
    model_id: str,
    title: str,
    subtitle: str,
    n_iter: int = 28,
    beta_max: float = 8.0,
    pgd_n_modes: int = 12,
    pgd_n_als: int = 3,
    use_kratos: bool = True,
    output_dir: Path = STAGE1_DEFAULT_OUT,
) -> dict[str, Any]:
    """Run a high-resolution 3-way 3D TO comparison (fem_3d vs hidenn_td INN=ON vs hidenn_pcg RB-TO)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_active = bool(use_kratos and is_kratos_available())

    preset0, prob0 = build_problem_from_preset(model_id)
    mesh0 = prob0.mesh
    sym = preset0.default_symmetry if preset0.default_symmetry != "none" else None
    fixed_dofs = np.unique(np.concatenate([3 * prob0.fixed_nodes + c for c in range(3)]))
    f_rbe = distribute_6dof_rbe_load(
        mesh0.coords,
        prob0.load_nodes,
        np.asarray(preset0.default_force_N, dtype=np.float64),
        np.asarray(preset0.default_moment_Nmm, dtype=np.float64),
        ref_point=None,
    )
    f_glob = np.zeros(mesh0.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob0.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]

    hub_bc_elems = np.zeros(mesh0.n_elems, dtype=bool)
    hub_bc_elems[mesh0.elements_touching_nodes(prob0.fixed_nodes)] = True
    hub_ld_elems = np.zeros(mesh0.n_elems, dtype=bool)
    hub_ld_elems[mesh0.elements_touching_nodes(prob0.load_nodes)] = True
    hub_bc_mask = hub_bc_elems.reshape(mesh0.nx, mesh0.ny, mesh0.nz) & (~prob0.void_mask)
    hub_ld_mask = hub_ld_elems.reshape(mesh0.nx, mesh0.ny, mesh0.nz) & (~prob0.void_mask)

    specs: list[dict[str, Any]] = [
        {
            "key": "fem_3d",
            "label": "fem_3d (3D FEM)",
            "solver_mode": "fem_3d",
            "kw": {"inn_enhanced": False, "use_rb_recycle": False, "use_itd_bc": False},
            "color": "#1E3A8A",
            "ls": "-",
        },
        {
            "key": "hidenn_td_inn",
            "label": "hidenn_td (INN=ON)",
            "solver_mode": "hidenn_td",
            "kw": {
                "inn_enhanced": True,
                "use_chidenn": False,
                "pgd_n_modes": pgd_n_modes,
                "pgd_n_als": pgd_n_als,
                "pgd_tol": 1e-4,
                "use_rb_recycle": False,
                "use_itd_bc": False,
            },
            "color": "#0F766E",
            "ls": "--",
        },
        {
            "key": "hidenn_pcg_rb",
            "label": "hidenn_pcg (RB-TO)",
            "solver_mode": "hidenn_pcg",
            "kw": {
                "inn_enhanced": True,
                "use_chidenn": False,
                "use_rb_recycle": True,
                "use_itd_bc": True,
            },
            "color": "#2563EB",
            "ls": "-.",
        },
    ]

    print(
        f"=== [{bench_id}] {title} | {model_id} ({mesh0.nx}×{mesh0.ny}×{mesh0.nz} = {mesh0.n_elems:,} el, "
        f"{mesh0.n_dof:,} DoF, vf={preset0.default_vol_frac}, n_iter={n_iter}, kratos={kr_active}) ===",
        flush=True,
    )

    solvers_data: dict[str, dict[str, Any]] = {}
    rho_map: dict[str, np.ndarray] = {}
    field_map: dict[str, np.ndarray] = {}
    hist_map: dict[str, list[float]] = {}

    for sp in specs:
        _, prob = build_problem_from_preset(model_id)
        if sym is not None:
            prob.set_manufacturing(symmetry=sym, mindim_voxels=1)
        prob.add_loadcase(
            ForceLoadCase(
                name=f"{bench_id}_Load",
                force_N=preset0.default_force_N,
                moment_Nmm=preset0.default_moment_Nmm,
            )
        )
        t0 = time.perf_counter()
        res = prob.solve(
            vol_frac=preset0.default_vol_frac,
            n_iter=n_iter,
            beta_max=beta_max,
            optimizer="oc",
            solver_mode=sp["solver_mode"],
            **sp["kw"],
        )
        elapsed_s = float(time.perf_counter() - t0)
        rho_3d = np.asarray(res.rho_3d, dtype=np.float64)
        hist = [float(v) for v in res.compliance_history]
        mnd_pct = float(res.metadata.get("grayness_mnd_pct", 0.0))

        u_py, vm_py_3d, u_py_max, vm_py_max, vm_py_p99, k_mb = _solve_py_static_and_vm(
            prob.mesh, rho_3d, f_glob, fixed_dofs
        )
        c_py = float(f_glob @ u_py)
        conn = check_and_clean_connectivity(
            rho_3d, solid_threshold=0.45, hub_a_mask=hub_bc_mask, hub_b_mask=hub_ld_mask
        )

        field_3d = vm_py_3d * (rho_3d >= 0.45)
        c_kratos = c_py
        max_disp = u_py_max
        vm_max = vm_py_max
        vm_p99 = vm_py_p99
        kr_info: dict[str, Any] | None = None
        if kr_active:
            kr = run_kratos_static_verification(prob.mesh, rho_3d, f_glob, fixed_dofs=fixed_dofs)
            u_rel_kr = float(np.linalg.norm(kr.u_glob - u_py) / max(float(np.linalg.norm(u_py)), 1e-18))
            field_3d = np.asarray(kr.elem_vm_3d, dtype=np.float64) * (rho_3d >= 0.45)
            c_kratos = float(f_glob @ kr.u_glob)
            max_disp = float(kr.max_disp_mm)
            vm_max = float(kr.vm_max_mpa)
            vm_p99 = float(kr.vm_p99_mpa)
            kr_info = {
                "c_kratos_Nmm": round(c_kratos, 3),
                "u_rel_err_py": float(f"{u_rel_kr:.3e}"),
                "elapsed_s": round(float(kr.elapsed_s), 3),
            }

        k_mem_mb = round(k_mb, 3) if sp["solver_mode"] == "fem_3d" else 0.0
        solvers_data[sp["key"]] = {
            "label": sp["label"],
            "effective_solver": res.metadata.get("effective_solver"),
            "elapsed_s": round(elapsed_s, 2),
            "c_opt_final_Nmm": round(hist[-1], 3),
            "c_py_fem_Nmm": round(c_py, 3),
            "c_kratos_Nmm": round(c_kratos, 3),
            "max_disp_mm": round(max_disp, 5),
            "vm_p99_mpa": round(vm_p99, 3),
            "vm_max_mpa": round(vm_max, 3),
            "grayness_mnd_pct": round(mnd_pct, 2),
            "connected_26": bool(conn.hubs_connected_26),
            "k_mem_mb": k_mem_mb,
            "k_fem_ref_mb": round(k_mb, 3),
            "cp_rel_err": res.metadata.get("cp_rel_err"),
            "cp_rank": res.metadata.get("effective_cp_rank"),
            "pgd_modes": res.metadata.get("pgd_modes"),
            "backfit_accepted": int(res.metadata.get("backfit_accepted", 0)),
            "total_pcg_iters": int(res.metadata.get("total_pcg_iters", 0)),
            "total_rb_matvecs": int(res.metadata.get("total_rb_matvecs", 0)),
            "itd_bc_leakage": float(res.metadata.get("itd_bc_leakage", 0.0)),
            "kratos": kr_info,
        }
        rho_map[sp["key"]] = rho_3d
        field_map[sp["key"]] = field_3d
        hist_map[sp["key"]] = hist
        print(
            f"  - {sp['label']:20s}: {elapsed_s:6.1f}s | C_Kr={c_kratos:9.2f} | "
            f"u={max_disp:.4f} | vmP99={vm_p99:.2f} | Mnd={mnd_pct:4.1f}% | Conn={conn.hubs_connected_26}",
            flush=True,
        )

    # Relative metrics vs fem_3d baseline
    ref = solvers_data["fem_3d"]
    rho_ref = rho_map["fem_3d"]
    for key, sdata in solvers_data.items():
        if key == "fem_3d":
            sdata["iou_vs_fem_pct"] = 100.0
            sdata["c_kratos_rel_err_pct"] = 0.0
        else:
            iou = float(compute_topology_iou(rho_map[key], rho_ref, threshold=0.45)) * 100.0
            c_err = abs(sdata["c_kratos_Nmm"] - ref["c_kratos_Nmm"]) / max(abs(ref["c_kratos_Nmm"]), 1e-30) * 100.0
            sdata["iou_vs_fem_pct"] = round(iou, 2)
            sdata["c_kratos_rel_err_pct"] = round(c_err, 2)

    td = solvers_data["hidenn_td_inn"]
    pcg = solvers_data["hidenn_pcg_rb"]
    ver_label = "Kratos 10.4.4 독립 검증" if kr_active else "Python 3D FEM 자체 검증"
    raw_comparisons = [
        _raw_row("강성 C_Kratos (TD vs FEM)", "N·mm", "fem_3d", ref["c_kratos_Nmm"], "hidenn_td INN=ON", td["c_kratos_Nmm"], f"IoU {td['iou_vs_fem_pct']:.1f}%, backfit={td['backfit_accepted']}", fmt=".2f"),
        _raw_row("강성 C_Kratos (PCG RB-TO vs FEM)", "N·mm", "fem_3d", ref["c_kratos_Nmm"], "hidenn_pcg RB-TO", pcg["c_kratos_Nmm"], f"IoU {pcg['iou_vs_fem_pct']:.1f}%, PCG={pcg['total_pcg_iters']}", fmt=".2f"),
        _raw_row("최대 변위 u_max (TD vs FEM)", "mm", "fem_3d", ref["max_disp_mm"], "hidenn_td INN=ON", td["max_disp_mm"], ver_label, fmt=".5f"),
        _raw_row("최대 변위 u_max (PCG RB-TO vs FEM)", "mm", "fem_3d", ref["max_disp_mm"], "hidenn_pcg RB-TO", pcg["max_disp_mm"], ver_label, fmt=".5f"),
        _raw_row("응력 σ_vM P99 (TD vs FEM)", "MPa", "fem_3d", ref["vm_p99_mpa"], "hidenn_td INN=ON", td["vm_p99_mpa"], "고체(ρ≥0.45) 99백분위", fmt=".3f"),
        _raw_row("응력 σ_vM P99 (PCG RB-TO vs FEM)", "MPa", "fem_3d", ref["vm_p99_mpa"], "hidenn_pcg RB-TO", pcg["vm_p99_mpa"], "고체(ρ≥0.45) 99백분위", fmt=".3f"),
        _raw_row("3D 강성행렬 메모리 (TD / FEM)", "MB", "fem_3d", ref["k_mem_mb"], "hidenn_td INN=ON", 0.0, "비조립 1D 분리 연산 (0 B)", fmt=".3f"),
        _raw_row("소요 시간 (TD vs FEM)", "s", "fem_3d", ref["elapsed_s"], "hidenn_td INN=ON", td["elapsed_s"], f"CPU {n_iter}회 순차 실행", fmt=".1f"),
        _raw_row("소요 시간 (PCG RB-TO vs FEM)", "s", "fem_3d", ref["elapsed_s"], "hidenn_pcg RB-TO", pcg["elapsed_s"], "Deflated RB-TO + ITD", fmt=".1f"),
    ]

    png_name = f"{bench_id.lower()}_{slug}_dashboard.png"
    md_name = f"{bench_id.lower()}_{slug}_report.md"
    json_name = f"{bench_id.lower()}_{slug}_summary.json"

    def _plot_conv(ax: Any) -> None:
        for sp in specs:
            h = hist_map[sp["key"]]
            ax.plot(np.arange(1, len(h) + 1), h, color=sp["color"], linestyle=sp["ls"], linewidth=1.6, label=sp["label"])
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Compliance (N·mm)")
        ax.set_title(f"{bench_id} 수렴 이력 (3-Way)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    table_rows = [
        [
            s["label"],
            f"{s['k_mem_mb']:.2f} MB" if s["k_mem_mb"] > 0 else "0 B",
            f"{s['c_kratos_Nmm']:.1f}",
            f"{s['c_kratos_rel_err_pct']:.2f}%",
            f"{s['iou_vs_fem_pct']:.1f}%",
            f"{s['grayness_mnd_pct']:.1f}%",
            f"{s['elapsed_s']:.1f}s",
            "OK" if s["connected_26"] else "WARN",
        ]
        for s in (solvers_data["fem_3d"], td, pcg)
    ]

    vm_diff_td = np.abs(field_map["hidenn_td_inn"] - field_map["fem_3d"])
    diff_solid = (rho_map["hidenn_td_inn"] >= 0.45) | (rho_ref >= 0.45)
    panels = [
        TopologyPanelSpec("fem_3d (3D FEM)", f"C_Kr={ref['c_kratos_Nmm']:.1f} | {ref['elapsed_s']:.1f}s", mesh0, rho_ref, field_map["fem_3d"], solid_threshold=0.45),
        TopologyPanelSpec("hidenn_td (INN=ON)", f"C_Kr={td['c_kratos_Nmm']:.1f} | IoU={td['iou_vs_fem_pct']:.1f}% | 0 B", mesh0, rho_map["hidenn_td_inn"], field_map["hidenn_td_inn"], solid_threshold=0.45),
        TopologyPanelSpec("hidenn_pcg (RB-TO)", f"C_Kr={pcg['c_kratos_Nmm']:.1f} | IoU={pcg['iou_vs_fem_pct']:.1f}% | 0 B", mesh0, rho_map["hidenn_pcg_rb"], field_map["hidenn_pcg_rb"], solid_threshold=0.45),
        TopologyPanelSpec("응력차 |σ_TD - σ_FEM|", f"Max Δ={float(np.max(vm_diff_td)):.2f} MPa (TD vs FEM)", mesh0, diff_solid.astype(np.float64), vm_diff_td, solid_threshold=0.5),
    ]
    BenchmarkDashboardBuilder(dpi=130).render_multi_topology_dashboard(
        output_dir / png_name,
        suptitle=f"[{bench_id}] {title} — 3-Way 고해상도 위상최적화 비교",
        subtitle=f"{model_id} · {mesh0.nx}×{mesh0.ny}×{mesh0.nz} ({mesh0.n_elems:,} el, {mesh0.n_dof:,} DoF) · vf={preset0.default_vol_frac} · n_iter={n_iter} · {ver_label}",
        panels=panels,
        cbar_label="Element von Mises Stress (MPa)",
        table_title=f"3-Way 정량 요약 ({ver_label})",
        table_headers=["Solver", "3D K", "C_Kr", "Err", "IoU", "Mnd", "Time", "Conn"],
        table_rows=table_rows,
        plot_callback=_plot_conv,
    )

    # Markdown report (UTF-8 without BOM)
    md_lines = [
        f"# [{bench_id}] {title} — 고해상도 3-Way 위상최적화 보고서",
        "",
        f"> **Studio 프리셋**: `{model_id}` | **격자**: `{mesh0.nx}×{mesh0.ny}×{mesh0.nz}` (`{mesh0.n_elems:,}` 요소, `{mesh0.n_dof:,}` DoF) | **대칭/체적비**: `{preset0.default_symmetry}` / `vf={preset0.default_vol_frac}` | **Kratos `10.4.4` 검증**: `{kr_active}`",
        "",
        subtitle,
        "",
        "## 1. 시각적 비교 대시보드",
        "",
        f"![{bench_id} 3-Way 대시보드]({png_name})",
        "",
        "## 2. 정량 비교 요약",
        "",
        "| 솔버 | 3D K 메모리 | C_Kratos (N·mm) | C 오차 | IoU vs FEM | Mnd (%) | 시간 (s) | 연결성 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in table_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_lines.extend([
        "",
        "## 3. 원시 물리량 1:1 대조표 (fem_3d 기준 vs TD INN=ON / PCG RB-TO)",
        "",
        "| 비교 항목 (물리량 · 단위) | 기준값 Ref | 비교값 Test | 절대차 Δ | 상대오차 / 정확도 | 차이 원인 요약 |",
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
        "model_id": model_id,
        "title": title,
        "subtitle": subtitle,
        "mesh": f"{mesh0.nx}×{mesh0.ny}×{mesh0.nz}",
        "nx": mesh0.nx,
        "ny": mesh0.ny,
        "nz": mesh0.nz,
        "n_elems": mesh0.n_elems,
        "n_dof": mesh0.n_dof,
        "vol_frac": preset0.default_vol_frac,
        "symmetry": preset0.default_symmetry,
        "n_iter": n_iter,
        "pgd_n_modes": pgd_n_modes,
        "pgd_n_als": pgd_n_als,
        "kratos_verified": kr_active,
        "solvers": solvers_data,
        "raw_comparisons": raw_comparisons,
        "artifacts": {"json": json_name, "png": png_name, "md": md_name},
    }
    (output_dir / json_name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
