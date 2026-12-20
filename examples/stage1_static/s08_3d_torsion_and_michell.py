"""Stage 1 [S08]: High-Res 3D Pure Torsion Hollow Tube & Michell Cantilever — 6-Solver Benchmark vs Kratos 10.4.4."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    MaterialConfig,
    TopologyPanelSpec,
    compute_element_von_mises_3d,
    compute_topology_iou,
    is_kratos_available,
    run_kratos_only_case,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity


def _edofs(mesh: StructuredHexMesh3D) -> np.ndarray:
    ed = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        ed[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        ed[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        ed[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    return ed


def _sparse_nbytes(mat: Any) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def _solve_py_static_and_vm(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    fixed_dofs = np.concatenate([3 * fixed_nodes + d for d in range(3)])
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    K_ff = mesh.assemble_K(rho_3d, penal=3.0)[free_dofs][:, free_dofs].tocsc()
    k_mb = _sparse_nbytes(K_ff) / 1e6
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = splu(K_ff).solve(f_glob[free_dofs])
    vm_flat, _, _ = compute_element_von_mises_3d(mesh, u, _edofs(mesh))
    vm_3d = vm_flat.reshape(mesh.nx, mesh.ny, mesh.nz)
    solid = rho_3d >= 0.45
    vals = vm_3d[solid] if np.any(solid) else vm_3d.ravel()
    u_max = float(np.max(np.linalg.norm(u.reshape(mesh.n_nodes, 3), axis=1)))
    return u, vm_3d, u_max, float(np.max(vals)), float(np.percentile(vals, 99.0)), k_mb


def _verify_topology(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_nodes: np.ndarray,
    hub_a: np.ndarray,
    hub_b: np.ndarray,
    use_kratos: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    u_py, vm_py_3d, u_py_max, vm_py_max, vm_py_p99, k_mb = _solve_py_static_and_vm(mesh, rho_3d, f_glob, fixed_nodes)
    c_py = float(f_glob @ u_py)
    conn = check_and_clean_connectivity(rho_3d, solid_threshold=0.45, hub_a_mask=hub_a, hub_b_mask=hub_b)

    field_3d = vm_py_3d
    c_kratos = c_py
    max_disp_mm = u_py_max
    vm_max_mpa = vm_py_max
    vm_p99_mpa = vm_py_p99
    kr_info: dict[str, Any] | None = None
    if use_kratos:
        kr = run_kratos_static_verification(mesh, rho_3d, f_glob, fixed_nodes=fixed_nodes)
        u_rel_err_py = float(np.linalg.norm(kr.u_glob - u_py) / max(float(np.linalg.norm(u_py)), 1e-18))
        field_3d = kr.elem_vm_3d
        c_kratos = float(f_glob @ kr.u_glob)
        max_disp_mm = float(kr.max_disp_mm)
        vm_max_mpa = float(kr.vm_max_mpa)
        vm_p99_mpa = float(kr.vm_p99_mpa)
        kr_info = {
            "c_kratos_Nmm": round(c_kratos, 3),
            "u_rel_err_py": float(f"{u_rel_err_py:.3e}"),
            "max_disp_mm": round(max_disp_mm, 5),
            "vm_max_mpa": round(vm_max_mpa, 3),
            "vm_p99_mpa": round(vm_p99_mpa, 3),
            "elapsed_s": round(float(kr.elapsed_s), 3),
        }

    return (
        {
            "c_py_fem_Nmm": round(c_py, 3),
            "c_kratos_Nmm": round(c_kratos, 3),
            "k_fem_mb": round(k_mb, 3),
            "connected_26": bool(conn.hubs_connected_26),
            "connected_6": bool(conn.hubs_connected),
            "max_disp_mm": round(max_disp_mm, 5),
            "vm_max_mpa": round(vm_max_mpa, 3),
            "vm_p99_mpa": round(vm_p99_mpa, 3),
            "kratos": kr_info,
        },
        field_3d,
    )


def _run_case(
    case_id: str,
    tag: str,
    title: str,
    build_prob,
    force_n: tuple[float, float, float],
    moment_nmm: tuple[float, float, float],
    vol_frac: float,
    n_iter: int,
    hub_a: np.ndarray,
    hub_b: np.ndarray,
    use_kratos: bool,
    solver_specs: list[dict[str, Any]],
    elev: float,
    azim: float,
    *,
    pgd_n_modes: int = 12,
    pgd_n_als: int = 4,
) -> tuple[dict[str, Any], TopologyPanelSpec, TopologyPanelSpec, list[list[str]]]:
    prob0 = build_prob()
    f_rbe = distribute_6dof_rbe_load(
        prob0.mesh.coords,
        prob0.load_nodes,
        np.asarray(force_n, dtype=np.float64),
        np.asarray(moment_nmm, dtype=np.float64),
    )
    f_glob = np.zeros(prob0.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(prob0.load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]

    print(f"--- [{case_id}] ---", flush=True)
    solvers_data: dict[str, dict[str, Any]] = {}
    rho_map: dict[str, np.ndarray] = {}
    field_map: dict[str, np.ndarray] = {}

    for sp in solver_specs:
        prob = build_prob()
        t0 = time.perf_counter()
        if sp["kind"] == "kratos":
            kr_res = run_kratos_only_case(prob, vol_frac=vol_frac, n_iter=n_iter, beta_max=8.0)
            elapsed_s = time.perf_counter() - t0
            rho_3d = kr_res.rho_3d
            c_final = float(kr_res.final_compliance_Nmm)
            mnd_pct = float(kr_res.grayness_mnd_pct)
            meta_extra: dict[str, Any] = {"effective_solver": "kratos_only"}
        else:
            res = prob.solve(
                vol_frac=vol_frac,
                n_iter=n_iter,
                beta_max=8.0,
                optimizer="oc",
                solver_mode=sp["solver_mode"],
                inn_enhanced=sp["inn"],
                use_chidenn=sp["use_c"],
                pgd_n_modes=pgd_n_modes,
                pgd_n_als=pgd_n_als,
                pgd_tol=1e-4,
            )
            elapsed_s = time.perf_counter() - t0
            rho_3d = res.rho_3d
            c_final = float(res.compliance_history[-1])
            mnd_pct = float(res.metadata.get("grayness_mnd_pct", 0.0))
            meta_extra = {
                "effective_solver": res.metadata.get("effective_solver"),
                "inn_enhanced": res.metadata.get("inn_enhanced"),
                "use_chidenn": res.metadata.get("use_chidenn"),
                "cp_rel_err": res.metadata.get("cp_rel_err"),
                "cp_rank": res.metadata.get("effective_cp_rank"),
                "pgd_modes": res.metadata.get("pgd_modes"),
                "pgd_pcg_iters": res.metadata.get("pgd_pcg_iters"),
                "backfit_accepted": res.metadata.get("backfit_accepted"),
            }

        ev, field_3d = _verify_topology(prob.mesh, rho_3d, f_glob, prob.fixed_nodes, hub_a, hub_b, use_kratos)
        solvers_data[sp["key"]] = {
            "label": sp["label"],
            "elapsed_s": round(elapsed_s, 3),
            "c_final_Nmm": round(c_final, 3),
            "actual_vol_frac": round(float(np.mean(rho_3d)), 4),
            "grayness_mnd_pct": round(mnd_pct, 2),
            **meta_extra,
            **ev,
        }
        rho_map[sp["key"]] = rho_3d
        field_map[sp["key"]] = field_3d
        print(f"    done {tag}:{sp['key']:14s} in {elapsed_s:5.1f}s | C_fin={c_final:7.2f} | C_Kr={ev['c_kratos_Nmm']:7.2f}", flush=True)

    rho_ref = rho_map["fem_3d"]
    c_kr_ref = float(solvers_data["fem_3d"]["c_kratos_Nmm"])
    rows: list[list[str]] = []
    for sp in solver_specs:
        r = solvers_data[sp["key"]]
        iou_pct = 100.0 * compute_topology_iou(rho_map[sp["key"]], rho_ref, threshold=0.45)
        c_kr_err_pct = 100.0 * abs(float(r["c_kratos_Nmm"]) - c_kr_ref) / max(abs(c_kr_ref), 1e-18)
        r["iou_vs_fem_pct"] = round(iou_pct, 2)
        r["c_kratos_rel_err_pct"] = round(c_kr_err_pct, 2)
        rows.append([
            f"{tag}:{r['label']}",
            f"{r['elapsed_s']:.1f}s",
            f"{r['c_final_Nmm']:.1f}",
            f"{r['c_kratos_Nmm']:.1f}",
            f"{c_kr_err_pct:.2f}%",
            f"{iou_pct:.1f}%",
            "OK" if r["connected_26"] else "WARN",
        ])
        print(
            f"  [{tag}:{r['label']:15s}] t={r['elapsed_s']:5.1f}s | C_fin={r['c_final_Nmm']:7.2f} | "
            f"C_Kr={r['c_kratos_Nmm']:7.2f} (err={c_kr_err_pct:5.2f}%) | IoU={iou_pct:5.1f}% | Conn={r['connected_26']}",
            flush=True,
        )

    rho_top_disp = rho_map["hidenn_pcg_c0"].copy()
    rho_bot_disp = rho_map["fem_3d"].copy()
    sub_extra = ""
    if case_id == "pure_torsion":
        rho_top_disp[-1, :, :] = 0.0
        rho_bot_disp[-1, :, :] = 0.0
        sub_extra = " · 우측 캡 숨김"

    r_pcg = solvers_data["hidenn_pcg_c0"]
    r_fem = solvers_data["fem_3d"]
    pan_top = TopologyPanelSpec(
        title=f"{title} (hidenn_pcg C=OFF)",
        subtitle=f"0 B, C_Kr={r_pcg['c_kratos_Nmm']:.1f} ({r_pcg['c_kratos_rel_err_pct']:.1f}%), IoU={r_pcg['iou_vs_fem_pct']:.1f}%, {'OK' if r_pcg['connected_26'] else 'WARN'}{sub_extra}",
        mesh=prob0.mesh,
        rho_3d=rho_top_disp,
        field_3d=field_map["hidenn_pcg_c0"],
        solid_threshold=0.45,
        elev=elev,
        azim=azim,
    )
    pan_bot = TopologyPanelSpec(
        title=f"{title} (fem_3d)",
        subtitle=f"K={r_fem['k_fem_mb']:.2f} MB, C_Kr={r_fem['c_kratos_Nmm']:.1f}, max={r_fem['vm_max_mpa']:.1f} MPa, {'OK' if r_fem['connected_26'] else 'WARN'}{sub_extra}",
        mesh=prob0.mesh,
        rho_3d=rho_bot_disp,
        field_3d=field_map["fem_3d"],
        solid_threshold=0.45,
        elev=elev,
        azim=azim,
    )
    rec = {
        "case_id": case_id,
        "title": title,
        "mesh": f"{prob0.mesh.nx}x{prob0.mesh.ny}x{prob0.mesh.nz}",
        "n_elems": int(prob0.mesh.n_elems),
        "n_dof": int(prob0.mesh.n_dof),
        "n_iter": int(n_iter),
        "k_fem_mb": r_fem["k_fem_mb"],
        "solvers": solvers_data,
    }
    return rec, pan_top, pan_bot, rows


def main() -> None:
    use_kratos = is_kratos_available()
    print(f"=== Stage 1 [S08] Torsion & Michell — 6-Solver Benchmark vs Kratos 10.4.4 (kratos={use_kratos}) ===", flush=True)
    mat = MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0)

    solver_specs: list[dict[str, Any]] = [
        {"key": "fem_3d", "short": "fem_3d", "label": "fem_3d", "kind": "api", "solver_mode": "fem_3d", "inn": False, "use_c": False},
        {"key": "hidenn_td_off", "short": "td_off", "label": "hidenn_td(OFF)", "kind": "api", "solver_mode": "hidenn_td", "inn": False, "use_c": False},
        {"key": "hidenn_td_on", "short": "td_on", "label": "hidenn_td(ON)", "kind": "api", "solver_mode": "hidenn_td", "inn": True, "use_c": False},
        {"key": "hidenn_pcg_c0", "short": "pcg_c0", "label": "hidenn_pcg(C0)", "kind": "api", "solver_mode": "hidenn_pcg", "inn": True, "use_c": False},
        {"key": "hidenn_pcg_c1", "short": "pcg_c1", "label": "hidenn_pcg(C1)", "kind": "api", "solver_mode": "hidenn_pcg", "inn": True, "use_c": True},
    ]
    if use_kratos:
        solver_specs.append(
            {"key": "kratos_only", "short": "kratos", "label": "kratos_only", "kind": "kratos", "solver_mode": "kratos_only", "inn": False, "use_c": False}
        )

    def _build_torsion() -> DesignProblem:
        return (
            DesignProblem.from_box(nx=20, ny=8, nz=8, Lx=200.0, Ly=80.0, Lz=80.0, material=mat)
            .set_manufacturing(symmetry="1-pln-y", mindim_voxels=1)
            .add_loadcase(ForceLoadCase(name="PureTorqueX", force_N=(0.0, 0.0, 0.0), moment_Nmm=(100_000.0, 0.0, 0.0)))
        )

    hub_a_tor = np.zeros((20, 8, 8), dtype=bool)
    hub_a_tor[0, :, :] = True
    hub_b_tor = np.zeros((20, 8, 8), dtype=bool)
    hub_b_tor[-1, :, :] = True
    rec_tor, pan_t_top, pan_t_bot, rows_tor = _run_case(
        "pure_torsion",
        "Tor",
        "순수 비틀림 중공 튜브",
        _build_torsion,
        (0.0, 0.0, 0.0),
        (100_000.0, 0.0, 0.0),
        vol_frac=0.46,
        n_iter=35,
        hub_a=hub_a_tor,
        hub_b=hub_b_tor,
        use_kratos=use_kratos,
        solver_specs=solver_specs,
        elev=20.0,
        azim=-32.0,
        pgd_n_modes=12,
        pgd_n_als=4,
    )

    def _build_michell() -> DesignProblem:
        nx_m, ny_m, nz_m = 24, 6, 12
        mesh_m = StructuredHexMesh3D(
            nx=nx_m, ny=ny_m, nz=nz_m, Lx=240.0, Ly=60.0, Lz=120.0, E0=mat.E_mpa, nu=mat.nu, rho_mat=mat.density_tonne_mm3
        )
        load_m = np.flatnonzero(np.isclose(mesh_m.coords[:, 0], mesh_m.Lx) & (np.abs(mesh_m.coords[:, 2]) <= mesh_m.dz + 1e-6))
        non_design_m = np.zeros((nx_m, ny_m, nz_m), dtype=bool)
        non_design_m[0, :, :] = True
        non_design_m[-1, :, 5:7] = True
        return (
            DesignProblem(
                mesh=mesh_m,
                non_design_mask=non_design_m,
                fixed_nodes=mesh_m.axis_A_nodes,
                load_nodes=load_m,
                arrow_origin=[mesh_m.Lx, 0.0, 0.0],
            )
            .set_manufacturing(symmetry="1-pln-y", mindim_voxels=1)
            .add_loadcase(ForceLoadCase(name="MichellMidZ", force_N=(0.0, 0.0, -1000.0)))
        )

    hub_a_m = np.zeros((24, 6, 12), dtype=bool)
    hub_a_m[0, :, :] = True
    hub_b_m = np.zeros((24, 6, 12), dtype=bool)
    hub_b_m[-1, :, 5:7] = True
    rec_mic, pan_m_top, pan_m_bot, rows_mic = _run_case(
        "michell_beam",
        "Mic",
        "3D Michell 대칭 외팔보",
        _build_michell,
        (0.0, 0.0, -1000.0),
        (0.0, 0.0, 0.0),
        vol_frac=0.30,
        n_iter=35,
        hub_a=hub_a_m,
        hub_b=hub_b_m,
        use_kratos=use_kratos,
        solver_specs=solver_specs,
        elev=15.0,
        azim=-76.0,
        pgd_n_modes=12,
        pgd_n_als=4,
    )

    records = [rec_tor, rec_mic]
    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "s08_torsion_michell_summary.json"
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    def _plot_iou(ax) -> None:
        x = np.arange(len(solver_specs))
        w = 0.36
        t_vals = [rec_tor["solvers"][sp["key"]]["iou_vs_fem_pct"] for sp in solver_specs]
        m_vals = [rec_mic["solvers"][sp["key"]]["iou_vs_fem_pct"] for sp in solver_specs]
        ax.bar(x - 0.5 * w, t_vals, width=w, color="#0F766E", label="Pure Torsion")
        ax.bar(x + 0.5 * w, m_vals, width=w, color="#2563EB", label="Michell Beam")
        ax.axhline(80.0, color="#DC2626", ls="--", lw=1.1, label="목표 80%")
        ax.set_xticks(x)
        ax.set_xticklabels([sp["short"] for sp in solver_specs], fontsize=6.6, rotation=18)
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel("FEM 대비 IoU (%)")
        ax.set_title("6종 솔버 위상 일치도 (IoU vs fem_3d)")
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=6.2, frameon=True)

    out_png = out_dir / "s08_torsion_michell_dashboard.png"
    BenchmarkDashboardBuilder().render_paired_comparison_dashboard(
        out_png,
        suptitle="Stage 1 [S08] 순수 비틀림 튜브 & Michell 외팔보 — 6종 솔버 비교 & 독립 MPa 컬러바",
        subtitle="Torsion (20×8×8, Mx=100 N·m, vf=0.46) · Michell (24×6×12, Fz=-1000 N, vf=0.30) · OC 35회",
        panels_top=[pan_t_top, pan_m_top],
        panels_bottom=[pan_t_bot, pan_m_bot],
        row_labels=("hidenn_pcg (C=OFF)\n(비조립 0 B K)", "Full 3D FEM\n+ Kratos 10.4.4"),
        cbar_label="Kratos σ_vM (MPa)",
        table_title="6종 솔버 정량 비교 (Tor: 비틀림 튜브 · Mic: Michell 보)",
        table_headers=["Case:Solver", "Time", "C_final", "C_Kratos", "Err%", "IoU%", "Conn"],
        table_rows=[*rows_tor, *rows_mic],
        plot_callback=_plot_iou,
        figsize=(15.6, 12.8),
        col_widths=[0.27, 0.10, 0.12, 0.12, 0.12, 0.12, 0.15],
        table_fontsize=6.5,
        per_column_colorbar=True,
        cbar_labels=[
            "Pure Torsion Kratos σ_vM (MPa)" if use_kratos else "Pure Torsion σ_vM (MPa)",
            "Michell Beam Kratos σ_vM (MPa)" if use_kratos else "Michell Beam σ_vM (MPa)",
        ],
    )

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s08_guide

    guide_path = build_s08_guide(repo_root)
    print(f"Saved: {out_json} | {out_png} | {guide_path}", flush=True)


if __name__ == "__main__":
    main()
