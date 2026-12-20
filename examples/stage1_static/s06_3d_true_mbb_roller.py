"""Stage 1 [S06]: High-Resolution True 3D Half-MBB Beam — 6-Solver Benchmark vs Kratos 10.4.4."""
from __future__ import annotations

import argparse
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


def _build_true_half_mbb_problem(
    nx: int = 30,
    ny: int = 6,
    nz: int = 10,
) -> tuple[DesignProblem, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a textbook 3D Half-MBB beam with symmetry roller BC on ``x=0`` and ``uz=0`` roller on ``x=Lx, z=z_min``."""
    lx, ly, lz = 10.0 * nx, 10.0 * ny, 10.0 * nz
    mat = MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0)
    mesh = StructuredHexMesh3D(
        nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=mat.E_mpa, nu=mat.nu, rho_mat=mat.density_tonne_mm3
    )
    coords = mesh.coords

    sym_x_nodes = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    roller_z_nodes = np.flatnonzero(np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 2], mesh.zs[0]))
    y_anchor_left = np.flatnonzero(
        np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0])
    )
    y_anchor_right = np.flatnonzero(
        np.isclose(coords[:, 0], mesh.Lx) & np.isclose(coords[:, 1], 0.0) & np.isclose(coords[:, 2], mesh.zs[0])
    )
    fixed_dofs = np.unique(
        np.concatenate([
            3 * sym_x_nodes + 0,
            3 * roller_z_nodes + 2,
            3 * y_anchor_left + 1,
            3 * y_anchor_right + 1,
        ])
    )
    load_nodes = np.flatnonzero(np.isclose(coords[:, 0], 0.0) & np.isclose(coords[:, 2], mesh.zs[-1]))

    non_design = np.zeros((nx, ny, nz), dtype=bool)
    non_design[:2, :, -1] = True
    non_design[-2:, :, 0] = True
    hub_load_mask = np.zeros((nx, ny, nz), dtype=bool)
    hub_load_mask[:2, :, -1] = True
    hub_roller_mask = np.zeros((nx, ny, nz), dtype=bool)
    hub_roller_mask[-2:, :, 0] = True

    prob = (
        DesignProblem(
            mesh=mesh,
            non_design_mask=non_design,
            fixed_dofs=fixed_dofs,
            load_nodes=load_nodes,
            arrow_origin=[0.0, 0.0, mesh.zs[-1]],
        )
        .set_manufacturing(symmetry="1-pln-y", mindim_voxels=1)
        .add_loadcase(ForceLoadCase(name="MBB_MidSpan", force_N=(0.0, 0.0, -1000.0)))
    )
    return prob, fixed_dofs, load_nodes, hub_load_mask, hub_roller_mask


def _solve_py_static_and_vm(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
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
    fixed_dofs: np.ndarray,
    hub_load: np.ndarray,
    hub_roller: np.ndarray,
    use_kratos: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    u_py, vm_py_3d, u_py_max, vm_py_max, vm_py_p99, k_mb = _solve_py_static_and_vm(mesh, rho_3d, f_glob, fixed_dofs)
    c_py = float(f_glob @ u_py)
    conn = check_and_clean_connectivity(rho_3d, solid_threshold=0.45, hub_a_mask=hub_load, hub_b_mask=hub_roller)
    sym_err = float(np.max(np.abs(rho_3d - rho_3d[:, ::-1, :])))

    field_3d = vm_py_3d
    c_kratos = c_py
    max_disp_mm = u_py_max
    vm_max_mpa = vm_py_max
    vm_p99_mpa = vm_py_p99
    kr_info: dict[str, Any] | None = None
    if use_kratos:
        kr = run_kratos_static_verification(mesh, rho_3d, f_glob, fixed_dofs=fixed_dofs)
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
            "sym_err": float(f"{sym_err:.3e}"),
            "connected_26": bool(conn.hubs_connected_26),
            "connected_6": bool(conn.hubs_connected),
            "max_disp_mm": round(max_disp_mm, 5),
            "vm_max_mpa": round(vm_max_mpa, 3),
            "vm_p99_mpa": round(vm_p99_mpa, 3),
            "kratos": kr_info,
        },
        field_3d,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 [S06] Half-MBB: 6-Solver Benchmark vs Kratos 10.4.4")
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--ny", type=int, default=6)
    parser.add_argument("--nz", type=int, default=10)
    parser.add_argument("--vol-frac", type=float, default=0.35)
    parser.add_argument("--n-iter", type=int, default=35)
    parser.add_argument("--pgd-modes", type=int, default=16)
    parser.add_argument("--pgd-als", type=int, default=4)
    parser.add_argument("--no-kratos", action="store_true")
    args = parser.parse_args()

    use_kratos = (not args.no_kratos) and is_kratos_available()
    print(
        f"=== Stage 1 [S06] True 3D Half-MBB — 6-Solver Benchmark "
        f"(mesh={args.nx}x{args.ny}x{args.nz}, vf={args.vol_frac}, n_iter={args.n_iter}, kratos={use_kratos}) ===",
        flush=True,
    )

    solver_specs: list[dict[str, Any]] = [
        {"key": "fem_3d", "label": "fem_3d (3D FEM)", "kind": "api", "solver_mode": "fem_3d", "inn": False, "use_c": False, "color": "#1E3A8A", "ls": "-"},
        {"key": "hidenn_td_off", "label": "hidenn_td (INN=OFF)", "kind": "api", "solver_mode": "hidenn_td", "inn": False, "use_c": False, "color": "#94A3B8", "ls": ":"},
        {"key": "hidenn_td_on", "label": "hidenn_td (INN=ON)", "kind": "api", "solver_mode": "hidenn_td", "inn": True, "use_c": False, "color": "#0F766E", "ls": "--"},
        {"key": "hidenn_pcg_c0", "label": "hidenn_pcg (C=OFF)", "kind": "api", "solver_mode": "hidenn_pcg", "inn": True, "use_c": False, "color": "#2563EB", "ls": "-."},
        {"key": "hidenn_pcg_c1", "label": "hidenn_pcg (C=ON)", "kind": "api", "solver_mode": "hidenn_pcg", "inn": True, "use_c": True, "color": "#D97706", "ls": "--"},
    ]
    if use_kratos:
        solver_specs.append(
            {"key": "kratos_only", "label": "kratos_only (10.4.4)", "kind": "kratos", "solver_mode": "kratos_only", "inn": False, "use_c": False, "color": "#DC2626", "ls": "-"}
        )

    prob0, fixed_dofs, load_nodes, hub_load, hub_roller = _build_true_half_mbb_problem(args.nx, args.ny, args.nz)
    f_rbe = distribute_6dof_rbe_load(
        prob0.mesh.coords,
        load_nodes,
        np.array([0.0, 0.0, -1000.0], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    f_glob = np.zeros(prob0.mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]

    solvers_data: dict[str, dict[str, Any]] = {}
    rho_map: dict[str, np.ndarray] = {}
    field_map: dict[str, np.ndarray] = {}
    hist_map: dict[str, list[float]] = {}

    for sp in solver_specs:
        prob, _, _, _, _ = _build_true_half_mbb_problem(args.nx, args.ny, args.nz)
        t0 = time.perf_counter()
        if sp["kind"] == "kratos":
            kr_res = run_kratos_only_case(prob, vol_frac=args.vol_frac, n_iter=args.n_iter, beta_max=8.0)
            elapsed_s = time.perf_counter() - t0
            rho_3d = kr_res.rho_3d
            comp_hist = list(kr_res.compliance_history)
            c_final = float(kr_res.final_compliance_Nmm)
            mnd_pct = float(kr_res.grayness_mnd_pct)
            meta_extra: dict[str, Any] = {"effective_solver": "kratos_only", "k_mem_bytes": 0}
        else:
            res = prob.solve(
                vol_frac=args.vol_frac,
                n_iter=args.n_iter,
                beta_max=8.0,
                optimizer="oc",
                solver_mode=sp["solver_mode"],
                inn_enhanced=sp["inn"],
                use_chidenn=sp["use_c"],
                pgd_n_modes=args.pgd_modes,
                pgd_n_als=args.pgd_als,
                pgd_tol=1e-4,
            )
            elapsed_s = time.perf_counter() - t0
            rho_3d = res.rho_3d
            comp_hist = list(res.compliance_history)
            c_final = float(comp_hist[-1])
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
                "k_mem_bytes": 0 if sp["solver_mode"] != "fem_3d" else None,
            }

        ev, field_3d = _verify_topology(prob.mesh, rho_3d, f_glob, fixed_dofs, hub_load, hub_roller, use_kratos)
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
        hist_map[sp["key"]] = comp_hist
        print(f"    done {sp['key']:14s} in {elapsed_s:5.1f}s | C_fin={c_final:7.2f} | C_Kr={ev['c_kratos_Nmm']:7.2f}", flush=True)

    rho_ref = rho_map["fem_3d"]
    c_kr_ref = float(solvers_data["fem_3d"]["c_kratos_Nmm"])
    for key, rec in solvers_data.items():
        iou_pct = 100.0 * compute_topology_iou(rho_map[key], rho_ref, threshold=0.45)
        c_kr_err_pct = 100.0 * abs(float(rec["c_kratos_Nmm"]) - c_kr_ref) / max(abs(c_kr_ref), 1e-18)
        rec["iou_vs_fem_pct"] = round(iou_pct, 2)
        rec["c_kratos_rel_err_pct"] = round(c_kr_err_pct, 2)
        print(
            f"  [{rec['label']:21s}] t={rec['elapsed_s']:5.1f}s | C_fin={rec['c_final_Nmm']:7.2f} | "
            f"C_Kr={rec['c_kratos_Nmm']:7.2f} (err={c_kr_err_pct:5.2f}%) | IoU={iou_pct:5.1f}% | "
            f"Mnd={rec['grayness_mnd_pct']:4.1f}% | Conn={rec['connected_26']}",
            flush=True,
        )

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "s06_true_mbb_summary.json"
    summary_payload = {
        "benchmark": "S06",
        "mesh": f"{args.nx}x{args.ny}x{args.nz}",
        "n_elems": int(prob0.mesh.n_elems),
        "n_dof": int(prob0.mesh.n_dof),
        "vol_frac": float(args.vol_frac),
        "n_iter": int(args.n_iter),
        "k_fem_mb": solvers_data["fem_3d"]["k_fem_mb"],
        "solvers": solvers_data,
    }
    out_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    top_keys = ["hidenn_td_on", "hidenn_pcg_c0", "hidenn_pcg_c1"]
    bot_keys = ["hidenn_td_off", "fem_3d", "kratos_only" if "kratos_only" in solvers_data else "fem_3d"]

    def _make_panel(k: str) -> TopologyPanelSpec:
        r = solvers_data[k]
        return TopologyPanelSpec(
            title=r["label"],
            subtitle=(
                f"t={r['elapsed_s']:.1f}s, C_Kr={r['c_kratos_Nmm']:.1f} ({r['c_kratos_rel_err_pct']:.1f}%), "
                f"IoU={r['iou_vs_fem_pct']:.1f}%, {'OK' if r['connected_26'] else 'WARN'}"
            ),
            mesh=prob0.mesh,
            rho_3d=rho_map[k],
            field_3d=field_map[k],
            solid_threshold=0.45,
            elev=16.0,
            azim=-72.0,
        )

    table_rows: list[list[str]] = []
    for sp in solver_specs:
        r = solvers_data[sp["key"]]
        table_rows.append([
            r["label"],
            f"{r['elapsed_s']:.1f} s",
            f"{r['c_final_Nmm']:.1f}",
            f"{r['c_kratos_Nmm']:.1f}",
            f"{r['c_kratos_rel_err_pct']:.2f}%",
            f"{r['iou_vs_fem_pct']:.1f}%",
            "OK" if r["connected_26"] else "WARN",
        ])

    def _plot_conv(ax) -> None:
        for sp in solver_specs:
            h = hist_map[sp["key"]]
            ax.plot(range(1, len(h) + 1), h, lw=1.5, ls=sp["ls"], color=sp["color"], label=sp["label"])
        ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Compliance (N·mm, log)")
        ax.set_title("6종 솔버 수렴 이력 (OC)")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=6.0, frameon=True)

    out_png = out_dir / "s06_true_mbb_dashboard.png"
    BenchmarkDashboardBuilder().render_paired_comparison_dashboard(
        out_png,
        suptitle="Stage 1 [S06] 고해상도 3D True Half-MBB — 6종 솔버 비교 vs Kratos 10.4.4",
        subtitle=(
            f"{args.nx}×{args.ny}×{args.nz} ({10*args.nx}×{10*args.ny}×{10*args.nz} mm, "
            f"{args.nx*args.ny*args.nz:,} el) · vf={args.vol_frac} · OC {args.n_iter}회 · 동일 Kratos von Mises 컬러바"
        ),
        panels_top=[_make_panel(k) for k in top_keys],
        panels_bottom=[_make_panel(k) for k in bot_keys],
        row_labels=("HiDeNN 비조립\n(0 B 3D K)", "기준선 · FEM\n· Kratos 10.4.4"),
        cbar_label="Kratos 10.4.4 von Mises Stress (MPa)" if use_kratos else "Python von Mises Stress (MPa)",
        table_title="6종 솔버 정량 비교 (기준: fem_3d, Kratos 독립 재해석)",
        table_headers=["Solver", "Time", "C_final", "C_Kratos", "Err%", "IoU%", "Conn"],
        table_rows=table_rows,
        plot_callback=_plot_conv,
        col_widths=[0.28, 0.11, 0.12, 0.12, 0.12, 0.12, 0.13],
        table_fontsize=7.0,
    )

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s06_guide

    guide_path = build_s06_guide(repo_root)
    print(f"Saved: {out_json} | {out_png} | {guide_path}", flush=True)


if __name__ == "__main__":
    main()
