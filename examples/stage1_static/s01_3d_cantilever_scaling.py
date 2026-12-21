"""Stage 1 Benchmark S01: 1:1 Paired Matrix-Free C-HiDeNN-TD/PGD vs Full 3D FEM Verification."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.sparse.linalg import spsolve

from wht_hto import (
    BenchmarkDashboardBuilder,
    DesignProblem,
    ForceLoadCase,
    TopologyPanelSpec,
    is_kratos_available,
)
from wht_hto.geometry import StructuredHexMesh3D
from wht_hto.kratos_adapter.implicit_dynamic import run_kratos_static_verification
from wht_hto.solvers import CHiDeNNTDSolver3D


def _elem_disp_mag_3d(nx: int, ny: int, nz: int, u_glob: np.ndarray) -> np.ndarray:
    """Convert nodal global displacement vector ``(3*nnx*nny*nnz,)`` to element-mean ``|u|`` (mm)."""
    u_nodes = np.linalg.norm(np.asarray(u_glob, dtype=np.float64).reshape(nx + 1, ny + 1, nz + 1, 3), axis=3)
    return 0.125 * (
        u_nodes[:-1, :-1, :-1]
        + u_nodes[1:, :-1, :-1]
        + u_nodes[:-1, 1:, :-1]
        + u_nodes[1:, 1:, :-1]
        + u_nodes[:-1, :-1, 1:]
        + u_nodes[1:, :-1, 1:]
        + u_nodes[:-1, 1:, 1:]
        + u_nodes[1:, 1:, 1:]
    )


def _sparse_nbytes(mat: Any) -> int:
    """Return total buffer bytes occupied by a SciPy CSR/CSC sparse matrix."""
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def _solve_fem_disp(mesh: StructuredHexMesh3D, rho_3d: np.ndarray, f_glob: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Assemble full 3D H8 stiffness matrix and solve nodal displacements via sparse direct LU."""
    t0 = time.perf_counter()
    K3d = mesh.assemble_K(rho_3d, penal=3.0).tocsc()
    k_bytes = _sparse_nbytes(K3d)
    fixed_dofs = np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)])
    free_dofs = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    u[free_dofs] = spsolve(K3d[free_dofs][:, free_dofs], f_glob[free_dofs])
    return u, time.perf_counter() - t0, k_bytes


def main() -> None:
    print("=== Stage 1 [S01] 1:1 Paired Matrix-Free C-HiDeNN-TD/PGD vs Full 3D FEM ===")

    # 1. Exact Kronecker bilinear energy equivalence (16x8x8, linear 1D basis)
    nx_1, ny_1, nz_1 = 16, 8, 8
    mesh = StructuredHexMesh3D(nx=nx_1, ny=ny_1, nz=nz_1, Lx=600.0, Ly=120.0, Lz=120.0)
    solver_lin = CHiDeNNTDSolver3D(nx=nx_1, ny=ny_1, nz=nz_1, Lx=600.0, Ly=120.0, Lz=120.0, use_chidenn_x=False)
    rng = np.random.default_rng(17)
    rho_u = np.full((nx_1, ny_1, nz_1), 1.0, dtype=np.float64)
    op_u = solver_lin.build_separated_operator(mesh.E0 * rho_u, rank_rho=4)
    K3d_u = mesh.assemble_K(rho_u, penal=3.0)

    X = rng.standard_normal((3, mesh.nnx))
    X[:, 0] = 0.0
    Y = rng.standard_normal((3, mesh.nny))
    Z = rng.standard_normal((3, mesh.nnz))
    u3d = np.einsum("ai,aj,ak->ijka", X, Y, Z).ravel()

    e_td = solver_lin.elastic_bilinear_form(op_u, X, Y, Z, X, Y, Z)
    e_fem = float(u3d @ (K3d_u @ u3d))
    rel_err = abs(e_td - e_fem) / abs(e_fem)
    print(
        f"  [1] Energy Equiv ({nx_1}x{ny_1}x{nz_1}, {mesh.n_dof:,} DoF): "
        f"TD={e_td:.8e} vs FEM={e_fem:.8e} | rel_err={rel_err:.3e} (< 1e-12: {rel_err < 1e-12})"
    )

    # 2. Non-uniform SIMP beam (16x8x8) — Matrix-Free PGD vs Full 3D FEM
    rho_12 = np.full((nx_1, ny_1, nz_1), 0.75, dtype=np.float64)
    rho_12[nx_1 // 2 :, :, :] = 0.45
    rho_12[:, ny_1 // 3 : 2 * ny_1 // 3, nz_1 // 3 : 2 * nz_1 // 3] = 0.25
    E_min = mesh.e_min_ratio * mesh.E0
    E_12 = E_min + (rho_12**3.0) * (mesh.E0 - E_min)
    f_12 = np.zeros(mesh.n_dof, dtype=np.float64)
    for nd in mesh.axis_B_nodes:
        f_12[3 * int(nd) + 2] = -1000.0 / len(mesh.axis_B_nodes)

    t0 = time.perf_counter()
    op_12 = solver_lin.build_separated_operator(E_12, rank_rho=12, max_rank=24, adaptive_tol=1e-3, n_als_cp=20)
    pgd_12 = solver_lin.solve_pgd_displacement(op_12, f_12, n_modes=12, n_als=5, pgd_tol=1e-6)
    t_pgd_12 = time.perf_counter() - t0
    u_pgd_12 = pgd_12.reconstruct_u_glob()

    u_fem_12, t_fem_12, k12_bytes = _solve_fem_disp(mesh, rho_12, f_12)
    c_fem_12 = float(f_12 @ u_fem_12)
    c_err_12 = abs(pgd_12.compliance_Nmm - c_fem_12) / c_fem_12
    u_err_12 = float(np.linalg.norm(u_pgd_12 - u_fem_12) / np.linalg.norm(u_fem_12))
    umag_12_pgd = _elem_disp_mag_3d(nx_1, ny_1, nz_1, u_pgd_12)
    umag_12_fem = _elem_disp_mag_3d(nx_1, ny_1, nz_1, u_fem_12)
    print(
        f"  [2] {nx_1}x{ny_1}x{nz_1} Non-Uniform ({mesh.n_dof:,} DoF): "
        f"C_pgd={pgd_12.compliance_Nmm:.4f} vs C_fem={c_fem_12:.4f} "
        f"| c_err={c_err_12:.3e}, u_err={u_err_12:.3e}, K_fem={k12_bytes/1e6:.2f} MB, "
        f"PGD={t_pgd_12*1000:.0f} ms vs FEM={t_fem_12*1000:.0f} ms"
    )

    # 3. Large-scale synthetic hollow beam (48x12x12, 24,843 DoF) — C-HiDeNN-TD (0 B K) vs Full 3D FEM
    nx_l, ny_l, nz_l = 48, 12, 12
    mesh_lg = StructuredHexMesh3D(nx=nx_l, ny=ny_l, nz=nz_l, Lx=600.0, Ly=120.0, Lz=120.0)
    solver_lg = CHiDeNNTDSolver3D(nx=nx_l, ny=ny_l, nz=nz_l, Lx=600.0, Ly=120.0, Lz=120.0, use_chidenn_x=True, p_order=2)
    rho_lg = np.full((nx_l, ny_l, nz_l), 0.70, dtype=np.float64)
    rho_lg[:, 3:9, 3:9] = 0.20  # Synthetic hollow test beam (outer 0.70 / inner core 0.20)
    E_lg = E_min + (rho_lg**3.0) * (mesh_lg.E0 - E_min)
    f_lg = np.zeros(mesh_lg.n_dof, dtype=np.float64)
    for nd in mesh_lg.axis_B_nodes:
        f_lg[3 * int(nd) + 2] = -1000.0 / len(mesh_lg.axis_B_nodes)

    t2 = time.perf_counter()
    op_lg = solver_lg.build_separated_operator(E_lg, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
    pgd_lg = solver_lg.solve_pgd_displacement(op_lg, f_lg, n_modes=8, n_als=4, pgd_tol=1e-4)
    t_pgd_lg = time.perf_counter() - t2
    u_pgd_lg = pgd_lg.reconstruct_u_glob()

    u_fem_lg, t_fem_lg, k48_bytes = _solve_fem_disp(mesh_lg, rho_lg, f_lg)
    c_fem_lg = float(f_lg @ u_fem_lg)
    c_err_lg = abs(pgd_lg.compliance_Nmm - c_fem_lg) / c_fem_lg
    u_err_lg = float(np.linalg.norm(u_pgd_lg - u_fem_lg) / np.linalg.norm(u_fem_lg))
    umag_lg_pgd = _elem_disp_mag_3d(nx_l, ny_l, nz_l, u_pgd_lg)
    umag_lg_fem = _elem_disp_mag_3d(nx_l, ny_l, nz_l, u_fem_lg)
    print(
        f"  [3] {nx_l}x{ny_l}x{nz_l} Synthetic Hollow ({mesh_lg.n_dof:,} DoF): "
        f"C_pgd={pgd_lg.compliance_Nmm:.4f} vs C_fem={c_fem_lg:.4f} "
        f"| c_err={c_err_lg:.3e}, u_err={u_err_lg:.3e}, CP_err={pgd_lg.cp_rel_err:.3e}, "
        f"K_fem={k48_bytes/1e6:.1f} MB, PGD={t_pgd_lg:.2f} s vs FEM={t_fem_lg:.2f} s"
    )

    # 4. 3D Cantilever TO (24x8x8) — Matrix-Free PGD TO vs Full 3D FEM TO
    nx_t, ny_t, nz_t = 24, 8, 8
    mesh_to = StructuredHexMesh3D(nx=nx_t, ny=ny_t, nz=nz_t, Lx=600.0, Ly=120.0, Lz=150.0)
    f_to = np.zeros(mesh_to.n_dof, dtype=np.float64)
    for nd in mesh_to.axis_B_nodes:
        f_to[3 * int(nd) + 2] = -1000.0 / len(mesh_to.axis_B_nodes)

    t3 = time.perf_counter()
    res_to_pgd = (
        DesignProblem.from_box(nx=nx_t, ny=ny_t, nz=nz_t, Lx=600.0, Ly=120.0, Lz=150.0)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -1000.0)))
        .solve(vol_frac=0.40, n_iter=20, beta_max=8.0, solver_mode="hidenn_td", optimizer="oc")
    )
    t_to_pgd = time.perf_counter() - t3

    t4 = time.perf_counter()
    res_to_fem = (
        DesignProblem.from_box(nx=nx_t, ny=ny_t, nz=nz_t, Lx=600.0, Ly=120.0, Lz=150.0)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -1000.0)))
        .solve(vol_frac=0.40, n_iter=20, beta_max=8.0, solver_mode="fem_3d", optimizer="oc")
    )
    t_to_fem = time.perf_counter() - t4

    # Apples-to-apples exact FEM evaluation of both final topologies
    u_to_pgd_on_fem, _, _ = _solve_fem_disp(mesh_to, res_to_pgd.rho_3d, f_to)
    u_to_fem_on_fem, _, k_to_bytes = _solve_fem_disp(mesh_to, res_to_fem.rho_3d, f_to)
    c_to_pgd_fem = float(f_to @ u_to_pgd_on_fem)
    c_to_fem_fem = float(f_to @ u_to_fem_on_fem)
    s_pgd = res_to_pgd.rho_3d >= 0.45
    s_fem = res_to_fem.rho_3d >= 0.45
    iou_pct = 100.0 * float(np.sum(s_pgd & s_fem) / max(int(np.sum(s_pgd | s_fem)), 1))
    mae_rho = float(np.mean(np.abs(res_to_pgd.rho_3d - res_to_fem.rho_3d)))
    umag_to_pgd = _elem_disp_mag_3d(nx_t, ny_t, nz_t, u_to_pgd_on_fem)
    umag_to_fem = _elem_disp_mag_3d(nx_t, ny_t, nz_t, u_to_fem_on_fem)

    kratos_info: dict[str, Any] | None = None
    if is_kratos_available():
        kr_12 = run_kratos_static_verification(mesh, rho_12, f_12, fixed_nodes=mesh.axis_A_nodes)
        kr_to_pgd = run_kratos_static_verification(mesh_to, res_to_pgd.rho_3d, f_to, fixed_nodes=mesh_to.axis_A_nodes)
        kr_to_fem = run_kratos_static_verification(mesh_to, res_to_fem.rho_3d, f_to, fixed_nodes=mesh_to.axis_A_nodes)
        kratos_info = {
            "case2_u_err_pgd_vs_kratos": float(f"{np.linalg.norm(u_pgd_12 - kr_12.u_glob) / np.linalg.norm(kr_12.u_glob):.3e}"),
            "case2_u_err_fem_vs_kratos": float(f"{np.linalg.norm(u_fem_12 - kr_12.u_glob) / np.linalg.norm(kr_12.u_glob):.3e}"),
            "case2_c_kratos_Nmm": round(float(f_12 @ kr_12.u_glob), 4),
            "case4_pgd_to_c_kratos_Nmm": round(float(f_to @ kr_to_pgd.u_glob), 3),
            "case4_fem_to_c_kratos_Nmm": round(float(f_to @ kr_to_fem.u_glob), 3),
            "case4_pgd_to_vm_max_mpa": round(float(kr_to_pgd.vm_max_mpa), 3),
            "case4_fem_to_vm_max_mpa": round(float(kr_to_fem.vm_max_mpa), 3),
            "case4_fem_to_u_err_vs_kratos": float(f"{np.linalg.norm(u_to_fem_on_fem - kr_to_fem.u_glob) / np.linalg.norm(kr_to_fem.u_glob):.3e}"),
        }
        print(
            f"  [Kratos 10.4.4] {nx_1}x{ny_1}x{nz_1} u_err(PGD/Kr)={kratos_info['case2_u_err_pgd_vs_kratos']:.2e}, "
            f"u_err(FEM/Kr)={kratos_info['case2_u_err_fem_vs_kratos']:.2e} | "
            f"{nx_t}x{ny_t}x{nz_t} TO C_Kr(PGD/FEM)={kratos_info['case4_pgd_to_c_kratos_Nmm']:.1f}/{kratos_info['case4_fem_to_c_kratos_Nmm']:.1f}, "
            f"u_err(FEM/Kr)={kratos_info['case4_fem_to_u_err_vs_kratos']:.2e}"
        )

    print(
        f"  [4] {nx_t}x{ny_t}x{nz_t} TO Parity ({mesh_to.n_dof:,} DoF): "
        f"PGD_TO(C_fem={c_to_pgd_fem:.2f}, vf={res_to_pgd.actual_vol_frac:.3f}, Mnd={res_to_pgd.metadata['grayness_mnd_pct']}%, t={t_to_pgd:.2f}s) "
        f"vs FEM_TO(C_fem={c_to_fem_fem:.2f}, vf={res_to_fem.actual_vol_frac:.3f}, Mnd={res_to_fem.metadata['grayness_mnd_pct']}%, t={t_to_fem:.2f}s) "
        f"| IoU={iou_pct:.1f}%, MAE={mae_rho:.4f}, K_fem={k_to_bytes/1e6:.2f} MB"
    )

    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "case1_energy_equiv": {
            "mesh": f"{nx_1}x{ny_1}x{nz_1}",
            "n_dof": int(mesh.n_dof),
            "rel_err": float(f"{rel_err:.3e}"),
        },
        "case2_nonuniform_beam": {
            "mesh": f"{nx_1}x{ny_1}x{nz_1}",
            "n_dof": int(mesh.n_dof),
            "c_pgd_Nmm": round(float(pgd_12.compliance_Nmm), 4),
            "c_fem_Nmm": round(c_fem_12, 4),
            "c_err": float(f"{c_err_12:.3e}"),
            "u_err": float(f"{u_err_12:.3e}"),
            "cp_rank": int(pgd_12.effective_cp_rank),
            "pgd_modes": int(pgd_12.n_modes),
            "k_fem_mb": round(k12_bytes / 1e6, 3),
            "t_pgd_s": round(t_pgd_12, 4),
            "t_fem_s": round(t_fem_12, 4),
        },
        "case3_synthetic_hollow_beam": {
            "mesh": f"{nx_l}x{ny_l}x{nz_l}",
            "n_dof": int(mesh_lg.n_dof),
            "c_pgd_Nmm": round(float(pgd_lg.compliance_Nmm), 4),
            "c_fem_Nmm": round(c_fem_lg, 4),
            "c_err": float(f"{c_err_lg:.3e}"),
            "u_err": float(f"{u_err_lg:.3e}"),
            "cp_rel_err": float(f"{pgd_lg.cp_rel_err:.3e}"),
            "cp_rank": int(pgd_lg.effective_cp_rank),
            "pgd_modes": int(pgd_lg.n_modes),
            "k_fem_mb": round(k48_bytes / 1e6, 3),
            "t_pgd_s": round(t_pgd_lg, 3),
            "t_fem_s": round(t_fem_lg, 3),
        },
        "case4_cantilever_to": {
            "mesh": f"{nx_t}x{ny_t}x{nz_t}",
            "n_dof": int(mesh_to.n_dof),
            "pgd_to_c_fem_Nmm": round(c_to_pgd_fem, 3),
            "fem_to_c_fem_Nmm": round(c_to_fem_fem, 3),
            "pgd_to_vf": round(float(res_to_pgd.actual_vol_frac), 4),
            "fem_to_vf": round(float(res_to_fem.actual_vol_frac), 4),
            "pgd_to_mnd_pct": res_to_pgd.metadata.get("grayness_mnd_pct"),
            "fem_to_mnd_pct": res_to_fem.metadata.get("grayness_mnd_pct"),
            "pgd_to_connected_26": bool(res_to_pgd.connectivity.hubs_connected_26),
            "fem_to_connected_26": bool(res_to_fem.connectivity.hubs_connected_26),
            "iou_pct": round(iou_pct, 2),
            "mae_rho": round(mae_rho, 4),
            "k_fem_mb": round(k_to_bytes / 1e6, 3),
            "t_pgd_s": round(t_to_pgd, 3),
            "t_fem_s": round(t_to_fem, 3),
        },
        "kratos": kratos_info,
    }
    json_path = out_dir / "s01_cantilever_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def _plot_errors(ax) -> None:
        labels = [
            f"Energy\n({nx_1}×{ny_1}×{nz_1})",
            f"c_err\n({nx_1}×{ny_1}×{nz_1})",
            f"u_err\n({nx_1}×{ny_1}×{nz_1})",
            f"c_err\n({nx_l}×{ny_l}×{nz_l})",
            f"u_err\n({nx_l}×{ny_l}×{nz_l})",
            f"CP_err\n({nx_l}×{ny_l}×{nz_l})",
        ]
        vals = [
            max(rel_err, 1e-16),
            max(c_err_12, 1e-16),
            max(u_err_12, 1e-16),
            max(c_err_lg, 1e-16),
            max(u_err_lg, 1e-16),
            max(float(pgd_lg.cp_rel_err), 1e-16),
        ]
        colors = ["#0F766E", "#2563EB", "#60A5FA", "#7C3AED", "#A78BFA", "#D97706"]
        bars = ax.bar(labels, vals, color=colors, width=0.60)
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 5e1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{round(np.log10(v))}" if v > 0 else "0"))
        ax.axhline(1e-12, color="#DC2626", ls="--", lw=1.0, label="Energy Target (1e-12)")
        ax.set_ylabel("Relative Error (log)")
        ax.set_title("PGD vs Full 3D FEM 상대오차 비교")
        ax.tick_params(axis="x", labelsize=7.0)
        ax.grid(True, axis="y", which="both", ls=":", alpha=0.45)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 2.1, f"{v:.1e}", ha="center", va="bottom", fontsize=6.8)
        ax.legend(loc="upper left", fontsize=7.5)

    out_png = out_dir / "s01_cantilever_dashboard.png"
    BenchmarkDashboardBuilder().render_paired_comparison_dashboard(
        out_png,
        suptitle="Stage 1 [S01] 3D Cantilever — Matrix-Free C-HiDeNN-TD/PGD vs Full 3D FEM / Kratos 10.4.4 1:1 비교",
        subtitle=(
            "Al (E=70,000 MPa, ν=0.33) · 끝단 Fz=-1000 N · 상단=비조립(0 B) vs 하단=3D FEM"
            + (f" · Kratos 정합({nx_1}×{ny_1}×{nz_1} u_err={kratos_info['case2_u_err_fem_vs_kratos']:.1e}, {nx_t}×{ny_t}×{nz_t} u_err={kratos_info['case4_fem_to_u_err_vs_kratos']:.1e})" if kratos_info else "")
        ),
        panels_top=[
            TopologyPanelSpec(
                title=f"[2a] {nx_1}×{ny_1}×{nz_1} 비균일 보 (PGD)",
                subtitle=f"0 B, C={pgd_12.compliance_Nmm:.2f}, c_err={c_err_12:.1e}, u_err={u_err_12:.1e}",
                mesh=mesh,
                rho_3d=rho_12,
                field_3d=umag_12_pgd,
                solid_threshold=0.45,
            ),
            TopologyPanelSpec(
                title=f"[3a] {nx_l}×{ny_l}×{nz_l} 임의 중공 보 (PGD)",
                subtitle=f"0 B, 외곽0.7/코어0.2, C={pgd_lg.compliance_Nmm:.2f}, c_err={c_err_lg:.1e}",
                mesh=mesh_lg,
                rho_3d=rho_lg,
                field_3d=umag_lg_pgd,
                solid_threshold=0.45,
            ),
            TopologyPanelSpec(
                title=f"[4a] {nx_t}×{ny_t}×{nz_t} 외팔보 TO (PGD TO)",
                subtitle=f"0 B, vf={res_to_pgd.actual_vol_frac:.3f}, C_fem={c_to_pgd_fem:.1f}, Conn={'OK' if res_to_pgd.connectivity.hubs_connected_26 else 'WARN'}",
                mesh=mesh_to,
                rho_3d=res_to_pgd.rho_3d,
                field_3d=umag_to_pgd,
                solid_threshold=0.45,
            ),
        ],
        panels_bottom=[
            TopologyPanelSpec(
                title=f"[2b] {nx_1}×{ny_1}×{nz_1} 비균일 보 (3D FEM)",
                subtitle=f"K={k12_bytes/1e6:.2f} MB, C={c_fem_12:.2f}, max|u|={float(np.max(umag_12_fem)):.3f}mm",
                mesh=mesh,
                rho_3d=rho_12,
                field_3d=umag_12_fem,
                solid_threshold=0.45,
            ),
            TopologyPanelSpec(
                title=f"[3b] {nx_l}×{ny_l}×{nz_l} 임의 중공 보 (3D FEM)",
                subtitle=f"K={k48_bytes/1e6:.1f} MB, C={c_fem_lg:.2f}, u_err={u_err_lg:.1e}",
                mesh=mesh_lg,
                rho_3d=rho_lg,
                field_3d=umag_lg_fem,
                solid_threshold=0.45,
            ),
            TopologyPanelSpec(
                title=f"[4b] {nx_t}×{ny_t}×{nz_t} 외팔보 TO (3D FEM TO)",
                subtitle=f"K={k_to_bytes/1e6:.2f} MB, vf={res_to_fem.actual_vol_frac:.3f}, C_fem={c_to_fem_fem:.1f}, IoU={iou_pct:.1f}%",
                mesh=mesh_to,
                rho_3d=res_to_fem.rho_3d,
                field_3d=umag_to_fem,
                solid_threshold=0.45,
            ),
        ],
        row_labels=("Matrix-Free PGD (3D K = 0 B)", "Full 3D FEM 기준해 (3D K 조립)"),
        cbar_label="Element-Mean Displacement |u| (mm)",
        table_title="S01 전 케이스 정량 1:1 비교 요약 (PGD vs Full 3D FEM)",
        table_headers=["Case", "DoF", "3D K", "CP_R / modes", "C (N·mm)", "Error / IoU / Conn", "Time"],
        table_rows=[
            [f"[1] {nx_1}×{ny_1}×{nz_1} Energy", f"{mesh.n_dof:,}", "Ref", "R=4 / -", "-", f"{rel_err:.2e}", "-"],
            [f"[2a] {nx_1}×{ny_1}×{nz_1} PGD", f"{mesh.n_dof:,}", "0 B", f"R={pgd_12.effective_cp_rank} / {pgd_12.n_modes}", f"{pgd_12.compliance_Nmm:.2f}", f"c:{c_err_12:.1e}, u:{u_err_12:.1e}", f"{t_pgd_12*1000:.0f} ms"],
            [f"[2b] {nx_1}×{ny_1}×{nz_1} FEM", f"{mesh.n_dof:,}", f"{k12_bytes/1e6:.2f} MB", "-", f"{c_fem_12:.2f}", "Ref", f"{t_fem_12*1000:.0f} ms"],
            [f"[3a] {nx_l}×{ny_l}×{nz_l} PGD", f"{mesh_lg.n_dof:,}", "0 B", f"R={pgd_lg.effective_cp_rank} / {pgd_lg.n_modes}", f"{pgd_lg.compliance_Nmm:.2f}", f"c:{c_err_lg:.1e}, CP:{pgd_lg.cp_rel_err:.1e}", f"{t_pgd_lg:.2f} s"],
            [f"[3b] {nx_l}×{ny_l}×{nz_l} FEM", f"{mesh_lg.n_dof:,}", f"{k48_bytes/1e6:.1f} MB", "-", f"{c_fem_lg:.2f}", "Ref", f"{t_fem_lg:.2f} s"],
            [f"[4a] {nx_t}×{ny_t}×{nz_t} PGD TO", f"{mesh_to.n_dof:,}", "0 B", f"R={res_to_pgd.metadata.get('effective_cp_rank')} / {res_to_pgd.metadata.get('pgd_modes')}", f"{c_to_pgd_fem:.1f}", f"{'OK' if res_to_pgd.connectivity.hubs_connected_26 else 'WARN'} / Mnd {res_to_pgd.metadata.get('grayness_mnd_pct')}%", f"{t_to_pgd:.1f} s"],
            [f"[4b] {nx_t}×{ny_t}×{nz_t} FEM TO", f"{mesh_to.n_dof:,}", f"{k_to_bytes/1e6:.2f} MB", "-", f"{c_to_fem_fem:.1f}", f"IoU {iou_pct:.1f}% / MAE {mae_rho:.3f}", f"{t_to_fem:.1f} s"],
        ],
        plot_callback=_plot_errors,
        cmap_name="pasteljet",
        col_widths=[0.19, 0.09, 0.11, 0.13, 0.11, 0.26, 0.11],
        table_fontsize=7.2,
    )
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "examples") not in sys.path:
        sys.path.insert(0, str(repo_root / "examples"))
    from benchmark_guides import build_s01_guide

    guide_path = build_s01_guide(repo_root)
    print(f"Saved: {json_path} | {out_png} | {guide_path}")


if __name__ == "__main__":
    main()
