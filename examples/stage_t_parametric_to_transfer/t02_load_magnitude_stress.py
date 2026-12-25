"""Stage T — T02: 3D L-Bracket Load Magnitude Transfer (scale invariance + stress-constrained nonlinearity)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_param_to import STAGE_T_DEFAULT_OUT, QuerySpec, assemble_rbe_force_vector, run_stage_t_benchmark

from wht_hto import DesignProblem, ForceLoadCase, MaterialConfig, compute_topology_iou
from wht_hto.optimization.responses import evaluate_pnorm_stress_constraint


def _build_lbracket(scale: float) -> DesignProblem:
    prob = DesignProblem.from_box(
        nx=16, ny=4, nz=16, Lx=160.0, Ly=40.0, Lz=160.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    mesh = prob.mesh
    void_mask = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    void_mask[6:, :, 6:] = True
    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design[:6, :, -1] = True
    non_design[-1, :, :6] = True
    c = mesh.coords
    fixed_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & (c[:, 0] <= mesh.xs[6] + 1e-6))
    load_nodes = np.flatnonzero(np.isclose(c[:, 0], mesh.Lx) & (c[:, 2] <= mesh.zs[6] + 1e-6))
    prob.void_mask = void_mask
    prob.non_design_mask = non_design
    prob.fixed_nodes = fixed_nodes
    prob.load_nodes = load_nodes
    prob.arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name=f"Tip_{scale:.2f}x", force_N=(0.0, 0.0, -500.0 * float(scale))))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_glob = assemble_rbe_force_vector(prob, (0.0, 0.0, -500.0 * float(params[0])))
    fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t02(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 44, n_iter_warm: int = 18) -> dict[str, Any]:
    # 1) Pre-check: unconstrained pure-compliance load magnitude invariance (0.5x vs 2.0x)
    p_lo = _build_lbracket(0.5)
    p_hi = _build_lbracket(2.0)
    r_lo = p_lo.solve(vol_frac=0.42, n_iter=12, optimizer="oc", solver_mode="fem_3d")
    r_hi = p_hi.solve(vol_frac=0.42, n_iter=12, optimizer="oc", solver_mode="fem_3d")
    inv_iou_pct = float(compute_topology_iou(r_lo.rho_3d, r_hi.rho_3d, threshold=0.45)) * 100.0

    # Measure baseline s=1.0 P-norm stress so s=0.80 is inactive and s>=1.10 actively reinforces the corner
    p_ref = _build_lbracket(1.0)
    r_ref = p_ref.solve(vol_frac=0.42, n_iter=14, optimizer="oc", solver_mode="fem_3d")
    f_ref, fd_ref = _eval_load(p_ref, (1.0,))
    free_m = np.ones(p_ref.mesh.n_dof, dtype=bool)
    free_m[fd_ref] = False
    fi = np.flatnonzero(free_m)
    k_ff = p_ref.mesh.assemble_K(r_ref.rho_3d, penal=3.0)[fi][:, fi].tocsc()
    lu_ff = splu(k_ff)
    u_ref = np.zeros(p_ref.mesh.n_dof, dtype=np.float64)
    u_ref[fi] = lu_ff.solve(f_ref[fi])
    edofs = np.stack([3 * p_ref.mesh.conn + c for c in range(3)], axis=2).reshape(p_ref.mesh.n_elems, 24)
    _, _, pn_ref, _ = evaluate_pnorm_stress_constraint(
        p_ref.mesh, r_ref.rho_3d, fi, edofs, lu_ff, [u_ref], [None], 100.0,
        active_mask=~p_ref.void_mask, penal=3.0, p_norm=8.0, q_relax=0.5,
    )
    stress_limit_mpa = round(max(float(pn_ref) * 1.12, 1.0), 3)

    return run_stage_t_benchmark(
        bench_id="T02",
        slug="load_magnitude_stress",
        title="3D L-브래킷 하중 크기 배율 전이 (응력 제약 활성)",
        subtitle=f"무제약 불변성 IoU={inv_iou_pct:.1f}% · 응력 한도 σ_lim={stress_limit_mpa:.2f} MPa (s=0.80 비활성 → s=1.55 강활성)",
        axis_label="하중 크기 배율 s (×500 N)",
        param_names=["load_scale"],
        train_grids=[np.array([0.80, 1.00, 1.20, 1.40])],
        build_train_problem=lambda p: _build_lbracket(p[0]),
        query_specs=[
            QuerySpec("s=1.10×", "ID", (1.10,), lambda p: _build_lbracket(p[0]), _eval_load, "경계 응력 활성"),
            QuerySpec("s=1.30×", "ID", (1.30,), lambda p: _build_lbracket(p[0]), _eval_load, "중간 응력 활성"),
            QuerySpec("s=1.55×", "OOD", (1.55,), lambda p: _build_lbracket(p[0]), _eval_load, "고응력 외삽"),
        ],
        vol_frac=0.42,
        n_iter_cold=n_iter_cold,
        n_iter_warm=n_iter_warm,
        optimizer="nlopt_mma",
        train_solver_mode="fem_3d",
        use_itd_bc=False,
        warm_beta_init=1.5,
        extra_solve_kwargs={
            "max_stress_mpa": stress_limit_mpa,
            "stress_p_norm": 8.0,
            "stress_q_relax": 0.5,
            "mma_obj_scale": 1.0,
        },
        extra_metadata={
            "unconstrained_scale_invariance_iou_pct": round(inv_iou_pct, 2),
            "baseline_pnorm_s1_mpa": round(float(pn_ref), 3),
            "stress_limit_mpa": stress_limit_mpa,
        },
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_t02()
