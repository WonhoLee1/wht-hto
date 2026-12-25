"""Stage T — T03: 3D Void Frame Bending/Torsion Ratio Transfer (topology bifurcation test)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_param_to import STAGE_T_DEFAULT_OUT, QuerySpec, assemble_rbe_force_vector, run_stage_t_benchmark

from wht_hto import DesignProblem, ForceLoadCase, MaterialConfig


def _load_fm(alpha: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    a = float(alpha)
    return ((0.0, 0.0, -800.0 * (1.0 - a)), (120_000.0 * a, 0.0, 0.0))


def _build_problem(params: tuple[float, ...]) -> DesignProblem:
    alpha = params[0]
    prob = DesignProblem.from_box(
        nx=28, ny=8, nz=8, Lx=280.0, Ly=80.0, Lz=80.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    mesh = prob.mesh
    void_mask = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    void_mask[9:19, :, 2:6] = True
    prob.void_mask = void_mask
    prob.non_design_mask[0, :, :] = True
    prob.non_design_mask[-1, :, :] = True
    f_vec, m_vec = _load_fm(alpha)
    prob.set_manufacturing(symmetry="none")
    prob.add_loadcase(ForceLoadCase(name=f"Alpha_{alpha:.2f}", force_N=f_vec, moment_Nmm=m_vec))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_vec, m_vec = _load_fm(params[0])
    f_glob = assemble_rbe_force_vector(prob, f_vec, m_vec)
    fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t03(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 24, n_iter_warm: int = 8) -> dict[str, Any]:
    return run_stage_t_benchmark(
        bench_id="T03",
        slug="bend_torsion_ratio",
        title="3D 관통 홀 프레임 굽힘↔비틀림 비율 전이 (위상 분기)",
        subtitle="α=0(순수 굽힘) → α=1(순수 비틀림) 위상 분기 · 학습 5점 → ID(0.35, 0.65) · OOD(1.15)",
        axis_label="비틀림/굽힘 비율 α",
        param_names=["torsion_ratio"],
        train_grids=[np.array([0.0, 0.25, 0.50, 0.75, 1.0])],
        build_train_problem=_build_problem,
        query_specs=[
            QuerySpec("α=0.35", "ID", (0.35,), _build_problem, _eval_load, "굽힘 우세 혼합"),
            QuerySpec("α=0.65", "ID", (0.65,), _build_problem, _eval_load, "비틀림 우세 혼합"),
            QuerySpec("α=1.15", "OOD", (1.15,), _build_problem, _eval_load, "역굽힘+강비틀림 외삽"),
        ],
        vol_frac=0.35,
        n_iter_cold=n_iter_cold,
        n_iter_warm=n_iter_warm,
        optimizer="oc",
        use_itd_bc=True,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_t03()
