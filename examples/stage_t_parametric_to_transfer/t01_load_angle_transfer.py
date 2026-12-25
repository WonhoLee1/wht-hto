"""Stage T — T01: 3D Cantilever Tip Load Angle Transfer (theta in [-60, +60] deg, OOD +75 deg)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common_param_to import STAGE_T_DEFAULT_OUT, QuerySpec, assemble_rbe_force_vector, run_stage_t_benchmark

from wht_hto import DesignProblem, ForceLoadCase, MaterialConfig


def _angle_force(deg: float, mag_N: float = 1000.0) -> tuple[float, float, float]:
    rad = math.radians(float(deg))
    return (mag_N * math.sin(rad), 0.0, -mag_N * math.cos(rad))


def _build_problem(params: tuple[float, ...]) -> DesignProblem:
    theta_deg = params[0]
    prob = DesignProblem.from_box(
        nx=24, ny=6, nz=10, Lx=300.0, Ly=60.0, Lz=120.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name=f"Tip_{theta_deg:+.0f}deg", force_N=_angle_force(theta_deg)))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_glob = assemble_rbe_force_vector(prob, _angle_force(params[0]))
    fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t01(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 24, n_iter_warm: int = 8) -> dict[str, Any]:
    return run_stage_t_benchmark(
        bench_id="T01",
        slug="load_angle_transfer",
        title="3D 외팔보 끝단 하중 방향각 전이",
        subtitle="학습 5점 [-60°, -30°, 0°, +30°, +60°] → 미지 ID(+15°, -45°) 및 OOD(+75°)",
        axis_label="하중 방향각 θ (deg)",
        param_names=["theta_deg"],
        train_grids=[np.array([-60.0, -30.0, 0.0, 30.0, 60.0])],
        build_train_problem=_build_problem,
        query_specs=[
            QuerySpec("θ=+15°", "ID", (15.0,), _build_problem, _eval_load, "내삽 각도 (전단+축력)"),
            QuerySpec("θ=-45°", "ID", (-45.0,), _build_problem, _eval_load, "내삽 음각도"),
            QuerySpec("θ=+75°", "OOD", (75.0,), _build_problem, _eval_load, "외삽 고축력 각도"),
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
    run_t01()
