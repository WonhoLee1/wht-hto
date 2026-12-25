"""Stage T — T06: 3D GE-Style Bracket 2D Coupled Transfer (Load Angle x Support Offset, 3x3 grid)."""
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


def _angle_force(deg: float, mag_N: float = 1200.0) -> tuple[float, float, float]:
    rad = math.radians(float(deg))
    return (mag_N * math.sin(rad), 0.0, -mag_N * math.cos(rad))


def _build_problem(params: tuple[float, ...]) -> DesignProblem:
    theta_deg, xi_bc = float(params[0]), float(params[1])
    prob = DesignProblem.from_box(
        nx=24, ny=8, nz=10, Lx=240.0, Ly=80.0, Lz=100.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    mesh = prob.mesh
    void_mask = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    lug_x0, lug_x1, lug_z0 = 8, 16, 6
    void_mask[:lug_x0, :, lug_z0:] = True
    void_mask[lug_x1:, :, lug_z0:] = True

    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design[lug_x0:lug_x1, :, -1] = True
    c = mesh.coords
    at_bot = np.isclose(c[:, 2], mesh.zs[0])
    x_l = xi_bc * mesh.Lx
    x_r = (1.0 - xi_bc) * mesh.Lx
    hw = max(mesh.dx * 1.1, 0.06 * mesh.Lx)
    in_sup = (np.abs(c[:, 0] - x_l) <= hw) | (np.abs(c[:, 0] - x_r) <= hw)
    fixed_nodes = np.flatnonzero(at_bot & in_sup)
    if fixed_nodes.size == 0:
        fixed_nodes = np.flatnonzero(at_bot & ((c[:, 0] <= mesh.xs[3]) | (c[:, 0] >= mesh.xs[-4])))
    non_design |= mesh.elements_touching_nodes(fixed_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)

    load_nodes = np.flatnonzero(
        np.isclose(c[:, 2], mesh.zs[-1])
        & (c[:, 0] >= mesh.xs[lug_x0] - 1e-6)
        & (c[:, 0] <= mesh.xs[lug_x1] + 1e-6)
    )
    prob.void_mask = void_mask
    prob.non_design_mask = non_design
    prob.fixed_nodes = fixed_nodes
    prob.load_nodes = load_nodes
    prob.arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name=f"GE_{theta_deg:+.0f}_{xi_bc:.2f}", force_N=_angle_force(theta_deg)))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_glob = assemble_rbe_force_vector(prob, _angle_force(params[0]))
    fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t06(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 24, n_iter_warm: int = 8) -> dict[str, Any]:
    return run_stage_t_benchmark(
        bench_id="T06",
        slug="ge_bracket_2d_load_bc",
        title="3D GE형 브래킷 2D 복합(하중각 × 고정부 위치) 전이",
        subtitle="학습 3×3=9점 θ∈[-45°,0°,45°] × ξ_BC∈[0.15,0.25,0.35] → ID 2점 · OOD 1점",
        axis_label="2D 복합 (θ deg × ξ_BC)",
        param_names=["theta_deg", "xi_bc"],
        train_grids=[
            np.array([-45.0, 0.0, 45.0]),
            np.array([0.15, 0.25, 0.35]),
        ],
        build_train_problem=_build_problem,
        query_specs=[
            QuerySpec("(+20°, 0.22)", "ID", (20.0, 0.22), _build_problem, _eval_load, "2D 내삽 1"),
            QuerySpec("(-25°, 0.30)", "ID", (-25.0, 0.30), _build_problem, _eval_load, "2D 내삽 2"),
            QuerySpec("(+60°, 0.40)", "OOD", (60.0, 0.40), _build_problem, _eval_load, "2D 외삽"),
        ],
        vol_frac=0.34,
        n_iter_cold=n_iter_cold,
        n_iter_warm=n_iter_warm,
        optimizer="oc",
        use_itd_bc=True,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_t06()
