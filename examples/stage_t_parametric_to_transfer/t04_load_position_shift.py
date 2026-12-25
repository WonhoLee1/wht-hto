"""Stage T — T04: 3D Portal Girder Moving Load Position Transfer (xi_L in [0.20, 0.80], OOD 0.12)."""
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


def _build_problem(params: tuple[float, ...]) -> DesignProblem:
    xi_l = float(params[0])
    prob = DesignProblem.from_box(
        nx=30, ny=6, nz=10, Lx=300.0, Ly=60.0, Lz=100.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    mesh = prob.mesh
    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design[:, :, -1] = True
    non_design[:3, :, 0] = True
    non_design[-3:, :, 0] = True
    c = mesh.coords
    at_bot = np.isclose(c[:, 2], mesh.zs[0])
    in_piers = (c[:, 0] <= mesh.xs[3] + 1e-6) | (c[:, 0] >= mesh.xs[-4] - 1e-6)
    fixed_nodes = np.flatnonzero(at_bot & in_piers)

    x_load = xi_l * mesh.Lx
    half_w = max(mesh.dx, 0.05 * mesh.Lx)
    load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & (np.abs(c[:, 0] - x_load) <= half_w))
    if load_nodes.size == 0:
        load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]))
    prob.non_design_mask = non_design
    prob.fixed_nodes = fixed_nodes
    prob.load_nodes = load_nodes
    prob.arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name=f"Load_{xi_l:.2f}L", force_N=(0.0, 0.0, -1500.0)))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_glob = assemble_rbe_force_vector(prob, (0.0, 0.0, -1500.0))
    fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t04(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 24, n_iter_warm: int = 8) -> dict[str, Any]:
    return run_stage_t_benchmark(
        bench_id="T04",
        slug="load_position_shift",
        title="3D 포털 거더 상판 하중 위치 이동 전이",
        subtitle="학습 5점 ξ_L=[0.20..0.80] → 미지 ID(0.42, 0.72) 및 OOD(0.12) (고스팅 vs 보정)",
        axis_label="하중 작용 위치 ξ_L = x/L",
        param_names=["xi_load"],
        train_grids=[np.array([0.20, 0.35, 0.50, 0.65, 0.80])],
        build_train_problem=_build_problem,
        query_specs=[
            QuerySpec("ξ_L=0.42", "ID", (0.42,), _build_problem, _eval_load, "중앙 좌측 내삽"),
            QuerySpec("ξ_L=0.72", "ID", (0.72,), _build_problem, _eval_load, "우측 편심 내삽"),
            QuerySpec("ξ_L=0.12", "OOD", (0.12,), _build_problem, _eval_load, "좌단 근접 외삽"),
        ],
        vol_frac=0.32,
        n_iter_cold=n_iter_cold,
        n_iter_warm=n_iter_warm,
        optimizer="oc",
        use_itd_bc=True,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_t04()
