"""Stage T — T05: 3D Arch/Bracket Support Position Shift + Discrete BC Switch (Pinned -> Roller)."""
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


def _build_problem(params: tuple[float, ...], *, right_roller: bool = False) -> DesignProblem:
    xi_bc = float(params[0])
    prob = DesignProblem.from_box(
        nx=28, ny=6, nz=10, Lx=280.0, Ly=60.0, Lz=100.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    mesh = prob.mesh
    c = mesh.coords
    at_bot = np.isclose(c[:, 2], mesh.zs[0])
    left_nodes = np.flatnonzero(at_bot & (c[:, 0] <= mesh.xs[2] + 1e-6))

    x_right_c = (1.0 - xi_bc) * mesh.Lx
    half_w = max(mesh.dx * 1.1, 0.045 * mesh.Lx)
    right_nodes = np.flatnonzero(at_bot & (np.abs(c[:, 0] - x_right_c) <= half_w))
    if right_nodes.size == 0:
        nearest = float(mesh.xs[np.argmin(np.abs(mesh.xs - x_right_c))])
        right_nodes = np.flatnonzero(at_bot & (np.abs(c[:, 0] - nearest) <= mesh.dx + 1e-6))

    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design[:, :, -1] = True
    non_design[:2, :, 0] = True
    sup_elems = mesh.elements_touching_nodes(right_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)
    non_design |= sup_elems

    fixed_nodes = np.unique(np.concatenate([left_nodes, right_nodes]))
    if right_roller:
        # Left pinned (ux, uy, uz = 0), right roller (uy, uz = 0, ux free)
        dofs_l = np.concatenate([3 * left_nodes + k for k in range(3)])
        dofs_r = np.concatenate([3 * right_nodes + 1, 3 * right_nodes + 2])
        fixed_dofs: np.ndarray | None = np.unique(np.concatenate([dofs_l, dofs_r]))
    else:
        fixed_dofs = None

    load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & (np.abs(c[:, 0] - 0.5 * mesh.Lx) <= max(mesh.dx, 0.06 * mesh.Lx)))
    prob.non_design_mask = non_design
    prob.fixed_nodes = fixed_nodes
    prob.fixed_dofs = fixed_dofs
    prob.load_nodes = load_nodes
    prob.arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name=f"Sup_{xi_bc:.2f}_{'Rol' if right_roller else 'Pin'}", force_N=(0.0, 0.0, -1500.0)))
    return prob


def _eval_load(prob: DesignProblem, params: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    f_glob = assemble_rbe_force_vector(prob, (0.0, 0.0, -1500.0))
    if prob.fixed_dofs is not None:
        fixed_dofs = np.unique(np.asarray(prob.fixed_dofs, dtype=np.int64))
    else:
        fixed_dofs = np.unique(np.concatenate([3 * prob.fixed_nodes + c for c in range(3)]))
    return f_glob, fixed_dofs


def run_t05(output_dir: Path = STAGE_T_DEFAULT_OUT, *, use_kratos: bool = True, n_iter_cold: int = 24, n_iter_warm: int = 8) -> dict[str, Any]:
    return run_stage_t_benchmark(
        bench_id="T05",
        slug="support_bc_change",
        title="3D 아치/브래킷 고정부 위치 이동 + 구속 타입 전환",
        subtitle="학습 ξ_BC=[0.15..0.45] (Pinned-Pinned) → ID(0.20) · OOD(0.55) · 이산 전환(Pinned→Roller)",
        axis_label="우측 지지대 오프셋 ξ_BC (및 롤러 전환)",
        param_names=["xi_bc"],
        train_grids=[np.array([0.15, 0.25, 0.35, 0.45])],
        build_train_problem=lambda p: _build_problem(p, right_roller=False),
        query_specs=[
            QuerySpec("ξ_BC=0.20 Pin", "ID", (0.20,), lambda p: _build_problem(p, right_roller=False), _eval_load, "지지 위치 내삽"),
            QuerySpec("ξ_BC=0.55 Pin", "OOD", (0.55,), lambda p: _build_problem(p, right_roller=False), _eval_load, "중앙 근접 지지 외삽"),
            QuerySpec("ξ_BC=0.25 Roller", "BC_TYPE", (0.25,), lambda p: _build_problem(p, right_roller=True), _eval_load, "Pinned→Roller 이산 구속 전환"),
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
    run_t05()
