"""Interactive Studio Track-vs-FEM Comparator for parametric load angle and support BC.

Allows users in WHT-HTO Studio to adjust load direction ``load_angle_deg``, support position
``support_pos_ratio``, and support type (``"fixed"`` | ``"roller"``) across three 3D geometries
and compare runtime, compliance error, topology IoU (or displacement L2 error), stress, BC
leakage, and stiffness memory across unified Track definitions against ``Track FEM``.

All solvers run strictly in FP64 with zero mocking.
"""
from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from wht_hto.api import DesignProblem
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.kratos_opt_runner import compute_topology_iou
from wht_hto.loadcases import ForceLoadCase
from wht_hto.optimization.regularization import compute_grayness_mnd
from wht_hto.optimization.responses import compute_element_von_mises_3d
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D, resolve_pgd_preset
from wht_hto.solvers.direct_solver import factorize_sparse, is_pardiso_available
from wht_hto.solvers.itd_sdf_blending import (
    build_itd_blending_from_fixed_dofs,
    solve_itd_blended_pcg,
    solve_itd_pure_pgd_als,
)
from wht_hto.solvers.smart_router import resolve_smart_solver_plan
from wht_hto.verification.connectivity_gate import check_and_clean_connectivity

GeometryPreset = Literal["cantilever_3d", "ge_bracket_3d", "mbb_beam_3d"]
TaskType = Literal["fe_analysis", "topology_opt"]
SupportType = Literal["fixed", "roller"]

FE_TRACK_KEYS: tuple[str, ...] = (
    "track_fem",
    "track_a_td_base",
    "track_a_td_balanced",
    "track_a_td_refined",
    "track_a_td_bal_itd",
    "track_a_td_high_itd",
    "track_a_pcg",
    "track_a_pcg_itd",
)

TO_TRACK_KEYS: tuple[str, ...] = (
    "track_fem",
    "track_a_td_base",
    "track_a_td_balanced",
    "track_a_td_refined",
    "track_a_td_bal_itd",
    "track_a_td_high_itd",
    "track_a_pcg",
    "track_a_pc_rb",
    "track_a_pc_rb_itd",
)

TRACK_KEY_ALIASES: dict[str, str] = {
    "track_a_de": "track_a_pc_rb",
    "track_a_de_itd": "track_a_pc_rb_itd",
}

TRACK_LABELS: dict[str, str] = {
    "track_fem": "Track FEM",
    "track_a_td_base": "Track A (TD-Base)",
    "track_a_td_balanced": "Track A (TD-Balanced)",
    "track_a_td_refined": "Track A (TD-Refined)",
    "track_a_td_bal_itd": "Track A (TD-Balanced)+ITD",
    "track_a_td_high_itd": "Track A (TD-High48)+ITD",
    "track_a_pcg": "Track A (PCG)",
    "track_a_pcg_itd": "Track A (PCG)+ITD",
    "track_a_pc_rb": "Track A+PC+RB",
    "track_a_pc_rb_itd": "Track A+PC+RB+ITD",
}

GEOMETRY_PRESETS: dict[str, dict[str, Any]] = {
    "cantilever_3d": {
        "name": "3D 외팔보 (이동 지지·각도 하중)",
        "Lx": 160.0,
        "Ly": 60.0,
        "Lz": 60.0,
        "support_range": (0.0, 0.45),
    },
    "ge_bracket_3d": {
        "name": "3D GE 브래킷 (양단 패드·각도 하중)",
        "Lx": 240.0,
        "Ly": 80.0,
        "Lz": 100.0,
        "support_range": (0.10, 0.40),
    },
    "mbb_beam_3d": {
        "name": "3D MBB 빔 (지지 간격·각도 하중)",
        "Lx": 240.0,
        "Ly": 60.0,
        "Lz": 80.0,
        "support_range": (0.0, 0.35),
    },
}


def _edofs_for_mesh(mesh: StructuredHexMesh3D) -> np.ndarray:
    """Build ``(n_elems, 24)`` global DOF map for structured H8 mesh."""
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    return edofs


def _assemble_rbe_force_vector(
    mesh: StructuredHexMesh3D,
    load_nodes: np.ndarray,
    force_vec: np.ndarray,
) -> np.ndarray:
    """Assemble exact 6-DoF RBE global force vector matching ``DesignProblem._compile_solver_cases``."""
    moment_zero = np.zeros(3, dtype=np.float64)
    f_rbe = distribute_6dof_rbe_load(mesh.coords, load_nodes, force_vec, moment_zero)
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(load_nodes):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
    return f_glob


def _csc_nbytes_mb(mat: Any) -> float:
    """Return CSC sparse matrix memory footprint in MiB."""
    return float(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes) / (1024.0**2)


def _build_fe_viewer_payload(
    mesh: StructuredHexMesh3D,
    elem_energy_3d: np.ndarray,
    non_design_mask: np.ndarray,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    arrow_origin: list[float],
    force_vec: np.ndarray,
    model_info: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Build Studio Three.js-compatible voxel payload for solid linear FE analysis."""
    e_flat = elem_energy_3d.ravel()
    e_max = max(float(np.max(e_flat)) if e_flat.size else 1.0, 1e-18)
    load_elem_3d = mesh.elements_touching_nodes(load_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)
    bc_elem_3d = mesh.elements_touching_nodes(fixed_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)
    voxels: list[dict[str, Any]] = []
    for i in range(mesh.nx):
        cx = round(float(mesh.xs[i] + 0.5 * mesh.dx), 2)
        for j in range(mesh.ny):
            cy = round(float(mesh.ys[j] + 0.5 * mesh.dy), 2)
            for k in range(mesh.nz):
                cz = round(float(mesh.zs[k] + 0.5 * mesh.dz), 2)
                is_load = bool(load_elem_3d[i, j, k])
                is_bc = bool(bc_elem_3d[i, j, k])
                reg = "load" if is_load else ("bc" if is_bc else ("non_design" if non_design_mask[i, j, k] else "design"))
                voxels.append({
                    "elem_idx": int((i * mesh.ny + j) * mesh.nz + k),
                    "i": i,
                    "j": j,
                    "k": k,
                    "x": cx,
                    "y": cy,
                    "z": cz,
                    "rho": 1.0,
                    "val": round(float(elem_energy_3d[i, j, k] / e_max), 4),
                    "role": "non_design" if (is_load or is_bc or non_design_mask[i, j, k]) else "design",
                    "region": reg,
                    "is_load": is_load,
                    "is_bc": is_bc,
                })
    arrow = {"origin": arrow_origin, "force": [float(v) for v in force_vec], "moment": [0.0, 0.0, 0.0], "label": "ParamLoad"}
    return {
        "model": model_info,
        "analysis_type": "fe_analysis",
        "voxel_size": [round(mesh.dx, 2), round(mesh.dy, 2), round(mesh.dz, 2)],
        "bbox": [mesh.Lx, mesh.Ly, mesh.Lz],
        "voxels": voxels,
        "load_arrow": arrow,
        "load_arrows": [arrow],
        "rbe_origin": arrow_origin,
        "fixed_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in mesh.coords[fixed_nodes]],
        "load_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in mesh.coords[load_nodes]],
        "metrics": metrics,
        "audit_checks": [],
    }


def _evaluate_fem_metrics_for_rho(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    penal: float = 3.0,
) -> dict[str, Any]:
    """Evaluate exact 3D FEM compliance, displacement, and von Mises P99 stress for ``rho_3d``."""
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    k_mat = mesh.assemble_K(rho_3d, penal=penal)
    k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        u[free_dofs] = fac.solve(f_glob[free_dofs])
    edofs = _edofs_for_mesh(mesh)
    vm_solid, _, _ = compute_element_von_mises_3d(mesh, u, edofs)
    r_flat = np.asarray(rho_3d, dtype=np.float64).ravel()
    e_ratio = mesh.e_min_ratio + (r_flat**penal) * (1.0 - mesh.e_min_ratio)
    vm_phys = vm_solid * e_ratio
    solid_mask = r_flat >= 0.45
    vm_vals = vm_phys[solid_mask] if np.any(solid_mask) else vm_phys
    return {
        "u": u,
        "compliance_Nmm": float(f_glob @ u),
        "max_disp_mm": float(np.max(np.abs(u))),
        "vm_p99_mpa": float(np.percentile(vm_vals, 99.0)) if vm_vals.size else 0.0,
        "k_mem_mb": _csc_nbytes_mb(k_ff),
    }


def build_parametric_studio_problem(
    geometry_preset: GeometryPreset = "cantilever_3d",
    *,
    nx: int = 16,
    ny: int = 6,
    nz: int = 6,
    load_angle_deg: float = 15.0,
    load_mag_N: float = 1000.0,
    support_pos_ratio: float = 0.0,
    support_type: SupportType = "fixed",
    E_mpa: float = 70_000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
) -> tuple[DesignProblem, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a non-singular parametric 3D ``DesignProblem``, exact ``f_glob``, ``fixed_dofs``, and metadata.

    Args:
        geometry_preset: One of ``"cantilever_3d"``, ``"ge_bracket_3d"``, ``"mbb_beam_3d"``.
        nx: Number of hexahedral elements along X.
        ny: Number of hexahedral elements along Y.
        nz: Number of hexahedral elements along Z.
        load_angle_deg: Load tilt angle in XZ plane in degrees (0 deg = pure ``-Z`` load).
        load_mag_N: Positive resultant force magnitude in Newtons.
        support_pos_ratio: Normalized support position ratio along X.
        support_type: ``"fixed"`` (all DOFs constrained) or ``"roller"`` (mixed-DOF non-uniform BC).
        E_mpa: Young's modulus in MPa.
        nu: Poisson's ratio.
        density_kg_m3: Mass density in kg/m^3.
    """
    if geometry_preset not in GEOMETRY_PRESETS:
        raise ValueError(f"Unsupported geometry_preset={geometry_preset!r}. Expected one of {list(GEOMETRY_PRESETS)}.")
    if support_type not in ("fixed", "roller"):
        raise ValueError(f"Unsupported support_type={support_type!r}. Expected 'fixed' or 'roller'.")
    if not np.isfinite(load_mag_N) or load_mag_N <= 0.0:
        raise ValueError(f"load_mag_N must be finite and > 0, got {load_mag_N!r}.")
    if not np.isfinite(load_angle_deg) or abs(load_angle_deg) > 85.0:
        raise ValueError(f"load_angle_deg must be in [-85, 85], got {load_angle_deg!r}.")

    spec = GEOMETRY_PRESETS[geometry_preset]
    lx, ly, lz = float(spec["Lx"]), float(spec["Ly"]), float(spec["Lz"])
    lo_r, hi_r = spec["support_range"]
    eff_ratio = float(np.clip(support_pos_ratio, lo_r, hi_r))

    mesh = StructuredHexMesh3D(
        nx=int(nx),
        ny=int(ny),
        nz=int(nz),
        Lx=lx,
        Ly=ly,
        Lz=lz,
        E0=float(E_mpa),
        nu=float(nu),
        rho_mat=float(density_kg_m3) * 1e-12,
    )
    coords = mesh.coords
    z_min = float(coords[:, 2].min())
    z_max = float(coords[:, 2].max())

    theta = math.radians(float(load_angle_deg))
    fx = float(load_mag_N) * math.sin(theta)
    fz = -float(load_mag_N) * math.cos(theta)
    force_vec = np.array([fx, 0.0, fz], dtype=np.float64)

    if geometry_preset == "cantilever_3d":
        ix_sup = int(np.clip(round(eff_ratio * mesh.nx), 0, max(0, mesh.nx - 2)))
        eff_ratio = float(ix_sup) / float(max(mesh.nx, 1))
        x_sup = float(mesh.xs[ix_sup])
        sup_nodes = np.flatnonzero(np.isclose(coords[:, 0], x_sup, atol=1e-6))
        if support_type == "fixed":
            fixed_dofs = np.sort(np.concatenate([3 * sup_nodes + c for c in range(3)]))
        else:
            # Non-uniform mixed-DOF roller plane: u_x=0 on plane, u_z=0 on bottom edge, u_y=0 at one anchor.
            z_edge = sup_nodes[np.isclose(coords[sup_nodes, 2], z_min, atol=1e-6)]
            fixed_dofs = np.unique(
                np.concatenate([3 * sup_nodes + 0, 3 * z_edge + 2, np.array([3 * int(z_edge[0]) + 1], dtype=np.int64)])
            )
        load_nodes = np.flatnonzero(np.isclose(coords[:, 0], mesh.xs[-1], atol=1e-6))
        arrow_origin = [float(mesh.xs[-1]), 0.0, 0.0]
    elif geometry_preset == "ge_bracket_3d":
        left_mask = np.isclose(coords[:, 2], z_min, atol=1e-6) & (coords[:, 0] <= eff_ratio * lx + 1e-6)
        right_mask = np.isclose(coords[:, 2], z_min, atol=1e-6) & (coords[:, 0] >= (1.0 - eff_ratio) * lx - 1e-6)
        left_nodes = np.flatnonzero(left_mask)
        right_nodes = np.flatnonzero(right_mask)
        if left_nodes.size < 2:
            left_nodes = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6) & np.isclose(coords[:, 0], 0.0, atol=1e-6))
        if right_nodes.size < 2:
            right_nodes = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6) & np.isclose(coords[:, 0], lx, atol=1e-6))
        sup_nodes = np.unique(np.concatenate([left_nodes, right_nodes]))
        if support_type == "fixed":
            fixed_dofs = np.sort(np.concatenate([3 * sup_nodes + c for c in range(3)]))
        else:
            # Left pad pinned (ux, uy, uz), right pad roller (uz only)
            fixed_dofs = np.unique(
                np.concatenate([3 * left_nodes + 0, 3 * left_nodes + 1, 3 * left_nodes + 2, 3 * right_nodes + 2])
            )
        load_mask = np.isclose(coords[:, 2], z_max, atol=1e-6) & (coords[:, 0] >= 0.40 * lx - 1e-6) & (coords[:, 0] <= 0.60 * lx + 1e-6)
        load_nodes = np.flatnonzero(load_mask)
        if load_nodes.size == 0:
            load_nodes = np.flatnonzero(np.isclose(coords[:, 2], z_max, atol=1e-6) & np.isclose(coords[:, 0], 0.5 * lx, atol=mesh.dx))
        arrow_origin = [float(np.mean(coords[load_nodes, 0])), 0.0, z_max]
    else:  # mbb_beam_3d
        half_w = max(0.55 * mesh.dx, 0.04 * lx)
        xl = eff_ratio * lx
        xr = (1.0 - eff_ratio) * lx
        left_nodes = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6) & (np.abs(coords[:, 0] - xl) <= half_w))
        right_nodes = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6) & (np.abs(coords[:, 0] - xr) <= half_w))
        if left_nodes.size < 2:
            bottom_all = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6))
            i_near = int(np.argmin(np.abs(coords[bottom_all, 0] - xl)))
            x_near = float(coords[bottom_all[i_near], 0])
            left_nodes = bottom_all[np.isclose(coords[bottom_all, 0], x_near, atol=1e-6)]
        if right_nodes.size < 2:
            bottom_all = np.flatnonzero(np.isclose(coords[:, 2], z_min, atol=1e-6))
            i_near = int(np.argmin(np.abs(coords[bottom_all, 0] - xr)))
            x_near = float(coords[bottom_all[i_near], 0])
            right_nodes = bottom_all[np.isclose(coords[bottom_all, 0], x_near, atol=1e-6)]
        sup_nodes = np.unique(np.concatenate([left_nodes, right_nodes]))
        if support_type == "fixed":
            fixed_dofs = np.sort(np.concatenate([3 * sup_nodes + c for c in range(3)]))
        else:
            fixed_dofs = np.unique(
                np.concatenate([3 * left_nodes + 0, 3 * left_nodes + 1, 3 * left_nodes + 2, 3 * right_nodes + 2])
            )
        load_mask = np.isclose(coords[:, 2], z_max, atol=1e-6) & (np.abs(coords[:, 0] - 0.5 * lx) <= max(0.55 * mesh.dx, 0.05 * lx))
        load_nodes = np.flatnonzero(load_mask)
        if load_nodes.size == 0:
            top_all = np.flatnonzero(np.isclose(coords[:, 2], z_max, atol=1e-6))
            i_near = int(np.argmin(np.abs(coords[top_all, 0] - 0.5 * lx)))
            x_near = float(coords[top_all[i_near], 0])
            load_nodes = top_all[np.isclose(coords[top_all, 0], x_near, atol=1e-6)]
        arrow_origin = [float(np.mean(coords[load_nodes, 0])), 0.0, z_max]

    if fixed_dofs.size < 6 or sup_nodes.size < 2 or load_nodes.size < 1:
        raise ValueError("Parametric BC produced insufficient constrained/loaded nodes.")

    if geometry_preset == "cantilever_3d":
        bc_elems = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
        bc_elems[ix_sup, :, :] = True
    else:
        bc_elems = mesh.elements_touching_nodes(sup_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)
    ld_elems = mesh.elements_touching_nodes(load_nodes).reshape(mesh.nx, mesh.ny, mesh.nz)
    non_design_mask = bc_elems | ld_elems
    phi_nd = float(np.mean(non_design_mask))
    min_feasible_vf = float(phi_nd + 1e-3 * (1.0 - phi_nd))

    prob = DesignProblem(
        mesh=mesh,
        non_design_mask=non_design_mask,
        fixed_nodes=sup_nodes,
        load_nodes=load_nodes,
        fixed_dofs=fixed_dofs,
        arrow_origin=arrow_origin,
    )
    prob.add_loadcase(ForceLoadCase(name="ParamLoad", force_N=(fx, 0.0, fz)))
    f_glob = _assemble_rbe_force_vector(mesh, load_nodes, force_vec)

    meta: dict[str, Any] = {
        "geometry_preset": geometry_preset,
        "geometry_name": str(spec["name"]),
        "nx": int(mesh.nx),
        "ny": int(mesh.ny),
        "nz": int(mesh.nz),
        "n_elems": int(mesh.n_elems),
        "n_dof": int(mesh.n_dof),
        "load_angle_deg": round(float(load_angle_deg), 2),
        "load_mag_N": round(float(load_mag_N), 2),
        "force_vec_N": [round(fx, 2), 0.0, round(fz, 2)],
        "support_pos_ratio": round(float(support_pos_ratio), 3),
        "effective_support_ratio": round(eff_ratio, 3),
        "support_type": support_type,
        "n_fixed_nodes": int(sup_nodes.size),
        "n_fixed_dofs": int(fixed_dofs.size),
        "n_load_nodes": int(load_nodes.size),
        "min_feasible_vol_frac": round(min_feasible_vf, 3),
        "arrow_origin": arrow_origin,
    }
    return prob, f_glob, fixed_dofs, meta


def build_track_compare_preview(
    geometry_preset: GeometryPreset = "cantilever_3d",
    *,
    nx: int = 16,
    ny: int = 6,
    nz: int = 6,
    load_angle_deg: float = 15.0,
    load_mag_N: float = 1000.0,
    support_pos_ratio: float = 0.0,
    support_type: SupportType = "fixed",
) -> dict[str, Any]:
    """Generate lightweight 3D preview showing rotated load arrow and moved SPC support cones."""
    prob, _, _, meta = build_parametric_studio_problem(
        geometry_preset,
        nx=nx,
        ny=ny,
        nz=nz,
        load_angle_deg=load_angle_deg,
        load_mag_N=load_mag_N,
        support_pos_ratio=support_pos_ratio,
        support_type=support_type,
    )
    mesh = prob.mesh
    e_zeros = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
    force_vec = np.asarray(meta["force_vec_N"], dtype=np.float64)
    model_info = {
        "id": f"CMP_{geometry_preset}",
        "name": meta["geometry_name"],
        "nx": mesh.nx,
        "ny": mesh.ny,
        "nz": mesh.nz,
    }
    payload = _build_fe_viewer_payload(
        mesh,
        e_zeros,
        prob.non_design_mask,
        np.asarray(prob.fixed_nodes, dtype=np.int64),
        np.asarray(prob.load_nodes, dtype=np.int64),
        meta["arrow_origin"],
        force_vec,
        model_info,
        {"mass_g": round(float(mesh.n_elems * mesh.elem_vol * (mesh.rho_mat * 1e6)), 1)},
    )
    payload["is_preview"] = True
    payload["meta"] = meta
    return payload


def run_studio_track_comparison(
    geometry_preset: GeometryPreset = "cantilever_3d",
    task_type: TaskType = "topology_opt",
    *,
    nx: int = 16,
    ny: int = 6,
    nz: int = 6,
    load_angle_deg: float = 15.0,
    load_mag_N: float = 1000.0,
    support_pos_ratio: float = 0.0,
    support_type: SupportType = "fixed",
    vol_frac: float = 0.35,
    n_iter: int = 14,
    tracks: list[str] | None = None,
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
) -> dict[str, Any]:
    """Run real Track-vs-FEM comparison for either linear static FE analysis or 3D topology optimization.

    Always prepends ``"track_fem"`` as the ground-truth baseline so speedup, compliance error,
    and topology IoU / displacement L2 error are strictly apples-to-apples.
    """
    if task_type not in ("fe_analysis", "topology_opt"):
        raise ValueError(f"Unsupported task_type={task_type!r}. Expected 'fe_analysis' or 'topology_opt'.")
    if preconditioner not in ("auto", "block_jacobi", "gmg"):
        raise ValueError(
            f"Unsupported preconditioner={preconditioner!r}. Expected 'auto', 'block_jacobi', or 'gmg'."
        )
    allowed = FE_TRACK_KEYS if task_type == "fe_analysis" else TO_TRACK_KEYS
    if tracks is None or len(tracks) == 0:
        req_tracks = list(
            ("track_fem", "track_a_td_balanced", "track_a_pcg", "track_a_pcg_itd")
            if task_type == "fe_analysis"
            else ("track_fem", "track_a_td_balanced", "track_a_pc_rb", "track_a_pc_rb_itd")
        )
    else:
        req_tracks = [TRACK_KEY_ALIASES.get(str(tk), str(tk)) for tk in tracks]
    invalid = [tk for tk in req_tracks if tk not in allowed]
    if invalid:
        raise ValueError(
            f"Unsupported track(s) {invalid} for task_type={task_type!r}. Allowed: {list(allowed)}."
        )
    ordered_tracks: list[str] = ["track_fem"]
    for tk in req_tracks:
        if tk not in ordered_tracks:
            ordered_tracks.append(tk)

    prob0, f_glob, fixed_dofs, meta = build_parametric_studio_problem(
        geometry_preset,
        nx=nx,
        ny=ny,
        nz=nz,
        load_angle_deg=load_angle_deg,
        load_mag_N=load_mag_N,
        support_pos_ratio=support_pos_ratio,
        support_type=support_type,
    )
    mesh = prob0.mesh
    force_vec = np.asarray(meta["force_vec_N"], dtype=np.float64)
    edofs = _edofs_for_mesh(mesh)
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    results: list[dict[str, Any]] = []
    t_total0 = time.perf_counter()
    active_direct_backend = "pypardiso" if is_pardiso_available() else "scipy_splu"
    fe_plan = resolve_smart_solver_plan(
        solver_mode="hidenn_pcg",
        preconditioner=preconditioner,
        nx=mesh.nx,
        ny=mesh.ny,
        nz=mesh.nz,
        dx=mesh.dx,
        dy=mesh.dy,
        dz=mesh.dz,
        n_dof=mesh.n_dof,
        n_loadcases=1,
        is_cuda=False,
        pardiso_available=(active_direct_backend == "pypardiso"),
    )
    fe_prec_eff: Literal["block_jacobi", "gmg"] = (
        "gmg" if fe_plan.effective_preconditioner == "gmg" else "block_jacobi"
    )

    if task_type == "fe_analysis":
        rho_one = np.ones((mesh.nx, mesh.ny, mesh.nz), dtype=np.float64)
        e_3d = np.full((mesh.nx, mesh.ny, mesh.nz), mesh.E0, dtype=np.float64)
        td = CHiDeNNTDSolver3D(
            nx=mesh.nx,
            ny=mesh.ny,
            nz=mesh.nz,
            Lx=mesh.Lx,
            Ly=mesh.Ly,
            Lz=mesh.Lz,
            E0=mesh.E0,
            nu=mesh.nu,
            use_chidenn=False,
        )
        t_fem = 1.0
        c_fem = 1.0
        u_fem = np.zeros(mesh.n_dof, dtype=np.float64)

        for tk in ordered_tracks:
            pcg_iters = 0
            pgd_modes = 0
            k_mem_mb = 0.0
            eff_prec_row = "none"
            if tk == "track_fem":
                t0 = time.perf_counter()
                k_mat = mesh.assemble_K(rho_one, penal=3.0)
                k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
                u_sol = np.zeros(mesh.n_dof, dtype=np.float64)
                with factorize_sparse(k_ff, matrix_type="spd") as lu_ff:
                    u_sol[free_dofs] = lu_ff.solve(f_glob[free_dofs])
                elapsed = float(time.perf_counter() - t0)
                t_fem = elapsed
                u_fem = u_sol
                c_fem = float(f_glob @ u_fem)
                k_mem_mb = _csc_nbytes_mb(k_ff)
            elif tk in ("track_a_td_base", "track_a_td_balanced", "track_a_td_refined"):
                preset_map = {
                    "track_a_td_base": "base",
                    "track_a_td_balanced": "balanced",
                    "track_a_td_refined": "refined",
                }
                pcfg = resolve_pgd_preset(preset_map[tk])
                t0 = time.perf_counter()
                op_td = td.build_separated_operator(e_3d, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
                pgd_sol = td.solve_pure_pgd_als(
                    op_td,
                    f_glob,
                    max_modes=int(pcfg["max_modes"]),
                    n_als=4,
                    pgd_tol=float(pcfg["pgd_tol"]),
                    fixed_dofs=fixed_dofs,
                    inn_enhanced=bool(pcfg["inn_enhanced"]),
                    adaptive_mode_cap=bool(pcfg["adaptive_mode_cap"]),
                    backfit_passes=int(pcfg["backfit_passes"]),
                    backfit_top_k=int(pcfg["backfit_top_k"]),
                )
                u_sol = pgd_sol.reconstruct_u_glob()
                elapsed = float(time.perf_counter() - t0)
                pgd_modes = int(pgd_sol.n_modes)
            elif tk in ("track_a_td_bal_itd", "track_a_td_high_itd"):
                is_high = tk == "track_a_td_high_itd"
                t0 = time.perf_counter()
                blending = build_itd_blending_from_fixed_dofs(
                    fixed_dofs,
                    mesh.nnx,
                    mesh.nny,
                    mesh.nnz,
                    mesh.coords,
                    delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                    profile="tanh",
                )
                itd_pgd_sol = solve_itd_pure_pgd_als(
                    td,
                    e_3d,
                    f_glob,
                    blending,
                    max_modes=48 if is_high else 16,
                    n_als=3,
                    pgd_tol=1e-4 if is_high else 2e-3,
                    backfit_passes=1,
                    backfit_top_k=4 if is_high else 3,
                    inn_enhanced=True,
                )
                u_sol = itd_pgd_sol.reconstruct_u_glob()
                elapsed = float(time.perf_counter() - t0)
                pgd_modes = int(itd_pgd_sol.n_modes)
            elif tk == "track_a_pcg":
                eff_prec_row = fe_prec_eff
                t0 = time.perf_counter()
                hyb_sol = td.solve_hybrid_pgd_pcg(
                    e_3d,
                    f_glob,
                    fixed_dofs=fixed_dofs,
                    pgd_modes=0,
                    pgd_als=0,
                    pcg_tol=1e-7,
                    max_pcg_iter=1000,
                    preconditioner=fe_prec_eff,
                )
                u_sol = hyb_sol.reconstruct_u_glob()
                elapsed = float(time.perf_counter() - t0)
                pcg_iters = int(hyb_sol.pcg_iters)
                pgd_modes = int(hyb_sol.n_modes)
            else:  # track_a_pcg_itd
                eff_prec_row = fe_prec_eff
                t0 = time.perf_counter()
                blending = build_itd_blending_from_fixed_dofs(
                    fixed_dofs,
                    mesh.nnx,
                    mesh.nny,
                    mesh.nnz,
                    mesh.coords,
                    delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                    profile="tanh",
                )
                itd_sol = solve_itd_blended_pcg(
                    td,
                    e_3d,
                    f_glob,
                    blending,
                    pcg_tol=1e-7,
                    max_pcg_iter=1000,
                    preconditioner=fe_prec_eff,
                )
                u_sol = itd_sol.reconstruct_u_glob()
                elapsed = float(time.perf_counter() - t0)
                pcg_iters = int(itd_sol.pcg_iters)

            c_val = float(f_glob @ u_sol)
            dc_signed = 0.0 if tk == "track_fem" else (c_val - c_fem) / max(abs(c_fem), 1e-30) * 100.0
            u_rel_l2 = 0.0 if tk == "track_fem" else float(
                np.linalg.norm(u_sol - u_fem) / max(float(np.linalg.norm(u_fem)), 1e-30) * 100.0
            )
            max_disp = float(np.max(np.abs(u_sol)))
            vm_solid, _, _ = compute_element_von_mises_3d(mesh, u_sol, edofs)
            vm_p99 = float(np.percentile(vm_solid, 99.0))
            leak = float(np.max(np.abs(u_sol[fixed_dofs])))
            ue = u_sol[edofs]
            e_elem = (mesh.E0 * np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)).reshape(mesh.nx, mesh.ny, mesh.nz)
            speedup = 1.0 if tk == "track_fem" else float(t_fem / max(elapsed, 1e-9))
            mass_g = float(mesh.n_elems * mesh.elem_vol * (mesh.rho_mat * 1e6))
            metrics = {
                "mass_g": round(mass_g, 1),
                "f1_hz": 0.0,
                "max_disp_mm": round(max_disp, 5),
                "compliance_Nmm": round(c_val, 4),
                "vm_p99_mpa": round(vm_p99, 4),
            }
            vp = _build_fe_viewer_payload(
                mesh,
                e_elem,
                prob0.non_design_mask,
                np.asarray(prob0.fixed_nodes, dtype=np.int64),
                np.asarray(prob0.load_nodes, dtype=np.int64),
                meta["arrow_origin"],
                force_vec,
                {"id": f"CMP_{tk}", "name": f"{TRACK_LABELS[tk]} (FE)", "nx": mesh.nx, "ny": mesh.ny, "nz": mesh.nz},
                metrics,
            )
            vp["solver_info"] = {
                "effective_solver": TRACK_LABELS[tk],
                "effective_preconditioner": eff_prec_row,
                "direct_backend": active_direct_backend,
                "optimizer": "linear_fe",
                "elapsed_s": round(elapsed, 4),
            }
            results.append({
                "track_key": tk,
                "track_name": TRACK_LABELS[tk],
                "effective_preconditioner": eff_prec_row,
                "direct_backend": active_direct_backend,
                "elapsed_s": round(elapsed, 5),
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "speedup_vs_fem": round(speedup, 2),
                "compliance_Nmm": round(c_val, 4),
                "dc_signed_pct": round(dc_signed, 3),
                "u_rel_l2_pct": round(u_rel_l2, 4),
                "accuracy_pct": round(max(0.0, 100.0 - u_rel_l2), 2),
                "iou_vs_fem_pct": None,
                "max_disp_mm": round(max_disp, 5),
                "vm_p99_mpa": round(vm_p99, 4),
                "bc_leakage": leak,
                "k_mem_mb": round(k_mem_mb, 3),
                "pcg_iters": pcg_iters,
                "pgd_modes": pgd_modes,
                "grayness_mnd_pct": 0.0,
                "connected_26": True,
                "viewer_payload": vp,
            })
    else:
        rho_fem: np.ndarray | None = None
        c_fem = 1.0
        t_fem = 1.0
        k_fem_mb = 0.0
        if float(vol_frac) < float(meta["min_feasible_vol_frac"]) - 1e-6:
            raise ValueError(
                f"목표 체적비 vol_frac={vol_frac:.2f}가 비설계 영역 비율({meta['min_feasible_vol_frac']:.2f})보다 작습니다. "
                f"vol_frac >= {meta['min_feasible_vol_frac']:.2f} 또는 더 큰 nx를 사용하세요."
            )

        for tk in ordered_tracks:
            p_run, _, _, _ = build_parametric_studio_problem(
                geometry_preset,
                nx=nx,
                ny=ny,
                nz=nz,
                load_angle_deg=load_angle_deg,
                load_mag_N=load_mag_N,
                support_pos_ratio=support_pos_ratio,
                support_type=support_type,
            )
            solve_kw: dict[str, Any] = {
                "vol_frac": float(vol_frac),
                "n_iter": int(n_iter),
                "optimizer": "oc",
                "beta_max": 8.0,
            }
            if tk == "track_fem":
                solve_kw.update({"solver_mode": "fem_3d"})
            elif tk == "track_a_td_base":
                solve_kw.update({"solver_mode": "hidenn_td", "pgd_preset": "base"})
            elif tk == "track_a_td_balanced":
                solve_kw.update({"solver_mode": "hidenn_td", "pgd_preset": "balanced"})
            elif tk == "track_a_td_refined":
                solve_kw.update({"solver_mode": "hidenn_td", "pgd_preset": "refined"})
            elif tk == "track_a_td_bal_itd":
                solve_kw.update({"solver_mode": "hidenn_td", "pgd_preset": "balanced", "use_itd_bc": True, "fast_iter": False})
            elif tk == "track_a_td_high_itd":
                solve_kw.update({
                    "solver_mode": "hidenn_td",
                    "pgd_preset": None,
                    "pgd_n_modes": 48,
                    "pgd_n_als": 3,
                    "pgd_tol": 1e-4,
                    "pgd_refined": True,
                    "use_itd_bc": True,
                    "fast_iter": False,
                })
            elif tk == "track_a_pcg":
                solve_kw.update({"solver_mode": "hidenn_pcg", "preconditioner": preconditioner, "use_pc_rb": False, "use_itd_bc": False})
            elif tk == "track_a_pc_rb":
                solve_kw.update({"solver_mode": "hidenn_pcg", "preconditioner": preconditioner, "use_pc_rb": True, "use_itd_bc": False})
            else:  # track_a_pc_rb_itd
                solve_kw.update({"solver_mode": "hidenn_pcg", "preconditioner": preconditioner, "use_pc_rb": True, "use_itd_bc": True})

            t0 = time.perf_counter()
            res_obj = p_run.solve(**solve_kw)
            elapsed = float(time.perf_counter() - t0)
            rho = np.asarray(res_obj.rho_3d, dtype=np.float64)

            fem_eval = _evaluate_fem_metrics_for_rho(p_run.mesh, rho, f_glob, fixed_dofs, penal=3.0)
            if tk == "track_fem":
                rho_fem = rho
                c_fem = fem_eval["compliance_Nmm"]
                t_fem = elapsed
                k_fem_mb = fem_eval["k_mem_mb"]

            assert rho_fem is not None
            iou_pct = 100.0 if tk == "track_fem" else float(compute_topology_iou(rho, rho_fem, threshold=0.45)) * 100.0
            dc_signed = 0.0 if tk == "track_fem" else (fem_eval["compliance_Nmm"] - c_fem) / max(abs(c_fem), 1e-30) * 100.0
            speedup = 1.0 if tk == "track_fem" else float(t_fem / max(elapsed, 1e-9))
            mnd_pct = float(compute_grayness_mnd(rho, (~p_run.void_mask) & (~p_run.non_design_mask)))
            conn_rep = check_and_clean_connectivity(rho, solid_threshold=0.45)
            leak: float | None = (
                0.0
                if tk == "track_fem"
                else (
                    float(res_obj.metadata.get("itd_bc_leakage", 0.0))
                    if tk in ("track_a_pc_rb_itd", "track_a_td_bal_itd", "track_a_td_high_itd")
                    else None
                )
            )
            pcg_it = int(res_obj.metadata.get("total_pcg_iters", 0))
            pgd_m = int(res_obj.metadata.get("pgd_modes") or 0)
            k_mem_mb = k_fem_mb if tk == "track_fem" else 0.0

            vp = res_obj.to_web_payload(
                {"id": f"CMP_{tk}", "name": f"{TRACK_LABELS[tk]} (TO)", "nx": mesh.nx, "ny": mesh.ny, "nz": mesh.nz},
                analysis_type="static",
            )
            vp["fixed_points"] = [
                [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)]
                for p in p_run.mesh.coords[p_run.fixed_nodes]
            ]
            vp["solver_info"] = {
                "effective_solver": TRACK_LABELS[tk],
                "effective_preconditioner": res_obj.metadata.get("effective_preconditioner", "none"),
                "direct_backend": res_obj.metadata.get("direct_backend", active_direct_backend),
                "optimizer": "oc",
                "elapsed_s": round(elapsed, 3),
                "use_itd_bc": bool(res_obj.metadata.get("use_itd_bc", False)),
                "use_pc_rb": bool(res_obj.metadata.get("use_pc_rb", res_obj.metadata.get("use_rb_recycle", False))),
                "use_rb_recycle": bool(res_obj.metadata.get("use_rb_recycle", False)),
                "total_pcg_iters": pcg_it,
                "itd_bc_leakage": leak,
            }
            results.append({
                "track_key": tk,
                "track_name": TRACK_LABELS[tk],
                "effective_preconditioner": res_obj.metadata.get("effective_preconditioner", "none"),
                "direct_backend": res_obj.metadata.get("direct_backend", active_direct_backend),
                "elapsed_s": round(elapsed, 4),
                "elapsed_ms": round(elapsed * 1000.0, 1),
                "speedup_vs_fem": round(speedup, 2),
                "compliance_Nmm": round(fem_eval["compliance_Nmm"], 4),
                "dc_signed_pct": round(dc_signed, 2),
                "u_rel_l2_pct": None,
                "accuracy_pct": round(iou_pct, 2),
                "iou_vs_fem_pct": round(iou_pct, 2),
                "max_disp_mm": round(fem_eval["max_disp_mm"], 5),
                "vm_p99_mpa": round(fem_eval["vm_p99_mpa"], 4),
                "bc_leakage": leak,
                "k_mem_mb": round(k_mem_mb, 3),
                "pcg_iters": pcg_it,
                "pgd_modes": pgd_m,
                "grayness_mnd_pct": round(mnd_pct, 1),
                "connected_26": bool(conn_rep.n_components_26 == 1),
                "viewer_payload": vp,
            })

    return {
        "task_type": task_type,
        "direct_backend": active_direct_backend,
        "preconditioner": preconditioner,
        "meta": meta,
        "vol_frac": float(vol_frac),
        "n_iter": int(n_iter),
        "total_elapsed_s": round(float(time.perf_counter() - t_total0), 2),
        "results": results,
    }
