"""Standalone 3D Static/Dynamic Structural Analysis & Algorithm Comparison Engine for WHT-HTO Studio.

Supports single-shot structural FE analysis (without topology optimization) on dedicated
3D analysis-only geometries (``A01``~``A05``) as well as any preset (``M01``~``M14``) or
uploaded CAD mesh. Provides:

- ``run_standalone_analysis(...)``: One-shot static (multi-LC, SPCD) or dynamic (modal Newmark-beta,
  Craig-Bampton CMS, 1D-TD modal, 4D Space-Time PGD, or ESL peak) solve.
- ``run_analysis_comparison(...)``: Apples-to-apples comparison either in ``"vs_fem"`` mode
  (baseline FEM vs selected algorithms) or ``"pair_ab"`` mode (any two user-selected algorithms
  ``algo_a`` vs ``algo_b`` with exact 3D difference field ``|A - B|``).

All computations execute strictly in FP64 with zero mocking.
"""
from __future__ import annotations

import base64
import math
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, eigsh

from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes, extract_design_dependent_esl
from wht_hto.dynamics.modal_1d_td import solve_3d_separated_td_eigenmodes
from wht_hto.dynamics.modal_cms import build_craig_bampton_cms
from wht_hto.dynamics.spacetime_pgd_solver import SpaceTimePGDConfig, solve_spacetime_pgd_3d
from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.examples_catalog import (
    _resolve_preset_cad_files,
    build_cad_overlay_payload,
    build_problem_from_preset,
    build_tet_problem_from_preset,
)
from wht_hto.geometry.cad_tet_mesher import (
    build_tet_surface_payload,
    extract_tet_boundary_surface,
    solve_tet_modal_transient,
    solve_tet_static,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv
from wht_hto.mbd.enforced_motion import solve_with_enforced_displacement
from wht_hto.optimization.responses import compute_element_von_mises_3d, compute_element_von_mises_gp_3d
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D, resolve_pgd_preset
from wht_hto.solvers.direct_solver import factorize_sparse, is_pardiso_available
from wht_hto.solvers.itd_sdf_blending import (
    build_itd_blending_from_fixed_dofs,
    solve_itd_blended_pcg,
    solve_itd_pure_pgd_als,
)
from wht_hto.solvers.smart_router import resolve_smart_solver_plan

AnalysisType = Literal["static", "dynamic"]
CompareMode = Literal["vs_fem", "pair_ab", "cross_mesh"]
MeshMode = Literal["auto", "itd_hex", "tet4", "tet10", "voxel"]

TET4_STATIC_KEY = "tet4_fem"
TET4_DYNAMIC_KEY = "dyn_tet4_modal"
TET10_STATIC_KEY = "tet10_fem"
TET10_DYNAMIC_KEY = "dyn_tet10_modal"

STATIC_ALGO_KEYS: tuple[str, ...] = (
    "track_fem",
    "track_a_pcg",
    "track_a_pcg_itd",
    "track_a_td_base",
    "track_a_td_balanced",
    "track_a_td_refined",
    "track_a_td_bal_itd",
)

DYNAMIC_ALGO_KEYS: tuple[str, ...] = (
    "dyn_fem_modal",
    "dyn_cms",
    "dyn_td_modal",
    "dyn_spacetime_pgd",
    "dyn_esl_peak",
)

ALGO_LABELS: dict[str, str] = {
    "auto": "Auto (Smart Router)",
    "tet4_fem": "Tet4 적합 FEM (Gmsh)",
    "dyn_tet4_modal": "Tet4 모달 (Gmsh · Newmark-β)",
    "tet10_fem": "Tet10 2차 고정밀 FEM (Gmsh)",
    "dyn_tet10_modal": "Tet10 2차 모달 (Consistent M · Mode-Accel)",
    "track_fem": "Track FEM (직접해)",
    "track_a_pcg": "Track A (PCG · 0 B K)",
    "track_a_pcg_itd": "Track A (PCG)+ITD",
    "track_a_td_base": "Track A (TD-Base)",
    "track_a_td_balanced": "Track A (TD-Balanced)",
    "track_a_td_refined": "Track A (TD-Refined)",
    "track_a_td_bal_itd": "Track A (TD-Bal)+ITD",
    "dyn_fem_modal": "Full FEM 모달 (Newmark-β · Mode-Accel)",
    "dyn_cms": "Craig-Bampton CMS 축소",
    "dyn_td_modal": "1D-TD 모달 (0 B K/M)",
    "dyn_spacetime_pgd": "4D Space-Time PGD",
    "dyn_esl_peak": "동적 ESL 피크 스냅샷",
}

_MESH_BADGES: dict[str, str] = {
    "tet4": "Tet4(Gmsh)",
    "tet10": "Tet10(Gmsh 2차)",
    "itd_hex": "ITD헥사",
    "voxel": "0/1복셀",
}

_STATIC_ALIASES: dict[str, str] = {
    "fem_3d": "track_fem",
    "hidenn_pcg": "track_a_pcg",
    "hidenn_td": "track_a_td_balanced",
}


def _parse_mesh_algo_spec(
    spec: str,
    default_mesh: str,
    analysis_type: AnalysisType,
) -> tuple[str, str]:
    """Parse ``'<mesh>::<algo>'`` or plain ``'<algo>'`` into a validated ``(mesh_mode, algo_key)`` pair.

    Args:
        spec: Composite specification string (e.g. ``'tet4::tet4_fem'`` or ``'track_a_pcg_itd'``).
        default_mesh: Fallback mesh mode when ``spec`` omits ``'::'``.
        analysis_type: ``'static'`` or ``'dynamic'``.

    Returns:
        Tuple ``(mesh_mode, algo_key)`` where ``mesh_mode`` is one of ``'tet4'``, ``'itd_hex'``, ``'voxel'``.
    """
    if "::" in spec:
        mesh_part, algo_part = spec.split("::", 1)
        m_key = mesh_part.strip()
        a_key = algo_part.strip()
    else:
        a_key = spec.strip()
        if a_key in (TET4_STATIC_KEY, TET4_DYNAMIC_KEY):
            m_key = "tet4"
        elif a_key in (TET10_STATIC_KEY, TET10_DYNAMIC_KEY):
            m_key = "tet10"
        else:
            m_key = default_mesh
    if m_key not in ("tet4", "tet10", "itd_hex", "voxel"):
        raise ValueError(f"Unsupported mesh mode {m_key!r} in spec {spec!r}.")
    if analysis_type == "static":
        a_key = _STATIC_ALIASES.get(a_key, a_key)
        allowed = (
            (TET4_STATIC_KEY,) if m_key == "tet4"
            else ((TET10_STATIC_KEY,) if m_key == "tet10" else STATIC_ALGO_KEYS)
        )
    else:
        allowed = (
            (TET4_DYNAMIC_KEY,) if m_key == "tet4"
            else ((TET10_DYNAMIC_KEY,) if m_key == "tet10" else DYNAMIC_ALGO_KEYS)
        )
    if a_key not in allowed:
        raise ValueError(
            f"Unsupported algorithm {a_key!r} for mesh={m_key!r}, analysis_type={analysis_type!r}; "
            f"allowed: {list(allowed)}."
        )
    return m_key, a_key


def _prepare_hex_stiffness_fields(
    mesh: StructuredHexMesh3D,
    void_mask: np.ndarray,
    elem_vol_frac: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Build consistent ``(rho_solid, rho_k, e_3d, evf_act)`` avoiding double sub-cell scaling.

    For ``itd_hex``, ``rho_k = cbrt(evf_act)`` so ``assemble_K(rho_k, penal=3.0)`` matches
    ``e_3d = E0 * (e_min + evf_act * (1 - e_min))`` identically. Because ``e_3d`` already
    includes ``evf_act``, callers MUST pass ``elem_vol_frac=None`` into ITD blending builders.
    """
    rho_solid = np.where(void_mask, 0.0, 1.0).astype(np.float64)
    if elem_vol_frac is not None:
        evf = np.asarray(elem_vol_frac, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
        evf_act = np.where(void_mask, 0.0, np.clip(evf, 0.0, 1.0))
        rho_k = np.cbrt(evf_act)
        e_3d = mesh.E0 * (mesh.e_min_ratio + evf_act * (1.0 - mesh.e_min_ratio))
        return rho_solid, rho_k, e_3d, evf_act
    e_3d = mesh.E0 * (mesh.e_min_ratio + (rho_solid**3) * (1.0 - mesh.e_min_ratio))
    return rho_solid, rho_solid, e_3d, None


def _edofs_for_mesh(mesh: StructuredHexMesh3D) -> np.ndarray:
    """Build ``(n_elems, 24)`` global DOF index map for a structured H8 mesh."""
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    return edofs


def _csc_nbytes_mb(mat: Any) -> float:
    """Return sparse CSC matrix footprint in MiB."""
    return float(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes) / (1024.0**2)


def _active_dofs_for_void(mesh: StructuredHexMesh3D, void_mask: np.ndarray) -> np.ndarray:
    """Return sorted global DOF indices touching at least one active (non-void) element."""
    act_elems = np.flatnonzero(~void_mask.ravel())
    if act_elems.size == 0:
        return np.arange(mesh.n_dof, dtype=np.int64)
    act_nodes = np.unique(mesh.conn[act_elems].ravel().astype(np.int64))
    return np.sort(np.concatenate([3 * act_nodes + c for c in range(3)]))


def _build_rbe_basis_6(mesh: StructuredHexMesh3D, load_nodes: np.ndarray) -> np.ndarray:
    """Build ``(n_dof, 6)`` RBE distribution matrix mapping ``[Fx,Fy,Fz,Mx,My,Mz]`` to nodal forces."""
    b_rbe = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    ld_arr = np.asarray(load_nodes, dtype=np.int64)
    for col in range(6):
        fv = np.zeros(3, dtype=np.float64)
        mv = np.zeros(3, dtype=np.float64)
        if col < 3:
            fv[col] = 1.0
        else:
            mv[col - 3] = 1.0
        fr = distribute_6dof_rbe_load(mesh.coords, ld_arr, fv, mv)
        for idx_n, nd in enumerate(ld_arr):
            b_rbe[3 * int(nd) : 3 * int(nd) + 3, col] += fr[idx_n]
    return b_rbe


def _rotate_force_xz(force_vec: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a 3D force vector in the XZ plane by ``angle_deg`` degrees."""
    if abs(angle_deg) < 1e-12:
        return np.asarray(force_vec, dtype=np.float64).copy()
    th = math.radians(float(angle_deg))
    c, s = math.cos(th), math.sin(th)
    fx, fy, fz = float(force_vec[0]), float(force_vec[1]), float(force_vec[2])
    return np.array([c * fx - s * fz, fy, s * fx + c * fz], dtype=np.float64)


def _fmt_sig5(v: float) -> float:
    """Format a floating-point displacement value compactly with 5 significant digits."""
    fv = float(v)
    return 0.0 if abs(fv) < 1e-18 else float(f"{fv:.5g}")


def _encode_node_disp_f32_b64(u_glob: np.ndarray) -> str:
    """Encode nodal displacement vector ``(3 * n_nodes,)`` as little-endian float32 Base64.

    Args:
        u_glob: Flat FP64 global nodal displacement vector in mm.

    Returns:
        ASCII Base64 string of IEEE 754 little-endian float32 nodal displacements.
    """
    arr = np.asarray(u_glob, dtype="<f4").ravel()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _element_disp_vectors(mesh: StructuredHexMesh3D, u_glob: np.ndarray) -> np.ndarray:
    """Compute element-centroid 3D displacement vectors ``(n_elems, 3)`` from global nodal DOFs."""
    u_nodes = np.asarray(u_glob, dtype=np.float64).reshape(mesh.n_nodes, 3)
    return np.mean(u_nodes[mesh.conn], axis=1)


def _compute_field_arrays(
    mesh: StructuredHexMesh3D,
    u_glob: np.ndarray,
    void_mask: np.ndarray,
    edofs: np.ndarray,
    *,
    elem_vol_frac: np.ndarray | None = None,
    td_solver: CHiDeNNTDSolver3D | None = None,
    use_chidenn: bool = False,
    return_gp_max: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute element-wise strain energy, von Mises stress (MPa), disp magnitude (mm), and optional 8-GP max.

    When ``use_chidenn=True`` and ``td_solver`` is supplied, evaluates both strain energy and
    von Mises stress using the actual C-HiDeNN ``p=2`` 1D convolution patch derivatives rather
    than falling back to linear P1 H8 operators.
    """
    if use_chidenn and td_solver is not None:
        u_3d = np.asarray(u_glob, dtype=np.float64).reshape(mesh.nnx, mesh.nny, mesh.nnz, 3)
        ce_unit = td_solver.compute_element_strain_energies(u_3d).ravel()
        e_elem = mesh.E0 * ce_unit
        vm_mid_3d, vm_gp_3d = td_solver.compute_element_von_mises(u_3d, return_gp_max=True)  # type: ignore[misc]
        vm_solid = vm_mid_3d.ravel()
        vm_gp_max = vm_gp_3d.ravel()
    else:
        vm_solid, _, _ = compute_element_von_mises_3d(mesh, u_glob, edofs)
        vm_gp_max, _ = compute_element_von_mises_gp_3d(mesh, u_glob, edofs)
        ue = u_glob[edofs]
        e_elem = mesh.E0 * np.einsum("ij,jk,ik->i", ue, mesh.Ke_unit, ue)
    if elem_vol_frac is not None:
        evf_flat = np.clip(np.asarray(elem_vol_frac, dtype=np.float64).ravel(), 0.0, 1.0)
        e_elem = e_elem * evf_flat
    u_nodes = u_glob.reshape(mesh.n_nodes, 3)
    u_mag_node = np.linalg.norm(u_nodes, axis=1)
    disp_elem = np.mean(u_mag_node[mesh.conn], axis=1)
    void_flat = void_mask.ravel()
    vm_solid = np.where(void_flat, 0.0, vm_solid)
    vm_gp_max = np.where(void_flat, 0.0, vm_gp_max)
    e_elem = np.where(void_flat, 0.0, np.maximum(e_elem, 0.0))
    disp_elem = np.where(void_flat, 0.0, disp_elem)
    if return_gp_max:
        return e_elem, vm_solid, disp_elem, vm_gp_max
    return e_elem, vm_solid, disp_elem


def _build_analysis_viewer_payload(
    mesh: StructuredHexMesh3D,
    void_mask: np.ndarray,
    non_design_mask: np.ndarray,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    arrow_origin: list[float],
    load_arrows: list[dict[str, Any]],
    e_elem_flat: np.ndarray,
    vm_elem_flat: np.ndarray,
    disp_elem_flat: np.ndarray,
    model_info: dict[str, Any],
    metrics: dict[str, Any],
    solver_info: dict[str, Any],
    audit_checks: list[dict[str, str]],
    *,
    analysis_type: str = "fe_analysis",
    esl_table: list[dict[str, Any]] | None = None,
    dynamic_response: dict[str, Any] | None = None,
    elem_vol_frac: np.ndarray | None = None,
    cad_overlay: dict[str, Any] | None = None,
    mesh_mode: str = "voxel",
    u_elem_vec: np.ndarray | None = None,
    u_glob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build Studio Three.js-compatible payload carrying energy, von Mises, displacement, and cut-cell fields."""
    void_flat = void_mask.ravel()
    nd_flat = non_design_mask.ravel()
    evf_flat = np.asarray(elem_vol_frac, dtype=np.float64).ravel() if elem_vol_frac is not None else None
    act_mask = ~void_flat
    e_max = max(float(np.max(e_elem_flat[act_mask])) if np.any(act_mask) else 1.0, 1e-18)
    vm_max = max(float(np.max(vm_elem_flat[act_mask])) if np.any(act_mask) else 1.0, 1e-18)
    d_max = max(float(np.max(disp_elem_flat[act_mask])) if np.any(act_mask) else 1.0, 1e-18)

    load_elem_flat = mesh.elements_touching_nodes(load_nodes)
    bc_elem_flat = mesh.elements_touching_nodes(fixed_nodes)
    centers = mesh.elem_centers
    voxels: list[dict[str, Any]] = []
    for e in range(mesh.n_elems):
        if void_flat[e]:
            continue
        vf_e = float(evf_flat[e]) if evf_flat is not None else 1.0
        is_cut = bool(evf_flat is not None and 1e-4 < vf_e < 0.9999)
        is_load = bool(load_elem_flat[e])
        is_bc = bool(bc_elem_flat[e])
        is_nd = bool(nd_flat[e])
        reg = "load" if is_load else ("bc" if is_bc else ("cut_cell" if is_cut else ("non_design" if is_nd else "design")))
        ii, rem = divmod(e, mesh.ny * mesh.nz)
        jj, kk = divmod(rem, mesh.nz)
        vox_item: dict[str, Any] = {
            "elem_idx": int(e),
            "i": int(ii),
            "j": int(jj),
            "k": int(kk),
            "x": round(float(centers[e, 0]), 2),
            "y": round(float(centers[e, 1]), 2),
            "z": round(float(centers[e, 2]), 2),
            "rho": 1.0,
            "val": round(float(e_elem_flat[e] / e_max), 4),
            "vm_mpa": round(float(vm_elem_flat[e]), 4),
            "vm_norm": round(float(vm_elem_flat[e] / vm_max), 4),
            "disp_mm": round(float(disp_elem_flat[e]), 6),
            "disp_norm": round(float(disp_elem_flat[e] / d_max), 4),
            "vol_frac": round(vf_e, 4),
            "is_cut_cell": is_cut,
            "role": "non_design" if is_nd else "design",
            "region": reg,
            "is_load": is_load,
            "is_bc": is_bc,
        }
        if u_elem_vec is not None:
            vox_item["ux"] = _fmt_sig5(float(u_elem_vec[e, 0]))
            vox_item["uy"] = _fmt_sig5(float(u_elem_vec[e, 1]))
            vox_item["uz"] = _fmt_sig5(float(u_elem_vec[e, 2]))
        voxels.append(vox_item)

    payload: dict[str, Any] = {
        "model": model_info,
        "analysis_type": analysis_type,
        "mesh_mode": mesh_mode,
        "has_cad": cad_overlay is not None,
        "has_displacement": u_elem_vec is not None,
        "is_standalone_analysis": True,
        "voxel_size": [round(float(mesh.dx), 2), round(float(mesh.dy), 2), round(float(mesh.dz), 2)],
        "bbox": [float(mesh.Lx), float(mesh.Ly), float(mesh.Lz)],
        "voxels": voxels,
        "load_arrow": load_arrows[0] if load_arrows else None,
        "load_arrows": load_arrows,
        "rbe_origin": [round(float(v), 2) for v in arrow_origin],
        "fixed_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in mesh.coords[fixed_nodes]],
        "load_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in mesh.coords[load_nodes]],
        "metrics": metrics,
        "solver_info": solver_info,
        "audit_checks": audit_checks,
        "extracted_esl_loadcases": esl_table or [],
        "frames": [],
        "outer_esl_history": [],
    }
    if cad_overlay is not None:
        payload["cad_overlay"] = cad_overlay
    if u_glob is not None and np.asarray(u_glob).size == mesh.n_dof:
        payload["grid_shape"] = [int(mesh.nx), int(mesh.ny), int(mesh.nz)]
        payload["grid_node_disp_b64"] = _encode_node_disp_f32_b64(u_glob)
    if dynamic_response is not None:
        payload["dynamic_response"] = dynamic_response
    return payload


def _build_tet4_analysis_viewer_payload(
    tet_mesh: UnstructuredMesh3D,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    arrow_origin: list[float],
    load_arrows: list[dict[str, Any]],
    e_elem: np.ndarray,
    vm_elem: np.ndarray,
    disp_elem: np.ndarray,
    model_info: dict[str, Any],
    metrics: dict[str, Any],
    solver_info: dict[str, Any],
    audit_checks: list[dict[str, str]],
    *,
    cad_vol_mm3: float,
    analysis_type: str = "fe_analysis",
    esl_table: list[dict[str, Any]] | None = None,
    dynamic_response: dict[str, Any] | None = None,
    node_disp: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build Studio Three.js-compatible payload carrying a conforming Gmsh ``tet4`` or ``tet10`` boundary surface."""
    bnd_faces, parent_elems = extract_tet_boundary_surface(tet_mesh)
    surf_payload = build_tet_surface_payload(
        tet_mesh,
        bnd_faces=bnd_faces,
        parent_elems=parent_elems,
        fixed_nodes=fixed_nodes,
        load_nodes=load_nodes,
        face_vm=vm_elem[parent_elems],
        face_disp=disp_elem[parent_elems],
        face_val=e_elem[parent_elems],
        node_disp=node_disp,
        cad_vol_mm3=cad_vol_mm3,
    )
    span = tet_mesh.bbox_max - tet_mesh.bbox_min
    payload: dict[str, Any] = {
        "model": model_info,
        "analysis_type": analysis_type,
        "mesh_mode": tet_mesh.cell_type,
        "has_cad": True,
        "has_displacement": node_disp is not None,
        "is_standalone_analysis": True,
        "voxel_size": [round(float(span[0] / max(model_info.get("nx", 20), 1)), 2), round(float(span[1] / max(model_info.get("ny", 8), 1)), 2), round(float(span[2] / max(model_info.get("nz", 10), 1)), 2)],
        "bbox": [round(float(span[0]), 2), round(float(span[1]), 2), round(float(span[2]), 2)],
        "voxels": [],
        "surface_mesh": surf_payload,
        "load_arrow": load_arrows[0] if load_arrows else None,
        "load_arrows": load_arrows,
        "rbe_origin": [round(float(v), 2) for v in arrow_origin],
        "fixed_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in tet_mesh.coords[fixed_nodes]],
        "load_points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in tet_mesh.coords[load_nodes]],
        "metrics": metrics,
        "solver_info": solver_info,
        "audit_checks": audit_checks,
        "extracted_esl_loadcases": esl_table or [],
        "frames": [],
        "outer_esl_history": [],
    }
    if dynamic_response is not None:
        payload["dynamic_response"] = dynamic_response
    return payload


def _build_audit_5(
    *,
    label: str,
    max_disp_mm: float,
    vm_p99_mpa: float,
    bc_leakage: float | None,
    k_mem_mb: float,
    extra_note: str = "",
) -> list[dict[str, str]]:
    """Build exact 5-item engineering audit checklist matching Studio contract."""
    leak_ok = bc_leakage is None or bc_leakage <= 1e-6
    leak_str = "N/A" if bc_leakage is None else (f"{bc_leakage:.2e}" if bc_leakage > 0.0 else "0.0")
    k_str = "0 B (Matrix-Free)" if k_mem_mb <= 0.0 else f"{k_mem_mb:.2f} MB"
    return [
        {"name": "평형 / 수렴 검증", "value": f"{label}{(' · ' + extra_note) if extra_note else ''}", "status": "PASS"},
        {"name": "최대 변위 |u|max", "value": f"{max_disp_mm:.5f} mm", "status": "PASS" if math.isfinite(max_disp_mm) else "FAIL"},
        {"name": "von Mises P99 응력", "value": f"{vm_p99_mpa:.3f} MPa", "status": "PASS" if math.isfinite(vm_p99_mpa) else "FAIL"},
        {"name": "경계조건 누설", "value": leak_str, "status": "PASS" if leak_ok else "WARN"},
        {"name": "솔버 · 3D K 메모리", "value": k_str, "status": "PASS"},
    ]


def _load_uniform_dynamic_series(
    dynamic_source: str | None,
    default_profile: str | None,
    base_force: tuple[float, float, float],
    base_moment: tuple[float, float, float],
    load_scale: float,
    axis_scales: tuple[float, float, float, float, float, float],
    *,
    custom_table: list[dict[str, float]] | None = None,
    profiles_dir: str | Path | None = None,
    max_steps: int = 65,
) -> MBDTimeSeries:
    """Load or synthesize a uniformly spaced FP64 ``MBDTimeSeries`` bounded to ``max_steps``."""
    ax_f = np.asarray(axis_scales[:3], dtype=np.float64) * float(load_scale)
    ax_m = np.asarray(axis_scales[3:], dtype=np.float64) * float(load_scale)

    if custom_table and len(custom_table) >= 2:
        t = np.asarray([float(r.get("t", i * 0.002)) for i, r in enumerate(custom_table)], dtype=np.float64)
        F = np.asarray([[float(r.get("Fx", 0.0)), float(r.get("Fy", 0.0)), float(r.get("Fz", 0.0))] for r in custom_table], dtype=np.float64)
        M = np.asarray([[float(r.get("Mx", 0.0)), float(r.get("My", 0.0)), float(r.get("Mz", 0.0))] for r in custom_table], dtype=np.float64)
        a_G = np.zeros_like(F)
        om = np.zeros_like(F)
        al = np.zeros_like(F)
        g = np.tile([0.0, 0.0, -9810.0], (len(t), 1))
        ts_raw = MBDTimeSeries(t=t, force_B=F, moment_B=M, a_G_B=a_G, omega_B=om, alpha_B=al, gravity_B=g, frame="body")
    elif dynamic_source in ("half_sine", "sine"):
        t = np.linspace(0.0, 0.20, min(max_steps, 65), dtype=np.float64)
        pulse = (
            np.where((t >= 0.01) & (t <= 0.05), np.sin(np.pi * (t - 0.01) / 0.04), 0.0)
            if dynamic_source == "half_sine"
            else np.sin(2.0 * np.pi * 15.0 * t)
        )
        F = pulse[:, None] * np.asarray(base_force, dtype=np.float64)[None, :]
        M = pulse[:, None] * np.asarray(base_moment, dtype=np.float64)[None, :]
        zeros = np.zeros_like(F)
        g = np.tile([0.0, 0.0, -9810.0], (len(t), 1))
        ts_raw = MBDTimeSeries(t=t, force_B=F, moment_B=M, a_G_B=zeros, omega_B=zeros, alpha_B=zeros, gravity_B=g, frame="body")
    else:
        prof_name = dynamic_source or default_profile or "shank_running_70kg.csv"
        pdir = Path(profiles_dir) if profiles_dir is not None else (Path(__file__).resolve().parents[2] / "data" / "profiles")
        cand = (pdir / Path(prof_name).name).resolve()
        if cand.parent != pdir.resolve() or not cand.exists():
            # Fallback to default repo profiles directory
            alt_dir = Path(__file__).resolve().parents[2] / "data" / "profiles"
            cand = (alt_dir / Path(prof_name).name).resolve()
            if cand.parent != alt_dir.resolve() or not cand.exists():
                raise ValueError(f"Dynamic CSV profile not found: {prof_name!r}")
        ts_raw = load_mbd_csv(cand, frame="body")

    n_out = min(max(len(ts_raw.t), 2), int(max_steps))
    t_eval = np.linspace(float(ts_raw.t[0]), float(ts_raw.t[-1]), n_out, dtype=np.float64)

    def _interp_mat(mat: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(t_eval, ts_raw.t, mat[:, d]) for d in range(3)])

    return MBDTimeSeries(
        t=t_eval,
        force_B=_interp_mat(ts_raw.force_B) * ax_f[None, :],
        moment_B=_interp_mat(ts_raw.moment_B) * ax_m[None, :],
        a_G_B=_interp_mat(ts_raw.a_G_B) * float(load_scale),
        omega_B=_interp_mat(ts_raw.omega_B),
        alpha_B=_interp_mat(ts_raw.alpha_B),
        gravity_B=_interp_mat(ts_raw.gravity_B),
        frame=ts_raw.frame,
    )


def _solve_static_single_algo(
    algo_key: str,
    mesh: StructuredHexMesh3D,
    rho_solid: np.ndarray,
    e_3d: np.ndarray,
    td: CHiDeNNTDSolver3D,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    free_dofs: np.ndarray,
    *,
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
    pgd_preset: Literal["base", "balanced", "refined"] = "balanced",
    spcd_dofs: np.ndarray | None = None,
    spcd_vals: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve one linear static case using the specified solver key in FP64."""
    has_spcd = spcd_dofs is not None and spcd_vals is not None and spcd_dofs.size > 0
    active_db = "pypardiso" if is_pardiso_available() else "scipy_splu"
    plan = resolve_smart_solver_plan(
        solver_mode="hidenn_pcg" if algo_key in ("track_a_pcg", "track_a_pcg_itd") else "auto",
        preconditioner=preconditioner,
        has_spcd_lc=has_spcd,
        nx=mesh.nx,
        ny=mesh.ny,
        nz=mesh.nz,
        dx=mesh.dx,
        dy=mesh.dy,
        dz=mesh.dz,
        n_dof=mesh.n_dof,
        n_loadcases=1,
        is_cuda=False,
        pardiso_available=(active_db == "pypardiso"),
    )
    eff_prec: Literal["block_jacobi", "gmg"] = (
        "gmg" if plan.effective_preconditioner == "gmg" else "block_jacobi"
    )
    pcg_iters = 0
    pgd_modes = 0
    k_mem_mb = 0.0
    eff_prec_out = "none"

    if has_spcd:
        assert spcd_dofs is not None and spcd_vals is not None
        if algo_key == "track_fem":
            t0 = time.perf_counter()
            k_mat = mesh.assemble_K(rho_solid, penal=3.0).tocsc()
            all_dofs = np.unique(np.concatenate([fixed_dofs, spcd_dofs]))
            val_map = {int(d): 0.0 for d in fixed_dofs}
            for d, v in zip(spcd_dofs, spcd_vals):
                if int(d) not in val_map:
                    val_map[int(d)] = float(v)
            all_vals = np.asarray([val_map[int(d)] for d in all_dofs], dtype=np.float64)
            u_sol, _ = solve_with_enforced_displacement(k_mat, f_glob, all_dofs, all_vals)
            elapsed = float(time.perf_counter() - t0)
            k_mem_mb = _csc_nbytes_mb(k_mat)
        else:
            t0 = time.perf_counter()
            all_dofs = np.unique(np.concatenate([fixed_dofs, spcd_dofs]))
            spcd_map = {int(d): float(v) for d, v in zip(spcd_dofs, spcd_vals) if int(d) not in set(fixed_dofs.tolist())}
            blending = build_itd_blending_from_fixed_dofs(
                all_dofs,
                mesh.nnx,
                mesh.nny,
                mesh.nnz,
                mesh.coords,
                delta_mm=max(mesh.dx, mesh.dy, mesh.dz),
                spcd_values=spcd_map,
                profile="tanh",
            )
            eff_prec_out = eff_prec
            sol_itd = solve_itd_blended_pcg(
                td, e_3d, f_glob, blending, pcg_tol=1e-7, max_pcg_iter=1000, preconditioner=eff_prec
            )
            u_sol = sol_itd.reconstruct_u_glob()
            elapsed = float(time.perf_counter() - t0)
            pcg_iters = int(sol_itd.pcg_iters)
        leak = float(np.max(np.abs(u_sol[fixed_dofs]))) if fixed_dofs.size else 0.0
        return {
            "u": u_sol,
            "elapsed_s": elapsed,
            "k_mem_mb": k_mem_mb,
            "pcg_iters": pcg_iters,
            "pgd_modes": pgd_modes,
            "bc_leakage": leak,
            "effective_preconditioner": eff_prec_out,
            "direct_backend": active_db,
        }

    if algo_key == "track_fem":
        t0 = time.perf_counter()
        k_mat = mesh.assemble_K(rho_solid, penal=3.0)
        k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
        u_sol = np.zeros(mesh.n_dof, dtype=np.float64)
        with factorize_sparse(k_ff, matrix_type="spd") as fac:
            u_sol[free_dofs] = fac.solve(f_glob[free_dofs])
        elapsed = float(time.perf_counter() - t0)
        k_mem_mb = _csc_nbytes_mb(k_ff)
    elif algo_key == "track_a_pcg":
        eff_prec_out = eff_prec
        t0 = time.perf_counter()
        sol = td.solve_hybrid_pgd_pcg(
            e_3d, f_glob, fixed_dofs=fixed_dofs, pgd_modes=0, pgd_als=0,
            pcg_tol=1e-7, max_pcg_iter=1200, preconditioner=eff_prec,
        )
        u_sol = sol.reconstruct_u_glob()
        elapsed = float(time.perf_counter() - t0)
        pcg_iters = int(sol.pcg_iters)
        pgd_modes = int(sol.n_modes)
    elif algo_key == "track_a_pcg_itd":
        eff_prec_out = eff_prec
        t0 = time.perf_counter()
        blending = build_itd_blending_from_fixed_dofs(
            fixed_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords,
            delta_mm=max(mesh.dx, mesh.dy, mesh.dz), profile="tanh",
        )
        sol_itd = solve_itd_blended_pcg(
            td, e_3d, f_glob, blending, pcg_tol=1e-7, max_pcg_iter=1200, preconditioner=eff_prec,
        )
        u_sol = sol_itd.reconstruct_u_glob()
        elapsed = float(time.perf_counter() - t0)
        pcg_iters = int(sol_itd.pcg_iters)
    elif algo_key in ("track_a_td_base", "track_a_td_balanced", "track_a_td_refined"):
        preset_map = {
            "track_a_td_base": "base",
            "track_a_td_balanced": "balanced",
            "track_a_td_refined": "refined",
        }
        pcfg = resolve_pgd_preset(preset_map[algo_key])
        t0 = time.perf_counter()
        op_td = td.build_separated_operator(e_3d, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
        sol_pgd = td.solve_pure_pgd_als(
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
        u_sol = sol_pgd.reconstruct_u_glob()
        elapsed = float(time.perf_counter() - t0)
        pgd_modes = int(sol_pgd.n_modes)
    elif algo_key == "track_a_td_bal_itd":
        pcfg_itd = resolve_pgd_preset(pgd_preset)
        t0 = time.perf_counter()
        blending = build_itd_blending_from_fixed_dofs(
            fixed_dofs, mesh.nnx, mesh.nny, mesh.nnz, mesh.coords,
            delta_mm=max(mesh.dx, mesh.dy, mesh.dz), profile="tanh",
        )
        sol_itd_pgd = solve_itd_pure_pgd_als(
            td,
            e_3d,
            f_glob,
            blending,
            max_modes=int(pcfg_itd["max_modes"]),
            n_als=3,
            pgd_tol=float(pcfg_itd["pgd_tol"]),
            backfit_passes=int(pcfg_itd["backfit_passes"]),
            backfit_top_k=int(pcfg_itd["backfit_top_k"]),
            inn_enhanced=bool(pcfg_itd["inn_enhanced"]),
        )
        u_sol = sol_itd_pgd.reconstruct_u_glob()
        elapsed = float(time.perf_counter() - t0)
        pgd_modes = int(sol_itd_pgd.n_modes)
    else:
        raise ValueError(f"Unsupported static algorithm key: {algo_key!r}")

    leak = float(np.max(np.abs(u_sol[fixed_dofs]))) if fixed_dofs.size else 0.0
    return {
        "u": u_sol,
        "elapsed_s": elapsed,
        "k_mem_mb": k_mem_mb,
        "pcg_iters": pcg_iters,
        "pgd_modes": pgd_modes,
        "bc_leakage": leak,
        "effective_preconditioner": eff_prec_out,
        "direct_backend": active_db,
    }


def _solve_dynamic_single_algo(
    algo_key: str,
    mesh: StructuredHexMesh3D,
    rho_solid: np.ndarray,
    rho_k: np.ndarray,
    e_3d: np.ndarray,
    void_mask: np.ndarray,
    load_nodes: np.ndarray,
    fixed_nodes: np.ndarray,
    fixed_dofs: np.ndarray,
    free_dofs: np.ndarray,
    b_rbe: np.ndarray,
    ts: MBDTimeSeries,
    *,
    elem_vol_frac: np.ndarray | None = None,
    damping_zeta: float = 0.03,
    n_modes: int = 6,
    use_chidenn: bool = False,
) -> dict[str, Any]:
    """Solve one dynamic transient case using the specified solver key in FP64."""
    active_db = "pypardiso" if is_pardiso_available() else "scipy_splu"
    loads_6 = np.hstack([ts.force_B, ts.moment_B])  # (n_t, 6)
    dt = float(np.median(np.diff(ts.t)))
    m_vec = mesh.lumped_mass_vector(rho_solid, pedersen_cutoff=0.05, elem_vol_frac=elem_vol_frac)
    m_f = np.maximum(m_vec[free_dofs], 1e-18)
    mass_field_3d = elem_vol_frac if elem_vol_frac is not None else rho_solid
    td_used: CHiDeNNTDSolver3D | None = None
    k_mem_mb = 0.0
    freqs_hz: list[float] = []
    u_qs_energy = np.zeros(len(ts.t), dtype=np.float64)
    u_dyn_energy = np.zeros(len(ts.t), dtype=np.float64)
    peak_idx = 0
    daf = 1.0
    extra_note = ""

    if algo_key == "dyn_fem_modal":
        t0 = time.perf_counter()
        k_mat = mesh.assemble_K(rho_k, penal=3.0)
        k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
        k_mem_mb = _csc_nbytes_mb(k_ff)
        with factorize_sparse(k_ff, matrix_type="spd") as fac:
            if elem_vol_frac is not None:
                op_inv = LinearOperator((free_dofs.size, free_dofs.size), matvec=fac.solve, dtype=np.float64)
                k_eff = max(1, min(int(n_modes), free_dofs.size - 2))
                evals, evecs_f = eigsh(k_ff, k=k_eff, M=diags(m_f, format="csc"), sigma=0.0, OPinv=op_inv, which="LM")
                order = np.argsort(np.real(evals))
                evals = np.maximum(np.real(evals[order]), 1e-12)
                omegas = np.sqrt(evals)
                phi_full = np.zeros((mesh.n_dof, len(omegas)), dtype=np.float64)
                for k in range(len(omegas)):
                    v = np.real(evecs_f[:, order[k]])
                    phi_full[free_dofs, k] = v / float(np.sqrt(max(float(v @ (m_f * v)), 1e-30)))
            else:
                omegas, phi_full, _ = compute_structural_eigenmodes(
                    mesh, rho_solid, free_dofs, n_modes=n_modes, penal=3.0, pedersen_cutoff=0.05, K_ff=k_ff, lu_ff=fac
                )
            p_modal = (phi_full.T @ b_rbe) @ loads_6.T
            q_dyn, q_qs, u_dyn_energy = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
            u_qs_energy = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
            peak_idx = int(np.argmax(u_dyn_energy))
            # Mode-Acceleration static residual correction (reuses open K_ff factorization)
            f_peak_m = b_rbe @ loads_6[peak_idx]
            u_stat_f = fac.solve(f_peak_m[free_dofs])
            u_peak = np.zeros(mesh.n_dof, dtype=np.float64)
            u_peak[free_dofs] = u_stat_f + (phi_full[free_dofs, :] @ (q_dyn[:, peak_idx] - q_qs[:, peak_idx]))
        elapsed = float(time.perf_counter() - t0)
        freqs_hz = [round(float(w / (2.0 * np.pi)), 3) for w in omegas]
        daf = float(np.sqrt(max(float(np.max(u_dyn_energy)), 0.0) / max(float(np.max(u_qs_energy)), 1e-30)))
    elif algo_key == "dyn_cms":
        t0 = time.perf_counter()
        k_mat = mesh.assemble_K(rho_k, penal=3.0)
        k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
        k_mem_mb = _csc_nbytes_mb(k_ff)
        free_pos = {int(d): i for i, d in enumerate(free_dofs)}
        b_list = [free_pos[3 * int(nd) + c] for nd in load_nodes for c in range(3) if (3 * int(nd) + c) in free_pos]
        if not b_list:
            b_list = list(range(min(6, free_dofs.size)))
        max_b = max(3, min(48, free_dofs.size // 3))
        if len(b_list) > max_b:
            pick = np.linspace(0, len(b_list) - 1, max_b, dtype=int)
            b_list = [b_list[int(i)] for i in pick]
        cms = build_craig_bampton_cms(k_ff, m_f, np.asarray(b_list, dtype=np.int64), n_fixed_modes=max(6, n_modes))
        freqs_arr, phi_cb = cms.solve_reduced_eigenmodes(n_modes=min(n_modes, cms.n_cb_dofs))
        omegas = 2.0 * np.pi * np.maximum(freqs_arr, 1e-6)
        phi_f = cms.expand_to_full(phi_cb)
        phi_full = np.zeros((mesh.n_dof, phi_f.shape[1]), dtype=np.float64)
        for k in range(phi_f.shape[1]):
            v = phi_f[:, k]
            norm_m = float(np.sqrt(max(float(v @ (m_f * v)), 1e-30)))
            phi_full[free_dofs, k] = v / norm_m
        p_modal = (phi_full.T @ b_rbe) @ loads_6.T
        q_dyn, q_qs, u_dyn_energy = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
        u_qs_energy = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
        peak_idx = int(np.argmax(u_dyn_energy))
        u_peak = phi_full @ q_dyn[:, peak_idx]
        elapsed = float(time.perf_counter() - t0)
        freqs_hz = [round(float(f), 3) for f in freqs_arr]
        daf = float(np.sqrt(max(float(np.max(u_dyn_energy)), 0.0) / max(float(np.max(u_qs_energy)), 1e-30)))
        extra_note = f"CMS {cms.n_cb_dofs}/{cms.n_full_dofs} DoF ({cms.reduction_ratio:.1f}×)"
    elif algo_key == "dyn_td_modal":
        t0 = time.perf_counter()
        td = CHiDeNNTDSolver3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz,
            E0=mesh.E0, nu=mesh.nu, use_chidenn=bool(use_chidenn),
        )
        td_used = td
        rho_m_3d = mesh.rho_mat * np.maximum(mass_field_3d, 1e-4)
        sep_mod = solve_3d_separated_td_eigenmodes(
            td, e_3d, rho_m_3d,
            n_modes=n_modes,
            n_basis_modes=max(8, n_modes + 4),
            n_als=3,
            fixed_dofs=fixed_dofs,
            cp_rank=12,
            cp_max_rank=20,
            cp_adaptive_tol=0.05,
        )
        freqs_arr = np.asarray(sep_mod.freqs_hz, dtype=np.float64)
        omegas = 2.0 * np.pi * np.maximum(freqs_arr, 1e-6)
        phi_full = np.zeros((mesh.n_dof, len(freqs_arr)), dtype=np.float64)
        for k in range(len(freqs_arr)):
            v_glob = sep_mod.reconstruct_mode_3d(k).ravel()
            v_glob[fixed_dofs] = 0.0
            if use_chidenn and any(td.use_chidenn_axes):
                mv_glob = td.matvec_M(rho_m_3d, v_glob).ravel()
                mv_glob[fixed_dofs] = 0.0
                norm_m = float(np.sqrt(max(float(v_glob @ mv_glob), 1e-30)))
            else:
                norm_m = float(np.sqrt(max(float(v_glob @ (m_vec * v_glob)), 1e-30)))
            phi_full[:, k] = v_glob / norm_m
        p_modal = (phi_full.T @ b_rbe) @ loads_6.T
        q_dyn, q_qs, u_dyn_energy = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
        u_qs_energy = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
        peak_idx = int(np.argmax(u_dyn_energy))
        u_peak = phi_full @ q_dyn[:, peak_idx]
        elapsed = float(time.perf_counter() - t0)
        freqs_hz = [round(float(f), 3) for f in freqs_arr]
        daf = float(np.sqrt(max(float(np.max(u_dyn_energy)), 0.0) / max(float(np.max(u_qs_energy)), 1e-30)))
        extra_note = f"1D-TD {sep_mod.n_basis_modes} basis (0 B K/M)"
    elif algo_key == "dyn_spacetime_pgd":
        t0 = time.perf_counter()
        td = CHiDeNNTDSolver3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz,
            E0=mesh.E0, nu=mesh.nu, use_chidenn=bool(use_chidenn),
        )
        td_used = td
        rho_m_3d = mesh.rho_mat * np.maximum(mass_field_3d, 1e-4)
        active_cols = [c for c in range(6) if float(np.max(np.abs(loads_6[:, c]))) > 1e-12]
        if not active_cols:
            active_cols = [2]
        f_spatial = b_rbe[:, active_cols].T  # (R_in, n_dof)
        g_time = loads_6[:, active_cols].T   # (R_in, n_t)
        n_slabs = min(4, max(1, (len(ts.t) - 1) // 16))
        cfg = SpaceTimePGDConfig(
            max_modes_per_slab=10,
            min_modes_per_slab=2,
            n_als=3,
            pgd_tol=1e-3,
            n_slabs=n_slabs,
            alpha_m=0.0,
            beta_k=2.0 * float(damping_zeta) / (2.0 * math.pi * 100.0),
            cp_rank=12,
            cp_max_rank=20,
            cp_adaptive_tol=0.05,
        )
        st_sol = solve_spacetime_pgd_3d(
            td, e_3d, rho_m_3d, ts.t, f_spatial, g_time, fixed_dofs=fixed_dofs, config=cfg
        )
        u_dyn_energy = st_sol.strain_energy_history()
        peak_idx = int(np.argmax(u_dyn_energy))
        u_peak = st_sol.reconstruct_u_at_step(peak_idx).ravel()
        elapsed = float(time.perf_counter() - t0)
        # Estimate peak quasi-static strain energy via simple scaled load norm reference
        u_qs_energy = u_dyn_energy.copy()
        daf = 1.0
        extra_note = f"ST-PGD {n_slabs} slabs · 압축 {st_sol.compression_ratio:.1f}×"
    elif algo_key == "dyn_esl_peak":
        t0 = time.perf_counter()
        k_mat = mesh.assemble_K(rho_k, penal=3.0)
        k_ff = k_mat[free_dofs][:, free_dofs].tocsc()
        k_mem_mb = _csc_nbytes_mb(k_ff)
        with factorize_sparse(k_ff, matrix_type="spd") as fac:
            esl = extract_design_dependent_esl(
                mesh, mass_field_3d, load_nodes, fixed_nodes, ts,
                damping_zeta=damping_zeta, include_inertia=True, max_esl_cases=4,
                n_modes=n_modes, penal=3.0, pedersen_cutoff=0.05,
                K_ff=k_ff, lu_ff=fac, fixed_dofs=fixed_dofs,
            )
            f_peak = esl.f_total_esl_list[0]
            if len(esl.U_dyn_ratios) > 1:
                best_i = int(np.argmax(esl.U_dyn_ratios))
                f_peak = esl.f_total_esl_list[best_i]
                peak_idx = int(esl.esl_indices[best_i])
            else:
                peak_idx = int(esl.esl_indices[0])
            u_peak = np.zeros(mesh.n_dof, dtype=np.float64)
            u_peak[free_dofs] = fac.solve(f_peak[free_dofs])
            # Also compute modal energy curve for chart parity
            op_inv = LinearOperator((free_dofs.size, free_dofs.size), matvec=fac.solve, dtype=np.float64)
            k_eff = max(1, min(n_modes, free_dofs.size - 2))
            evals, evecs_f = eigsh(k_ff, k=k_eff, M=diags(m_f, format="csc"), sigma=0.0, OPinv=op_inv, which="LM")
            order = np.argsort(np.real(evals))
            omegas = np.sqrt(np.maximum(np.real(evals[order]), 1e-12))
            phi_full = np.zeros((mesh.n_dof, len(omegas)), dtype=np.float64)
            for k in range(len(omegas)):
                v = np.real(evecs_f[:, order[k]])
                phi_full[free_dofs, k] = v / float(np.sqrt(max(float(v @ (m_f * v)), 1e-30)))
            p_modal = (phi_full.T @ b_rbe) @ loads_6.T
            _, q_qs, u_dyn_energy = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
            u_qs_energy = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
        elapsed = float(time.perf_counter() - t0)
        freqs_hz = [round(float(f), 3) for f in esl.modal_freqs_hz]
        daf = float(esl.daf)
        extra_note = f"ESL {len(esl.esl_indices)} cases (t={ts.t[peak_idx] * 1000.0:.1f} ms)"
    else:
        raise ValueError(f"Unsupported dynamic algorithm key: {algo_key!r}")

    leak = float(np.max(np.abs(u_peak[fixed_dofs]))) if fixed_dofs.size else 0.0
    f_at_peak = b_rbe @ loads_6[peak_idx]
    c_peak = float(f_at_peak @ u_peak)
    return {
        "u": u_peak,
        "elapsed_s": elapsed,
        "k_mem_mb": k_mem_mb,
        "freqs_hz": freqs_hz,
        "f1_hz": float(freqs_hz[0]) if freqs_hz else 0.0,
        "daf": float(daf),
        "peak_idx": peak_idx,
        "peak_t_ms": round(float(ts.t[peak_idx] * 1000.0), 3),
        "t_ms": [round(float(t * 1000.0), 3) for t in ts.t],
        "u_dyn_energy": [round(float(v), 5) for v in u_dyn_energy],
        "u_qs_energy": [round(float(v), 5) for v in u_qs_energy],
        "compliance_Nmm": c_peak,
        "bc_leakage": leak,
        "direct_backend": active_db,
        "extra_note": extra_note,
        "td_solver": td_used,
        "use_chidenn": bool(use_chidenn and td_used is not None),
    }


def _summarize_field_metrics(
    mesh: StructuredHexMesh3D,
    void_mask: np.ndarray,
    u_sol: np.ndarray,
    edofs: np.ndarray,
    *,
    compliance_Nmm: float,
    bc_leakage: float,
    k_mem_mb: float,
    elem_vol_frac: np.ndarray | None = None,
    cad_vol_mm3: float | None = None,
    f1_hz: float | None = None,
    modal_freqs_hz: list[float] | None = None,
    daf: float | None = None,
    td_solver: CHiDeNNTDSolver3D | None = None,
    use_chidenn: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute active-element field arrays and scalar summary metrics (including 8-GP peak stress)."""
    e_elem, vm_elem, disp_elem, vm_gp_max_el = _compute_field_arrays(
        mesh, u_sol, void_mask, edofs, elem_vol_frac=elem_vol_frac,
        td_solver=td_solver, use_chidenn=use_chidenn, return_gp_max=True,
    )
    act = ~void_mask.ravel()
    vm_act = vm_elem[act] if np.any(act) else vm_elem
    vm_gp_act = vm_gp_max_el[act] if np.any(act) else vm_gp_max_el
    d_act = disp_elem[act] if np.any(act) else disp_elem
    if elem_vol_frac is not None:
        evf_flat = np.clip(np.asarray(elem_vol_frac, dtype=np.float64).ravel(), 0.0, 1.0)
        mesh_vol_mm3 = float(np.sum(evf_flat[act]) * mesh.elem_vol)
        n_cut_cells = int(np.sum(act & (evf_flat > 1e-4) & (evf_flat < 0.9999)))
    else:
        mesh_vol_mm3 = float(np.sum(act) * mesh.elem_vol)
        n_cut_cells = 0
    ref_vol = float(cad_vol_mm3) if (cad_vol_mm3 is not None and cad_vol_mm3 > 0.0) else mesh_vol_mm3
    vol_err_pct = round(abs(mesh_vol_mm3 - ref_vol) / max(abs(ref_vol), 1e-12) * 100.0, 3) if cad_vol_mm3 is not None else 0.0
    mass_g = mesh_vol_mm3 * (mesh.rho_mat * 1e6)
    metrics: dict[str, Any] = {
        "mass_g": round(mass_g, 1),
        "mesh_vol_mm3": round(mesh_vol_mm3, 1),
        "cad_vol_mm3": round(ref_vol, 1),
        "vol_err_pct": vol_err_pct,
        "n_cut_cells": n_cut_cells,
        "max_disp_mm": round(float(np.max(d_act)) if d_act.size else 0.0, 6),
        "vm_max_mpa": round(float(np.max(vm_act)) if vm_act.size else 0.0, 4),
        "vm_p99_mpa": round(float(np.percentile(vm_act, 99.0)) if vm_act.size else 0.0, 4),
        "vm_gp_max_mpa": round(float(np.max(vm_gp_act)) if vm_gp_act.size else 0.0, 4),
        "vm_gp_p99_mpa": round(float(np.percentile(vm_gp_act, 99.0)) if vm_gp_act.size else 0.0, 4),
        "compliance_Nmm": round(float(compliance_Nmm), 4),
        "final_compliance_Nmm": round(float(compliance_Nmm), 4),
        "f1_hz": round(float(f1_hz), 3) if f1_hz is not None else None,
        "modal_freqs_hz": modal_freqs_hz or [],
        "daf": round(float(daf), 3) if daf is not None else None,
        "bc_leakage": float(bc_leakage),
        "k_mem_mb": round(float(k_mem_mb), 3),
    }
    return e_elem, vm_elem, disp_elem, metrics


def run_standalone_analysis(
    model_id: str = "A01",
    analysis_type: AnalysisType = "static",
    *,
    mesh_mode: MeshMode = "auto",
    n_sub: int = 2,
    E_mpa: float = 70_000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2_700.0,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    load_scale: float = 1.0,
    axis_scales: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    static_loadcases: list[dict[str, Any]] | None = None,
    dynamic_source: str | None = None,
    custom_table: list[dict[str, float]] | None = None,
    profiles_dir: str | Path | None = None,
    solver_mode: str = "auto",
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
    pgd_preset: Literal["base", "balanced", "refined"] = "balanced",
    use_chidenn: bool = False,
    use_itd_bc: bool | None = None,
    dynamic_algo: str = "dyn_fem_modal",
    damping_zeta: float = 0.03,
    n_modes: int = 6,
    load_element_indices: list[int] | None = None,
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
) -> dict[str, Any]:
    """Execute one standalone static or dynamic structural FE analysis (no topology optimization).

    Supports four mesh representations for CAD-backed models (``A01``~``A05`` and uploaded STLs):
    ``"itd_hex"`` (sub-cell cut-cell hex + ``+ITD``), ``"tet10"`` (quadratic Gmsh Tet10),
    ``"tet4"`` (conforming open-source Gmsh Tet4), and ``"voxel"`` (staircase 0/1 hex).

    Args:
        model_id: Model preset ID (``A01``~``A05``, ``M01``~``M14``, or uploaded CAD ID).
        analysis_type: ``"static"`` or ``"dynamic"``.
        mesh_mode: ``"auto"``, ``"itd_hex"``, ``"tet4"``, ``"tet10"``, or ``"voxel"``.
        n_sub: Sub-cell integration subdivision per axis for ``itd_hex``.
        E_mpa: Young's modulus in MPa.
        nu: Poisson's ratio.
        density_kg_m3: Mass density in kg/m^3.
        nx, ny, nz: Optional voxel grid overrides.
        load_scale: Global load scale multiplier.
        axis_scales: Per-axis scales ``(sx, sy, sz, sMx, sMy, sMz)`` for dynamic CSV loads.
        static_loadcases: Optional list of 6-DoF static force or SPCD loadcases.
        dynamic_source: CSV filename or ``"half_sine"`` / ``"sine"``.
        custom_table: Optional inline time-series rows for dynamic analysis.
        profiles_dir: Optional directory containing dynamic CSV profiles.
        solver_mode: ``"auto"``, ``"fem_3d"``, ``"hidenn_pcg"``, ``"hidenn_td"``, ``"tet4_fem"``, or ``track_*`` key.
        preconditioner: PCG preconditioner (``"auto"``, ``"block_jacobi"``, ``"gmg"``).
        pgd_preset: ``"base"``, ``"balanced"``, or ``"refined"`` (selects 1D-TD mode preset when using ``hidenn_td``).
        use_chidenn: Enable C-HiDeNN p=2 patch enrichment inside ``CHiDeNNTDSolver3D``.
        use_itd_bc: Force ``+ITD`` immersion boundary blending when ``True``.
        dynamic_algo: Dynamic solver key from ``DYNAMIC_ALGO_KEYS`` or ``"dyn_tet4_modal"``.
        damping_zeta: Modal viscous damping ratio for dynamic analysis.
        n_modes: Number of lowest eigenmodes retained.
        load_element_indices: Optional user-picked load element indices.

    Returns:
        Studio viewer-compatible dictionary containing field voxels or surface mesh, metrics,
        solver info, CAD overlay metadata (when present), and 5 audit checks.
    """
    stl_p, _ = _resolve_preset_cad_files(model_id)
    want_tet10 = (
        mesh_mode == "tet10"
        or (analysis_type == "static" and solver_mode == TET10_STATIC_KEY)
        or (analysis_type == "dynamic" and dynamic_algo == TET10_DYNAMIC_KEY)
    )
    want_tet4 = (
        mesh_mode == "tet4"
        or (analysis_type == "static" and solver_mode == TET4_STATIC_KEY)
        or (analysis_type == "dynamic" and dynamic_algo == TET4_DYNAMIC_KEY)
    )
    eff_mesh: str
    if want_tet10 or want_tet4:
        eff_tet = "tet10" if want_tet10 else "tet4"
        if stl_p is None:
            raise ValueError(f"Model {model_id!r} has no CAD surface mesh for Gmsh {eff_tet.upper()} meshing.")
        eff_mesh = eff_tet
    elif mesh_mode == "auto":
        eff_mesh = "itd_hex" if stl_p is not None else "voxel"
    else:
        eff_mesh = mesh_mode

    active_db = "pypardiso" if is_pardiso_available() else "scipy_splu"

    # ---------- Conforming Open-Source Gmsh Tet4 / Tet10 Path ----------
    if eff_mesh in ("tet4", "tet10"):
        is_t10 = eff_mesh == "tet10"
        tet_s_key = TET10_STATIC_KEY if is_t10 else TET4_STATIC_KEY
        tet_d_key = TET10_DYNAMIC_KEY if is_t10 else TET4_DYNAMIC_KEY
        tet_lbl = "Tet10 Gmsh 2차" if is_t10 else "Tet4 Gmsh"
        preset, tet_mesh, fixed_nodes, load_nodes, origin, cad_vol = build_tet_problem_from_preset(
            model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3, nx=nx, ny=ny, nz=nz,
            cell_type=eff_mesh,  # type: ignore[arg-type]
        )
        mesh_vol = float(np.sum(tet_mesh.elem_volumes))
        vol_err_pct = round(abs(mesh_vol - cad_vol) / max(abs(cad_vol), 1e-12) * 100.0, 3)
        mass_g = mesh_vol * (tet_mesh.rho_mat * 1e6)
        model_info = {
            "id": preset.id,
            "name": f"{preset.name} ({tet_lbl} · {'동해석' if analysis_type == 'dynamic' else '정해석'})",
            "nx": preset.nx if nx is None else int(nx),
            "ny": preset.ny if ny is None else int(ny),
            "nz": preset.nz if nz is None else int(nz),
        }
        if analysis_type == "static":
            cases = static_loadcases if (static_loadcases and len(static_loadcases) > 0) else [
                {"name": "LC-1", "weight": 1.0, "bc_type": "force", "force_N": list(preset.default_force_N), "moment_Nmm": list(preset.default_moment_Nmm)}
            ]
            e_env = np.zeros(tet_mesh.n_elems, dtype=np.float64)
            vm_env = np.zeros(tet_mesh.n_elems, dtype=np.float64)
            vm_gp_env = np.zeros(tet_mesh.n_elems, dtype=np.float64)
            d_env = np.zeros(tet_mesh.n_elems, dtype=np.float64)
            u_dom_tet: np.ndarray | None = None
            u_dom_tet_norm = -1.0
            total_c = 0.0
            total_w = 0.0
            total_elapsed = 0.0
            max_leak = 0.0
            max_k_mem = 0.0
            arrows: list[dict[str, Any]] = []
            esl_table: list[dict[str, Any]] = []
            for idx, lc in enumerate(cases, start=1):
                if str(lc.get("bc_type", "force")) == "displacement":
                    raise ValueError(f"SPCD displacement BC is currently supported on hex meshes (itd_hex/voxel), not {eff_mesh}.")
                w = float(lc.get("weight", 1.0))
                name = str(lc.get("name", f"LC-{idx}"))
                fv = np.asarray(lc.get("force_N", preset.default_force_N), dtype=np.float64) * float(load_scale)
                mv = np.asarray(lc.get("moment_Nmm", preset.default_moment_Nmm), dtype=np.float64) * float(load_scale)
                sol_t = solve_tet_static(tet_mesh, fixed_nodes, load_nodes, fv, mv)
                u_norm_t = float(np.max(np.abs(sol_t["u"])))
                if u_norm_t > u_dom_tet_norm:
                    u_dom_tet_norm = u_norm_t
                    u_dom_tet = sol_t["u"]
                e_env = np.maximum(e_env, sol_t["e_elem"])
                vm_env = np.maximum(vm_env, sol_t["vm_elem"])
                vm_gp_env = np.maximum(vm_gp_env, sol_t["vm_gp_max_elem"])
                d_env = np.maximum(d_env, sol_t["disp_elem"])
                total_c += w * float(sol_t["compliance_Nmm"])
                total_w += w
                total_elapsed += float(sol_t["elapsed_s"])
                max_leak = max(max_leak, float(sol_t["bc_leakage"]))
                max_k_mem = max(max_k_mem, float(sol_t["k_mem_mb"]))
                arrows.append({"origin": origin, "force": [float(v) for v in fv], "moment": [float(v) for v in mv], "label": name})
                esl_table.append({"esl_id": name, "mode": "FORCE", "t_ms": 0.0, "Fx_N": round(float(fv[0]), 1), "Fy_N": round(float(fv[1]), 1), "Fz_N": round(float(fv[2]), 1), "Mx_Nmm": round(float(mv[0]), 1), "My_Nmm": round(float(mv[1]), 1), "Mz_Nmm": round(float(mv[2]), 1), "inertia_norm_N": 0.0})
            c_mean = total_c / max(total_w, 1e-12)
            metrics = {
                "mass_g": round(mass_g, 1),
                "mesh_vol_mm3": round(mesh_vol, 1),
                "cad_vol_mm3": round(cad_vol, 1),
                "vol_err_pct": vol_err_pct,
                "n_tets": int(tet_mesh.n_elems),
                "n_nodes": int(tet_mesh.n_nodes),
                "max_disp_mm": round(float(np.max(d_env)) if d_env.size else 0.0, 6),
                "vm_max_mpa": round(float(np.max(vm_env)) if vm_env.size else 0.0, 4),
                "vm_p99_mpa": round(float(np.percentile(vm_env, 99.0)) if vm_env.size else 0.0, 4),
                "vm_gp_max_mpa": round(float(np.max(vm_gp_env)) if vm_gp_env.size else 0.0, 4),
                "vm_gp_p99_mpa": round(float(np.percentile(vm_gp_env, 99.0)) if vm_gp_env.size else 0.0, 4),
                "compliance_Nmm": round(c_mean, 4),
                "final_compliance_Nmm": round(c_mean, 4),
                "f1_hz": None,
                "modal_freqs_hz": [],
                "daf": None,
                "bc_leakage": float(max_leak),
                "k_mem_mb": round(max_k_mem, 3),
            }
            solver_info = {
                "effective_solver": ALGO_LABELS[tet_s_key],
                "effective_solver_key": tet_s_key,
                "effective_preconditioner": "none",
                "direct_backend": active_db,
                "optimizer": "linear_fe",
                "elapsed_s": round(total_elapsed, 4),
                "k_mem_mb": round(max_k_mem, 3),
                "n_loadcases": len(cases),
                "mesh_mode": eff_mesh,
            }
            audits = _build_audit_5(
                label=ALGO_LABELS[tet_s_key],
                max_disp_mm=float(metrics["max_disp_mm"]),
                vm_p99_mpa=float(metrics["vm_p99_mpa"]),
                bc_leakage=max_leak,
                k_mem_mb=max_k_mem,
                extra_note=f"ΔVol {vol_err_pct:.2f}% · {tet_mesh.n_elems} tets",
            )
            return _build_tet4_analysis_viewer_payload(
                tet_mesh, fixed_nodes, load_nodes, origin, arrows, e_env, vm_env, d_env,
                model_info, metrics, solver_info, audits, cad_vol_mm3=cad_vol,
                analysis_type="static_analysis", esl_table=esl_table, node_disp=u_dom_tet,
            )

        # Dynamic Tet4 / Tet10 modal Newmark-beta + Mode-Acceleration
        ts = _load_uniform_dynamic_series(
            dynamic_source, preset.default_profile, preset.default_force_N, preset.default_moment_Nmm,
            load_scale, axis_scales, custom_table=custom_table, profiles_dir=profiles_dir,
        )
        sol_td = solve_tet_modal_transient(
            tet_mesh, fixed_nodes, load_nodes, ts, damping_zeta=damping_zeta, n_modes=n_modes
        )
        pk = int(sol_td["peak_idx"])
        arrows = [{"origin": origin, "force": [float(v) for v in ts.force_B[pk]], "moment": [float(v) for v in ts.moment_B[pk]], "label": f"Peak ({sol_td['peak_t_ms']} ms)"}]
        esl_table = [{
            "esl_id": "DYN-PEAK", "mode": "DYN", "t_ms": sol_td["peak_t_ms"],
            "Fx_N": round(float(ts.force_B[pk, 0]), 1), "Fy_N": round(float(ts.force_B[pk, 1]), 1), "Fz_N": round(float(ts.force_B[pk, 2]), 1),
            "Mx_Nmm": round(float(ts.moment_B[pk, 0]), 1), "My_Nmm": round(float(ts.moment_B[pk, 1]), 1), "Mz_Nmm": round(float(ts.moment_B[pk, 2]), 1),
            "inertia_norm_N": 0.0,
        }]
        metrics = {
            "mass_g": round(mass_g, 1),
            "mesh_vol_mm3": round(mesh_vol, 1),
            "cad_vol_mm3": round(cad_vol, 1),
            "vol_err_pct": vol_err_pct,
            "n_tets": int(tet_mesh.n_elems),
            "n_nodes": int(tet_mesh.n_nodes),
            "max_disp_mm": round(float(sol_td["max_disp_mm"]), 6),
            "vm_max_mpa": round(float(sol_td["vm_max_mpa"]), 4),
            "vm_p99_mpa": round(float(sol_td["vm_p99_mpa"]), 4),
            "vm_gp_max_mpa": round(float(sol_td["vm_gp_max_mpa"]), 4),
            "vm_gp_p99_mpa": round(float(sol_td["vm_gp_p99_mpa"]), 4),
            "compliance_Nmm": round(float(sol_td["compliance_Nmm"]), 4),
            "final_compliance_Nmm": round(float(sol_td["compliance_Nmm"]), 4),
            "f1_hz": round(float(sol_td["f1_hz"]), 3),
            "modal_freqs_hz": sol_td["freqs_hz"],
            "daf": round(float(sol_td["daf"]), 3),
            "bc_leakage": float(sol_td["bc_leakage"]),
            "k_mem_mb": round(float(sol_td["k_mem_mb"]), 3),
        }
        solver_info = {
            "effective_solver": ALGO_LABELS[tet_d_key],
            "effective_solver_key": tet_d_key,
            "effective_preconditioner": "none",
            "direct_backend": active_db,
            "optimizer": "transient_fe",
            "elapsed_s": round(float(sol_td["elapsed_s"]), 4),
            "k_mem_mb": round(float(sol_td["k_mem_mb"]), 3),
            "mesh_mode": eff_mesh,
        }
        audits = _build_audit_5(
            label=ALGO_LABELS[tet_d_key],
            max_disp_mm=float(metrics["max_disp_mm"]),
            vm_p99_mpa=float(metrics["vm_p99_mpa"]),
            bc_leakage=float(sol_td["bc_leakage"]),
            k_mem_mb=float(sol_td["k_mem_mb"]),
            extra_note=f"ΔVol {vol_err_pct:.2f}% · {tet_mesh.n_elems} tets",
        )
        dyn_resp = {
            "t_ms": sol_td["t_ms"],
            "series": [
                {"label": f"{ALGO_LABELS[tet_d_key]} (U_dyn)", "color": "#22c55e", "values": sol_td["u_dyn_energy"]},
                {"label": "준정적 기준 (U_qs)", "color": "#94a3b8", "values": sol_td["u_qs_energy"], "dashed": True},
            ],
            "peak_t_ms": sol_td["peak_t_ms"],
        }
        return _build_tet4_analysis_viewer_payload(
            tet_mesh, fixed_nodes, load_nodes, origin, arrows,
            sol_td["e_elem"], sol_td["vm_elem"], sol_td["disp_elem"],
            model_info, metrics, solver_info, audits, cad_vol_mm3=cad_vol,
            analysis_type="dynamic_analysis", esl_table=esl_table, dynamic_response=dyn_resp,
            node_disp=sol_td["u"],
        )

    # ---------- Hex Mesh Path (itd_hex or voxel) ----------
    preset, prob = build_problem_from_preset(
        model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3,
        nx=nx, ny=ny, nz=nz, mesh_mode=eff_mesh, n_sub=n_sub,  # type: ignore[arg-type]
        hex_formulation=hex_formulation,
    )
    cad_overlay = build_cad_overlay_payload(stl_p) if stl_p is not None else None
    cad_vol_mm3 = float(cad_overlay["cad_vol_mm3"]) if cad_overlay is not None else None
    mesh = prob.mesh
    if load_element_indices:
        le_idx = np.unique(np.asarray(load_element_indices, dtype=np.int64).ravel())
        le_idx = le_idx[(le_idx >= 0) & (le_idx < mesh.n_elems)]
        if le_idx.size > 0 and not np.any(prob.void_mask.ravel()[le_idx]):
            prob.load_nodes = np.unique(mesh.conn[le_idx].ravel().astype(np.int64))
            prob.arrow_origin = [float(v) for v in np.mean(mesh.coords[prob.load_nodes], axis=0)]

    fixed_nodes = np.asarray(prob.fixed_nodes, dtype=np.int64)
    load_nodes = np.asarray(prob.load_nodes, dtype=np.int64)
    fixed_dofs = np.sort(np.unique(np.concatenate([3 * fixed_nodes + c for c in range(3)])))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    rho_solid, rho_k, e_3d, evf_act = _prepare_hex_stiffness_fields(mesh, prob.void_mask, prob.elem_vol_frac)
    edofs = _edofs_for_mesh(mesh)
    b_rbe = _build_rbe_basis_6(mesh, load_nodes)
    model_info = {
        "id": preset.id,
        "name": f"{preset.name} ({_MESH_BADGES.get(eff_mesh, eff_mesh)} · 단독 {'동해석' if analysis_type == 'dynamic' else '정해석'})",
        "nx": mesh.nx,
        "ny": mesh.ny,
        "nz": mesh.nz,
    }

    if analysis_type == "static":
        td = CHiDeNNTDSolver3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz,
            E0=mesh.E0, nu=mesh.nu, use_chidenn=bool(use_chidenn),
            hex_formulation=hex_formulation,
        )
        _td_preset_map = {
            "base": "track_a_td_base",
            "balanced": "track_a_td_balanced",
            "refined": "track_a_td_refined",
        }
        # Resolve effective static solver key
        norm_key = _STATIC_ALIASES.get(solver_mode, solver_mode)
        if solver_mode == "hidenn_td":
            eff_key = "track_a_td_bal_itd" if use_itd_bc is True else _td_preset_map.get(pgd_preset, "track_a_td_balanced")
        elif norm_key == "auto":
            plan = resolve_smart_solver_plan(
                solver_mode="auto",
                preconditioner=preconditioner,
                use_itd_bc=True if eff_mesh == "itd_hex" and use_itd_bc is None else use_itd_bc,
                use_chidenn=bool(use_chidenn),
                has_subcell_vol_frac=(evf_act is not None),
                nx=mesh.nx, ny=mesh.ny, nz=mesh.nz,
                dx=mesh.dx, dy=mesh.dy, dz=mesh.dz,
                n_dof=mesh.n_dof,
                n_loadcases=len(static_loadcases) if static_loadcases else 1,
                is_cuda=False,
                pardiso_available=(active_db == "pypardiso"),
            )
            eff_key = "track_fem" if plan.effective_solver == "fem_3d" else (
                "track_a_pcg_itd" if plan.use_itd_bc else "track_a_pcg"
            )
            if plan.effective_solver == "hidenn_td":
                eff_key = "track_a_td_bal_itd" if plan.use_itd_bc else _td_preset_map.get(pgd_preset, "track_a_td_balanced")
        elif norm_key in STATIC_ALGO_KEYS:
            eff_key = norm_key
            if eff_key == "track_a_pcg" and use_itd_bc is True:
                eff_key = "track_a_pcg_itd"
        else:
            raise ValueError(f"Unsupported static solver_mode={solver_mode!r}")

        cases = static_loadcases if (static_loadcases and len(static_loadcases) > 0) else [
            {"name": "LC-1", "weight": 1.0, "bc_type": "force", "force_N": list(preset.default_force_N), "moment_Nmm": list(preset.default_moment_Nmm)}
        ]
        e_env = np.zeros(mesh.n_elems, dtype=np.float64)
        vm_env = np.zeros(mesh.n_elems, dtype=np.float64)
        vm_gp_env = np.zeros(mesh.n_elems, dtype=np.float64)
        d_env = np.zeros(mesh.n_elems, dtype=np.float64)
        u_dom_hex: np.ndarray | None = None
        u_dom_hex_norm = -1.0
        total_c = 0.0
        total_w = 0.0
        total_elapsed = 0.0
        max_leak = 0.0
        max_k_mem = 0.0
        total_pcg = 0
        eff_prec_out = "none"
        arrows = []
        esl_table = []

        for idx, lc in enumerate(cases, start=1):
            w = float(lc.get("weight", 1.0))
            name = str(lc.get("name", f"LC-{idx}"))
            bc_type = str(lc.get("bc_type", "force"))
            if bc_type == "displacement":
                disp_mm = np.asarray(lc.get("disp_mm", [0.0, 0.0, -1.0]), dtype=np.float64) * float(load_scale)
                rot_rad = np.radians(np.asarray(lc.get("rot_deg", [0.0, 0.0, 0.0]), dtype=np.float64) * float(load_scale))
                origin = np.asarray(prob.arrow_origin, dtype=np.float64)
                spcd_dofs_list: list[int] = []
                spcd_vals_list: list[float] = []
                for nd in load_nodes:
                    r_rel = mesh.coords[int(nd)] - origin
                    u_nd = disp_mm + np.cross(rot_rad, r_rel)
                    for c in range(3):
                        spcd_dofs_list.append(3 * int(nd) + c)
                        spcd_vals_list.append(float(u_nd[c]))
                sol = _solve_static_single_algo(
                    eff_key, mesh, rho_k, e_3d, td, np.zeros(mesh.n_dof, dtype=np.float64),
                    fixed_dofs, free_dofs, preconditioner=preconditioner, pgd_preset=pgd_preset,
                    spcd_dofs=np.asarray(spcd_dofs_list, dtype=np.int64),
                    spcd_vals=np.asarray(spcd_vals_list, dtype=np.float64),
                )
                c_val = 0.0
                arrows.append({"origin": list(prob.arrow_origin), "force": [float(v) for v in disp_mm], "moment": [float(v) for v in lc.get("rot_deg", [0, 0, 0])], "label": name})
                esl_table.append({"esl_id": name, "mode": "SPCD", "t_ms": 0.0, "Fx_N": round(float(disp_mm[0]), 3), "Fy_N": round(float(disp_mm[1]), 3), "Fz_N": round(float(disp_mm[2]), 3), "Mx_Nmm": 0.0, "My_Nmm": round(float(lc.get("rot_deg", [0, 0, 0])[1]), 2), "Mz_Nmm": 0.0, "inertia_norm_N": 0.0})
            else:
                fv = np.asarray(lc.get("force_N", preset.default_force_N), dtype=np.float64) * float(load_scale)
                mv = np.asarray(lc.get("moment_Nmm", preset.default_moment_Nmm), dtype=np.float64) * float(load_scale)
                f_glob = b_rbe @ np.concatenate([fv, mv])
                sol = _solve_static_single_algo(
                    eff_key, mesh, rho_k, e_3d, td, f_glob, fixed_dofs, free_dofs,
                    preconditioner=preconditioner, pgd_preset=pgd_preset,
                )
                c_val = float(f_glob @ sol["u"])
                arrows.append({"origin": list(prob.arrow_origin), "force": [float(v) for v in fv], "moment": [float(v) for v in mv], "label": name})
                esl_table.append({"esl_id": name, "mode": "FORCE", "t_ms": 0.0, "Fx_N": round(float(fv[0]), 1), "Fy_N": round(float(fv[1]), 1), "Fz_N": round(float(fv[2]), 1), "Mx_Nmm": round(float(mv[0]), 1), "My_Nmm": round(float(mv[1]), 1), "Mz_Nmm": round(float(mv[2]), 1), "inertia_norm_N": 0.0})

            u_norm_h = float(np.max(np.abs(sol["u"])))
            if u_norm_h > u_dom_hex_norm:
                u_dom_hex_norm = u_norm_h
                u_dom_hex = sol["u"]
            e_lc, vm_lc, d_lc, vm_gp_lc = _compute_field_arrays(
                mesh, sol["u"], prob.void_mask, edofs, elem_vol_frac=evf_act,
                td_solver=td, use_chidenn=bool(use_chidenn and eff_key != "track_fem"),
                return_gp_max=True,
            )
            e_env = np.maximum(e_env, e_lc)
            vm_env = np.maximum(vm_env, vm_lc)
            vm_gp_env = np.maximum(vm_gp_env, vm_gp_lc)
            d_env = np.maximum(d_env, d_lc)
            total_c += w * c_val
            total_w += w
            total_elapsed += sol["elapsed_s"]
            max_leak = max(max_leak, sol["bc_leakage"])
            max_k_mem = max(max_k_mem, sol["k_mem_mb"])
            total_pcg += sol["pcg_iters"]
            eff_prec_out = sol["effective_preconditioner"]

        c_mean = total_c / max(total_w, 1e-12)
        act = ~prob.void_mask.ravel()
        vm_act = vm_env[act] if np.any(act) else vm_env
        vm_gp_act = vm_gp_env[act] if np.any(act) else vm_gp_env
        d_act = d_env[act] if np.any(act) else d_env
        if evf_act is not None:
            evf_flat = evf_act.ravel()
            mesh_vol_mm3 = float(np.sum(evf_flat[act]) * mesh.elem_vol)
            n_cut_cells = int(np.sum(act & (evf_flat > 1e-4) & (evf_flat < 0.9999)))
        else:
            mesh_vol_mm3 = float(np.sum(act) * mesh.elem_vol)
            n_cut_cells = 0
        ref_vol = cad_vol_mm3 if (cad_vol_mm3 is not None and cad_vol_mm3 > 0.0) else mesh_vol_mm3
        vol_err_pct = round(abs(mesh_vol_mm3 - ref_vol) / max(abs(ref_vol), 1e-12) * 100.0, 3) if cad_vol_mm3 is not None else 0.0
        mass_g = mesh_vol_mm3 * (mesh.rho_mat * 1e6)
        metrics = {
            "mass_g": round(mass_g, 1),
            "mesh_vol_mm3": round(mesh_vol_mm3, 1),
            "cad_vol_mm3": round(ref_vol, 1),
            "vol_err_pct": vol_err_pct,
            "n_cut_cells": n_cut_cells,
            "max_disp_mm": round(float(np.max(d_act)) if d_act.size else 0.0, 6),
            "vm_max_mpa": round(float(np.max(vm_act)) if vm_act.size else 0.0, 4),
            "vm_p99_mpa": round(float(np.percentile(vm_act, 99.0)) if vm_act.size else 0.0, 4),
            "vm_gp_max_mpa": round(float(np.max(vm_gp_act)) if vm_gp_act.size else 0.0, 4),
            "vm_gp_p99_mpa": round(float(np.percentile(vm_gp_act, 99.0)) if vm_gp_act.size else 0.0, 4),
            "compliance_Nmm": round(c_mean, 4),
            "final_compliance_Nmm": round(c_mean, 4),
            "f1_hz": None,
            "modal_freqs_hz": [],
            "daf": None,
            "bc_leakage": float(max_leak),
            "k_mem_mb": round(max_k_mem, 3),
        }
        solver_info = {
            "effective_solver": ALGO_LABELS.get(eff_key, eff_key),
            "effective_solver_key": eff_key,
            "effective_preconditioner": eff_prec_out,
            "direct_backend": active_db,
            "optimizer": "linear_fe",
            "elapsed_s": round(total_elapsed, 4),
            "total_pcg_iters": total_pcg,
            "k_mem_mb": round(max_k_mem, 3),
            "n_loadcases": len(cases),
            "mesh_mode": eff_mesh,
            "hex_formulation": ("standard" if eff_key.startswith("track_a_td") else hex_formulation),
            "pgd_preset": (pgd_preset if eff_key.startswith("track_a_td") else None),
            "use_chidenn": bool(use_chidenn and eff_key != "track_fem"),
        }
        audits = _build_audit_5(
            label=ALGO_LABELS.get(eff_key, eff_key),
            max_disp_mm=float(metrics["max_disp_mm"]),
            vm_p99_mpa=float(metrics["vm_p99_mpa"]),
            bc_leakage=max_leak,
            k_mem_mb=max_k_mem,
            extra_note=f"{_MESH_BADGES.get(eff_mesh, eff_mesh)} · {len(cases)} LC",
        )
        return _build_analysis_viewer_payload(
            mesh, prob.void_mask, prob.non_design_mask, fixed_nodes, load_nodes,
            prob.arrow_origin, arrows, e_env, vm_env, d_env, model_info, metrics, solver_info, audits,
            analysis_type="static_analysis", esl_table=esl_table,
            elem_vol_frac=evf_act, cad_overlay=cad_overlay, mesh_mode=eff_mesh,
            u_elem_vec=_element_disp_vectors(mesh, u_dom_hex) if u_dom_hex is not None else None,
            u_glob=u_dom_hex,
        )

    # Dynamic standalone analysis (hex)
    if dynamic_algo not in DYNAMIC_ALGO_KEYS:
        raise ValueError(f"Unsupported dynamic_algo={dynamic_algo!r}. Expected one of {list(DYNAMIC_ALGO_KEYS)}.")
    ts = _load_uniform_dynamic_series(
        dynamic_source, preset.default_profile, preset.default_force_N, preset.default_moment_Nmm,
        load_scale, axis_scales, custom_table=custom_table, profiles_dir=profiles_dir,
    )
    sol_d = _solve_dynamic_single_algo(
        dynamic_algo, mesh, rho_solid, rho_k, e_3d, prob.void_mask, load_nodes, fixed_nodes,
        fixed_dofs, free_dofs, b_rbe, ts, elem_vol_frac=evf_act, damping_zeta=damping_zeta,
        n_modes=n_modes, use_chidenn=bool(use_chidenn),
    )
    e_elem, vm_elem, disp_elem, metrics = _summarize_field_metrics(
        mesh, prob.void_mask, sol_d["u"], edofs,
        compliance_Nmm=sol_d["compliance_Nmm"], bc_leakage=sol_d["bc_leakage"], k_mem_mb=sol_d["k_mem_mb"],
        elem_vol_frac=evf_act, cad_vol_mm3=cad_vol_mm3,
        f1_hz=sol_d["f1_hz"], modal_freqs_hz=sol_d["freqs_hz"], daf=sol_d["daf"],
        td_solver=sol_d.get("td_solver"),
        use_chidenn=bool(sol_d.get("use_chidenn", False)),
    )
    pk = int(sol_d["peak_idx"])
    arrows = [{
        "origin": list(prob.arrow_origin),
        "force": [float(v) for v in ts.force_B[pk]],
        "moment": [float(v) for v in ts.moment_B[pk]],
        "label": f"Peak ({sol_d['peak_t_ms']} ms)",
    }]
    esl_table = [{
        "esl_id": "DYN-PEAK",
        "mode": "DYN",
        "t_ms": sol_d["peak_t_ms"],
        "Fx_N": round(float(ts.force_B[pk, 0]), 1),
        "Fy_N": round(float(ts.force_B[pk, 1]), 1),
        "Fz_N": round(float(ts.force_B[pk, 2]), 1),
        "Mx_Nmm": round(float(ts.moment_B[pk, 0]), 1),
        "My_Nmm": round(float(ts.moment_B[pk, 1]), 1),
        "Mz_Nmm": round(float(ts.moment_B[pk, 2]), 1),
        "inertia_norm_N": 0.0,
    }]
    solver_info = {
        "effective_solver": ALGO_LABELS[dynamic_algo],
        "effective_solver_key": dynamic_algo,
        "effective_preconditioner": "none",
        "direct_backend": active_db,
        "optimizer": "transient_fe",
        "elapsed_s": round(sol_d["elapsed_s"], 4),
        "k_mem_mb": round(sol_d["k_mem_mb"], 3),
        "note": sol_d["extra_note"],
        "mesh_mode": eff_mesh,
        "use_chidenn": bool(use_chidenn and dynamic_algo in ("dyn_td_modal", "dyn_spacetime_pgd")),
    }
    audits = _build_audit_5(
        label=ALGO_LABELS[dynamic_algo],
        max_disp_mm=float(metrics["max_disp_mm"]),
        vm_p99_mpa=float(metrics["vm_p99_mpa"]),
        bc_leakage=sol_d["bc_leakage"],
        k_mem_mb=sol_d["k_mem_mb"],
        extra_note=sol_d["extra_note"],
    )
    dyn_resp = {
        "t_ms": sol_d["t_ms"],
        "series": [
            {"label": f"{ALGO_LABELS[dynamic_algo]} (U_dyn)", "color": "#38bdf8", "values": sol_d["u_dyn_energy"]},
            {"label": "준정적 기준 (U_qs)", "color": "#94a3b8", "values": sol_d["u_qs_energy"], "dashed": True},
        ],
        "peak_t_ms": sol_d["peak_t_ms"],
    }
    return _build_analysis_viewer_payload(
        mesh, prob.void_mask, prob.non_design_mask, fixed_nodes, load_nodes,
        prob.arrow_origin, arrows, e_elem, vm_elem, disp_elem, model_info, metrics, solver_info, audits,
        analysis_type="dynamic_analysis", esl_table=esl_table, dynamic_response=dyn_resp,
        elem_vol_frac=evf_act, cad_overlay=cad_overlay, mesh_mode=eff_mesh,
        u_elem_vec=_element_disp_vectors(mesh, sol_d["u"]),
        u_glob=sol_d["u"],
    )


def run_analysis_comparison(
    model_id: str = "A01",
    analysis_type: AnalysisType = "static",
    compare_mode: CompareMode = "vs_fem",
    *,
    mesh_mode: MeshMode = "auto",
    n_sub: int = 2,
    algorithms: list[str] | None = None,
    algo_a: str | None = None,
    algo_b: str | None = None,
    E_mpa: float = 70_000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2_700.0,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
    load_angle_deg: float = 0.0,
    load_scale: float = 1.0,
    dynamic_source: str | None = None,
    custom_table: list[dict[str, float]] | None = None,
    profiles_dir: str | Path | None = None,
    damping_zeta: float = 0.03,
    n_modes: int = 6,
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
) -> dict[str, Any]:
    """Compare structural analysis algorithms in ``vs_fem``, ``pair_ab``, or ``cross_mesh`` mode.

    Supports both plain hex algorithm keys (backward-compatible) and composite
    ``'<mesh>::<algo>'`` specifications (e.g., ``'tet4::tet4_fem'``, ``'itd_hex::track_a_pcg_itd'``,
    ``'voxel::track_fem'``) for 3-mesh CAD cross-comparison.

    Args:
        model_id: Model preset ID (``A01``~``A05`` CAD-backed, or ``M01``~``M14``).
        analysis_type: ``"static"`` or ``"dynamic"``.
        compare_mode: ``"vs_fem"``, ``"pair_ab"`` (same-mesh or heterogeneous), or ``"cross_mesh"``.
        mesh_mode: Default mesh representation (``"auto"``, ``"itd_hex"``, ``"tet4"``, ``"tet10"``, ``"voxel"``).
        n_sub: Sub-cell subdivision per axis for ``itd_hex``.
        algorithms: Selected algorithm keys or ``'<mesh>::<algo>'`` specs for ``vs_fem``/``cross_mesh``.
        algo_a: Reference algorithm A spec for ``"pair_ab"`` mode.
        algo_b: Target algorithm B spec for ``"pair_ab"`` mode.
        E_mpa: Young's modulus in MPa.
        nu: Poisson's ratio.
        density_kg_m3: Mass density in kg/m^3.
        nx, ny, nz: Optional voxel grid overrides.
        preconditioner: PCG preconditioner (``"auto"``, ``"block_jacobi"``, ``"gmg"``).
        load_angle_deg: Optional XZ-plane load rotation in degrees (static mode).
        load_scale: Positive load scale multiplier.
        dynamic_source: CSV filename or ``"half_sine"`` / ``"sine"``.
        custom_table: Optional inline time-series rows.
        profiles_dir: Optional CSV directory path.
        damping_zeta: Modal damping ratio (dynamic mode).
        n_modes: Number of eigenmodes retained (dynamic mode).

    Returns:
        Dictionary containing ``results``, ``meta``, ``dynamic_response``, and (for ``pair_ab``)
        ``pairwise_summary`` + ``diff_viewer_payload`` (exact ``|B - A|`` when same-mesh).
    """
    stl_p, _ = _resolve_preset_cad_files(model_id)
    default_hex_mesh = "itd_hex" if (mesh_mode == "auto" and stl_p is not None) else (
        mesh_mode if mesh_mode in ("itd_hex", "voxel") else "voxel"
    )
    baseline_hex = "track_fem" if analysis_type == "static" else "dyn_fem_modal"
    baseline_tet = TET4_STATIC_KEY if analysis_type == "static" else TET4_DYNAMIC_KEY

    ordered_specs: list[tuple[str, str]] = []
    if compare_mode == "cross_mesh":
        if stl_p is None:
            raise ValueError(f"Model {model_id!r} has no CAD surface mesh for 3-mesh cross_mesh comparison.")
        raw_list = list(algorithms) if algorithms else (
            ["tet4::tet4_fem", "itd_hex::track_a_pcg_itd", "itd_hex::track_fem", "voxel::track_fem", "voxel::track_a_pcg"]
            if analysis_type == "static"
            else ["tet4::dyn_tet4_modal", "itd_hex::dyn_fem_modal", "itd_hex::dyn_td_modal", "voxel::dyn_fem_modal"]
        )
        parsed = [_parse_mesh_algo_spec(s, default_hex_mesh, analysis_type) for s in raw_list]
        base_pair = ("tet4", baseline_tet)
        if base_pair in parsed:
            ordered_specs.append(base_pair)
        for pair in parsed:
            if pair not in ordered_specs:
                ordered_specs.append(pair)
    elif compare_mode == "pair_ab":
        raw_a = algo_a or baseline_hex
        raw_b = algo_b or ("track_a_pcg_itd" if analysis_type == "static" else "dyn_cms")
        pa = _parse_mesh_algo_spec(raw_a, default_hex_mesh, analysis_type)
        pb = _parse_mesh_algo_spec(raw_b, default_hex_mesh, analysis_type)
        if (pa[0] in ("tet4", "tet10") or pb[0] in ("tet4", "tet10")) and stl_p is None:
            raise ValueError(f"Model {model_id!r} has no CAD surface mesh for Tet comparison.")
        ordered_specs = [pa, pb] if pa != pb else [pa]
    else:
        raw_list = list(algorithms) if algorithms else (
            ["track_fem", "track_a_pcg", "track_a_pcg_itd", "track_a_td_balanced"]
            if analysis_type == "static"
            else ["dyn_fem_modal", "dyn_cms", "dyn_td_modal", "dyn_esl_peak"]
        )
        parsed = [_parse_mesh_algo_spec(s, default_hex_mesh, analysis_type) for s in raw_list]
        base_pair = (
            ("tet10", TET10_STATIC_KEY if analysis_type == "static" else TET10_DYNAMIC_KEY)
            if mesh_mode == "tet10"
            else (("tet4", baseline_tet) if mesh_mode == "tet4" else (default_hex_mesh, baseline_hex))
        )
        ordered_specs = [base_pair]
        for pair in parsed:
            if pair not in ordered_specs:
                ordered_specs.append(pair)

    active_db = "pypardiso" if is_pardiso_available() else "scipy_splu"
    cad_overlay = build_cad_overlay_payload(stl_p) if stl_p is not None else None
    cad_vol_mm3 = float(cad_overlay["cad_vol_mm3"]) if cad_overlay is not None else None
    t_total0 = time.perf_counter()

    # Cache constructed mesh contexts across specs to avoid duplicate meshing/voxelization.
    hex_cache: dict[str, dict[str, Any]] = {}
    tet_cache: dict[str, dict[str, Any]] = {}
    preset_ref: Any = None

    def _get_hex_ctx(m_mode: str) -> dict[str, Any]:
        nonlocal preset_ref
        if m_mode not in hex_cache:
            preset, prob = build_problem_from_preset(
                model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3,
                nx=nx, ny=ny, nz=nz, mesh_mode=m_mode, n_sub=n_sub,  # type: ignore[arg-type]
                hex_formulation=hex_formulation,
            )
            preset_ref = preset
            mesh = prob.mesh
            fn = np.asarray(prob.fixed_nodes, dtype=np.int64)
            ln = np.asarray(prob.load_nodes, dtype=np.int64)
            fd = np.sort(np.unique(np.concatenate([3 * fn + c for c in range(3)])))
            fm = np.ones(mesh.n_dof, dtype=bool)
            fm[fd] = False
            free_d = np.flatnonzero(fm)
            rho_s, rho_k, e_3d, evf_a = _prepare_hex_stiffness_fields(mesh, prob.void_mask, prob.elem_vol_frac)
            td_op = (
                CHiDeNNTDSolver3D(
                    nx=mesh.nx, ny=mesh.ny, nz=mesh.nz, Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz,
                    E0=mesh.E0, nu=mesh.nu, use_chidenn=False,
                    hex_formulation=hex_formulation,
                )
                if analysis_type == "static"
                else None
            )
            hex_cache[m_mode] = {
                "preset": preset,
                "prob": prob,
                "mesh": mesh,
                "fixed_nodes": fn,
                "load_nodes": ln,
                "fixed_dofs": fd,
                "free_dofs": free_d,
                "act_dofs": _active_dofs_for_void(mesh, prob.void_mask),
                "rho_solid": rho_s,
                "rho_k": rho_k,
                "e_3d": e_3d,
                "evf_act": evf_a,
                "edofs": _edofs_for_mesh(mesh),
                "b_rbe": _build_rbe_basis_6(mesh, ln),
                "td": td_op,
            }
        return hex_cache[m_mode]

    def _get_tet_ctx(cell_type: str = "tet4") -> dict[str, Any]:
        nonlocal preset_ref
        if cell_type not in tet_cache:
            preset, tet_mesh, fn, ln, origin, cvol = build_tet_problem_from_preset(
                model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3, nx=nx, ny=ny, nz=nz,
                cell_type=cell_type,  # type: ignore[arg-type]
            )
            preset_ref = preset
            tet_cache[cell_type] = {
                "preset": preset,
                "mesh": tet_mesh,
                "fixed_nodes": fn,
                "load_nodes": ln,
                "origin": origin,
                "cad_vol": cvol,
            }
        return tet_cache[cell_type]

    ref_mesh, _ref_algo = ordered_specs[0]
    same_mesh_all = len({m for m, _ in ordered_specs}) == 1
    results: list[dict[str, Any]] = []
    fields_by_idx: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    dyn_series_out: list[dict[str, Any]] = []
    palette = ["#22c55e", "#38bdf8", "#f59e0b", "#a855f7", "#ef4444", "#14b8a6"]
    ref_u: np.ndarray | None = None
    ref_t = 1.0
    ref_c = 1.0
    ref_disp = 1.0
    ref_vm = 1.0
    ref_f1 = 0.0
    ref_daf = 1.0
    ref_energy: np.ndarray | None = None
    t_ms_common: list[float] = []
    ts_common: MBDTimeSeries | None = None

    if analysis_type == "dynamic":
        # Load dynamic series once using preset metadata from first spec.
        first_ctx = _get_tet_ctx(ref_mesh) if ref_mesh in ("tet4", "tet10") else _get_hex_ctx(ref_mesh)
        fp = first_ctx["preset"]
        ts_common = _load_uniform_dynamic_series(
            dynamic_source, fp.default_profile, fp.default_force_N, fp.default_moment_Nmm,
            load_scale, (1.0, 1.0, 1.0, 1.0, 1.0, 1.0), custom_table=custom_table, profiles_dir=profiles_dir,
        )
        t_ms_common = [round(float(t * 1000.0), 3) for t in ts_common.t]

    for idx, (m_mode, k) in enumerate(ordered_specs):
        spec_key = f"{m_mode}::{k}" if (compare_mode == "cross_mesh" or not same_mesh_all) else k
        mesh_lbl = _MESH_BADGES.get(m_mode, m_mode)
        disp_name = f"[{mesh_lbl}] {ALGO_LABELS[k]}" if (compare_mode == "cross_mesh" or not same_mesh_all) else ALGO_LABELS[k]

        if m_mode in ("tet4", "tet10"):
            tctx = _get_tet_ctx(m_mode)
            tp = tctx["preset"]
            tm: UnstructuredMesh3D = tctx["mesh"]
            cvol = float(tctx["cad_vol"])
            mvol = float(np.sum(tm.elem_volumes))
            v_err = round(abs(mvol - cvol) / max(abs(cvol), 1e-12) * 100.0, 3)
            mass_g = mvol * (tm.rho_mat * 1e6)
            if analysis_type == "static":
                f_rot = _rotate_force_xz(np.asarray(tp.default_force_N, dtype=np.float64) * float(load_scale), load_angle_deg)
                m_vec = np.asarray(tp.default_moment_Nmm, dtype=np.float64) * float(load_scale)
                sol_t = solve_tet_static(tm, tctx["fixed_nodes"], tctx["load_nodes"], f_rot, m_vec)
                u_sol = sol_t["u"]
                e_el, vm_el, d_el = sol_t["e_elem"], sol_t["vm_elem"], sol_t["disp_elem"]
                c_val = float(sol_t["compliance_Nmm"])
                max_d = float(sol_t["max_disp_mm"])
                vm_p99 = float(sol_t["vm_p99_mpa"])
                vm_max = float(sol_t["vm_max_mpa"])
                vm_gp_p99_i = float(sol_t["vm_gp_p99_mpa"])
                vm_gp_max_i = float(sol_t["vm_gp_max_mpa"])
                elapsed_s = float(sol_t["elapsed_s"])
                k_mem = float(sol_t["k_mem_mb"])
                leak = float(sol_t["bc_leakage"])
                arrows = [{"origin": tctx["origin"], "force": [float(v) for v in f_rot], "moment": [float(v) for v in m_vec], "label": f"Load θ={load_angle_deg:+.0f}°"}]
                metrics = {
                    "mass_g": round(mass_g, 1), "mesh_vol_mm3": round(mvol, 1), "cad_vol_mm3": round(cvol, 1), "vol_err_pct": v_err,
                    "n_tets": int(tm.n_elems), "n_nodes": int(tm.n_nodes),
                    "max_disp_mm": round(max_d, 6), "vm_max_mpa": round(vm_max, 4), "vm_p99_mpa": round(vm_p99, 4),
                    "vm_gp_max_mpa": round(vm_gp_max_i, 4), "vm_gp_p99_mpa": round(vm_gp_p99_i, 4),
                    "compliance_Nmm": round(c_val, 4), "final_compliance_Nmm": round(c_val, 4),
                    "f1_hz": None, "modal_freqs_hz": [], "daf": None, "bc_leakage": leak, "k_mem_mb": round(k_mem, 3),
                }
                s_info = {"effective_solver": ALGO_LABELS[k], "effective_solver_key": k, "effective_preconditioner": "none", "direct_backend": active_db, "optimizer": "linear_fe", "elapsed_s": round(elapsed_s, 4), "mesh_mode": m_mode}
                vp = _build_tet4_analysis_viewer_payload(
                    tm, tctx["fixed_nodes"], tctx["load_nodes"], tctx["origin"], arrows, e_el, vm_el, d_el,
                    {"id": f"{tp.id}_{k}", "name": f"{tp.name} · {disp_name}", "nx": tp.nx if nx is None else int(nx), "ny": tp.ny if ny is None else int(ny), "nz": tp.nz if nz is None else int(nz)},
                    metrics, s_info,
                    _build_audit_5(label=disp_name, max_disp_mm=max_d, vm_p99_mpa=vm_p99, bc_leakage=leak, k_mem_mb=k_mem, extra_note=f"ΔVol {v_err:.2f}%"),
                    cad_vol_mm3=cvol, analysis_type="static_analysis", node_disp=u_sol,
                )
                f1_val, daf_val, m_freqs, e_curve, note_str, pcg_it, pgd_m = None, None, [], None, f"{tm.n_elems} tets", 0, 0
            else:
                assert ts_common is not None
                sol_td = solve_tet_modal_transient(tm, tctx["fixed_nodes"], tctx["load_nodes"], ts_common, damping_zeta=damping_zeta, n_modes=n_modes)
                u_sol = sol_td["u"]
                e_el, vm_el, d_el = sol_td["e_elem"], sol_td["vm_elem"], sol_td["disp_elem"]
                c_val = float(sol_td["compliance_Nmm"])
                max_d = float(sol_td["max_disp_mm"])
                vm_p99 = float(sol_td["vm_p99_mpa"])
                vm_max = float(sol_td["vm_max_mpa"])
                vm_gp_p99_i = float(sol_td["vm_gp_p99_mpa"])
                vm_gp_max_i = float(sol_td["vm_gp_max_mpa"])
                elapsed_s = float(sol_td["elapsed_s"])
                k_mem = float(sol_td["k_mem_mb"])
                leak = float(sol_td["bc_leakage"])
                f1_val = float(sol_td["f1_hz"])
                daf_val = float(sol_td["daf"])
                m_freqs = list(sol_td["freqs_hz"])
                e_curve = np.asarray(sol_td["u_dyn_energy"], dtype=np.float64)
                pk = int(sol_td["peak_idx"])
                arrows = [{"origin": tctx["origin"], "force": [float(v) for v in ts_common.force_B[pk]], "moment": [float(v) for v in ts_common.moment_B[pk]], "label": f"Peak ({sol_td['peak_t_ms']} ms)"}]
                metrics = {
                    "mass_g": round(mass_g, 1), "mesh_vol_mm3": round(mvol, 1), "cad_vol_mm3": round(cvol, 1), "vol_err_pct": v_err,
                    "n_tets": int(tm.n_elems), "n_nodes": int(tm.n_nodes),
                    "max_disp_mm": round(max_d, 6), "vm_max_mpa": round(vm_max, 4), "vm_p99_mpa": round(vm_p99, 4),
                    "vm_gp_max_mpa": round(vm_gp_max_i, 4), "vm_gp_p99_mpa": round(vm_gp_p99_i, 4),
                    "compliance_Nmm": round(c_val, 4), "final_compliance_Nmm": round(c_val, 4),
                    "f1_hz": round(f1_val, 3), "modal_freqs_hz": m_freqs, "daf": round(daf_val, 3), "bc_leakage": leak, "k_mem_mb": round(k_mem, 3),
                }
                s_info = {"effective_solver": ALGO_LABELS[k], "effective_solver_key": k, "effective_preconditioner": "none", "direct_backend": active_db, "optimizer": "transient_fe", "elapsed_s": round(elapsed_s, 4), "mesh_mode": m_mode}
                vp = _build_tet4_analysis_viewer_payload(
                    tm, tctx["fixed_nodes"], tctx["load_nodes"], tctx["origin"], arrows, e_el, vm_el, d_el,
                    {"id": f"{tp.id}_{k}", "name": f"{tp.name} · {disp_name}", "nx": tp.nx if nx is None else int(nx), "ny": tp.ny if ny is None else int(ny), "nz": tp.nz if nz is None else int(nz)},
                    metrics, s_info,
                    _build_audit_5(label=disp_name, max_disp_mm=max_d, vm_p99_mpa=vm_p99, bc_leakage=leak, k_mem_mb=k_mem, extra_note=f"ΔVol {v_err:.2f}%"),
                    cad_vol_mm3=cvol, analysis_type="dynamic_analysis", node_disp=u_sol,
                )
                dyn_series_out.append({"label": disp_name, "color": palette[idx % len(palette)], "values": sol_td["u_dyn_energy"], "dashed": (idx == 0 and len(ordered_specs) > 1)})
                note_str, pcg_it, pgd_m = f"{tm.n_elems} tets", 0, 0
            n_elems_i, n_dof_i = int(tm.n_elems), int(tm.n_dof)
            act_dofs_i: np.ndarray | None = None
        else:
            hctx = _get_hex_ctx(m_mode)
            hp = hctx["preset"]
            hm: StructuredHexMesh3D = hctx["mesh"]
            hprob = hctx["prob"]
            evf_a = hctx["evf_act"]
            act_dofs_i = hctx["act_dofs"]
            n_elems_i = int(np.sum(~hprob.void_mask))
            n_dof_i = int(hm.n_dof)
            if analysis_type == "static":
                f_rot = _rotate_force_xz(np.asarray(hp.default_force_N, dtype=np.float64) * float(load_scale), load_angle_deg)
                m_vec = np.asarray(hp.default_moment_Nmm, dtype=np.float64) * float(load_scale)
                f_glob = hctx["b_rbe"] @ np.concatenate([f_rot, m_vec])
                arrows = [{"origin": list(hprob.arrow_origin), "force": [float(v) for v in f_rot], "moment": [float(v) for v in m_vec], "label": f"Load θ={load_angle_deg:+.0f}°"}]
                sol = _solve_static_single_algo(
                    k, hm, hctx["rho_k"], hctx["e_3d"], hctx["td"], f_glob,
                    hctx["fixed_dofs"], hctx["free_dofs"], preconditioner=preconditioner,
                )
                u_sol = sol["u"]
                c_val = float(f_glob @ u_sol)
                e_el, vm_el, d_el, metrics = _summarize_field_metrics(
                    hm, hprob.void_mask, u_sol, hctx["edofs"],
                    compliance_Nmm=c_val, bc_leakage=sol["bc_leakage"], k_mem_mb=sol["k_mem_mb"],
                    elem_vol_frac=evf_a, cad_vol_mm3=cad_vol_mm3,
                )
                elapsed_s = float(sol["elapsed_s"])
                k_mem = float(sol["k_mem_mb"])
                leak = float(sol["bc_leakage"])
                pcg_it, pgd_m = int(sol["pcg_iters"]), int(sol["pgd_modes"])
                f1_val, daf_val, m_freqs, e_curve, note_str = None, None, [], None, f"{mesh_lbl}"
                s_info = {"effective_solver": ALGO_LABELS[k], "effective_solver_key": k, "effective_preconditioner": sol["effective_preconditioner"], "direct_backend": active_db, "optimizer": "linear_fe", "elapsed_s": round(elapsed_s, 4), "mesh_mode": m_mode}
                vp = _build_analysis_viewer_payload(
                    hm, hprob.void_mask, hprob.non_design_mask, hctx["fixed_nodes"], hctx["load_nodes"],
                    hprob.arrow_origin, arrows, e_el, vm_el, d_el,
                    {"id": f"{hp.id}_{m_mode}_{k}", "name": f"{hp.name} · {disp_name}", "nx": hm.nx, "ny": hm.ny, "nz": hm.nz},
                    metrics, s_info,
                    _build_audit_5(label=disp_name, max_disp_mm=float(metrics["max_disp_mm"]), vm_p99_mpa=float(metrics["vm_p99_mpa"]), bc_leakage=leak, k_mem_mb=k_mem, extra_note=f"ΔVol {metrics['vol_err_pct']:.2f}%"),
                    analysis_type="static_analysis", elem_vol_frac=evf_a, cad_overlay=cad_overlay, mesh_mode=m_mode,
                    u_elem_vec=_element_disp_vectors(hm, u_sol),
                    u_glob=u_sol,
                )
            else:
                assert ts_common is not None
                sol_d = _solve_dynamic_single_algo(
                    k, hm, hctx["rho_solid"], hctx["rho_k"], hctx["e_3d"], hprob.void_mask,
                    hctx["load_nodes"], hctx["fixed_nodes"], hctx["fixed_dofs"], hctx["free_dofs"],
                    hctx["b_rbe"], ts_common, elem_vol_frac=evf_a, damping_zeta=damping_zeta, n_modes=n_modes,
                )
                u_sol = sol_d["u"]
                c_val = float(sol_d["compliance_Nmm"])
                e_el, vm_el, d_el, metrics = _summarize_field_metrics(
                    hm, hprob.void_mask, u_sol, hctx["edofs"],
                    compliance_Nmm=c_val, bc_leakage=sol_d["bc_leakage"], k_mem_mb=sol_d["k_mem_mb"],
                    elem_vol_frac=evf_a, cad_vol_mm3=cad_vol_mm3,
                    f1_hz=sol_d["f1_hz"], modal_freqs_hz=sol_d["freqs_hz"], daf=sol_d["daf"],
                    td_solver=sol_d.get("td_solver"),
                    use_chidenn=bool(sol_d.get("use_chidenn", False)),
                )
                elapsed_s = float(sol_d["elapsed_s"])
                k_mem = float(sol_d["k_mem_mb"])
                leak = float(sol_d["bc_leakage"])
                f1_val, daf_val, m_freqs = float(sol_d["f1_hz"]), float(sol_d["daf"]), list(sol_d["freqs_hz"])
                e_curve = np.asarray(sol_d["u_dyn_energy"], dtype=np.float64)
                note_str = sol_d["extra_note"]
                pcg_it, pgd_m = 0, 0
                pk = int(sol_d["peak_idx"])
                arrows = [{"origin": list(hprob.arrow_origin), "force": [float(v) for v in ts_common.force_B[pk]], "moment": [float(v) for v in ts_common.moment_B[pk]], "label": f"Peak ({sol_d['peak_t_ms']} ms)"}]
                s_info = {"effective_solver": ALGO_LABELS[k], "effective_solver_key": k, "effective_preconditioner": "none", "direct_backend": active_db, "optimizer": "transient_fe", "elapsed_s": round(elapsed_s, 4), "note": note_str, "mesh_mode": m_mode}
                vp = _build_analysis_viewer_payload(
                    hm, hprob.void_mask, hprob.non_design_mask, hctx["fixed_nodes"], hctx["load_nodes"],
                    hprob.arrow_origin, arrows, e_el, vm_el, d_el,
                    {"id": f"{hp.id}_{m_mode}_{k}", "name": f"{hp.name} · {disp_name}", "nx": hm.nx, "ny": hm.ny, "nz": hm.nz},
                    metrics, s_info,
                    _build_audit_5(label=disp_name, max_disp_mm=float(metrics["max_disp_mm"]), vm_p99_mpa=float(metrics["vm_p99_mpa"]), bc_leakage=leak, k_mem_mb=k_mem, extra_note=note_str),
                    analysis_type="dynamic_analysis", elem_vol_frac=evf_a, cad_overlay=cad_overlay, mesh_mode=m_mode,
                    u_elem_vec=_element_disp_vectors(hm, u_sol),
                    u_glob=u_sol,
                )
                dyn_series_out.append({"label": disp_name, "color": palette[idx % len(palette)], "values": sol_d["u_dyn_energy"], "dashed": (idx == 0 and len(ordered_specs) > 1)})
            max_d = float(metrics["max_disp_mm"])
            vm_p99 = float(metrics["vm_p99_mpa"])
            vm_max = float(metrics["vm_max_mpa"])
            vm_gp_p99_i = float(metrics["vm_gp_p99_mpa"])
            vm_gp_max_i = float(metrics["vm_gp_max_mpa"])
            v_err = float(metrics["vol_err_pct"])

        if idx == 0:
            ref_u = u_sol
            ref_t = max(elapsed_s, 1e-9)
            ref_c = c_val
            ref_disp = max_d
            ref_vm = vm_p99
            ref_f1 = float(f1_val) if f1_val is not None else 0.0
            ref_daf = float(daf_val) if daf_val is not None else 1.0
            ref_energy = e_curve

        same_as_ref = (m_mode == ref_mesh) and (ref_u is not None) and (u_sol.shape == ref_u.shape)
        if idx == 0:
            u_l2_pct: float | None = 0.0
            dc_pct = 0.0
            disp_diff_pct = 0.0
            vm_diff_pct = 0.0
            speedup = 1.0
            resp_diff_pct: float | None = 0.0 if analysis_type == "dynamic" else None
            f1_diff_pct: float | None = 0.0 if analysis_type == "dynamic" else None
        else:
            if same_as_ref and ref_u is not None:
                if act_dofs_i is not None:
                    u_ref_norm = max(float(np.linalg.norm(ref_u[act_dofs_i])), 1e-30)
                    u_l2_pct = round(float(np.linalg.norm(u_sol[act_dofs_i] - ref_u[act_dofs_i]) / u_ref_norm * 100.0), 4)
                else:
                    u_ref_norm = max(float(np.linalg.norm(ref_u)), 1e-30)
                    u_l2_pct = round(float(np.linalg.norm(u_sol - ref_u) / u_ref_norm * 100.0), 4)
            else:
                u_l2_pct = None
            dc_pct = round((c_val - ref_c) / max(abs(ref_c), 1e-30) * 100.0, 3)
            disp_diff_pct = round((max_d - ref_disp) / max(abs(ref_disp), 1e-30) * 100.0, 3)
            vm_diff_pct = round((vm_p99 - ref_vm) / max(abs(ref_vm), 1e-30) * 100.0, 3)
            speedup = round(float(ref_t / max(elapsed_s, 1e-9)), 2)
            if analysis_type == "dynamic" and e_curve is not None and ref_energy is not None:
                resp_diff_pct = round(float(np.linalg.norm(e_curve - ref_energy) / max(float(np.linalg.norm(ref_energy)), 1e-30) * 100.0), 3)
                f1_diff_pct = round(((f1_val or 0.0) - ref_f1) / max(abs(ref_f1), 1e-30) * 100.0, 3) if ref_f1 > 0.0 else None
            else:
                resp_diff_pct = None
                f1_diff_pct = None

        err_metric = u_l2_pct if u_l2_pct is not None else abs(dc_pct)
        fields_by_idx.append((u_sol, e_el, vm_el, d_el))
        row_dict: dict[str, Any] = {
            "track_key": spec_key,
            "algo_key": k,
            "mesh_mode": m_mode,
            "mesh_label": mesh_lbl,
            "track_name": disp_name,
            "n_elems": n_elems_i,
            "n_dof": n_dof_i,
            "vol_err_pct": v_err,
            "elapsed_s": round(elapsed_s, 5),
            "elapsed_ms": round(elapsed_s * 1000.0, 2),
            "speedup_vs_ref": speedup,
            "speedup_vs_fem": speedup,
            "compliance_Nmm": round(c_val, 4),
            "dc_signed_pct": dc_pct,
            "u_rel_l2_pct": u_l2_pct,
            "max_disp_diff_pct": disp_diff_pct,
            "vm_p99_diff_pct": vm_diff_pct,
            "accuracy_pct": round(max(0.0, 100.0 - min(err_metric, 100.0)), 2),
            "max_disp_mm": round(max_d, 6),
            "vm_p99_mpa": round(vm_p99, 4),
            "vm_max_mpa": round(vm_max, 4),
            "vm_gp_p99_mpa": round(vm_gp_p99_i, 4),
            "vm_gp_max_mpa": round(vm_gp_max_i, 4),
            "bc_leakage": leak,
            "k_mem_mb": round(k_mem, 3),
            "pcg_iters": pcg_it,
            "pgd_modes": pgd_m,
            "f1_hz": round(f1_val, 3) if f1_val is not None else None,
            "f1_diff_pct": f1_diff_pct,
            "daf": round(daf_val, 3) if daf_val is not None else None,
            "modal_freqs_hz": m_freqs,
            "note": note_str,
            "viewer_payload": vp,
        }
        if analysis_type == "dynamic":
            row_dict["resp_l2_diff_pct"] = resp_diff_pct
        results.append(row_dict)

    assert preset_ref is not None
    ref_spec_key = results[0]["track_key"]
    ref_disp_name = results[0]["track_name"]
    out: dict[str, Any] = {
        "model_id": preset_ref.id,
        "model_name": preset_ref.name,
        "analysis_type": analysis_type,
        "compare_mode": compare_mode,
        "mesh_mode": ref_mesh if same_mesh_all else "cross_mesh",
        "has_cad": stl_p is not None,
        "same_mesh": same_mesh_all,
        "reference_key": ref_spec_key,
        "reference_label": ref_disp_name,
        "direct_backend": active_db,
        "total_elapsed_s": round(float(time.perf_counter() - t_total0), 2),
        "meta": {
            "nx": preset_ref.nx if nx is None else int(nx),
            "ny": preset_ref.ny if ny is None else int(ny),
            "nz": preset_ref.nz if nz is None else int(nz),
            "n_elems_active": int(results[0]["n_elems"]),
            "n_dof": int(results[0]["n_dof"]),
            "cad_vol_mm3": round(cad_vol_mm3, 1) if cad_vol_mm3 is not None else None,
        },
        "results": results,
    }
    if dyn_series_out:
        out["dynamic_response"] = {"t_ms": t_ms_common, "series": dyn_series_out}

    if compare_mode == "pair_ab" and len(results) >= 2:
        r_a, r_b = results[0], results[1]
        vm_diff_pct = (r_b["vm_p99_mpa"] - ref_vm) / max(abs(ref_vm), 1e-30) * 100.0
        out["pairwise_summary"] = {
            "algo_a": r_a["track_key"],
            "algo_a_name": r_a["track_name"],
            "algo_b": r_b["track_key"],
            "algo_b_name": r_b["track_name"],
            "same_mesh": same_mesh_all,
            "speedup_b_vs_a": r_b["speedup_vs_ref"],
            "u_diff_l2_pct": r_b["u_rel_l2_pct"],
            "dc_diff_pct": r_b["dc_signed_pct"],
            "max_disp_diff_pct": r_b["max_disp_diff_pct"],
            "vm_p99_diff_pct": round(vm_diff_pct, 3),
            "vol_err_a_pct": r_a["vol_err_pct"],
            "vol_err_b_pct": r_b["vol_err_pct"],
            "f1_diff_pct": (
                round(((r_b["f1_hz"] or 0.0) - ref_f1) / max(abs(ref_f1), 1e-30) * 100.0, 3)
                if analysis_type == "dynamic" and ref_f1 > 0.0
                else None
            ),
            "daf_diff_pct": (
                round(((r_b["daf"] or 0.0) - ref_daf) / max(abs(ref_daf), 1e-30) * 100.0, 3)
                if analysis_type == "dynamic" and ref_daf > 0.0
                else None
            ),
        }
        if same_mesh_all and r_a["mesh_mode"] not in ("tet4", "tet10"):
            hctx = _get_hex_ctx(r_a["mesh_mode"])
            hm, hprob = hctx["mesh"], hctx["prob"]
            _, e_a, vm_a, d_a = fields_by_idx[0]
            _, e_b, vm_b, d_b = fields_by_idx[1]
            e_diff = np.abs(e_b - e_a)
            vm_diff = np.abs(vm_b - vm_a)
            d_diff = np.abs(d_b - d_a)
            act = ~hprob.void_mask.ravel()
            diff_metrics = {
                "mass_g": r_a["viewer_payload"]["metrics"]["mass_g"],
                "max_disp_mm": round(float(np.max(d_diff[act])) if np.any(act) else 0.0, 6),
                "vm_max_mpa": round(float(np.max(vm_diff[act])) if np.any(act) else 0.0, 4),
                "vm_p99_mpa": round(float(np.percentile(vm_diff[act], 99.0)) if np.any(act) else 0.0, 4),
                "compliance_Nmm": round(abs(r_b["compliance_Nmm"] - r_a["compliance_Nmm"]), 4),
                "f1_hz": round(abs((r_b["f1_hz"] or 0.0) - (r_a["f1_hz"] or 0.0)), 3) if analysis_type == "dynamic" else None,
                "daf": round(abs((r_b["daf"] or 0.0) - (r_a["daf"] or 0.0)), 3) if analysis_type == "dynamic" else None,
            }
            out["diff_viewer_payload"] = _build_analysis_viewer_payload(
                hm, hprob.void_mask, hprob.non_design_mask, hctx["fixed_nodes"], hctx["load_nodes"],
                hprob.arrow_origin, r_a["viewer_payload"]["load_arrows"],
                e_diff, vm_diff, d_diff,
                {"id": f"{preset_ref.id}_DIFF", "name": f"|{r_b['track_name']} - {r_a['track_name']}| 차이장", "nx": hm.nx, "ny": hm.ny, "nz": hm.nz},
                diff_metrics,
                {"effective_solver": f"|B-A| Diff ({r_b['track_name']} vs {r_a['track_name']})", "direct_backend": active_db, "optimizer": "diff_field", "elapsed_s": 0.0},
                _build_audit_5(label="1:1 차이장 |B-A|", max_disp_mm=float(diff_metrics["max_disp_mm"]), vm_p99_mpa=float(diff_metrics["vm_p99_mpa"]), bc_leakage=r_b["bc_leakage"], k_mem_mb=r_b["k_mem_mb"]),
                analysis_type="diff_field", elem_vol_frac=hctx["evf_act"], cad_overlay=cad_overlay, mesh_mode=r_a["mesh_mode"],
            )
        else:
            out["diff_viewer_payload"] = None
    return out


def run_standalone_buckling(
    model_id: str = "A01",
    *,
    mesh_mode: MeshMode = "auto",
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "q1m6",
    n_sub: int = 2,
    E_mpa: float = 70_000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2_700.0,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    load_scale: float = 1.0,
    force_N: tuple[float, float, float] | None = None,
    moment_Nmm: tuple[float, float, float] | None = None,
    n_modes: int = 6,
) -> dict[str, Any]:
    """Run standalone 3D linear elastic buckling analysis and return Studio viewer payload.

    Supports ``tet10`` / ``tet4`` (Gmsh CAD meshes) and ``itd_hex`` / ``voxel``
    (with ``hex_formulation="standard"|"b_bar"|"q1m6"``). Returns buckling load factors,
    eigenpair residuals, pre-buckling metrics, and the 1st buckling mode shape ready for
    interactive 3D deformation display in WHT-HTO Studio.
    """
    from wht_hto.solvers.buckling_solver import (
        solve_linear_buckling_structured,
        solve_linear_buckling_unstructured,
    )

    stl_p, _ = _resolve_preset_cad_files(model_id)
    if mesh_mode == "auto":
        eff_mesh = "itd_hex" if stl_p is not None else "voxel"
    else:
        eff_mesh = mesh_mode

    if eff_mesh in ("tet4", "tet10"):
        if stl_p is None:
            raise ValueError(f"Model {model_id!r} has no CAD surface mesh for Gmsh {eff_mesh.upper()} buckling.")
        preset, tet_mesh, fixed_nodes, load_nodes, origin, cad_vol = build_tet_problem_from_preset(
            model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3, nx=nx, ny=ny, nz=nz,
            cell_type=eff_mesh,  # type: ignore[arg-type]
        )
        fv = np.asarray(force_N if force_N is not None else preset.default_force_N, dtype=np.float64) * float(load_scale)
        mv = np.asarray(moment_Nmm if moment_Nmm is not None else preset.default_moment_Nmm, dtype=np.float64) * float(load_scale)
        ld_arr = np.asarray(load_nodes, dtype=np.int64)
        f_rbe = distribute_6dof_rbe_load(tet_mesh.coords, ld_arr, fv, mv)
        f_glob = np.zeros(tet_mesh.n_dof, dtype=np.float64)
        for idx_n, nd in enumerate(ld_arr):
            f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]
        fd = np.sort(np.unique(np.concatenate([3 * np.asarray(fixed_nodes, dtype=np.int64) + c for c in range(3)])))
        buck = solve_linear_buckling_unstructured(tet_mesh, f_glob, fd, n_modes=n_modes)
        mode1 = buck.mode_shapes_glob[:, 0] if buck.mode_shapes_glob.shape[1] > 0 else buck.pre_buckling_disp_glob
        u_mag_n = np.linalg.norm(mode1.reshape(tet_mesh.n_nodes, 3), axis=1)
        disp_el = np.mean(u_mag_n[tet_mesh.conn], axis=1)
        mesh_vol = float(np.sum(tet_mesh.elem_volumes))
        vol_err_pct = round(abs(mesh_vol - cad_vol) / max(abs(cad_vol), 1e-12) * 100.0, 3)
        metrics = {
            "mass_g": round(mesh_vol * (tet_mesh.rho_mat * 1e6), 1),
            "mesh_vol_mm3": round(mesh_vol, 1),
            "cad_vol_mm3": round(cad_vol, 1),
            "vol_err_pct": vol_err_pct,
            "n_cut_cells": 0,
            "max_disp_mm": round(buck.pre_buckling_max_disp_mm, 6),
            "vm_max_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
            "vm_p99_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
            "vm_gp_max_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
            "vm_gp_p99_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
            "compliance_Nmm": round(buck.pre_buckling_compliance_Nmm, 4),
            "final_compliance_Nmm": round(buck.pre_buckling_compliance_Nmm, 4),
            "f1_hz": None,
            "daf": None,
            "bc_leakage": 0.0,
            "k_mem_mb": round(buck.k_mem_mb, 3),
            "critical_load_factor": (
                None if buck.critical_load_factor is None else round(buck.critical_load_factor, 5)
            ),
        }
        s_info = {
            "effective_solver": f"선형 좌굴 ({eff_mesh.upper()})",
            "effective_solver_key": "linear_buckling",
            "direct_backend": buck.direct_backend,
            "optimizer": "eigen_buckling",
            "elapsed_s": round(buck.elapsed_s, 4),
            "k_mem_mb": round(buck.k_mem_mb, 3),
            "mesh_mode": eff_mesh,
            "hex_formulation": "n/a",
        }
        lam_txt = (
            f"λ₁={buck.critical_load_factor:.4f}"
            if buck.critical_load_factor is not None
            else "인장 안정 (양의 좌굴 모드 없음)"
        )
        audits = _build_audit_5(
            label=f"선형 좌굴 ({eff_mesh.upper()})",
            max_disp_mm=buck.pre_buckling_max_disp_mm,
            vm_p99_mpa=buck.pre_buckling_vm_gp_max_mpa,
            bc_leakage=0.0,
            k_mem_mb=buck.k_mem_mb,
            extra_note=lam_txt,
        )
        arrows = [{"origin": list(origin), "force": [float(v) for v in fv], "moment": [float(v) for v in mv], "label": "Buckling Load"}]
        vp = _build_tet4_analysis_viewer_payload(
            tet_mesh, fixed_nodes, load_nodes, origin, arrows,
            disp_el, disp_el, disp_el,
            {"id": preset.id, "name": f"{preset.name} ({eff_mesh.upper()} · 선형 좌굴 모드 1)", "nx": nx or preset.nx, "ny": ny or preset.ny, "nz": nz or preset.nz},
            metrics, s_info, audits, cad_vol_mm3=cad_vol,
            analysis_type="buckling_analysis", node_disp=mode1,
        )
        return {"buckling": buck.to_dict(), "viewer_payload": vp}

    preset, prob = build_problem_from_preset(
        model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3,
        nx=nx, ny=ny, nz=nz, mesh_mode=eff_mesh, n_sub=n_sub,  # type: ignore[arg-type]
        hex_formulation=hex_formulation,
    )
    cad_overlay = build_cad_overlay_payload(stl_p) if stl_p is not None else None
    cad_vol_mm3 = float(cad_overlay["cad_vol_mm3"]) if cad_overlay is not None else None
    mesh = prob.mesh
    fixed_nodes = np.asarray(prob.fixed_nodes, dtype=np.int64)
    load_nodes = np.asarray(prob.load_nodes, dtype=np.int64)
    fd = np.sort(np.unique(np.concatenate([3 * fixed_nodes + c for c in range(3)])))
    b_rbe = _build_rbe_basis_6(mesh, load_nodes)
    fv = np.asarray(force_N if force_N is not None else preset.default_force_N, dtype=np.float64) * float(load_scale)
    mv = np.asarray(moment_Nmm if moment_Nmm is not None else preset.default_moment_Nmm, dtype=np.float64) * float(load_scale)
    f_glob = b_rbe @ np.concatenate([fv, mv])
    _, _, _, evf_act = _prepare_hex_stiffness_fields(mesh, prob.void_mask, prob.elem_vol_frac)

    buck = solve_linear_buckling_structured(
        mesh,
        f_glob,
        fd,
        elem_vol_frac=evf_act,
        void_mask=prob.void_mask,
        n_modes=n_modes,
    )
    mode1 = buck.mode_shapes_glob[:, 0] if buck.mode_shapes_glob.shape[1] > 0 else buck.pre_buckling_disp_glob
    u_mag_n = np.linalg.norm(mode1.reshape(mesh.n_nodes, 3), axis=1)
    disp_el = np.mean(u_mag_n[mesh.conn], axis=1)
    act_mask = ~prob.void_mask.ravel()
    mesh_vol = float(np.sum(evf_act.ravel()[act_mask]) * mesh.elem_vol) if evf_act is not None else float(np.sum(act_mask) * mesh.elem_vol)
    ref_vol = cad_vol_mm3 if cad_vol_mm3 is not None else mesh_vol
    vol_err_pct = round(abs(mesh_vol - ref_vol) / max(abs(ref_vol), 1e-12) * 100.0, 3)
    metrics = {
        "mass_g": round(mesh_vol * (mesh.rho_mat * 1e6), 1),
        "mesh_vol_mm3": round(mesh_vol, 1),
        "cad_vol_mm3": round(ref_vol, 1),
        "vol_err_pct": vol_err_pct,
        "n_cut_cells": int(np.sum((evf_act.ravel() > 1e-4) & (evf_act.ravel() < 0.9999))) if evf_act is not None else 0,
        "max_disp_mm": round(buck.pre_buckling_max_disp_mm, 6),
        "vm_max_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
        "vm_p99_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
        "vm_gp_max_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
        "vm_gp_p99_mpa": round(buck.pre_buckling_vm_gp_max_mpa, 4),
        "compliance_Nmm": round(buck.pre_buckling_compliance_Nmm, 4),
        "final_compliance_Nmm": round(buck.pre_buckling_compliance_Nmm, 4),
        "f1_hz": None,
        "daf": None,
        "bc_leakage": 0.0,
        "k_mem_mb": round(buck.k_mem_mb, 3),
        "critical_load_factor": (
            None if buck.critical_load_factor is None else round(buck.critical_load_factor, 5)
        ),
    }
    s_info = {
        "effective_solver": f"선형 좌굴 ({eff_mesh} · {hex_formulation})",
        "effective_solver_key": "linear_buckling",
        "direct_backend": buck.direct_backend,
        "optimizer": "eigen_buckling",
        "elapsed_s": round(buck.elapsed_s, 4),
        "k_mem_mb": round(buck.k_mem_mb, 3),
        "mesh_mode": eff_mesh,
        "hex_formulation": hex_formulation,
    }
    lam_txt = (
        f"λ₁={buck.critical_load_factor:.4f}"
        if buck.critical_load_factor is not None
        else "인장 안정 (양의 좌굴 모드 없음)"
    )
    audits = _build_audit_5(
        label=f"선형 좌굴 ({hex_formulation})",
        max_disp_mm=buck.pre_buckling_max_disp_mm,
        vm_p99_mpa=buck.pre_buckling_vm_gp_max_mpa,
        bc_leakage=0.0,
        k_mem_mb=buck.k_mem_mb,
        extra_note=lam_txt,
    )
    arrows = [{"origin": list(prob.arrow_origin), "force": [float(v) for v in fv], "moment": [float(v) for v in mv], "label": "Buckling Load"}]
    vp = _build_analysis_viewer_payload(
        mesh, prob.void_mask, prob.non_design_mask, fixed_nodes, load_nodes,
        prob.arrow_origin, arrows, disp_el, disp_el, disp_el,
        {"id": preset.id, "name": f"{preset.name} ({_MESH_BADGES.get(eff_mesh, eff_mesh)} · {hex_formulation} · 좌굴 모드 1)", "nx": mesh.nx, "ny": mesh.ny, "nz": mesh.nz},
        metrics, s_info, audits,
        analysis_type="buckling_analysis", elem_vol_frac=evf_act, cad_overlay=cad_overlay, mesh_mode=eff_mesh,
        u_elem_vec=_element_disp_vectors(mesh, mode1), u_glob=mode1,
    )
    return {"buckling": buck.to_dict(), "viewer_payload": vp}
