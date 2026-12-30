"""Open-Source Gmsh Conforming Tet4 Mesher, Boundary Surface Extractor & Tet4 Static/Modal Solver.

Provides runtime conforming 3D ``tet4`` meshing from any closed CAD surface mesh (``.stl``/``.obj``)
using the open-source **Gmsh** library (GPLv2+, thread-safe via ``_GMSH_LOCK`` and
``interruptible=False``), plus boundary triangle extraction for Three.js surface rendering and
exact static/modal/Newmark-beta solves via ``HiDeNNFEMSolver3D``.

All computations execute strictly in FP64 using the ``mm - N - s - MPa - tonne`` unit system.
"""
from __future__ import annotations

import struct
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import gmsh
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, eigsh

from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.solvers.direct_solver import factorize_sparse, is_pardiso_available
from wht_hto.solvers.hidenn_fem_solver import _TET10_DN_GP4, HiDeNNFEMSolver3D

_GMSH_LOCK = threading.Lock()

# Canonical tet4/tet10 outward faces: (v0, v1, v2, opp_vertex)
_TET_FACE_DEFS: tuple[tuple[int, int, int, int], ...] = (
    (0, 2, 1, 3),
    (0, 1, 3, 2),
    (1, 2, 3, 0),
    (0, 3, 2, 1),
)
# Canonical tet10 edge midnode lookup: sorted corner pair -> local node index
_TET10_EDGE_MID: dict[tuple[int, int], int] = {
    (0, 1): 4,
    (1, 2): 5,
    (0, 2): 6,
    (0, 3): 7,
    (1, 3): 8,
    (2, 3): 9,
}


def compute_surface_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute enclosed volume (``mm^3``) of an outward-oriented closed triangle mesh via divergence theorem.

    Args:
        vertices: Vertex coordinates ``(n_verts, 3)`` in FP64.
        faces: Zero-based triangle indices ``(n_faces, 3)`` in ``int64``.

    Returns:
        Absolute enclosed volume in cubic millimeters.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    t_xyz = verts[tris]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", t_xyz[:, 0], np.cross(t_xyz[:, 1], t_xyz[:, 2])))) / 6.0
    return abs(signed_vol)


def _write_temp_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Serialize a closed triangle surface mesh to IEEE Binary STL format for Gmsh merging.

    Args:
        path: Output STL file path.
        vertices: Vertex coordinates ``(n_verts, 3)`` in FP64.
        faces: Zero-based triangle indices ``(n_faces, 3)`` in ``int64``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    t_xyz = verts[tris]
    v0 = t_xyz[:, 0, :]
    v1 = t_xyz[:, 1, :]
    v2 = t_xyz[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-18, normals / np.maximum(norms, 1e-18), 0.0)
    header = b"WHT-HTO binary STL for Gmsh Tet4".ljust(80, b"\x00")
    with open(path, "wb") as f:
        f.write(struct.pack("<80sI", header, int(tris.shape[0])))
        f.writelines(
            struct.pack(
                "<12fH",
                float(normals[i, 0]),
                float(normals[i, 1]),
                float(normals[i, 2]),
                float(v0[i, 0]),
                float(v0[i, 1]),
                float(v0[i, 2]),
                float(v1[i, 0]),
                float(v1[i, 1]),
                float(v1[i, 2]),
                float(v2[i, 0]),
                float(v2[i, 1]),
                float(v2[i, 2]),
                0,
            )
            for i in range(tris.shape[0])
        )


def generate_tet4_from_surface_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_h: float | None = None,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
    optimize_netgen: bool = False,
    stl_path: str | Path | None = None,
) -> UnstructuredMesh3D:
    """Generate a conforming FP64 ``tet4`` volume mesh from a closed CAD surface using open-source Gmsh.

    Uses ``gmsh.initialize(interruptible=False)`` guarded by a module-level lock so it executes
    safely from FastAPI worker threads. All tetrahedra are compacted to referenced nodes and
    oriented to strictly positive signed volume.

    Args:
        vertices: Closed surface mesh vertices ``(n_verts, 3)`` in FP64.
        faces: Triangle indices ``(n_faces, 3)`` in ``int64``.
        target_h: Optional characteristic element edge length (mm). Auto-estimated if ``None``.
        E0: Young's modulus (MPa).
        nu: Poisson's ratio.
        rho_mat: Mass density (``tonne/mm^3``).
        optimize_netgen: Run Gmsh's Netgen 3D mesh optimizer when ``True``.
        stl_path: Optional path to an existing closed STL file to merge directly (skips temp STL write).

    Returns:
        Positively oriented conforming ``UnstructuredMesh3D(cell_type="tet4")``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("Expected vertices (n_verts, 3) and faces (n_faces, 3).")

    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    h = float(target_h) if target_h is not None else float(np.cbrt(np.prod(span)) / 6.0)
    h = max(h, float(np.min(span)) / 24.0)

    with _GMSH_LOCK:
        we_initialized = False
        try:
            if not gmsh.isInitialized():
                gmsh.initialize(argv=["gmsh", "-v", "0"], interruptible=False)
                we_initialized = True
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.clear()
            gmsh.model.add("wht_hto_tet4")

            if stl_path is not None and Path(stl_path).exists():
                gmsh.merge(str(Path(stl_path).resolve()))
                _mesh_loaded_stl_in_gmsh(h, optimize_netgen=optimize_netgen)
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_stl = Path(tmp_dir) / "input_surface.stl"
                    _write_temp_binary_stl(tmp_stl, verts, tris)
                    gmsh.merge(str(tmp_stl))
                    _mesh_loaded_stl_in_gmsh(h, optimize_netgen=optimize_netgen)

            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(4)
        finally:
            if gmsh.isInitialized():
                gmsh.clear()
                if we_initialized:
                    gmsh.finalize()

    if elem_tags.size == 0 or elem_node_tags.size == 0:
        raise ValueError("Gmsh produced zero Tet4 volume elements.")

    tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(tags_arr)
    tags_sorted = tags_arr[order]
    coords_sorted = coords_arr[order]

    raw_conn_tags = np.asarray(elem_node_tags, dtype=np.int64).reshape(-1, 4)
    raw_conn = np.searchsorted(tags_sorted, raw_conn_tags)

    t_xyz = coords_sorted[raw_conn]
    d1 = t_xyz[:, 1] - t_xyz[:, 0]
    d2 = t_xyz[:, 2] - t_xyz[:, 0]
    d3 = t_xyz[:, 3] - t_xyz[:, 0]
    det = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    valid = np.abs(det) > 1e-18
    if not np.any(valid):
        raise ValueError("All Gmsh Tet4 elements were degenerate (|det| <= 1e-18).")
    conn = raw_conn[valid].copy()
    det = det[valid]

    neg_mask = det < 0.0
    if np.any(neg_mask):
        tmp = conn[neg_mask, 1].copy()
        conn[neg_mask, 1] = conn[neg_mask, 2]
        conn[neg_mask, 2] = tmp

    used_nodes, inv = np.unique(conn.ravel(), return_inverse=True)
    new_coords = coords_sorted[used_nodes].astype(np.float64, copy=False)
    new_conn = inv.reshape(-1, 4).astype(np.int64, copy=False)
    return UnstructuredMesh3D(
        coords=new_coords,
        conn=new_conn,
        cell_type="tet4",
        E0=float(E0),
        nu=float(nu),
        rho_mat=float(rho_mat),
    )


def _repair_curved_tet10_jacobians(coords: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Straighten midnodes only on elements whose curved 4-GP Jacobian is non-positive.

    Args:
        coords: Nodal coordinates ``(n_nodes, 3)`` (modified copy returned).
        conn: Canonical positively oriented ``tet10`` connectivity ``(n_elems, 10)``.

    Returns:
        Updated FP64 coordinates guaranteed to have positive 4-GP determinants on valid elements.
    """
    out = coords.copy()
    edge_pairs = ((0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9))
    for _ in range(3):
        bad_elems: list[int] = []
        for e in range(conn.shape[0]):
            xe = out[conn[e]]
            min_dj = min(float(np.linalg.det(dn @ xe)) for dn in _TET10_DN_GP4)
            if not np.isfinite(min_dj) or min_dj <= 1e-18:
                bad_elems.append(e)
        if not bad_elems:
            break
        for e in bad_elems:
            row = conn[e]
            for a, b, m in edge_pairs:
                out[row[m]] = 0.5 * (out[row[a]] + out[row[b]])
    return out


def generate_tet10_from_surface_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_h: float | None = None,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
    optimize_netgen: bool = False,
    stl_path: str | Path | None = None,
) -> UnstructuredMesh3D:
    """Generate a conforming quadratic ``tet10`` mesh (canonical Kratos/VTK order) via open-source Gmsh.

    Calls ``gmsh.model.mesh.setOrder(2)`` after 3D Delaunay generation, extracts element type ``11``,
    converts Gmsh edge midnode ordering to canonical Kratos ``3D10N`` / VTK ``24`` order (swapping
    ``8 <-> 9``), repairs negative orientation by swapping ``(1<->2, 4<->6, 8<->9)`` together, and
    guards all 4 Hammer-Stroud Gauss-point Jacobians.

    Args:
        vertices: Closed surface mesh vertices ``(n_verts, 3)`` in FP64.
        faces: Triangle indices ``(n_faces, 3)`` in ``int64``.
        target_h: Optional characteristic element edge length (mm). Auto-estimated if ``None``.
        E0: Young's modulus (MPa).
        nu: Poisson's ratio.
        rho_mat: Mass density (``tonne/mm^3``).
        optimize_netgen: Run Gmsh's Netgen 3D mesh optimizer when ``True``.
        stl_path: Optional path to an existing closed STL file to merge directly.

    Returns:
        Positively oriented conforming ``UnstructuredMesh3D(cell_type="tet10")``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("Expected vertices (n_verts, 3) and faces (n_faces, 3).")

    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    h = float(target_h) if target_h is not None else float(np.cbrt(np.prod(span)) / 5.0)
    h = max(h, float(np.min(span)) / 24.0)

    with _GMSH_LOCK:
        we_initialized = False
        try:
            if not gmsh.isInitialized():
                gmsh.initialize(argv=["gmsh", "-v", "0"], interruptible=False)
                we_initialized = True
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.clear()
            gmsh.model.add("wht_hto_tet10")

            if stl_path is not None and Path(stl_path).exists():
                gmsh.merge(str(Path(stl_path).resolve()))
                _mesh_loaded_stl_in_gmsh(h, optimize_netgen=optimize_netgen)
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_stl = Path(tmp_dir) / "input_surface.stl"
                    _write_temp_binary_stl(tmp_stl, verts, tris)
                    gmsh.merge(str(tmp_stl))
                    _mesh_loaded_stl_in_gmsh(h, optimize_netgen=optimize_netgen)

            gmsh.model.mesh.setOrder(2)
            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(11)
        finally:
            if gmsh.isInitialized():
                gmsh.clear()
                if we_initialized:
                    gmsh.finalize()

    if elem_tags.size == 0 or elem_node_tags.size == 0:
        raise ValueError("Gmsh produced zero Tet10 volume elements.")

    tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(tags_arr)
    tags_sorted = tags_arr[order]
    coords_sorted = coords_arr[order]

    raw_conn_tags = np.asarray(elem_node_tags, dtype=np.int64).reshape(-1, 10)
    raw_conn = np.searchsorted(tags_sorted, raw_conn_tags)
    # Gmsh type 11 orders midnodes 8=(2,3), 9=(1,3); swap to canonical Kratos 3D10N / VTK 24 order.
    raw_conn[:, [8, 9]] = raw_conn[:, [9, 8]]

    t_xyz = coords_sorted[raw_conn[:, :4]]
    d1 = t_xyz[:, 1] - t_xyz[:, 0]
    d2 = t_xyz[:, 2] - t_xyz[:, 0]
    d3 = t_xyz[:, 3] - t_xyz[:, 0]
    det = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    valid = np.abs(det) > 1e-18
    if not np.any(valid):
        raise ValueError("All Gmsh Tet10 elements were degenerate (|det| <= 1e-18).")
    conn = raw_conn[valid].copy()
    det = det[valid]

    neg_mask = det < 0.0
    if np.any(neg_mask):
        # Swap corners 1<->2 AND linked midnodes 4<->6 ((0,1)<->(0,2)) and 8<->9 ((1,3)<->(2,3)).
        conn[neg_mask, 1], conn[neg_mask, 2] = conn[neg_mask, 2].copy(), conn[neg_mask, 1].copy()
        conn[neg_mask, 4], conn[neg_mask, 6] = conn[neg_mask, 6].copy(), conn[neg_mask, 4].copy()
        conn[neg_mask, 8], conn[neg_mask, 9] = conn[neg_mask, 9].copy(), conn[neg_mask, 8].copy()

    used_nodes, inv = np.unique(conn.ravel(), return_inverse=True)
    new_coords = coords_sorted[used_nodes].astype(np.float64, copy=False)
    new_conn = inv.reshape(-1, 10).astype(np.int64, copy=False)
    new_coords = _repair_curved_tet10_jacobians(new_coords, new_conn)
    return UnstructuredMesh3D(
        coords=new_coords,
        conn=new_conn,
        cell_type="tet10",
        E0=float(E0),
        nu=float(nu),
        rho_mat=float(rho_mat),
    )


def _mesh_loaded_stl_in_gmsh(h: float, *, optimize_netgen: bool = False) -> None:
    """Create a closed volume from merged STL surface entities and generate a 3D Tet4 mesh."""
    surfs = [tag for _, tag in gmsh.model.getEntities(2)]
    if not surfs:
        raise ValueError("Merged STL contains no 2D surface entities in Gmsh.")
    loop = gmsh.model.geo.addSurfaceLoop(surfs)
    gmsh.model.geo.addVolume([loop])
    gmsh.model.geo.synchronize()

    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", float(h))
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", float(0.35 * h))
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.model.mesh.generate(3)
    if optimize_netgen:
        gmsh.model.mesh.optimize("Netgen")


def extract_tet_boundary_surface(
    mesh: UnstructuredMesh3D,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract outward-oriented boundary triangles and parent tetrahedron indices from ``tet4`` or ``tet10``.

    For ``tet10``, each exterior quadratic triangular face is subdivided into 4 conforming
    sub-triangles using its 3 edge midnodes so curved geometry and quadratic deformations render accurately.

    Args:
        mesh: Source ``UnstructuredMesh3D`` with ``cell_type`` in ``("tet4", "tet10")``.

    Returns:
        Tuple ``(boundary_faces, parent_elem_idx)`` with shapes ``(n_bf, 3)`` and ``(n_bf,)``.
    """
    if mesh.cell_type not in ("tet4", "tet10"):
        raise ValueError(f"Expected tet4 or tet10 mesh, got {mesh.cell_type!r}.")
    is_t10 = mesh.cell_type == "tet10"
    face_counts: Counter[tuple[int, int, int]] = Counter()
    face_meta: dict[tuple[int, int, int], tuple[tuple[int, int, int], int, int, tuple[int, int, int]]] = {}
    for e_idx, tet in enumerate(mesh.conn):
        for a, b, c, opp_i in _TET_FACE_DEFS:
            tri = (int(tet[a]), int(tet[b]), int(tet[c]))
            key = tuple(sorted(tri))
            face_counts[key] += 1  # type: ignore[index]
            if is_t10:
                m01 = int(tet[_TET10_EDGE_MID[(min(a, b), max(a, b))]])
                m12 = int(tet[_TET10_EDGE_MID[(min(b, c), max(b, c))]])
                m20 = int(tet[_TET10_EDGE_MID[(min(c, a), max(c, a))]])
                mids = (m01, m12, m20)
            else:
                mids = (-1, -1, -1)
            face_meta[key] = (tri, int(tet[opp_i]), e_idx, mids)  # type: ignore[index]

    bnd_faces: list[tuple[int, int, int]] = []
    parents: list[int] = []
    coords = mesh.coords
    for key, cnt in face_counts.items():
        if cnt != 1:
            continue
        (i0, i1, i2), i_opp, e_idx, (m01, m12, m20) = face_meta[key]
        p0, p1, p2, po = coords[i0], coords[i1], coords[i2], coords[i_opp]
        n = np.cross(p1 - p0, p2 - p0)
        out_ref = (p0 + p1 + p2) / 3.0 - po
        if float(np.dot(n, out_ref)) < 0.0:
            v0, v1, v2 = i0, i2, i1
            e01, e12, e20 = m20, m12, m01
        else:
            v0, v1, v2 = i0, i1, i2
            e01, e12, e20 = m01, m12, m20
        if is_t10:
            bnd_faces.extend(
                [
                    (v0, e01, e20),
                    (e01, v1, e12),
                    (e20, e12, v2),
                    (e01, e12, e20),
                ]
            )
            parents.extend([e_idx, e_idx, e_idx, e_idx])
        else:
            bnd_faces.append((v0, v1, v2))
            parents.append(e_idx)

    return np.asarray(bnd_faces, dtype=np.int64), np.asarray(parents, dtype=np.int64)


def extract_tet4_boundary_surface(
    mesh: UnstructuredMesh3D,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper around :func:`extract_tet_boundary_surface`."""
    return extract_tet_boundary_surface(mesh)


def build_tet_surface_payload(
    mesh: UnstructuredMesh3D,
    *,
    bnd_faces: np.ndarray | None = None,
    parent_elems: np.ndarray | None = None,
    fixed_nodes: np.ndarray | None = None,
    load_nodes: np.ndarray | None = None,
    face_vm: np.ndarray | None = None,
    face_disp: np.ndarray | None = None,
    face_val: np.ndarray | None = None,
    node_disp: np.ndarray | None = None,
    cad_vol_mm3: float | None = None,
) -> dict[str, Any]:
    """Serialize a ``tet4`` or ``tet10`` boundary surface into a compact JSON payload for Three.js rendering.

    Args:
        mesh: Source ``UnstructuredMesh3D`` with ``cell_type`` in ``("tet4", "tet10")``.
        bnd_faces: Optional pre-extracted outward boundary triangles ``(n_bf, 3)``.
        parent_elems: Optional parent tetrahedron index for each boundary face.
        fixed_nodes: Optional fixed boundary node indices for role coloring.
        load_nodes: Optional loaded boundary node indices for role coloring.
        face_vm: Optional von Mises stress values per boundary face.
        face_disp: Optional displacement magnitude values per boundary face.
        face_val: Optional strain energy values per boundary face.
        node_disp: Optional nodal displacement vector ``(3 * n_nodes,)`` or ``(n_nodes, 3)`` in mm.
        cad_vol_mm3: Optional exact CAD surface volume in ``mm^3``.

    Returns:
        Compact dictionary consumable by ``CAEViewer3D.renderSurfaceMesh``.
    """
    if bnd_faces is None or parent_elems is None:
        bnd_faces, parent_elems = extract_tet_boundary_surface(mesh)
    mesh_vol = float(np.sum(mesh.elem_volumes))
    vol_err_pct = (
        round(abs(mesh_vol - cad_vol_mm3) / max(abs(cad_vol_mm3), 1e-12) * 100.0, 3)
        if cad_vol_mm3 is not None and cad_vol_mm3 > 0.0
        else 0.0
    )

    fix_set = {int(x) for x in fixed_nodes} if fixed_nodes is not None else set()
    ld_set = {int(x) for x in load_nodes} if load_nodes is not None else set()
    face_roles: list[int] = []
    # 0=design, 2=bc, 3=load
    for f in bnd_faces:
        if int(f[0]) in ld_set and int(f[1]) in ld_set and int(f[2]) in ld_set:
            face_roles.append(3)
        elif int(f[0]) in fix_set and int(f[1]) in fix_set and int(f[2]) in fix_set:
            face_roles.append(2)
        else:
            face_roles.append(0)

    out: dict[str, Any] = {
        "cell_type": mesh.cell_type,
        "n_tets": int(mesh.n_elems),
        "n_nodes": int(mesh.n_nodes),
        "n_bnd_faces": int(bnd_faces.shape[0]),
        "vertices": [round(float(v), 3) for v in mesh.coords.ravel()],
        "faces": [int(i) for i in bnd_faces.ravel()],
        "face_roles": face_roles,
        "mesh_vol_mm3": round(mesh_vol, 1),
        "cad_vol_mm3": round(float(cad_vol_mm3), 1) if cad_vol_mm3 is not None else round(mesh_vol, 1),
        "vol_err_pct": vol_err_pct,
    }
    if face_vm is not None:
        vm_max = max(float(np.max(face_vm)) if face_vm.size else 1.0, 1e-18)
        out["face_vm_norm"] = [round(float(v / vm_max), 4) for v in face_vm]
    if face_disp is not None:
        d_max = max(float(np.max(face_disp)) if face_disp.size else 1.0, 1e-18)
        out["face_disp_norm"] = [round(float(v / d_max), 4) for v in face_disp]
    if face_val is not None:
        v_max = max(float(np.max(face_val)) if face_val.size else 1.0, 1e-18)
        out["face_val_norm"] = [round(float(v / v_max), 4) for v in face_val]
    if node_disp is not None:
        nd_arr = np.asarray(node_disp, dtype=np.float64).reshape(mesh.n_nodes, 3)
        out["node_disp"] = [
            0.0 if abs(float(v)) < 1e-18 else float(f"{float(v):.5g}")
            for v in nd_arr.ravel()
        ]
    return out


def build_tet4_surface_payload(
    mesh: UnstructuredMesh3D,
    *,
    bnd_faces: np.ndarray | None = None,
    parent_elems: np.ndarray | None = None,
    fixed_nodes: np.ndarray | None = None,
    load_nodes: np.ndarray | None = None,
    face_vm: np.ndarray | None = None,
    face_disp: np.ndarray | None = None,
    face_val: np.ndarray | None = None,
    node_disp: np.ndarray | None = None,
    cad_vol_mm3: float | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper around :func:`build_tet_surface_payload`."""
    return build_tet_surface_payload(
        mesh,
        bnd_faces=bnd_faces,
        parent_elems=parent_elems,
        fixed_nodes=fixed_nodes,
        load_nodes=load_nodes,
        face_vm=face_vm,
        face_disp=face_disp,
        face_val=face_val,
        node_disp=node_disp,
        cad_vol_mm3=cad_vol_mm3,
    )


def solve_tet_static(
    mesh: UnstructuredMesh3D,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    force_vec: np.ndarray,
    moment_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve linear static elasticity on a conforming ``tet4`` or ``tet10`` mesh via ``HiDeNNFEMSolver3D``."""
    fd = np.sort(np.unique(np.concatenate([3 * np.asarray(fixed_nodes, dtype=np.int64) + c for c in range(3)])))
    m_vec = np.zeros(3, dtype=np.float64) if moment_vec is None else np.asarray(moment_vec, dtype=np.float64)
    ld_arr = np.asarray(load_nodes, dtype=np.int64)
    f_rbe = distribute_6dof_rbe_load(mesh.coords, ld_arr, np.asarray(force_vec, dtype=np.float64), m_vec)
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    for idx_n, nd in enumerate(ld_arr):
        f_glob[3 * int(nd) : 3 * int(nd) + 3] += f_rbe[idx_n]

    solver = HiDeNNFEMSolver3D(mesh, fd, e_min_ratio=1e-6, penal=1.0)
    rho_one = np.ones(mesh.n_elems, dtype=np.float64)
    t0 = time.perf_counter()
    k_glob = solver.assemble_K(rho_one)
    k_ff = k_glob[solver.free_dofs][:, solver.free_dofs].tocsc()
    u = np.zeros(mesh.n_dof, dtype=np.float64)
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        u[solver.free_dofs] = fac.solve(f_glob[solver.free_dofs])
    elapsed = float(time.perf_counter() - t0)
    k_mem_mb = float(k_ff.data.nbytes + k_ff.indices.nbytes + k_ff.indptr.nbytes) / (1024.0**2)
    vm = solver.compute_element_von_mises(rho_one, u)
    vm_gp_max_el, _ = solver.compute_element_von_mises_gp(rho_one, u)
    ue = u[solver.edofs]
    ce = np.einsum("ei,eij,ej->e", ue, solver.Ke_unit_list, ue) * mesh.E0
    u_mag_n = np.linalg.norm(u.reshape(mesh.n_nodes, 3), axis=1)
    disp_elem = np.mean(u_mag_n[mesh.conn], axis=1)
    return {
        "u": u,
        "f_glob": f_glob,
        "vm_elem": vm,
        "vm_gp_max_elem": vm_gp_max_el,
        "e_elem": np.maximum(ce, 0.0),
        "disp_elem": disp_elem,
        "compliance_Nmm": float(f_glob @ u),
        "max_disp_mm": float(np.max(u_mag_n)),
        "vm_p99_mpa": float(np.percentile(vm, 99.0)) if vm.size else 0.0,
        "vm_max_mpa": float(np.max(vm)) if vm.size else 0.0,
        "vm_gp_p99_mpa": float(np.percentile(vm_gp_max_el, 99.0)) if vm_gp_max_el.size else 0.0,
        "vm_gp_max_mpa": float(np.max(vm_gp_max_el)) if vm_gp_max_el.size else 0.0,
        "bc_leakage": float(np.max(np.abs(u[fd]))) if fd.size else 0.0,
        "k_mem_mb": k_mem_mb,
        "elapsed_s": elapsed,
        "direct_backend": "pypardiso" if is_pardiso_available() else "scipy_splu",
    }


def solve_tet4_static(
    mesh: UnstructuredMesh3D,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    force_vec: np.ndarray,
    moment_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper around :func:`solve_tet_static`."""
    return solve_tet_static(mesh, fixed_nodes, load_nodes, force_vec, moment_vec)


def solve_tet_modal_transient(
    mesh: UnstructuredMesh3D,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    ts: MBDTimeSeries,
    *,
    damping_zeta: float = 0.03,
    n_modes: int = 6,
) -> dict[str, Any]:
    """Solve eigenmodes and Newmark-beta transient with Mode-Acceleration residual correction.

    Uses lumped mass for ``tet4`` and strictly SPD Keast-11 consistent mass for ``tet10``
    (avoiding negative corner lumped masses on quadratic tetrahedra). Reuses the already-open
    stiffness factorization to add exact static flexibility via Mode-Acceleration:

        u_peak = K^-1 f(t_peak) + Phi (q_dyn(t_peak) - q_qs(t_peak))
    """
    fd = np.sort(np.unique(np.concatenate([3 * np.asarray(fixed_nodes, dtype=np.int64) + c for c in range(3)])))
    ld_arr = np.asarray(load_nodes, dtype=np.int64)
    solver = HiDeNNFEMSolver3D(mesh, fd, e_min_ratio=1e-6, penal=1.0)
    rho_one = np.ones(mesh.n_elems, dtype=np.float64)

    use_consistent = mesh.cell_type == "tet10"
    if use_consistent:
        m_full = solver.assemble_consistent_M(rho_one)
        m_mat = m_full[solver.free_dofs][:, solver.free_dofs].tocsc()
    else:
        m_elem = mesh.rho_mat * mesh.elem_volumes
        m_node = np.zeros(mesh.n_nodes, dtype=np.float64)
        np.add.at(m_node, mesh.conn.ravel(), np.repeat(0.25 * m_elem, 4))
        m_vec = np.repeat(m_node, 3)
        m_f = np.maximum(m_vec[solver.free_dofs], 1e-18)
        m_mat = diags(m_f, format="csc")

    b_rbe = np.zeros((mesh.n_dof, 6), dtype=np.float64)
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

    loads_6 = np.hstack([ts.force_B, ts.moment_B])
    dt = float(np.median(np.diff(ts.t)))
    t0 = time.perf_counter()
    k_glob = solver.assemble_K(rho_one)
    k_ff = k_glob[solver.free_dofs][:, solver.free_dofs].tocsc()
    k_mem_mb = float(k_ff.data.nbytes + k_ff.indices.nbytes + k_ff.indptr.nbytes) / (1024.0**2)
    k_keep = max(1, min(int(n_modes), solver.free_dofs.size - 2))
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        op_inv = LinearOperator((solver.free_dofs.size, solver.free_dofs.size), matvec=fac.solve, dtype=np.float64)
        evals, evecs_f = eigsh(k_ff, k=k_keep, M=m_mat, sigma=0.0, OPinv=op_inv, which="LM")
        order = np.argsort(np.real(evals))
        evals = np.maximum(np.real(evals[order]), 1e-12)
        omegas = np.sqrt(evals)
        phi_full = np.zeros((mesh.n_dof, len(omegas)), dtype=np.float64)
        for k in range(len(omegas)):
            v = np.real(evecs_f[:, order[k]])
            mv_prod = m_mat @ v
            phi_full[solver.free_dofs, k] = v / float(np.sqrt(max(float(v @ mv_prod), 1e-30)))
        p_modal = (phi_full.T @ b_rbe) @ loads_6.T
        q_dyn, q_qs, u_dyn_energy = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
        u_qs_energy = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
        peak_idx = int(np.argmax(u_dyn_energy))
        # Mode-Acceleration static residual correction (reuses open K_ff factorization)
        f_at_peak = b_rbe @ loads_6[peak_idx]
        u_stat_f = fac.solve(f_at_peak[solver.free_dofs])
        u_peak = np.zeros(mesh.n_dof, dtype=np.float64)
        u_peak[solver.free_dofs] = u_stat_f + (phi_full[solver.free_dofs, :] @ (q_dyn[:, peak_idx] - q_qs[:, peak_idx]))
    elapsed = float(time.perf_counter() - t0)

    vm = solver.compute_element_von_mises(rho_one, u_peak)
    vm_gp_max_el, _ = solver.compute_element_von_mises_gp(rho_one, u_peak)
    ue = u_peak[solver.edofs]
    ce = np.einsum("ei,eij,ej->e", ue, solver.Ke_unit_list, ue) * mesh.E0
    u_mag_n = np.linalg.norm(u_peak.reshape(mesh.n_nodes, 3), axis=1)
    disp_elem = np.mean(u_mag_n[mesh.conn], axis=1)
    freqs_hz = [round(float(w / (2.0 * np.pi)), 3) for w in omegas]
    daf = float(np.sqrt(max(float(np.max(u_dyn_energy)), 0.0) / max(float(np.max(u_qs_energy)), 1e-30)))
    return {
        "u": u_peak,
        "vm_elem": vm,
        "vm_gp_max_elem": vm_gp_max_el,
        "e_elem": np.maximum(ce, 0.0),
        "disp_elem": disp_elem,
        "compliance_Nmm": float(f_at_peak @ u_peak),
        "max_disp_mm": float(np.max(u_mag_n)),
        "vm_p99_mpa": float(np.percentile(vm, 99.0)) if vm.size else 0.0,
        "vm_max_mpa": float(np.max(vm)) if vm.size else 0.0,
        "vm_gp_p99_mpa": float(np.percentile(vm_gp_max_el, 99.0)) if vm_gp_max_el.size else 0.0,
        "vm_gp_max_mpa": float(np.max(vm_gp_max_el)) if vm_gp_max_el.size else 0.0,
        "bc_leakage": float(np.max(np.abs(u_peak[fd]))) if fd.size else 0.0,
        "f1_hz": float(freqs_hz[0]) if freqs_hz else 0.0,
        "freqs_hz": freqs_hz,
        "daf": daf,
        "peak_idx": peak_idx,
        "peak_t_ms": round(float(ts.t[peak_idx] * 1000.0), 3),
        "t_ms": [round(float(t * 1000.0), 3) for t in ts.t],
        "u_dyn_energy": [round(float(v), 5) for v in u_dyn_energy],
        "u_qs_energy": [round(float(v), 5) for v in u_qs_energy],
        "k_mem_mb": k_mem_mb,
        "elapsed_s": elapsed,
        "direct_backend": "pypardiso" if is_pardiso_available() else "scipy_splu",
    }


def solve_tet4_modal_transient(
    mesh: UnstructuredMesh3D,
    fixed_nodes: np.ndarray,
    load_nodes: np.ndarray,
    ts: MBDTimeSeries,
    *,
    damping_zeta: float = 0.03,
    n_modes: int = 6,
) -> dict[str, Any]:
    """Backward-compatible wrapper around :func:`solve_tet_modal_transient`."""
    return solve_tet_modal_transient(
        mesh, fixed_nodes, load_nodes, ts, damping_zeta=damping_zeta, n_modes=n_modes
    )
