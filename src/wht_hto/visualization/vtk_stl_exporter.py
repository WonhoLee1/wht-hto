"""ParaView Legacy VTK and watertight CAD STL exporter for structured 3D topology fields."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def export_structured_vtk(
    path: str | Path,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    cell_fields: dict[str, np.ndarray],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    lines = [
        "# vtk DataFile Version 3.0",
        "WHT-HTO Structured Grid",
        "ASCII",
        "DATASET RECTILINEAR_GRID",
        f"DIMENSIONS {len(xs)} {len(ys)} {len(zs)}",
        f"X_COORDINATES {len(xs)} double",
        " ".join(f"{v:.6f}" for v in xs),
        f"Y_COORDINATES {len(ys)} double",
        " ".join(f"{v:.6f}" for v in ys),
        f"Z_COORDINATES {len(zs)} double",
        " ".join(f"{v:.6f}" for v in zs),
        f"CELL_DATA {nx * ny * nz}",
    ]
    for name, arr in cell_fields.items():
        # VTK rectilinear cell ordering is Fortran (x fastest, then y, then z)
        vals = np.asarray(arr, dtype=np.float64).reshape(nx, ny, nz).ravel(order="F")
        lines.append(f"SCALARS {name} double 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(f"{v:.6e}" for v in vals)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _taubin_smooth_vertices(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    smooth_iters: int,
    taubin_lambda: float,
    taubin_mu: float,
) -> np.ndarray:
    """Apply volume-preserving Taubin (1995) Laplacian smoothing using sparse vertex adjacency."""
    n_v = vertices.shape[0]
    if n_v == 0 or triangles.shape[0] == 0 or smooth_iters <= 0:
        return vertices

    e01 = triangles[:, [0, 1]]
    e12 = triangles[:, [1, 2]]
    e20 = triangles[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    # Symmetrize and deduplicate undirected vertex edges
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(rows.shape[0], dtype=np.float64)
    adj = csr_matrix((data, (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1), dtype=np.float64).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)

    v = vertices.copy()
    for _ in range(int(smooth_iters)):
        for weight in (float(taubin_lambda), float(taubin_mu)):
            avg = (adj @ v) * inv_deg[:, None]
            v = v + weight * (avg - v)
    return v


def extract_voxel_surface_mesh(
    rho_3d: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    *,
    threshold: float = 0.45,
    smooth_iters: int = 2,
    taubin_lambda: float = 0.5,
    taubin_mu: float = -0.53,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an outward-oriented watertight triangle surface mesh from a 3D density field.

    Uses the 6 exposed voxel face directions with verified right-hand-rule outward winding
    so the signed enclosed volume equals ``sum(solid_cell_volumes)`` when ``smooth_iters=0``,
    and optionally applies Taubin (1995) volume-preserving smoothing to reduce staircasing.

    Args:
        rho_3d: Element density field of shape ``(nx, ny, nz)``.
        xs: Node X coordinates of length ``nx + 1`` (mm), strictly increasing.
        ys: Node Y coordinates of length ``ny + 1`` (mm), strictly increasing.
        zs: Node Z coordinates of length ``nz + 1`` (mm), strictly increasing.
        threshold: Solid classification threshold (default ``0.45``).
        smooth_iters: Number of Taubin ``(lambda, mu)`` smoothing iterations (``0`` for exact cubes).
        taubin_lambda: Positive shrinking factor (default ``0.5``).
        taubin_mu: Negative inflation factor (default ``-0.53``).

    Returns:
        Tuple ``(vertices, triangles)`` with shapes ``(n_verts, 3)`` (FP64) and ``(n_tri, 3)`` (int64).
    """
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    zs_a = np.asarray(zs, dtype=np.float64)
    nx, ny, nz = len(xs_a) - 1, len(ys_a) - 1, len(zs_a) - 1
    solid = np.asarray(rho_3d, dtype=np.float64).reshape(nx, ny, nz) >= float(threshold)
    if not np.any(solid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    nny, nnz = ny + 1, nz + 1
    pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    pad[1:-1, 1:-1, 1:-1] = solid

    # Each tuple gives (exposed_mask, 4 quad corners as (di, dj, dk) offsets).
    # Verified right-hand-rule outward normals: (c1 - c0) x (c2 - c0).
    face_specs = (
        (~pad[1:-1, 1:-1, 2:], ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),  # +Z
        (~pad[1:-1, 1:-1, 0:-2], ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),  # -Z
        (~pad[1:-1, 2:, 1:-1], ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),  # +Y
        (~pad[1:-1, 0:-2, 1:-1], ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),  # -Y
        (~pad[2:, 1:-1, 1:-1], ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),  # +X
        (~pad[0:-2, 1:-1, 1:-1], ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),  # -X
    )

    quad_gids: list[np.ndarray] = []
    for nbr_empty, corners in face_specs:
        ii, jj, kk = np.nonzero(solid & nbr_empty)
        if ii.size == 0:
            continue
        q = np.empty((ii.size, 4), dtype=np.int64)
        for c_idx, (di, dj, dk) in enumerate(corners):
            q[:, c_idx] = (ii + di) * (nny * nnz) + (jj + dj) * nnz + (kk + dk)
        quad_gids.append(q)

    all_quads = np.concatenate(quad_gids, axis=0)
    unique_gids, inv_idx = np.unique(all_quads.ravel(), return_inverse=True)
    quad_local = inv_idx.reshape(all_quads.shape).astype(np.int64)

    ui = unique_gids // (nny * nnz)
    rem = unique_gids % (nny * nnz)
    uj = rem // nnz
    uk = rem % nnz
    vertices = np.column_stack([xs_a[ui], ys_a[uj], zs_a[uk]]).astype(np.float64)

    t1 = quad_local[:, [0, 1, 2]]
    t2 = quad_local[:, [0, 2, 3]]
    triangles = np.vstack([t1, t2]).astype(np.int64)

    if smooth_iters > 0:
        vertices = _taubin_smooth_vertices(
            vertices,
            triangles,
            smooth_iters=smooth_iters,
            taubin_lambda=taubin_lambda,
            taubin_mu=taubin_mu,
        )
    return vertices, triangles


def _compute_triangle_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    return np.where(norms > 1e-30, cross / np.maximum(norms, 1e-30), 0.0)


def export_structured_stl(
    path: str | Path,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    rho_3d: np.ndarray,
    *,
    threshold: float = 0.45,
    smooth_iters: int = 2,
    binary: bool = True,
    solid_name: str = "wht_hto_topology",
) -> Path:
    """Export a 3D topology density field as a watertight CAD STL file (binary or ASCII).

    Args:
        path: Output `.stl` file path.
        xs: Node X coordinates of length ``nx + 1`` (mm).
        ys: Node Y coordinates of length ``ny + 1`` (mm).
        zs: Node Z coordinates of length ``nz + 1`` (mm).
        rho_3d: Element density field of shape ``(nx, ny, nz)``.
        threshold: Solid classification threshold (default ``0.45``).
        smooth_iters: Taubin volume-preserving smoothing iterations (``0`` for exact voxels).
        binary: Write compact IEEE binary STL if ``True``, or UTF-8 ASCII STL if ``False``.
        solid_name: Header/solid label written to the STL file.

    Returns:
        Resolved output ``Path``.
    """
    vertices, triangles = extract_voxel_surface_mesh(
        rho_3d, xs, ys, zs, threshold=threshold, smooth_iters=smooth_iters
    )
    if triangles.shape[0] == 0:
        raise ValueError(f"No solid voxels found above threshold={threshold}; cannot export empty STL.")

    normals = _compute_triangle_normals(vertices, triangles)
    tri_verts = vertices[triangles]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if binary:
        header = f"WHT-HTO STL {solid_name}".encode("ascii", errors="replace")[:80]
        header = header.ljust(80, b" ")
        n_tri = int(triangles.shape[0])
        stl_dtype = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        records = np.empty(n_tri, dtype=stl_dtype)
        records["normal"] = normals.astype(np.float32)
        records["v0"] = tri_verts[:, 0, :].astype(np.float32)
        records["v1"] = tri_verts[:, 1, :].astype(np.float32)
        records["v2"] = tri_verts[:, 2, :].astype(np.float32)
        records["attr"] = 0
        with open(out, "wb") as f:
            f.write(header)
            f.write(struct.pack("<I", n_tri))
            f.write(records.tobytes())
    else:
        lines = [f"solid {solid_name}"]
        for n, tv in zip(normals, tri_verts):
            lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
            lines.append("    outer loop")
            lines.append(f"      vertex {tv[0, 0]:.6e} {tv[0, 1]:.6e} {tv[0, 2]:.6e}")
            lines.append(f"      vertex {tv[1, 0]:.6e} {tv[1, 1]:.6e} {tv[1, 2]:.6e}")
            lines.append(f"      vertex {tv[2, 0]:.6e} {tv[2, 1]:.6e} {tv[2, 2]:.6e}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {solid_name}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
