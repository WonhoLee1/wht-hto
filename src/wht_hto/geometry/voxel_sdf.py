"""CAD/STL to structured voxel SDF & Void Padding adapter (Phase 2/3 extension)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D

# Standard 6-tet Kuhn decomposition of a cube along diagonal 0-6 (exact partition for convex hex8).
_HEX_TO_6TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 6),
    (0, 1, 5, 6),
    (0, 3, 2, 6),
    (0, 3, 7, 6),
    (0, 4, 5, 6),
    (0, 4, 7, 6),
)
_TET_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 1),
    (0, 1, 3),
    (1, 2, 3),
    (0, 3, 2),
)
_HEX_QUAD_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (0, 4, 7, 3),
    (1, 2, 6, 5),
)
# Deterministic non-degenerate ray directions for resolving edge/vertex grazing hits in parity casts.
_FALLBACK_RAY_DIRS: tuple[np.ndarray, ...] = tuple(
    d / np.linalg.norm(d)
    for d in (
        np.array([1.0, 0.1732050807568877, 0.2236067977499790], dtype=np.float64),
        np.array([0.2718281828459045, 1.0, 0.1415926535897932], dtype=np.float64),
        np.array([0.1931471805599453, 0.2818281828459045, 1.0], dtype=np.float64),
        np.array([-1.0, 0.2141592653589793, -0.1618033988749895], dtype=np.float64),
        np.array([-0.1571348402636772, -1.0, 0.3010299956639812], dtype=np.float64),
    )
)


@dataclass
class VoxelizationResult:
    """Result of voxelizing an SDF, volume mesh, or closed triangle surface onto a hex grid.

    Attributes:
        mesh: Underlying `StructuredHexMesh3D` covering `[bbox_min, bbox_max]` extents.
        design_mask: Boolean active-solid mask of shape `(nx, ny, nz)` (`True` inside / `sdf <= 0`).
        void_mask: Complement boolean mask of shape `(nx, ny, nz)` (`~design_mask`).
        sdf_3d: Signed distance field at voxel centers of shape `(nx, ny, nz)` in `np.float64`
            (`< 0` inside, `> 0` outside, `0` on boundary).
        fill_ratio: Fraction of bounding-box voxels marked active (`mean(design_mask)`).
        route_to_unstructured: Auto-routing flag (`fill_ratio < threshold`).
    """

    mesh: StructuredHexMesh3D
    design_mask: np.ndarray
    void_mask: np.ndarray
    sdf_3d: np.ndarray
    fill_ratio: float
    route_to_unstructured: bool


def bounding_box_fill_ratio(design_mask: np.ndarray) -> float:
    """Compute fraction of structured bounding box occupied by active design domain."""
    mask = np.asarray(design_mask, dtype=bool)
    return float(np.mean(mask))


def should_route_to_unstructured(design_mask: np.ndarray, threshold: float = 0.45) -> bool:
    """Auto-routing heuristic (TDD 4.6): route sparse/complex geometries to hidenn_fem or kratos."""
    return bounding_box_fill_ratio(design_mask) < threshold


def _build_voxel_grid(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    *,
    E0: float,
    nu: float,
    rho_mat: float,
) -> tuple[StructuredHexMesh3D, np.ndarray]:
    """Build `StructuredHexMesh3D` for `[bbox_min, bbox_max]` and world voxel centers `(n_elems, 3)`."""
    if min(nx, ny, nz) < 1:
        raise ValueError(f"Voxel grid counts (nx, ny, nz) must all be >= 1, got {(nx, ny, nz)}.")
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    if bmin.shape != (3,) or bmax.shape != (3,):
        raise ValueError(f"bbox_min and bbox_max must have shape (3,), got {bmin.shape} and {bmax.shape}.")
    if not (np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))):
        raise ValueError("bbox_min and bbox_max must contain finite values.")
    lengths = bmax - bmin
    if np.any(lengths <= 0.0):
        raise ValueError(f"bbox_max must be strictly greater than bbox_min; got lengths={lengths}.")

    mesh = StructuredHexMesh3D(
        nx=int(nx),
        ny=int(ny),
        nz=int(nz),
        Lx=float(lengths[0]),
        Ly=float(lengths[1]),
        Lz=float(lengths[2]),
        E0=E0,
        nu=nu,
        rho_mat=rho_mat,
    )
    # StructuredHexMesh3D spans [0, Lx] x [-Ly/2, Ly/2] x [-Lz/2, Lz/2].
    mesh_origin_min = np.array([0.0, -0.5 * mesh.Ly, -0.5 * mesh.Lz], dtype=np.float64)
    world_centers = mesh.elem_centers + (bmin - mesh_origin_min)
    return mesh, world_centers


def _point_to_segment_dist_sq(points: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance from points `(M, 3)` to line segment `[p0, p1]`."""
    seg = p1 - p0
    denom = float(np.dot(seg, seg))
    if denom == 0.0:
        diff = points - p0
        return np.einsum("ij,ij->i", diff, diff)
    t = np.clip(((points - p0) @ seg) / denom, 0.0, 1.0)
    proj = p0 + t[:, None] * seg
    diff = points - proj
    return np.einsum("ij,ij->i", diff, diff)


def _closest_point_triangle_dist_sq(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact squared point-to-triangle distance (Ericson, Real-Time Collision Detection, Sec. 5.1.5)."""
    ab = b - a
    ac = c - a
    ap = points - a
    d1 = ap @ ab
    d2 = ap @ ac
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)

    bp = points - b
    d3 = bp @ ab
    d4 = bp @ ac
    mask_b = (~mask_a) & (d3 >= 0.0) & (d4 <= d3)

    vc = d1 * d4 - d3 * d2
    mask_ab = (~mask_a) & (~mask_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)

    cp = points - c
    d5 = cp @ ab
    d6 = cp @ ac
    mask_c = (~mask_a) & (~mask_b) & (~mask_ab) & (d6 >= 0.0) & (d5 <= d6)

    vb = d5 * d2 - d1 * d6
    mask_ac = (~mask_a) & (~mask_b) & (~mask_ab) & (~mask_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)

    va = d3 * d6 - d5 * d4
    d4m3 = d4 - d3
    d5m6 = d5 - d6
    mask_bc = (
        (~mask_a)
        & (~mask_b)
        & (~mask_ab)
        & (~mask_c)
        & (~mask_ac)
        & (va <= 0.0)
        & (d4m3 >= 0.0)
        & (d5m6 >= 0.0)
    )
    mask_face = ~(mask_a | mask_b | mask_ab | mask_c | mask_ac | mask_bc)

    closest = np.empty_like(points)
    if np.any(mask_a):
        closest[mask_a] = a
    if np.any(mask_b):
        closest[mask_b] = b
    if np.any(mask_ab):
        denom_ab = d1[mask_ab] - d3[mask_ab]
        v_ab = np.where(denom_ab > 0.0, d1[mask_ab] / np.where(denom_ab > 0.0, denom_ab, 1.0), 0.0)
        closest[mask_ab] = a + v_ab[:, None] * ab
    if np.any(mask_c):
        closest[mask_c] = c
    if np.any(mask_ac):
        denom_ac = d2[mask_ac] - d6[mask_ac]
        w_ac = np.where(denom_ac > 0.0, d2[mask_ac] / np.where(denom_ac > 0.0, denom_ac, 1.0), 0.0)
        closest[mask_ac] = a + w_ac[:, None] * ac
    if np.any(mask_bc):
        denom_bc = d4m3[mask_bc] + d5m6[mask_bc]
        w_bc = np.where(denom_bc > 0.0, d4m3[mask_bc] / np.where(denom_bc > 0.0, denom_bc, 1.0), 0.0)
        closest[mask_bc] = b + w_bc[:, None] * (c - b)
    if np.any(mask_face):
        denom_f = va[mask_face] + vb[mask_face] + vc[mask_face]
        good = denom_f > 0.0
        inv_d = np.where(good, 1.0 / np.where(good, denom_f, 1.0), 0.0)
        v_f = vb[mask_face] * inv_d
        w_f = vc[mask_face] * inv_d
        closest[mask_face] = a + v_f[:, None] * ab + w_f[:, None] * ac

    diff = points - closest
    dist_sq = np.einsum("ij,ij->i", diff, diff)

    # Guard degenerate collinear triangles hitting the face branch via floating-point roundoff.
    if np.any(mask_face):
        face_idx = np.flatnonzero(mask_face)
        degen = (va[face_idx] + vb[face_idx] + vc[face_idx]) <= 0.0
        if np.any(degen):
            d_idx = face_idx[degen]
            dp = points[d_idx]
            dist_sq[d_idx] = np.minimum(
                _point_to_segment_dist_sq(dp, a, b),
                np.minimum(
                    _point_to_segment_dist_sq(dp, a, c),
                    _point_to_segment_dist_sq(dp, b, c),
                ),
            )
    return dist_sq


def _min_distance_to_triangles(points: np.ndarray, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each point `(N, 3)` to a triangle soup."""
    best_dist_sq = np.full(points.shape[0], np.inf, dtype=np.float64)
    for f in tris:
        a = vertices[f[0]]
        b = vertices[f[1]]
        c = vertices[f[2]]
        t_min = np.minimum(a, np.minimum(b, c))
        t_max = np.maximum(a, np.maximum(b, c))
        # Exact AABB lower-bound distance pruning (zero approximation).
        dx = np.maximum(np.maximum(t_min - points, 0.0), points - t_max)
        aabb_d2 = np.einsum("ij,ij->i", dx, dx)
        active = np.flatnonzero(aabb_d2 < best_dist_sq)
        if active.size == 0:
            continue
        d2 = _closest_point_triangle_dist_sq(points[active], a, b, c)
        best_dist_sq[active] = np.minimum(best_dist_sq[active], d2)
    return np.sqrt(best_dist_sq)


def _extract_boundary_triangles(umesh: UnstructuredMesh3D) -> np.ndarray:
    """Extract exterior boundary surface triangles `(n_bnd_tris, 3)` from a volume mesh."""
    if umesh.cell_type == "tet4":
        face_counts: Counter[tuple[int, int, int]] = Counter()
        face_oriented: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for elem in umesh.conn:
            for loc in _TET_FACES:
                tri = (int(elem[loc[0]]), int(elem[loc[1]]), int(elem[loc[2]]))
                key = tuple(sorted(tri))
                face_counts[key] += 1  # type: ignore[index]
                face_oriented[key] = tri  # type: ignore[index]
        bnd_tris = [face_oriented[k] for k, cnt in face_counts.items() if cnt == 1]
    else:
        quad_counts: Counter[tuple[int, int, int, int]] = Counter()
        quad_oriented: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
        for elem in umesh.conn:
            for loc in _HEX_QUAD_FACES:
                quad = (int(elem[loc[0]]), int(elem[loc[1]]), int(elem[loc[2]]), int(elem[loc[3]]))
                key = tuple(sorted(quad))
                quad_counts[key] += 1  # type: ignore[index]
                quad_oriented[key] = quad  # type: ignore[index]
        bnd_tris = []
        for k, cnt in quad_counts.items():
            if cnt == 1:
                q0, q1, q2, q3 = quad_oriented[k]
                bnd_tris.append((q0, q1, q2))
                bnd_tris.append((q0, q2, q3))

    if not bnd_tris:
        raise ValueError("Volume mesh contains no exterior boundary faces.")
    return np.asarray(bnd_tris, dtype=np.int64)


def _ray_cast_parity(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    direction: np.ndarray,
    *,
    eps_t: float,
    eps_bary: float = 1e-10,
    axis_aligned_x: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform exact Möller-Trumbore ray-triangle parity casting for a fixed direction.

    Returns:
        Tuple `(hit_count, ambiguous)` where `hit_count` counts strictly interior forward
        intersections and `ambiguous` flags rays grazing an edge, vertex, or parallel face.
    """
    n_pts = points.shape[0]
    hit_count = np.zeros(n_pts, dtype=np.int64)
    ambiguous = np.zeros(n_pts, dtype=bool)
    d = np.asarray(direction, dtype=np.float64)

    for f in faces:
        v0 = vertices[f[0]]
        v1 = vertices[f[1]]
        v2 = vertices[f[2]]
        e1 = v1 - v0
        e2 = v2 - v0
        n_e1 = float(np.linalg.norm(e1))
        n_e2 = float(np.linalg.norm(e2))
        tri_scale = n_e1 * n_e2
        if tri_scale == 0.0:
            continue

        if axis_aligned_x:
            t_min_y = min(v0[1], v1[1], v2[1]) - eps_t
            t_max_y = max(v0[1], v1[1], v2[1]) + eps_t
            t_min_z = min(v0[2], v1[2], v2[2]) - eps_t
            t_max_z = max(v0[2], v1[2], v2[2]) + eps_t
            t_max_x = max(v0[0], v1[0], v2[0]) + eps_t
            cand = np.flatnonzero(
                (points[:, 0] <= t_max_x)
                & (points[:, 1] >= t_min_y)
                & (points[:, 1] <= t_max_y)
                & (points[:, 2] >= t_min_z)
                & (points[:, 2] <= t_max_z)
            )
            if cand.size == 0:
                continue
            pts_c = points[cand]
        else:
            cand = np.arange(n_pts, dtype=np.int64)
            pts_c = points

        h = np.cross(d, e2)
        a = float(np.dot(e1, h))
        if abs(a) <= 1e-12 * tri_scale:
            # Conservative proximity check for rays parallel/coplanar to this triangle.
            center = (v0 + v1 + v2) / 3.0
            radius = max(
                float(np.linalg.norm(v0 - center)),
                float(np.linalg.norm(v1 - center)),
                float(np.linalg.norm(v2 - center)),
            )
            rel = center - pts_c
            along = rel @ d
            perp = np.cross(rel, d)
            perp_sq = np.einsum("ij,ij->i", perp, perp)
            near = (along >= -(radius + eps_t)) & (perp_sq <= (radius + eps_t) ** 2)
            if np.any(near):
                ambiguous[cand[near]] = True
            continue

        inv_a = 1.0 / a
        s = pts_c - v0
        u = inv_a * (s @ h)
        u_mask = (u >= -eps_bary) & (u <= 1.0 + eps_bary)
        if not np.any(u_mask):
            continue

        sub = cand[u_mask]
        s_u = s[u_mask]
        u_u = u[u_mask]
        q = np.cross(s_u, e1)
        v = inv_a * (q @ d)
        t = inv_a * (q @ e2)
        uv = u_u + v

        in_relaxed = (t > -eps_t) & (v >= -eps_bary) & (uv <= 1.0 + eps_bary)
        if not np.any(in_relaxed):
            continue

        strict = (
            (t > eps_t)
            & (u_u > eps_bary)
            & (v > eps_bary)
            & (uv < 1.0 - eps_bary)
        )
        if np.any(strict):
            hit_count[sub[strict]] += 1
        grazing = in_relaxed & (~strict)
        if np.any(grazing):
            ambiguous[sub[grazing]] = True

    return hit_count, ambiguous


def voxelize_sdf_fn(
    sdf_fn: Callable[[np.ndarray], np.ndarray],
    bbox_min: np.ndarray | tuple[float, float, float] | list[float],
    bbox_max: np.ndarray | tuple[float, float, float] | list[float],
    nx: int,
    ny: int,
    nz: int,
    *,
    threshold: float = 0.45,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
) -> VoxelizationResult:
    """Voxelize an analytical signed distance function onto a structured H8 grid in FP64.

    `sdf_fn` is evaluated at voxel centers in the caller's world coordinate box
    `[bbox_min, bbox_max]` while leaving `StructuredHexMesh3D`'s canonical internal frame intact.

    Args:
        sdf_fn: Callable accepting `(N, 3)` `np.float64` points and returning `(N,)` signed
            distances (`<= 0` inside solid, `> 0` outside).
        bbox_min: Minimum world bounding-box corner `(x, y, z)`.
        bbox_max: Maximum world bounding-box corner `(x, y, z)`.
        nx: Number of voxels along X.
        ny: Number of voxels along Y.
        nz: Number of voxels along Z.
        threshold: Fill-ratio threshold below which `route_to_unstructured` is `True`.
        E0: Base Young's modulus (MPa).
        nu: Poisson's ratio in `[0, 0.5)`.
        rho_mat: Base mass density (`tonne / mm^3`).

    Returns:
        `VoxelizationResult` containing the structured mesh, masks, `sdf_3d`, and routing flag.
    """
    mesh, world_centers = _build_voxel_grid(bbox_min, bbox_max, nx, ny, nz, E0=E0, nu=nu, rho_mat=rho_mat)
    sdf_flat = np.asarray(sdf_fn(world_centers), dtype=np.float64)
    if sdf_flat.shape != (mesh.n_elems,):
        raise ValueError(f"sdf_fn must return shape ({mesh.n_elems},), got {sdf_flat.shape}.")
    if not np.all(np.isfinite(sdf_flat)):
        raise ValueError("sdf_fn returned non-finite signed distance values.")

    sdf_3d = sdf_flat.reshape(int(nx), int(ny), int(nz))
    design_mask = sdf_3d <= 0.0
    void_mask = ~design_mask
    fill = bounding_box_fill_ratio(design_mask)
    route = should_route_to_unstructured(design_mask, threshold=threshold)
    return VoxelizationResult(
        mesh=mesh,
        design_mask=design_mask,
        void_mask=void_mask,
        sdf_3d=sdf_3d,
        fill_ratio=fill,
        route_to_unstructured=route,
    )



def voxelize_unstructured_mesh(
    umesh: UnstructuredMesh3D,
    nx: int,
    ny: int,
    nz: int,
    *,
    threshold: float = 0.45,
) -> VoxelizationResult:
    """Voxelize an unstructured `tet4` or `hex8` volume mesh onto a structured H8 grid in FP64.

    Inclusion uses exact barycentric coordinates for `tet4` (and standard 6-tet Kuhn decomposition
    for `hex8`) with tolerance `-1e-9`. Signed distance is computed to exterior boundary faces via
    Ericson's exact point-to-triangle distance.

    Args:
        umesh: Source `UnstructuredMesh3D` (`tet4` or `hex8`).
        nx: Number of voxels along X.
        ny: Number of voxels along Y.
        nz: Number of voxels along Z.
        threshold: Fill-ratio threshold below which `route_to_unstructured` is `True`.

    Returns:
        `VoxelizationResult` containing the structured mesh, masks, `sdf_3d`, and routing flag.
    """
    bmin = umesh.bbox_min
    bmax = umesh.bbox_max
    mesh, world_centers = _build_voxel_grid(
        bmin, bmax, nx, ny, nz, E0=umesh.E0, nu=umesh.nu, rho_mat=umesh.rho_mat
    )

    if umesh.cell_type == "tet4":
        tets = umesh.conn
    else:
        tets = np.concatenate([umesh.conn[:, list(loc)] for loc in _HEX_TO_6TETS], axis=0)

    bary_tol = 1e-9
    bbox_diag = float(np.linalg.norm(bmax - bmin))
    aabb_tol = 1e-9 * max(bbox_diag, 1.0)
    inside = np.zeros(mesh.n_elems, dtype=bool)
    coords = umesh.coords

    for tet in tets:
        v0, v1, v2, v3 = coords[tet[0]], coords[tet[1]], coords[tet[2]], coords[tet[3]]
        t_min = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3)) - aabb_tol
        t_max = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3)) + aabb_tol
        cand = np.flatnonzero(
            (~inside)
            & (world_centers[:, 0] >= t_min[0])
            & (world_centers[:, 0] <= t_max[0])
            & (world_centers[:, 1] >= t_min[1])
            & (world_centers[:, 1] <= t_max[1])
            & (world_centers[:, 2] >= t_min[2])
            & (world_centers[:, 2] <= t_max[2])
        )
        if cand.size == 0:
            continue

        T = np.column_stack([v1 - v0, v2 - v0, v3 - v0])
        scale = float(np.max(np.abs(T)))
        if scale == 0.0 or abs(float(np.linalg.det(T))) <= 1e-15 * (scale**3):
            continue

        b123 = np.linalg.solve(T, (world_centers[cand] - v0).T)
        b0 = 1.0 - (b123[0] + b123[1] + b123[2])
        hit = (
            (b0 >= -bary_tol)
            & (b123[0] >= -bary_tol)
            & (b123[1] >= -bary_tol)
            & (b123[2] >= -bary_tol)
        )
        if np.any(hit):
            inside[cand[hit]] = True

    bnd_tris = _extract_boundary_triangles(umesh)
    dist = _min_distance_to_triangles(world_centers, coords, bnd_tris)
    sdf_flat = np.where(inside, -dist, dist)

    sdf_3d = sdf_flat.reshape(int(nx), int(ny), int(nz))
    design_mask = inside.reshape(int(nx), int(ny), int(nz))
    void_mask = ~design_mask
    fill = bounding_box_fill_ratio(design_mask)
    route = should_route_to_unstructured(design_mask, threshold=threshold)
    return VoxelizationResult(
        mesh=mesh,
        design_mask=design_mask,
        void_mask=void_mask,
        sdf_3d=sdf_3d,
        fill_ratio=fill,
        route_to_unstructured=route,
    )



def voxelize_surface_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    *,
    padding: float = 0.0,
    threshold: float = 0.45,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
) -> VoxelizationResult:
    """Voxelize a closed triangle surface mesh onto a structured H8 grid in pure NumPy (FP64).

    Uses exact +X Möller-Trumbore ray-casting parity (with deterministic non-degenerate ray
    direction fallbacks for edge/vertex grazing hits) and exact Ericson point-to-triangle
    Euclidean distance for the signed distance field (`< 0` inside, `> 0` outside).

    Args:
        vertices: Vertex coordinates array of shape `(n_verts, 3)` in `np.float64`.
        faces: Zero-based triangle connectivity array of shape `(n_faces, 3)` in `np.int64`.
        nx: Number of voxels along X.
        ny: Number of voxels along Y.
        nz: Number of voxels along Z.
        padding: Non-negative isotropic margin added around the surface bounding box.
        threshold: Fill-ratio threshold below which `route_to_unstructured` is `True`.
        E0: Base Young's modulus (MPa).
        nu: Poisson's ratio in `[0, 0.5)`.
        rho_mat: Base mass density (`tonne / mm^3`).

    Returns:
        `VoxelizationResult` containing the structured mesh, masks, `sdf_3d`, and routing flag.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 4:
        raise ValueError(f"vertices must have shape (n_verts >= 4, 3), got {verts.shape}.")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices must contain only finite FP64 values.")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 4:
        raise ValueError(f"faces must have shape (n_faces >= 4, 3), got {tris.shape}.")
    if np.any(tris < 0) or np.any(tris >= verts.shape[0]):
        raise ValueError("faces contains out-of-range vertex indices.")
    pad = float(padding)
    if pad < 0.0 or not np.isfinite(pad):
        raise ValueError(f"padding must be a finite non-negative float, got {padding}.")

    bmin = np.min(verts, axis=0) - pad
    bmax = np.max(verts, axis=0) + pad
    mesh, world_centers = _build_voxel_grid(bmin, bmax, nx, ny, nz, E0=E0, nu=nu, rho_mat=rho_mat)

    dist = _min_distance_to_triangles(world_centers, verts, tris)
    bbox_diag = float(np.linalg.norm(bmax - bmin))
    eps_surf = 1e-11 * max(bbox_diag, 1.0)
    eps_t = 1e-10 * max(bbox_diag, 1.0)
    on_surface = dist <= eps_surf

    inside = np.zeros(mesh.n_elems, dtype=bool)
    pending = np.flatnonzero(~on_surface)
    if pending.size > 0:
        x_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        counts, ambiguous = _ray_cast_parity(
            world_centers[pending], verts, tris, x_dir, eps_t=eps_t, axis_aligned_x=True
        )
        clear = ~ambiguous
        inside[pending[clear]] = (counts[clear] % 2) == 1
        pending = pending[ambiguous]

        # Deterministic perturbed-direction fallback for rays hitting edges/vertices/coplanar faces.
        if pending.size > 0:
            votes = np.zeros(pending.size, dtype=np.int64)
            still_unresolved = np.ones(pending.size, dtype=bool)
            for fdir in _FALLBACK_RAY_DIRS:
                active_local = np.flatnonzero(still_unresolved)
                if active_local.size == 0:
                    break
                f_counts, f_ambig = _ray_cast_parity(
                    world_centers[pending[active_local]], verts, tris, fdir, eps_t=eps_t
                )
                f_parity = (f_counts % 2) == 1
                f_clear = ~f_ambig
                if np.any(f_clear):
                    resolved_local = active_local[f_clear]
                    inside[pending[resolved_local]] = f_parity[f_clear]
                    still_unresolved[resolved_local] = False
                votes[active_local] += f_parity.astype(np.int64)
            if np.any(still_unresolved):
                rem = np.flatnonzero(still_unresolved)
                inside[pending[rem]] = (votes[rem] * 2) > len(_FALLBACK_RAY_DIRS)

    sdf_flat = np.where(inside, -dist, dist)
    sdf_flat = np.where(on_surface, 0.0, sdf_flat)

    sdf_3d = sdf_flat.reshape(int(nx), int(ny), int(nz))
    design_mask = (inside | on_surface).reshape(int(nx), int(ny), int(nz))
    void_mask = ~design_mask
    fill = bounding_box_fill_ratio(design_mask)
    route = should_route_to_unstructured(design_mask, threshold=threshold)
    return VoxelizationResult(
        mesh=mesh,
        design_mask=design_mask,
        void_mask=void_mask,
        sdf_3d=sdf_3d,
        fill_ratio=fill,
        route_to_unstructured=route,
    )


@dataclass
class RobotHubLinkGeometry:
    """Realistic dual-cylinder actuator hub robot link voxelized onto a structured H8 grid.

    Attributes:
        mesh: Underlying ``StructuredHexMesh3D`` (`mm-N-s-MPa-tonne`).
        void_mask: Boolean exterior + actuator bore mask of shape ``(nx, ny, nz)``.
        non_design_mask: Boolean thin cylindrical bearing sleeve mask around both bores.
        fixed_nodes: 0-based node indices on Hub A inner bore wall.
        load_nodes: 0-based node indices on Hub B inner bore wall.
        arrow_origin: Force/moment arrow anchor ``[x_b, 0.0, 0.0]`` in mm.
        hub_a_center_xz: ``(x_a, z_c)`` center of Hub A cylinder axis (along Y) in mm.
        hub_b_center_xz: ``(x_b, z_c)`` center of Hub B cylinder axis (along Y) in mm.
        r_outer: Outer cylindrical hub radius in mm.
        r_bore: Inner actuator through-bore radius in mm.
        r_sleeve: Outer radius of non-design bearing sleeve around each bore in mm.
    """

    mesh: StructuredHexMesh3D
    void_mask: np.ndarray
    non_design_mask: np.ndarray
    fixed_nodes: np.ndarray
    load_nodes: np.ndarray
    arrow_origin: list[float]
    hub_a_center_xz: tuple[float, float]
    hub_b_center_xz: tuple[float, float]
    r_outer: float
    r_bore: float
    r_sleeve: float


def _select_bore_wall_nodes(
    mesh: StructuredHexMesh3D,
    sleeve_mask: np.ndarray,
    x_c: float,
    z_c: float,
    r_bore: float,
) -> np.ndarray:
    """Select inner-bore boundary nodes strictly from active sleeve elements (zero orphan nodes)."""
    pool = np.unique(mesh.conn[sleeve_mask.ravel()])
    if pool.size == 0:
        raise ValueError(f"Empty cylindrical bearing sleeve around hub center ({x_c}, {z_c}).")
    pts = mesh.coords[pool]
    radii = np.hypot(pts[:, 0] - x_c, pts[:, 2] - z_c)
    tol = r_bore + 0.65 * max(mesh.dx, mesh.dz)
    selected = pool[radii <= tol]
    if selected.size == 0:
        order = np.argsort(radii)
        n_pick = max(4, int(np.ceil(0.25 * pool.size)))
        selected = np.sort(pool[order[:n_pick]])
    return np.unique(selected.astype(np.int64))


def build_robot_hub_link_geometry(
    nx: int = 40,
    ny: int = 8,
    nz: int = 12,
    Lx: float = 400.0,
    Ly: float = 80.0,
    Lz: float = 120.0,
    *,
    r_outer: float | None = None,
    r_bore: float | None = None,
    r_sleeve: float | None = None,
    beam_height: float | None = None,
    beam_width: float | None = None,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
) -> RobotHubLinkGeometry:
    """Construct a dual-cylinder actuator hub robot link connected by a central beam.

    Both cylindrical hubs have axes aligned with Y and circular through-bores along Y.
    Exterior space and bores are marked in ``void_mask``; bearing sleeves surrounding
    each bore are marked in ``non_design_mask``; ``fixed_nodes`` and ``load_nodes`` lie
    exclusively on the inner bore walls of active sleeve elements.

    Args:
        nx: Number of hexahedral elements along X.
        ny: Number of hexahedral elements along Y.
        nz: Number of hexahedral elements along Z.
        Lx: Bounding-box length along X (mm).
        Ly: Bounding-box width along Y (mm).
        Lz: Bounding-box height along Z (mm).
        r_outer: Outer hub cylinder radius (mm); defaults to ``0.5 * Lz``.
        r_bore: Inner bore radius (mm); defaults to ``0.22 * Lz``.
        r_sleeve: Non-design bearing sleeve outer radius (mm); defaults to ``0.32 * Lz``.
        beam_height: Connecting beam height along Z (mm); defaults to ``0.68 * Lz``.
        beam_width: Connecting beam width along Y (mm); defaults to ``0.76 * Ly``.
        E0: Base Young's modulus (MPa).
        nu: Poisson's ratio.
        rho_mat: Base mass density (tonne/mm³).

    Returns:
        ``RobotHubLinkGeometry`` ready for ``DesignProblem`` construction.
    """
    ro = float(0.5 * Lz if r_outer is None else r_outer)
    rb = float(0.22 * Lz if r_bore is None else r_bore)
    rs = float(0.32 * Lz if r_sleeve is None else r_sleeve)
    bh = float(0.68 * Lz if beam_height is None else beam_height)
    bw = float(0.76 * Ly if beam_width is None else beam_width)

    x_a = ro
    x_b = float(Lx) - ro
    z_c = 0.0
    if not (0.0 < rb < rs <= ro):
        raise ValueError(f"Expected 0 < r_bore < r_sleeve <= r_outer, got rb={rb}, rs={rs}, ro={ro}.")
    if x_b <= x_a + 0.5 * ro:
        raise ValueError(f"Lx={Lx} is too short for two hubs of radius r_outer={ro} (x_a={x_a}, x_b={x_b}).")
    if bh <= 0.0 or bw <= 0.0:
        raise ValueError(f"beam_height and beam_width must be positive, got bh={bh}, bw={bw}.")

    mesh = StructuredHexMesh3D(
        nx=int(nx),
        ny=int(ny),
        nz=int(nz),
        Lx=float(Lx),
        Ly=float(Ly),
        Lz=float(Lz),
        E0=float(E0),
        nu=float(nu),
        rho_mat=float(rho_mat),
    )
    centers = mesh.elem_centers.reshape(mesh.nx, mesh.ny, mesh.nz, 3)
    X = centers[..., 0]
    Y = centers[..., 1]
    Z = centers[..., 2]

    r_a = np.hypot(X - x_a, Z - z_c)
    r_b = np.hypot(X - x_b, Z - z_c)

    hub_a_outer = r_a <= ro
    hub_b_outer = r_b <= ro
    beam_body = (X >= x_a) & (X <= x_b) & (np.abs(Z - z_c) <= 0.5 * bh) & (np.abs(Y) <= 0.5 * bw)
    bore_a = r_a <= rb
    bore_b = r_b <= rb

    design_domain = (hub_a_outer | hub_b_outer | beam_body) & (~bore_a) & (~bore_b)
    void_mask = ~design_domain
    sleeve_a = design_domain & (r_a <= rs)
    sleeve_b = design_domain & (r_b <= rs)
    non_design_mask = sleeve_a | sleeve_b

    fixed_nodes = _select_bore_wall_nodes(mesh, sleeve_a, x_a, z_c, rb)
    load_nodes = _select_bore_wall_nodes(mesh, sleeve_b, x_b, z_c, rb)

    return RobotHubLinkGeometry(
        mesh=mesh,
        void_mask=void_mask,
        non_design_mask=non_design_mask,
        fixed_nodes=fixed_nodes,
        load_nodes=load_nodes,
        arrow_origin=[float(x_b), 0.0, float(z_c)],
        hub_a_center_xz=(float(x_a), float(z_c)),
        hub_b_center_xz=(float(x_b), float(z_c)),
        r_outer=ro,
        r_bore=rb,
        r_sleeve=rs,
    )
