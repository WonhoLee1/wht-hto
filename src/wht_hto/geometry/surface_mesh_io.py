"""Pure-NumPy CAD surface mesh I/O (Binary/ASCII STL, OBJ, meshio fallback) and sub-cell fractions."""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np

from wht_hto.geometry.voxel_sdf import (
    _FALLBACK_RAY_DIRS,
    VoxelizationResult,
    _min_distance_to_triangles,
    _ray_cast_parity,
)


def _deduplicate_triangles(
    tri_verts: np.ndarray,
    *,
    quant_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate triangle soup `(n_tri, 3, 3)` into canonical `(vertices, faces)`."""
    if tri_verts.ndim != 3 or tri_verts.shape[1:] != (3, 3) or tri_verts.shape[0] < 1:
        raise ValueError(f"Expected triangle soup (n_tri, 3, 3), got {tri_verts.shape}.")
    if not np.all(np.isfinite(tri_verts)):
        raise ValueError("Surface mesh contains non-finite vertex coordinates.")

    flat = np.asarray(tri_verts, dtype=np.float64).reshape(-1, 3)
    span = float(np.max(np.ptp(flat, axis=0)))
    tol = max(float(quant_tol) * max(span, 1.0), 1e-12)
    keys = np.round(flat / tol).astype(np.int64)
    _, first_idx, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Re-order unique vertices deterministically by first appearance.
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size, dtype=np.int64)
    vertices = flat[first_idx[order]].astype(np.float64, copy=False)
    faces = remap[inv_idx].reshape(-1, 3).astype(np.int64, copy=False)

    non_degen = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[non_degen]
    if faces.shape[0] < 4 or vertices.shape[0] < 4:
        raise ValueError(
            f"Surface mesh must contain at least 4 valid vertices and 4 non-degenerate triangles "
            f"(got {vertices.shape[0]} verts, {faces.shape[0]} faces)."
        )
    return vertices, faces


def _parse_stl_binary(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse IEEE binary STL buffer (`80-byte header + uint32 count + 50*n records`)."""
    n_tri = int(struct.unpack_from("<I", data, 80)[0])
    if n_tri < 4 or len(data) != 84 + 50 * n_tri:
        raise ValueError("Invalid binary STL length or triangle count.")
    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.frombuffer(data, dtype=stl_dtype, count=n_tri, offset=84)
    tri_verts = np.stack([records["v0"], records["v1"], records["v2"]], axis=1).astype(np.float64)
    return _deduplicate_triangles(tri_verts)


def _parse_stl_ascii(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ASCII STL text (`vertex x y z` triplets)."""
    verts: list[list[float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.lower().startswith("vertex "):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 12 or (len(verts) % 3) != 0:
        raise ValueError(f"ASCII STL vertex count ({len(verts)}) must be a multiple of 3 and >= 12.")
    tri_verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)
    return _deduplicate_triangles(tri_verts)


def _parse_obj_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse Wavefront OBJ text (`v` and `f` with `i/t/n`, negative indices, and fan triangulation)."""
    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        head = parts[0]
        if head == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif head == "f" and len(parts) >= 4:
            n_v = len(verts)
            ring: list[int] = []
            for tok in parts[1:]:
                idx_s = tok.split("/")[0]
                if not idx_s:
                    continue
                idx = int(idx_s)
                idx = (idx - 1) if idx > 0 else (n_v + idx)
                if idx < 0 or idx >= n_v:
                    raise ValueError(f"OBJ face index {idx_s!r} out of range for {n_v} vertices.")
                ring.append(idx)
            for k in range(1, len(ring) - 1):
                faces.append((ring[0], ring[k], ring[k + 1]))
    if len(verts) < 4 or len(faces) < 4:
        raise ValueError(f"OBJ mesh requires >= 4 vertices and >= 4 triangles (got {len(verts)}, {len(faces)}).")
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    return _deduplicate_triangles(v_arr[f_arr])


def parse_surface_mesh_bytes(data: bytes, filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a closed 3D triangle surface mesh from raw bytes.

    Supports Binary STL, ASCII STL, Wavefront OBJ, and `meshio` fallback (`.ply`, `.off`, `.msh`).

    Args:
        data: Raw file bytes.
        filename: Original filename used to infer format extension.

    Returns:
        Tuple ``(vertices, faces)`` in FP64 ``(n_verts, 3)`` and ``int64`` ``(n_faces, 3)``.
    """
    if not data:
        raise ValueError("Empty surface mesh payload.")
    ext = Path(filename).suffix.lower()

    if ext == ".stl":
        if len(data) >= 84:
            n_tri = int(struct.unpack_from("<I", data, 80)[0])
            if n_tri > 0 and len(data) == 84 + 50 * n_tri:
                return _parse_stl_binary(data)
        text = data.decode("utf-8", errors="ignore")
        return _parse_stl_ascii(text)

    if ext == ".obj":
        text = data.decode("utf-8", errors="replace")
        return _parse_obj_text(text)

    if ext in (".ply", ".off", ".msh"):
        import meshio

        file_fmt = ext.lstrip(".")
        m = meshio.read(io.BytesIO(data), file_format=file_fmt)
        tri_blocks = [cb.data for cb in m.cells if cb.type == "triangle"]
        if not tri_blocks:
            raise ValueError(f"Surface file {filename!r} contains no triangle cells.")
        v_arr = np.asarray(m.points, dtype=np.float64)
        f_arr = np.concatenate(tri_blocks, axis=0).astype(np.int64)
        return _deduplicate_triangles(v_arr[f_arr])

    raise ValueError(f"Unsupported surface mesh extension {ext!r}; expected .stl, .obj, .ply, .off, or .msh.")


def load_surface_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a closed 3D triangle surface mesh from disk into ``(vertices, faces)``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Surface mesh file not found: {p}")
    return parse_surface_mesh_bytes(p.read_bytes(), p.name)


def compute_surface_subcell_volume_fractions(
    vertices: np.ndarray,
    faces: np.ndarray,
    vox: VoxelizationResult,
    *,
    bmin: np.ndarray,
    bmax: np.ndarray,
    n_sub: int = 2,
    alpha_min: float = 1e-6,
) -> np.ndarray:
    """Compute immersed element volume fractions ``(nx, ny, nz)`` via boundary-band sub-sampling.

    Elements strictly inside (``sdf < -half_diag``) receive ``1.0`` and elements strictly outside
    (``sdf > +half_diag``) receive ``alpha_min``. Only boundary-band voxels intersecting or close
    to the triangle surface are sub-sampled on an ``n_sub^3`` uniform sub-grid using exact
    Möller-Trumbore ray-parity casting with non-degenerate fallback directions.
    """
    mesh = vox.mesh
    ns = max(1, int(n_sub))
    amin = float(alpha_min)
    half_diag = 0.5 * float(np.sqrt(mesh.dx**2 + mesh.dy**2 + mesh.dz**2))

    sdf_flat = np.asarray(vox.sdf_3d, dtype=np.float64).ravel()
    fracs = np.full(mesh.n_elems, amin, dtype=np.float64)
    fracs[sdf_flat < -half_diag] = 1.0

    band_idx = np.flatnonzero(np.abs(sdf_flat) <= half_diag)
    if band_idx.size == 0 or ns == 1:
        fracs[band_idx] = np.where(vox.design_mask.ravel()[band_idx], 1.0, amin)
        return fracs.reshape(mesh.nx, mesh.ny, mesh.nz)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    bmin_a = np.asarray(bmin, dtype=np.float64)
    bmax_a = np.asarray(bmax, dtype=np.float64)
    mesh_origin_min = np.array([0.0, -0.5 * mesh.Ly, -0.5 * mesh.Lz], dtype=np.float64)
    world_centers = mesh.elem_centers + (bmin_a - mesh_origin_min)

    offs = (np.arange(ns, dtype=np.float64) + 0.5) / float(ns) - 0.5
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    rel = np.stack([ox.ravel() * mesh.dx, oy.ravel() * mesh.dy, oz.ravel() * mesh.dz], axis=1)
    n_sub_pts = int(rel.shape[0])

    pts = (world_centers[band_idx, None, :] + rel[None, :, :]).reshape(-1, 3)
    bbox_diag = float(np.linalg.norm(bmax_a - bmin_a))
    eps_surf = 1e-11 * max(bbox_diag, 1.0)
    eps_t = 1e-10 * max(bbox_diag, 1.0)

    dist = _min_distance_to_triangles(pts, verts, tris)
    on_surface = dist <= eps_surf
    inside = np.zeros(pts.shape[0], dtype=bool)
    pending = np.flatnonzero(~on_surface)

    if pending.size > 0:
        x_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        counts, ambig = _ray_cast_parity(
            pts[pending], verts, tris, x_dir, eps_t=eps_t, axis_aligned_x=True
        )
        clear = ~ambig
        inside[pending[clear]] = (counts[clear] % 2) == 1
        pending = pending[ambig]

        if pending.size > 0:
            votes = np.zeros(pending.size, dtype=np.int64)
            still = np.ones(pending.size, dtype=bool)
            for fdir in _FALLBACK_RAY_DIRS:
                loc = np.flatnonzero(still)
                if loc.size == 0:
                    break
                fc, fa = _ray_cast_parity(pts[pending[loc]], verts, tris, fdir, eps_t=eps_t)
                fp = (fc % 2) == 1
                fclear = ~fa
                if np.any(fclear):
                    res_loc = loc[fclear]
                    inside[pending[res_loc]] = fp[fclear]
                    still[res_loc] = False
                votes[loc] += fp.astype(np.int64)
            if np.any(still):
                rem = np.flatnonzero(still)
                inside[pending[rem]] = (votes[rem] * 2) > len(_FALLBACK_RAY_DIRS)

    hit = (inside | on_surface).reshape(band_idx.size, n_sub_pts)
    band_frac = np.maximum(np.mean(hit, axis=1), amin)
    fracs[band_idx] = band_frac
    return fracs.reshape(mesh.nx, mesh.ny, mesh.nz)
