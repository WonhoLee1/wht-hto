"""Exposed-face solid 3D hexahedral voxel block renderer (Poly3DCollection + directional shading; no scatter)."""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DEFAULT_CMAP_NAME: str = "pasteljet"
_PASTELJET_STOPS: tuple[str, ...] = (
    "#5B7CFA",
    "#67B7E8",
    "#7ADBC4",
    "#B2E89B",
    "#F8E58C",
    "#F6AD70",
    "#E86A6A",
)


def register_pasteljet_colormap() -> LinearSegmentedColormap:
    """Register the custom soft ``pasteljet`` colormap with Matplotlib if absent.

    Returns:
        The registered ``LinearSegmentedColormap`` named ``"pasteljet"``.
    """
    if DEFAULT_CMAP_NAME in matplotlib.colormaps:
        return matplotlib.colormaps[DEFAULT_CMAP_NAME]  # type: ignore[return-value]
    cmap = LinearSegmentedColormap.from_list(DEFAULT_CMAP_NAME, list(_PASTELJET_STOPS), N=256)
    matplotlib.colormaps.register(cmap, name=DEFAULT_CMAP_NAME)
    return cmap


register_pasteljet_colormap()


def render_voxel_blocks_3d(
    ax,
    solid: np.ndarray,
    values: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    vmax: float,
    cmap_name: str = DEFAULT_CMAP_NAME,
):
    """Render exposed outer faces of solid 3D hexahedral voxels with directional Lambert-like shading."""
    solid = np.asarray(solid, dtype=bool)
    nx, ny, nz = solid.shape
    if cmap_name == DEFAULT_CMAP_NAME and DEFAULT_CMAP_NAME not in matplotlib.colormaps:
        register_pasteljet_colormap()
    cmap = matplotlib.colormaps[cmap_name]
    vmax_safe = float(vmax) if np.isfinite(vmax) else 1.0
    vmax_safe = max(vmax_safe, 1e-12)
    norm = Normalize(vmin=0.0, vmax=vmax_safe)
    vals_safe = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=vmax_safe, neginf=0.0)

    pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    pad[1:-1, 1:-1, 1:-1] = solid

    faces = []
    face_colors = []
    dir_specs = [
        ("z+", ~pad[1:-1, 1:-1, 2:], 1.00),
        ("y-", ~pad[1:-1, 0:-2, 1:-1], 0.92),
        ("x+", ~pad[2:, 1:-1, 1:-1], 0.86),
        ("x-", ~pad[0:-2, 1:-1, 1:-1], 0.78),
        ("y+", ~pad[1:-1, 2:, 1:-1], 0.72),
        ("z-", ~pad[1:-1, 1:-1, 0:-2], 0.65),
    ]

    for dname, exposed_nbr, shade in dir_specs:
        mask = solid & exposed_nbr
        ii, jj, kk = np.nonzero(mask)
        if len(ii) == 0:
            continue
        x0, x1 = xs[ii], xs[ii + 1]
        y0, y1 = ys[jj], ys[jj + 1]
        z0, z1 = zs[kk], zs[kk + 1]
        if dname == "z+":
            verts = np.stack([np.stack([x0, y0, z1], 1), np.stack([x1, y0, z1], 1), np.stack([x1, y1, z1], 1), np.stack([x0, y1, z1], 1)], 1)
        elif dname == "z-":
            verts = np.stack([np.stack([x0, y0, z0], 1), np.stack([x0, y1, z0], 1), np.stack([x1, y1, z0], 1), np.stack([x1, y0, z0], 1)], 1)
        elif dname == "y-":
            verts = np.stack([np.stack([x0, y0, z0], 1), np.stack([x1, y0, z0], 1), np.stack([x1, y0, z1], 1), np.stack([x0, y0, z1], 1)], 1)
        elif dname == "y+":
            verts = np.stack([np.stack([x0, y1, z0], 1), np.stack([x0, y1, z1], 1), np.stack([x1, y1, z1], 1), np.stack([x1, y1, z0], 1)], 1)
        elif dname == "x+":
            verts = np.stack([np.stack([x1, y0, z0], 1), np.stack([x1, y1, z0], 1), np.stack([x1, y1, z1], 1), np.stack([x1, y0, z1], 1)], 1)
        else:
            verts = np.stack([np.stack([x0, y0, z0], 1), np.stack([x0, y0, z1], 1), np.stack([x0, y1, z1], 1), np.stack([x0, y1, z0], 1)], 1)

        rgba = cmap(norm(np.clip(vals_safe[ii, jj, kk], 0.0, vmax_safe)))
        rgba[:, :3] = np.clip(rgba[:, :3] * shade, 0.0, 1.0)
        rgba[:, 3] = 1.0
        faces.append(verts)
        face_colors.append(rgba)

    if faces:
        poly = Poly3DCollection(
            np.concatenate(faces, axis=0),
            facecolors=np.concatenate(face_colors, axis=0),
            edgecolors=(0.05, 0.05, 0.05, 0.25),
            linewidths=0.22,
        )
        ax.add_collection3d(poly)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_zlim(zs[0], zs[-1])
    span_x = max(float(xs[-1] - xs[0]), 1e-12)
    span_y = max(float(ys[-1] - ys[0]), 1e-12)
    span_z = max(float(zs[-1] - zs[0]), 1e-12)
    ax.set_box_aspect((span_x, span_y, span_z))
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    return mappable
