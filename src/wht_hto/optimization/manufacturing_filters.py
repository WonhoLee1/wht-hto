"""OptiStruct-grade manufacturing constraint filter chain (Symmetry, MINDIM, Draw, Extrusion, Langelaar AM Overhang)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate, uniform_filter


def heaviside_projection(rho_f: np.ndarray, beta: float = 4.0, eta: float = 0.5) -> np.ndarray:
    num = np.tanh(beta * eta) + np.tanh(beta * (rho_f - eta))
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return num / den


def apply_mindim_filter_3d(rho: np.ndarray, rx: int = 1, ry: int = 1, rz: int = 1) -> np.ndarray:
    return uniform_filter(np.asarray(rho, dtype=np.float64), size=(2 * rx + 1, 2 * ry + 1, 2 * rz + 1), mode="nearest")


_PLANAR_SYMMETRY_MODES = frozenset(
    {
        "none",
        "1-pln-x",
        "1-pln-y",
        "1-pln-z",
        "2-pln-xy",
        "2-pln-xz",
        "2-pln-yz",
        "3-pln-xyz",
    }
)


def _validate_3d_array(rho: np.ndarray, name: str = "rho") -> np.ndarray:
    """Convert input to an FP64 NumPy array and validate that it is 3D."""
    arr = np.asarray(rho, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array, got shape {arr.shape}.")
    return arr


def _validate_axis_3d(axis: int, name: str = "axis") -> int:
    """Validate and normalize a 3D array axis index to {0, 1, 2}."""
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"{name} must be an integer in {{-3, -2, -1, 0, 1, 2}}, got {axis!r}.")
    ax = int(axis)
    if ax < -3 or ax > 2:
        raise ValueError(f"{name} must be in {{-3, -2, -1, 0, 1, 2}}, got {ax}.")
    return ax % 3


def apply_symmetry_3d(
    rho: np.ndarray,
    mode: str = "1-pln-y",
    *,
    cyclic_order: int = 4,
    cyclic_axis: int = 0,
) -> np.ndarray:
    """Enforce planar reflection symmetry (1-, 2-, or 3-plane) or cyclic rotational symmetry.

    Parameters
    ----------
    rho : np.ndarray
        Input 3D density field.
    mode : str, default="1-pln-y"
        Symmetry mode. Supported values are ``"none"``, ``"1-pln-x"``, ``"1-pln-y"``,
        ``"1-pln-z"``, ``"2-pln-xy"``, ``"2-pln-xz"``, ``"2-pln-yz"``, ``"3-pln-xyz"``,
        and ``"cyclic"``.
    cyclic_order : int, default=4
        Number of rotational symmetry sectors when ``mode="cyclic"`` (must be >= 2).
    cyclic_axis : int, default=0
        Axis perpendicular to the rotational symmetry plane when ``mode="cyclic"``.

    Returns
    -------
    np.ndarray
        Symmetrized 3D density field with dtype ``np.float64``.
    """
    out = _validate_3d_array(rho).copy()

    if mode == "none":
        return out

    if mode == "cyclic":
        if (
            isinstance(cyclic_order, bool)
            or not isinstance(cyclic_order, (int, np.integer))
            or int(cyclic_order) < 2
        ):
            raise ValueError(f"cyclic_order must be an integer >= 2, got {cyclic_order!r}.")
        order = int(cyclic_order)
        ax = _validate_axis_3d(cyclic_axis, name="cyclic_axis")
        plane_axes = tuple(i for i in range(3) if i != ax)
        if order == 4 and out.shape[plane_axes[0]] == out.shape[plane_axes[1]]:
            # Pair opposite rotations first so IEEE-754 commutativity yields zero rot90 drift.
            r0 = out
            r1 = np.rot90(out, k=1, axes=plane_axes)
            r2 = np.rot90(out, k=2, axes=plane_axes)
            r3 = np.rot90(out, k=3, axes=plane_axes)
            return 0.25 * ((r0 + r2) + (r1 + r3))

        acc = out.copy()
        for k in range(1, order):
            angle_deg = k * (360.0 / float(order))
            acc += rotate(
                out,
                angle=angle_deg,
                axes=plane_axes,
                order=1,
                reshape=False,
                mode="nearest",
            )
        return acc / float(order)

    if mode not in _PLANAR_SYMMETRY_MODES:
        valid = ", ".join(sorted(_PLANAR_SYMMETRY_MODES | {"cyclic"}))
        raise ValueError(f"Unknown symmetry mode {mode!r}. Expected one of: {valid}.")

    if mode in ("1-pln-x", "2-pln-xy", "2-pln-xz", "3-pln-xyz"):
        out = 0.5 * (out + out[::-1, :, :])
    if mode in ("1-pln-y", "2-pln-xy", "2-pln-yz", "3-pln-xyz"):
        out = 0.5 * (out + out[:, ::-1, :])
    if mode in ("1-pln-z", "2-pln-xz", "2-pln-yz", "3-pln-xyz"):
        out = 0.5 * (out + out[:, :, ::-1])
    return out


def apply_extrusion_3d(rho: np.ndarray, axis: int = 2) -> np.ndarray:
    """Enforce constant cross-section along extrusion axis (0=X, 1=Y, 2=Z)."""
    arr = np.asarray(rho, dtype=np.float64)
    prof = np.mean(arr, axis=axis, keepdims=True)
    return np.broadcast_to(prof, arr.shape).copy()


def apply_single_draw_3d(rho: np.ndarray, axis: int = 2, reverse: bool = False) -> np.ndarray:
    """Single-direction casting draw filter (monotonic non-increasing density along draw direction; zero undercuts)."""
    arr = np.asarray(rho, dtype=np.float64)
    moved = np.moveaxis(arr, axis, 0)
    if reverse:
        moved = moved[::-1]
    # Exact monotonic envelope (replace with smooth_min for AD sensitivity in Phase 2)
    out = np.minimum.accumulate(moved, axis=0)
    if reverse:
        out = out[::-1]
    return np.moveaxis(out, 0, axis).copy()


def apply_split_draw_3d(
    rho: np.ndarray,
    axis: int = 2,
    split_index: int | None = None,
) -> np.ndarray:
    """Two-half split-mold casting draw filter with zero undercuts on both sides.

    Densities are enforced to be monotonically non-increasing outward from the
    parting plane ``split_index`` along both the forward half ``[s, ..., n-1]``
    and the backward half ``[s-1, ..., 0]``.

    Parameters
    ----------
    rho : np.ndarray
        Input 3D density field.
    axis : int, default=2
        Draw direction axis (0=X, 1=Y, 2=Z).
    split_index : int | None, default=None
        Index ``s`` starting the forward mold half; defaults to ``n // 2``.
        Must satisfy ``0 <= s < n``. When ``s == 0``, only the forward half exists.

    Returns
    -------
    np.ndarray
        Split-draw filtered 3D density field with dtype ``np.float64``.
    """
    arr = _validate_3d_array(rho)
    ax = _validate_axis_3d(axis)
    moved = np.moveaxis(arr, ax, 0)
    n = moved.shape[0]
    if split_index is None:
        s = n // 2
    else:
        if isinstance(split_index, bool) or not isinstance(split_index, (int, np.integer)):
            raise ValueError(f"split_index must be an integer or None, got {split_index!r}.")
        s = int(split_index)
    if s < 0 or s >= n:
        raise ValueError(f"split_index must satisfy 0 <= split_index < {n}, got {s}.")

    out = np.empty_like(moved, dtype=np.float64)
    out[s:] = np.minimum.accumulate(moved[s:], axis=0)
    if s > 0:
        out[:s] = np.minimum.accumulate(moved[:s][::-1], axis=0)[::-1]
    return np.moveaxis(out, 0, ax).copy()


def apply_radial_draw_3d(
    rho: np.ndarray,
    axis: int = 0,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Radial casting draw filter enforcing monotonic non-increasing outer distance shells.

    For each 2D slice orthogonal to ``axis``, voxels are grouped into quantized
    radial distance shells ``round(hypot(i - c0, j - c1), 6)`` sorted ascending
    from ``center`` outward. Every voxel in shell ``s`` is clamped by the running
    minimum cap from inner shells, and the cap is updated with the shell minimum,
    guaranteeing ``max(shell[s+1]) <= min(shell[s])`` (strictly zero radial undercuts).

    Parameters
    ----------
    rho : np.ndarray
        Input 3D density field.
    axis : int, default=0
        Axis orthogonal to the radial draw slices (0=X, 1=Y, 2=Z).
    center : tuple[float, float] | None, default=None
        Slice center ``(c0, c1)`` in transverse index coordinates; defaults to
        ``((n1 - 1) / 2.0, (n2 - 1) / 2.0)``.

    Returns
    -------
    np.ndarray
        Radial-draw filtered 3D density field with dtype ``np.float64``.
    """
    arr = _validate_3d_array(rho)
    ax = _validate_axis_3d(axis)
    moved = np.ascontiguousarray(np.moveaxis(arr, ax, 0), dtype=np.float64)
    n0, n1, n2 = moved.shape

    if center is None:
        c0 = 0.5 * float(n1 - 1)
        c1 = 0.5 * float(n2 - 1)
    else:
        if len(center) != 2:
            raise ValueError(f"center must be a length-2 tuple (c0, c1), got {center!r}.")
        c0, c1 = float(center[0]), float(center[1])
        if not (np.isfinite(c0) and np.isfinite(c1)):
            raise ValueError(f"center coordinates must be finite, got {center!r}.")

    ii, jj = np.indices((n1, n2), dtype=np.float64)
    radii = np.round(np.hypot(ii - c0, jj - c1), 6)
    _, inverse = np.unique(radii.ravel(), return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    counts = np.bincount(inverse)
    shell_groups = np.split(order, np.cumsum(counts)[:-1])

    flat = moved.reshape(n0, n1 * n2)
    out_flat = np.empty_like(flat, dtype=np.float64)
    prev_cap = np.full(n0, np.inf, dtype=np.float64)

    for idx in shell_groups:
        capped = np.minimum(flat[:, idx], prev_cap[:, None])
        out_flat[:, idx] = capped
        prev_cap = np.minimum(prev_cap, np.min(capped, axis=1))

    return np.moveaxis(out_flat.reshape(moved.shape), 0, ax).copy()


def _build_box_avg_matrix_1d(n: int, radius: int) -> np.ndarray:
    """Build exact 1D row-normalized clipped box-averaging matrix of shape ``(n, n)``."""
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        mat[i, lo:hi] = 1.0 / float(hi - lo)
    return mat


def _apply_separable_3d(
    field: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
) -> np.ndarray:
    """Apply the separable 3D linear operator ``Wx (x) Wy (x) Wz`` to a 3D array."""
    nx, ny, nz = field.shape
    tx = (wx @ field.reshape(nx, ny * nz)).reshape(nx, ny, nz)
    txy = wy @ tx
    return txy @ wz.T


def compute_maxdim_penalty_with_grad(
    rho: np.ndarray,
    max_radius_voxels: float = 2.0,
    p_norm: float = 8.0,
    threshold: float = 0.85,
    eps_smooth: float = 1e-4,
) -> tuple[float, np.ndarray]:
    """Compute differentiable Guest/Lazarov local-volume MAXDIM penalty and exact gradient.

    Applies an exact separable normalized box average over clipped windows
    ``[i - r, i + r]`` along each axis (with ``r = max(1, int(round(max_radius_voxels)))``),
    passes the excess over ``threshold`` through a smoothplus ramp, and aggregates
    via a scaled P-norm. The gradient pulls back through the exact transposes
    ``Wx.T``, ``Wy.T``, ``Wz.T`` so both interior and boundary voxels match finite
    differences to full FP64 accuracy.

    Parameters
    ----------
    rho : np.ndarray
        Input 3D density field.
    max_radius_voxels : float, default=2.0
        Half-width of the local averaging window in voxels (must be > 0).
    p_norm : float, default=8.0
        P-norm aggregation exponent (must be >= 1.0).
    threshold : float, default=0.85
        Local mean density threshold above which thickness is penalized.
    eps_smooth : float, default=1e-4
        Smoothing parameter for the smoothplus hinge function (must be > 0).

    Returns
    -------
    tuple[float, np.ndarray]
        ``(penalty_value, gradient)`` where ``gradient`` has the same shape as
        ``rho`` and dtype ``np.float64``.
    """
    arr = _validate_3d_array(rho)
    if arr.size == 0:
        raise ValueError("rho must be non-empty.")
    if not (np.isfinite(max_radius_voxels) and max_radius_voxels > 0.0):
        raise ValueError(f"max_radius_voxels must be finite and > 0, got {max_radius_voxels!r}.")
    if not (np.isfinite(p_norm) and p_norm >= 1.0):
        raise ValueError(f"p_norm must be finite and >= 1.0, got {p_norm!r}.")
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    if not (np.isfinite(eps_smooth) and eps_smooth > 0.0):
        raise ValueError(f"eps_smooth must be finite and > 0, got {eps_smooth!r}.")

    r = max(1, round(max_radius_voxels))
    nx, ny, nz = arr.shape
    wx = _build_box_avg_matrix_1d(nx, r)
    wy = _build_box_avg_matrix_1d(ny, r)
    wz = _build_box_avg_matrix_1d(nz, r)

    m = _apply_separable_3d(arr, wx, wy, wz)
    d = m - float(threshold)
    eps = float(eps_smooth)
    root = np.hypot(d, eps)

    # Cancellation-free smoothplus: for d < 0 use eps^2 / (sqrt(d^2 + eps^2) - d).
    pos = d >= 0.0
    e = np.empty_like(d, dtype=np.float64)
    de_dm = np.empty_like(d, dtype=np.float64)
    e[pos] = 0.5 * (d[pos] + root[pos])
    de_dm[pos] = 0.5 * (1.0 + d[pos] / root[pos])
    e[~pos] = 0.5 * (eps * eps) / (root[~pos] - d[~pos])
    de_dm[~pos] = e[~pos] / root[~pos]

    e_max = float(np.max(e))
    if e_max <= 0.0:
        return 0.0, np.zeros_like(arr, dtype=np.float64)

    scale = max(e_max, 1e-12)
    scaled = e / scale
    pow_p = scaled**p_norm
    mean_pow = float(np.mean(pow_p))
    if mean_pow <= 0.0 or not np.isfinite(mean_pow):
        return 0.0, np.zeros_like(arr, dtype=np.float64)

    val = float(scale * (mean_pow ** (1.0 / p_norm)))
    n_vox = float(arr.size)
    denom = n_vox * (mean_pow ** (1.0 - 1.0 / p_norm))
    dg_de = (scaled ** (p_norm - 1.0)) / denom
    dg_dm = dg_de * de_dm
    grad = _apply_separable_3d(dg_dm, wx.T, wy.T, wz.T)
    return val, grad


def apply_am_overhang_filter_3d(
    rho: np.ndarray,
    build_axis: int = 2,
    p_smooth: float = 20.0,
) -> np.ndarray:
    """
    Langelaar (2017) 3D layer-by-layer 45-degree Additive Manufacturing overhang filter.
    Each voxel in layer k+1 cannot exceed the smooth-max support of its 3x3 base footprint in layer k.
    """
    arr = np.asarray(rho, dtype=np.float64)
    moved = np.moveaxis(arr, build_axis, 0).copy()  # (n_layers, n1, n2)
    n_layers, n1, n2 = moved.shape
    xi = np.zeros_like(moved)
    xi[0] = moved[0]  # Build plate is always fully supported
    ep = 1e-4
    eps = ep**p_smooth  # Langelaar shift: exact 0.0 when unsupported, ~1.0 when supported
    for k in range(1, n_layers):
        prev = np.pad(xi[k - 1], 1, mode="constant", constant_values=0.0)
        # 3x3 supporting footprint (45-deg self-supporting cone for cubic voxels)
        patches = np.stack(
            [prev[di : di + n1, dj : dj + n2] for di in range(3) for dj in range(3)],
            axis=0,
        )
        # Smooth max via shifted p-norm approximation
        s_max = (np.sum(patches**p_smooth, axis=0) + eps) ** (1.0 / p_smooth) - ep
        s_max = np.clip(s_max, 0.0, 1.0)
        # Smooth min(moved[k], s_max)
        a, b = moved[k], s_max
        xi[k] = np.clip(0.5 * (a + b - np.sqrt((a - b) ** 2 + 1e-8)), 0.0, 1.0)
    return np.moveaxis(xi, 0, build_axis)
