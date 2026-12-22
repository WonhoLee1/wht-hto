"""OptiStruct-grade manufacturing constraint filter chain (Symmetry, MINDIM, Draw, Extrusion, Langelaar AM Overhang)."""
from __future__ import annotations

import numpy as np


def heaviside_projection(rho_f: np.ndarray, beta: float = 4.0, eta: float = 0.5) -> np.ndarray:
    num = np.tanh(beta * eta) + np.tanh(beta * (rho_f - eta))
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return num / den


def _mindim_opening_radius_forward_and_vjp(
    rho: np.ndarray,
    rx: int,
    ry: int,
    rz: int,
    smooth_alpha: float = 30.0,
):
    """Differentiable soft morphological opening (erode -> dilate) with exact VJP.

    Uses separable smooth min/max via log-sum-exp averaging (sparse clipped box
    averages on ``exp(±alpha*rho)``), so a constant density field is preserved exactly
    and the output stays within the input range. The VJP is the exact transpose of
    the two box averaging operators. Density inputs are clipped to ``[-1, 2]`` inside
    the exponentials to avoid overflow on out-of-range fields (solver fields are in
    ``[0, 1]`` by construction, so this is inert there).

    Args:
        rho: 3D density field in FP64.
        rx, ry, rz: Non-negative half-widths of the cubic structuring element per axis.
        smooth_alpha: Soft-min/max sharpness (larger -> closer to hard morphological opening).

    Returns:
        Tuple ``(opened, vjp_fn)``. ``opened`` has the same shape as ``rho``;
        ``vjp_fn(grad_out)`` returns ``dL/drho`` for upstream gradient ``grad_out``.
    """
    arr = _validate_3d_array(rho)
    radii: list[int] = []
    for rad, name in ((rx, "rx"), (ry, "ry"), (rz, "rz")):
        if isinstance(rad, bool) or not isinstance(rad, (int, np.integer)):
            raise TypeError(f"{name} must be a non-negative integer, got {rad!r}.")
        if int(rad) < 0:
            raise ValueError(f"{name} must be >= 0, got {rad}.")
        radii.append(int(rad))
    alpha = float(smooth_alpha)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"smooth_alpha must be finite and > 0, got {smooth_alpha!r}.")
    if all(r == 0 for r in radii):
        return arr.copy(), lambda grad_out: np.asarray(grad_out, dtype=np.float64).copy()

    floor = 1e-300
    nx, ny, nz = arr.shape
    wx = _build_box_avg_sparse_1d(nx, radii[0])
    wy = _build_box_avg_sparse_1d(ny, radii[1])
    wz = _build_box_avg_sparse_1d(nz, radii[2])

    def _box_apply(field: np.ndarray, mx, my, mz) -> np.ndarray:
        out = np.asarray(mx @ field.reshape(nx, ny * nz)).reshape(nx, ny, nz)
        out = np.moveaxis(out, 1, 0).reshape(ny, nx * nz)
        out = np.asarray(my @ out).reshape(ny, nx, nz)
        out = np.moveaxis(out, 0, 1)
        out = np.moveaxis(out, 2, 0).reshape(nz, nx * ny)
        out = np.asarray(mz @ out).reshape(nz, nx, ny)
        return np.moveaxis(out, 0, 2)

    arr_c = np.clip(arr, -1.0, 2.0)
    # Erosion (soft min) over the exact clipped box neighborhood.
    exp_neg = np.exp(-alpha * arr_c)
    u = _box_apply(exp_neg, wx, wy, wz)
    eroded = -np.log(np.maximum(u, floor)) / alpha

    # Dilation (soft max) of the eroded field -> morphological opening.
    exp_pos = np.exp(alpha * np.clip(eroded, -1.0, 2.0))
    v = _box_apply(exp_pos, wx, wy, wz)
    opened = np.log(np.maximum(v, floor)) / alpha
    u_safe = np.maximum(u, floor)
    v_safe = np.maximum(v, floor)

    def _vjp(grad_out: np.ndarray) -> np.ndarray:
        g = _validate_3d_array(grad_out, name="grad_out")
        if g.shape != arr.shape:
            raise ValueError(f"grad_out shape {g.shape} does not match rho shape {arr.shape}.")
        g_eroded = exp_pos * _box_apply(g / v_safe, wx.T, wy.T, wz.T)
        return exp_neg * _box_apply(g_eroded / u_safe, wx.T, wy.T, wz.T)

    return opened, _vjp


def apply_mindim_filter_3d(rho: np.ndarray, rx: int = 1, ry: int = 1, rz: int = 1) -> np.ndarray:
    """Apply differentiable soft morphological opening for MINDIM minimum member size.

    Opening (erosion followed by dilation) removes solid features thinner than the
    structuring element while preserving large solid regions and constant fields.

    Args:
        rho: 3D density field.
        rx, ry, rz: Non-negative half-widths (voxels) of the box structuring element.

    Returns:
        Opened FP64 3D density field.
    """
    opened, _ = _mindim_opening_radius_forward_and_vjp(rho, rx, ry, rz)
    return opened


def mindim_opening_forward_and_vjp(
    rho: np.ndarray,
    mindim_voxels: int = 1,
    smooth_alpha: float = 30.0,
):
    """MINDIM morphological opening parameterized by minimum member diameter in voxels.

    ``mindim_voxels <= 1`` disables the filter (identity + identity VJP). For larger
    values the cubic structuring-element half-width is ``max(1, mindim_voxels // 2)``
    voxels (so e.g. 2-3 -> 1, 4-5 -> 2, 6-7 -> 3, 8 -> 4), matching the UI's
    "MINDIM minimum dimension (voxels)" input.

    Returns:
        Tuple ``(opened, vjp_fn)`` with exact reverse-mode VJP.
    """
    if isinstance(mindim_voxels, bool) or not isinstance(mindim_voxels, (int, np.integer)):
        raise TypeError(f"mindim_voxels must be an integer >= 1, got {mindim_voxels!r}.")
    m = int(mindim_voxels)
    if m < 1:
        raise ValueError(f"mindim_voxels must be >= 1, got {mindim_voxels}.")
    if m == 1:
        return _mindim_opening_radius_forward_and_vjp(rho, 0, 0, 0, smooth_alpha=smooth_alpha)
    radius = max(1, m // 2)
    return _mindim_opening_radius_forward_and_vjp(rho, radius, radius, radius, smooth_alpha=smooth_alpha)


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


def _cyclic_gather_indices(plane_shape: tuple[int, int], angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor inverse-rotation gather map for a 2D cyclic symmetry slice."""
    n0, n1 = int(plane_shape[0]), int(plane_shape[1])
    c0 = 0.5 * float(n0 - 1)
    c1 = 0.5 * float(n1 - 1)
    ii, jj = np.indices((n0, n1), dtype=np.float64)
    x = ii - c0
    y = jj - c1
    theta = np.deg2rad(float(angle_deg))
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    # Inverse rotation of output coordinates -> source coordinates (nearest index).
    src_i = ct * x + st * y + c0
    src_j = -st * x + ct * y + c1
    i0 = np.clip(np.rint(src_i).astype(np.intp), 0, n0 - 1)
    i1 = np.clip(np.rint(src_j).astype(np.intp), 0, n1 - 1)
    return i0, i1


def _cyclic_symmetry_gather(arr: np.ndarray, plane_axes: tuple[int, int], order: int) -> np.ndarray:
    """Average over ``order`` discrete nearest-neighbor rotations (exact gather operator)."""
    moved = np.ascontiguousarray(np.moveaxis(arr, plane_axes, (0, 1)), dtype=np.float64)
    acc = moved.copy()
    for k in range(1, order):
        i0, i1 = _cyclic_gather_indices(moved.shape[:2], k * 360.0 / float(order))
        acc += moved[i0, i1]
    acc /= float(order)
    return np.moveaxis(acc, (0, 1), plane_axes).copy()


def _cyclic_symmetry_adjoint_gather(grad: np.ndarray, plane_axes: tuple[int, int], order: int) -> np.ndarray:
    """Exact transpose of :func:`_cyclic_symmetry_gather` (gather transpose = scatter-add)."""
    moved = np.ascontiguousarray(np.moveaxis(grad, plane_axes, (0, 1)), dtype=np.float64)
    n0, n1, n_rest = moved.shape
    out_flat = moved.reshape(n0 * n1, n_rest).copy()
    for k in range(1, order):
        i0, i1 = _cyclic_gather_indices((n0, n1), k * 360.0 / float(order))
        idx = (i0 * n1 + i1).ravel()
        np.add.at(out_flat, idx, moved.reshape(n0 * n1, n_rest))
    out = (out_flat / float(order)).reshape(n0, n1, n_rest)
    return np.moveaxis(out, (0, 1), plane_axes).copy()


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
        return _cyclic_symmetry_gather(out, plane_axes, order)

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


def _build_box_avg_sparse_1d(n: int, radius: int):
    """Build exact 1D row-normalized clipped box-averaging matrix as CSR sparse (banded)."""
    from scipy import sparse

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        w = 1.0 / float(hi - lo)
        for j in range(lo, hi):
            rows.append(i)
            cols.append(j)
            data.append(w)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)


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


def apply_symmetry_adjoint_3d(
    grad: np.ndarray,
    mode: str = "1-pln-y",
    *,
    cyclic_order: int = 4,
    cyclic_axis: int = 0,
) -> np.ndarray:
    """Apply the adjoint (transpose) of ``apply_symmetry_3d``.

    Planar symmetries (``1-pln-*``, ``2-pln-*``, ``3-pln-xyz``) and 4-fold square
    cyclic symmetry are strictly self-adjoint (``S^T == S``). General cyclic orders
    use the exact transpose of the nearest-neighbor gather operator (scatter-add) so
    reverse-mode sensitivities match finite differences even on non-square grids.
    """
    arr = _validate_3d_array(grad, name="grad")
    if mode == "none":
        return arr.copy()
    if mode == "cyclic":
        if isinstance(cyclic_order, bool) or not isinstance(cyclic_order, (int, np.integer)) or int(cyclic_order) < 2:
            raise ValueError(f"cyclic_order must be an integer >= 2, got {cyclic_order!r}.")
        order = int(cyclic_order)
        ax = _validate_axis_3d(cyclic_axis, name="cyclic_axis")
        plane_axes = tuple(i for i in range(3) if i != ax)
        if order == 4 and arr.shape[plane_axes[0]] == arr.shape[plane_axes[1]]:
            return apply_symmetry_3d(arr, mode="cyclic", cyclic_order=4, cyclic_axis=ax)
        return _cyclic_symmetry_adjoint_gather(arr, plane_axes, order)
    return apply_symmetry_3d(arr, mode=mode)


def apply_extrusion_adjoint_3d(grad: np.ndarray, axis: int = 2) -> np.ndarray:
    """Exact adjoint of ``apply_extrusion_3d`` (orthogonal projection is symmetric)."""
    return apply_extrusion_3d(grad, axis=axis)


def _smooth_min_step(a: np.ndarray, b: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diff = a - b
    r = np.sqrt(diff * diff + eps * eps)
    val = 0.5 * (a + b - r)
    dm_da = 0.5 * (1.0 - diff / r)
    dm_db = 1.0 - dm_da
    return val, dm_da, dm_db


def single_draw_forward_and_vjp(
    rho: np.ndarray,
    axis: int = 2,
    reverse: bool = False,
    eps: float = 1e-4,
):
    """Differentiable smooth-min single-direction draw filter returning ``(out, vjp_fn)``."""
    arr = _validate_3d_array(rho)
    ax = _validate_axis_3d(axis)
    moved = np.moveaxis(arr, ax, 0)
    if reverse:
        moved = moved[::-1]
    moved = np.ascontiguousarray(moved, dtype=np.float64)
    n = moved.shape[0]
    out = np.empty_like(moved, dtype=np.float64)
    da_hist = np.empty_like(moved, dtype=np.float64)
    db_hist = np.empty_like(moved, dtype=np.float64)
    out[0] = moved[0]
    for k in range(1, n):
        out[k], da_hist[k], db_hist[k] = _smooth_min_step(out[k - 1], moved[k], eps)
    out_res = out[::-1] if reverse else out
    out_res = np.moveaxis(out_res, 0, ax).copy()

    def _vjp(grad_out: np.ndarray) -> np.ndarray:
        g_m = np.moveaxis(_validate_3d_array(grad_out, name="grad_out"), ax, 0)
        if reverse:
            g_m = g_m[::-1]
        g_out = np.ascontiguousarray(g_m, dtype=np.float64).copy()
        g_in = np.zeros_like(g_out, dtype=np.float64)
        for k in range(n - 1, 0, -1):
            gk = g_out[k]
            g_in[k] += gk * db_hist[k]
            g_out[k - 1] += gk * da_hist[k]
        g_in[0] += g_out[0]
        if reverse:
            g_in = g_in[::-1]
        return np.moveaxis(g_in, 0, ax).copy()

    return out_res, _vjp


def split_draw_forward_and_vjp(
    rho: np.ndarray,
    axis: int = 2,
    split_index: int | None = None,
    eps: float = 1e-4,
):
    """Differentiable smooth-min split-mold draw filter returning ``(out, vjp_fn)``."""
    arr = _validate_3d_array(rho)
    ax = _validate_axis_3d(axis)
    moved = np.ascontiguousarray(np.moveaxis(arr, ax, 0), dtype=np.float64)
    n = moved.shape[0]
    if split_index is None:
        s = n // 2
    else:
        if isinstance(split_index, bool) or not isinstance(split_index, (int, np.integer)):
            raise ValueError(f"split_index must be an integer or None, got {split_index!r}.")
        s = int(split_index)
    if s < 0 or s >= n:
        raise ValueError(f"split_index must satisfy 0 <= split_index < {n}, got {s}.")

    fwd_in = np.moveaxis(moved[s:], 0, ax)
    fwd_out, fwd_vjp = single_draw_forward_and_vjp(fwd_in, axis=ax, reverse=False, eps=eps)
    out = np.empty_like(moved, dtype=np.float64)
    out[s:] = np.moveaxis(fwd_out, ax, 0)
    bwd_vjp = None
    if s > 0:
        bwd_in = np.moveaxis(moved[:s], 0, ax)
        bwd_out, bwd_vjp = single_draw_forward_and_vjp(bwd_in, axis=ax, reverse=True, eps=eps)
        out[:s] = np.moveaxis(bwd_out, ax, 0)
    out_res = np.moveaxis(out, 0, ax).copy()

    def _vjp(grad_out: np.ndarray) -> np.ndarray:
        g_m = np.moveaxis(_validate_3d_array(grad_out, name="grad_out"), ax, 0)
        g_in = np.empty_like(g_m, dtype=np.float64)
        g_in[s:] = np.moveaxis(fwd_vjp(np.moveaxis(g_m[s:], 0, ax)), ax, 0)
        if s > 0 and bwd_vjp is not None:
            g_in[:s] = np.moveaxis(bwd_vjp(np.moveaxis(g_m[:s], 0, ax)), ax, 0)
        return np.moveaxis(g_in, 0, ax).copy()

    return out_res, _vjp


def radial_draw_forward_and_vjp(
    rho: np.ndarray,
    axis: int = 0,
    center: tuple[float, float] | None = None,
    eps: float = 1e-4,
):
    """Differentiable smooth-min radial casting draw filter returning ``(out, vjp_fn)``."""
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
    shell_records: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[tuple[np.ndarray, np.ndarray]]]] = []

    prev_cap: np.ndarray | None = None
    for s_idx, idx in enumerate(shell_groups):
        if s_idx == 0 or prev_cap is None:
            capped = flat[:, idx].copy()
            da_cap = None
            db_cap = None
        else:
            capped, da_cap, db_cap = _smooth_min_step(flat[:, idx], prev_cap[:, None], eps)
        out_flat[:, idx] = capped

        # Differentiable shell reduction via smooth-min fold across shell voxels.
        fold_hist: list[tuple[np.ndarray, np.ndarray]] = []
        cap_next = capped[:, 0]
        for m in range(1, idx.size):
            cap_next, da_f, db_f = _smooth_min_step(cap_next, capped[:, m], eps)
            fold_hist.append((da_f, db_f))
        if prev_cap is not None:
            cap_next, da_p, db_p = _smooth_min_step(prev_cap, cap_next, eps)
            fold_hist.append((da_p, db_p))
        shell_records.append((idx, da_cap, db_cap, fold_hist))
        prev_cap = cap_next

    out_res = np.moveaxis(out_flat.reshape(moved.shape), 0, ax).copy()

    def _vjp(grad_out: np.ndarray) -> np.ndarray:
        g_m = np.ascontiguousarray(np.moveaxis(_validate_3d_array(grad_out, name="grad_out"), ax, 0), dtype=np.float64)
        g_flat = g_m.reshape(n0, n1 * n2)
        g_in = np.zeros_like(g_flat, dtype=np.float64)
        g_prev_cap = np.zeros(n0, dtype=np.float64)

        for s_idx in range(len(shell_records) - 1, -1, -1):
            idx, da_cap, db_cap, fold_hist = shell_records[s_idx]
            g_capped = g_flat[:, idx].copy()
            if s_idx < len(shell_records) - 1:
                g_cur = g_prev_cap
                pos = len(fold_hist) - 1
                g_prev_out = np.zeros(n0, dtype=np.float64)
                if s_idx > 0:
                    da_p, db_p = fold_hist[pos]
                    pos -= 1
                    g_prev_out += g_cur * da_p
                    g_cur = g_cur * db_p
                for m in range(idx.size - 1, 0, -1):
                    da_f, db_f = fold_hist[pos]
                    pos -= 1
                    g_capped[:, m] += g_cur * db_f
                    g_cur = g_cur * da_f
                g_capped[:, 0] += g_cur
                g_prev_cap = g_prev_out
            else:
                g_prev_cap = np.zeros(n0, dtype=np.float64)

            if da_cap is None or db_cap is None:
                g_in[:, idx] += g_capped
            else:
                g_in[:, idx] += g_capped * da_cap
                g_prev_cap += np.sum(g_capped * db_cap, axis=1)

        return np.moveaxis(g_in.reshape(moved.shape), 0, ax).copy()

    return out_res, _vjp


def am_overhang_forward_and_vjp(
    rho: np.ndarray,
    build_axis: int = 2,
    p_smooth: float = 40.0,
):
    """Langelaar (2017) 3D 45-deg AM overhang filter with exact reverse-mode VJP.

    Uses Langelaar's calibrated ``(P, Q)`` exponent pair ``Q = P - log2(9)`` so a
    uniform patch at density ``<= 0.5`` never overshoots ``0.5`` under the 3x3
    smooth-max operator while preserving exact ``1.0`` support for solid voxels.
    Returns ``(out, vjp_fn)``.
    """
    arr = _validate_3d_array(rho)
    ax = _validate_axis_3d(build_axis)
    moved = np.ascontiguousarray(np.moveaxis(arr, ax, 0), dtype=np.float64)
    n_layers, n1, n2 = moved.shape
    xi = np.zeros_like(moved, dtype=np.float64)
    xi[0] = moved[0]
    p_exp = float(p_smooth)
    q_exp = max(1.0, p_exp - float(np.log2(9.0)))
    ep = 1e-4
    eps = ep ** p_exp
    eps_min = 1e-8

    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(1, n_layers):
        prev = np.pad(xi[k - 1], 1, mode="constant", constant_values=0.0)
        patches = np.stack(
            [prev[di : di + n1, dj : dj + n2] for di in range(3) for dj in range(3)],
            axis=0,
        )
        p_pos = np.maximum(patches, 0.0)
        denom = np.sum(p_pos ** p_exp, axis=0) + eps
        s_raw = denom ** (1.0 / q_exp) - ep
        in_range = (s_raw > 0.0) & (s_raw < 1.0)
        s_max = np.clip(s_raw, 0.0, 1.0)
        a = moved[k]
        b = s_max
        diff = a - b
        r = np.sqrt(diff * diff + eps_min)
        xi_raw = 0.5 * (a + b - r)
        xi_in = (xi_raw > 0.0) & (xi_raw < 1.0)
        xi[k] = np.clip(xi_raw, 0.0, 1.0)
        da = 0.5 * (1.0 - diff / r)
        db = 1.0 - da
        records.append((p_pos, denom, in_range, xi_in, da, db))

    out_res = np.moveaxis(xi, 0, ax).copy()

    def _vjp(grad_out: np.ndarray) -> np.ndarray:
        g_xi = np.ascontiguousarray(np.moveaxis(_validate_3d_array(grad_out, name="grad_out"), ax, 0), dtype=np.float64).copy()
        g_in = np.zeros_like(g_xi, dtype=np.float64)
        pq_ratio = p_exp / q_exp
        for k in range(n_layers - 1, 0, -1):
            p_pos, denom, in_range, xi_in, da, db = records[k - 1]
            gk = np.where(xi_in, g_xi[k], 0.0)
            g_in[k] += gk * da
            g_smax = np.where(in_range, gk * db, 0.0)
            # d(s_raw)/d(patch_m) = (P / Q) * denom^(1/Q - 1) * patch_m^(P - 1)
            scale = g_smax * pq_ratio * (denom ** (1.0 / q_exp - 1.0))
            g_prev_pad = np.zeros((n1 + 2, n2 + 2), dtype=np.float64)
            idx_m = 0
            for di in range(3):
                for dj in range(3):
                    g_prev_pad[di : di + n1, dj : dj + n2] += scale * (p_pos[idx_m] ** (p_exp - 1.0))
                    idx_m += 1
            g_xi[k - 1] += g_prev_pad[1 : 1 + n1, 1 : 1 + n2]
        g_in[0] += g_xi[0]
        return np.moveaxis(g_in, 0, ax).copy()

    return out_res, _vjp
