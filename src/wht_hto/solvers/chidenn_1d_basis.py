"""1D C-HiDeNN convolution basis (p=2, s=1, a=2.5) with boundary 3-node MLS completeness."""
from __future__ import annotations

import math

import numpy as np


def _cubic_bspline(r: np.ndarray) -> np.ndarray:
    out = np.zeros_like(r, dtype=np.float64)
    m1 = r < 0.5
    m2 = (r >= 0.5) & (r < 1.0)
    r1 = r[m1]
    r2 = r[m2]
    out[m1] = (2.0 / 3.0) - 4.0 * r1**2 + 4.0 * r1**3
    out[m2] = (4.0 / 3.0) - 4.0 * r2 + 4.0 * r2**2 - (4.0 / 3.0) * r2**3
    return out


def _cubic_bspline_deriv(r: np.ndarray) -> np.ndarray:
    """First derivative of the cubic B-spline kernel with respect to normalized radius ``r``."""
    out = np.zeros_like(r, dtype=np.float64)
    m1 = r < 0.5
    m2 = (r >= 0.5) & (r < 1.0)
    r1 = r[m1]
    r2 = r[m2]
    out[m1] = -8.0 * r1 + 12.0 * r1**2
    out[m2] = -4.0 * (1.0 - r2) ** 2
    return out


def _mls_1d_weights_and_deriv(
    x_eval: float, x_patch: np.ndarray, a_rad: float, p_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1D MLS weights and analytical first spatial derivatives.

    Applies conditional Tikhonov regularization only when the moment matrix is
    ill-conditioned (``cond > 1e12``) so well-conditioned patches preserve
    machine-precision polynomial completeness and partition of unity.
    """
    deg = min(p_order, len(x_patch) - 1)
    diff = x_eval - x_patch
    r = np.abs(diff) / a_rad
    w = _cubic_bspline(r) + 1e-12
    dw = _cubic_bspline_deriv(r) * np.sign(diff) / a_rad
    d = diff / a_rad
    P = np.vstack([d**k for k in range(deg + 1)])
    dP = np.zeros_like(P)
    for k in range(1, deg + 1):
        dP[k] = (float(k) / a_rad) * (d ** (k - 1))
    M = (P * w) @ P.T
    try:
        cond = float(np.linalg.cond(M))
    except np.linalg.LinAlgError:
        cond = float("inf")
    if (not np.isfinite(cond)) or cond > 1e12:
        M = M + 1e-13 * np.eye(deg + 1)
    rhs = np.zeros(deg + 1, dtype=np.float64)
    rhs[0] = 1.0
    c = np.linalg.solve(M, rhs)
    dM = (dP * w + P * dw) @ P.T + (P * w) @ dP.T
    dc = -np.linalg.solve(M, dM @ c)
    cP = c @ P
    W = cP * w
    dW = (dc @ P + c @ dP) * w + cP * dw
    return W, dW


def _mls_1d_weights(x_eval: float, x_patch: np.ndarray, a_rad: float, p_order: int) -> np.ndarray:
    return _mls_1d_weights_and_deriv(x_eval, x_patch, a_rad, p_order)[0]


def build_1d_element_basis(
    n_elem: int,
    L: float,
    use_chidenn: bool = False,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
    active_elem_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Precompute 1D element integral matrices (Me, De, Se) and 1-pt midpoint reduced matrices
    (Me_1pt, De_1pt, Se_1pt) in FP64.

    Boundary nodes use a 3-node MLS patch so both p=2 polynomial completeness and Kronecker-delta
    hold (supports ``n_elem >= 2``). When ``active_elem_mask`` is supplied with ``use_chidenn=True``,
    patches on active elements are clipped to the contiguous active segment containing ``e`` so
    void interfaces are never smeared across discontinuities.
    """
    if n_elem < 1:
        raise ValueError(f"n_elem must be >= 1, got {n_elem}.")
    if L <= 0.0:
        raise ValueError(f"Domain length L must be positive, got {L}.")
    if a_dilation <= 1.0:
        raise ValueError(f"a_dilation must be > 1.0, got {a_dilation}.")
    n_nodes = n_elem + 1
    h = L / n_elem
    xs = np.linspace(0.0, L, n_nodes, dtype=np.float64)
    act_mask = (
        None
        if active_elem_mask is None
        else np.asarray(active_elem_mask, dtype=bool).ravel()
    )
    if act_mask is not None and act_mask.size != n_elem:
        raise ValueError(f"active_elem_mask must have length {n_elem}, got {act_mask.size}.")

    gp_xi = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)], dtype=np.float64)
    gp_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)

    max_local = 2 if not use_chidenn else (2 + 2 * s_patch)
    elem_nodes = np.zeros((n_elem, max_local), dtype=np.int32)
    elem_n_act = np.zeros(n_elem, dtype=np.int32)
    Me = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    De = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    Se = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    Me_1pt = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    De_1pt = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    Se_1pt = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    phi_mid = np.zeros((n_elem, max_local), dtype=np.float64)
    dphi_mid = np.zeros((n_elem, max_local), dtype=np.float64)
    phi_gp2 = np.zeros((n_elem, 2, max_local), dtype=np.float64)
    dphi_gp2 = np.zeros((n_elem, 2, max_local), dtype=np.float64)
    gp2_xi = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))

    def _elem_active_bounds(e: int) -> tuple[int, int]:
        if act_mask is None or not act_mask[e]:
            return 0, n_nodes - 1
        e_lo = e
        while e_lo > 0 and act_mask[e_lo - 1]:
            e_lo -= 1
        e_hi = e
        while e_hi < n_elem - 1 and act_mask[e_hi + 1]:
            e_hi += 1
        return e_lo, e_hi + 1

    def eval_basis_and_deriv(
        e: int, x_val: float, act_nodes: np.ndarray, n_lo: int, n_hi: int
    ) -> tuple[np.ndarray, np.ndarray]:
        x0, x1 = xs[e], xs[e + 1]
        N0 = (x1 - x_val) / h
        N1 = (x_val - x0) / h
        dN0 = -1.0 / h
        dN1 = 1.0 / h
        phi = np.zeros(len(act_nodes), dtype=np.float64)
        dphi = np.zeros(len(act_nodes), dtype=np.float64)
        node_to_loc = {int(nd): idx for idx, nd in enumerate(act_nodes)}
        if not use_chidenn or (n_hi - n_lo + 1) < 3:
            if e in node_to_loc:
                idx = node_to_loc[e]
                phi[idx] = N0
                dphi[idx] = dN0
            if (e + 1) in node_to_loc:
                idx = node_to_loc[e + 1]
                phi[idx] = N1
                dphi[idx] = dN1
            return phi, dphi
        a_rad = a_dilation * h
        patch_w = 2 * s_patch + 1
        for k_node, Nk, dNk in ((e, N0, dN0), (e + 1, N1, dN1)):
            if k_node == n_lo:
                patch = np.arange(n_lo, min(n_hi + 1, n_lo + patch_w), dtype=np.int32)
            elif k_node == n_hi:
                patch = np.arange(max(n_lo, n_hi - (patch_w - 1)), n_hi + 1, dtype=np.int32)
            else:
                patch = np.arange(max(n_lo, k_node - s_patch), min(n_hi, k_node + s_patch) + 1, dtype=np.int32)
            W, dW = _mls_1d_weights_and_deriv(x_val, xs[patch], a_rad, p_order)
            for nd, wv, dwv in zip(patch, W, dW):
                nd_i = int(nd)
                if nd_i in node_to_loc:
                    idx = node_to_loc[nd_i]
                    phi[idx] += Nk * wv
                    dphi[idx] += dNk * wv + Nk * dwv
        return phi, dphi

    for e in range(n_elem):
        n_lo, n_hi = _elem_active_bounds(e)
        if not use_chidenn or (n_hi - n_lo + 1) < 3:
            act = np.array([e, e + 1], dtype=np.int32)
        else:
            lo = max(n_lo, e - s_patch)
            hi = min(n_hi, e + 1 + s_patch)
            if e == n_lo:
                hi = max(hi, min(n_hi, n_lo + 2 * s_patch))
            if e == n_hi - 1:
                lo = min(lo, max(n_lo, n_hi - 2 * s_patch))
            act = np.arange(lo, hi + 1, dtype=np.int32)
        m = len(act)
        elem_nodes[e, :m] = act
        elem_n_act[e] = m
        x_mid = 0.5 * (xs[e] + xs[e + 1])
        half_h = 0.5 * h
        for xi, w in zip(gp_xi, gp_w):
            xg = x_mid + half_h * xi
            phi, dphi = eval_basis_and_deriv(e, xg, act, n_lo, n_hi)
            jw = half_h * w
            Me[e, :m, :m] += jw * np.outer(phi, phi)
            De[e, :m, :m] += jw * np.outer(phi, dphi)
            Se[e, :m, :m] += jw * np.outer(dphi, dphi)
        # Precompute centroid and 2-point Gauss values/derivatives for exact C-HiDeNN stress & 1-pt B-bar
        phi_mid[e, :m], dphi_mid[e, :m] = eval_basis_and_deriv(e, x_mid, act, n_lo, n_hi)
        for g_i, xi_g in enumerate(gp2_xi):
            xg = x_mid + half_h * xi_g
            phi_gp2[e, g_i, :m], dphi_gp2[e, g_i, :m] = eval_basis_and_deriv(e, xg, act, n_lo, n_hi)
        pm = phi_mid[e, :m]
        dm = dphi_mid[e, :m]
        Me_1pt[e, :m, :m] = h * np.outer(pm, pm)
        De_1pt[e, :m, :m] = h * np.outer(pm, dm)
        Se_1pt[e, :m, :m] = h * np.outer(dm, dm)

    Me = 0.5 * (Me + np.swapaxes(Me, 1, 2))
    Se = 0.5 * (Se + np.swapaxes(Se, 1, 2))
    Me_1pt = 0.5 * (Me_1pt + np.swapaxes(Me_1pt, 1, 2))
    Se_1pt = 0.5 * (Se_1pt + np.swapaxes(Se_1pt, 1, 2))
    return {
        "xs": xs,
        "elem_nodes": elem_nodes,
        "elem_n_act": elem_n_act,
        "Me": Me,
        "De": De,
        "Se": Se,
        "Me_1pt": Me_1pt,
        "De_1pt": De_1pt,
        "Se_1pt": Se_1pt,
        "phi_mid": phi_mid,
        "dphi_mid": dphi_mid,
        "phi_gp2": phi_gp2,
        "dphi_gp2": dphi_gp2,
    }


def eval_chidenn_1d_weights(
    x_eval: float,
    knots: np.ndarray,
    *,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
) -> np.ndarray:
    """Evaluate local 1D C-HiDeNN interpolation weights on arbitrary strictly increasing knots.

    Preserves Kronecker-delta interpolation at every knot, partition of unity, and local
    ``p_order`` polynomial completeness via boundary 3-node MLS patches while avoiding
    global Runge oscillation and singular moment matrices during OOD extrapolation.

    Args:
        x_eval: Target scalar coordinate or parameter value.
        knots: Strictly increasing 1D array of knot coordinates.
        p_order: Local MLS polynomial reproduction order (default ``2``).
        s_patch: Local patch hop half-width around each element node (default ``1``).
        a_dilation: Kernel dilation multiplier (> 1.0) over local patch spacing.

    Returns:
        1D FP64 weight vector ``phi`` of length ``len(knots)``.
    """
    k_arr = np.asarray(knots, dtype=np.float64).ravel()
    n = int(k_arr.size)
    if n < 1:
        raise ValueError("knots must contain at least one coordinate.")
    if n > 1 and np.any(np.diff(k_arr) <= 0.0):
        raise ValueError("knots must be strictly increasing.")
    if a_dilation <= 1.0:
        raise ValueError(f"a_dilation must be > 1.0, got {a_dilation}.")
    if s_patch < 1:
        raise ValueError(f"s_patch must be >= 1, got {s_patch}.")

    x_val = float(x_eval)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    # Exact Kronecker-delta fast path at training knots (eliminates 1e-12 MLS ridge drift)
    span = max(float(k_arr[-1] - k_arr[0]), 1.0)
    near_knot = np.flatnonzero(np.abs(k_arr - x_val) <= 1e-14 * span)
    if near_knot.size > 0:
        phi_exact = np.zeros(n, dtype=np.float64)
        phi_exact[int(near_knot[0])] = 1.0
        return phi_exact
    if n == 2:
        h = float(k_arr[1] - k_arr[0])
        return np.array([(k_arr[1] - x_val) / h, (x_val - k_arr[0]) / h], dtype=np.float64)

    # Locate owning interval; clamp to boundary interval for stable local OOD extrapolation
    e = int(np.clip(int(np.searchsorted(k_arr, x_val, side="right")) - 1, 0, n - 2))
    x0 = float(k_arr[e])
    x1 = float(k_arr[e + 1])
    h_e = x1 - x0
    n0 = (x1 - x_val) / h_e
    n1 = (x_val - x0) / h_e

    phi = np.zeros(n, dtype=np.float64)
    patch_width = 2 * int(s_patch) + 1
    for k_node, nk in ((e, n0), (e + 1, n1)):
        if k_node == 0:
            patch = np.arange(0, min(n, patch_width), dtype=np.int32)
        elif k_node == n - 1:
            patch = np.arange(max(0, n - patch_width), n, dtype=np.int32)
        else:
            lo = max(0, k_node - int(s_patch))
            hi = min(n - 1, k_node + int(s_patch))
            patch = np.arange(lo, hi + 1, dtype=np.int32)
        pts = k_arr[patch]
        h_patch = max(float(pts[-1] - pts[0]) / max(int(pts.size) - 1, 1), 1e-12)
        max_dist = float(np.max(np.abs(x_val - pts)))
        a_rad = max(float(a_dilation) * h_patch, max_dist * 1.05 + 1e-12)
        w = _mls_1d_weights(x_val, pts, a_rad, int(p_order))
        phi[patch] += nk * w
    return phi
