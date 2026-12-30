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


def _mls_1d_weights(x_eval: float, x_patch: np.ndarray, a_rad: float, p_order: int) -> np.ndarray:
    deg = min(p_order, len(x_patch) - 1)
    r = np.abs(x_eval - x_patch) / a_rad
    w = _cubic_bspline(r) + 1e-12
    d = (x_eval - x_patch) / a_rad
    P = np.vstack([d**k for k in range(deg + 1)])
    M = (P * w) @ P.T + 1e-13 * np.eye(deg + 1)
    rhs = np.zeros(deg + 1, dtype=np.float64)
    rhs[0] = 1.0
    c = np.linalg.solve(M, rhs)
    return (c @ P) * w


def build_1d_element_basis(
    n_elem: int,
    L: float,
    use_chidenn: bool = False,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
) -> dict[str, np.ndarray]:
    """
    Precompute 1D element integral matrices (Me, De, Se) in FP64.
    Boundary nodes use a 3-node MLS patch so both p=2 polynomial completeness and Kronecker-delta hold.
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

    gp_xi = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)], dtype=np.float64)
    gp_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)

    max_local = 2 if not use_chidenn else (2 + 2 * s_patch)
    elem_nodes = np.zeros((n_elem, max_local), dtype=np.int32)
    elem_n_act = np.zeros(n_elem, dtype=np.int32)
    Me = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    De = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    Se = np.zeros((n_elem, max_local, max_local), dtype=np.float64)
    phi_mid = np.zeros((n_elem, max_local), dtype=np.float64)
    dphi_mid = np.zeros((n_elem, max_local), dtype=np.float64)
    phi_gp2 = np.zeros((n_elem, 2, max_local), dtype=np.float64)
    dphi_gp2 = np.zeros((n_elem, 2, max_local), dtype=np.float64)
    gp2_xi = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))

    def eval_basis(e: int, x_val: float, act_nodes: np.ndarray) -> np.ndarray:
        x0, x1 = xs[e], xs[e + 1]
        N0 = (x1 - x_val) / h
        N1 = (x_val - x0) / h
        phi = np.zeros(len(act_nodes), dtype=np.float64)
        if not use_chidenn:
            phi[0] = N0
            phi[1] = N1
            return phi
        node_to_loc = {int(nd): idx for idx, nd in enumerate(act_nodes)}
        a_rad = a_dilation * h
        for k_node, Nk in ((e, N0), (e + 1, N1)):
            if k_node == 0:
                patch = np.arange(0, min(n_nodes, 2 * s_patch + 1), dtype=np.int32)
            elif k_node == n_nodes - 1:
                patch = np.arange(max(0, n_nodes - (2 * s_patch + 1)), n_nodes, dtype=np.int32)
            else:
                patch = np.arange(max(0, k_node - s_patch), min(n_nodes - 1, k_node + s_patch) + 1, dtype=np.int32)
            W = _mls_1d_weights(x_val, xs[patch], a_rad, p_order)
            for nd, wv in zip(patch, W):
                if int(nd) in node_to_loc:
                    phi[node_to_loc[int(nd)]] += Nk * wv
        return phi

    eps_fd = 1e-6 * h
    for e in range(n_elem):
        if not use_chidenn:
            act = np.array([e, e + 1], dtype=np.int32)
        else:
            lo = max(0, e - s_patch)
            hi = min(n_nodes - 1, e + 1 + s_patch)
            if e == 0:
                hi = max(hi, min(n_nodes - 1, 2 * s_patch))
            if e == n_elem - 1:
                lo = min(lo, max(0, n_nodes - 1 - 2 * s_patch))
            act = np.arange(lo, hi + 1, dtype=np.int32)
        m = len(act)
        elem_nodes[e, :m] = act
        elem_n_act[e] = m
        x_mid = 0.5 * (xs[e] + xs[e + 1])
        half_h = 0.5 * h
        for xi, w in zip(gp_xi, gp_w):
            xg = x_mid + half_h * xi
            phi = eval_basis(e, xg, act)
            dphi = np.array([-1.0 / h, 1.0 / h], dtype=np.float64) if not use_chidenn else (eval_basis(e, xg + eps_fd, act) - eval_basis(e, xg - eps_fd, act)) / (2.0 * eps_fd)
            jw = half_h * w
            Me[e, :m, :m] += jw * np.outer(phi, phi)
            De[e, :m, :m] += jw * np.outer(phi, dphi)
            Se[e, :m, :m] += jw * np.outer(dphi, dphi)
        # Precompute centroid and 2-point Gauss values/derivatives for exact C-HiDeNN stress postprocessing
        if not use_chidenn:
            phi_mid[e, :2] = (0.5, 0.5)
            dphi_mid[e, :2] = (-1.0 / h, 1.0 / h)
            for g_i, xi_g in enumerate(gp2_xi):
                phi_gp2[e, g_i, :2] = (0.5 * (1.0 - xi_g), 0.5 * (1.0 + xi_g))
                dphi_gp2[e, g_i, :2] = (-1.0 / h, 1.0 / h)
        else:
            phi_mid[e, :m] = eval_basis(e, x_mid, act)
            dphi_mid[e, :m] = (eval_basis(e, x_mid + eps_fd, act) - eval_basis(e, x_mid - eps_fd, act)) / (2.0 * eps_fd)
            for g_i, xi_g in enumerate(gp2_xi):
                xg = x_mid + half_h * xi_g
                phi_gp2[e, g_i, :m] = eval_basis(e, xg, act)
                dphi_gp2[e, g_i, :m] = (eval_basis(e, xg + eps_fd, act) - eval_basis(e, xg - eps_fd, act)) / (2.0 * eps_fd)

    Me = 0.5 * (Me + np.swapaxes(Me, 1, 2))
    Se = 0.5 * (Se + np.swapaxes(Se, 1, 2))
    return {
        "xs": xs,
        "elem_nodes": elem_nodes,
        "elem_n_act": elem_n_act,
        "Me": Me,
        "De": De,
        "Se": Se,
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
