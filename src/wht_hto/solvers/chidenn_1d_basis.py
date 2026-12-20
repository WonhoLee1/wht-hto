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

    Me = 0.5 * (Me + np.swapaxes(Me, 1, 2))
    Se = 0.5 * (Se + np.swapaxes(Se, 1, 2))
    return {
        "xs": xs,
        "elem_nodes": elem_nodes,
        "elem_n_act": elem_n_act,
        "Me": Me,
        "De": De,
        "Se": Se,
    }
