"""RBE2/RBE3-style 6-DoF actuator joint force/moment distribution and equilibrium verification."""
from __future__ import annotations

import numpy as np


def distribute_6dof_rbe_load(
    coords: np.ndarray,
    node_ids: np.ndarray,
    force_xyz: np.ndarray,
    moment_xyz: np.ndarray,
    ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """
    Distribute a 6-DoF joint load (Fx, Fy, Fz, Mx, My, Mz) statically equivalently across `node_ids`
    using RBE3-like quadratic inertia weighting so the exact resultant force & moment are preserved.
    Returns nodal force array of shape (len(node_ids), 3).
    """
    if len(node_ids) == 0:
        raise ValueError("node_ids must contain at least one node.")
    pts = np.asarray(coords[node_ids], dtype=np.float64)
    n = len(node_ids)
    F = np.asarray(force_xyz, dtype=np.float64)
    M = np.asarray(moment_xyz, dtype=np.float64)
    center = np.mean(pts, axis=0) if ref_point is None else np.asarray(ref_point, dtype=np.float64)

    # Shift moment from ref_point to geometric centroid of slave nodes
    c_nodes = np.mean(pts, axis=0)
    M_c = M + np.cross(center - c_nodes, F)
    r = pts - c_nodes  # (n, 3)

    # Inertia-like tensor J = sum_i (||r_i||^2 I - r_i r_i^T)
    J = np.zeros((3, 3), dtype=np.float64)
    for ri in r:
        J += float(np.dot(ri, ri)) * np.eye(3) - np.outer(ri, ri)
    # Regularize only degenerate axis (if nodes are coplanar, normal axis still has full inertia)
    omega_eq = np.linalg.lstsq(J, M_c, rcond=1e-12)[0]

    f_nodes = np.tile(F / n, (n, 1)) + np.cross(omega_eq[None, :], r)
    return f_nodes


def verify_nodal_resultant(
    coords: np.ndarray,
    node_ids: np.ndarray,
    f_nodes: np.ndarray,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact resultant (F_sum, M_sum about ref_point) from distributed nodal forces."""
    pts = np.asarray(coords[node_ids], dtype=np.float64)
    center = np.mean(pts, axis=0) if ref_point is None else np.asarray(ref_point, dtype=np.float64)
    F_sum = np.sum(f_nodes, axis=0)
    M_sum = np.sum(np.cross(pts - center, f_nodes), axis=0)
    return F_sum, M_sum
