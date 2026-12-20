"""Enforced displacement (SPCD) strong Dirichlet EBC partitioning & reaction force recovery."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def solve_with_enforced_displacement(
    K: sparse.csc_matrix,
    f_ext: np.ndarray,
    prescribed_dofs: np.ndarray,
    prescribed_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve K u = f with exact strong EBC (Kronecker-delta) u[D] = u_D:
      K_FF u_F = f_F - K_FD u_D
    Returns (u_full, reaction_forces_at_D).
    """
    n_dof = K.shape[0]
    f_vec = np.asarray(f_ext, dtype=np.float64)
    d_idx = np.asarray(prescribed_dofs, dtype=np.int64)
    u_D = np.asarray(prescribed_vals, dtype=np.float64)
    if d_idx.shape != u_D.shape:
        raise ValueError(f"prescribed_dofs {d_idx.shape} and prescribed_vals {u_D.shape} must match.")
    if d_idx.size != np.unique(d_idx).size:
        raise ValueError("prescribed_dofs contains duplicate DOF indices.")

    mask = np.ones(n_dof, dtype=bool)
    if d_idx.size > 0:
        mask[d_idx] = False
    f_idx = np.flatnonzero(mask)

    u = np.zeros(n_dof, dtype=np.float64)
    if d_idx.size > 0:
        u[d_idx] = u_D

    if f_idx.size > 0:
        rhs_F = f_vec[f_idx] - (K[f_idx][:, d_idx] @ u_D if d_idx.size > 0 else 0.0)
        lu = splu(K[f_idx][:, f_idx].tocsc())
        u[f_idx] = lu.solve(rhs_F)

    reactions_D = (K[d_idx] @ u) - f_vec[d_idx] if d_idx.size > 0 else np.zeros(0, dtype=np.float64)
    return u, reactions_D
