"""Craig-Bampton Component Mode Synthesis (CMS) modal reducer and exact full FEM eigenmodes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, splu


@dataclass
class CraigBamptonReductionResult:
    """Reduced Craig-Bampton CMS model `(K_cb, M_cb)` with exact Guyan static recovery."""

    K_cb: np.ndarray
    M_cb: np.ndarray
    T_cb: np.ndarray
    boundary_dofs: np.ndarray
    interior_dofs: np.ndarray
    fixed_interface_freqs_hz: np.ndarray
    n_full_dofs: int
    n_cb_dofs: int
    reduction_ratio: float

    def solve_reduced_eigenmodes(self, n_modes: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """Solve generalized eigenproblem on reduced `(K_cb, M_cb)` returning `(freqs_hz, phi_cb)`."""
        ev, vecs = eigh(self.K_cb, self.M_cb)
        order = np.argsort(ev)
        k = min(int(n_modes), len(order))
        ev_k = np.maximum(ev[order[:k]], 0.0)
        freqs_hz = np.sqrt(ev_k) / (2.0 * np.pi)
        return freqs_hz, vecs[:, order[:k]]

    def expand_to_full(self, q_cb: np.ndarray) -> np.ndarray:
        """Expand reduced CMS coordinates `(n_cb_dofs,)` or `(n_cb_dofs, k)` back to full free DOFs."""
        return self.T_cb @ np.asarray(q_cb, dtype=np.float64)


def solve_full_fem_eigenmodes(
    K_ff: sparse.csc_matrix,
    m_diag_f: np.ndarray,
    n_modes: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D FEM eigenfrequencies (Hz) and mass-normalized mode shapes."""
    M_ff = sparse.diags(m_diag_f, format="csc")
    ev, vecs = eigsh(K_ff, k=n_modes, M=M_ff, sigma=0.0, which="LM", tol=1e-5)
    order = np.argsort(ev)
    freqs_hz = np.sqrt(np.maximum(ev[order], 0.0)) / (2.0 * np.pi)
    return freqs_hz, vecs[:, order]


def build_craig_bampton_cms(
    K_ff: sparse.csc_matrix,
    M_ff: sparse.csc_matrix | np.ndarray,
    boundary_dofs: np.ndarray,
    n_fixed_modes: int = 12,
) -> CraigBamptonReductionResult:
    """Build exact Craig-Bampton Component Mode Synthesis (CMS) reduced matrices in FP64.

    Partitions free DOFs into boundary ``b`` and interior ``i``, computes static Guyan
    constraint modes ``Psi_c = -K_ii^{-1} K_ib`` and fixed-interface eigenmodes ``Phi_k``,
    and projects ``(K_ff, M_ff)`` onto ``T_cb = [[I, 0], [Psi_c, Phi_k]]`` (reordered to
    original free DOF indexing).

    Args:
        K_ff: Symmetric positive-definite reduced stiffness matrix `(n_f, n_f)` (CSC).
        M_ff: Consistent sparse mass matrix `(n_f, n_f)` or 1D diagonal lumped mass vector `(n_f,)`.
        boundary_dofs: Indices into `[0, n_f)` retained as physical interface DOFs.
        n_fixed_modes: Number of fixed-interface interior normal modes kept.

    Returns:
        ``CraigBamptonReductionResult`` with exact constraint modes and CMS eigenmodes.
    """
    k_csc = K_ff.tocsc()
    n_f = int(k_csc.shape[0])
    if isinstance(M_ff, np.ndarray) and M_ff.ndim == 1:
        m_csc = sparse.diags(np.asarray(M_ff, dtype=np.float64), format="csc")
    else:
        m_csc = sparse.csc_matrix(M_ff, dtype=np.float64)

    b_dofs = np.unique(np.asarray(boundary_dofs, dtype=np.int64).ravel())
    if b_dofs.size == 0 or np.any(b_dofs < 0) or np.any(b_dofs >= n_f):
        raise ValueError("boundary_dofs must be a non-empty array of indices within [0, n_f).")

    is_b = np.zeros(n_f, dtype=bool)
    is_b[b_dofs] = True
    i_dofs = np.flatnonzero(~is_b)
    n_b = int(b_dofs.size)
    n_i = int(i_dofs.size)

    if n_i == 0:
        t_eye = np.eye(n_f, dtype=np.float64)
        k_dense = k_csc.toarray()
        m_dense = m_csc.toarray()
        return CraigBamptonReductionResult(
            K_cb=0.5 * (k_dense + k_dense.T),
            M_cb=0.5 * (m_dense + m_dense.T),
            T_cb=t_eye,
            boundary_dofs=b_dofs,
            interior_dofs=i_dofs,
            fixed_interface_freqs_hz=np.zeros(0, dtype=np.float64),
            n_full_dofs=n_f,
            n_cb_dofs=n_f,
            reduction_ratio=1.0,
        )

    k_ii = k_csc[i_dofs][:, i_dofs].tocsc()
    k_ib = k_csc[i_dofs][:, b_dofs].toarray()
    m_ii = m_csc[i_dofs][:, i_dofs].tocsc()

    lu_ii = splu(k_ii)
    psi_c = -lu_ii.solve(k_ib)

    k_keep = max(0, min(int(n_fixed_modes), n_i - 2 if n_i > 2 else n_i))
    if k_keep > 0 and n_i > 2:
        ev, phi_k = eigsh(k_ii, k=k_keep, M=m_ii, sigma=0.0, which="LM", tol=1e-8)
        order = np.argsort(ev)
        ev = np.maximum(ev[order], 0.0)
        phi_k = np.asarray(phi_k[:, order], dtype=np.float64)
    elif k_keep > 0:
        ev_all, vec_all = eigh(k_ii.toarray(), m_ii.toarray())
        ev = np.maximum(ev_all[:k_keep], 0.0)
        phi_k = np.asarray(vec_all[:, :k_keep], dtype=np.float64)
    else:
        ev = np.zeros(0, dtype=np.float64)
        phi_k = np.zeros((n_i, 0), dtype=np.float64)

    n_k = int(phi_k.shape[1])
    n_cb = n_b + n_k
    t_cb = np.zeros((n_f, n_cb), dtype=np.float64)
    t_cb[b_dofs, :n_b] = np.eye(n_b, dtype=np.float64)
    t_cb[i_dofs, :n_b] = psi_c
    if n_k > 0:
        t_cb[i_dofs, n_b:] = phi_k

    k_cb = t_cb.T @ (k_csc @ t_cb)
    m_cb = t_cb.T @ (m_csc @ t_cb)
    k_cb = 0.5 * (k_cb + k_cb.T)
    m_cb = 0.5 * (m_cb + m_cb.T)
    fixed_freqs_hz = np.sqrt(ev) / (2.0 * np.pi)

    return CraigBamptonReductionResult(
        K_cb=k_cb,
        M_cb=m_cb,
        T_cb=t_cb,
        boundary_dofs=b_dofs,
        interior_dofs=i_dofs,
        fixed_interface_freqs_hz=fixed_freqs_hz,
        n_full_dofs=n_f,
        n_cb_dofs=n_cb,
        reduction_ratio=float(n_f / max(n_cb, 1)),
    )
