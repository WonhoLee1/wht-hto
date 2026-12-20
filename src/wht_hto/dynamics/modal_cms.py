"""Craig-Bampton Component Mode Synthesis (CMS) modal reducer (Phase 2 extension)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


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
