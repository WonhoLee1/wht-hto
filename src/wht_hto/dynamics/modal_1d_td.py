"""1D separated Rayleigh-Ritz modal estimator (fast upper bound; always cross-check via Kratos/CMS)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def solve_1d_beam_modal_upper_bound(K_x: np.ndarray, M_x: np.ndarray, n_modes: int = 3) -> np.ndarray:
    """Solve symmetric 1D cantilever generalized eigenproblem K_x v = lambda M_x v (clamped at index 0)."""
    ev, _ = eigh(K_x[1:, 1:], M_x[1:, 1:])
    ev = np.maximum(ev[:n_modes], 0.0)
    return np.sqrt(ev) / (2.0 * np.pi)
