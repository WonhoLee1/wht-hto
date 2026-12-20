"""Linear superposition unit-load basis & INN-TD / POD surrogate accelerator (Level 1 + Level 2)."""
from __future__ import annotations

import numpy as np


class LinearSuperpositionEvaluator:
    """
    Level 1 Exact Linear Superposition evaluator (TDD Section 3):
    Given unit displacement fields for 6-DoF joint loads + 9 rigid-body inertia bases,
    evaluates arbitrary time-varying MBD load/motion responses in < 1 ms via dot products.
    """

    def __init__(self, unit_displacements: np.ndarray) -> None:
        # unit_displacements: (n_bases, n_dof)
        self.U_basis = np.asarray(unit_displacements, dtype=np.float64)

    def evaluate_timeseries(self, coeffs: np.ndarray) -> np.ndarray:
        """coeffs: (n_t, n_bases) -> returns displacements (n_t, n_dof)."""
        return np.asarray(coeffs, dtype=np.float64) @ self.U_basis
