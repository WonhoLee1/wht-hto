"""Unstructured 3D differentiable HiDeNN-FEM solver interface (Warp/JAX backend, Phase 3)."""
from __future__ import annotations

from typing import Any

import numpy as np

from wht_hto.solvers.base_solver import BasePhysicsSolver


class HiDeNNFEMSolver3D(BasePhysicsSolver):
    """Scaffold for unstructured 3D Tet4/Hex8 differentiable HiDeNN-FEM (r-adaptivity & AD sensitivities)."""

    def solve_static(self, rho_field: np.ndarray, load_spec: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "HiDeNNFEMSolver3D is scheduled for Phase 3; use CHiDeNNTDSolver3D or KratosAdapter in MVP-1."
        )
