"""Abstract physics solver interface for selectable solver_mode backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BasePhysicsSolver(ABC):
    @abstractmethod
    def solve_static(self, rho_field: np.ndarray, load_spec: Any) -> dict[str, Any]:
        """Solve static equilibrium K(rho) u = f and return displacement & compliance."""
