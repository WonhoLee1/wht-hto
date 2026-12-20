"""Standard MBD time-series data container for 6-DoF joint loads/displacements and rigid-body motion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class MBDTimeSeries:
    t: np.ndarray                             # (nt,) seconds
    force_B: np.ndarray                       # (nt, 3) Fx, Fy, Fz in body frame (N)
    moment_B: np.ndarray                      # (nt, 3) Mx, My, Mz in body frame (N*mm)
    a_G_B: np.ndarray                         # (nt, 3) CoM linear acceleration in body frame (mm/s^2)
    omega_B: np.ndarray                       # (nt, 3) angular velocity in body frame (rad/s)
    alpha_B: np.ndarray                       # (nt, 3) angular acceleration in body frame (rad/s^2)
    gravity_B: np.ndarray                     # (nt, 3) gravity vector in body frame (mm/s^2)
    enforced_disp_B: np.ndarray | None = None # optional (nt, 3) SPCD prescribed displacement
    frame: Literal["body", "world"] = "body"

    @property
    def dt(self) -> float:
        return float(np.mean(np.diff(self.t)))
