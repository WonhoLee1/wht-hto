"""MuJoCo / generic CSV MBD loader with SO(3) World <-> Body transform and SI -> mm-N-s boundary conversion."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from wht_hto.mbd.base_adapter import MBDTimeSeries


def transform_world_to_body(vec_world: np.ndarray, R_wb: np.ndarray) -> np.ndarray:
    """
    Transform vectors from World frame to Body frame using rotation matrices R_wb (Body->World).
    Supports shapes (3,) / (nt, 3) and R_wb of shape (3, 3) / (nt, 3, 3).
    """
    v = np.asarray(vec_world, dtype=np.float64)
    R = np.asarray(R_wb, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    if R.ndim == 2:
        if np.linalg.norm(R.T @ R - I3) > 1e-4:
            raise ValueError("R_wb must be an orthogonal SO(3) rotation matrix.")
    elif R.ndim == 3:
        err = np.max(np.linalg.norm(np.einsum("nji,njk->nik", R, R) - I3[None, :, :], axis=(1, 2)))
        if err > 1e-4:
            raise ValueError(f"R_wb sequence is not orthogonal (max ||R^T R - I|| = {err:.2e}).")
    if v.ndim == 1 and R.ndim == 2:
        return R.T @ v
    if v.ndim == 2 and R.ndim == 2:
        return v @ R
    return np.einsum("nji,nj->ni", R, v)


def convert_mujoco_si_to_mm_n_s(
    force: np.ndarray,
    moment_nm: np.ndarray,
    a_G_ms2: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    gravity_ms2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert MuJoCo SI outputs (m, N, N*m, m/s^2, rad/s, rad/s^2) into internal mm-N-s units:
      F: N -> N (x1), M: N*m -> N*mm (x1000), a_G & g: m/s^2 -> mm/s^2 (x1000), omega & alpha unchanged.
    """
    return (
        np.asarray(force, dtype=np.float64),
        np.asarray(moment_nm, dtype=np.float64) * 1000.0,
        np.asarray(a_G_ms2, dtype=np.float64) * 1000.0,
        np.asarray(omega, dtype=np.float64),
        np.asarray(alpha, dtype=np.float64),
        np.asarray(gravity_ms2, dtype=np.float64) * 1000.0,
    )


def load_mbd_csv(
    path: str | Path,
    frame: Literal["body", "world"] = "body",
    R_wb: np.ndarray | None = None,
    input_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s",
) -> MBDTimeSeries:
    """Load MBD 6-DoF load & motion CSV into internal body-frame mm-N-s MBDTimeSeries."""
    df = pd.read_csv(path, encoding="utf-8")
    t = df["t"].to_numpy(dtype=np.float64)
    nt = len(t)

    def _cols(names: list[str], default: float = 0.0) -> np.ndarray:
        out = np.full((nt, len(names)), default, dtype=np.float64)
        for idx, nm in enumerate(names):
            if nm in df.columns:
                out[:, idx] = df[nm].to_numpy(dtype=np.float64)
        return out

    F = _cols(["Fx", "Fy", "Fz"])
    M = _cols(["Mx", "My", "Mz"])
    aG = _cols(["ax_G", "ay_G", "az_G"])
    om = _cols(["wx", "wy", "wz"])
    al = _cols(["alphax", "alphay", "alphaz"])
    g = _cols(["gx", "gy", "gz"])
    has_g = any(c in df.columns for c in ("gx", "gy", "gz"))
    if not has_g:
        g[:, 2] = -9.81 if input_units == "mujoco_si" else -9810.0

    if input_units == "mujoco_si":
        F, M, aG, om, al, g = convert_mujoco_si_to_mm_n_s(F, M, aG, om, al, g)
    elif input_units != "mm_N_s":
        raise ValueError(f"Unsupported input_units {input_units!r}; expected 'mm_N_s' or 'mujoco_si'.")

    if frame == "world":
        if R_wb is None:
            raise ValueError("R_wb rotation matrix is required when frame='world'.")
        F = transform_world_to_body(F, R_wb)
        M = transform_world_to_body(M, R_wb)
        aG = transform_world_to_body(aG, R_wb)
        om = transform_world_to_body(om, R_wb)
        al = transform_world_to_body(al, R_wb)
        g = transform_world_to_body(g, R_wb)

    return MBDTimeSeries(
        t=t, force_B=F, moment_B=M, a_G_B=aG, omega_B=om, alpha_B=al, gravity_B=g, frame="body"
    )
