"""Mathematically Rigorous TO Regularization: Checkerboard, Binarization, & Hinge Remedies.

Every remedy is individually toggleable via `RegularizationConfig` with default coefficients
grounded in authoritative peer-reviewed literature:
  1. Checkerboard & Mesh-Dependency — 3D Helmholtz PDE Density Filter
     (Lazarov & Sigmund, IJNME 2011; Andreassen et al., SMO 2011: r_min / h = 2.4,
      r_pde = r_min / (2*sqrt(3))). Solved in O(N log N) via exact 3D DCT-II (Neumann BC).
  2. Gray-Scale / Binarization — Smooth tanh Heaviside Projection + Staged Beta-Continuation
     (Wang, Lazarov & Sigmund, SMO 2011: beta_init = 1.0 -> beta_max = 16.0, eta = 0.5)
     + Sigmund (2007) discrete grayness metric M_nd.
  3. One-Node Hinges & Length-Scale — 3-Field Robust Projection
     (Wang, Lazarov & Sigmund, SMO 2011: eta_eroded = 0.75, eta_intermediate = 0.50,
      eta_dilated = 0.25, i.e., Delta_eta = 0.25).
  4. Floating Islands — 3D 6-Connected Component Gate (toggleable).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn


@dataclass(frozen=True)
class RegularizationConfig:
    """Per-module on/off switches and literature-default coefficients for TO pathology remedies."""

    # 1. Checkerboard & Mesh-Dependency (Lazarov & Sigmund, IJNME 2011; Andreassen et al., SMO 2011)
    enable_helmholtz_filter: bool = True
    filter_radius_factor: float = 2.4          # r_min / max(dx, dy, dz) — canonical 88-line / 3D value
    filter_radius_mm: float | None = None      # Explicit override in mm (None -> filter_radius_factor * h)

    # 2. Gray-Scale / Binarization (Wang, Lazarov & Sigmund, SMO 2011; Sigmund, SMO 2007)
    enable_heaviside_projection: bool = True
    enable_beta_continuation: bool = True
    beta_init: float = 1.0                     # Wang et al. (2011) Sec. 4: start smooth at beta = 1
    beta_max: float = 16.0                     # Staged doubling 1 -> 2 -> 4 -> 8 -> 16
    eta_projection: float = 0.50               # Nominal projection threshold eta = 0.5
    enable_volume_preserving_eta: bool = False # Optional bisection for exact pre/post-projection volume

    # 3. One-Node Hinges & Length-Scale (Wang, Lazarov & Sigmund, SMO 2011: Delta_eta = 0.25)
    enable_robust_projection: bool = False     # Opt-in (3x FE solves per iter: eroded/intermediate/dilated)
    eta_eroded: float = 0.75
    eta_intermediate: float = 0.50
    eta_dilated: float = 0.25
    robust_ks_kappa: float = 8.0

    # 4. Disconnected / Floating Member Gate
    enable_connectivity_gate: bool = True
    connectivity_threshold: float = 0.45

    def __post_init__(self) -> None:
        if self.filter_radius_factor <= 0.0:
            raise ValueError("filter_radius_factor must be > 0.")
        if self.filter_radius_mm is not None and self.filter_radius_mm <= 0.0:
            raise ValueError("filter_radius_mm must be > 0 when provided.")
        if self.beta_init <= 0.0 or self.beta_max < self.beta_init:
            raise ValueError("Require 0 < beta_init <= beta_max.")
        if not (0.0 < self.eta_dilated < self.eta_intermediate < self.eta_eroded < 1.0):
            raise ValueError("Require 0 < eta_dilated < eta_intermediate < eta_eroded < 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HelmholtzFilter3D:
    """Exact O(N log N) self-adjoint 3D Helmholtz PDE filter via DCT-II (Neumann BC).

    Solves:  (-r_pde^2 * Laplacian + I) rho_tilde = rho
    where r_pde = r_min / (2 * sqrt(3)) matches the classical cone filter length scale
    (Lazarov & Sigmund, IJNME 2011).
    """

    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float
    radius_mm: float

    def _spectral_denom(self) -> np.ndarray:
        r_pde = max(float(self.radius_mm), 0.0) / (2.0 * np.sqrt(3.0))
        if r_pde <= 0.0:
            return np.ones((self.nx, self.ny, self.nz), dtype=np.float64)
        kx = np.arange(self.nx, dtype=np.float64)
        ky = np.arange(self.ny, dtype=np.float64)
        kz = np.arange(self.nz, dtype=np.float64)
        lam_x = (2.0 / (self.dx ** 2)) * (1.0 - np.cos(np.pi * kx / self.nx))
        lam_y = (2.0 / (self.dy ** 2)) * (1.0 - np.cos(np.pi * ky / self.ny))
        lam_z = (2.0 / (self.dz ** 2)) * (1.0 - np.cos(np.pi * kz / self.nz))
        lam_3d = lam_x[:, None, None] + lam_y[None, :, None] + lam_z[None, None, :]
        return 1.0 + (r_pde ** 2) * lam_3d

    def forward(self, field_3d: np.ndarray) -> np.ndarray:
        """Apply Helmholtz PDE density filter to a 3D cell field."""
        arr = np.asarray(field_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        if self.radius_mm <= 0.0:
            return arr.copy()
        spec = dctn(arr, type=2, norm="ortho")
        filtered = idctn(spec / self._spectral_denom(), type=2, norm="ortho")
        return np.asarray(filtered, dtype=np.float64)

    def adjoint(self, grad_3d: np.ndarray) -> np.ndarray:
        """Exact adjoint H^T @ grad (identical to forward because H is strictly SPD)."""
        return self.forward(grad_3d)


def heaviside_project_with_deriv(
    rho_tilde: np.ndarray,
    beta: float = 4.0,
    eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth tanh Heaviside projection and exact derivative d(rho_bar)/d(rho_tilde)."""
    x = np.asarray(rho_tilde, dtype=np.float64)
    if beta <= 1e-8:
        return x.copy(), np.ones_like(x)
    t_eta = np.tanh(beta * eta)
    t_1_eta = np.tanh(beta * (1.0 - eta))
    denom = t_eta + t_1_eta
    arg = beta * (x - eta)
    t_arg = np.tanh(arg)
    rho_bar = (t_eta + t_arg) / denom
    sech2 = 1.0 - t_arg ** 2
    drho_bar = (beta * sech2) / denom
    return rho_bar, drho_bar


def heaviside_project_with_eta_deriv(
    rho_tilde: np.ndarray,
    beta: float = 4.0,
    eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth tanh Heaviside projection with exact derivatives wrt ``rho_tilde`` and ``eta``."""
    x = np.asarray(rho_tilde, dtype=np.float64)
    if beta <= 1e-8:
        return x.copy(), np.ones_like(x), np.zeros_like(x)
    t_eta = np.tanh(beta * eta)
    t_1_eta = np.tanh(beta * (1.0 - eta))
    denom = t_eta + t_1_eta
    t_arg = np.tanh(beta * (x - eta))
    rho_bar = (t_eta + t_arg) / denom
    sech2_eta = 1.0 - t_eta * t_eta
    sech2_1_eta = 1.0 - t_1_eta * t_1_eta
    sech2_arg = 1.0 - t_arg * t_arg
    drho_dx = (beta * sech2_arg) / denom
    dnum_deta = beta * (sech2_eta - sech2_arg)
    dden_deta = beta * (sech2_eta - sech2_1_eta)
    drho_deta = (dnum_deta - rho_bar * dden_deta) / denom
    return rho_bar, drho_dx, drho_deta


def volume_preserving_eta(
    rho_tilde: np.ndarray,
    beta: float,
    design_mask: np.ndarray | None = None,
    target_mean: float | None = None,
) -> float:
    """Find threshold eta in [0.02, 0.98] so mean(heaviside(rho_tilde, beta, eta)) == target_mean."""
    x = np.asarray(rho_tilde, dtype=np.float64)
    x_eval = x[design_mask] if design_mask is not None else x.ravel()
    if x_eval.size == 0 or beta <= 1e-8:
        return 0.5
    goal = float(np.mean(x_eval)) if target_mean is None else float(target_mean)
    lo, hi = 0.02, 0.98
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        val, _ = heaviside_project_with_deriv(x_eval, beta=beta, eta=mid)
        if float(np.mean(val)) > goal:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def beta_continuation_value(
    iteration: int,
    n_iter: int,
    beta_min: float = 1.0,
    beta_max: float = 16.0,
) -> float:
    """Staged doubling schedule (Wang et al. 2011): 1 -> 2 -> 4 -> 8 -> beta_max."""
    if n_iter <= 1:
        return float(beta_max)
    frac = np.clip(iteration / max(n_iter - 1, 1), 0.0, 1.0)
    stage = int(np.floor(frac * 4.0))
    return float(min(beta_max, beta_min * (2.0 ** stage)))


def compute_grayness_mnd(
    rho_phys: np.ndarray,
    design_mask: np.ndarray | None = None,
) -> float:
    """Sigmund (2007) measure of non-discreteness M_nd in [0, 100]% (0% = crisp 0/1 binary)."""
    r = np.clip(np.asarray(rho_phys, dtype=np.float64), 0.0, 1.0)
    vals = r[design_mask] if design_mask is not None else r.ravel()
    if vals.size == 0:
        return 0.0
    return float(100.0 * 4.0 * np.mean(vals * (1.0 - vals)))


def robust_three_field_projections(
    rho_tilde: np.ndarray,
    beta: float = 6.0,
    eta_eroded: float = 0.75,
    eta_intermediate: float = 0.50,
    eta_dilated: float = 0.25,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Wang, Lazarov & Sigmund (2011) 3-field (eroded, intermediate, dilated) projections & derivatives."""
    return {
        "eroded": heaviside_project_with_deriv(rho_tilde, beta=beta, eta=eta_eroded),
        "intermediate": heaviside_project_with_deriv(rho_tilde, beta=beta, eta=eta_intermediate),
        "dilated": heaviside_project_with_deriv(rho_tilde, beta=beta, eta=eta_dilated),
    }
