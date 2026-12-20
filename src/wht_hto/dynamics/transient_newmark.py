"""Vectorized unconditionally stable Newmark-beta (gamma=0.5, beta=0.25) modal transient integrator."""
from __future__ import annotations

import numpy as np


def newmark_modal_integrate(
    omegas: np.ndarray,
    modal_forces: np.ndarray,
    dt: float,
    zeta: float = 0.03,
    q0: np.ndarray | None = None,
    qd0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate uncoupled modal equations q'' + 2*zeta*w*q' + w^2*q = p(t) in FP64 (vectorized across modes).
    Returns (q_dyn, q_qs, U_dyn_timeseries).
    """
    if dt <= 0.0:
        raise ValueError(f"Time step dt must be positive, got {dt}.")
    if zeta < 0.0:
        raise ValueError(f"Damping ratio zeta must be non-negative, got {zeta}.")

    w = np.asarray(omegas, dtype=np.float64)
    p_t = np.asarray(modal_forces, dtype=np.float64)  # (n_modes, n_t)
    if p_t.ndim != 2 or w.ndim != 1 or p_t.shape[0] != w.shape[0]:
        raise ValueError(f"Shape mismatch: omegas {w.shape} vs modal_forces {p_t.shape}.")
    n_m, n_t = p_t.shape
    if n_t == 0:
        raise ValueError("modal_forces must have at least 1 timestep.")

    q_dyn = np.zeros((n_m, n_t), dtype=np.float64)
    q_qs = p_t / np.maximum(w[:, None] ** 2, 1e-18)

    c_vec = 2.0 * zeta * w
    k_vec = w * w
    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt
    k_eff = k_vec + a0 + a1 * c_vec

    q = np.zeros(n_m, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).copy()
    qd = np.zeros(n_m, dtype=np.float64) if qd0 is None else np.asarray(qd0, dtype=np.float64).copy()
    qdd = p_t[:, 0] - c_vec * qd - k_vec * q
    q_dyn[:, 0] = q

    for i in range(n_t - 1):
        p_eff = p_t[:, i + 1] + (a0 * q + a2 * qd + qdd) + c_vec * (a1 * q + qd)
        q_new = p_eff / k_eff
        qdd_new = a0 * (q_new - q) - a2 * qd - qdd
        qd_new = qd + 0.5 * dt * (qdd + qdd_new)
        q, qd, qdd = q_new, qd_new, qdd_new
        q_dyn[:, i + 1] = q

    U_dyn = 0.5 * np.sum((k_vec[:, None]) * (q_dyn**2), axis=0)
    return q_dyn, q_qs, U_dyn


def compute_modal_frf(
    omegas: np.ndarray,
    phi_full: np.ndarray,
    f_amp: np.ndarray,
    freqs_hz: np.ndarray,
    zeta: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact complex modal harmonic Frequency Response Function (FRF) in FP64.

    Evaluates:
        ``H_k(w) = 1 / (omega_k^2 - w^2 + 2j * zeta * omega_k * w)``
        ``u(w) = sum_k phi_k * H_k(w) * (phi_k^T f_amp)``

    Args:
        omegas: Undamped modal circular frequencies ``(n_modes,)`` in rad/s.
        phi_full: M-orthonormal mode shape matrix ``(n_dof, n_modes)``.
        f_amp: Harmonic load amplitude vector ``(n_dof,)`` in N.
        freqs_hz: Sweep excitation frequencies ``(n_freqs,)`` in Hz.
        zeta: Uniform modal viscous damping ratio (must be non-negative).

    Returns:
        Tuple ``(max_disp_mm, dyn_compliance_Nmm)`` each of shape ``(n_freqs,)`` in FP64.
    """
    if zeta < 0.0:
        raise ValueError(f"Damping ratio zeta must be non-negative, got {zeta}.")
    w_m = np.asarray(omegas, dtype=np.float64)
    phi = np.asarray(phi_full, dtype=np.float64)
    f_vec = np.asarray(f_amp, dtype=np.float64)
    f_hz = np.asarray(freqs_hz, dtype=np.float64)
    if w_m.ndim != 1 or phi.ndim != 2 or f_vec.ndim != 1 or f_hz.ndim != 1:
        raise ValueError(
            f"Invalid array dimensions: omegas={w_m.shape}, phi_full={phi.shape}, "
            f"f_amp={f_vec.shape}, freqs_hz={f_hz.shape}."
        )
    if phi.shape[1] != w_m.shape[0] or phi.shape[0] != f_vec.shape[0]:
        raise ValueError(
            f"Shape mismatch: phi_full={phi.shape}, omegas={w_m.shape}, f_amp={f_vec.shape}."
        )
    if f_hz.size == 0 or w_m.size == 0:
        raise ValueError("freqs_hz and omegas must be non-empty.")

    p_modal = phi.T @ f_vec  # (n_modes,)
    w_exc = 2.0 * np.pi * f_hz  # (n_freqs,)
    denom = (w_m[:, None] ** 2 - w_exc[None, :] ** 2) + 2j * float(zeta) * (w_m[:, None] * w_exc[None, :])
    q_complex = p_modal[:, None] / denom  # (n_modes, n_freqs)
    u_complex = phi @ q_complex  # (n_dof, n_freqs)

    max_disp_mm = np.max(np.abs(u_complex), axis=0).astype(np.float64)
    dyn_compliance_Nmm = np.abs(f_vec @ u_complex).astype(np.float64)
    return max_disp_mm, dyn_compliance_Nmm
