"""Phase 5A Modal Transient Adjoint solver with 18-basis Mode-Acceleration and 3 time backends.

Implements consistent discrete reverse-mode adjoint sensitivities (Jensen et al. 2014) for
Newmark-beta (gamma=0.5, beta=0.25) modal transient analysis over Pedersen (2000) structural
eigenmodes, including:
- Three FP64 time-loop backward backends (`analytic`, `jax`, `warp`) with CPU/CUDA support.
- Exact 18-basis separable external (6-DoF RBE) + D'Alembert inertia (3 translational +
  3 Euler + 6 symmetric centrifugal) Mode-Acceleration static correction.
- Exact COM-shift adjoint sensitivity for density-dependent D'Alembert inertia forces.
- Truncated eigenspace Lagrangian adjoint (`solve_eigenvector_adjoint_modes`) with Tikhonov
  regularization for near-repeated/degenerate modes and M-orthogonal projected PCG/GMRES.

All physical quantities follow the `mm - N - s - MPa - tonne` unit system in FP64.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu

from wht_hto.backends.jax_backend import HAS_JAX, jax, jnp
from wht_hto.backends.warp_backend import HAS_WARP, ensure_warp_initialized, wp
from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import _skew
from wht_hto.optimization.responses import ks_aggregation_with_grad

_VALID_OBJECTIVES = (
    "time_integrated_energy",
    "time_integrated_compliance",
    "ks_peak_energy",
    "ks_peak_disp",
)
_VALID_BACKENDS = ("analytic", "jax", "warp")
_VALID_DAMPING_MODES = ("modal_zeta", "rayleigh")
_SYM_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_LAM_FLOOR = 1e-18


@dataclass(frozen=True)
class ModalTransientAdjointConfig:
    """Configuration for Phase 5A Modal Transient Adjoint objective & gradient evaluation.

    Attributes:
        n_modes: Number of lowest Pedersen (2000) structural eigenmodes to retain.
        objective: Dynamic scalar objective identifier:
            - ``"time_integrated_energy"``: trapezoidal time average of ``0.5 u(t)^T K u(t)``.
            - ``"time_integrated_compliance"``: trapezoidal time average of ``f(t)^T u(t)``.
            - ``"ks_peak_energy"``: smooth KS upper-bound over strain energy history ``U(t)``.
            - ``"ks_peak_disp"``: smooth KS upper-bound over signed observation ``l^T u(t)``.
        time_backend: Time-loop reverse differentiation backend (``"analytic"``, ``"jax"``,
            or ``"warp"``).
        device: Target execution device for Warp (``"cpu"``, ``"cuda"``, or ``"auto"``).
        include_mode_acceleration: Enable exact separable Mode-Acceleration static correction.
        include_inertia: Include 12 density-dependent D'Alembert inertia bases (with COM shift).
        damping_mode: Modal viscous damping definition (``"modal_zeta"`` or ``"rayleigh"``).
        damping_zeta: Uniform modal damping ratio used when ``damping_mode == "modal_zeta"``.
        rayleigh_alpha: Mass-proportional Rayleigh coefficient (1/s).
        rayleigh_beta: Stiffness-proportional Rayleigh coefficient (s).
        ks_kappa: Kreisselmeier-Steinhauser aggregation sharpness parameter.
        ks_scale_ref: Constant positive reference scale used to normalize ``ks_peak_*`` objectives
            without introducing non-constant max-denominator derivatives. Defaults to ``1.0`` when
            ``None``. Pass a fixed reference (e.g., initial peak value) for tuned KS smoothness.
        deg_eig_tol: Relative eigenvalue separation threshold flagging degenerate/near-repeated
            mode pairs.
        deg_reg_eps: Relative Tikhonov regularization factor for near-repeated mode cross-terms.
        perp_pcg_tol: Relative residual tolerance for M-orthogonal complement solves.
        perp_pcg_max_iter: Maximum projected PCG iterations per mode before GMRES fallback.
        pedersen_cutoff: Pedersen (2000) low-density mass penalization cutoff threshold.
        warn_mode_accel_ratio: Emit a ``RuntimeWarning`` when ``mode_accel_corr_ratio`` exceeds
            this value.
        obs_dof_vector: Global observation vector ``l`` of shape ``(mesh.n_dof,)`` required for
            ``objective == "ks_peak_disp"`` (signed linear response ``l^T u(t)``).
    """

    n_modes: int = 24
    objective: Literal[
        "time_integrated_energy",
        "time_integrated_compliance",
        "ks_peak_energy",
        "ks_peak_disp",
    ] = "time_integrated_energy"
    time_backend: Literal["analytic", "jax", "warp"] = "analytic"
    device: Literal["cpu", "cuda", "auto"] = "auto"
    include_mode_acceleration: bool = True
    include_inertia: bool = True
    damping_mode: Literal["modal_zeta", "rayleigh"] = "modal_zeta"
    damping_zeta: float = 0.03
    rayleigh_alpha: float = 0.0
    rayleigh_beta: float = 0.0
    ks_kappa: float = 12.0
    ks_scale_ref: float | None = None
    deg_eig_tol: float = 1e-4
    deg_reg_eps: float = 1e-6
    perp_pcg_tol: float = 1e-10
    perp_pcg_max_iter: int = 40
    pedersen_cutoff: float = 0.1
    warn_mode_accel_ratio: float = 0.25
    obs_dof_vector: np.ndarray | None = None


@dataclass
class ModalTransientAdjointResult:
    """Result container returned by ``evaluate_modal_transient_objective_and_grad``.

    Attributes:
        objective_value: Evaluated dynamic scalar objective in FP64.
        grad_rho_3d: Exact discrete sensitivity ``dJ / drho_phys`` of shape ``(nx, ny, nz)``.
        freqs_hz: Retained structural natural frequencies in Hz.
        daf: Dynamic Amplification Factor ``sqrt(max(U_dyn) / max(U_qs))``.
        U_dyn_timeseries: Strain energy history ``U(t)`` of shape ``(n_t,)`` (N·mm).
        U_dyn_max: Peak strain energy ``max(U_dyn_timeseries)`` (N·mm).
        mode_accel_corr_ratio: Diagnostic L2 ratio ``||U_stat - Phi q_qs|| / ||Phi q_dyn||``.
        max_perp_residual: Worst relative residual across M-orthogonal complement solves.
        deg_mode_pairs: Sorted unique index pairs ``(i, j)`` flagged within ``deg_eig_tol``.
        time_backend_used: Effective backend identifier (``"analytic"``, ``"jax"``,
            ``"warp_cpu"``, or ``"warp_cuda"``).
        elapsed_s: Wall-clock evaluation time in seconds.
    """

    objective_value: float
    grad_rho_3d: np.ndarray
    freqs_hz: list[float]
    daf: float
    U_dyn_timeseries: np.ndarray
    U_dyn_max: float
    mode_accel_corr_ratio: float
    max_perp_residual: float
    deg_mode_pairs: list[tuple[int, int]]
    time_backend_used: str
    elapsed_s: float


def _validate_newmark_inputs(
    evals: np.ndarray,
    modal_forces: np.ndarray,
    dt: float,
    dJ_dq: np.ndarray,
    *,
    damping_mode: str,
    zeta: float,
    rayleigh_alpha: float,
    rayleigh_beta: float,
    q0: np.ndarray | None,
    qd0: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert modal Newmark adjoint inputs to contiguous FP64 arrays."""
    if dt <= 0.0:
        raise ValueError(f"Time step dt must be positive, got {dt}.")
    if damping_mode not in _VALID_DAMPING_MODES:
        raise ValueError(f"Unknown damping_mode {damping_mode!r}; expected one of {_VALID_DAMPING_MODES}.")
    if zeta < 0.0:
        raise ValueError(f"Damping ratio zeta must be non-negative, got {zeta}.")
    if rayleigh_alpha < 0.0 or rayleigh_beta < 0.0:
        raise ValueError(
            f"Rayleigh coefficients must be non-negative, got alpha={rayleigh_alpha}, beta={rayleigh_beta}."
        )

    lam = np.ascontiguousarray(evals, dtype=np.float64)
    p_t = np.ascontiguousarray(modal_forces, dtype=np.float64)
    dj = np.ascontiguousarray(dJ_dq, dtype=np.float64)
    if lam.ndim != 1 or p_t.ndim != 2 or dj.ndim != 2:
        raise ValueError(
            f"Invalid dimensions: evals={lam.shape}, modal_forces={p_t.shape}, dJ_dq={dj.shape}."
        )
    if p_t.shape[0] != lam.shape[0] or dj.shape != p_t.shape:
        raise ValueError(
            f"Shape mismatch: evals={lam.shape}, modal_forces={p_t.shape}, dJ_dq={dj.shape}."
        )
    n_m, n_t = p_t.shape
    if n_m == 0 or n_t == 0:
        raise ValueError("evals and modal_forces must be non-empty.")

    q0_arr = np.zeros(n_m, dtype=np.float64) if q0 is None else np.ascontiguousarray(q0, dtype=np.float64)
    qd0_arr = np.zeros(n_m, dtype=np.float64) if qd0 is None else np.ascontiguousarray(qd0, dtype=np.float64)
    if q0_arr.shape != (n_m,) or qd0_arr.shape != (n_m,):
        raise ValueError(f"Initial conditions must have shape ({n_m},), got q0={q0_arr.shape}, qd0={qd0_arr.shape}.")
    return lam, p_t, dj, q0_arr, qd0_arr


def _modal_damping_and_deriv(
    evals: np.ndarray,
    damping_mode: str,
    zeta: float,
    rayleigh_alpha: float,
    rayleigh_beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(lam_safe, c_vec, dc_dlam)`` in FP64."""
    lam_safe = np.maximum(evals, _LAM_FLOOR)
    if damping_mode == "modal_zeta":
        w = np.sqrt(lam_safe)
        c_vec = 2.0 * float(zeta) * w
        dc_dlam = float(zeta) / w
    else:
        c_vec = float(rayleigh_alpha) + float(rayleigh_beta) * lam_safe
        dc_dlam = np.full_like(lam_safe, float(rayleigh_beta))
    return lam_safe, c_vec, dc_dlam


def newmark_modal_adjoint_backward(
    evals: np.ndarray,
    modal_forces: np.ndarray,
    dt: float,
    dJ_dq: np.ndarray,
    *,
    damping_mode: Literal["modal_zeta", "rayleigh"] = "modal_zeta",
    zeta: float = 0.03,
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    q0: np.ndarray | None = None,
    qd0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytic discrete adjoint of modal Newmark-beta (gamma=0.5, beta=0.25).

    Matches ``newmark_modal_integrate`` identically in FP64 for ``damping_mode="modal_zeta"``
    and extends to Rayleigh modal damping ``c_k = rayleigh_alpha + rayleigh_beta * lam_k``.

    Args:
        evals: Modal eigenvalues ``lam_k = omega_k^2`` of shape ``(n_modes,)`` in (rad/s)².
        modal_forces: Generalized modal load history ``p_{k,n}`` of shape ``(n_modes, n_t)``.
        dt: Uniform positive time step (s).
        dJ_dq: Upstream cotangent ``dJ / dq_{k,n}`` of shape ``(n_modes, n_t)``.
        damping_mode: ``"modal_zeta"`` or ``"rayleigh"``.
        zeta: Modal viscous damping ratio for ``"modal_zeta"``.
        rayleigh_alpha: Mass-proportional Rayleigh coefficient (1/s) for ``"rayleigh"``.
        rayleigh_beta: Stiffness-proportional Rayleigh coefficient (s) for ``"rayleigh"``.
        q0: Optional initial modal displacement ``(n_modes,)``.
        qd0: Optional initial modal velocity ``(n_modes,)``.

    Returns:
        Tuple ``(q_dyn, bar_evals, bar_p)`` with shapes ``(n_modes, n_t)``, ``(n_modes,)``,
        and ``(n_modes, n_t)`` in FP64.
    """
    lam, p_t, dj, q0_arr, qd0_arr = _validate_newmark_inputs(
        evals,
        modal_forces,
        dt,
        dJ_dq,
        damping_mode=damping_mode,
        zeta=zeta,
        rayleigh_alpha=rayleigh_alpha,
        rayleigh_beta=rayleigh_beta,
        q0=q0,
        qd0=qd0,
    )
    n_m, n_t = p_t.shape
    lam_safe, c_vec, dc_dlam = _modal_damping_and_deriv(lam, damping_mode, zeta, rayleigh_alpha, rayleigh_beta)

    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt
    k_eff = lam_safe + a0 + a1 * c_vec

    # Forward trajectory (save states for exact discrete reverse recurrence)
    q_hist = np.empty((n_m, n_t), dtype=np.float64)
    qd_hist = np.empty((n_m, n_t), dtype=np.float64)
    qdd_hist = np.empty((n_m, n_t), dtype=np.float64)

    q = q0_arr.copy()
    qd = qd0_arr.copy()
    qdd = p_t[:, 0] - c_vec * qd - lam_safe * q
    q_hist[:, 0] = q
    qd_hist[:, 0] = qd
    qdd_hist[:, 0] = qdd

    for i in range(n_t - 1):
        p_eff = p_t[:, i + 1] + (a0 * q + a2 * qd + qdd) + c_vec * (a1 * q + qd)
        q_new = p_eff / k_eff
        qdd_new = a0 * (q_new - q) - a2 * qd - qdd
        qd_new = qd + 0.5 * dt * (qdd + qdd_new)
        q, qd, qdd = q_new, qd_new, qdd_new
        q_hist[:, i + 1] = q
        qd_hist[:, i + 1] = qd
        qdd_hist[:, i + 1] = qdd

    # Exact discrete backward recurrence
    eta_q = dj[:, -1].copy()
    eta_qd = np.zeros(n_m, dtype=np.float64)
    eta_qdd = np.zeros(n_m, dtype=np.float64)
    bar_p = np.zeros((n_m, n_t), dtype=np.float64)
    bar_c = np.zeros(n_m, dtype=np.float64)
    bar_k_eff = np.zeros(n_m, dtype=np.float64)

    for i in range(n_t - 2, -1, -1):
        q_i = q_hist[:, i]
        qd_i = qd_hist[:, i]
        q_ip1 = q_hist[:, i + 1]

        eta_qdd_ip1_t = eta_qdd + 0.5 * dt * eta_qd
        eta_q_ip1_t = eta_q + a0 * eta_qdd_ip1_t
        eta_p_eff = eta_q_ip1_t / k_eff

        bar_k_eff -= eta_p_eff * q_ip1
        bar_p[:, i + 1] += eta_p_eff
        bar_c += (a1 * q_i + qd_i) * eta_p_eff

        eta_q_prev = dj[:, i] + (a0 + c_vec * a1) * eta_p_eff - a0 * eta_qdd_ip1_t
        eta_qd_prev = eta_qd + (a2 + c_vec) * eta_p_eff - a2 * eta_qdd_ip1_t
        eta_qdd_prev = 0.5 * dt * eta_qd + eta_p_eff - eta_qdd_ip1_t
        eta_q, eta_qd, eta_qdd = eta_q_prev, eta_qd_prev, eta_qdd_prev

    # Reverse of initial acceleration qdd_0 = p_0 - c * qd_0 - lam * q_0
    bar_p[:, 0] += eta_qdd
    bar_c -= qd0_arr * eta_qdd
    bar_lam = -q0_arr * eta_qdd

    # Reverse of k_eff = lam + a0 + a1 * c and c(lam)
    bar_lam += bar_k_eff
    bar_c += a1 * bar_k_eff
    bar_lam += bar_c * dc_dlam

    # Zero-derivative convention below floor (matches max(lam, _LAM_FLOOR))
    bar_lam = np.where(lam >= _LAM_FLOOR, bar_lam, 0.0)
    return q_hist, bar_lam, bar_p


def newmark_modal_adjoint_jax(
    evals: np.ndarray,
    modal_forces: np.ndarray,
    dt: float,
    dJ_dq: np.ndarray,
    *,
    damping_mode: Literal["modal_zeta", "rayleigh"] = "modal_zeta",
    zeta: float = 0.03,
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    q0: np.ndarray | None = None,
    qd0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact discrete adjoint of modal Newmark-beta via FP64 ``jax.lax.scan``.

    Args:
        evals: Modal eigenvalues ``lam_k = omega_k^2`` of shape ``(n_modes,)`` in (rad/s)².
        modal_forces: Generalized modal load history ``p_{k,n}`` of shape ``(n_modes, n_t)``.
        dt: Uniform positive time step (s).
        dJ_dq: Upstream cotangent ``dJ / dq_{k,n}`` of shape ``(n_modes, n_t)``.
        damping_mode: ``"modal_zeta"`` or ``"rayleigh"``.
        zeta: Modal viscous damping ratio for ``"modal_zeta"``.
        rayleigh_alpha: Mass-proportional Rayleigh coefficient (1/s) for ``"rayleigh"``.
        rayleigh_beta: Stiffness-proportional Rayleigh coefficient (s) for ``"rayleigh"``.
        q0: Optional initial modal displacement ``(n_modes,)``.
        qd0: Optional initial modal velocity ``(n_modes,)``.

    Returns:
        Tuple ``(q_dyn, bar_evals, bar_p)`` in FP64.

    Raises:
        RuntimeError: If JAX is unavailable.
    """
    if not HAS_JAX:
        raise RuntimeError("JAX backend is not available. Install `jax` with FP64 support.")

    lam, p_t, dj, q0_arr, qd0_arr = _validate_newmark_inputs(
        evals,
        modal_forces,
        dt,
        dJ_dq,
        damping_mode=damping_mode,
        zeta=zeta,
        rayleigh_alpha=rayleigh_alpha,
        rayleigh_beta=rayleigh_beta,
        q0=q0,
        qd0=qd0,
    )
    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt
    dt_f = float(dt)
    zeta_f = float(zeta)
    alpha_f = float(rayleigh_alpha)
    beta_f = float(rayleigh_beta)
    use_modal_zeta = damping_mode == "modal_zeta"

    lam_j = jnp.asarray(lam, dtype=jnp.float64)
    p_j = jnp.asarray(p_t, dtype=jnp.float64)
    dj_j = jnp.asarray(dj, dtype=jnp.float64)
    q0_j = jnp.asarray(q0_arr, dtype=jnp.float64)
    qd0_j = jnp.asarray(qd0_arr, dtype=jnp.float64)

    def _forward_q(lam_in, p_in):
        lam_safe = jnp.maximum(lam_in, _LAM_FLOOR)
        if use_modal_zeta:
            c_vec = 2.0 * zeta_f * jnp.sqrt(lam_safe)
        else:
            c_vec = alpha_f + beta_f * lam_safe
        k_eff = lam_safe + a0 + a1 * c_vec
        qdd0 = p_in[:, 0] - c_vec * qd0_j - lam_safe * q0_j

        if p_in.shape[1] == 1:
            return q0_j[:, None]

        def _scan_step(carry, p_next):
            q, qd, qdd = carry
            p_eff = p_next + (a0 * q + a2 * qd + qdd) + c_vec * (a1 * q + qd)
            q_new = p_eff / k_eff
            qdd_new = a0 * (q_new - q) - a2 * qd - qdd
            qd_new = qd + 0.5 * dt_f * (qdd + qdd_new)
            return (q_new, qd_new, qdd_new), q_new

        _, q_rest = jax.lax.scan(_scan_step, (q0_j, qd0_j, qdd0), p_in[:, 1:].T)
        return jnp.concatenate([q0_j[:, None], q_rest.T], axis=1)

    def _scalar_loss(lam_in, p_in):
        q_out = _forward_q(lam_in, p_in)
        return jnp.sum(q_out * dj_j)

    q_dyn_j = _forward_q(lam_j, p_j)
    _, (bar_lam_j, bar_p_j) = jax.value_and_grad(_scalar_loss, argnums=(0, 1))(lam_j, p_j)
    return (
        np.asarray(q_dyn_j, dtype=np.float64),
        np.asarray(bar_lam_j, dtype=np.float64),
        np.asarray(bar_p_j, dtype=np.float64),
    )


if HAS_WARP:

    @wp.kernel
    def _newmark_init_kernel(
        evals: wp.array(dtype=wp.float64),
        c_vec: wp.array(dtype=wp.float64),
        p_t: wp.array2d(dtype=wp.float64),
        q0: wp.array(dtype=wp.float64),
        qd0: wp.array(dtype=wp.float64),
        q_hist: wp.array2d(dtype=wp.float64),
        qd_hist: wp.array2d(dtype=wp.float64),
        qdd_hist: wp.array2d(dtype=wp.float64),
    ):
        """Initialize modal Newmark-beta state at step 0 in FP64."""
        m = wp.tid()
        lam = evals[m]
        c = c_vec[m]
        q_hist[m, 0] = q0[m]
        qd_hist[m, 0] = qd0[m]
        qdd_hist[m, 0] = p_t[m, 0] - c * qd0[m] - lam * q0[m]

    @wp.kernel
    def _newmark_step_kernel(
        evals: wp.array(dtype=wp.float64),
        c_vec: wp.array(dtype=wp.float64),
        p_t: wp.array2d(dtype=wp.float64),
        q_hist: wp.array2d(dtype=wp.float64),
        qd_hist: wp.array2d(dtype=wp.float64),
        qdd_hist: wp.array2d(dtype=wp.float64),
        step_idx: int,
        dt: wp.float64,
        a0: wp.float64,
        a1: wp.float64,
        a2: wp.float64,
    ):
        """Advance one modal Newmark-beta average-acceleration step in FP64."""
        m = wp.tid()
        lam = evals[m]
        c = c_vec[m]
        k_eff = lam + a0 + a1 * c
        q = q_hist[m, step_idx]
        qd = qd_hist[m, step_idx]
        qdd = qdd_hist[m, step_idx]
        p_eff = p_t[m, step_idx + 1] + (a0 * q + a2 * qd + qdd) + c * (a1 * q + qd)
        q_new = p_eff / k_eff
        qdd_new = a0 * (q_new - q) - a2 * qd - qdd
        qd_new = qd + wp.float64(0.5) * dt * (qdd + qdd_new)
        q_hist[m, step_idx + 1] = q_new
        qd_hist[m, step_idx + 1] = qd_new
        qdd_hist[m, step_idx + 1] = qdd_new


def _resolve_warp_device(device: str) -> str:
    """Resolve ``'auto' | 'cuda' | 'cpu'`` into an active Warp device string (``'cpu'`` or ``'cuda:<idx>'``)."""
    if device == "auto":
        if HAS_WARP:
            wp.init()
            return "cuda:0" if wp.is_cuda_available() else "cpu"
        return "cpu"
    return ensure_warp_initialized(device)


def newmark_modal_adjoint_warp(
    evals: np.ndarray,
    modal_forces: np.ndarray,
    dt: float,
    dJ_dq: np.ndarray,
    *,
    damping_mode: Literal["modal_zeta", "rayleigh"] = "modal_zeta",
    zeta: float = 0.03,
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    q0: np.ndarray | None = None,
    qd0: np.ndarray | None = None,
    device: Literal["cpu", "cuda", "auto"] = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact discrete adjoint of modal Newmark-beta via NVIDIA Warp FP64 ``wp.Tape()``.

    Supports both CPU and CUDA devices; falls back cleanly to CPU when ``device="auto"`` or
    CUDA is unavailable.

    Args:
        evals: Modal eigenvalues ``lam_k = omega_k^2`` of shape ``(n_modes,)`` in (rad/s)².
        modal_forces: Generalized modal load history ``p_{k,n}`` of shape ``(n_modes, n_t)``.
        dt: Uniform positive time step (s).
        dJ_dq: Upstream cotangent ``dJ / dq_{k,n}`` of shape ``(n_modes, n_t)``.
        damping_mode: ``"modal_zeta"`` or ``"rayleigh"``.
        zeta: Modal viscous damping ratio for ``"modal_zeta"``.
        rayleigh_alpha: Mass-proportional Rayleigh coefficient (1/s) for ``"rayleigh"``.
        rayleigh_beta: Stiffness-proportional Rayleigh coefficient (s) for ``"rayleigh"``.
        q0: Optional initial modal displacement ``(n_modes,)``.
        qd0: Optional initial modal velocity ``(n_modes,)``.
        device: Target Warp device (``"cpu"``, ``"cuda"``, or ``"auto"``).

    Returns:
        Tuple ``(q_dyn, bar_evals, bar_p)`` in FP64.

    Raises:
        RuntimeError: If NVIDIA Warp is unavailable.
    """
    if not HAS_WARP:
        raise RuntimeError("NVIDIA Warp backend is not available. Run `uv sync` to install `warp-lang`.")

    lam, p_t, dj, q0_arr, qd0_arr = _validate_newmark_inputs(
        evals,
        modal_forces,
        dt,
        dJ_dq,
        damping_mode=damping_mode,
        zeta=zeta,
        rayleigh_alpha=rayleigh_alpha,
        rayleigh_beta=rayleigh_beta,
        q0=q0,
        qd0=qd0,
    )
    dev = _resolve_warp_device(device)
    n_m, n_t = p_t.shape
    lam_safe, c_vec, dc_dlam = _modal_damping_and_deriv(lam, damping_mode, zeta, rayleigh_alpha, rayleigh_beta)

    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt

    wp_evals = wp.array(lam_safe, dtype=wp.float64, device=dev, requires_grad=True)
    wp_c = wp.array(c_vec, dtype=wp.float64, device=dev, requires_grad=True)
    wp_p = wp.array(p_t, dtype=wp.float64, device=dev, requires_grad=True)
    wp_q0 = wp.array(q0_arr, dtype=wp.float64, device=dev, requires_grad=False)
    wp_qd0 = wp.array(qd0_arr, dtype=wp.float64, device=dev, requires_grad=False)
    wp_q = wp.zeros((n_m, n_t), dtype=wp.float64, device=dev, requires_grad=True)
    wp_qd = wp.zeros((n_m, n_t), dtype=wp.float64, device=dev, requires_grad=True)
    wp_qdd = wp.zeros((n_m, n_t), dtype=wp.float64, device=dev, requires_grad=True)
    wp_dj = wp.array(dj, dtype=wp.float64, device=dev, requires_grad=False)

    tape = wp.Tape()
    with tape:
        wp.launch(
            _newmark_init_kernel,
            dim=n_m,
            inputs=[wp_evals, wp_c, wp_p, wp_q0, wp_qd0, wp_q, wp_qd, wp_qdd],
            device=dev,
        )
        for i in range(n_t - 1):
            wp.launch(
                _newmark_step_kernel,
                dim=n_m,
                inputs=[wp_evals, wp_c, wp_p, wp_q, wp_qd, wp_qdd, i, float(dt), a0, a1, a2],
                device=dev,
            )

    tape.backward(grads={wp_q: wp_dj})
    q_dyn = wp_q.numpy().astype(np.float64, copy=True)
    bar_lam_direct = wp_evals.grad.numpy().astype(np.float64, copy=True)
    bar_c = wp_c.grad.numpy().astype(np.float64, copy=True)
    bar_p = wp_p.grad.numpy().astype(np.float64, copy=True)
    tape.zero()
    tape.reset()

    bar_lam = bar_lam_direct + bar_c * dc_dlam
    bar_lam = np.where(lam >= _LAM_FLOOR, bar_lam, 0.0)
    return q_dyn, bar_lam, bar_p


def _inertia_basis_operators() -> tuple[np.ndarray, np.ndarray]:
    """Return affine operators ``(d_ops, A_ops)`` for the 12 separable D'Alembert inertia bases.

    For element relative center ``r_rel = r_c - com(rho)``:
        - Bases ``0..2`` (translational + gravity): ``a_b = e_b`` (coeff ``a_G - g``)
        - Bases ``3..5`` (Euler angular accel): ``a_b = e_{b-3} x r_rel`` (coeff ``alpha``)
        - Bases ``6..11`` (6 symmetric centrifugal components of ``W = om om^T - |om|^2 I``):
          ``(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)``.
    """
    d_ops = np.zeros((12, 3), dtype=np.float64)
    A_ops = np.zeros((12, 3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)

    for a in range(3):
        d_ops[a] = eye3[a]
        A_ops[3 + a] = _skew(eye3[a])

    for idx, (i, j) in enumerate(_SYM_PAIRS):
        mat = np.zeros((3, 3), dtype=np.float64)
        mat[i, j] = 1.0
        mat[j, i] = 1.0
        A_ops[6 + idx] = mat
    return d_ops, A_ops


def _build_separable_load_basis(
    mesh: StructuredHexMesh3D,
    rho_flat: np.ndarray,
    load_nodes: np.ndarray,
    timeseries: MBDTimeSeries,
    *,
    load_scale: float,
    include_inertia: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact separable load basis ``B(rho)`` and time coefficients ``C_t``.

    Satisfies ``B(rho) @ C_t == F_ext(t) + F_inert(rho, t)`` to machine precision in FP64.
    """
    F_s = np.asarray(timeseries.force_B, dtype=np.float64) * float(load_scale)
    M_s = np.asarray(timeseries.moment_B, dtype=np.float64) * float(load_scale)
    ld_arr = np.asarray(load_nodes, dtype=np.int64)

    b_rbe = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    for col in range(6):
        fv = np.zeros(3, dtype=np.float64)
        mv = np.zeros(3, dtype=np.float64)
        if col < 3:
            fv[col] = 1.0
        else:
            mv[col - 3] = 1.0
        fr = distribute_6dof_rbe_load(mesh.coords, ld_arr, fv, mv)
        for idx_n, nd in enumerate(ld_arr):
            b_rbe[3 * int(nd) : 3 * int(nd) + 3, col] += fr[idx_n]

    c_rbe = np.hstack([F_s, M_s]).T  # (6, n_t)
    if not include_inertia:
        return b_rbe, c_rbe

    a_s = np.asarray(timeseries.a_G_B, dtype=np.float64) * float(load_scale)
    om_t = np.asarray(timeseries.omega_B, dtype=np.float64)
    al_t = np.asarray(timeseries.alpha_B, dtype=np.float64)
    g_t = np.asarray(timeseries.gravity_B, dtype=np.float64)
    n_t = a_s.shape[0]

    m_el = mesh.rho_mat * mesh.elem_vol * rho_flat
    m_tot = max(float(np.sum(m_el)), _LAM_FLOOR)
    r_c = mesh.elem_centers
    com = np.sum(m_el[:, None] * r_c, axis=0) / m_tot
    r_rel = r_c - com[None, :]

    d_ops, A_ops = _inertia_basis_operators()
    b_inert = np.zeros((mesh.n_nodes, 3, 12), dtype=np.float64)
    conn_flat = mesh.conn.ravel()
    for b in range(12):
        a_elem = d_ops[b][None, :] + r_rel @ A_ops[b].T
        f_elem = -m_el[:, None] * a_elem
        for d in range(3):
            np.add.at(b_inert[:, d, b], conn_flat, np.repeat(f_elem[:, d] / 8.0, 8))

    om_sq = np.sum(om_t * om_t, axis=1)
    c_inert = np.empty((12, n_t), dtype=np.float64)
    c_inert[0:3, :] = (a_s - g_t).T
    c_inert[3:6, :] = al_t.T
    for idx, (i, j) in enumerate(_SYM_PAIRS):
        if i == j:
            c_inert[6 + idx, :] = om_t[:, i] * om_t[:, i] - om_sq
        else:
            c_inert[6 + idx, :] = om_t[:, i] * om_t[:, j]

    B_full = np.hstack([b_rbe, b_inert.reshape(mesh.n_dof, 12)])
    C_full = np.vstack([c_rbe, c_inert])
    return B_full, C_full


def _inertia_basis_sensitivity(
    mesh: StructuredHexMesh3D,
    rho_flat: np.ndarray,
    bar_B_inert: np.ndarray,
) -> np.ndarray:
    """Compute exact ``d(sum_b bar_B_inert[:, b]^T B_inert[:, b](rho)) / drho_e`` incl. COM shift."""
    m_unit = float(mesh.rho_mat * mesh.elem_vol)
    m_el = m_unit * rho_flat
    m_sum = float(np.sum(m_el))
    m_tot = max(m_sum, _LAM_FLOOR)
    r_c = mesh.elem_centers
    com = np.sum(m_el[:, None] * r_c, axis=0) / m_tot
    r_rel = r_c - com[None, :]

    d_ops, A_ops = _inertia_basis_operators()
    v_nodes = bar_B_inert.reshape(mesh.n_nodes, 3, 12)
    u_bar_e = np.mean(v_nodes[mesh.conn], axis=1)  # (n_elems, 3, 12)

    grad = np.zeros(mesh.n_elems, dtype=np.float64)
    w_com_num = np.zeros(3, dtype=np.float64)
    for b in range(12):
        a_elem = d_ops[b][None, :] + r_rel @ A_ops[b].T
        u_b = u_bar_e[:, :, b]
        grad -= m_unit * np.sum(u_b * a_elem, axis=1)
        if m_sum > _LAM_FLOOR and b >= 3:
            w_com_num += np.sum(m_el[:, None] * (u_b @ A_ops[b]), axis=0)

    if m_sum > _LAM_FLOOR:
        grad += m_unit * (r_rel @ (w_com_num / m_tot))
    return grad


def solve_eigenvector_adjoint_modes(
    K_ff: sparse.csc_matrix,
    lu_ff: Any,
    m_f: np.ndarray,
    evals: np.ndarray,
    phi_f: np.ndarray,
    bar_evals: np.ndarray,
    bar_phi_f: np.ndarray,
    *,
    deg_eig_tol: float = 1e-4,
    deg_reg_eps: float = 1e-6,
    perp_pcg_tol: float = 1e-10,
    perp_pcg_max_iter: int = 40,
    skip_deg_pairs: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, list[tuple[int, int]]]:
    """Solve truncated eigenspace Lagrangian adjoint equations without computing all N modes.

    Solves stationarity conditions of:
        ``L = J + sum_k mu_k^T (K - lam_k M) phi_k + sum_k gamma_k (phi_k^T M phi_k - 1)``

    Yields:
        - ``gamma_k = -0.5 * phi_k^T bar_phi_k``
        - ``mu_k = bar_lam_k phi_k + sum_{j != k} c_{kj} phi_j + mu_perp_k``
        - ``(K - lam_k M) mu_perp_k = -(bar_phi_k - M Phi (Phi^T bar_phi_k))`` with
          ``Phi^T M mu_perp_k = 0`` solved via ``lu_ff``-preconditioned projected PCG (with
          GMRES fallback if curvature becomes non-positive).

    Args:
        K_ff: Reduced symmetric positive-definite stiffness matrix ``(n_f, n_f)``.
        lu_ff: Pre-factorized ``splu(K_ff)`` handle reused for preconditioning.
        m_f: Reduced lumped mass diagonal vector ``(n_f,)`` (Pedersen-modified).
        evals: Retained eigenvalues ``(n_modes,)`` in ascending order.
        phi_f: Retained M-orthonormal eigenvectors on free DOFs ``(n_f, n_modes)``.
        bar_evals: Upstream cotangent ``dJ / dlam_k`` of shape ``(n_modes,)``.
        bar_phi_f: Upstream cotangent ``dJ / dphi_k`` on free DOFs ``(n_f, n_modes)``.
        deg_eig_tol: Relative gap threshold flagging degenerate/near-repeated pairs.
        deg_reg_eps: Relative Tikhonov damping factor for degenerate cross-terms.
        perp_pcg_tol: Relative residual tolerance for M-orthogonal complement solves.
        perp_pcg_max_iter: Maximum projected PCG iterations per mode before GMRES fallback.
        skip_deg_pairs: Optional set of sorted degenerate pairs ``(j, k)`` whose cross-terms
            are handled externally via exact Daleckii-Krein derivatives (still flagged in
            ``deg_mode_pairs``, with ``c_kj`` set to ``0.0`` to avoid double-counting).

    Returns:
        Tuple ``(mu_f, gamma, max_perp_residual, deg_mode_pairs)``.
    """
    lam = np.asarray(evals, dtype=np.float64)
    phi = np.asarray(phi_f, dtype=np.float64)
    b_lam = np.asarray(bar_evals, dtype=np.float64)
    b_phi = np.asarray(bar_phi_f, dtype=np.float64)
    m_vec = np.maximum(np.asarray(m_f, dtype=np.float64), _LAM_FLOOR)

    n_f, n_m = phi.shape
    if n_f == 0 or n_m == 0:
        raise ValueError("phi_f must be non-empty.")

    m_phi = m_vec[:, None] * phi  # (n_f, n_m)

    def _proj_perp(v: np.ndarray) -> np.ndarray:
        return v - phi @ (m_phi.T @ v)

    def _proj_perp_T(r: np.ndarray) -> np.ndarray:
        return r - m_phi @ (phi.T @ r)

    def _precond(r: np.ndarray) -> np.ndarray:
        return _proj_perp(lu_ff.solve(_proj_perp_T(r)))

    phi_T_bphi = phi.T @ b_phi  # (n_m, n_m): entry (j, k) = phi_j^T bar_phi_k
    gamma = -0.5 * np.diag(phi_T_bphi).copy()
    mu_f = np.zeros((n_f, n_m), dtype=np.float64)
    deg_pairs_set: set[tuple[int, int]] = set()
    max_perp_residual = 0.0

    for k in range(n_m):
        lam_k = float(lam[k])
        coeffs = np.zeros(n_m, dtype=np.float64)
        coeffs[k] = b_lam[k]
        for j in range(n_m):
            if j == k:
                continue
            diff = float(lam[j] - lam_k)
            scale = max(abs(float(lam[j])), abs(lam_k), _LAM_FLOOR)
            proj_jk = float(phi_T_bphi[j, k])
            if abs(diff) / scale < deg_eig_tol:
                pair = (min(j, k), max(j, k))
                deg_pairs_set.add(pair)
                if skip_deg_pairs is not None and pair in skip_deg_pairs:
                    coeffs[j] = 0.0
                else:
                    reg = (deg_reg_eps * max(abs(lam_k), _LAM_FLOOR)) ** 2
                    coeffs[j] = -(diff * proj_jk) / (diff * diff + reg)
            else:
                coeffs[j] = -proj_jk / diff

        mu_perp = np.zeros(n_f, dtype=np.float64)
        if n_m < n_f:
            rhs = -_proj_perp_T(b_phi[:, k])
            rhs_norm = float(np.linalg.norm(rhs))
            bphi_norm = max(float(np.linalg.norm(b_phi[:, k])), 1.0)
            if rhs_norm > 1e-15 * bphi_norm:

                def _apply_op(v: np.ndarray, lk: float = lam_k) -> np.ndarray:
                    pv = _proj_perp(v)
                    return _proj_perp_T(K_ff @ pv - lk * (m_vec * pv))

                # Projected PCG on the M-orthogonal complement
                x = np.zeros(n_f, dtype=np.float64)
                r = rhs.copy()
                z = _precond(r)
                p = z.copy()
                rz = float(r @ z)
                pcg_ok = math.isfinite(rz) and rz > 0.0

                if pcg_ok:
                    for _ in range(perp_pcg_max_iter):
                        Ap = _apply_op(p)
                        pAp = float(p @ Ap)
                        if not math.isfinite(pAp) or pAp <= 0.0:
                            pcg_ok = False
                            break
                        alpha = rz / pAp
                        x = x + alpha * p
                        r = _proj_perp_T(r - alpha * Ap)
                        if float(np.linalg.norm(r)) <= perp_pcg_tol * rhs_norm:
                            break
                        z = _precond(r)
                        rz_new = float(r @ z)
                        if not math.isfinite(rz_new) or rz_new <= 0.0:
                            pcg_ok = False
                            break
                        p = _proj_perp(z + (rz_new / rz) * p)
                        rz = rz_new

                x = _proj_perp(x)
                r_chk = _proj_perp_T(rhs - (K_ff @ x - lam_k * (m_vec * x)))
                rel_res = float(np.linalg.norm(r_chk) / max(rhs_norm, 1e-30))

                if (not pcg_ok) or rel_res > max(perp_pcg_tol * 10.0, 1e-8):
                    op_lin = LinearOperator((n_f, n_f), matvec=_apply_op, dtype=np.float64)
                    m_lin = LinearOperator((n_f, n_f), matvec=_precond, dtype=np.float64)
                    x_gm, _ = gmres(
                        op_lin,
                        rhs,
                        x0=x,
                        M=m_lin,
                        rtol=perp_pcg_tol,
                        atol=0.0,
                        maxiter=max(2 * perp_pcg_max_iter, 60),
                    )
                    x_gm = _proj_perp(np.asarray(x_gm, dtype=np.float64))
                    r_gm = _proj_perp_T(rhs - (K_ff @ x_gm - lam_k * (m_vec * x_gm)))
                    rel_gm = float(np.linalg.norm(r_gm) / max(rhs_norm, 1e-30))
                    if rel_gm < rel_res:
                        x = x_gm
                        rel_res = rel_gm

                mu_perp = x
                max_perp_residual = max(max_perp_residual, rel_res)

        mu_f[:, k] = phi @ coeffs + mu_perp

    return mu_f, gamma, max_perp_residual, sorted(deg_pairs_set)


def _trapezoidal_weights(n_t: int) -> np.ndarray:
    """Return normalized trapezoidal time-integration weights summing to 1.0."""
    if n_t == 1:
        return np.array([1.0], dtype=np.float64)
    w = np.ones(n_t, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    w /= float(np.sum(w))
    return w


def _single_mode_dk_sensitivities(
    lam_avg: float,
    p_s: np.ndarray,
    dt: float,
    alpha_t: np.ndarray,
    cfg: ModalTransientAdjointConfig,
    *,
    l_s: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    """Compute single-mode ``(bar_lam, bar_p, bar_l)`` for exact Daleckii-Krein repeated-mode terms."""
    lam_1d = np.array([lam_avg], dtype=np.float64)
    p_2d = p_s[None, :]
    q_s = _forward_q_only(lam_1d, p_2d, dt, cfg)
    q_1d = q_s[0]

    if cfg.objective in ("time_integrated_energy", "ks_peak_energy"):
        dj_dq = ((lam_avg * q_1d) * alpha_t)[None, :]
        bl_dir = 0.5 * float((q_1d * q_1d) @ alpha_t)
        bp_dir = np.zeros_like(p_s)
        if cfg.include_mode_acceleration:
            bl_dir += 0.5 * float(((p_s * p_s) / (lam_avg * lam_avg)) @ alpha_t)
            bp_dir = -(p_s / lam_avg) * alpha_t
        bar_l = 0.0
    elif cfg.objective == "time_integrated_compliance":
        dj_dq = (p_s * alpha_t)[None, :]
        bl_dir = 0.0
        bp_dir = q_1d * alpha_t
        if cfg.include_mode_acceleration:
            bl_dir = float(((p_s * p_s) / (lam_avg * lam_avg)) @ alpha_t)
            bp_dir = bp_dir - 2.0 * (p_s / lam_avg) * alpha_t
        bar_l = 0.0
    else:  # "ks_peak_disp"
        dj_dq = (l_s * alpha_t)[None, :]
        bl_dir = 0.0
        bp_dir = np.zeros_like(p_s)
        dq_obs = q_1d
        if cfg.include_mode_acceleration:
            bl_dir = l_s * float((p_s @ alpha_t) / (lam_avg * lam_avg))
            bp_dir = -(l_s / lam_avg) * alpha_t
            dq_obs = q_1d - (p_s / lam_avg)
        bar_l = float(dq_obs @ alpha_t)

    _, bl_time, bp_time = newmark_modal_adjoint_backward(
        lam_1d,
        p_2d,
        dt,
        dj_dq,
        damping_mode=cfg.damping_mode,
        zeta=cfg.damping_zeta,
        rayleigh_alpha=cfg.rayleigh_alpha,
        rayleigh_beta=cfg.rayleigh_beta,
    )
    return bl_dir + float(bl_time[0]), bp_dir + bp_time[0], bar_l


def _run_time_adjoint(
    cfg: ModalTransientAdjointConfig,
    evals: np.ndarray,
    p_t: np.ndarray,
    dt: float,
    dJ_dq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Dispatch the modal Newmark-beta reverse pass to the configured backend."""
    kwargs = {
        "damping_mode": cfg.damping_mode,
        "zeta": cfg.damping_zeta,
        "rayleigh_alpha": cfg.rayleigh_alpha,
        "rayleigh_beta": cfg.rayleigh_beta,
    }
    if cfg.time_backend == "analytic":
        q_dyn, bar_lam, bar_p = newmark_modal_adjoint_backward(evals, p_t, dt, dJ_dq, **kwargs)
        return q_dyn, bar_lam, bar_p, "analytic"
    if cfg.time_backend == "jax":
        q_dyn, bar_lam, bar_p = newmark_modal_adjoint_jax(evals, p_t, dt, dJ_dq, **kwargs)
        return q_dyn, bar_lam, bar_p, "jax"

    dev = _resolve_warp_device(cfg.device)
    q_dyn, bar_lam, bar_p = newmark_modal_adjoint_warp(evals, p_t, dt, dJ_dq, device=dev, **kwargs)
    backend_tag = "warp_cuda" if dev.startswith("cuda") else "warp_cpu"
    return q_dyn, bar_lam, bar_p, backend_tag


def _forward_q_only(
    evals: np.ndarray,
    p_t: np.ndarray,
    dt: float,
    cfg: ModalTransientAdjointConfig,
) -> np.ndarray:
    """Integrate modal coordinates forward in FP64 without allocating backward buffers."""
    n_m, n_t = p_t.shape
    lam_safe, c_vec, _ = _modal_damping_and_deriv(
        evals, cfg.damping_mode, cfg.damping_zeta, cfg.rayleigh_alpha, cfg.rayleigh_beta
    )
    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt
    k_eff = lam_safe + a0 + a1 * c_vec

    q_dyn = np.empty((n_m, n_t), dtype=np.float64)
    q = np.zeros(n_m, dtype=np.float64)
    qd = np.zeros(n_m, dtype=np.float64)
    qdd = p_t[:, 0].copy()
    q_dyn[:, 0] = q
    for i in range(n_t - 1):
        p_eff = p_t[:, i + 1] + (a0 * q + a2 * qd + qdd) + c_vec * (a1 * q + qd)
        q_new = p_eff / k_eff
        qdd_new = a0 * (q_new - q) - a2 * qd - qdd
        qd_new = qd + 0.5 * dt * (qdd + qdd_new)
        q, qd, qdd = q_new, qd_new, qdd_new
        q_dyn[:, i + 1] = q
    return q_dyn


def evaluate_modal_transient_objective_and_grad(
    mesh: StructuredHexMesh3D,
    rho_phys_3d: np.ndarray,
    load_nodes: np.ndarray,
    fixed_nodes: np.ndarray,
    timeseries: MBDTimeSeries,
    config: ModalTransientAdjointConfig | None = None,
    *,
    fixed_dofs: np.ndarray | None = None,
    load_scale: float = 1.0,
    penal: float = 3.0,
    K_ff: Any | None = None,
    lu_ff: Any | None = None,
) -> ModalTransientAdjointResult:
    """Evaluate a modal transient dynamic objective and its exact discrete gradient wrt ``rho_phys_3d``.

    Combines Pedersen (2000) eigenmode extraction, separable 18-basis Mode-Acceleration static
    correction, consistent discrete Newmark-beta reverse-mode time differentiation, truncated
    eigenspace Lagrangian adjoint solves, and exact COM-shift D'Alembert inertia derivatives.

    Args:
        mesh: Source 3D structured hexahedral mesh (``mm-N-s-MPa-tonne``).
        rho_phys_3d: Physical element density array of shape ``(nx, ny, nz)``.
        load_nodes: 0-based node indices where 6-DoF joint RBE loads act.
        fixed_nodes: 0-based constrained node indices (used when ``fixed_dofs is None``).
        timeseries: MBD body-frame time series (``mm-N-s``).
        config: Optional ``ModalTransientAdjointConfig``; defaults to standard settings.
        fixed_dofs: Optional explicit global DOF indices to constrain (e.g., roller BCs).
        load_scale: Multiplicative scale applied to forces, moments, and linear accelerations.
        penal: SIMP stiffness penalization exponent ``p``.
        K_ff: Optional pre-assembled reduced stiffness matrix ``(n_free, n_free)``.
        lu_ff: Optional pre-factorized ``splu(K_ff)`` handle.

    Returns:
        ``ModalTransientAdjointResult`` with objective value, exact gradient ``(nx, ny, nz)``,
        frequencies, DAF, strain energy history, diagnostic ratios, and timing.
    """
    t0 = time.perf_counter()
    cfg = ModalTransientAdjointConfig() if config is None else config
    if cfg.objective not in _VALID_OBJECTIVES:
        raise ValueError(f"Unknown objective {cfg.objective!r}; expected one of {_VALID_OBJECTIVES}.")
    if cfg.time_backend not in _VALID_BACKENDS:
        raise ValueError(f"Unknown time_backend {cfg.time_backend!r}; expected one of {_VALID_BACKENDS}.")
    if cfg.n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {cfg.n_modes}.")
    if not (0.0 < cfg.pedersen_cutoff <= 1.0):
        raise ValueError(f"pedersen_cutoff must lie in (0, 1], got {cfg.pedersen_cutoff}.")
    if cfg.ks_scale_ref is not None and cfg.ks_scale_ref <= 0.0:
        raise ValueError(f"ks_scale_ref must be positive when provided, got {cfg.ks_scale_ref}.")

    rho_arr = np.asarray(rho_phys_3d, dtype=np.float64)
    if rho_arr.shape != (mesh.nx, mesh.ny, mesh.nz):
        raise ValueError(f"Expected rho_phys_3d shape {(mesh.nx, mesh.ny, mesh.nz)}, got {rho_arr.shape}.")
    rho_flat = rho_arr.ravel()

    obs_vec: np.ndarray | None = None
    if cfg.objective == "ks_peak_disp":
        if cfg.obs_dof_vector is None:
            raise ValueError("obs_dof_vector must be provided when objective == 'ks_peak_disp'.")
        obs_vec = np.asarray(cfg.obs_dof_vector, dtype=np.float64).ravel()
        if obs_vec.size != mesh.n_dof or not np.all(np.isfinite(obs_vec)):
            raise ValueError(f"obs_dof_vector must be a finite vector of length {mesh.n_dof}.")

    t_arr = np.asarray(timeseries.t, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("timeseries.t must be a 1D array with at least 2 timestamps.")
    dt = float(np.median(np.diff(t_arr)))
    if dt <= 0.0:
        raise ValueError(f"Non-positive median timestep dt={dt}.")
    n_t = t_arr.size

    if fixed_dofs is None:
        fix_arr = np.asarray(fixed_nodes, dtype=np.int64)
        fixed_dofs_arr = (
            np.concatenate([3 * fix_arr + d for d in range(3)])
            if fix_arr.size > 0
            else np.zeros(0, dtype=np.int64)
        )
    else:
        fixed_dofs_arr = np.unique(np.asarray(fixed_dofs, dtype=np.int64))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs_arr] = False
    free_dofs = np.flatnonzero(free_mask)
    if free_dofs.size == 0:
        raise ValueError("All DOFs are constrained; at least one free DOF is required.")

    # Assemble & factor K_ff once per iteration
    if K_ff is None:
        K_full = mesh.assemble_K(rho_arr, penal=penal)
        K_ff_csc = K_full[free_dofs][:, free_dofs].tocsc()
    else:
        K_ff_csc = K_ff.tocsc() if hasattr(K_ff, "tocsc") else K_ff
    lu_use = splu(K_ff_csc) if lu_ff is None else lu_ff

    # Pedersen (2000) eigenmodes (M-orthonormal)
    omegas, phi_full, m_vec = compute_structural_eigenmodes(
        mesh,
        rho_arr,
        free_dofs,
        n_modes=cfg.n_modes,
        penal=penal,
        pedersen_cutoff=cfg.pedersen_cutoff,
        K_ff=K_ff_csc,
        lu_ff=lu_use,
    )
    evals = omegas * omegas
    phi_f = phi_full[free_dofs, :]
    m_f = np.maximum(m_vec[free_dofs], _LAM_FLOOR)
    n_m = evals.size

    # Separable 6-DoF RBE (+ optional 12 D'Alembert inertia) load basis: B(rho) @ C_t == F(rho, t)
    B_mat, C_t = _build_separable_load_basis(
        mesh,
        rho_flat,
        load_nodes,
        timeseries,
        load_scale=load_scale,
        include_inertia=cfg.include_inertia,
    )
    n_b = B_mat.shape[1]
    P_B = phi_full.T @ B_mat  # (n_m, n_b)
    p_t = P_B @ C_t  # (n_m, n_t)
    q_qs = p_t / evals[:, None]

    # Forward modal displacement needed to build objective seeds dJ_dq
    q_dyn_fwd = _forward_q_only(evals, p_t, dt, cfg)

    # Mode-Acceleration static basis V = K^{-1} B
    V_mat: np.ndarray | None = None
    S_stat: np.ndarray | None = None
    mode_accel_corr_ratio = 0.0
    if cfg.include_mode_acceleration:
        V_mat = np.zeros((mesh.n_dof, n_b), dtype=np.float64)
        for b in range(n_b):
            V_mat[free_dofs, b] = lu_use.solve(B_mat[free_dofs, b])
        S_stat = B_mat.T @ V_mat
        S_stat = 0.5 * (S_stat + S_stat.T)

        # Diagnostic ||U_stat - Phi q_qs||_F / ||Phi q_dyn||_F without materializing (n_dof, n_t)
        D_res = V_mat - phi_full @ (P_B / evals[:, None])
        C_gram = C_t @ C_t.T
        corr_sq = max(float(np.sum((D_res.T @ D_res) * C_gram)), 0.0)
        q_gram = q_dyn_fwd @ q_dyn_fwd.T
        dyn_sq = max(float(np.sum((phi_full.T @ phi_full) * q_gram)), 0.0)
        mode_accel_corr_ratio = float(math.sqrt(corr_sq) / max(math.sqrt(dyn_sq), 1e-30))
        if mode_accel_corr_ratio > cfg.warn_mode_accel_ratio:
            warnings.warn(
                f"Mode-acceleration correction ratio {mode_accel_corr_ratio:.3f} exceeds "
                f"threshold {cfg.warn_mode_accel_ratio:.3f}; consider increasing n_modes (currently {n_m}).",
                RuntimeWarning,
                stacklevel=2,
            )

    # Exact strain energy & quasi-static energy histories
    two_U_raw = np.sum(evals[:, None] * (q_dyn_fwd * q_dyn_fwd), axis=0)
    if cfg.include_mode_acceleration and S_stat is not None:
        stat_quad = np.einsum("at,ab,bt->t", C_t, S_stat, C_t)
        two_U_qs_raw = stat_quad
        two_U_raw = two_U_raw + stat_quad - np.sum((p_t * p_t) / evals[:, None], axis=0)
    else:
        stat_quad = None
        two_U_qs_raw = np.sum((p_t * p_t) / evals[:, None], axis=0)

    U_raw = 0.5 * two_U_raw
    U_dyn_ts = np.maximum(U_raw, 0.0)
    U_dyn_max = float(np.max(U_dyn_ts))
    U_qs_max = float(np.max(np.maximum(0.5 * two_U_qs_raw, 0.0)))
    daf = float(math.sqrt(max(U_dyn_max, _LAM_FLOOR) / max(U_qs_max, _LAM_FLOOR)))

    # Objective value & direct partial derivatives before time-loop reverse pass
    w_trap = _trapezoidal_weights(n_t)
    ks_scale = 1.0 if cfg.ks_scale_ref is None else float(cfg.ks_scale_ref)

    bar_evals_dir = np.zeros(n_m, dtype=np.float64)
    bar_p_dir = np.zeros((n_m, n_t), dtype=np.float64)
    bar_phi_dir = np.zeros((mesh.n_dof, n_m), dtype=np.float64)
    G_stat: np.ndarray | None = None
    disp_c_bar: np.ndarray | None = None

    if cfg.objective in ("time_integrated_energy", "ks_peak_energy"):
        if cfg.objective == "time_integrated_energy":
            obj_val = float(np.dot(w_trap, U_raw))
            alpha_t = w_trap
        else:
            ks_val, alpha_t = ks_aggregation_with_grad(U_raw / ks_scale, kappa=cfg.ks_kappa)
            obj_val = float(ks_scale * ks_val)

        dJ_dq = (evals[:, None] * q_dyn_fwd) * alpha_t[None, :]
        bar_evals_dir += 0.5 * ((q_dyn_fwd * q_dyn_fwd) @ alpha_t)
        if cfg.include_mode_acceleration:
            bar_evals_dir += 0.5 * (((p_t * p_t) / (evals[:, None] ** 2)) @ alpha_t)
            bar_p_dir -= (p_t / evals[:, None]) * alpha_t[None, :]
            G_stat = 0.5 * (C_t @ (alpha_t[:, None] * C_t.T))
            G_stat = 0.5 * (G_stat + G_stat.T)

    elif cfg.objective == "time_integrated_compliance":
        assert stat_quad is None or S_stat is not None
        if cfg.include_mode_acceleration and stat_quad is not None:
            comp_t = np.sum(p_t * q_dyn_fwd, axis=0) + stat_quad - np.sum((p_t * p_t) / evals[:, None], axis=0)
            bar_evals_dir += ((p_t * p_t) / (evals[:, None] ** 2)) @ w_trap
            bar_p_dir += (q_dyn_fwd - 2.0 * (p_t / evals[:, None])) * w_trap[None, :]
            G_stat = C_t @ (w_trap[:, None] * C_t.T)
            G_stat = 0.5 * (G_stat + G_stat.T)
        else:
            comp_t = np.sum(p_t * q_dyn_fwd, axis=0)
            bar_p_dir += q_dyn_fwd * w_trap[None, :]
        obj_val = float(np.dot(w_trap, comp_t))
        dJ_dq = p_t * w_trap[None, :]

    else:  # "ks_peak_disp"
        assert obs_vec is not None
        l_phi = phi_full.T @ obs_vec  # (n_m,)
        if cfg.include_mode_acceleration and V_mat is not None:
            l_V = V_mat.T @ obs_vec  # (n_b,)
            u_obs_t = l_phi @ (q_dyn_fwd - q_qs) + l_V @ C_t
        else:
            u_obs_t = l_phi @ q_dyn_fwd

        ks_val, alpha_t = ks_aggregation_with_grad(u_obs_t / ks_scale, kappa=cfg.ks_kappa)
        obj_val = float(ks_scale * ks_val)
        dJ_dq = l_phi[:, None] * alpha_t[None, :]

        dq_obs = (q_dyn_fwd - q_qs) if cfg.include_mode_acceleration else q_dyn_fwd
        bar_l_phi = dq_obs @ alpha_t  # (n_m,)
        bar_phi_dir += obs_vec[:, None] * bar_l_phi[None, :]
        if cfg.include_mode_acceleration:
            bar_evals_dir += (l_phi * ((p_t @ alpha_t) / (evals * evals)))
            bar_p_dir -= (l_phi[:, None] / evals[:, None]) * alpha_t[None, :]
            disp_c_bar = C_t @ alpha_t

    # Time-loop reverse differentiation (analytic / jax / warp)
    _, bar_evals_time, bar_p_time, backend_used = _run_time_adjoint(cfg, evals, p_t, dt, dJ_dq)
    bar_evals = bar_evals_dir + bar_evals_time
    bar_p = bar_p_dir + bar_p_time

    # Backpropagate modal load p = (Phi^T B) C_t to Phi and B
    G_p = bar_p @ C_t.T  # (n_m, n_b)
    bar_phi = bar_phi_dir + B_mat @ G_p.T
    bar_B = phi_full @ G_p

    # Element connectivity and material derivatives
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    E_min = float(mesh.e_min_ratio * mesh.E0)
    dE_dr = penal * (rho_flat ** (penal - 1.0)) * (float(mesh.E0) - E_min)
    pc = float(cfg.pedersen_cutoff)
    drho_m = np.where(rho_flat >= pc, 1.0, 6.0 * ((rho_flat / pc) ** 5))
    dm_dr = float(mesh.rho_mat * mesh.elem_vol) * drho_m

    # Static Mode-Acceleration adjoint contributions to K and B
    grad_elem = np.zeros(mesh.n_elems, dtype=np.float64)
    if cfg.include_mode_acceleration and V_mat is not None:
        if G_stat is not None:
            V_G = V_mat @ G_stat
            bar_B += 2.0 * V_G
            for b in range(n_b):
                grad_elem -= dE_dr * np.einsum(
                    "ij,jk,ik->i", V_G[edofs, b], mesh.Ke_unit, V_mat[edofs, b]
                )
        elif disp_c_bar is not None:
            assert obs_vec is not None
            v_bar = V_mat @ disp_c_bar
            nu_adj = np.zeros(mesh.n_dof, dtype=np.float64)
            nu_adj[free_dofs] = lu_use.solve(-obs_vec[free_dofs])
            bar_B -= nu_adj[:, None] * disp_c_bar[None, :]
            grad_elem += dE_dr * np.einsum(
                "ij,jk,ik->i", nu_adj[edofs], mesh.Ke_unit, v_bar[edofs]
            )

    # Identify coalesced mode pairs (< 1e-6 relative gap) for exact Daleckii-Krein derivatives
    dk_pairs: set[tuple[int, int]] = set()
    for j in range(n_m):
        for k in range(j + 1, n_m):
            gap = abs(float(evals[k] - evals[j])) / max(abs(float(evals[j])), abs(float(evals[k])), _LAM_FLOOR)
            if gap < min(cfg.deg_eig_tol, 1e-6):
                dk_pairs.add((j, k))

    # Truncated eigenspace Lagrangian adjoint solve
    mu_f, gamma, max_perp_res, deg_pairs = solve_eigenvector_adjoint_modes(
        K_ff_csc,
        lu_use,
        m_f,
        evals,
        phi_f,
        bar_evals,
        bar_phi[free_dofs, :],
        deg_eig_tol=cfg.deg_eig_tol,
        deg_reg_eps=cfg.deg_reg_eps,
        perp_pcg_tol=cfg.perp_pcg_tol,
        perp_pcg_max_iter=cfg.perp_pcg_max_iter,
        skip_deg_pairs=dk_pairs,
    )
    mu_full = np.zeros((mesh.n_dof, n_m), dtype=np.float64)
    mu_full[free_dofs, :] = mu_f

    dJ_dm = np.zeros(mesh.n_elems, dtype=np.float64)
    for k in range(n_m):
        mk = mu_full[:, k]
        pk = phi_full[:, k]
        grad_elem += dE_dr * np.einsum("ij,jk,ik->i", mk[edofs], mesh.Ke_unit, pk[edofs])

        mk_n = mk.reshape(mesh.n_nodes, 3)
        pk_n = pk.reshape(mesh.n_nodes, 3)
        nodal_m_w = -float(evals[k]) * np.sum(mk_n * pk_n, axis=1) + float(gamma[k]) * np.sum(
            pk_n * pk_n, axis=1
        )
        dJ_dm += np.mean(nodal_m_w[mesh.conn], axis=1)

    # Exact Daleckii-Krein symmetric cross-terms for truly coalesced/repeated eigenvalue pairs
    if dk_pairs:
        alpha_dk = w_trap if cfg.objective == "time_integrated_compliance" else alpha_t
        f_full_t = B_mat @ C_t
        inv_rt2 = 1.0 / math.sqrt(2.0)
        for j, k in sorted(dk_pairs):
            lam_avg = 0.5 * (float(evals[j]) + float(evals[k]))
            p_plus = inv_rt2 * (p_t[j] + p_t[k])
            p_minus = inv_rt2 * (p_t[j] - p_t[k])
            phi_plus = inv_rt2 * (phi_full[:, j] + phi_full[:, k])
            phi_minus = inv_rt2 * (phi_full[:, j] - phi_full[:, k])

            if obs_vec is not None:
                l_plus = float(phi_plus @ obs_vec)
                l_minus = float(phi_minus @ obs_vec)
            else:
                l_plus = 0.0
                l_minus = 0.0

            bl_p, bp_p, bl_obs_p = _single_mode_dk_sensitivities(lam_avg, p_plus, dt, alpha_dk, cfg, l_s=l_plus)
            bl_m, bp_m, bl_obs_m = _single_mode_dk_sensitivities(lam_avg, p_minus, dt, alpha_dk, cfg, l_s=l_minus)
            kappa_jk = bl_p - bl_m

            bphi_p = f_full_t @ bp_p + (bl_obs_p * obs_vec if obs_vec is not None else 0.0)
            bphi_m = f_full_t @ bp_m + (bl_obs_m * obs_vec if obs_vec is not None else 0.0)
            gamma_sym = -0.25 * (float(phi_plus @ bphi_p) - float(phi_minus @ bphi_m))

            pj = phi_full[:, j]
            pk = phi_full[:, k]
            grad_elem += kappa_jk * dE_dr * np.einsum("ij,jk,ik->i", pj[edofs], mesh.Ke_unit, pk[edofs])

            pjn = pj.reshape(mesh.n_nodes, 3)
            pkn = pk.reshape(mesh.n_nodes, 3)
            m_sym = np.mean(np.sum(pjn * pkn, axis=1)[mesh.conn], axis=1)
            dJ_dm += (-lam_avg * kappa_jk + 2.0 * gamma_sym) * m_sym

    grad_elem += dm_dr * dJ_dm

    # Exact D'Alembert inertia basis sensitivity (including COM-shift adjoint term)
    if cfg.include_inertia:
        grad_elem += _inertia_basis_sensitivity(mesh, rho_flat, bar_B[:, 6:18])

    elapsed_s = float(time.perf_counter() - t0)
    return ModalTransientAdjointResult(
        objective_value=obj_val,
        grad_rho_3d=grad_elem.reshape(mesh.nx, mesh.ny, mesh.nz),
        freqs_hz=[float(w / (2.0 * math.pi)) for w in omegas],
        daf=daf,
        U_dyn_timeseries=U_dyn_ts,
        U_dyn_max=U_dyn_max,
        mode_accel_corr_ratio=mode_accel_corr_ratio,
        max_perp_residual=max_perp_res,
        deg_mode_pairs=deg_pairs,
        time_backend_used=backend_used,
        elapsed_s=elapsed_s,
    )
