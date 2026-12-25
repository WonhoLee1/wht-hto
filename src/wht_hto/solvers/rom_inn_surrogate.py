"""Linear superposition unit-load basis, POD reduced-order model, and INN-TD parametric surrogate."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from scipy import sparse

from wht_hto.solvers.chidenn_1d_basis import eval_chidenn_1d_weights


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


class PODReducedOrderModel:
    """Proper Orthogonal Decomposition (POD) spatial ROM with Galerkin projection in FP64."""

    def __init__(self) -> None:
        self.mean_field: np.ndarray | None = None
        self.basis: np.ndarray | None = None
        self.singular_values: np.ndarray | None = None
        self.energy_captured: float = 0.0

    def fit(
        self,
        snapshots: np.ndarray,
        *,
        max_modes: int | None = None,
        energy_tol: float = 1e-4,
        center: bool = False,
    ) -> PODReducedOrderModel:
        """Compute POD basis from snapshot matrix of shape ``(n_snapshots, n_dof)``."""
        mat = np.asarray(snapshots, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 1:
            raise ValueError(f"Expected 2D snapshots (n_snapshots, n_dof), got {mat.shape}.")
        if center:
            mean = np.mean(mat, axis=0)
            shifted = mat - mean[None, :]
        else:
            mean = np.zeros(mat.shape[1], dtype=np.float64)
            shifted = mat

        _, s, vt = np.linalg.svd(shifted, full_matrices=False)
        s_sq = s * s
        tot_e = float(np.sum(s_sq))
        if tot_e <= 1e-30:
            keep = 1
            captured = 1.0
        else:
            cum = np.cumsum(s_sq) / tot_e
            idx_hits = np.flatnonzero(cum >= 1.0 - float(energy_tol))
            keep = int(idx_hits[0]) + 1 if idx_hits.size > 0 else len(s)
            if max_modes is not None:
                keep = min(keep, max(1, int(max_modes)))
            captured = float(cum[keep - 1])

        self.mean_field = mean
        self.basis = vt[:keep, :].copy()
        self.singular_values = s.copy()
        self.energy_captured = captured
        return self

    def project(self, field: np.ndarray) -> np.ndarray:
        """Project full-space vector `(n_dof,)` onto POD modal coefficients `(r,)`."""
        if self.basis is None or self.mean_field is None:
            raise RuntimeError("Call fit() before project().")
        return self.basis @ (np.asarray(field, dtype=np.float64).ravel() - self.mean_field)

    def reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        """Reconstruct full-space vector `(n_dof,)` from POD coefficients `(r,)`."""
        if self.basis is None or self.mean_field is None:
            raise RuntimeError("Call fit() before reconstruct().")
        return self.mean_field + np.asarray(coeffs, dtype=np.float64) @ self.basis

    def reconstruction_error(self, field: np.ndarray) -> float:
        """Return relative L2 reconstruction error on ``field``."""
        f_arr = np.asarray(field, dtype=np.float64).ravel()
        f_rec = self.reconstruct(self.project(f_arr))
        return float(np.linalg.norm(f_rec - f_arr) / max(float(np.linalg.norm(f_arr)), 1e-30))

    def solve_galerkin(
        self,
        K_mat: sparse.spmatrix | np.ndarray,
        f_vec: np.ndarray,
    ) -> np.ndarray:
        """Solve reduced Galerkin system `(V K V^T) q = V f` and expand back to full DOFs."""
        if self.basis is None or self.mean_field is None:
            raise RuntimeError("Call fit() before solve_galerkin().")
        V = self.basis  # (r, n_dof)
        kv = K_mat @ V.T
        k_r = V @ kv
        k_r = 0.5 * (k_r + k_r.T)
        rhs = np.asarray(f_vec, dtype=np.float64).ravel()
        if np.any(self.mean_field != 0.0):
            rhs = rhs - K_mat @ self.mean_field
        f_r = V @ rhs
        q_r = np.linalg.solve(k_r, f_r)
        return self.mean_field + V.T @ q_r


def _lagrange_1d_weights(x_eval: float, knots: np.ndarray) -> np.ndarray:
    """Exact 1D Lagrange interpolation weights guaranteeing Kronecker-delta at all knots."""
    n = len(knots)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    for i in range(n):
        xi = float(knots[i])
        for j in range(n):
            if i != j:
                w[i] *= (float(x_eval) - float(knots[j])) / (xi - float(knots[j]))
    return w


def _linear_1d_weights(x_eval: float, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear 1D hat weights with linear boundary extrapolation for OOD queries."""
    k_arr = np.asarray(knots, dtype=np.float64).ravel()
    n = int(k_arr.size)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    x_val = float(x_eval)
    e = int(np.clip(int(np.searchsorted(k_arr, x_val, side="right")) - 1, 0, n - 2))
    h = float(k_arr[e + 1] - k_arr[e])
    w = np.zeros(n, dtype=np.float64)
    w[e] = (float(k_arr[e + 1]) - x_val) / h
    w[e + 1] = (x_val - float(k_arr[e])) / h
    return w


def compute_relative_residual(
    u_hat: np.ndarray,
    matvec_fn: Callable[[np.ndarray], np.ndarray],
    f_vec: np.ndarray,
    fixed_mask: np.ndarray | None = None,
) -> float:
    """Compute relative equilibrium residual ``||f - K u_hat||_2 / ||f_free||_2`` in FP64."""
    u_arr = np.asarray(u_hat, dtype=np.float64).ravel()
    f_arr = np.asarray(f_vec, dtype=np.float64).ravel()
    r = f_arr - np.asarray(matvec_fn(u_arr), dtype=np.float64).ravel()
    if fixed_mask is not None:
        fm = np.asarray(fixed_mask, dtype=bool).ravel()
        r[fm] = 0.0
        f_free_norm = float(np.linalg.norm(f_arr[~fm]))
    else:
        f_free_norm = float(np.linalg.norm(f_arr))
    return float(np.linalg.norm(r) / max(f_free_norm, 1e-30))


def compute_break_even_calls(
    t_offline_s: float,
    t_fem_single_s: float,
    t_online_s: float,
) -> float:
    """Compute break-even online query count ``N_be`` relative to single-shot FEM solves."""
    gain = float(t_fem_single_s) - float(t_online_s)
    if gain <= 0.0:
        return float("inf")
    if float(t_offline_s) <= 0.0:
        return 1.0
    return float(math.ceil(float(t_offline_s) / max(gain, 1e-12)))


class INNTDParametricSurrogate:
    """Tensor-product POD + 1D C-HiDeNN / linear / Lagrange parametric surrogate (Track B INN-TD).

    Provides Kronecker-delta interpolation at training parameter knots, local C-HiDeNN
    suppression of Runge oscillation, physical residual gating, and warm-start seeds.
    """

    def __init__(self) -> None:
        self.param_grids: list[np.ndarray] = []
        self.pod: PODReducedOrderModel | None = None
        self.coeff_grid: np.ndarray | None = None
        self.spatial_shape: tuple[int, ...] = ()
        self.interp_kind: Literal["lagrange", "linear", "chidenn_1d"] = "chidenn_1d"
        self.p_order: int = 2
        self.s_patch: int = 1
        self.a_dilation: float = 2.5
        self.fit_elapsed_s: float = 0.0

    def fit(
        self,
        param_grids: Sequence[np.ndarray],
        snapshots_grid: np.ndarray,
        *,
        max_spatial_modes: int = 16,
        energy_tol: float = 1e-5,
        interp_kind: Literal["lagrange", "linear", "chidenn_1d"] = "chidenn_1d",
        p_order: int = 2,
        s_patch: int = 1,
        a_dilation: float = 2.5,
    ) -> INNTDParametricSurrogate:
        """Fit surrogate on tensor-product snapshots of shape ``(n_1, ..., n_d, *spatial_shape)``."""
        t0 = time.perf_counter()
        if interp_kind not in ("lagrange", "linear", "chidenn_1d"):
            raise ValueError(f"Unsupported interp_kind={interp_kind!r}.")
        grids = [np.asarray(g, dtype=np.float64).ravel() for g in param_grids]
        if not grids:
            raise ValueError("param_grids must contain at least one parameter axis.")
        for ax, g in enumerate(grids):
            if g.size < 1 or (g.size > 1 and np.any(np.diff(g) <= 0.0)):
                raise ValueError(f"Parameter grid axis {ax} must be strictly increasing.")

        arr = np.asarray(snapshots_grid, dtype=np.float64)
        n_d = len(grids)
        expected_p = tuple(int(g.size) for g in grids)
        if arr.ndim < n_d + 1 or arr.shape[:n_d] != expected_p:
            raise ValueError(
                f"snapshots_grid shape {arr.shape} incompatible with param_grids sizes {expected_p}."
            )
        self.spatial_shape = tuple(arr.shape[n_d:])
        n_dof = int(np.prod(self.spatial_shape))
        flat_snaps = arr.reshape(-1, n_dof)

        pod = PODReducedOrderModel().fit(
            flat_snaps, max_modes=max_spatial_modes, energy_tol=energy_tol, center=False
        )
        assert pod.basis is not None
        coeffs = flat_snaps @ pod.basis.T  # (n_total, r)
        self.param_grids = grids
        self.pod = pod
        self.coeff_grid = coeffs.reshape(*expected_p, -1)
        self.interp_kind = interp_kind
        self.p_order = int(p_order)
        self.s_patch = int(s_patch)
        self.a_dilation = float(a_dilation)
        self.fit_elapsed_s = float(time.perf_counter() - t0)
        return self

    def _axis_weights(self, x_eval: float, knots: np.ndarray) -> np.ndarray:
        if self.interp_kind == "lagrange":
            return _lagrange_1d_weights(x_eval, knots)
        if self.interp_kind == "linear":
            return _linear_1d_weights(x_eval, knots)
        return eval_chidenn_1d_weights(
            x_eval,
            knots,
            p_order=self.p_order,
            s_patch=self.s_patch,
            a_dilation=self.a_dilation,
        )

    def _eval_coeffs(self, mu: Sequence[float]) -> np.ndarray:
        if self.pod is None or self.coeff_grid is None or self.pod.basis is None:
            raise RuntimeError("Call fit() before predict().")
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        if mu_arr.size != len(self.param_grids):
            raise ValueError(f"Expected {len(self.param_grids)} parameter values, got {mu_arr.size}.")
        cur = self.coeff_grid
        for ax, g in enumerate(self.param_grids):
            w = self._axis_weights(float(mu_arr[ax]), g)
            cur = np.tensordot(w, cur, axes=([0], [0]))
        return np.asarray(cur, dtype=np.float64)

    def predict(self, mu: Sequence[float]) -> np.ndarray:
        """Evaluate interpolated spatial field at parameter vector ``mu``."""
        assert self.pod is not None and self.pod.basis is not None
        coeffs = self._eval_coeffs(mu)
        out = coeffs @ self.pod.basis
        return out.reshape(self.spatial_shape)

    def predict_scalar_projection(self, mu: Sequence[float], projected_functional: np.ndarray) -> float:
        """Evaluate a scalar linear functional ``f^T u(mu)`` in ``O(r)`` without 3D reconstruction.

        Args:
            mu: Parameter vector.
            projected_functional: Pre-projected POD vector ``pod.basis @ f_vec`` of shape ``(r,)``.
        """
        coeffs = self._eval_coeffs(mu)
        pf = np.asarray(projected_functional, dtype=np.float64).ravel()
        if pf.size != coeffs.size:
            raise ValueError(f"projected_functional length ({pf.size}) must equal POD rank ({coeffs.size}).")
        return float(coeffs @ pf)

    def predict_with_residual_gate(
        self,
        mu: Sequence[float],
        matvec_fn: Callable[[np.ndarray], np.ndarray],
        f_vec: np.ndarray,
        fixed_mask: np.ndarray | None = None,
        *,
        tol: float = 0.01,
        corrector_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Predict field, evaluate physical residual ``r_rel``, and optionally run a corrector."""
        t0 = time.perf_counter()
        u_hat = self.predict(mu)
        t_pred = float(time.perf_counter() - t0)
        rel_res = compute_relative_residual(u_hat, matvec_fn, f_vec, fixed_mask=fixed_mask)
        gate_passed = rel_res <= float(tol)
        corrected = False
        u_out = u_hat
        t_corr = 0.0
        rel_res_after = rel_res
        if not gate_passed and corrector_fn is not None:
            tc = time.perf_counter()
            u_corr = np.asarray(corrector_fn(u_hat), dtype=np.float64)
            t_corr = float(time.perf_counter() - tc)
            u_out = u_corr.reshape(self.spatial_shape)
            rel_res_after = compute_relative_residual(u_out, matvec_fn, f_vec, fixed_mask=fixed_mask)
            corrected = True
        return {
            "u_pred": u_hat,
            "u_out": u_out,
            "rel_residual": rel_res,
            "rel_residual_after": rel_res_after,
            "gate_passed": gate_passed,
            "corrected": corrected,
            "predict_elapsed_s": t_pred,
            "corrector_elapsed_s": t_corr,
        }

    def predict_grad_mu(self, mu: Sequence[float], eps: float = 1e-5) -> np.ndarray:
        """Compute central-difference parameter sensitivities ``(n_params, *spatial_shape)``."""
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        grads = np.empty((mu_arr.size, *self.spatial_shape), dtype=np.float64)
        for p in range(mu_arr.size):
            mp = mu_arr.copy()
            mm = mu_arr.copy()
            mp[p] += eps
            mm[p] -= eps
            grads[p] = (self.predict(mp) - self.predict(mm)) / (2.0 * eps)
        return grads

    def recommend_warm_start_rho(
        self,
        mu: Sequence[float],
        rho_min: float = 1e-3,
        rho_max: float = 1.0,
    ) -> np.ndarray:
        """Predict a clipped density warm-start seed ``rho_0`` (never bypasses physics optimization)."""
        return np.clip(self.predict(mu), float(rho_min), float(rho_max))
