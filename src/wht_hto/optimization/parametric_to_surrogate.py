"""Parametric 3D topology optimization surrogate (Zero-Shot INN-TD + Warm-Start RB-TO re-optimization)."""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from wht_hto.optimization.regularization import RegularizationConfig, heaviside_project_with_deriv
from wht_hto.solvers.rom_inn_surrogate import INNTDParametricSurrogate

if TYPE_CHECKING:
    from wht_hto.api import DesignProblem, OptimizationResult


class ParametricTOSurrogate:
    """1D/2D parametric topology surrogate wrapping ``INNTDParametricSurrogate``.

    Learns a low-dimensional spatial POD + local 1D C-HiDeNN interpolation over converged
    3D density topologies ``rho*(mu)`` indexed by external load/support parameters ``mu``.
    Provides both:
      1. ``predict_zero_shot()``: volume-preserving instant density prediction (0 physics iters;
         intended for fast inspection / warm-starting, never standalone final certification).
      2. ``solve_warm_reopt()``: warm-started physics TO (e.g. ``hidenn_pcg`` Deflated RB-TO
         + ``+ITD``) starting from the zero-shot seed to recover FEM-identical topology & stiffness.
    """

    def __init__(self) -> None:
        self._inn: INNTDParametricSurrogate | None = None
        self.void_mask: np.ndarray | None = None
        self.non_design_mask: np.ndarray | None = None
        self.param_grids: list[np.ndarray] = []
        self.param_bounds: list[tuple[float, float]] = []
        self.n_snapshots: int = 0
        self.offline_fit_s: float = 0.0
        self.spatial_shape: tuple[int, int, int] = (0, 0, 0)

    def fit(
        self,
        param_grids: Sequence[np.ndarray],
        density_snapshots: np.ndarray,
        *,
        void_mask: np.ndarray | None = None,
        non_design_mask: np.ndarray | None = None,
        max_spatial_modes: int | None = None,
        energy_tol: float = 1e-6,
        interp_kind: Literal["chidenn_1d", "linear", "lagrange"] = "chidenn_1d",
        p_order: int = 2,
        s_patch: int = 1,
        a_dilation: float = 2.5,
    ) -> ParametricTOSurrogate:
        """Fit a tensor-grid parametric density surrogate from solved TO snapshots.

        Args:
            param_grids: Sequence of strictly increasing 1D parameter knot arrays (1D or 2D grid).
            density_snapshots: Array of shape ``(*grid_sizes, nx, ny, nz)`` in FP64.
            void_mask: Optional boolean void mask of shape ``(nx, ny, nz)``.
            non_design_mask: Optional boolean frozen solid mask of shape ``(nx, ny, nz)``.
            max_spatial_modes: Optional POD truncation rank cap.
            energy_tol: POD energy truncation tolerance passed to ``INNTDParametricSurrogate``.
            interp_kind: 1D interpolation basis (``"chidenn_1d"``, ``"linear"``, or ``"lagrange"``).
            p_order: Polynomial order for ``chidenn_1d``.
            s_patch: Patch half-width for ``chidenn_1d``.
            a_dilation: Window dilation parameter for ``chidenn_1d``.

        Returns:
            ``self`` for method chaining.
        """
        t0 = time.perf_counter()
        grids = [np.asarray(g, dtype=np.float64).ravel() for g in param_grids]
        snaps = np.asarray(density_snapshots, dtype=np.float64)
        expected_p = tuple(int(g.size) for g in grids)
        if snaps.ndim != len(grids) + 3 or snaps.shape[: len(grids)] != expected_p:
            raise ValueError(
                f"density_snapshots shape {snaps.shape} incompatible with param_grids {expected_p} + (nx, ny, nz)."
            )
        nx, ny, nz = (int(snaps.shape[-3]), int(snaps.shape[-2]), int(snaps.shape[-1]))
        self.spatial_shape = (nx, ny, nz)
        self.void_mask = (
            np.zeros((nx, ny, nz), dtype=bool)
            if void_mask is None
            else np.asarray(void_mask, dtype=bool).reshape(nx, ny, nz).copy()
        )
        self.non_design_mask = (
            np.zeros((nx, ny, nz), dtype=bool)
            if non_design_mask is None
            else np.asarray(non_design_mask, dtype=bool).reshape(nx, ny, nz).copy()
        )

        # Avoid truncating small snapshot counts too aggressively when max_spatial_modes is omitted.
        n_total = int(np.prod(expected_p))
        eff_modes = n_total if max_spatial_modes is None else int(max_spatial_modes)
        inn = INNTDParametricSurrogate().fit(
            grids,
            snaps,
            max_spatial_modes=eff_modes,
            energy_tol=energy_tol,
            interp_kind=interp_kind,
            p_order=p_order,
            s_patch=s_patch,
            a_dilation=a_dilation,
        )
        self._inn = inn
        self.param_grids = grids
        self.param_bounds = [(float(g[0]), float(g[-1])) for g in grids]
        self.n_snapshots = n_total
        self.offline_fit_s = float(time.perf_counter() - t0)
        return self

    def predict_zero_shot(
        self,
        query_params: Sequence[float],
        *,
        vol_frac: float,
        rho_min: float = 1e-3,
        beta_sharpen: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Predict a volume-preserving 3D density field instantly (0 physics iterations).

        Args:
            query_params: External parameter vector ``mu`` matching ``param_grids`` dimensionality.
            vol_frac: Target volume fraction over non-void elements ``~void_mask``.
            rho_min: Minimum density floor for void/empty elements.
            beta_sharpen: Optional Heaviside sharpness ``beta`` applied before volume matching.

        Returns:
            Tuple ``(rho_zero_shot_3d, elapsed_s)`` in FP64 with exact target volume fraction
            (up to bisection tolerance / feasibility bounds).
        """
        if self._inn is None or self.void_mask is None or self.non_design_mask is None:
            raise RuntimeError("Call fit() before predict_zero_shot().")

        t0 = time.perf_counter()
        raw = np.asarray(self._inn.predict(query_params), dtype=np.float64).reshape(self.spatial_shape)
        raw = np.nan_to_num(raw, nan=rho_min, posinf=1.0, neginf=rho_min)
        raw = np.clip(raw, rho_min, 1.0)

        void_m = self.void_mask
        nd_m = self.non_design_mask
        des_m = (~void_m) & (~nd_m)
        nonvoid_m = ~void_m
        n_nonvoid = max(int(np.sum(nonvoid_m)), 1)

        if beta_sharpen is not None and beta_sharpen > 0.0:
            raw_base, _ = heaviside_project_with_deriv(raw, beta=float(beta_sharpen), eta=0.5)
            raw_base = np.clip(raw_base, rho_min, 1.0)
        else:
            raw_base = raw

        def _apply_shift(shift: float) -> np.ndarray:
            out = np.full(self.spatial_shape, rho_min, dtype=np.float64)
            if np.any(des_m):
                out[des_m] = np.clip(raw_base[des_m] + shift, rho_min, 1.0)
            out[nd_m] = 1.0
            out[void_m] = rho_min
            return out

        def _vf(arr: np.ndarray) -> float:
            return float(np.sum(arr[nonvoid_m]) / n_nonvoid)

        # Monotonic bisection on additive shift so design field preserves exact target vol_frac.
        lo, hi = -1.0, 1.0
        rho_lo = _apply_shift(lo)
        rho_hi = _apply_shift(hi)
        if _vf(rho_lo) >= vol_frac:
            rho_out = rho_lo
        elif _vf(rho_hi) <= vol_frac:
            rho_out = rho_hi
        else:
            for _ in range(42):
                mid = 0.5 * (lo + hi)
                if _vf(_apply_shift(mid)) > vol_frac:
                    hi = mid
                else:
                    lo = mid
            rho_out = _apply_shift(0.5 * (lo + hi))

        elapsed_s = float(time.perf_counter() - t0)
        return rho_out, elapsed_s

    def solve_warm_reopt(
        self,
        problem: DesignProblem,
        query_params: Sequence[float],
        *,
        vol_frac: float,
        n_iter_warm: int = 8,
        optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "oc",
        solver_mode: Literal["auto", "fem_3d", "hidenn_td", "hidenn_pcg"] = "hidenn_pcg",
        use_pc_rb: bool | None = None,
        use_rb_recycle: bool | None = None,
        use_itd_bc: bool = True,
        beta_init: float = 3.0,
        beta_max: float = 8.0,
        regularization: RegularizationConfig | None = None,
        **solve_kwargs: Any,
    ) -> tuple[OptimizationResult, np.ndarray, float]:
        """Warm-start a physics TO solve from the zero-shot prediction for fast, FEM-faithful transfer.

        Args:
            problem: Target ``DesignProblem`` configured with the new load/support condition.
            query_params: External parameter vector ``mu`` matching ``param_grids``.
            vol_frac: Target volume fraction over non-void elements.
            n_iter_warm: Number of physical TO correction iterations after warm-start.
            optimizer: Optimization engine (``"oc"``, ``"nlopt_ccsaq"``, ``"nlopt_mma"``).
            solver_mode: Linear solver mode (default ``"hidenn_pcg"`` for 0 B 3D K).
            use_pc_rb: Enable combined ``+PC+RB`` Predict-Correct + Deflated RB PCG (default ``True``).
            use_rb_recycle: Backward-compatible alias for ``use_pc_rb``.
            use_itd_bc: Enable ``+ITD`` SDF-blended Dirichlet BC enforcement.
            beta_init: Initial Heaviside sharpness for the warm-started refinement stage.
            beta_max: Final Heaviside sharpness.
            regularization: Optional base ``RegularizationConfig`` to override.
            **solve_kwargs: Additional keyword arguments forwarded to ``problem.solve()``.

        Returns:
            Tuple ``(result, rho_zero_shot_3d, zero_shot_elapsed_s)``.
        """
        if use_pc_rb is not None and use_rb_recycle is not None and bool(use_pc_rb) != bool(use_rb_recycle):
            raise ValueError("Conflicting values passed for use_pc_rb and legacy alias use_rb_recycle.")
        eff_pc_rb = True if (use_pc_rb is None and use_rb_recycle is None) else bool(
            use_pc_rb if use_pc_rb is not None else use_rb_recycle
        )
        rho_0, zs_elapsed_s = self.predict_zero_shot(
            query_params,
            vol_frac=vol_frac,
            beta_sharpen=None,
        )
        base_reg = regularization if regularization is not None else problem.regularization
        reg_warm = replace(
            base_reg,
            beta_init=float(beta_init),
            beta_max=float(beta_max),
            enable_beta_continuation=True,
        )
        res = problem.solve(
            vol_frac=vol_frac,
            n_iter=n_iter_warm,
            optimizer=optimizer,
            solver_mode=solver_mode,
            use_pc_rb=eff_pc_rb,
            use_itd_bc=use_itd_bc,
            warm_start_rho=rho_0,
            regularization=reg_warm,
            beta_max=beta_max,
            **solve_kwargs,
        )
        return res, rho_0, zs_elapsed_s
