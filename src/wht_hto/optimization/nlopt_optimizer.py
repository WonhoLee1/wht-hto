"""NLopt (LD_MMA / LD_CCSAQ) primary multi-constraint topology optimizer adapter."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

try:
    import nlopt  # type: ignore

    HAS_NLOPT = True
except ImportError:  # pragma: no cover
    nlopt = None
    HAS_NLOPT = False

_SUPPORTED_ALGOS = ("LD_CCSAQ", "LD_MMA")


class NLoptMMAOptimizer:
    """Wrapper for NLopt `LD_CCSAQ` (globally convergent CCSA) and `LD_MMA` in FP64."""

    def __init__(
        self,
        n_vars: int,
        algorithm: str = "LD_CCSAQ",
        maxeval: int = 50,
        xtol_rel: float = 1e-4,
        ftol_rel: float = 1e-6,
        constraint_tol: float = 1e-6,
    ) -> None:
        if n_vars < 1:
            raise ValueError(f"n_vars must be >= 1, got {n_vars}.")
        algo_up = algorithm.upper()
        if algo_up not in _SUPPORTED_ALGOS:
            raise ValueError(f"Unsupported NLopt algorithm {algorithm!r}; expected one of {_SUPPORTED_ALGOS}.")
        self.n_vars = n_vars
        self.algorithm = algo_up
        self.maxeval = maxeval
        self.xtol_rel = xtol_rel
        self.ftol_rel = ftol_rel
        self.constraint_tol = constraint_tol
        self.last_opt_val: float | None = None
        self.last_result_code: int | None = None
        self.last_eval_count: int = 0

    def optimize(
        self,
        x0: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        obj_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        ineq_constraints: list[Callable[[np.ndarray], tuple[float, np.ndarray]]],
    ) -> np.ndarray:
        """Minimize objective subject to inequality constraints `c_j(x) <= 0` in FP64."""
        if not HAS_NLOPT:
            raise RuntimeError("nlopt is not installed. Run `uv sync` to install NLopt on Windows/Linux.")
        x0_f64 = np.asarray(x0, dtype=np.float64)
        lb_f64 = np.asarray(lb, dtype=np.float64)
        ub_f64 = np.asarray(ub, dtype=np.float64)
        if not (x0_f64.size == lb_f64.size == ub_f64.size == self.n_vars):
            raise ValueError(f"x0, lb, ub must all have size {self.n_vars}.")

        algo_id = nlopt.LD_CCSAQ if self.algorithm == "LD_CCSAQ" else nlopt.LD_MMA
        opt = nlopt.opt(algo_id, self.n_vars)
        opt.set_lower_bounds(lb_f64)
        opt.set_upper_bounds(ub_f64)
        opt.set_maxeval(self.maxeval)
        opt.set_xtol_rel(self.xtol_rel)
        opt.set_ftol_rel(self.ftol_rel)

        eval_count = 0
        f_vals: dict[bytes, float] = {}
        c_vals: dict[bytes, list[float]] = {}
        best_feasible_obj = float("inf")
        best_feasible_x = x0_f64.copy()
        found_feasible = False
        best_viol = float("inf")
        best_viol_x = x0_f64.copy()
        n_c = len(ineq_constraints)
        feas_tol = max(self.constraint_tol, 1e-4)

        def _record_candidate(x_cur: np.ndarray, key: bytes) -> None:
            nonlocal best_feasible_obj, best_feasible_x, found_feasible, best_viol, best_viol_x
            if key not in f_vals:
                return
            f_val = f_vals[key]
            if not math.isfinite(f_val):
                return
            if n_c == 0:
                if f_val < best_feasible_obj:
                    best_feasible_obj = f_val
                    best_feasible_x = x_cur.copy()
                    found_feasible = True
                return
            vals = c_vals.get(key)
            if vals is None or not all(math.isfinite(v) for v in vals):
                return
            max_v = max(vals)
            if max_v <= feas_tol:
                if f_val < best_feasible_obj:
                    best_feasible_obj = f_val
                    best_feasible_x = x_cur.copy()
                    found_feasible = True
            elif max_v < best_viol:
                best_viol = max_v
                best_viol_x = x_cur.copy()

        def _obj(x: np.ndarray, grad: np.ndarray) -> float:
            nonlocal eval_count
            eval_count += 1
            x_copy = np.asarray(x, dtype=np.float64).copy()
            val, g = obj_and_grad(x_copy)
            if grad.size > 0:
                grad[:] = g
            key = x_copy.tobytes()
            f_vals[key] = float(val)
            _record_candidate(x_copy, key)
            return float(val)

        opt.set_min_objective(_obj)
        for idx_c, c_fn in enumerate(ineq_constraints):
            def _make_c(fn: Callable[[np.ndarray], tuple[float, np.ndarray]], ci: int):
                def _c(x: np.ndarray, grad: np.ndarray) -> float:
                    x_copy = np.asarray(x, dtype=np.float64).copy()
                    val, g = fn(x_copy)
                    if grad.size > 0:
                        grad[:] = g
                    key = x_copy.tobytes()
                    arr = c_vals.setdefault(key, [float("nan")] * n_c)
                    arr[ci] = float(val)
                    _record_candidate(x_copy, key)
                    return float(val)
                return _c
            opt.add_inequality_constraint(_make_c(c_fn, idx_c), self.constraint_tol)

        try:
            x_opt = np.asarray(opt.optimize(x0_f64), dtype=np.float64)
            opt_val = float(opt.last_optimum_value())
            self.last_result_code = int(opt.last_optimize_result())
            opt_key = x_opt.tobytes()
            opt_c_vals = c_vals.get(opt_key)
            opt_feasible = (
                n_c == 0
                or (
                    opt_c_vals is not None
                    and all(math.isfinite(v) for v in opt_c_vals)
                    and max(opt_c_vals) <= feas_tol
                )
            )
            if found_feasible and (not opt_feasible or opt_val > best_feasible_obj):
                x_opt = best_feasible_x
                opt_val = best_feasible_obj
            self.last_opt_val = opt_val
        except (nlopt.RoundoffLimited, nlopt.ForcedStop):
            x_opt = best_feasible_x if found_feasible else best_viol_x
            self.last_opt_val = float(best_feasible_obj) if found_feasible else None
            self.last_result_code = int(nlopt.ROUNDOFF_LIMITED)
        self.last_eval_count = int(eval_count)
        return x_opt
