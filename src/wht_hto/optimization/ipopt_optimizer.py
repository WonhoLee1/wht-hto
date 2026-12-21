"""Optional CyIPOPT (COIN-OR IPOPT) optimizer with SciPy SLSQP fallback in strict FP64."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from scipy.optimize import minimize

try:
    import cyipopt  # type: ignore

    HAS_IPOPT = True
except (ImportError, OSError):  # pragma: no cover
    cyipopt = None
    HAS_IPOPT = False


class IPOPTOptimizer:
    """Multi-constraint NLP optimizer matching `NLoptMMAOptimizer` interface.

    Uses ``cyipopt`` L-BFGS interior-point solver when installed (and selected), or
    falls back cleanly to SciPy ``SLSQP`` with exact analytical Jacobians and
    feasible-incumbent tracking in FP64.
    """

    def __init__(
        self,
        n_vars: int,
        max_iter: int = 100,
        tol: float = 1e-6,
        acceptable_tol: float = 1e-4,
        mu_strategy: str = "adaptive",
        backend: Literal["auto", "cyipopt", "scipy_slsqp"] = "auto",
    ) -> None:
        if n_vars < 1:
            raise ValueError(f"n_vars must be >= 1, got {n_vars}.")
        if backend not in ("auto", "cyipopt", "scipy_slsqp"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cyipopt', or 'scipy_slsqp'.")
        self.n_vars = int(n_vars)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.acceptable_tol = float(acceptable_tol)
        self.mu_strategy = str(mu_strategy)
        self.backend = backend
        self.last_opt_val: float | None = None
        self.last_eval_count: int = 0
        self.last_backend_used: str = ""
        self.last_status: int | str | None = None

    def optimize(
        self,
        x0: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        obj_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        ineq_constraints: list[Callable[[np.ndarray], tuple[float, np.ndarray]]],
    ) -> np.ndarray:
        """Minimize objective subject to inequality constraints ``c_j(x) <= 0`` in FP64."""
        x0_f64 = np.asarray(x0, dtype=np.float64).copy()
        lb_f64 = np.asarray(lb, dtype=np.float64)
        ub_f64 = np.asarray(ub, dtype=np.float64)
        if not (x0_f64.size == lb_f64.size == ub_f64.size == self.n_vars):
            raise ValueError(f"x0, lb, ub must all have size {self.n_vars}.")

        if self.backend == "cyipopt" and not HAS_IPOPT:
            raise RuntimeError("cyipopt is not installed. Install cyipopt or pass backend='auto'/'scipy_slsqp'.")

        if HAS_IPOPT and self.backend in ("auto", "cyipopt"):
            return self._solve_cyipopt(x0_f64, lb_f64, ub_f64, obj_and_grad, ineq_constraints)
        return self._solve_scipy_slsqp(x0_f64, lb_f64, ub_f64, obj_and_grad, ineq_constraints)

    def _solve_cyipopt(
        self,
        x0: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        obj_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        ineq_constraints: list[Callable[[np.ndarray], tuple[float, np.ndarray]]],
    ) -> np.ndarray:
        n_c = len(ineq_constraints)
        eval_count = 0

        class _NLPWrapper:
            def objective(self, x: np.ndarray) -> float:
                nonlocal eval_count
                eval_count += 1
                f_val, _ = obj_and_grad(np.asarray(x, dtype=np.float64))
                return float(f_val)

            def gradient(self, x: np.ndarray) -> np.ndarray:
                _, g_val = obj_and_grad(np.asarray(x, dtype=np.float64))
                return np.asarray(g_val, dtype=np.float64)

            def constraints(self, x: np.ndarray) -> np.ndarray:
                xv = np.asarray(x, dtype=np.float64)
                return np.array([float(fn(xv)[0]) for fn in ineq_constraints], dtype=np.float64)

            def jacobian(self, x: np.ndarray) -> np.ndarray:
                xv = np.asarray(x, dtype=np.float64)
                rows = [np.asarray(fn(xv)[1], dtype=np.float64) for fn in ineq_constraints]
                return np.concatenate(rows) if rows else np.zeros(0, dtype=np.float64)

        cl = np.full(n_c, -1.0e19, dtype=np.float64)
        cu = np.zeros(n_c, dtype=np.float64)
        nlp = cyipopt.Problem(
            n=self.n_vars,
            m=n_c,
            problem_obj=_NLPWrapper(),
            lb=lb,
            ub=ub,
            cl=cl,
            cu=cu,
        )
        nlp.add_option("hessian_approximation", "limited-memory")
        nlp.add_option("mu_strategy", self.mu_strategy)
        nlp.add_option("tol", self.tol)
        nlp.add_option("acceptable_tol", self.acceptable_tol)
        nlp.add_option("max_iter", self.max_iter)
        nlp.add_option("print_level", 0)
        x_opt, info = nlp.solve(x0)
        x_out = np.clip(np.asarray(x_opt, dtype=np.float64), lb, ub)
        self.last_opt_val = float(info.get("obj_val", obj_and_grad(x_out)[0]))
        self.last_eval_count = eval_count
        self.last_backend_used = "cyipopt"
        self.last_status = info.get("status", 0)
        return x_out

    def _solve_scipy_slsqp(
        self,
        x0: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        obj_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        ineq_constraints: list[Callable[[np.ndarray], tuple[float, np.ndarray]]],
    ) -> np.ndarray:
        n_c = len(ineq_constraints)
        eval_count = 0
        feas_tol = max(self.tol, 1e-5)
        best_feas_f = float("inf")
        best_feas_x = x0.copy()
        found_feas = False
        best_viol = float("inf")
        best_viol_x = x0.copy()
        f_cache: dict[bytes, float] = {}
        c_cache: dict[bytes, list[float]] = {}

        def _update_incumbent(xv: np.ndarray, key: bytes) -> None:
            nonlocal best_feas_f, best_feas_x, found_feas, best_viol, best_viol_x
            if key not in f_cache:
                return
            fv = f_cache[key]
            if not math.isfinite(fv):
                return
            if n_c == 0:
                if fv < best_feas_f:
                    best_feas_f = fv
                    best_feas_x = xv.copy()
                    found_feas = True
                return
            cvs = c_cache.get(key)
            if cvs is None or len(cvs) != n_c or not all(math.isfinite(v) for v in cvs):
                return
            max_v = max(0.0, max(cvs))
            if max_v <= feas_tol:
                if (not found_feas) or (fv < best_feas_f):
                    best_feas_f = fv
                    best_feas_x = xv.copy()
                    found_feas = True
            elif (not found_feas) and (max_v < best_viol):
                best_viol = max_v
                best_viol_x = xv.copy()

        def _obj_wrap(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal eval_count
            eval_count += 1
            xv = np.asarray(x, dtype=np.float64)
            fv, gv = obj_and_grad(xv)
            key = xv.tobytes()
            f_cache[key] = float(fv)
            _update_incumbent(xv, key)
            return float(fv), np.asarray(gv, dtype=np.float64)

        constraints = []
        for idx_c, c_fn in enumerate(ineq_constraints):
            def _make_fun(fn: Callable[[np.ndarray], tuple[float, np.ndarray]], j: int) -> Callable[[np.ndarray], float]:
                def _fun(x: np.ndarray) -> float:
                    xv = np.asarray(x, dtype=np.float64)
                    cv, _ = fn(xv)
                    key = xv.tobytes()
                    lst = c_cache.setdefault(key, [float("nan")] * n_c)
                    lst[j] = float(cv)
                    _update_incumbent(xv, key)
                    # Convert c_j(x) <= 0 into SciPy inequality -c_j(x) >= 0
                    return -float(cv)
                return _fun

            def _make_jac(fn: Callable[[np.ndarray], tuple[float, np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
                def _jac(x: np.ndarray) -> np.ndarray:
                    _, g_c = fn(np.asarray(x, dtype=np.float64))
                    return -np.asarray(g_c, dtype=np.float64)
                return _jac

            constraints.append({"type": "ineq", "fun": _make_fun(c_fn, idx_c), "jac": _make_jac(c_fn)})

        bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))
        res = minimize(
            _obj_wrap,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": self.max_iter, "ftol": self.tol, "disp": False},
        )
        x_res = np.clip(np.asarray(res.x, dtype=np.float64), lb, ub)
        k_res = x_res.tobytes()
        if k_res not in f_cache:
            _obj_wrap(x_res)
        for j, c_fn in enumerate(ineq_constraints):
            lst = c_cache.setdefault(k_res, [float("nan")] * n_c)
            if not math.isfinite(lst[j]):
                lst[j] = float(c_fn(x_res)[0])
        _update_incumbent(x_res, k_res)

        x_out = best_feas_x if found_feas else (best_viol_x if best_viol < float("inf") else x_res)
        self.last_opt_val = best_feas_f if found_feas else float(res.fun)
        self.last_eval_count = eval_count
        self.last_backend_used = "scipy_slsqp"
        self.last_status = int(res.status)
        return x_out
