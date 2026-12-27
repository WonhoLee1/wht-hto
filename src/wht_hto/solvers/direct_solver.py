"""Unified direct sparse solver wrapper: Intel MKL PyPARDISO (mtype=2/-2/11) with SciPy splu fallback.

Supports three matrix regimes in strict FP64:
- ``"spd"`` (``mtype=2``): Real symmetric positive definite (e.g., static elasticity ``K_ff``).
  Uses upper triangle ``triu`` (~1.5-2x faster and ~half memory vs general LU).
- ``"symmetric_indefinite"`` (``mtype=-2``): Real symmetric indefinite (e.g., shift-invert
  ``K - sigma * M``, high-frequency FRF ``K - omega^2 * M``, saddle-point ``u-p``).
  If the upper triangle has any zero-diagonal empty row (e.g. ``u-p`` saddle point), it
  automatically escalates to ``mtype=11`` without crashing.
- ``"nonsymmetric"`` (``mtype=11``): Real nonsymmetric (e.g., frictional contact, coupled
  multi-physics, nonsymmetric adjoint systems).

When ``pypardiso`` / Intel MKL is not installed (or if a symmetric PARDISO factorization fails),
falls back cleanly to ``mtype=11`` (when PARDISO is available) and finally ``scipy.sparse.linalg.splu``.

Windows init-time note:
    ``pypardiso.PyPardisoSolver.__init__`` can spend ~126 ms/call recursively globbing for
    ``mkl_rt`` DLLs when ``PYPARDISO_MKL_RT`` is unset. This module resolves and caches the
    DLL path once per process via :func:`_ensure_mkl_rt_env`.

Examples:
    >>> from wht_hto import factorize_sparse
    >>> with factorize_sparse(K_ff, matrix_type="spd") as fac:
    ...     u = fac.solve(f_ff)          # 1D RHS (n,)
    ...     U = fac.solve(F_ff_multi)    # 2D multi-RHS (n, k)
    ...     print(fac.backend, fac.mtype)  # 'pypardiso' 2 (or 'scipy_splu' None)
"""
from __future__ import annotations

import glob
import os
import site
import sys
import warnings
from ctypes.util import find_library
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, spmatrix, triu
from scipy.sparse.linalg import SuperLU, splu

MatrixType = Literal["spd", "symmetric_indefinite", "nonsymmetric"]

_MTYPE_MAP: dict[MatrixType, int] = {
    "spd": 2,
    "symmetric_indefinite": -2,
    "nonsymmetric": 11,
}

_PARDISO_AVAILABLE_CACHE: bool | None = None
_MKL_RT_PATH_CACHE: str | None = None
_MKL_RT_SEARCHED: bool = False


def _ensure_mkl_rt_env() -> str | None:
    """Resolve and cache Intel MKL runtime DLL path once per process to avoid slow globbing."""
    global _MKL_RT_PATH_CACHE, _MKL_RT_SEARCHED
    env_val = os.environ.get("PYPARDISO_MKL_RT")
    if env_val:
        _MKL_RT_PATH_CACHE = env_val
        _MKL_RT_SEARCHED = True
        return env_val
    if _MKL_RT_SEARCHED:
        return _MKL_RT_PATH_CACHE
    _MKL_RT_SEARCHED = True

    found = find_library("mkl_rt") or find_library("mkl_rt.1")
    if found is None:
        globs = glob.glob(
            f"{sys.prefix}/[Ll]ib*/**/*mkl_rt*", recursive=True
        ) or glob.glob(
            f"{site.USER_BASE}/[Ll]ib*/**/*mkl_rt*", recursive=True
        )
        # Prefer shared library candidates (.dll/.so/.dylib) and shortest paths first.
        dll_globs = [
            p for p in globs if any(ext in os.path.basename(p).lower() for ext in (".dll", ".so", ".dylib"))
        ]
        candidates = dll_globs if dll_globs else globs
        if candidates:
            found = min(candidates, key=len)
    if found is not None:
        _MKL_RT_PATH_CACHE = found
        os.environ.setdefault("PYPARDISO_MKL_RT", found)
    return found


def _pardiso_exception_types() -> tuple[type[BaseException], ...]:
    """Return exception tuple including ``PyPardisoError`` (which derives from ``Exception``)."""
    base: list[type[BaseException]] = [ImportError, OSError, RuntimeError, ValueError, TypeError]
    try:
        from pypardiso.pardiso_wrapper import PyPardisoError  # type: ignore

        if isinstance(PyPardisoError, type) and issubclass(PyPardisoError, BaseException):
            base.append(PyPardisoError)
    except (ImportError, AttributeError):
        pass
    return tuple(base)


def is_pardiso_available() -> bool:
    """Safely probe whether ``pypardiso`` and Intel MKL runtime DLLs are usable."""
    global _PARDISO_AVAILABLE_CACHE
    if _PARDISO_AVAILABLE_CACHE is not None:
        return _PARDISO_AVAILABLE_CACHE
    exc_types = _pardiso_exception_types()
    try:
        _ensure_mkl_rt_env()
        import pypardiso  # type: ignore

        probe = pypardiso.PyPardisoSolver(mtype=2)
        a_probe = csr_matrix(np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float64))
        probe.factorize(triu(a_probe, format="csr"))
        x_probe = probe.solve(triu(a_probe, format="csr"), np.array([2.0, 4.0], dtype=np.float64))
        try:
            probe.free_memory(everything=True)
        except TypeError:
            probe.free_memory()
        _PARDISO_AVAILABLE_CACHE = bool(
            np.all(np.isfinite(x_probe)) and np.allclose(x_probe, [1.0, 2.0], atol=1e-12)
        )
    except exc_types:
        _PARDISO_AVAILABLE_CACHE = False
    return _PARDISO_AVAILABLE_CACHE


def _canonical_csr_f64(mat: spmatrix) -> csr_matrix:
    """Convert any SciPy sparse matrix to canonical FP64 CSR format required by PyPARDISO."""
    csr = mat.tocsr().astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


class DirectSparseFactor:
    """Reusable sparse factorization handle with unified ``.solve(rhs)`` API (1D & 2D FP64 RHS).

    Supports deterministic cleanup via context manager::

        with factorize_sparse(K_ff, matrix_type="spd") as fac:
            u = fac.solve(f_ff)

    Attributes:
        backend: ``"pypardiso"`` or ``"scipy_splu"``.
        matrix_type: Requested matrix regime (``"spd"``, ``"symmetric_indefinite"``, ``"nonsymmetric"``).
        mtype: Actual MKL PARDISO ``mtype`` used (``2``, ``-2``, ``11``), or ``None`` for ``scipy_splu``.
        n: Matrix dimension.
    """

    def __init__(
        self,
        *,
        backend: Literal["pypardiso", "scipy_splu"],
        matrix_type: MatrixType,
        mtype: int | None,
        n: int,
        pardiso_solver: Any | None = None,
        pardiso_mat: csr_matrix | None = None,
        scipy_lu: SuperLU | None = None,
    ) -> None:
        self.backend: Literal["pypardiso", "scipy_splu"] = backend
        self.matrix_type: MatrixType = matrix_type
        self.mtype: int | None = mtype
        self.n: int = int(n)
        self._pardiso_solver = pardiso_solver
        self._pardiso_mat = pardiso_mat
        self._scipy_lu = scipy_lu
        self._freed: bool = False

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``A X = rhs`` for 1D ``(n,)`` or 2D ``(n, k)`` FP64 right-hand side."""
        b = np.asarray(rhs, dtype=np.float64)
        if b.shape[0] != self.n:
            raise ValueError(f"RHS leading dimension {b.shape[0]} does not match matrix size {self.n}.")
        if b.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D RHS array, got shape {b.shape}.")

        if self.backend == "pypardiso":
            if self._freed or self._pardiso_solver is None or self._pardiso_mat is None:
                raise RuntimeError("DirectSparseFactor memory has already been freed.")
            b_f = np.asfortranarray(b, dtype=np.float64)
            out = self._pardiso_solver.solve(self._pardiso_mat, b_f)
            return np.asarray(out, dtype=np.float64).reshape(b.shape)

        if self._freed or self._scipy_lu is None:
            raise RuntimeError("DirectSparseFactor memory has already been freed.")
        if b.ndim == 1:
            return np.asarray(self._scipy_lu.solve(b), dtype=np.float64)
        # Solve multi-RHS column by column for strict compatibility across SciPy SuperLU versions.
        out_2d = np.empty_like(b, dtype=np.float64)
        for col in range(b.shape[1]):
            out_2d[:, col] = self._scipy_lu.solve(b[:, col])
        return out_2d

    def free_memory(self) -> None:
        """Release underlying native MKL PARDISO symbolic and numerical memory buffers safely."""
        if self._freed:
            return
        self._freed = True
        if self._pardiso_solver is not None:
            if not sys.is_finalizing():
                try:
                    self._pardiso_solver.free_memory(everything=True)
                except TypeError:
                    try:
                        self._pardiso_solver.free_memory()
                    except (*_pardiso_exception_types(), AttributeError):
                        pass
                except (*_pardiso_exception_types(), AttributeError):
                    pass
            self._pardiso_solver = None
        self._pardiso_mat = None
        self._scipy_lu = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.free_memory()

    def __del__(self) -> None:
        self.free_memory()


def _try_pardiso_factor(a_csr: csr_matrix, mtype: int) -> tuple[Any, csr_matrix]:
    """Factorize canonical CSR matrix using PyPARDISO with the requested ``mtype``."""
    _ensure_mkl_rt_env()
    import pypardiso  # type: ignore

    solver = pypardiso.PyPardisoSolver(mtype=int(mtype))
    mat_use = _canonical_csr_f64(triu(a_csr, format="csr")) if mtype in (2, -2) else a_csr
    if mtype == -2 and np.any(np.diff(mat_use.indptr) == 0):
        # Upper-triangle slice drops zero-diagonal saddle-point rows; pypardiso rejects empty rows.
        raise ValueError("Zero-diagonal row in upper triangle; escalate to mtype=11.")
    try:
        solver.factorize(mat_use)
    except Exception:
        if not sys.is_finalizing():
            try:
                solver.free_memory(everything=True)
            except TypeError:
                try:
                    solver.free_memory()
                except (*_pardiso_exception_types(), AttributeError):
                    pass
            except (*_pardiso_exception_types(), AttributeError):
                pass
        raise
    return solver, mat_use


def factorize_sparse(
    A: spmatrix,
    *,
    matrix_type: MatrixType = "spd",
    prefer_pardiso: bool = True,
) -> DirectSparseFactor:
    """Factorize sparse matrix ``A`` via Intel MKL PyPARDISO (when installed) or SciPy ``splu``.

    Choosing ``matrix_type``:
        - ``"spd"`` (``mtype=2``): Real symmetric positive definite (static elasticity ``K_ff``).
          Fastest and lowest memory (upper triangle ``triu`` only).
        - ``"symmetric_indefinite"`` (``mtype=-2``): Real symmetric indefinite (shift-invert
          ``K - sigma*M``, high-frequency FRF ``K - omega^2*M``, saddle-point ``u-p``).
        - ``"nonsymmetric"`` (``mtype=11``): Real nonsymmetric (frictional contact, coupled
          multi-physics, nonsymmetric adjoint systems).

    Fallback chain:
        Requested ``mtype`` → ``mtype=11`` (silent escalation on symmetric failure) →
        ``scipy.sparse.linalg.splu`` (with ``RuntimeWarning`` if PARDISO fails completely).

    Args:
        A: Square sparse matrix of shape ``(n, n)``.
        matrix_type: ``"spd"``, ``"symmetric_indefinite"``, or ``"nonsymmetric"``.
        prefer_pardiso: Attempt PyPARDISO before falling back to ``scipy.sparse.linalg.splu``.

    Returns:
        Reusable :class:`DirectSparseFactor` instance exposing ``.solve(rhs)`` (1D or 2D RHS)
        and context-manager cleanup (``with factorize_sparse(K) as fac:``).

    Examples:
        >>> from wht_hto import factorize_sparse
        >>> with factorize_sparse(K_ff, matrix_type="spd") as fac:
        ...     u = fac.solve(f_ff)
        >>> with factorize_sparse(K_ff - (omega**2) * M_ff, matrix_type="symmetric_indefinite") as fac:
        ...     u_frf = fac.solve(f_exc)
    """
    if matrix_type not in _MTYPE_MAP:
        raise ValueError(
            f"Unsupported matrix_type={matrix_type!r}; expected one of {tuple(_MTYPE_MAP)}."
        )
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected square 2D sparse matrix, got shape {A.shape}.")
    n = int(A.shape[0])

    if prefer_pardiso and is_pardiso_available():
        a_csr = _canonical_csr_f64(A)
        req_mtype = _MTYPE_MAP[matrix_type]
        attempts: list[int] = [req_mtype] if req_mtype == 11 else [req_mtype, 11]
        exc_types = _pardiso_exception_types()
        for mt in attempts:
            try:
                solver_try, mat_use = _try_pardiso_factor(a_csr, mt)
                return DirectSparseFactor(
                    backend="pypardiso",
                    matrix_type=matrix_type,
                    mtype=mt,
                    n=n,
                    pardiso_solver=solver_try,
                    pardiso_mat=mat_use,
                )
            except exc_types as exc:
                if mt == attempts[-1]:
                    warnings.warn(
                        f"PyPARDISO (mtype={mt}) factorization failed ({type(exc).__name__}: {exc}); "
                        "falling back to SciPy SuperLU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

    a_csc = csc_matrix(A, dtype=np.float64)
    lu = splu(a_csc)
    return DirectSparseFactor(
        backend="scipy_splu",
        matrix_type=matrix_type,
        mtype=None,
        n=n,
        scipy_lu=lu,
    )
