"""JAX FP64 backend helper for AD sensitivities, 1D-TD, and INN-TD interop."""
from __future__ import annotations

import numpy as np

try:
    import jax  # type: ignore

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp  # type: ignore

    HAS_JAX = True
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    jax = None
    jnp = None
    HAS_JAX = False


def to_jax_f64(arr: np.ndarray):
    if not HAS_JAX:
        return np.asarray(arr, dtype=np.float64)
    return jnp.asarray(arr, dtype=jnp.float64)
