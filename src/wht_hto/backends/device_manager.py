"""Cross-platform (Windows/Linux) CPU/GPU device detection and Warp/JAX backend routing."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

from wht_hto.config import ComputeConfig


@dataclass(frozen=True)
class ComputeContext:
    requested_device: str
    active_device: str       # "cpu" or "cuda:0"
    active_backend: str      # "warp", "jax", or "numpy"
    precision: str           # "fp64" or "mixed"
    warp_available: bool
    jax_available: bool


def _probe_warp_cuda() -> tuple[bool, bool]:
    try:
        import warp as wp  # type: ignore

        wp.init()
        return True, bool(wp.is_cuda_available())
    except (ImportError, OSError, RuntimeError):
        return False, False


def _probe_jax() -> bool:
    try:
        import jax  # type: ignore

        jax.config.update("jax_enable_x64", True)
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def resolve_compute_context(cfg: ComputeConfig) -> ComputeContext:
    """Resolve runtime device & backend safely with automatic Windows CUDA -> CPU fallback."""
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg.omp_num_threads))
    warp_ok, warp_cuda = _probe_warp_cuda()
    jax_ok = _probe_jax()

    if cfg.device == "cuda":
        if warp_ok and warp_cuda:
            active_device = "cuda:0"
        else:
            warnings.warn(
                "CUDA requested but NVIDIA Warp CUDA runtime is unavailable; falling back safely to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            active_device = "cpu"
    elif cfg.device == "auto":
        active_device = "cuda:0" if (warp_ok and warp_cuda) else "cpu"
    else:
        active_device = "cpu"

    if cfg.backend == "warp" and warp_ok:
        active_backend = "warp"
    elif cfg.backend == "jax" and jax_ok:
        active_backend = "jax"
    elif warp_ok and active_device.startswith("cuda"):
        active_backend = "warp"
    elif jax_ok and cfg.backend != "numpy":
        active_backend = "jax"
    else:
        active_backend = "numpy"

    return ComputeContext(
        requested_device=cfg.device,
        active_device=active_device,
        active_backend=active_backend,
        precision=cfg.precision,
        warp_available=warp_ok,
        jax_available=jax_ok,
    )
