"""NVIDIA Warp (warp-lang) Windows Native CPU/CUDA compute kernels & JAX interoperability."""
from __future__ import annotations

import numpy as np

try:
    import warp as wp  # type: ignore

    HAS_WARP = True
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    wp = None
    HAS_WARP = False


def ensure_warp_initialized(device: str = "cpu") -> str:
    """Initialize NVIDIA Warp and resolve ``device`` safely across CPU / single- / multi-GPU hosts."""
    if not HAS_WARP:
        raise RuntimeError("warp-lang is not installed. Run `uv sync` to install NVIDIA Warp.")
    wp.init()
    dev = str(device).strip().lower()
    if dev.startswith("cuda"):
        n_cuda = (
            int(wp.get_cuda_device_count())
            if hasattr(wp, "get_cuda_device_count")
            else (1 if wp.is_cuda_available() else 0)
        )
        if n_cuda <= 0:
            return "cpu"
        if dev == "cuda":
            return "cuda:0"
        idx_str = dev.split(":", 1)[1] if ":" in dev else ""
        if idx_str.isdigit():
            idx = int(idx_str)
            if 0 <= idx < n_cuda:
                return f"cuda:{idx}"
        return "cuda:0"
    return dev


if HAS_WARP:

    @wp.kernel
    def _simp_modulus_kernel(
        rho: wp.array(dtype=wp.float64),
        e_out: wp.array(dtype=wp.float64),
        e0: wp.float64,
        e_min: wp.float64,
        penal: wp.float64,
    ):
        tid = wp.tid()
        # Clamp tiny negative noise to avoid CUDA pow(negative, double) -> NaN.
        r = wp.max(rho[tid], wp.float64(0.0))
        e_out[tid] = e_min + (r ** penal) * (e0 - e_min)


def eval_simp_modulus_warp(
    rho: np.ndarray,
    e0: float,
    e_min: float,
    penal: float,
    device: str = "cpu",
) -> np.ndarray:
    """Evaluate SIMP Young's modulus field in FP64 on NVIDIA Warp CPU/CUDA (falls back to NumPy)."""
    rho_f64 = np.ascontiguousarray(rho, dtype=np.float64)
    if not HAS_WARP:
        r_safe = np.maximum(rho_f64, 0.0)
        return e_min + (r_safe**penal) * (e0 - e_min)

    dev = ensure_warp_initialized(device)
    flat = rho_f64.ravel()
    wp_rho = wp.array(flat, dtype=wp.float64, device=dev)
    wp_e = wp.zeros(flat.size, dtype=wp.float64, device=dev)
    wp.launch(
        _simp_modulus_kernel,
        dim=flat.size,
        inputs=[wp_rho, wp_e, float(e0), float(e_min), float(penal)],
        device=dev,
    )
    return wp_e.numpy().reshape(rho_f64.shape)
