from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wht_hto.backends import resolve_compute_context
from wht_hto.backends.warp_backend import HAS_WARP, ensure_warp_initialized, eval_simp_modulus_warp
from wht_hto.config import ComputeConfig, ManufacturingConfig, load_config


def test_load_all_yaml_configs() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    for p in sorted(cfg_dir.glob("*.yaml")):
        cfg = load_config(p)
        assert cfg.project_name
        assert cfg.units in ("mm_N_MPa_tonne_s", "m_N_Pa_kg_s")


def test_manufacturing_dim_validation() -> None:
    try:
        ManufacturingConfig(mindim_mm=30.0, maxdim_mm=20.0)
        raise AssertionError("Should have rejected maxdim_mm <= mindim_mm")
    except ValueError:
        pass


def test_device_fallback_and_simp_fp64() -> None:
    ctx = resolve_compute_context(ComputeConfig(device="cpu", backend="numpy"))
    assert ctx.active_device == "cpu"
    rho = np.array([-1e-16, 0.0, 0.2, 0.5, 1.0], dtype=np.float64)
    E = eval_simp_modulus_warp(rho, e0=70000.0, e_min=70.0, penal=3.0, device="cpu")
    assert E.dtype == np.float64
    assert np.all(np.isfinite(E))
    assert np.isclose(E[0], 70.0) and np.isclose(E[1], 70.0)
    assert np.isclose(E[-1], 70000.0)
    if HAS_WARP:
        # Out-of-range CUDA device index must fall back cleanly to "cpu" (or "cuda:0" on GPU hosts).
        resolved = ensure_warp_initialized("cuda:99")
        assert resolved in ("cpu", "cuda:0")


@pytest.mark.cuda
def test_eval_simp_modulus_warp_cuda_parity() -> None:
    """Verify FP64 CUDA parity (including negative-noise clamp) for eval_simp_modulus_warp."""
    if not HAS_WARP:
        pytest.skip("warp-lang not installed")
    import warp as wp  # type: ignore

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device not available")
    rho = np.array([-1e-16, 0.0, 0.2, 0.5, 1.0], dtype=np.float64)
    e_cpu = eval_simp_modulus_warp(rho, e0=70000.0, e_min=70.0, penal=3.0, device="cpu")
    e_gpu = eval_simp_modulus_warp(rho, e0=70000.0, e_min=70.0, penal=3.0, device="cuda:0")
    assert e_gpu.dtype == np.float64
    assert np.all(np.isfinite(e_gpu))
    assert np.allclose(e_gpu, e_cpu, rtol=1e-14, atol=1e-12)
