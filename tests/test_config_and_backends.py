from __future__ import annotations

from pathlib import Path

import numpy as np

from wht_hto.backends import resolve_compute_context
from wht_hto.backends.warp_backend import eval_simp_modulus_warp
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
    rho = np.array([0.2, 0.5, 1.0], dtype=np.float64)
    E = eval_simp_modulus_warp(rho, e0=70000.0, e_min=70.0, penal=3.0, device="cpu")
    assert E.dtype == np.float64
    assert np.isclose(E[-1], 70000.0)
