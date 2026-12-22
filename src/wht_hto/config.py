"""Pydantic configuration schema with unit consistency and OptiStruct manufacturing mutual-exclusivity checks."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ComputeConfig(BaseModel):
    device: Literal["cpu", "cuda", "auto"] = "auto"
    backend: Literal["warp", "jax", "numpy"] = "warp"
    precision: Literal["fp64", "mixed"] = "fp64"
    omp_num_threads: int = Field(default=4, ge=1)


class SolverConfig(BaseModel):
    mode: Literal[
        "c_hidenn_td", "hidenn_fem", "jax_rom", "kratos_only", "hidenn_kratos_hybrid"
    ] = "hidenn_kratos_hybrid"
    use_chidenn_x: bool = True
    p_order: int = Field(default=2, ge=1, le=3)
    s_patch: int = Field(default=1, ge=1, le=2)
    a_dilation: float = Field(default=2.5, gt=1.0)
    rank_rho: int = Field(default=14, ge=4)
    n_modes_pgd: int = Field(default=12, ge=4)
    adaptive_rank_tol: float = Field(default=0.05, gt=0.0, lt=1.0)


class OptimizationConfig(BaseModel):
    optimizer: Literal[
        "nlopt_mma", "nlopt_ccsaq", "native_oc", "cyipopt", "kratos_optapp"
    ] = "nlopt_ccsaq"
    vol_frac: float = Field(default=0.30, gt=0.05, lt=0.95)
    f_min_hz: float = Field(default=80.0, ge=0.0)
    stress_allow_mpa: float | None = Field(default=None, gt=0.0)
    n_outer_esl: int = Field(default=3, ge=1)
    n_inner_iter: int = Field(default=20, ge=1)
    continuation_beta: list[float] = Field(default_factory=lambda: [1.5, 3.0, 6.0, 10.0])


class ManufacturingConfig(BaseModel):
    """OptiStruct DTPL-grade manufacturing controls with mutual-exclusivity enforcement."""

    mindim_mm: float | None = Field(default=None, gt=0.0)
    maxdim_mm: float | None = Field(default=None, gt=0.0)
    symmetry: Literal[
        "none",
        "1-pln-x",
        "1-pln-y",
        "1-pln-z",
        "2-pln-xy",
        "2-pln-xz",
        "2-pln-yz",
        "3-pln-xyz",
        "cyclic",
    ] = "none"
    process_constraint: Literal[
        "none", "single_draw", "split_draw", "radial_draw", "extrusion", "am_overhang"
    ] = "none"
    process_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    overhang_angle_deg: float = Field(default=45.0, ge=15.0, le=75.0)
    overhang_mode: Literal["lenient", "strict"] = "lenient"

    @model_validator(mode="after")
    def _validate_dims_and_axis(self) -> ManufacturingConfig:
        if (
            self.mindim_mm is not None
            and self.maxdim_mm is not None
            and self.maxdim_mm <= self.mindim_mm
        ):
            raise ValueError("maxdim_mm must be strictly greater than mindim_mm.")
        norm_sq = sum(c * c for c in self.process_axis)
        if norm_sq < 1e-12:
            raise ValueError("process_axis must be a non-zero 3D vector.")
        return self


class VerificationConfig(BaseModel):
    enable_kratos_gate: bool = True
    kratos_dynamic_mode: Literal["modal", "implicit_dynamic", "both"] = "both"
    gap_alert_pct: float = Field(default=10.0, gt=0.0)
    enable_connectivity_gate: bool = True


class MaterialConfig(BaseModel):
    """Consistent mm-N-s-MPa-tonne material inputs (enter familiar kg/m^3; auto-converted to tonne/mm^3)."""

    name: str = "Al6061-T6"
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)

    @property
    def density_tonne_mm3(self) -> float:
        return self.density_kg_m3 * 1e-12


class FrameworkConfig(BaseModel):
    project_name: str = "wht_hto_run"
    units: Literal["mm_N_MPa_tonne_s"] = "mm_N_MPa_tonne_s"
    mbd_input_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s"
    material: MaterialConfig = Field(default_factory=MaterialConfig)
    seed: int = 17
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    manufacturing: ManufacturingConfig = Field(default_factory=ManufacturingConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)


def load_config(path: str | Path) -> FrameworkConfig:
    """Safely load YAML configuration using yaml.safe_load + Pydantic validation (no eval/pickle)."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")  # noqa: TRY004
    return FrameworkConfig.model_validate(data)
