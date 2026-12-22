"""First-class Multi-LoadCase domain objects (6-DoF Force/Moment, SPCD Enforced Motion, Dynamic MBD/ESL)."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv


@dataclass(frozen=True)
class ForceLoadCase:
    """Static 6-DoF Force/Moment load case distributed via RBE equilibrium."""

    name: str = "LC-1"
    force_N: tuple[float, float, float] = (0.0, 0.0, -1000.0)
    moment_Nmm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0
    load_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError(f"LoadCase weight must be positive, got {self.weight}.")
        if len(self.force_N) != 3 or len(self.moment_Nmm) != 3:
            raise ValueError("force_N and moment_Nmm must be 3-element tuples.")

    @property
    def scaled_force(self) -> np.ndarray:
        return np.asarray(self.force_N, dtype=np.float64) * self.load_scale

    @property
    def scaled_moment(self) -> np.ndarray:
        return np.asarray(self.moment_Nmm, dtype=np.float64) * self.load_scale


@dataclass(frozen=True)
class EnforcedMotionLoadCase:
    """Static 6-DoF Enforced Displacement / Rotation (SPCD) Dirichlet boundary condition load case."""

    name: str = "SPCD-1"
    disp_mm: tuple[float, float, float] = (0.0, 0.0, -1.0)
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0
    load_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError(f"LoadCase weight must be positive, got {self.weight}.")
        if len(self.disp_mm) != 3 or len(self.rot_deg) != 3:
            raise ValueError("disp_mm and rot_deg must be 3-element tuples.")

    @property
    def scaled_disp(self) -> np.ndarray:
        return np.asarray(self.disp_mm, dtype=np.float64) * self.load_scale

    @property
    def scaled_rot_deg(self) -> np.ndarray:
        return np.asarray(self.rot_deg, dtype=np.float64) * self.load_scale


@dataclass(frozen=True)
class DynamicMBDLoadCase:
    """Time-domain MBD dynamic load case expanded automatically into ESL equivalent static load cases."""

    name: str
    timeseries: MBDTimeSeries
    weight: float = 1.0
    load_scale: float = 1.0
    max_esl_cases: int = 5
    damping_zeta: float = 0.03
    include_inertia: bool = True
    axis_scales: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError(f"LoadCase weight must be positive, got {self.weight}.")
        if self.max_esl_cases < 1:
            raise ValueError(f"max_esl_cases must be >= 1, got {self.max_esl_cases}.")
        if len(self.axis_scales) != 6:
            raise ValueError(f"axis_scales must have 6 elements (Fx, Fy, Fz, Mx, My, Mz), got {len(self.axis_scales)}.")
        if not np.all(np.isfinite(np.asarray(self.axis_scales, dtype=np.float64))):
            raise ValueError("axis_scales entries must all be finite numbers.")

    @property
    def scaled_force_B(self) -> np.ndarray:
        """Return body-frame forces (N) multiplied by axis_scales[:3] and load_scale."""
        s = np.asarray(self.axis_scales[:3], dtype=np.float64) * float(self.load_scale)
        return np.asarray(self.timeseries.force_B, dtype=np.float64) * s[None, :]

    @property
    def scaled_moment_B(self) -> np.ndarray:
        """Return body-frame moments (N*mm) multiplied by axis_scales[3:6] and load_scale."""
        s = np.asarray(self.axis_scales[3:6], dtype=np.float64) * float(self.load_scale)
        return np.asarray(self.timeseries.moment_B, dtype=np.float64) * s[None, :]

    def axis_scaled_timeseries(self) -> MBDTimeSeries:
        """Return an MBDTimeSeries with only per-axis scale factors applied (without load_scale)."""
        if all(float(v) == 1.0 for v in self.axis_scales):
            return self.timeseries
        sf = np.asarray(self.axis_scales[:3], dtype=np.float64)
        sm = np.asarray(self.axis_scales[3:6], dtype=np.float64)
        return MBDTimeSeries(
            t=self.timeseries.t,
            force_B=np.asarray(self.timeseries.force_B, dtype=np.float64) * sf[None, :],
            moment_B=np.asarray(self.timeseries.moment_B, dtype=np.float64) * sm[None, :],
            a_G_B=self.timeseries.a_G_B,
            omega_B=self.timeseries.omega_B,
            alpha_B=self.timeseries.alpha_B,
            gravity_B=self.timeseries.gravity_B,
            frame=self.timeseries.frame,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        name: str | None = None,
        frame: Literal["body", "world"] = "body",
        R_wb: np.ndarray | None = None,
        input_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s",
        weight: float = 1.0,
        load_scale: float = 1.0,
        max_esl_cases: int = 5,
        damping_zeta: float = 0.03,
        include_inertia: bool = True,
        axis_scales: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    ) -> DynamicMBDLoadCase:
        p = Path(path)
        ts = load_mbd_csv(p, frame=frame, R_wb=R_wb, input_units=input_units)
        return cls(
            name=name or p.stem,
            timeseries=ts,
            weight=weight,
            load_scale=load_scale,
            max_esl_cases=max_esl_cases,
            damping_zeta=damping_zeta,
            include_inertia=include_inertia,
            axis_scales=tuple(float(v) for v in axis_scales),  # type: ignore[arg-type]
        )

    @classmethod
    def from_table(
        cls,
        rows: Sequence[dict[str, float]],
        name: str = "CustomDynamic",
        weight: float = 1.0,
        load_scale: float = 1.0,
        max_esl_cases: int = 5,
        axis_scales: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    ) -> DynamicMBDLoadCase:
        if len(rows) < 2:
            raise ValueError("Dynamic table must contain at least 2 timesteps.")
        t = np.array([float(r.get("t", i * 0.01)) for i, r in enumerate(rows)], dtype=np.float64)
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("Time column `t` must be strictly increasing.")
        F = np.array([[float(r.get("Fx", 0.0)), float(r.get("Fy", 0.0)), float(r.get("Fz", 0.0))] for r in rows], dtype=np.float64)
        M = np.array([[float(r.get("Mx", 0.0)), float(r.get("My", 0.0)), float(r.get("Mz", 0.0))] for r in rows], dtype=np.float64)
        zeros = np.zeros_like(F)
        g = np.zeros_like(F); g[:, 2] = -9810.0
        ts = MBDTimeSeries(t=t, force_B=F, moment_B=M, a_G_B=zeros, omega_B=zeros, alpha_B=zeros, gravity_B=g, frame="body")
        return cls(
            name=name,
            timeseries=ts,
            weight=weight,
            load_scale=load_scale,
            max_esl_cases=max_esl_cases,
            include_inertia=False,
            axis_scales=tuple(float(v) for v in axis_scales),  # type: ignore[arg-type]
        )


AnyLoadCase = ForceLoadCase | EnforcedMotionLoadCase | DynamicMBDLoadCase


@dataclass
class LoadCaseSet:
    """Composable multi-loadcase registry supporting mixed Static Force, SPCD, and Dynamic MBD/ESL cases."""

    cases: list[AnyLoadCase] = field(default_factory=list)

    def add(self, case: AnyLoadCase) -> LoadCaseSet:
        self.cases.append(case)
        return self

    def remove(self, name: str) -> bool:
        before = len(self.cases)
        self.cases = [c for c in self.cases if c.name != name]
        return len(self.cases) < before

    def clear(self) -> None:
        self.cases.clear()

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[AnyLoadCase]:
        return iter(self.cases)
