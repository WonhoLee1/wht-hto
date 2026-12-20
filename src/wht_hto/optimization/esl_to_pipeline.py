"""Outer ESL + Inner Topology Optimization + Kratos Hybrid Verification Orchestrator."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class OuterESLCycleRecord:
    """Diagnostics captured at each outer ESL re-extraction cycle."""

    outer_cycle: int
    global_iter_start: int
    n_inner_iters: int
    f1_hz: float
    daf: float
    esl_times_ms: list[float]
    esl_rel_change: float | None
    rho_rel_change: float | None
    final_compliance_Nmm: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize outer ESL cycle record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class PipelineResult:
    """Result container for combined ESL + TO + Kratos pipeline runs."""

    rho_phys: np.ndarray
    compliance_history: list[float]
    kratos_verified: bool = False
    connectivity_ok: bool = True
