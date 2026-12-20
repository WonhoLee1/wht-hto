"""Automatic HiDeNN-TD vs Kratos/FEM discrepancy checker triggering 1-step polish when gap > threshold."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SurrogateGapReport:
    disp_gap_pct: float
    freq_gap_pct: float
    requires_kratos_polish: bool


def evaluate_surrogate_gap(
    max_u_td: float,
    max_u_fem: float,
    f1_td: float,
    f1_fem: float,
    gap_alert_pct: float = 10.0,
) -> SurrogateGapReport:
    u_gap = 100.0 * abs(max_u_td - max_u_fem) / max(abs(max_u_fem), 1e-12)
    f_gap = 100.0 * abs(f1_td - f1_fem) / max(abs(f1_fem), 1e-12)
    return SurrogateGapReport(
        disp_gap_pct=u_gap,
        freq_gap_pct=f_gap,
        requires_kratos_polish=(u_gap > gap_alert_pct or f_gap > gap_alert_pct),
    )
