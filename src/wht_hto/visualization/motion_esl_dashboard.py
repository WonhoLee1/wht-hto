"""Motion, 6-DoF load, dynamic energy, ESL extraction point, and deformed shape dashboard builder."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_esl_energy_summary(t: np.ndarray, U_dyn: np.ndarray, esl_indices: list[int], out_png: str | Path) -> Path:
    t_arr = np.asarray(t, dtype=np.float64)
    u_arr = np.asarray(U_dyn, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=140)
    try:
        ax.plot(t_arr * 1000.0, u_arr, color="#0F766E", lw=1.8, label="Dynamic Strain Energy U_dyn(t)")
        for idx in esl_indices:
            ax.axvline(t_arr[idx] * 1000.0, color="#DC2626", ls="--", lw=1.2)
        ax.scatter(t_arr[esl_indices] * 1000.0, u_arr[esl_indices], color="#DC2626", zorder=5, label="Extracted ESL Peaks")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Modal Strain Energy")
        ax.set_title("Dynamic Energy & Extracted ESL Timesteps")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend()
        out = Path(out_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)
