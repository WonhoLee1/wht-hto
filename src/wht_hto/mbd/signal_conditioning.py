"""MBD time-series conditioning: zero-phase Butterworth anti-aliasing filter for MuJoCo contact chatter."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def lowpass_filter_timeseries(
    signal: np.ndarray,
    dt: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter preserving phase alignment for ESL peak extraction."""
    arr = np.asarray(signal, dtype=np.float64)
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if cutoff_hz <= 0.0:
        raise ValueError(f"cutoff_hz must be positive, got {cutoff_hz}")
    fs = 1.0 / dt
    nyq = 0.5 * fs
    if cutoff_hz >= 0.95 * nyq or arr.shape[0] <= 3 * (order + 1):
        return arr.copy()
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, arr, axis=0)
