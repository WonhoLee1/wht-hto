"""Basis topology bank for Level 2 Warm-Start seed interpolation (never used as 0-iter final output)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from wht_hto.mbd.base_adapter import MBDTimeSeries


def extract_motion_feature_vector(ts: MBDTimeSeries) -> np.ndarray:
    """Extract a deterministic 10-element FP64 motion physics signature from an MBD time series.

    Components (in internal ``mm-N-s`` convention, scaled for balanced distance norms):
        ``[max|Fx|, max|Fy|, max|Fz|, max|Mx|/1e3, max|My|/1e3, max|Mz|/1e3,
           max|a_G|/9810.0, rms|F|, rms|M|/1e3, duration_s]``

    Args:
        ts: Body-frame MBD time series in internal ``mm-N-s`` units.

    Returns:
        1D ``np.float64`` feature vector of shape ``(10,)``.
    """
    f_b = np.asarray(ts.force_B, dtype=np.float64)
    m_b = np.asarray(ts.moment_B, dtype=np.float64)
    a_b = np.asarray(ts.a_G_B, dtype=np.float64)
    t_arr = np.asarray(ts.t, dtype=np.float64)
    if f_b.size == 0 or m_b.size == 0 or t_arr.size == 0:
        raise ValueError("MBDTimeSeries arrays must be non-empty.")

    f_max = np.max(np.abs(f_b), axis=0)
    m_max_nm = np.max(np.abs(m_b), axis=0) / 1000.0
    a_max_g = float(np.max(np.linalg.norm(a_b, axis=1)) / 9810.0)
    f_rms = float(np.sqrt(np.mean(np.sum(f_b**2, axis=1))))
    m_rms_nm = float(np.sqrt(np.mean(np.sum(m_b**2, axis=1))) / 1000.0)
    duration_s = float(t_arr[-1] - t_arr[0])

    return np.array(
        [
            f_max[0],
            f_max[1],
            f_max[2],
            m_max_nm[0],
            m_max_nm[1],
            m_max_nm[2],
            a_max_g,
            f_rms,
            m_rms_nm,
            duration_s,
        ],
        dtype=np.float64,
    )


class WarmStartBank:
    """Inverse-distance softmax basis topology interpolator for warm-start density seeds."""

    def __init__(
        self,
        features: np.ndarray,
        topologies: np.ndarray,
        feature_scales: np.ndarray | None = None,
    ) -> None:
        """Initialize a warm-start bank from basis features and 3D density topologies.

        Args:
            features: Basis feature matrix of shape ``(n_basis, n_feat)``.
            topologies: Basis density arrays of shape ``(n_basis, nx, ny, nz)``.
            feature_scales: Optional positive per-feature normalization scales of shape ``(n_feat,)``.
        """
        self.features = np.asarray(features, dtype=np.float64)
        self.topologies = np.asarray(topologies, dtype=np.float64)
        if feature_scales is None:
            self.feature_scales = np.ones(self.features.shape[1], dtype=np.float64)
        else:
            scales = np.asarray(feature_scales, dtype=np.float64)
            self.feature_scales = np.maximum(scales, 1e-12)

    @classmethod
    def from_solved_cases(cls, cases: Sequence[tuple[MBDTimeSeries, np.ndarray]]) -> WarmStartBank:
        """Build a normalized warm-start bank directly from solved ``(timeseries, rho_3d)`` pairs.

        Args:
            cases: Non-empty sequence of ``(MBDTimeSeries, rho_3d)`` tuples sharing the same grid shape.

        Returns:
            Initialized ``WarmStartBank`` with per-feature max-abs normalization.
        """
        if not cases:
            raise ValueError("cases must contain at least one solved (timeseries, rho_3d) pair.")
        raw_feats = np.stack([extract_motion_feature_vector(ts) for ts, _ in cases], axis=0)
        scales = np.maximum(np.max(np.abs(raw_feats), axis=0), 1e-12)
        norm_feats = raw_feats / scales[None, :]
        topos = np.stack([np.asarray(rho, dtype=np.float64) for _, rho in cases], axis=0)
        return cls(features=norm_feats, topologies=topos, feature_scales=scales)

    def predict_seed(self, query_feat: np.ndarray, temperature: float = 0.25) -> np.ndarray:
        """Inverse-distance softmax interpolation returning a warm-start density seed ``rho_0``.

        Args:
            query_feat: Query feature vector in the same space as ``self.features``.
            temperature: Softmax kernel bandwidth controlling interpolation sharpness.

        Returns:
            Interpolated density array of shape ``(nx, ny, nz)`` in FP64.
        """
        d = np.linalg.norm(self.features - np.asarray(query_feat, dtype=np.float64)[None, :], axis=1)
        w = np.exp(-(d - np.min(d)) / max(temperature, 1e-6))
        w /= np.sum(w)
        return np.tensordot(w, self.topologies, axes=(0, 0))

    def predict_seed_for_timeseries(self, ts: MBDTimeSeries, temperature: float = 0.25) -> np.ndarray:
        """Extract normalized motion features from ``ts`` and return a clipped warm-start seed.

        Args:
            ts: Unseen query MBD time series in internal ``mm-N-s`` units.
            temperature: Softmax kernel bandwidth passed to ``predict_seed()``.

        Returns:
            Clipped initial density seed ``rho_0`` in ``[1e-3, 1.0]`` of shape ``(nx, ny, nz)``.
        """
        q_norm = extract_motion_feature_vector(ts) / self.feature_scales
        return np.clip(self.predict_seed(q_norm, temperature=temperature), 1e-3, 1.0)
