"""Zero-dependency FP64 Optimality Criteria (OC) updater with scale-invariant bisection bracketing."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def oc_update_step(
    rho: np.ndarray,
    dc: np.ndarray,
    vol_frac: float,
    non_design_mask: np.ndarray | None = None,
    move: float = 0.15,
    rho_min: float = 1e-3,
    max_bisect: int = 100,
    void_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Standard SIMP Optimality Criteria bisection step enforcing mean(rho) <= vol_frac.
    Dynamically brackets the Lagrange multiplier so large mm-N-MPa sensitivities (|dc| >> 1e9) never saturate.
    """
    if not (0.0 < vol_frac < 1.0):
        raise ValueError(f"vol_frac must lie in (0, 1), got {vol_frac}.")
    if move <= 0.0:
        raise ValueError(f"move limit must be positive, got {move}.")
    if not (0.0 < rho_min < 1.0):
        raise ValueError(f"rho_min must lie in (0, 1), got {rho_min}.")

    rho_cur = np.asarray(rho, dtype=np.float64)
    dc_arr = np.asarray(dc, dtype=np.float64)
    if rho_cur.shape != dc_arr.shape:
        raise ValueError(f"Shape mismatch: rho {rho_cur.shape} vs dc {dc_arr.shape}.")

    dc_neg = np.minimum(dc_arr, -1e-12)
    max_neg = float(np.max(-dc_neg))
    l1 = 1e-12 * max(1.0, max_neg * 1e-12)
    l2 = max(1e9, max_neg * 1e4)

    lower = np.maximum(rho_min, rho_cur - move)
    upper = np.minimum(1.0, rho_cur + move)
    rho_new = rho_cur.copy()

    nonvoid_mask = None if void_mask is None else ~np.asarray(void_mask, dtype=bool)
    for _ in range(max_bisect):
        if (l2 - l1) / max(l1 + l2, 1e-30) <= 1e-6:
            break
        lmid = 0.5 * (l1 + l2)
        B_e = np.sqrt(np.maximum(-dc_neg / max(lmid, 1e-30), 1e-16))
        rho_new = np.clip(rho_cur * B_e, lower, upper)
        if non_design_mask is not None:
            rho_new[non_design_mask] = 1.0
        if void_mask is not None:
            rho_new[void_mask] = rho_min
        cur_vf = float(np.mean(rho_new)) if nonvoid_mask is None else float(np.mean(rho_new[nonvoid_mask]))
        if cur_vf > vol_frac:
            l1 = lmid
        else:
            l2 = lmid
    return rho_new


def oc_update_projected_step(
    rho: np.ndarray,
    dc: np.ndarray,
    dv: np.ndarray,
    vol_frac: float,
    project_fn: Callable[[np.ndarray], np.ndarray],
    non_design_mask: np.ndarray | None = None,
    void_mask: np.ndarray | None = None,
    move: float = 0.18,
    rho_min: float = 1e-3,
    damping: float = 0.5,
    n_bisect: int = 35,
) -> np.ndarray:
    """Optimality Criteria update enforcing volume constraint on the *projected* physical field.

    Follows Wang, Lazarov & Sigmund (SMO 2011, Eq. 11) so Heaviside-projected density fields
    never lose mass through unprojected design-variable bisection. Uses log-space geometric
    bisection so arbitrary mm-N-MPa sensitivity scales converge reliably in ``n_bisect`` steps.

    Args:
        rho: Current design density field (any shape).
        dc: Objective sensitivity ``dC / drho`` (same shape as ``rho``).
        dv: Volume sensitivity ``dV_phys / drho`` (same shape as ``rho``).
        vol_frac: Target physical volume fraction over non-void elements.
        project_fn: Forward mapping ``cand_rho -> rho_phys`` including filter/symmetry/projection.
        non_design_mask: Optional boolean mask pinned to ``1.0``.
        void_mask: Optional boolean mask pinned to ``rho_min`` and excluded from volume average.
        move: Maximum per-iteration density change.
        rho_min: Lower density bound preventing stiffness singularity.
        damping: OC damping exponent (default ``0.5``).
        n_bisect: Number of geometric bisection iterations (default ``35``).

    Returns:
        Updated design density array matching ``rho.shape`` in FP64.
    """
    if not (0.0 < vol_frac < 1.0):
        raise ValueError(f"vol_frac must lie in (0, 1), got {vol_frac}.")
    if move <= 0.0:
        raise ValueError(f"move limit must be positive, got {move}.")
    if not (0.0 < rho_min < 1.0):
        raise ValueError(f"rho_min must lie in (0, 1), got {rho_min}.")

    rho_arr = np.asarray(rho, dtype=np.float64)
    dc_arr = np.asarray(dc, dtype=np.float64)
    dv_arr = np.asarray(dv, dtype=np.float64)
    if rho_arr.shape != dc_arr.shape or rho_arr.shape != dv_arr.shape:
        raise ValueError(
            f"Shape mismatch: rho {rho_arr.shape}, dc {dc_arr.shape}, dv {dv_arr.shape}."
        )

    nd_mask = np.zeros(rho_arr.shape, dtype=bool) if non_design_mask is None else np.asarray(non_design_mask, dtype=bool)
    vd_mask = np.zeros(rho_arr.shape, dtype=bool) if void_mask is None else np.asarray(void_mask, dtype=bool)
    design_mask = (~nd_mask) & (~vd_mask)
    nonvoid_mask = ~vd_mask
    if not np.any(design_mask):
        return rho_arr.copy()

    sens = np.maximum(-dc_arr, 1e-30)
    dv_safe = np.maximum(dv_arr, 1e-12)
    ratio = sens / dv_safe

    lower = np.maximum(rho_min, rho_arr - move)
    upper = np.minimum(1.0, rho_arr + move)

    def _candidate(lmid: float) -> np.ndarray:
        cand = np.clip(rho_arr * ((ratio / max(lmid, 1e-300)) ** damping), lower, upper)
        cand[nd_mask] = 1.0
        cand[vd_mask] = rho_min
        return cand

    def _proj_vol(cand: np.ndarray) -> float:
        rp = project_fn(cand)
        return float(np.mean(rp[nonvoid_mask]))

    r_des = ratio[design_mask]
    pos_r = r_des[r_des > 1e-29]
    if pos_r.size > 0:
        scale = max(float(np.median(pos_r)), 1e-30)
        lo = min(float(np.min(pos_r)) * 1e-2, 1e-9 * scale)
        hi = max(float(np.max(pos_r)) * 1e2, 1e9 * scale)
    else:
        lo = 1e-39
        hi = 1e-21

    for _ in range(20):
        if _proj_vol(_candidate(lo)) >= vol_frac:
            break
        lo *= 0.1
    for _ in range(20):
        if _proj_vol(_candidate(hi)) <= vol_frac:
            break
        hi *= 10.0

    rho_new = _candidate(float(np.sqrt(lo * hi)))
    for _ in range(n_bisect):
        lmid = float(np.sqrt(lo * hi))
        rho_new = _candidate(lmid)
        if _proj_vol(rho_new) > vol_frac:
            lo = lmid
        else:
            hi = lmid
        if hi / max(lo, 1e-300) <= 1.0 + 1e-6:
            break
    return rho_new
