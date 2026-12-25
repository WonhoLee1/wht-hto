"""Tests for ParametricTOSurrogate and Stage T load/support TO transfer."""
from __future__ import annotations

import numpy as np

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    MaterialConfig,
    ParametricTOSurrogate,
    compute_topology_iou,
)


def _cantilever_prob(angle_deg: float, *, mag: float = 1000.0) -> DesignProblem:
    rad = np.radians(float(angle_deg))
    prob = DesignProblem.from_box(
        nx=8, ny=2, nz=4, Lx=120.0, Ly=30.0, Lz=60.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    prob.set_manufacturing(symmetry="1-pln-y")
    prob.add_loadcase(ForceLoadCase(name="Tip", force_N=(mag * float(np.sin(rad)), 0.0, -mag * float(np.cos(rad)))))
    return prob


def test_parametric_to_surrogate_1d_zero_shot_and_warm_reopt() -> None:
    angles = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    vf = 0.45
    snaps = np.stack(
        [_cantilever_prob(a).solve(vol_frac=vf, n_iter=4, optimizer="oc", solver_mode="fem_3d").rho_3d for a in angles],
        axis=0,
    )
    p0 = _cantilever_prob(0.0)
    surr = ParametricTOSurrogate().fit(
        [angles],
        snaps,
        void_mask=p0.void_mask,
        non_design_mask=p0.non_design_mask,
        interp_kind="chidenn_1d",
    )
    rho_zs, dt_zs = surr.predict_zero_shot([15.0], vol_frac=vf)
    assert rho_zs.shape == (8, 2, 4)
    assert dt_zs < 0.2
    assert abs(float(np.mean(rho_zs[~p0.void_mask])) - vf) < 1e-3

    p_q = _cantilever_prob(15.0)
    res_w, rho_seed, _ = surr.solve_warm_reopt(
        p_q, [15.0], vol_frac=vf, n_iter_warm=3, optimizer="oc", solver_mode="hidenn_pcg",
        use_rb_recycle=True, use_itd_bc=True,
    )
    assert np.allclose(rho_seed, rho_zs)
    assert np.isfinite(res_w.compliance_history[-1])
    assert abs(res_w.actual_vol_frac - vf) < 0.05


def test_pure_compliance_load_magnitude_invariance() -> None:
    r_lo = _cantilever_prob(20.0, mag=500.0).solve(vol_frac=0.45, n_iter=8, optimizer="oc", solver_mode="fem_3d")
    r_hi = _cantilever_prob(20.0, mag=2000.0).solve(vol_frac=0.45, n_iter=8, optimizer="oc", solver_mode="fem_3d")
    iou = float(compute_topology_iou(r_lo.rho_3d, r_hi.rho_3d, threshold=0.45))
    assert iou >= 0.999


def test_parametric_to_surrogate_2d_fit_and_predict() -> None:
    g1 = np.array([-1.0, 1.0], dtype=np.float64)
    g2 = np.array([0.0, 1.0], dtype=np.float64)
    snaps = np.full((2, 2, 4, 2, 2), 0.4, dtype=np.float64)
    snaps[0, 0, :, :, 0] = 0.8
    snaps[1, 1, :, :, -1] = 0.8
    surr = ParametricTOSurrogate().fit([g1, g2], snaps, interp_kind="chidenn_1d")
    rho_zs, _ = surr.predict_zero_shot([0.0, 0.5], vol_frac=0.50)
    assert rho_zs.shape == (4, 2, 2)
    assert abs(float(np.mean(rho_zs)) - 0.50) < 1e-3
