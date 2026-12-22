"""Tests for the standalone ESLM outer-loop module.

Numerical tests are pure NumPy with an analytic reference. The per-element Properties test uses real
Kratos objects (no mocks) and is marked `kratos`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from wht_hto.optimization.eslm_outer_loop import (
    ESLMConfig,
    simp_modified_moduli,
    solve_modal_transient_scipy,
)


def test_modal_newmark_matches_undamped_sdof_step_response() -> None:
    """Undamped SDOF (M=1, K=w^2) under unit step force: u(t) = (1/K)(1 - cos w t).

    Peak displacement is 2/K at t = (2n+1) pi / w.
    """
    omega = 2.0 * math.pi * 10.0
    k = omega**2
    cfg = ESLMConfig(t_end=0.2, dt=1e-4, modal_damping_ratio=0.0, num_esl_loadcases=1)
    phi = np.array([[1.0]])
    omegas = np.array([omega])

    def step(_t: float, n_dofs: int) -> np.ndarray:
        return np.ones(n_dofs)

    times, peak_idx, peak_disp = solve_modal_transient_scipy(omegas, phi, step, cfg)

    assert len(peak_idx) == 1
    assert peak_disp[0, 0] == pytest.approx(2.0 / k, rel=1e-3)
    # Peak must fall at an odd half-period: t mod T == T/2.
    period = 2.0 * math.pi / omega
    t_peak = times[peak_idx[0]]
    assert (t_peak % period) == pytest.approx(period / 2.0, abs=2 * cfg.dt)


def test_modal_damped_response_decays_below_undamped_peak() -> None:
    omega = 2.0 * math.pi * 10.0
    k = omega**2
    cfg_undamped = ESLMConfig(t_end=0.3, dt=1e-4, modal_damping_ratio=0.0, num_esl_loadcases=1)
    cfg_damped = ESLMConfig(t_end=0.3, dt=1e-4, modal_damping_ratio=0.05, num_esl_loadcases=1)
    phi = np.array([[1.0]])
    omegas = np.array([omega])

    def step(_t: float, n_dofs: int) -> np.ndarray:
        return np.ones(n_dofs)

    _, _, peak_u = solve_modal_transient_scipy(omegas, phi, step, cfg_undamped)
    _, _, peak_d = solve_modal_transient_scipy(omegas, phi, step, cfg_damped)
    assert peak_u[0, 0] == pytest.approx(2.0 / k, rel=1e-3)
    # Damped response is below the undamped envelope and still positive for a step.
    assert 0.0 < peak_d[0, 0] < peak_u[0, 0]


def test_simp_moduli_continuous_at_cutoff_and_monotone() -> None:
    cfg = ESLMConfig()
    c = cfg.localized_mode_cutoff

    # Mass is continuous at the cutoff from both sides.
    _, rho_hi = simp_modified_moduli(c, cfg)
    _, rho_lo = simp_modified_moduli(c - 1e-9, cfg)
    assert rho_hi == pytest.approx(c * cfg.rho0, rel=1e-12)
    assert rho_lo == pytest.approx(rho_hi, rel=1e-6)

    # Stiffness and mass are monotone non-decreasing in density.
    rhos = np.linspace(cfg.rho_min, 1.0, 200)
    e_vals = np.array([simp_modified_moduli(r, cfg)[0] for r in rhos])
    m_vals = np.array([simp_modified_moduli(r, cfg)[1] for r in rhos])
    assert np.all(np.diff(e_vals) >= -1e-6)
    assert np.all(np.diff(m_vals) >= -1e-6)

    # Full density recovers the reference modulus.
    e_full, _ = simp_modified_moduli(1.0, cfg)
    assert e_full == pytest.approx(cfg.e0, rel=1e-12)


@pytest.mark.kratos
def test_eslm_element_properties_are_independent_per_element() -> None:
    KM = pytest.importorskip("KratosMultiphysics")
    SMA = pytest.importorskip("KratosMultiphysics.StructuralMechanicsApplication")
    from wht_hto.optimization.eslm_outer_loop import assign_eslm_element_properties

    cfg = ESLMConfig()
    model = KM.Model()
    mp = model.CreateModelPart("Structure")
    mp.ProcessInfo.SetValue(KM.DOMAIN_SIZE, 3)
    for var in (KM.DISPLACEMENT, KM.REACTION, KM.VELOCITY, KM.ACCELERATION):
        mp.AddNodalSolutionStepVariable(var)
    var_utils = KM.VariableUtils()
    for dof, react in ((KM.DISPLACEMENT_X, KM.REACTION_X), (KM.DISPLACEMENT_Y, KM.REACTION_Y), (KM.DISPLACEMENT_Z, KM.REACTION_Z)):
        var_utils.AddDof(dof, react, mp)

    # Two unit hex cubes side by side along x (Kratos Hex8 node ordering).
    local = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    # Element 1 -> nodes 1..8 at x in [0,1]; element 2 -> nodes 9..16 at x in [1,2].
    for i, (x, y, z) in enumerate(local):
        mp.CreateNewNode(i + 1, float(x), float(y), float(z))
        mp.CreateNewNode(i + 9, float(x + 1), float(y), float(z))

    base = mp.CreateNewProperties(1)
    base.SetValue(KM.YOUNG_MODULUS, cfg.e0)
    base.SetValue(KM.POISSON_RATIO, cfg.poisson_ratio)
    base.SetValue(KM.DENSITY, cfg.rho0)
    base.SetValue(KM.CONSTITUTIVE_LAW, SMA.LinearElastic3DLaw())
    mp.CreateNewElement("SmallDisplacementElement3D8N", 1, list(range(1, 9)), base)
    mp.CreateNewElement("SmallDisplacementElement3D8N", 2, list(range(9, 17)), base)

    assign_eslm_element_properties(mp, {1: 0.2, 2: 1.0}, cfg)

    e1 = mp.GetElement(1).Properties.GetValue(KM.YOUNG_MODULUS)
    e2 = mp.GetElement(2).Properties.GetValue(KM.YOUNG_MODULUS)
    e_expected_1, _ = simp_modified_moduli(0.2, cfg)
    e_expected_2, _ = simp_modified_moduli(1.0, cfg)
    assert e1 == pytest.approx(e_expected_1, rel=1e-12)
    assert e2 == pytest.approx(e_expected_2, rel=1e-12)
    assert e1 != pytest.approx(e2)
    assert mp.GetElement(1).Properties.Id != mp.GetElement(2).Properties.Id
