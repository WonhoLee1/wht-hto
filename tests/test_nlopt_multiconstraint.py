"""Verification tests for NLopt (LD_CCSAQ / LD_MMA) multi-constraint optimization & adjoint gradients."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wht_hto import (
    DesignProblem,
    DynamicMBDLoadCase,
    ForceLoadCase,
    KratosVerificationReport,
    MaterialConfig,
    is_kratos_available,
)
from wht_hto.mbd.base_adapter import MBDTimeSeries


def test_check_gradients_simultaneous_compliance_vol_freq_stress() -> None:
    """Verify full chain-rule sensitivities (compliance, volume, Pedersen f1, P-norm stress) vs Central FD."""
    n_t = 30
    t = np.linspace(0.0, 0.03, n_t, dtype=np.float64)
    pulse = np.sin(np.pi * t / t[-1])
    ts = MBDTimeSeries(
        t=t,
        force_B=np.column_stack([np.zeros(n_t), np.zeros(n_t), -400.0 * pulse]),
        moment_B=np.zeros((n_t, 3), dtype=np.float64),
        a_G_B=np.column_stack([2e5 * pulse, -5e4 * pulse, -3e5 * pulse]),
        omega_B=np.column_stack([10.0 * pulse, -15.0 * pulse, 12.0 * pulse]),
        alpha_B=np.column_stack([300.0 * pulse, 500.0 * pulse, -200.0 * pulse]),
        gravity_B=np.tile(np.array([0.0, 0.0, -9810.0], dtype=np.float64), (n_t, 1)),
    )
    dyn_case = DynamicMBDLoadCase(name="MultiGradDyn", timeseries=ts, max_esl_cases=2, include_inertia=True)
    prob = DesignProblem.from_box(
        nx=6,
        ny=2,
        nz=2,
        Lx=240.0,
        Ly=60.0,
        Lz=60.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2_700.0),
    ).add_loadcase(dyn_case)

    chk = prob.check_gradients(
        vol_frac=0.45,
        beta=4.0,
        n_samples=5,
        eps=1e-5,
        check_constraints=True,
        min_freq_hz=120.0,
        max_stress_mpa=50.0,
        include_inertia_sensitivity=True,
    )
    assert chk["passed"], f"Multi-constraint gradient check failed: {chk}"
    assert chk["compliance_max_rel_err"] < 1e-5
    for cname in ("volume", "eigenfreq", "pnorm_stress"):
        c_res = chk["constraints"][cname]
        assert c_res["passed"] and c_res["max_rel_err"] < 1e-5, f"{cname} FD mismatch: {c_res}"


def test_nlopt_ccsaq_and_mma_volume_constrained_optimization() -> None:
    """Verify both NLopt LD_CCSAQ and LD_MMA decrease compliance and honor volume fraction."""
    for opt_name in ("nlopt_ccsaq", "nlopt_mma"):
        prob = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0).add_loadcase(
            ForceLoadCase(name="TipBend", force_N=(0.0, 0.0, -1000.0))
        )
        res = prob.solve(
            vol_frac=0.50,
            n_iter=25,
            optimizer=opt_name,  # type: ignore[arg-type]
            filter_radius_mm=30.0,
        )
        c_meta = res.metadata["constraints"]
        assert c_meta["optimizer"] == opt_name
        assert c_meta["nlopt_evals"] >= 2
        assert res.compliance_history[-1] < res.compliance_history[0]
        assert c_meta["vol_frac_actual_pre_clean"] <= 0.52


def test_nlopt_ccsaq_simultaneous_vol_freq_stress_constraints() -> None:
    """Verify simultaneous volume + Pedersen f1 lower bound + P-norm stress upper bound via LD_CCSAQ."""
    prob = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="TipBend", force_N=(0.0, 0.0, -1000.0))
    )
    res = prob.solve(
        vol_frac=0.55,
        n_iter=25,
        optimizer="nlopt_ccsaq",
        filter_radius_mm=30.0,
        min_freq_hz=200.0,
        max_stress_mpa=25.0,
    )
    c_meta = res.metadata["constraints"]
    assert c_meta["optimizer"] == "nlopt_ccsaq"
    assert c_meta["min_freq_hz"] == 200.0
    assert c_meta["max_stress_mpa"] == 25.0
    assert c_meta["sigma_pnorm_mpa"] is not None
    assert res.compliance_history[-1] < res.compliance_history[0]
    assert c_meta["vol_frac_actual_pre_clean"] <= 0.57
    assert res.f1_hz >= 195.0, f"f1={res.f1_hz:.2f} Hz < 195.0 Hz"
    assert c_meta["sigma_pnorm_mpa"] <= 26.0, f"sigma_pn={c_meta['sigma_pnorm_mpa']:.2f} MPa > 26.0 MPa"


@pytest.mark.kratos
def test_nlopt_ccsaq_multiconstraint_kratos_cross_verification() -> None:
    """Verify NLopt LD_CCSAQ multi-constraint dynamic design cross-checks cleanly in Kratos 10.4.4."""
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    profile = Path(__file__).resolve().parents[1] / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    dyn_case = DynamicMBDLoadCase.from_csv(profile, name="Jump", max_esl_cases=2)
    prob = (
        DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0)
        .set_manufacturing(symmetry="1-pln-y")
        .add_loadcase(dyn_case)
    )
    res = prob.solve(
        vol_frac=0.55,
        n_iter=20,
        optimizer="nlopt_ccsaq",
        filter_radius_mm=30.0,
        min_freq_hz=150.0,
        max_stress_mpa=40.0,
    )
    report = res.verify_with_kratos(dyn_case, n_modes=3, max_steps=15)
    assert isinstance(report, KratosVerificationReport)
    assert res.connectivity.hubs_connected is True
    assert report.modal.frequencies_hz[0] > 0.0
    assert report.transient is not None and report.transient.peak_vm_p99_mpa > 0.0


def test_nlopt_mma_normalize_loadcases_and_obj_scale() -> None:
    """Verify per-loadcase C_k/C_k(0) normalization and MMA objective scaling."""
    prob_raw = (
        DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0)
        .add_loadcase(ForceLoadCase(name="LC_Small", force_N=(0.0, 0.0, -50.0), weight=1.0))
        .add_loadcase(ForceLoadCase(name="LC_Large", force_N=(0.0, 0.0, -2500.0), weight=1.0))
    )
    res_norm = prob_raw.solve(
        vol_frac=0.50,
        n_iter=20,
        optimizer="nlopt_mma",
        aggregation="ks_minmax",
        filter_radius_mm=30.0,
        normalize_loadcases=True,
        mma_obj_scale=10.0,
    )
    assert res_norm.metadata["normalize_loadcases"] is True
    assert res_norm.metadata["constraints"]["mma_obj_scale"] == 10.0
    refs = res_norm.metadata["case_ref_compliances"]
    assert set(refs.keys()) == {"LC_Small", "LC_Large"}
    assert refs["LC_Large"] > 100.0 * refs["LC_Small"]
    # Physical case compliances remain reported in N*mm.
    assert res_norm.case_compliances["LC_Large"] > 100.0 * res_norm.case_compliances["LC_Small"]
    # Normalized KS objective starts near 1.0 and decreases monotonically toward the optimum.
    assert 0.8 <= res_norm.compliance_history[0] <= 1.2
    assert res_norm.compliance_history[-1] < res_norm.compliance_history[0]
    assert res_norm.metadata["constraints"]["vol_frac_actual_pre_clean"] <= 0.52

    res_ws = prob_raw.solve(
        vol_frac=0.50,
        n_iter=18,
        optimizer="nlopt_mma",
        aggregation="weighted_sum",
        filter_radius_mm=30.0,
        normalize_loadcases=True,
        mma_obj_scale=50.0,
    )
    assert res_ws.metadata["constraints"]["mma_obj_scale"] == 50.0
    assert res_ws.compliance_history[-1] < res_ws.compliance_history[0]

    with pytest.raises(ValueError, match="mma_obj_scale"):
        prob_raw.solve(vol_frac=0.50, n_iter=2, optimizer="nlopt_mma", mma_obj_scale=0.0)

