"""Verification tests for v3.37.0: TO 0/1 Kratos verification badge & ASME 3-level mesh convergence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.server import (
    _JOBS,
    _JOBS_LOCK,
    JobState,
    MeshConvergenceRequest,
    RunJobRequest,
    _execute_request_core,
    run_mesh_convergence_endpoint,
    verify_job_kratos,
)
from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    run_mesh_convergence_study,
)
from wht_hto.verification.mesh_convergence import _solve_observed_order


def test_asme_observed_order_and_gci_synthetic_exact() -> None:
    """Verify exact recovery of p=2, Richardson limit f0, monotonic, and oscillatory classification."""
    f0 = 1.2500
    c = 3.2
    h3, h2, h1 = 4.0, 2.0, 1.0
    f3, f2, f1 = f0 + c * h3**2, f0 + c * h2**2, f0 + c * h1**2
    p_obs, f_ext, gci, ctype = _solve_observed_order(f3, f2, f1, h3 / h2, h2 / h1)
    assert ctype == "monotonic"
    assert p_obs == pytest.approx(2.0, abs=1e-4)
    assert f_ext == pytest.approx(f0, abs=1e-12)
    assert gci is not None and gci > 0.0

    # Non-uniform refinement ratio (r32=1.4, r21=1.35)
    h3n, h2n, h1n = 1.4 * 1.35, 1.35, 1.0
    p_n, f_ext_n, gci_n, ct_n = _solve_observed_order(
        f0 + c * h3n**2, f0 + c * h2n**2, f0 + c * h1n**2, h3n / h2n, h2n / h1n
    )
    assert ct_n == "monotonic"
    assert p_n == pytest.approx(2.0, abs=1e-3)
    assert f_ext_n == pytest.approx(f0, abs=1e-10)
    assert gci_n is not None and gci_n > 0.0

    # Oscillatory sequence must be honestly classified without bogus GCI
    p_o, f_o, g_o, ct_o = _solve_observed_order(1.0, 1.5, 1.2, 1.5, 1.5)
    assert ct_o == "oscillatory"
    assert p_o is None and f_o is None and g_o is None

    # Exact flat convergence
    _, f_flat, g_flat, ct_flat = _solve_observed_order(2.0, 2.0, 2.0, 1.5, 1.5)
    assert ct_flat == "monotonic" and f_flat == pytest.approx(2.0) and g_flat == 0.0

    # Non-uniform O(h^1) convergence (r32=1.2 < r21=1.4 -> eps32/eps21 = 0.70 > ln(1.2)/ln(1.4))
    h3o, h2o, h1o = 1.2 * 1.4, 1.4, 1.0
    p_1, f_ext_1, gci_1, ct_1 = _solve_observed_order(
        1.0 + h3o, 1.0 + h2o, 1.0 + h1o, 1.2, 1.4
    )
    assert ct_1 == "monotonic"
    assert p_1 == pytest.approx(1.0, abs=1e-3)
    assert f_ext_1 == pytest.approx(1.0, abs=1e-9)
    assert gci_1 is not None and gci_1 > 0.0

    # Truly diverging sequence with |r21 - r32| >= 0.25 must be flagged diverging (no fake GCI)
    p_d, f_d, g_d, ct_d = _solve_observed_order(4.0, 3.0, 1.0, 1.6, 1.2)
    assert ct_d == "diverging"
    assert p_d is None and f_d is None and g_d is None

    # Already-converged small-displacement plateau (<= 1e-4 relative jitter) must be monotonic with GCI=0
    p_pl, f_pl, g_pl, ct_pl = _solve_observed_order(0.00123600, 0.00123602, 0.00123606, 1.2, 1.2)
    assert ct_pl == "monotonic" and p_pl is None and g_pl == 0.0
    assert f_pl == pytest.approx(0.00123606, abs=1e-12)

    # 0.16% growing step exceeds the 1e-4 plateau threshold and is honestly flagged diverging
    _, _, _, ct_g = _solve_observed_order(0.001233, 0.001234, 0.001236, 1.2, 1.2)
    assert ct_g == "diverging"


def test_mesh_convergence_study_hex_and_tet10() -> None:
    """Verify 3-level h-refinement study runs real FE solves on both Hex (M01) and quadratic Tet10 (A01)."""
    rep_hex = run_mesh_convergence_study(
        "M01", analysis_type="static", mesh_mode="voxel", nx=10, ny=4, nz=4
    )
    assert len(rep_hex.levels) == 3
    assert rep_hex.levels[0].n_elems < rep_hex.levels[1].n_elems < rep_hex.levels[2].n_elems
    assert rep_hex.levels[0].n_dof < rep_hex.levels[1].n_dof < rep_hex.levels[2].n_dof
    assert rep_hex.levels[0].h_char_mm > rep_hex.levels[1].h_char_mm > rep_hex.levels[2].h_char_mm
    assert np.isfinite(rep_hex.delta_disp_21_pct) and np.isfinite(rep_hex.delta_c_21_pct)
    assert rep_hex.verdict in ("CONVERGED", "MARGINAL", "NOT_CONVERGED")

    rep_t10 = run_mesh_convergence_study(
        "A01", analysis_type="static", mesh_mode="tet10", nx=12, ny=5, nz=10, scales=(0.75, 1.0, 1.25)
    )
    assert rep_t10.mesh_mode == "tet10"
    assert len(rep_t10.levels) == 3
    assert rep_t10.levels[0].n_dof < rep_t10.levels[1].n_dof < rep_t10.levels[2].n_dof
    assert rep_t10.delta_disp_21_pct < 15.0
    assert rep_t10.verdict in ("CONVERGED", "MARGINAL", "NOT_CONVERGED")


@pytest.mark.kratos
def test_to_binary_01_kratos_static_and_modal_verification() -> None:
    """Verify real Kratos 10.4.4 static + modal verification in both ``simp`` and ``0/1 binary`` modes."""
    prob = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=80.0, Ly=30.0, Lz=30.0)
    prob.add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -500.0)))
    res = prob.solve(
        vol_frac=0.45,
        n_iter=6,
        solver_mode="fem_3d",
        optimizer="oc",
        auto_verify_kratos_binary=True,
        kratos_solid_threshold=0.45,
    )
    assert res.representative_force_glob is not None
    assert res.fixed_dofs is not None and res.fixed_dofs.size >= 6
    assert res.kratos_verification is not None
    kv = res.kratos_verification
    assert kv["material_mode"] == "binary"
    assert kv["static"] is not None
    assert kv["static"]["vm_max_mpa"] > 0.0
    assert kv["modal"]["frequencies_hz"][0] > 0.0
    assert kv["binary_vol_frac"] is not None and 0.0 < kv["binary_vol_frac"] <= 1.0
    assert kv["grayness_mnd_pct"] is not None and kv["grayness_mnd_pct"] >= 0.0
    assert kv["verdict"] in ("PASS", "WARN", "FAIL")

    # Independent SIMP static verification must match our FEM displacement & compliance to machine precision
    rep_simp = res.verify_with_kratos(
        n_modes=4, material_mode="simp", run_static=True, use_cleaned_rho=False
    )
    assert rep_simp.static is not None
    assert rep_simp.surrogate_gap.disp_gap_pct < 1e-4
    assert rep_simp.compliance_gap_pct is not None and rep_simp.compliance_gap_pct < 1e-4
    assert rep_simp.verdict == "PASS"


@pytest.mark.kratos
def test_studio_endpoints_kratos_binary_and_mesh_convergence() -> None:
    """Verify Studio ``/verify/kratos`` (default 0/1 binary), ``/analysis/mesh-convergence``, and UI tokens."""
    req = RunJobRequest(
        model_id="M01",
        analysis_type="static",
        nx=8,
        ny=3,
        nz=3,
        n_iter=3,
        vol_frac=0.45,
        optimizer="oc",
        solver_mode="fem_3d",
    )
    payload, res_obj, _ = _execute_request_core(req)
    jid = "test_kr_bin_01"
    js = JobState(job_id=jid, request=req, status="done", result_payload=payload, result_obj=res_obj)
    with _JOBS_LOCK:
        _JOBS[jid] = js
    try:
        rep = verify_job_kratos(jid, material_mode="binary", solid_threshold=0.45, n_modes=4, run_static=True)
        assert rep["material_mode"] == "binary"
        assert rep["static"] is not None and rep["static"]["max_disp_mm"] > 0.0
        assert js.result_payload is not None and js.result_payload["kratos_verification"] == rep
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(jid, None)

    mc_rep = run_mesh_convergence_endpoint(
        MeshConvergenceRequest(model_id="M01", analysis_type="static", mesh_mode="voxel", nx=8, ny=3, nz=3)
    )
    assert len(mc_rep["levels"]) == 3
    assert mc_rep["verdict"] in ("CONVERGED", "MARGINAL", "NOT_CONVERGED")

    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    for token in ('id="btnMeshConvergence"', 'id="chkAutoKratos"', 'id="meshConvCard"'):
        assert token in html, f"Missing Studio verification UI token: {token}"


if __name__ == "__main__":
    test_asme_observed_order_and_gci_synthetic_exact()
    test_mesh_convergence_study_hex_and_tet10()
    test_to_binary_01_kratos_static_and_modal_verification()
    test_studio_endpoints_kratos_binary_and_mesh_convergence()
    print("All v3.37.0 Kratos 0/1 & mesh convergence tests passed.")
