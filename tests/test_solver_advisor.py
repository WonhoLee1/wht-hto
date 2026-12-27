"""Unit and integration tests for the benchmark-backed Adaptive Solver Advisor."""
from __future__ import annotations

import pytest

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    HardwareProfile,
    estimate_solver_memory_mb,
    recommend_solvers,
    resolve_smart_solver_plan,
)


def _cpu_hw(*, pardiso: bool = True, ram_mb: float = 16_000.0) -> HardwareProfile:
    return HardwareProfile(
        total_ram_mb=ram_mb,
        available_ram_mb=ram_mb,
        cpu_count=8,
        cuda_available=False,
        cuda_device_name=None,
        vram_total_mb=None,
        vram_free_mb=None,
        warp_available=True,
        warp_fem_available=True,
        pardiso_available=pardiso,
        kratos_available=True,
        pyfantom_available=False,
    )


def test_advisor_matches_smart_router_across_standard_regimes() -> None:
    """#1 READY recommendation must agree with resolve_smart_solver_plan for both PyPARDISO and SuperLU."""
    cases = [
        {"nx": 8, "ny": 4, "nz": 4, "n_dof": 1_800, "n_loadcases": 1},
        {"nx": 20, "ny": 8, "nz": 8, "n_dof": 10_000, "n_loadcases": 8},
        {"nx": 24, "ny": 8, "nz": 10, "n_dof": 7_425, "n_loadcases": 1},
        {"nx": 32, "ny": 12, "nz": 12, "n_dof": 20_000, "n_loadcases": 1},
        {"nx": 48, "ny": 20, "nz": 20, "n_dof": 60_000, "n_loadcases": 1},
        {"nx": 35, "ny": 13, "nz": 13, "n_dof": 60_000, "n_loadcases": 1},
        {"nx": 48, "ny": 20, "nz": 20, "dx": 20.0, "dy": 20.0, "dz": 1.0, "n_dof": 60_000, "n_loadcases": 1},
        {"nx": 12, "ny": 6, "nz": 6, "n_dof": 4_500, "has_subcell_vol_frac": True, "fill_ratio": 0.35},
        {"nx": 32, "ny": 12, "nz": 12, "n_dof": 20_000, "has_subcell_vol_frac": True, "fill_ratio": 0.65},
        {"nx": 48, "ny": 20, "nz": 20, "n_dof": 60_000, "is_free_free": True},
        {"nx": 48, "ny": 20, "nz": 20, "n_dof": 60_000, "use_beyond_esl": True},
        {"nx": 48, "ny": 20, "nz": 20, "n_dof": 60_000, "use_nlopt": True, "max_stress_mpa": 250.0},
    ]
    for pardiso_ok in (True, False):
        hw = _cpu_hw(pardiso=pardiso_ok)
        for kw in cases:
            plan = resolve_smart_solver_plan(
                solver_mode="auto",
                preconditioner="auto",
                use_itd_bc=None,
                is_cuda=False,
                pardiso_available=pardiso_ok,
                **kw,
            )
            rep = recommend_solvers(hardware=hw, **kw)
            assert rep.top_ready is not None
            expected_id = (
                "track_fem_pardiso"
                if plan.effective_solver == "fem_3d"
                else ("track_a_pc_rb_gmg" if plan.effective_preconditioner == "gmg" else "track_a_pc_rb_bj")
            )
            assert rep.top_ready.solver_id == expected_id, (pardiso_ok, kw, rep.top_ready.solver_id, expected_id)


def test_advisor_unstructured_memory_oom_and_parametric_queries() -> None:
    """Verify Tet4 filtering, analytical memory hierarchy, OOM demotion, and >=10 parametric query boost."""
    hw = _cpu_hw(pardiso=True, ram_mb=16_000.0)

    # 1. Unstructured Tet4 marks structured-only solvers ineligible
    rep_tet = recommend_solvers(mesh_type="unstructured_tet4", nx=20, ny=10, nz=10, n_dof=12_000, hardware=hw)
    by_id = {c.solver_id: c for c in rep_tet.candidates}
    assert by_id["track_a_pc_rb_gmg"].eligible is False
    assert by_id["track_a_pc_rb_bj"].eligible is False
    assert by_id["pyfantom_external"].eligible is False
    assert by_id["track_a_td"].eligible is False
    assert by_id["warp_fem_bsr"].eligible is True
    assert by_id["warp_fem_bsr"].status == "roadmap"
    assert rep_tet.top_ready is not None and rep_tet.top_ready.solver_id == "track_fem_pardiso"

    # 2. Memory scaling: Matrix-Free BJ < GMG < BSR < Sparse Direct on a large 3D mesh
    mb_td, _, _ = estimate_solver_memory_mb("track_a_td", n_dof=300_000, n_elems=90_000, nx=90, ny=32, nz=32)
    mb_bj, _, _ = estimate_solver_memory_mb("track_a_pc_rb_bj", n_dof=300_000, n_elems=90_000)
    mb_gmg, _, _ = estimate_solver_memory_mb("track_a_pc_rb_gmg", n_dof=300_000, n_elems=90_000)
    mb_bsr, _, _ = estimate_solver_memory_mb("warp_fem_bsr", n_dof=300_000, n_elems=90_000)
    mb_fem, _, _ = estimate_solver_memory_mb("track_fem_pardiso", n_dof=300_000, n_elems=90_000, pardiso_available=True)
    assert mb_td < mb_bj < mb_gmg < mb_bsr < mb_fem

    rep_dict = recommend_solvers(nx=32, ny=12, nz=12, n_dof=20_000, hardware=hw).to_dict()
    assert rep_dict["problem_summary"]["auto_crossover_dof"] == 50_000

    # 3. Tight OOM budget demotes high-memory direct solver cleanly
    rep_oom = recommend_solvers(
        nx=32, ny=12, nz=12, n_dof=150_000, n_elems=48_000, memory_budget_mb=120.0, hardware=hw
    )
    by_oom = {c.solver_id: c for c in rep_oom.candidates}
    assert by_oom["track_fem_pardiso"].oom_risk is True
    assert rep_oom.top_ready is not None and rep_oom.top_ready.solver_id in (
        "track_a_pc_rb_gmg",
        "track_a_pc_rb_bj",
    )

    # 4. >=10 parametric queries elevates Track B+PC+RB
    rep_param = recommend_solvers(
        nx=24, ny=8, nz=10, n_dof=7_425, n_parametric_queries=15, hardware=hw
    )
    assert rep_param.top_ready is not None and rep_param.top_ready.solver_id == "track_b_pc_rb"

    # 5. Formatted Markdown/ASCII tables include Memory, Speed, Accuracy columns and honest status tags
    md = rep_oom.format_table(markdown=True)
    txt = rep_oom.format_table(markdown=False)
    for token in ("예상 메모리", "벤치마크 속도 근거", "벤치마크 정확도 근거", "READY", "ROADMAP", "INSTALLABLE"):
        assert token in md
    assert "속도:" in txt and "정확도:" in txt

    # 6. Non-SPD matrix disables GMG/TD/PCG cleanly
    rep_ns = recommend_solvers(matrix_type="nonsymmetric", nx=32, ny=12, nz=12, n_dof=20_000, hardware=hw)
    assert rep_ns.top_ready is not None and rep_ns.top_ready.solver_id == "track_fem_pardiso"
    assert not any(c.solver_id == "track_a_pc_rb_gmg" and c.eligible for c in rep_ns.candidates)


def test_design_problem_and_studio_advisor_endpoints() -> None:
    """Verify DesignProblem.recommend_solvers(), metadata['solver_rankings'], and POST /api/solver/recommend."""
    prob = DesignProblem.from_box(nx=8, ny=4, nz=4, Lx=80.0, Ly=40.0, Lz=40.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -500.0))
    )
    advice = prob.recommend_solvers()
    assert advice.top_ready is not None
    assert len(advice.candidates) == 8

    res = prob.solve(vol_frac=0.45, n_iter=2, optimizer="oc", **advice.top_ready.solve_kwargs)
    assert isinstance(res.metadata.get("solver_rankings"), list)
    assert len(res.metadata["solver_rankings"]) == 8

    from app.server import SolverRecommendRequest, recommend_solvers_endpoint

    payload = recommend_solvers_endpoint(
        SolverRecommendRequest(model_id="M01", nx=48, ny=20, nz=20, analysis_type="static", optimizer="oc")
    )
    assert payload["top_ready_id"] == "track_a_pc_rb_gmg"
    assert isinstance(payload["hardware"], dict)
    assert len(payload["candidates"]) == 8

    with pytest.raises(ValueError, match="Unknown solver_id"):
        estimate_solver_memory_mb("bogus", n_dof=100, n_elems=10)
