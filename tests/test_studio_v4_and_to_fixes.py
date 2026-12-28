"""Verification tests for Neon TO blind-spot fixes (P0/P1) and WHT-HTO Studio v4.0."""
from __future__ import annotations

import asyncio
import base64
import threading
from pathlib import Path

import numpy as np
import pytest

from app.server import (
    RunJobRequest,
    UploadProfileRequest,
    _build_compressed_frames,
    app,
    create_job,
    export_job_artifact,
    get_job_frame,
    get_model_preview,
    get_models,
    get_profile_preview,
    peak_preserving_downsample_indices,
    serve_index,
    stream_job_events,
    upload_profile_csv,
)
from wht_hto import DesignProblem, DynamicMBDLoadCase, ForceLoadCase, MaterialConfig
from wht_hto.dynamics.esl_extractor import extract_design_dependent_esl
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.optimization.manufacturing_filters import (
    am_overhang_forward_and_vjp,
    apply_extrusion_3d,
    apply_extrusion_adjoint_3d,
    apply_symmetry_3d,
    apply_symmetry_adjoint_3d,
    compute_maxdim_penalty_with_grad,
    radial_draw_forward_and_vjp,
    single_draw_forward_and_vjp,
    split_draw_forward_and_vjp,
)
from wht_hto.optimization.native_oc_mma import oc_update_step
from wht_hto.optimization.regularization import heaviside_project_with_eta_deriv
from wht_hto.optimization.responses import ks_aggregation_with_grad, ks_smooth_min_with_grad


def _vjp_fd_check(fn_fwd_vjp, rho: np.ndarray, seed: int = 11, eps: float = 1e-6) -> float:
    """Verify exact reverse-mode VJP against directional Central Finite Difference."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(rho.shape)
    d = rng.standard_normal(rho.shape)
    _, vjp_fn = fn_fwd_vjp(rho)
    g = vjp_fn(w)
    dir_an = float(np.sum(g * d))
    yp, _ = fn_fwd_vjp(rho + eps * d)
    ym, _ = fn_fwd_vjp(rho - eps * d)
    dir_fd = float(np.sum(w * (yp - ym) / (2.0 * eps)))
    return abs(dir_an - dir_fd) / max(abs(dir_fd), 1e-12)


def test_p0_1_manufacturing_filter_vjps_match_central_fd() -> None:
    """Verify smooth-min draw, radial draw, AM overhang, symmetry, and extrusion VJPs vs FD."""
    rng = np.random.default_rng(3)
    rho = rng.uniform(0.12, 0.88, size=(5, 4, 5))

    assert _vjp_fd_check(lambda x: single_draw_forward_and_vjp(x, axis=2, reverse=False), rho) < 1e-5
    assert _vjp_fd_check(lambda x: single_draw_forward_and_vjp(x, axis=1, reverse=True), rho) < 1e-5
    assert _vjp_fd_check(lambda x: split_draw_forward_and_vjp(x, axis=2, split_index=2), rho) < 1e-5
    assert _vjp_fd_check(lambda x: radial_draw_forward_and_vjp(x, axis=0), rho) < 1e-5
    assert _vjp_fd_check(lambda x: am_overhang_forward_and_vjp(x, build_axis=2), rho) < 1e-5

    # Exact self-adjoint symmetry & extrusion
    w = rng.standard_normal((4, 4, 4))
    d = rng.standard_normal((4, 4, 4))
    for sym_mode in ("1-pln-x", "1-pln-y", "1-pln-z", "2-pln-xy", "2-pln-xz", "2-pln-yz", "3-pln-xyz"):
        lhs = float(np.sum(w * apply_symmetry_3d(d, mode=sym_mode)))
        rhs = float(np.sum(apply_symmetry_adjoint_3d(w, mode=sym_mode) * d))
        assert abs(lhs - rhs) < 1e-12

    lhs_e = float(np.sum(w * apply_extrusion_3d(d, axis=1)))
    rhs_e = float(np.sum(apply_extrusion_adjoint_3d(w, axis=1) * d))
    assert abs(lhs_e - rhs_e) < 1e-12


def test_p0_3_conservative_ks_bounds_and_p0_5_eta_deriv_and_oc_void() -> None:
    """Verify conservative KS strict inequalities, Heaviside d/d(eta) FD, and OC void_mask."""
    v = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    ks_hi, _ = ks_aggregation_with_grad(v, kappa=12.0, conservative=True)
    ks_lo, _ = ks_smooth_min_with_grad(v, kappa=12.0, conservative=True)
    assert ks_hi >= float(np.max(v))
    assert ks_lo <= float(np.min(v))

    x = np.linspace(0.05, 0.95, 9, dtype=np.float64)
    beta, eta = 6.0, 0.43
    _, dx, deta = heaviside_project_with_eta_deriv(x, beta=beta, eta=eta)
    eps = 1e-7
    fd_x = (
        heaviside_project_with_eta_deriv(x + eps, beta=beta, eta=eta)[0]
        - heaviside_project_with_eta_deriv(x - eps, beta=beta, eta=eta)[0]
    ) / (2.0 * eps)
    fd_eta = (
        heaviside_project_with_eta_deriv(x, beta=beta, eta=eta + eps)[0]
        - heaviside_project_with_eta_deriv(x, beta=beta, eta=eta - eps)[0]
    ) / (2.0 * eps)
    assert float(np.max(np.abs(dx - fd_x))) < 1e-6
    assert float(np.max(np.abs(deta - fd_eta))) < 1e-6
    # Verify non-zero inward derivative at x == 1.0 (no dead-gradient freeze)
    _, dx_one, _ = heaviside_project_with_eta_deriv(np.array([1.0]), beta=4.0, eta=0.5)
    assert float(dx_one[0]) > 0.0

    # OC void_mask must exclude void voxels from volume fraction target
    rho = np.full((6, 2, 2), 0.5, dtype=np.float64)
    void = np.zeros_like(rho, dtype=bool)
    void[4:, :, :] = True
    rho[void] = 1e-3
    dc = -np.linspace(1.0, 5.0, rho.size).reshape(rho.shape)
    rho_new = oc_update_step(rho, dc, vol_frac=0.40, void_mask=void, move=0.3)
    assert abs(float(np.mean(rho_new[~void])) - 0.40) < 1e-3


def test_p0_8_esl_respects_fixed_dofs_and_p1_3_infeasible_vf() -> None:
    """Verify ESL honors component-wise fixed_dofs and solve() rejects infeasible vol_frac."""
    n_t = 25
    t = np.linspace(0.0, 0.05, n_t, dtype=np.float64)
    pulse = np.sin(np.pi * t / t[-1])
    ts = MBDTimeSeries(
        t=t,
        force_B=np.column_stack([np.zeros(n_t), np.zeros(n_t), -500.0 * pulse]),
        moment_B=np.zeros((n_t, 3)),
        a_G_B=np.zeros((n_t, 3)),
        omega_B=np.zeros((n_t, 3)),
        alpha_B=np.zeros((n_t, 3)),
        gravity_B=np.tile([0.0, 0.0, -9810.0], (n_t, 1)),
    )
    prob = DesignProblem.from_box(nx=6, ny=2, nz=2, Lx=180.0, Ly=40.0, Lz=40.0)
    rho = np.full((6, 2, 2), 0.5, dtype=np.float64)
    esl_clamped = extract_design_dependent_esl(
        prob.mesh, rho, prob.load_nodes, prob.fixed_nodes, ts, n_modes=4, max_esl_cases=2
    )
    # Constrain only X on fixed face + Y/Z on one corner so mode shapes differ sharply
    roller_dofs = np.concatenate([
        3 * prob.fixed_nodes + 0,
        3 * prob.fixed_nodes[:1] + 1,
        3 * prob.fixed_nodes[:1] + 2,
        3 * prob.load_nodes[:2] + 2,
    ])
    esl_roller = extract_design_dependent_esl(
        prob.mesh, rho, prob.load_nodes, prob.fixed_nodes, ts,
        n_modes=4, max_esl_cases=2, fixed_dofs=roller_dofs,
    )
    assert abs(esl_clamped.modal_freqs_hz[0] - esl_roller.modal_freqs_hz[0]) > 1.0

    # Infeasible vol_frac below non-design fraction
    nd_prob = DesignProblem.from_box(nx=4, ny=2, nz=2, Lx=120.0, Ly=40.0, Lz=40.0).add_loadcase(
        ForceLoadCase(name="LC1", force_N=(0.0, 0.0, -1000.0))
    )
    with pytest.raises(ValueError, match="infeasible"):
        nd_prob.solve(vol_frac=0.20, n_iter=2)


def test_axis_scales_outer_inner_esl_maxdim_and_cancel() -> None:
    """Verify 6-axis scaling, Outer x Inner ESL cycles, MAXDIM NLopt constraint, and cancel_event."""
    prof = Path(__file__).resolve().parents[1] / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    dyn = DynamicMBDLoadCase.from_csv(prof, axis_scales=(2.0, 0.0, 0.5, 1.0, -1.0, 0.0), max_esl_cases=2)
    assert np.allclose(dyn.scaled_force_B[:, 0], 2.0 * dyn.timeseries.force_B[:, 0])
    assert np.allclose(dyn.scaled_force_B[:, 1], 0.0)
    assert np.allclose(dyn.scaled_moment_B[:, 1], -dyn.timeseries.moment_B[:, 1])
    ts_ax = dyn.axis_scaled_timeseries()
    assert np.allclose(ts_ax.force_B[:, 2], 0.5 * dyn.timeseries.force_B[:, 2])

    # Explicit Outer x Inner ESL loop
    prob = DesignProblem.from_box(
        nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2_700.0),
    ).add_loadcase(dyn)
    frames: list[dict] = []
    res = prob.solve(
        vol_frac=0.50,
        outer_esl_iters=2,
        inner_esl_iters=3,
        esl_tol=0.0,
        optimizer="nlopt_mma",
        on_step=frames.append,
    )
    hist = res.metadata["outer_esl_history"]
    assert len(hist) == 2
    assert all(h["n_inner_iters"] == 3 for h in hist)
    assert len(frames) >= 2

    # MAXDIM auto-upgrades OC -> nlopt_ccsaq and records constraint metadata
    prob_md = DesignProblem.from_box(nx=8, ny=3, nz=3, Lx=240.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0))
    )
    res_md = prob_md.solve(vol_frac=0.50, n_iter=6, optimizer="oc", maxdim_mm=40.0)
    assert res_md.metadata["constraints"]["optimizer"] == "nlopt_ccsaq"
    assert res_md.metadata["constraints"]["maxdim_mm"] == 40.0
    assert res_md.metadata["constraints"]["maxdim_constraint_val"] is not None

    # MAXDIM end-to-end satisfaction: constrained penalty <= 0.02 and lower than unconstrained
    prob_hi = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0))
    )
    res_unc = prob_hi.solve(vol_frac=0.90, n_iter=20, optimizer="nlopt_ccsaq", filter_radius_mm=18.0)
    res_con = prob_hi.solve(
        vol_frac=0.90, n_iter=20, optimizer="nlopt_ccsaq", filter_radius_mm=18.0, maxdim_mm=30.0
    )
    r_vox = max(1.0, 30.0 / (2.0 * 30.0))
    pen_unc = float(compute_maxdim_penalty_with_grad(res_unc.rho_3d, max_radius_voxels=r_vox)[0])
    pen_con = float(compute_maxdim_penalty_with_grad(res_con.rho_3d, max_radius_voxels=r_vox)[0])
    assert pen_unc > 0.02
    assert pen_con <= 0.02 + 1e-6
    assert pen_con < pen_unc
    meta_val = float(res_con.metadata["constraints"]["maxdim_constraint_val"])
    assert abs(meta_val - (pen_con - 0.02)) < 1e-4
    with pytest.raises(ValueError, match="maxdim_mm"):
        prob_md.solve(vol_frac=0.50, n_iter=2, maxdim_mm=0.0)

    # set_manufacturing validates canonical symmetry/process literals early
    with pytest.raises(ValueError):
        DesignProblem.from_box(nx=4, ny=2, nz=2).set_manufacturing(symmetry="invalid-sym")
    with pytest.raises(ValueError):
        DesignProblem.from_box(nx=4, ny=2, nz=2).set_manufacturing(process_constraint="invalid-proc")
    with pytest.raises(TypeError):
        DesignProblem.from_box(nx=4, ny=2, nz=2).set_manufacturing(mindim_voxels=True)

    # Cooperative cancel_event stops cleanly and records metadata["cancelled"]
    ev = threading.Event()
    ev.set()
    res_c = prob_md.solve(vol_frac=0.50, n_iter=10, optimizer="nlopt_mma", cancel_event=ev)
    assert res_c.metadata["cancelled"] is True


def test_manufacturing_end_to_end_split_radial_multplane_and_mindim() -> None:
    """Verify split/radial draw, 2-/3-plane symmetry, and MINDIM opening are active end-to-end in solve()."""
    def _solve(sym: str = "none", proc: str = "none", axis: int = 2, mindim: int = 1):
        p = (
            DesignProblem.from_box(nx=8, ny=4, nz=4, Lx=240.0, Ly=80.0, Lz=80.0)
            .set_manufacturing(symmetry=sym, process_constraint=proc, mindim_voxels=mindim)
            .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
        )
        return p.solve(vol_frac=0.40, n_iter=8, optimizer="oc", process_axis=axis)

    rho_split = _solve(proc="split_draw", axis=2).rho_3d[1:-1]
    s = rho_split.shape[2] // 2
    assert float(np.max(np.diff(rho_split[:, :, s:], axis=2))) <= 1e-5
    assert float(np.max(np.diff(rho_split[:, :, :s][:, :, ::-1], axis=2))) <= 1e-5

    rho_rad = _solve(proc="radial_draw", axis=0).rho_3d[1:-1]
    n0, n1, n2 = rho_rad.shape
    c0, c1 = 0.5 * (n1 - 1), 0.5 * (n2 - 1)
    ii, jj = np.indices((n1, n2), dtype=np.float64)
    radii = np.round(np.hypot(ii - c0, jj - c1), 6)
    max_viol = 0.0
    for k in range(n0):
        prev_min = np.inf
        for rad in np.unique(radii):
            shell = rho_rad[k][radii == rad]
            max_viol = max(max_viol, float(np.max(shell)) - prev_min)
            prev_min = min(prev_min, float(np.min(shell)))
    assert max_viol <= 1e-5

    for sym_mode in ("2-pln-xy", "3-pln-xyz"):
        rho_sym = _solve(sym=sym_mode).rho_3d
        assert float(np.max(np.abs(rho_sym - rho_sym[::-1, :, :]))) <= 1e-8
        assert float(np.max(np.abs(rho_sym - rho_sym[:, ::-1, :]))) <= 1e-8
        if sym_mode == "3-pln-xyz":
            assert float(np.max(np.abs(rho_sym - rho_sym[:, :, ::-1]))) <= 1e-8

    res_off = _solve(mindim=1)
    res_on = _solve(mindim=4)
    assert res_on.metadata["mindim_voxels"] == 4
    assert res_on.metadata["mindim_filter_radius_voxels"] == 2
    assert float(np.max(np.abs(res_on.rho_3d - res_off.rho_3d))) > 1e-2
    assert abs(float(np.mean(res_on.rho_3d)) - 0.40) < 0.08


def test_check_gradients_full_manufacturing_chain_and_warm_start_semantics() -> None:
    """Verify check_gradients covers H->S->P->M chain; warm start ignores infeasible initial_density."""
    prob = (
        DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0)
        .set_manufacturing(symmetry="1-pln-y", process_constraint="single_draw", mindim_voxels=2)
        .add_loadcase(ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0)))
    )
    chk = prob.check_gradients(vol_frac=0.45, n_samples=4, eps=1e-5)
    assert chk["passed"], f"full-chain gradient check failed: {chk}"
    assert chk["max_rel_err"] < 1e-4  # FR-12 exit criterion (smooth-min FD truncation)

    # Cyclic symmetry chain FD (exact gather/scatter adjoint end-to-end)
    prob_c = (
        DesignProblem.from_box(nx=6, ny=4, nz=4, Lx=180.0, Ly=60.0, Lz=60.0)
        .set_manufacturing(symmetry="cyclic")
        .add_loadcase(ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0)))
    )
    chk_c = prob_c.check_gradients(
        vol_frac=0.45, n_samples=3, eps=1e-6, cyclic_order=3, cyclic_axis=2
    )
    assert chk_c["passed"], f"cyclic chain gradient check failed: {chk_c}"

    # Warm start wins over (infeasible) initial_density; effective = warm volume.
    r1 = prob.solve(vol_frac=0.45, n_iter=2, optimizer="oc")
    r2 = prob.solve(
        vol_frac=0.45, n_iter=1, optimizer="oc", initial_density=0.02, warm_start_rho=r1.rho_3d
    )
    assert r2.metadata["warm_start_applied"] is True
    expected_eff = float(np.mean(np.clip(r1.rho_3d, 1e-3, 1.0)[~prob.void_mask]))
    assert abs(r2.metadata["initial_density_effective"] - expected_eff) < 1e-6

    # elements_touching_nodes rejects out-of-range ids instead of clipping.
    with pytest.raises(ValueError, match="out of range"):
        prob.mesh.elements_touching_nodes(np.array([-1]))
    with pytest.raises(ValueError, match="out of range"):
        prob.mesh.elements_touching_nodes(np.array([10**9]))


def test_load_arrows_carry_moment_for_static_and_dynamic() -> None:
    """Verify load_arrows include moment vectors (torque-ring data) for force and ESL cases."""
    from wht_hto.examples_catalog import run_interactive_to_job as _run_job

    res_s = _run_job(
        model_id="M01",
        analysis_type="static",
        n_iter=2,
        static_loadcases=[
            {"name": "LC-M", "weight": 1.0, "bc_type": "force", "force_N": [0.0, 0.0, -1000.0], "moment_Nmm": [0.0, 50000.0, 0.0]}
        ],
    )
    assert res_s["load_arrows"][0]["moment"] == [0.0, 50000.0, 0.0]

    res_d = _run_job(model_id="M05", analysis_type="dynamic", dynamic_source="shank_running_70kg.csv", n_iter=2)
    assert len(res_d["load_arrows"]) >= 1
    assert all("moment" in a for a in res_d["load_arrows"])
    assert any(max(abs(float(x)) for x in a["moment"]) > 0.0 for a in res_d["load_arrows"])


def test_peak_preserving_downsample_and_uint8_frame_compression() -> None:
    """Verify peak-preserving min-max downsampling retains shock peak & uint8 round-trip <= 1/255."""
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0, 1.0, size=(1000, 6))
    arr[123, 2] = -999.0  # sharp 15ms-like impulse spike in Fz
    arr[678, 4] = 888.0   # sharp peak in My
    idx = peak_preserving_downsample_indices(arr, max_points=250)
    assert idx.size <= 250
    assert 123 in idx and 678 in idx
    assert np.all(np.diff(idx) > 0)

    # Frame compression parity
    rho_orig = np.linspace(0.0, 1.0, 20, dtype=np.float64)
    active = np.arange(0, 20, 2)
    raw = [{"outer_cycle": 0, "eval_idx": 1, "beta": 2.0, "obj": 12.3, "vf": 0.4, "mnd": 10.0, "rho_phys_flat": rho_orig, "val_flat": rho_orig * 5.0}]
    all_f, client_f = _build_compressed_frames(raw, active)
    assert len(all_f) == len(client_f) == 1
    dec = np.frombuffer(base64.b64decode(all_f[0]["rho_u8"]), dtype=np.uint8).astype(np.float64) / 255.0
    assert float(np.max(np.abs(dec - rho_orig[active]))) <= (1.0 / 255.0) + 1e-12


def test_studio_v4_fastapi_endpoints_and_static_contract() -> None:
    """Verify Studio v4.0 FastAPI routes (preview, peak profile, upload, SSE/export) & HTML contract."""
    assert app.version == "4.0.0"

    idx_resp = serve_index()
    html = Path(idx_resp.path).read_text(encoding="utf-8")
    main_js = (Path(__file__).resolve().parents[1] / "app" / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert 'activeModelId: "M01"' in main_js
    assert 'applyModelSelection("M01", false)' in main_js
    assert 'option value="static" selected' in html
    assert 'id="nIter" type="number" min="1" step="1" value="20"' in html
    assert 'max="' not in html.split('id="nIter"')[1].split(">")[0]
    assert 'option value="nlopt_mma" selected' in html
    assert 'option value="hypermesh" selected' in html
    assert 'id="chkEdges" type="checkbox" checked' in html
    assert 'id="btnContinue"' in html and "+1 반복 진행" in html
    assert 'id="btnReset"' in html
    assert 'id="rhoInit"' in html and 'value="0.35"' in html
    assert 'value="regions"' in html and "영역 구분" in html
    assert 'id="btnSelectMode"' in html and 'id="btnClearLoadSel"' in html
    assert 'id="regionLegend"' in html and 'id="loadSelInfo"' in html
    assert "loadTableBody" not in html  # row-editing table removed per requirement

    mods = get_models()
    assert len(mods["models"]) == 14

    prev = get_model_preview("M08", nx=None, ny=None, nz=None)
    assert len(prev["fixed_points"]) > 0
    assert len(prev["rbe_origin"]) == 3
    assert len(prev["load_points"]) > 0

    pdata = get_profile_preview("leg_jump_landing_70kg.csv", max_points=250, input_units="mm_N_s")
    assert pdata["has_inertia"] is True
    assert len(pdata["t_ms"]) <= 250
    for ch in ("Fx", "Fy", "Fz", "Mx", "My", "Mz"):
        assert ch in pdata and len(pdata[ch]) == len(pdata["t_ms"])

    # Upload CSV preserving inertia & mujoco_si conversion (N*m -> N*mm -> N*m chart)
    from app.server import UPLOADS_DIR

    csv_text = (
        "t,Fx,Fy,Fz,Mx,My,Mz,ax_G,ay_G,az_G\n"
        "0.0,10,0,-50,1,2,3,0,0,9.81\n"
        "0.05,20,5,-100,2,4,6,0,0,9.81\n"
    )
    up = upload_profile_csv(
        UploadProfileRequest(filename="my_test.csv", content_text=csv_text, input_units="mujoco_si")
    )
    try:
        assert up["has_inertia"] is True
        assert up["input_units"] == "mujoco_si"
        assert abs(up["My"][1] - 4.0) < 1e-6
    finally:
        (UPLOADS_DIR / up["name"]).unlink(missing_ok=True)

    # Async /api/jobs + SSE /events + /frame/0 + /export/stl + /vtk + /kratos
    created = create_job(RunJobRequest(model_id="M01", analysis_type="static", nx=6, ny=2, nz=2, n_iter=3))
    jid = created["job_id"]

    async def _consume_sse() -> str:
        resp = await stream_job_events(jid)
        chunks: list[str] = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk))
        return "".join(chunks)

    body = asyncio.run(_consume_sse())
    assert "event: done" in body

    assert "rho_u8" in get_job_frame(jid, 0)
    assert len(export_job_artifact(jid, "stl").body) > 0
    assert b"RECTILINEAR_GRID" in export_job_artifact(jid, "vtk").body
    assert export_job_artifact(jid, "kratos").media_type == "application/zip"

    # +1 continuation via warm_start_job_id (previous result density)
    cont = create_job(
        RunJobRequest(
            model_id="M01",
            analysis_type="static",
            nx=6,
            ny=2,
            nz=2,
            n_iter=1,
            warm_start_job_id=jid,
            initial_density=0.40,
        )
    )
    cont_id = cont["job_id"]

    async def _consume_sse_cont() -> str:
        resp = await stream_job_events(cont_id)
        chunks: list[str] = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk))
        return "".join(chunks)

    cont_body = asyncio.run(_consume_sse_cont())
    assert "event: done" in cont_body
    assert "rho_u8" in get_job_frame(cont_id, 0)


def test_load_element_selection_overrides_rbe_nodes() -> None:
    from wht_hto.examples_catalog import run_interactive_to_job as _run_job

    # Pick a 2x2 patch of elements on the +x face of M01 default grid (28x8x10).
    ny, nz = 8, 10
    patch = [(27 * ny + j) * nz + k for j in (3, 4) for k in (4, 5)]
    res = _run_job(
        model_id="M01",
        analysis_type="static",
        n_iter=2,
        load_element_indices=patch,
    )
    assert res["solver_info"]["load_element_count"] == 4
    assert res["solver_info"]["load_node_count"] == 18  # 3x3 corners on both x-planes of 2x2 patch
    assert len(res["load_points"]) == 18
    # RBE origin = centroid of selected patch nodes (midpoint of the two x-planes)
    origin = res["rbe_origin"]
    assert abs(float(origin[0]) - (400.0 - 400.0 / 28.0 / 2.0)) < 0.01  # payload rounds to 2 decimals
    with pytest.raises(ValueError, match="load_element_indices"):
        _run_job(model_id="M01", analysis_type="static", n_iter=1, load_element_indices=[10**9])


def test_initial_density_and_warm_start_metadata() -> None:
    prob = DesignProblem.from_box(nx=6, ny=2, nz=2, Lx=180.0, Ly=40.0, Lz=40.0).add_loadcase(
        ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0))
    )
    r_init = prob.solve(vol_frac=0.40, n_iter=2, optimizer="oc", initial_density=0.55)
    assert r_init.metadata["initial_density"] == 0.55
    assert r_init.metadata["initial_density_effective"] == 0.55
    assert r_init.metadata["warm_start_applied"] is False
    r_cont = prob.solve(vol_frac=0.40, n_iter=1, optimizer="oc", warm_start_rho=r_init.rho_3d)
    assert r_cont.metadata["warm_start_applied"] is True
    with pytest.raises(ValueError, match="initial_density"):
        prob.solve(vol_frac=0.40, n_iter=2, initial_density=0.0)


def test_oc_continue_step_by_step_exact_parity() -> None:
    """Verify OC (k + +1 + +1) with rho_design_3d & continue_state matches (k+2) one-shot to <1e-10."""
    from wht_hto.optimization.regularization import RegularizationConfig

    reg = RegularizationConfig(enable_beta_continuation=False)
    prob = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0))
    )
    r_oneshot = prob.solve(vol_frac=0.40, n_iter=6, optimizer="oc", regularization=reg)

    r4 = prob.solve(vol_frac=0.40, n_iter=4, optimizer="oc", regularization=reg)
    assert r4.rho_design_3d is not None
    assert r4.metadata["continue_state"]["completed_iters"] == 4

    r5 = prob.solve(
        vol_frac=0.40,
        n_iter=1,
        optimizer="oc",
        regularization=reg,
        warm_start_rho=r4.rho_design_3d,
        warm_start_is_design=True,
        continue_state=r4.metadata["continue_state"],
    )
    r6 = prob.solve(
        vol_frac=0.40,
        n_iter=1,
        optimizer="oc",
        regularization=reg,
        warm_start_rho=r5.rho_design_3d,
        warm_start_is_design=True,
        continue_state=r5.metadata["continue_state"],
    )
    assert r6.metadata["continue_state"]["completed_iters"] == 6
    assert np.allclose(r_oneshot.rho_3d, r6.rho_3d, atol=1e-10)
    assert abs(r_oneshot.compliance_history[-1] - r6.compliance_history[-1]) < 1e-8


def test_nlopt_plus_one_continuation_takes_real_step_and_a01_supported() -> None:
    """Verify NLopt +1 continuation runs >=2 evals (1 real step), restores raw design, and works on A01."""
    from app.server import _JOBS, _JOBS_LOCK, JobState, _execute_request_core

    req1 = RunJobRequest(model_id="A01", analysis_type="static", nx=10, ny=4, nz=10, n_iter=6, optimizer="nlopt_mma")
    payload1, res1, _ = _execute_request_core(req1, job_state=None)
    assert res1.rho_design_3d is not None
    assert payload1["solver_info"]["continue_state"]["completed_iters"] == 6
    c1 = float(res1.compliance_history[-1])

    jid = "test_a01_cont_src"
    js1 = JobState(job_id=jid, request=req1, status="done", result_payload=payload1, result_obj=res1)
    with _JOBS_LOCK:
        _JOBS[jid] = js1
    try:
        req2 = RunJobRequest(
            model_id="A01",
            analysis_type="static",
            nx=10,
            ny=4,
            nz=10,
            n_iter=1,
            optimizer="nlopt_mma",
            warm_start_job_id=jid,
        )
        payload2, res2, _ = _execute_request_core(req2, job_state=None)
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(jid, None)

    assert res2.metadata["constraints"]["nlopt_evals"] >= 2
    assert payload2["solver_info"]["continue_state"]["completed_iters"] == 7
    # No catastrophic jump from double projection / forced shrinking
    c2 = float(res2.compliance_history[-1])
    assert np.isfinite(c2) and c2 <= c1 * 1.15


def test_ui_mesh_mode_wiring_in_to_request() -> None:
    """Verify honest mesh_mode reporting, CAD subcell difference, and warm-start mismatch guard."""
    from app.server import _JOBS, _JOBS_LOCK, JobState, _execute_request_core

    # Non-CAD M01 always resolves to voxel even when itd_hex is requested
    p_m01, _, _ = _execute_request_core(
        RunJobRequest(model_id="M01", analysis_type="static", nx=8, ny=4, nz=4, n_iter=1, mesh_mode="itd_hex", optimizer="oc")
    )
    assert p_m01["solver_info"]["mesh_mode"] == "voxel"
    assert p_m01["solver_info"]["requested_mesh_mode"] == "itd_hex"

    # CAD A01 reflects actual sub-cell vol frac difference between voxel and itd_hex/tet4
    req_vox = RunJobRequest(model_id="A01", analysis_type="static", nx=10, ny=4, nz=10, n_iter=2, mesh_mode="voxel", optimizer="oc")
    p_vox, r_vox, _ = _execute_request_core(req_vox)
    assert p_vox["solver_info"]["mesh_mode"] == "voxel"
    assert r_vox.metadata["has_subcell_vol_frac"] is False

    p_tet, r_tet, _ = _execute_request_core(
        RunJobRequest(model_id="A01", analysis_type="static", nx=10, ny=4, nz=10, n_iter=2, mesh_mode="tet4", optimizer="oc")
    )
    assert p_tet["solver_info"]["mesh_mode"] == "itd_hex"
    assert p_tet["solver_info"]["requested_mesh_mode"] == "tet4"
    assert r_tet.metadata["has_subcell_vol_frac"] is True

    # Warm-start mismatch between voxel and itd_hex must be rejected
    jid = "test_mesh_mismatch_src"
    with _JOBS_LOCK:
        _JOBS[jid] = JobState(job_id=jid, request=req_vox, status="done", result_payload=p_vox, result_obj=r_vox)
    try:
        with pytest.raises(ValueError, match="mesh_mode mismatch"):
            _execute_request_core(
                RunJobRequest(
                    model_id="A01", analysis_type="static", nx=10, ny=4, nz=10, n_iter=1,
                    mesh_mode="itd_hex", optimizer="oc", warm_start_job_id=jid,
                )
            )
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(jid, None)


def test_oc_continue_beta_monotonic_and_final_frame_matches_rho() -> None:
    """Verify OC beta never regresses across multi-step resume and final on_step frame matches res.rho_3d."""
    from wht_hto.optimization.regularization import RegularizationConfig

    reg = RegularizationConfig(enable_beta_continuation=True, beta_init=1.0, beta_max=16.0)
    prob = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0))
    )
    r4 = prob.solve(vol_frac=0.40, n_iter=4, optimizer="oc", regularization=reg)
    b4 = float(r4.metadata["continue_state"]["last_beta"])
    frames: list[dict] = []

    def _on_step(info: dict) -> None:
        if info.get("replace_last") and frames:
            frames[-1] = info
        else:
            frames.append(info)

    r7 = prob.solve(
        vol_frac=0.40,
        n_iter=3,
        optimizer="oc",
        regularization=reg,
        warm_start_rho=r4.rho_design_3d,
        warm_start_is_design=True,
        continue_state=r4.metadata["continue_state"],
        on_step=_on_step,
    )
    b7 = float(r7.metadata["continue_state"]["last_beta"])
    assert b7 >= b4 - 1e-12
    assert len(frames) == 3
    assert np.allclose(frames[-1]["rho_phys_flat"], r7.rho_3d.ravel(), atol=1e-12)


def test_nlopt_chained_plus_one_and_cancel_completed_iters() -> None:
    """Verify chained NLopt +1 -> +1 updates design cleanly and cancel records actual evals."""
    prob = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=180.0, Ly=60.0, Lz=60.0).add_loadcase(
        ForceLoadCase(name="LC", force_N=(0.0, 0.0, -1000.0))
    )
    r4 = prob.solve(vol_frac=0.40, n_iter=4, optimizer="nlopt_mma")
    r5 = prob.solve(
        vol_frac=0.40, n_iter=1, optimizer="nlopt_mma",
        warm_start_rho=r4.rho_design_3d, warm_start_is_design=True,
        continue_state=r4.metadata["continue_state"],
    )
    r6 = prob.solve(
        vol_frac=0.40, n_iter=1, optimizer="nlopt_mma",
        warm_start_rho=r5.rho_design_3d, warm_start_is_design=True,
        continue_state=r5.metadata["continue_state"],
    )
    assert r6.metadata["continue_state"]["completed_iters"] == 6
    assert np.all(np.isfinite(r6.rho_3d))
    assert r6.actual_vol_frac <= 0.45

    # Pre-cancelled event must NOT inflate completed_iters to full n_iter=50
    ev = threading.Event()
    ev.set()
    r_can = prob.solve(vol_frac=0.40, n_iter=50, optimizer="nlopt_mma", cancel_event=ev)
    assert r_can.metadata["cancelled"] is True
    assert r_can.metadata["continue_state"]["completed_iters"] < 5


def test_studio_solver_context_menu_and_active_bar_contract() -> None:
    """Verify Studio exposes active solver bar, Auto/Manual badge, and right-click context menu apply."""
    root = Path(__file__).resolve().parents[1] / "app" / "static"
    html = (root / "index.html").read_text(encoding="utf-8")
    main_js = (root / "js" / "main.js").read_text(encoding="utf-8")
    for token in (
        'id="solverModeBadge"',
        'id="btnResetSolverAuto"',
        'id="activeSolverBadgeBar"',
        'id="activeSolverModeTag"',
        'id="activeSolverSummary"',
        'id="solverContextMenu"',
        'id="ctxApplySolver"',
        'id="ctxResetAuto"',
        'id="ctxInspectSolver"',
    ):
        assert token in html, f"Missing Studio solver UX token: {token}"
    assert html.count('id="btnRecommendSolvers"') == 1
    for fn_tok in (
        "function applySolverCandidateToSidebar(",
        "function resetSolverSettingsToAuto(",
        "function activateInspectorTab(",
        'tr.addEventListener("contextmenu"',
        '_setSolverUxMode("expert")',
        'activateInspectorTab("tabSolver")',
    ):
        assert fn_tok in main_js, f"Missing main.js solver UX wiring: {fn_tok}"
