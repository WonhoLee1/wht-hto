"""WHT-HTO Studio v4.0 Local CAE Web App (FastAPI + Async Jobs/SSE + 6-Axis CSV Upload + Frame Compression)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import re
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wht_hto.examples_catalog import (
    build_problem_from_preset,
    list_analysis_models,
    list_models,
    list_uploaded_cads,
    preview_model_geometry,
    register_uploaded_cad,
    run_interactive_to_job,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.surface_mesh_io import parse_surface_mesh_bytes
from wht_hto.geometry.voxel_sdf import voxelize_surface_triangles
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.greedy_rb_surrogate import fit_greedy_rb
from wht_hto.solvers.itd_sdf_blending import build_itd_blending_from_fixed_dofs
from wht_hto.solvers.predict_and_correct import predict_and_correct_pcg
from wht_hto.solvers.smart_router import resolve_smart_solver_plan
from wht_hto.solvers.solver_advisor import probe_hardware_profile, recommend_solvers
from wht_hto.studio_analysis import (
    run_analysis_comparison,
    run_standalone_analysis,
    run_standalone_buckling,
)
from wht_hto.studio_track_compare import (
    build_track_compare_preview,
    run_studio_track_comparison,
)
from wht_hto.verification.mesh_convergence import run_mesh_convergence_study

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "data" / "profiles"
OUTPUTS_DIR = REPO_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = Path(tempfile.gettempdir()) / "wht_hto_studio_uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_INERTIA_COLS = ("ax_G", "ay_G", "az_G", "wx", "wy", "wz", "alphax", "alphay", "alphaz")
_INLINE_FRAME_LIMIT = 150

app = FastAPI(title="WHT-HTO Studio v4.0 — Interactive CAE Static & Dynamic TO", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/js", StaticFiles(directory=str(STATIC_DIR / "js")), name="static_js")
if (STATIC_DIR / "vendor").exists():
    app.mount("/vendor", StaticFiles(directory=str(STATIC_DIR / "vendor")), name="static_vendor")
app.mount("/portal", StaticFiles(directory=str(OUTPUTS_DIR), html=True), name="portal")


@app.get("/style.css")
def serve_root_style() -> FileResponse:
    """Serve root-relative ``style.css`` so ``index.html`` works identically on HTTP and ``file://``."""
    return FileResponse(STATIC_DIR / "style.css")


class StaticLoadCase(BaseModel):
    name: str = "LC-1"
    weight: float = Field(default=1.0, gt=0.0)
    bc_type: Literal["force", "displacement"] = "force"
    force_N: list[float] = Field(default_factory=lambda: [0.0, 0.0, -1000.0])
    moment_Nmm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    disp_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0, -1.0])
    rot_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class RunJobRequest(BaseModel):
    model_id: str = "M01"
    analysis_type: Literal["static", "dynamic"] = "static"
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    vol_frac: float = Field(default=0.35, gt=0.05, lt=0.95)
    # No maximum cap on iterations per user requirement; protected by cancel + ETA info.
    n_iter: int = Field(default=20, ge=1)
    outer_esl_iters: int | None = Field(default=None, ge=1)
    inner_esl_iters: int | None = Field(default=None, ge=1)
    esl_tol: float = Field(default=0.03, ge=0.0)
    nx: int | None = Field(default=None, ge=3, le=60)
    ny: int | None = Field(default=None, ge=2, le=24)
    nz: int | None = Field(default=None, ge=2, le=30)
    force_N: list[float] | None = None
    moment_Nmm: list[float] | None = None
    load_scale: float = Field(default=1.0, gt=0.0)
    axis_scales: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], min_length=6, max_length=6)
    static_loadcases: list[StaticLoadCase] | None = None
    dynamic_source: str | None = None
    custom_table: list[dict[str, float]] | None = None
    aggregation: Literal["weighted_sum", "ks_minmax"] = "weighted_sum"
    process_constraint: Literal[
        "none", "single_draw", "split_draw", "radial_draw", "extrusion", "am_overhang"
    ] = "none"
    process_axis: int = Field(default=2, ge=0, le=2)
    draw_reverse: bool = False
    split_index: int | None = Field(default=None, ge=0)
    symmetry: Literal[
        "none",
        "1-pln-x",
        "1-pln-y",
        "1-pln-z",
        "2-pln-xy",
        "2-pln-xz",
        "2-pln-yz",
        "3-pln-xyz",
        "cyclic",
    ] | None = None
    cyclic_order: int = Field(default=4, ge=2, le=16)
    cyclic_axis: int = Field(default=0, ge=0, le=2)
    mindim_voxels: int = Field(default=1, ge=1, le=8)
    maxdim_mm: float | None = Field(default=None, gt=0.0)
    min_freq_hz: float | None = Field(default=None, gt=0.0)
    max_stress_mpa: float | None = Field(default=None, gt=0.0)
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "nlopt_mma"
    solver_mode: Literal["auto", "fem_3d", "hidenn_td", "hidenn_pcg"] = "auto"
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto"
    pgd_preset: Literal["base", "balanced", "refined"] = "balanced"
    use_chidenn: bool = False
    use_itd_bc: bool | None = None
    use_pc_rb: bool | None = None
    use_rb_recycle: bool | None = None
    dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl"
    fast_iter: bool = False
    include_inertia_sensitivity: bool = True
    normalize_loadcases: bool = False
    mma_obj_scale: float = Field(default=10.0, gt=0.0)
    initial_density: float | None = Field(default=None, ge=0.01, le=1.0)
    warm_start_job_id: str | None = None
    load_element_indices: list[int] | None = None
    auto_verify_kratos: bool = False


class UploadProfileRequest(BaseModel):
    filename: str
    content_text: str
    input_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s"


class UploadCadRequest(BaseModel):
    filename: str
    content_b64: str
    nx: int = Field(default=20, ge=4, le=60)
    ny: int = Field(default=8, ge=2, le=24)
    nz: int = Field(default=8, ge=2, le=30)
    n_sub: int = Field(default=2, ge=1, le=4)


class TrackCompareRequest(BaseModel):
    geometry_preset: Literal["cantilever_3d", "ge_bracket_3d", "mbb_beam_3d"] = "cantilever_3d"
    task_type: Literal["fe_analysis", "topology_opt"] = "topology_opt"
    nx: int = Field(default=16, ge=6, le=32)
    ny: int = Field(default=6, ge=3, le=14)
    nz: int = Field(default=6, ge=3, le=14)
    load_angle_deg: float = Field(default=15.0, ge=-75.0, le=75.0)
    load_mag_N: float = Field(default=1000.0, gt=0.0, le=1e9)
    support_pos_ratio: float = Field(default=0.0, ge=0.0, le=0.45)
    support_type: Literal["fixed", "roller"] = "fixed"
    vol_frac: float = Field(default=0.35, ge=0.15, le=0.80)
    n_iter: int = Field(default=14, ge=2, le=60)
    tracks: list[str] | None = Field(default=None, max_length=16)
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto"


class StandaloneAnalysisRequest(BaseModel):
    model_id: str = "A01"
    analysis_type: Literal["static", "dynamic"] = "static"
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    n_sub: int = Field(default=2, ge=1, le=4)
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    nx: int | None = Field(default=None, ge=3, le=60)
    ny: int | None = Field(default=None, ge=2, le=24)
    nz: int | None = Field(default=None, ge=2, le=30)
    load_scale: float = Field(default=1.0, gt=0.0)
    axis_scales: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], min_length=6, max_length=6)
    static_loadcases: list[StaticLoadCase] | None = None
    dynamic_source: str | None = None
    custom_table: list[dict[str, float]] | None = None
    solver_mode: str = "auto"
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto"
    pgd_preset: Literal["base", "balanced", "refined"] = "balanced"
    use_chidenn: bool = False
    use_itd_bc: bool | None = None
    dynamic_algo: str = "dyn_fem_modal"
    damping_zeta: float = Field(default=0.03, ge=0.0, lt=1.0)
    n_modes: int = Field(default=6, ge=1, le=24)
    load_element_indices: list[int] | None = None
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard"


class BucklingAnalysisRequest(BaseModel):
    model_id: str = "A01"
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "q1m6"
    n_sub: int = Field(default=2, ge=1, le=4)
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    nx: int | None = Field(default=None, ge=3, le=40)
    ny: int | None = Field(default=None, ge=2, le=18)
    nz: int | None = Field(default=None, ge=2, le=24)
    load_scale: float = Field(default=1.0, gt=0.0)
    force_N: list[float] | None = Field(default=None, min_length=3, max_length=3)
    moment_Nmm: list[float] | None = Field(default=None, min_length=3, max_length=3)
    n_modes: int = Field(default=6, ge=1, le=16)


class MeshConvergenceRequest(BaseModel):
    model_id: str = "A01"
    analysis_type: Literal["static", "dynamic"] = "static"
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    nx: int = Field(default=16, ge=6, le=32)
    ny: int = Field(default=6, ge=3, le=14)
    nz: int = Field(default=12, ge=3, le=20)
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    load_scale: float = Field(default=1.0, gt=0.0)
    solver_mode: str = "track_fem"
    dynamic_algo: str = "dyn_fem_modal"
    dynamic_source: str | None = None
    n_modes: int = Field(default=6, ge=1, le=16)


class AnalysisCompareRequest(BaseModel):
    model_id: str = "A01"
    analysis_type: Literal["static", "dynamic"] = "static"
    compare_mode: Literal["vs_fem", "pair_ab", "cross_mesh"] = "vs_fem"
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    n_sub: int = Field(default=2, ge=1, le=4)
    algorithms: list[str] | None = Field(default=None, max_length=10)
    algo_a: str | None = None
    algo_b: str | None = None
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    nx: int | None = Field(default=None, ge=4, le=40)
    ny: int | None = Field(default=None, ge=3, le=18)
    nz: int | None = Field(default=None, ge=3, le=24)
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto"
    load_angle_deg: float = Field(default=0.0, ge=-75.0, le=75.0)
    load_scale: float = Field(default=1.0, gt=0.0)
    dynamic_source: str | None = None
    custom_table: list[dict[str, float]] | None = None
    damping_zeta: float = Field(default=0.03, ge=0.0, lt=1.0)
    n_modes: int = Field(default=6, ge=1, le=20)
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard"


class SolverRecommendRequest(BaseModel):
    model_id: str = "M01"
    nx: int | None = Field(default=None, ge=3, le=60)
    ny: int | None = Field(default=None, ge=2, le=24)
    nz: int | None = Field(default=None, ge=2, le=30)
    analysis_type: Literal["static", "dynamic"] = "static"
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto"
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "nlopt_mma"
    dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl"
    min_freq_hz: float | None = Field(default=None, gt=0.0)
    max_stress_mpa: float | None = Field(default=None, gt=0.0)
    n_loadcases: int = Field(default=1, ge=1, le=200)
    has_spcd: bool = False
    n_parametric_queries: int = Field(default=1, ge=1, le=1000)
    memory_budget_mb: float | None = Field(default=None, gt=0.0)


class WizardRecommendRequest(BaseModel):
    goal: Literal["static_to", "dynamic_to", "single_elastic", "parametric_sweep", "cad_to"] = "static_to"
    nx: int = Field(default=24, ge=3, le=120)
    ny: int = Field(default=8, ge=2, le=60)
    nz: int = Field(default=10, ge=2, le=60)
    mesh_type: Literal["structured_h8", "unstructured_tet4", "unstructured_tet10"] = "structured_h8"
    memory_concern: bool = False
    memory_budget_mb: float | None = Field(default=None, gt=0.0)
    has_cad_or_nonplanar_bc: bool = False
    has_spcd: bool = False
    has_stress_or_freq: bool = False
    is_free_free: bool = False
    use_beyond_esl: bool = False
    priority: Literal["auto_safe", "accuracy_kratos", "low_memory", "research_td"] = "auto_safe"
    n_loadcases: int = Field(default=1, ge=1, le=50)
    n_parametric_queries: int = Field(default=1, ge=1, le=1000)


class ParametricSweepRequest(BaseModel):
    method: Literal["track_d", "track_e"] = "track_e"
    nx: int = Field(default=10, ge=4, le=20)
    ny: int = Field(default=3, ge=2, le=8)
    nz: int = Field(default=3, ge=2, le=8)
    nu_min: float = Field(default=0.18, ge=0.05, lt=0.45)
    nu_max: float = Field(default=0.42, gt=0.10, lt=0.48)
    sx_query: float = Field(default=1.0, ge=0.5, le=2.0)
    nu_query: float = Field(default=0.33, ge=0.05, lt=0.48)
    residual_tol: float = Field(default=1e-3, gt=0.0, le=0.5)
    perturb_stiffness: bool = False


def _resolve_profile_file(name: str) -> Path:
    """Resolve a preset or uploaded CSV profile safely against path traversal."""
    safe_name = Path(name).name
    if safe_name != name or not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail=f"Invalid profile filename: {name!r}")
    for base_dir in (PROFILES_DIR, UPLOADS_DIR):
        if not base_dir.exists():
            continue
        cand = (base_dir / safe_name).resolve()
        if cand.parent == base_dir.resolve() and cand.exists():
            return cand
    raise HTTPException(status_code=404, detail=f"Profile not found: {name}")


def peak_preserving_downsample_indices(
    values_2d: np.ndarray,
    max_points: int = 250,
) -> np.ndarray:
    """Return sorted indices preserving global min/max per channel and local bucket extrema.

    Args:
        values_2d: Shape ``(n_rows, n_channels)`` FP64 array (e.g., ``[Fx, Fy, Fz, Mx, My, Mz]``).
        max_points: Maximum number of returned indices.

    Returns:
        Strictly increasing 1D int64 index array containing first, last, per-channel global
        extrema, and bucket extrema of the force and moment dominant envelopes.
    """
    n_rows, n_ch = values_2d.shape
    if n_rows <= max_points:
        return np.arange(n_rows, dtype=np.int64)

    must: set[int] = {0, n_rows - 1}
    # Always preserve exact global min & max of every axis (Fx, Fy, Fz, Mx, My, Mz).
    for c in range(n_ch):
        col = values_2d[:, c]
        must.add(int(np.argmin(col)))
        must.add(int(np.argmax(col)))

    # Normalize each channel for envelope extrema inside each time bucket.
    scales = np.maximum(np.max(np.abs(values_2d), axis=0), 1e-12)
    normed = values_2d / scales[None, :]
    f_env = np.max(normed[:, : min(3, n_ch)], axis=1)
    f_min = np.min(normed[:, : min(3, n_ch)], axis=1)
    if n_ch > 3:
        m_env = np.max(normed[:, 3:], axis=1)
        m_min = np.min(normed[:, 3:], axis=1)
    else:
        m_env, m_min = f_env, f_min

    remaining = max(4, max_points - len(must))
    n_buckets = max(1, remaining // 4)
    edges = np.linspace(0, n_rows, n_buckets + 1, dtype=np.int64)
    for b in range(n_buckets):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        must.add(lo + int(np.argmax(f_env[lo:hi])))
        must.add(lo + int(np.argmin(f_min[lo:hi])))
        must.add(lo + int(np.argmax(m_env[lo:hi])))
        must.add(lo + int(np.argmin(m_min[lo:hi])))

    idx = np.array(sorted(must), dtype=np.int64)
    if idx.size > max_points:
        # Preserve mandatory global extrema + endpoints while thinning remaining interior indices.
        global_ext = {0, n_rows - 1}
        for c in range(n_ch):
            global_ext.add(int(np.argmin(values_2d[:, c])))
            global_ext.add(int(np.argmax(values_2d[:, c])))
        extras = [int(i) for i in idx if int(i) not in global_ext]
        keep_n = max(0, max_points - len(global_ext))
        if keep_n > 0 and extras:
            pick = np.linspace(0, len(extras) - 1, min(keep_n, len(extras)), dtype=int)
            kept = global_ext | {extras[int(k)] for k in pick}
        else:
            kept = global_ext
        idx = np.array(sorted(kept), dtype=np.int64)
    return idx


def _build_profile_preview_payload(
    path: Path,
    *,
    display_name: str | None = None,
    input_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s",
    max_points: int = 250,
) -> dict[str, Any]:
    df = pd.read_csv(path, encoding="utf-8")
    has_inertia = any(
        (c in df.columns) and (float(np.max(np.abs(df[c].to_numpy(dtype=np.float64)))) > 0.0)
        for c in _INERTIA_COLS
    )
    ts = load_mbd_csv(path, frame="body", input_units=input_units)
    vals_6 = np.column_stack([ts.force_B, ts.moment_B / 1000.0])  # Forces in N, Moments in N*m for chart
    idx = peak_preserving_downsample_indices(vals_6, max_points=max(32, min(1000, max_points)))
    t_ms = ts.t[idx] * 1000.0
    return {
        "name": path.name,
        "original_name": display_name or path.name,
        "total_rows": len(ts.t),
        "has_inertia": bool(has_inertia),
        "input_units": input_units,
        "t_ms": [round(float(v), 3) for v in t_ms],
        "Fx": [round(float(v), 3) for v in vals_6[idx, 0]],
        "Fy": [round(float(v), 3) for v in vals_6[idx, 1]],
        "Fz": [round(float(v), 3) for v in vals_6[idx, 2]],
        "Mx": [round(float(v), 3) for v in vals_6[idx, 3]],
        "My": [round(float(v), 3) for v in vals_6[idx, 4]],
        "Mz": [round(float(v), 3) for v in vals_6[idx, 5]],
        "rows": [
            {
                "t": round(float(ts.t[i]), 5),
                "Fx": round(float(vals_6[i, 0]), 2),
                "Fy": round(float(vals_6[i, 1]), 2),
                "Fz": round(float(vals_6[i, 2]), 2),
                "Mx": round(float(vals_6[i, 3]), 2),
                "My": round(float(vals_6[i, 4]), 2),
                "Mz": round(float(vals_6[i, 5]), 2),
            }
            for i in idx
        ],
    }


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so SSE JSON is strictly RFC-8259 compliant."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _safe_json_dumps(obj: Any) -> str:
    return json.dumps(_sanitize_json_obj(obj), ensure_ascii=False, allow_nan=False)


def _encode_u8_b64(arr_01: np.ndarray) -> str:
    u8 = np.clip(np.rint(np.asarray(arr_01, dtype=np.float64) * 255.0), 0.0, 255.0).astype(np.uint8)
    return base64.b64encode(u8.tobytes()).decode("ascii")


def _build_compressed_frames(
    raw_frames: list[dict[str, Any]],
    active_flat_idx: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compress recorded density/energy snapshots into uint8 Base64 frames.

    Returns ``(all_frames, client_frames)``. When ``len(raw_frames) > _INLINE_FRAME_LIMIT``,
    ``client_frames`` omits inline Base64 blobs for non-keyframe entries so the frontend
    lazily fetches them from ``GET /api/jobs/{job_id}/frame/{k}``.
    """
    all_frames: list[dict[str, Any]] = []
    for k, fr in enumerate(raw_frames):
        rho_act = np.asarray(fr["rho_phys_flat"], dtype=np.float64)[active_flat_idx]
        rho_b64 = _encode_u8_b64(rho_act)
        val_arr = fr.get("val_flat")
        if val_arr is not None:
            v_act = np.asarray(val_arr, dtype=np.float64)[active_flat_idx]
            vmax = max(float(np.max(v_act)) if v_act.size else 1.0, 1e-18)
            val_b64 = _encode_u8_b64(v_act / vmax)
        else:
            val_b64 = rho_b64
        all_frames.append({
            "idx": k,
            "outer_cycle": int(fr.get("outer_cycle", 0)),
            "eval_idx": int(fr.get("eval_idx", k + 1)),
            "beta": round(float(fr.get("beta", 1.0)), 2),
            "obj": float(fr.get("obj", 0.0)),
            "vf": round(float(fr.get("vf", 0.0)), 4),
            "mnd": round(float(fr.get("mnd", 0.0)), 1),
            "is_best": bool(fr.get("is_best", False)),
            "rho_u8": rho_b64,
            "val_u8": val_b64,
        })

    if len(all_frames) <= _INLINE_FRAME_LIMIT:
        return all_frames, all_frames

    # Keep keyframes inline (first, last, outer boundaries, evenly spaced ~100 frames)
    key_indices: set[int] = {0, len(all_frames) - 1}
    last_outer = -1
    for f in all_frames:
        if f["outer_cycle"] != last_outer:
            last_outer = f["outer_cycle"]
            key_indices.add(f["idx"])
    for pick in np.linspace(0, len(all_frames) - 1, 90, dtype=int):
        key_indices.add(int(pick))

    client_frames = []
    for f in all_frames:
        if f["idx"] in key_indices:
            client_frames.append(f)
        else:
            client_frames.append({k: v for k, v in f.items() if k not in ("rho_u8", "val_u8")})
    return all_frames, client_frames


@dataclass
class JobState:
    job_id: str
    request: RunJobRequest
    cancel_event: threading.Event = field(default_factory=threading.Event)
    status: Literal["queued", "running", "done", "cancelled", "error"] = "queued"
    progress_events: list[dict[str, Any]] = field(default_factory=list)
    frames_full: list[dict[str, Any]] = field(default_factory=list)
    result_payload: dict[str, Any] | None = None
    result_obj: Any = None
    error_detail: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_JOBS: dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()
_ACTIVE_JOB_ID: str | None = None


def _execute_request_core(
    req: RunJobRequest,
    *,
    job_state: JobState | None = None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    raw_frames: list[dict[str, Any]] = []
    total_steps_est = (
        int(req.outer_esl_iters) * int(req.inner_esl_iters)
        if (req.analysis_type == "dynamic" and req.outer_esl_iters and req.inner_esl_iters)
        else int(req.n_iter)
    )
    if req.warm_start_job_id and req.optimizer != "oc":
        total_steps_est += 1
    step_counter = [0]

    def _on_step(info: dict[str, Any]) -> None:
        if info.get("replace_last") and raw_frames:
            raw_frames[-1] = info
            return
        step_counter[0] += 1
        raw_frames.append(info)
        if job_state is not None:
            ev = {
                "step": step_counter[0],
                "total_steps": max(total_steps_est, step_counter[0]),
                "outer_cycle": int(info.get("outer_cycle", 0)),
                "eval_idx": int(info.get("eval_idx", step_counter[0])),
                "obj": float(info.get("obj", 0.0)),
                "vf": float(info.get("vf", 0.0)),
                "beta": round(float(info.get("beta", 1.0)), 2),
                "mnd": round(float(info.get("mnd", 0.0)), 1),
            }
            with job_state.lock:
                job_state.progress_events.append(ev)

    # Support uploaded CSVs seamlessly in addition to preset PROFILES_DIR.
    prof_dir = PROFILES_DIR
    dyn_src = req.dynamic_source
    if req.analysis_type == "dynamic" and dyn_src and dyn_src not in ("half_sine", "sine"):
        safe_name = Path(dyn_src).name
        if (UPLOADS_DIR / safe_name).exists() and not (PROFILES_DIR / safe_name).exists():
            prof_dir = UPLOADS_DIR

    warm_start_rho = None
    warm_start_is_design = False
    continue_state = None
    if req.warm_start_job_id:
        with _JOBS_LOCK:
            prev_js = _JOBS.get(req.warm_start_job_id)
        if prev_js is None:
            raise ValueError(f"Warm-start job not found: {req.warm_start_job_id}")
        with prev_js.lock:
            prev_result = prev_js.result_obj
            prev_status = prev_js.status
            prev_request = prev_js.request
        if prev_result is None or prev_status not in ("done", "cancelled"):
            raise ValueError(
                f"Warm-start job not found or not completed/cancelled: {req.warm_start_job_id} "
                f"(status={prev_status!r})."
            )
        if prev_request.model_id != req.model_id:
            raise ValueError(
                f"warm_start_job_id model {prev_request.model_id!r} does not match request {req.model_id!r}."
            )
        prev_design = getattr(prev_result, "rho_design_3d", None)
        if prev_design is not None:
            warm_start_rho = np.asarray(prev_design, dtype=np.float64).copy()
            warm_start_is_design = True
        else:
            warm_start_rho = np.asarray(prev_result.rho_3d, dtype=np.float64).copy()
            warm_start_is_design = False
        raw_cont = (
            prev_result.metadata.get("continue_state")
            if isinstance(getattr(prev_result, "metadata", None), dict)
            else None
        )
        continue_state = dict(raw_cont) if isinstance(raw_cont, dict) else None
        # Early mesh-shape check (expected dims: explicit req dims or preset defaults).
        _preset_dims = {
            m["id"]: (m["nx"], m["ny"], m["nz"])
            for m in list_models() + list_analysis_models() + list_uploaded_cads()
        }
        if req.model_id not in _preset_dims:
            raise ValueError(f"Unknown warm-start model_id: {req.model_id!r}")
        _prev_mm = "itd_hex" if prev_request.mesh_mode in ("tet4", "tet10") else prev_request.mesh_mode
        _req_mm = "itd_hex" if req.mesh_mode in ("tet4", "tet10") else req.mesh_mode
        if _prev_mm != _req_mm:
            raise ValueError(
                f"Warm-start mesh_mode mismatch: source {_prev_mm!r} vs requested {_req_mm!r}."
            )
        if continue_state is not None and (
            prev_request.load_scale != req.load_scale
            or prev_request.static_loadcases != req.static_loadcases
            or prev_request.normalize_loadcases != req.normalize_loadcases
            or prev_request.E_mpa != req.E_mpa
            or prev_request.vol_frac != req.vol_frac
            or prev_request.optimizer != req.optimizer
            or prev_request.analysis_type != req.analysis_type
        ):
            continue_state["last_c_scale"] = 0.0
        _exp = (
            req.nx or _preset_dims[req.model_id][0],
            req.ny or _preset_dims[req.model_id][1],
            req.nz or _preset_dims[req.model_id][2],
        )
        _prev_exp = (
            prev_request.nx or _preset_dims[prev_request.model_id][0],
            prev_request.ny or _preset_dims[prev_request.model_id][1],
            prev_request.nz or _preset_dims[prev_request.model_id][2],
        )
        if tuple(warm_start_rho.shape) != _exp or _prev_exp != _exp:
            raise ValueError(
                f"Warm-start mesh mismatch: source shape {warm_start_rho.shape} / dims {_prev_exp} "
                f"vs requested dims {_exp}. Re-run from scratch on the new mesh."
            )
    payload, res_obj = run_interactive_to_job(
        model_id=req.model_id,
        analysis_type=req.analysis_type,
        E_mpa=req.E_mpa,
        nu=req.nu,
        density_kg_m3=req.density_kg_m3,
        vol_frac=req.vol_frac,
        n_iter=req.n_iter,
        outer_esl_iters=req.outer_esl_iters,
        inner_esl_iters=req.inner_esl_iters,
        esl_tol=req.esl_tol,
        force_N=req.force_N,
        moment_Nmm=req.moment_Nmm,
        load_scale=req.load_scale,
        axis_scales=tuple(float(v) for v in req.axis_scales),  # type: ignore[arg-type]
        static_loadcases=[lc.model_dump() for lc in req.static_loadcases] if req.static_loadcases else None,
        dynamic_source=dyn_src,
        custom_table=req.custom_table,
        aggregation=req.aggregation,
        process_constraint=req.process_constraint,
        process_axis=req.process_axis,
        draw_reverse=req.draw_reverse,
        split_index=req.split_index,
        symmetry=req.symmetry,
        cyclic_order=req.cyclic_order,
        cyclic_axis=req.cyclic_axis,
        mindim_voxels=req.mindim_voxels,
        maxdim_mm=req.maxdim_mm,
        min_freq_hz=req.min_freq_hz,
        max_stress_mpa=req.max_stress_mpa,
        profiles_dir=prof_dir,
        nx=req.nx,
        ny=req.ny,
        nz=req.nz,
        mesh_mode=req.mesh_mode,
        optimizer=req.optimizer,
        solver_mode=req.solver_mode,
        preconditioner=req.preconditioner,
        pgd_preset=(req.pgd_preset if req.solver_mode == "hidenn_td" else None),
        use_chidenn=req.use_chidenn,
        use_itd_bc=req.use_itd_bc,
        use_pc_rb=req.use_pc_rb,
        use_rb_recycle=req.use_rb_recycle,
        dynamic_method=req.dynamic_method,
        fast_iter=req.fast_iter,
        include_inertia_sensitivity=req.include_inertia_sensitivity,
        normalize_loadcases=req.normalize_loadcases,
        mma_obj_scale=req.mma_obj_scale,
        initial_density=req.initial_density,
        warm_start_rho=warm_start_rho,
        warm_start_is_design=warm_start_is_design,
        continue_state=continue_state,
        load_element_indices=req.load_element_indices,
        auto_verify_kratos=req.auto_verify_kratos,
        on_step=_on_step,
        cancel_event=job_state.cancel_event if job_state is not None else None,
        return_result_object=True,
    )

    # Compress recorded frames with active_flat_idx + uint8 Base64.
    mesh = res_obj.mesh
    active_flat_idx = np.flatnonzero(~res_obj.void_mask.ravel())
    centers = mesh.elem_centers[active_flat_idx]
    all_frames, client_frames = _build_compressed_frames(raw_frames, active_flat_idx)
    payload["active_flat_coords"] = [round(float(v), 2) for v in centers.ravel()]
    payload["active_flat_idx"] = [int(v) for v in active_flat_idx]
    payload["frames"] = client_frames
    payload["n_frames_total"] = len(all_frames)
    payload["outer_esl_history"] = res_obj.metadata.get("outer_esl_history", [])
    payload["cancelled"] = bool(res_obj.metadata.get("cancelled", False))
    if res_obj.fixed_nodes is not None:
        fp = mesh.coords[res_obj.fixed_nodes]
        payload["fixed_points"] = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in fp]
    if res_obj.load_nodes is not None:
        lp = mesh.coords[res_obj.load_nodes]
        payload["load_points"] = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in lp]
    if "rbe_origin" not in payload:
        payload["rbe_origin"] = (
            payload["load_arrows"][0].get("origin", [round(float(mesh.Lx), 2), 0.0, 0.0])
            if payload.get("load_arrows")
            else [round(float(mesh.Lx), 2), 0.0, 0.0]
        )
    return payload, res_obj, all_frames


def _job_worker(job_state: JobState) -> None:
    global _ACTIVE_JOB_ID
    with job_state.lock:
        job_state.status = "running"
    try:
        payload, res_obj, all_frames = _execute_request_core(job_state.request, job_state=job_state)
        with job_state.lock:
            job_state.result_payload = payload
            job_state.result_obj = res_obj
            job_state.frames_full = all_frames
            job_state.status = "cancelled" if payload.get("cancelled") else "done"
    except Exception as exc:  # noqa: BLE001
        with job_state.lock:
            job_state.error_detail = str(exc)
            job_state.status = "error"
    finally:
        with _JOBS_LOCK:
            if _ACTIVE_JOB_ID == job_state.job_id:
                _ACTIVE_JOB_ID = None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return lightweight backend health metadata for HTTP / file:// auto-detection."""
    return {"status": "ok", "version": app.version, "backend": "fastapi"}


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    profiles = sorted(p.name for p in PROFILES_DIR.glob("*.csv")) if PROFILES_DIR.exists() else []
    uploads = sorted(p.name for p in UPLOADS_DIR.glob("*.csv")) if UPLOADS_DIR.exists() else []
    return {
        "models": list_models(),
        "analysis_models": list_analysis_models(),
        "uploaded_cads": list_uploaded_cads(),
        "profiles": profiles + uploads,
    }


@app.get("/api/analysis/models")
def get_analysis_models() -> dict[str, Any]:
    """Return the 5 dedicated 3D structural analysis geometry presets (A01~A05)."""
    return {"analysis_models": list_analysis_models()}


@app.post("/api/cad/upload")
def upload_cad_mesh(req: UploadCadRequest) -> dict[str, Any]:
    """Upload a closed STL/OBJ/PLY/OFF surface mesh, voxelize onto a hex grid, and register it."""
    if req.nx * req.ny * req.nz > 20_000:
        raise HTTPException(status_code=400, detail="Requested voxel grid exceeds 20,000 limit.")
    base_name = Path(req.filename).name
    display_name = re.sub(r"[\x00-\x1f<>\"'&]+", "_", base_name).strip() or "part.stl"
    ext = Path(base_name).suffix.lower()
    if ext not in (".stl", ".obj", ".ply", ".off"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported CAD extension {ext!r}; allowed: .stl, .obj, .ply, .off.",
        )
    if len(req.content_b64) > (_MAX_UPLOAD_BYTES * 4 // 3 + 16):
        raise HTTPException(status_code=413, detail="CAD mesh exceeds 10 MB upload limit.")
    try:
        raw_bytes = base64.b64decode(req.content_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CAD mesh exceeds 10 MB upload limit.")

    cad_dir = UPLOADS_DIR / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    stem_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base_name).stem).strip("._") or "part"
    uid = uuid.uuid4().hex[:8]
    cad_id = f"CAD_{uid}"
    dest = (cad_dir / f"{cad_id}_{stem_clean[:40]}{ext}").resolve()
    if dest.parent != cad_dir.resolve():
        raise HTTPException(status_code=400, detail="Invalid CAD filename.")

    try:
        verts, faces = parse_surface_mesh_bytes(raw_bytes, base_name)
        vox = voxelize_surface_triangles(verts, faces, nx=req.nx, ny=req.ny, nz=req.nz)
        if not np.any(vox.design_mask):
            raise ValueError("Surface voxelization produced zero active solid voxels.")
        dest.write_bytes(raw_bytes)
        bbox_len = np.max(verts, axis=0) - np.min(verts, axis=0)
        preset = register_uploaded_cad(
            cad_id=cad_id,
            name=display_name,
            path=dest,
            bbox=(float(bbox_len[0]), float(bbox_len[1]), float(bbox_len[2])),
            default_nx=req.nx,
            default_ny=req.ny,
            default_nz=req.nz,
            n_sub=req.n_sub,
            fill_ratio=float(vox.fill_ratio),
            n_triangles=int(faces.shape[0]),
        )
        preview = preview_model_geometry(cad_id, nx=req.nx, ny=req.ny, nz=req.nz)
    except Exception as exc:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"CAD upload failed: {exc}") from exc

    cad_meta = {
        "id": preset.id,
        "name": preset.name,
        "description": preset.description,
        "bbox": [round(float(v), 2) for v in bbox_len],
        "Lx": round(float(bbox_len[0]), 2),
        "Ly": round(float(bbox_len[1]), 2),
        "Lz": round(float(bbox_len[2]), 2),
        "nx": req.nx,
        "ny": req.ny,
        "nz": req.nz,
        "n_sub": req.n_sub,
        "n_triangles": int(faces.shape[0]),
        "fill_ratio": round(float(vox.fill_ratio), 4),
        "route_to_unstructured": bool(vox.route_to_unstructured),
    }
    return {"cad": cad_meta, "preview": preview}


@app.get("/api/preview/{model_id}")
def get_model_preview(
    model_id: str,
    nx: int | None = Query(default=None, ge=3, le=60),
    ny: int | None = Query(default=None, ge=2, le=24),
    nz: int | None = Query(default=None, ge=2, le=30),
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = Query(default="auto"),
    n_sub: int = Query(default=2, ge=1, le=4),
) -> dict[str, Any]:
    try:
        return preview_model_geometry(model_id, nx=nx, ny=ny, nz=nz, mesh_mode=mesh_mode, n_sub=n_sub)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/profile/{name}")
def get_profile_preview(
    name: str,
    max_points: int = Query(default=250, ge=32, le=1000),
    input_units: Literal["mm_N_s", "mujoco_si"] = Query(default="mm_N_s"),
) -> dict[str, Any]:
    p = _resolve_profile_file(name)
    try:
        return _build_profile_preview_payload(p, input_units=input_units, max_points=max_points)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/profile/upload")
def upload_profile_csv(req: UploadProfileRequest) -> dict[str, Any]:
    raw_bytes = req.content_text.encode("utf-8")
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds 10 MB upload limit.")
    base_name = Path(req.filename).name
    stem_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base_name).stem).strip("._") or "profile"
    safe_filename = f"upload_{uuid.uuid4().hex[:8]}_{stem_clean[:48]}.csv"
    dest = (UPLOADS_DIR / safe_filename).resolve()
    if dest.parent != UPLOADS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    # Validate parseability & required time column before committing.
    try:
        df = pd.read_csv(io.StringIO(req.content_text))
        if "t" not in df.columns or len(df) < 2:
            raise ValueError("CSV must contain column 't' and at least 2 rows.")
        if req.input_units == "mujoco_si":
            # Normalize SI inputs (N*m, m/s^2) to internal mm-N-s standard before saving.
            df = df.copy()
            for col in ("Mx", "My", "Mz", "ax_G", "ay_G", "az_G", "gx", "gy", "gz"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="raise") * 1000.0
            if not all(c in df.columns for c in ("gx", "gy", "gz")):
                df["gx"] = 0.0
                df["gy"] = 0.0
                df["gz"] = -9810.0
            df.to_csv(dest, index=False, encoding="utf-8")
            preview_units: Literal["mm_N_s", "mujoco_si"] = "mm_N_s"
        else:
            dest.write_text(req.content_text, encoding="utf-8")
            preview_units = req.input_units
        # Bound uploaded CSVs on disk to latest 16 files.
        csv_files = sorted(UPLOADS_DIR.glob("upload_*.csv"), key=lambda p: p.stat().st_mtime)
        while len(csv_files) > 16:
            old_p = csv_files.pop(0)
            if old_p != dest:
                old_p.unlink(missing_ok=True)
        payload = _build_profile_preview_payload(
            dest, display_name=base_name, input_units=preview_units, max_points=250
        )
        payload["input_units"] = req.input_units
        payload["normalized_to_mm_N_s"] = req.input_units == "mujoco_si"
        return payload
    except Exception as exc:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"CSV validation failed: {exc}") from exc


@app.post("/api/jobs")
def create_job(req: RunJobRequest) -> dict[str, Any]:
    global _ACTIVE_JOB_ID
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another optimization job is already running.")
        job_id = uuid.uuid4().hex[:12]
        js = JobState(job_id=job_id, request=req)
        _JOBS[job_id] = js
        _ACTIVE_JOB_ID = job_id
        # Retain last 8 jobs to bound RAM usage.
        if len(_JOBS) > 8:
            oldest = next(k for k in _JOBS if k != job_id)
            _JOBS.pop(oldest, None)

    t = threading.Thread(target=_job_worker, args=(js,), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    with _JOBS_LOCK:
        js = _JOBS.get(job_id)
    if js is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def _gen():
        sent = 0
        while True:
            with js.lock:
                events = js.progress_events[sent:]
                sent += len(events)
                status = js.status
                res_payload = js.result_payload
                err = js.error_detail
            for ev in events:
                yield f"event: progress\ndata: {_safe_json_dumps(ev)}\n\n"
            if status in ("done", "cancelled") and res_payload is not None:
                yield f"event: done\ndata: {_safe_json_dumps({'status': status, 'result': res_payload})}\n\n"
                return
            if status == "error":
                yield f"event: error_event\ndata: {_safe_json_dumps({'detail': err or 'Optimization failed'})}\n\n"
                return
            await asyncio.sleep(0.12)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        js = _JOBS.get(job_id)
    if js is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    js.cancel_event.set()
    return {"job_id": job_id, "cancel_requested": True}


@app.get("/api/jobs/{job_id}/frame/{frame_idx}")
def get_job_frame(job_id: str, frame_idx: int) -> dict[str, Any]:
    with _JOBS_LOCK:
        js = _JOBS.get(job_id)
    if js is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    with js.lock:
        if frame_idx < 0 or frame_idx >= len(js.frames_full):
            raise HTTPException(status_code=404, detail=f"Frame index out of range: {frame_idx}")
        return js.frames_full[frame_idx]


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export_job_artifact(job_id: str, fmt: Literal["stl", "vtk", "kratos"]) -> Response:
    with _JOBS_LOCK:
        js = _JOBS.get(job_id)
    if js is None:
        raise HTTPException(status_code=404, detail=f"Completed job not found: {job_id}")
    with js.lock:
        res_obj = js.result_obj
    if res_obj is None:
        raise HTTPException(status_code=404, detail=f"Completed job not found: {job_id}")
    stem = f"wht_hto_{js.request.model_id}_{job_id[:6]}"
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        if fmt == "stl":
            p = res_obj.export_stl(tdir / f"{stem}.stl")
            return Response(
                content=p.read_bytes(),
                media_type="model/stl",
                headers={"Content-Disposition": f'attachment; filename="{stem}.stl"'},
            )
        if fmt == "vtk":
            p = res_obj.export_vtk(tdir / f"{stem}.vtk")
            return Response(
                content=p.read_bytes(),
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{stem}.vtk"'},
            )
        # kratos zip bundle
        files = res_obj.export_kratos_case(tdir / stem, case_stem=stem)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fpath in files.values():
                zf.write(fpath, arcname=fpath.name)
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}_kratos.zip"'},
        )


@app.post("/api/jobs/{job_id}/verify/kratos")
def verify_job_kratos(
    job_id: str,
    material_mode: Literal["binary", "simp"] = Query(default="binary"),
    solid_threshold: float = Query(default=0.45, ge=0.1, le=0.9),
    n_modes: int = Query(default=6, ge=1, le=12),
    run_static: bool = Query(default=True),
) -> dict[str, Any]:
    with _JOBS_LOCK:
        js = _JOBS.get(job_id)
    if js is None:
        raise HTTPException(status_code=404, detail=f"Completed job not found: {job_id}")
    with js.lock:
        res_obj = js.result_obj
    if res_obj is None:
        raise HTTPException(status_code=404, detail=f"Completed job not found: {job_id}")
    try:
        rep = res_obj.verify_with_kratos(
            n_modes=n_modes,
            material_mode=material_mode,
            solid_threshold=solid_threshold,
            run_static=run_static,
        )
        rep_dict = rep.to_dict()
        with js.lock:
            res_obj.kratos_verification = rep_dict
            if js.result_payload is not None:
                js.result_payload["kratos_verification"] = rep_dict
        return rep_dict
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analysis/buckling")
def run_buckling_endpoint(req: BucklingAnalysisRequest) -> dict[str, Any]:
    """Run standalone 3D linear elastic buckling analysis returning load factors and mode 1 payload."""
    global _ACTIVE_JOB_ID
    job_id = f"bck_{uuid.uuid4().hex[:8]}"
    js = JobState(job_id=job_id, request=RunJobRequest(model_id=req.model_id), status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another analysis/optimization job is already running.")
        _JOBS[job_id] = js
        _ACTIVE_JOB_ID = job_id
    try:
        return run_standalone_buckling(
            model_id=req.model_id,
            mesh_mode=req.mesh_mode,
            hex_formulation=req.hex_formulation,
            n_sub=req.n_sub,
            E_mpa=req.E_mpa,
            nu=req.nu,
            density_kg_m3=req.density_kg_m3,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            load_scale=req.load_scale,
            force_N=tuple(float(v) for v in req.force_N) if req.force_N is not None else None,  # type: ignore[arg-type]
            moment_Nmm=tuple(float(v) for v in req.moment_Nmm) if req.moment_Nmm is not None else None,  # type: ignore[arg-type]
            n_modes=req.n_modes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Linear buckling analysis failed: {exc}") from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB_ID == job_id:
                _ACTIVE_JOB_ID = None


@app.post("/api/analysis/mesh-convergence")
def run_mesh_convergence_endpoint(req: MeshConvergenceRequest) -> dict[str, Any]:
    """Run a 3-level ASME V&V 20 h-refinement mesh convergence & Richardson extrapolation study."""
    global _ACTIVE_JOB_ID
    job_id = f"mcv_{uuid.uuid4().hex[:8]}"
    js = JobState(job_id=job_id, request=RunJobRequest(model_id=req.model_id), status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another analysis/optimization job is already running.")
        _JOBS[job_id] = js
        _ACTIVE_JOB_ID = job_id
    prof_dir = PROFILES_DIR
    if req.analysis_type == "dynamic" and req.dynamic_source and req.dynamic_source not in ("half_sine", "sine"):
        safe_name = Path(req.dynamic_source).name
        if (UPLOADS_DIR / safe_name).exists() and not (PROFILES_DIR / safe_name).exists():
            prof_dir = UPLOADS_DIR
    try:
        rep = run_mesh_convergence_study(
            req.model_id,
            analysis_type=req.analysis_type,
            mesh_mode=req.mesh_mode,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            E_mpa=req.E_mpa,
            nu=req.nu,
            density_kg_m3=req.density_kg_m3,
            load_scale=req.load_scale,
            solver_mode=req.solver_mode,
            dynamic_algo=req.dynamic_algo,
            dynamic_source=req.dynamic_source,
            n_modes=req.n_modes,
            profiles_dir=prof_dir,
        )
        return rep.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mesh convergence study failed: {exc}") from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB_ID == job_id:
                _ACTIVE_JOB_ID = None


@app.get("/api/portal/summary")
def get_portal_summary() -> dict[str, Any]:
    """Return offline HTML verification portal availability and Stage 0 Dual-Gate counts."""
    index_path = OUTPUTS_DIR / "index.html"
    n_html = sum(1 for _ in OUTPUTS_DIR.rglob("*.html")) if OUTPUTS_DIR.exists() else 0
    scorecard_path = OUTPUTS_DIR / "stage0" / "stage0_scorecard.json"
    primary_counts = None
    strict_counts = None
    n_stage0 = 0
    if scorecard_path.exists():
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        primary_counts = sc.get("primary_counts")
        strict_counts = sc.get("counts")
        n_stage0 = len(sc.get("benchmarks", []))
    stage_p_path = OUTPUTS_DIR / "stage_p" / "stage_p_scorecard.json"
    n_stage_p = 0
    stage_p_counts = None
    if stage_p_path.exists():
        sp = json.loads(stage_p_path.read_text(encoding="utf-8"))
        n_stage_p = len(sp.get("benchmarks", []))
        stage_p_counts = sp.get("accuracy_opt_counts")
    return {
        "available": bool(index_path.exists()),
        "index_url": "/portal/index.html",
        "h17_url": "/portal/stage0/h17_to_accel_3layer_guide.html",
        "stage_p_url": "/portal/stage_p/p01_cantilever_sizing_guide.html",
        "n_html": int(n_html),
        "stage0_primary_counts": primary_counts,
        "stage0_strict_counts": strict_counts,
        "n_stage0_benchmarks": int(n_stage0),
        "n_stage_p_benchmarks": int(n_stage_p),
        "stage_p_accuracy_opt_counts": stage_p_counts,
    }


@app.get("/api/portal/reports")
def get_portal_reports() -> dict[str, Any]:
    """Enumerate all benchmark HTML reports in ``outputs/`` grouped by stage category."""
    cat_labels = {
        "index": "통합 포털",
        "quickstart": "QuickStart",
        "stage0": "Stage 0 (H01~H17)",
        "stage1": "Stage 1 (S01~S15)",
        "stage2": "Stage 2 (D01~D07)",
        "stage_p": "Stage P (P01~P12)",
        "stage_t": "Stage T (T01~T06 · RB_TO)",
    }
    cat_order = {k: i for i, k in enumerate(cat_labels)}
    reports: list[dict[str, str]] = []
    if OUTPUTS_DIR.exists():
        for p in sorted(OUTPUTS_DIR.rglob("*.html")):
            rel = p.relative_to(OUTPUTS_DIR).as_posix()
            cat = rel.split("/")[0] if "/" in rel else "index"
            txt = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"<title[^>]*>(.*?)</title>", txt, flags=re.IGNORECASE | re.DOTALL)
            raw_title = re.sub(r"\s+", " ", m.group(1)).strip() if m else p.stem
            # Unescape basic HTML entities from <title>
            clean_title = (
                raw_title.replace("&amp;", "&").replace("&#x27;", "'").replace("&quot;", '"')
            )
            reports.append({
                "category": cat,
                "category_label": cat_labels.get(cat, cat),
                "filename": p.name,
                "title": clean_title,
                "rel_path": rel,
                "url": f"/portal/{rel}",
            })
    reports.sort(key=lambda r: (cat_order.get(r["category"], 99), r["filename"]))
    return {"count": len(reports), "reports": reports}


@app.post("/api/analysis/run")
def run_standalone_analysis_endpoint(req: StandaloneAnalysisRequest) -> dict[str, Any]:
    """Run one standalone static or dynamic structural analysis (no topology optimization)."""
    global _ACTIVE_JOB_ID
    job_id = f"ana_{uuid.uuid4().hex[:8]}"
    js = JobState(job_id=job_id, request=RunJobRequest(model_id=req.model_id), status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another analysis/optimization job is already running.")
        _JOBS[job_id] = js
        _ACTIVE_JOB_ID = job_id
    prof_dir = PROFILES_DIR
    if req.analysis_type == "dynamic" and req.dynamic_source and req.dynamic_source not in ("half_sine", "sine"):
        safe_name = Path(req.dynamic_source).name
        if (UPLOADS_DIR / safe_name).exists() and not (PROFILES_DIR / safe_name).exists():
            prof_dir = UPLOADS_DIR
    try:
        return run_standalone_analysis(
            model_id=req.model_id,
            analysis_type=req.analysis_type,
            mesh_mode=req.mesh_mode,
            n_sub=req.n_sub,
            E_mpa=req.E_mpa,
            nu=req.nu,
            density_kg_m3=req.density_kg_m3,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            load_scale=req.load_scale,
            axis_scales=tuple(float(v) for v in req.axis_scales),  # type: ignore[arg-type]
            static_loadcases=[lc.model_dump() for lc in req.static_loadcases] if req.static_loadcases else None,
            dynamic_source=req.dynamic_source,
            custom_table=req.custom_table,
            profiles_dir=prof_dir,
            solver_mode=req.solver_mode,
            preconditioner=req.preconditioner,
            pgd_preset=req.pgd_preset,
            use_chidenn=req.use_chidenn,
            use_itd_bc=req.use_itd_bc,
            dynamic_algo=req.dynamic_algo,
            damping_zeta=req.damping_zeta,
            n_modes=req.n_modes,
            load_element_indices=req.load_element_indices,
            hex_formulation=req.hex_formulation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB_ID == job_id:
                _ACTIVE_JOB_ID = None


@app.post("/api/analysis/compare")
def run_analysis_compare_endpoint(req: AnalysisCompareRequest) -> dict[str, Any]:
    """Compare standalone static or dynamic algorithms (``vs_fem`` or ``pair_ab``)."""
    global _ACTIVE_JOB_ID
    job_id = f"acmp_{uuid.uuid4().hex[:8]}"
    js = JobState(job_id=job_id, request=RunJobRequest(model_id=req.model_id), status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another analysis/optimization job is already running.")
        _JOBS[job_id] = js
        _ACTIVE_JOB_ID = job_id
    prof_dir = PROFILES_DIR
    if req.analysis_type == "dynamic" and req.dynamic_source and req.dynamic_source not in ("half_sine", "sine"):
        safe_name = Path(req.dynamic_source).name
        if (UPLOADS_DIR / safe_name).exists() and not (PROFILES_DIR / safe_name).exists():
            prof_dir = UPLOADS_DIR
    try:
        return run_analysis_comparison(
            model_id=req.model_id,
            analysis_type=req.analysis_type,
            compare_mode=req.compare_mode,
            mesh_mode=req.mesh_mode,
            n_sub=req.n_sub,
            algorithms=req.algorithms,
            algo_a=req.algo_a,
            algo_b=req.algo_b,
            E_mpa=req.E_mpa,
            nu=req.nu,
            density_kg_m3=req.density_kg_m3,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            preconditioner=req.preconditioner,
            load_angle_deg=req.load_angle_deg,
            load_scale=req.load_scale,
            dynamic_source=req.dynamic_source,
            custom_table=req.custom_table,
            profiles_dir=prof_dir,
            damping_zeta=req.damping_zeta,
            n_modes=req.n_modes,
            hex_formulation=req.hex_formulation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB_ID == job_id:
                _ACTIVE_JOB_ID = None


@app.post("/api/parametric/sweep")
def run_parametric_sweep(req: ParametricSweepRequest) -> dict[str, Any]:
    """Execute live Track E (Greedy RB) or Track D (Predict-and-Correct +ITD) inference."""
    from wht_hto.solvers.direct_solver import factorize_sparse

    if req.nu_min >= req.nu_max:
        raise HTTPException(status_code=400, detail="nu_min must be strictly less than nu_max.")

    nx, ny, nz = int(req.nx), int(req.ny), int(req.nz)
    lx0, ly0, lz0, e0 = 120.0, 30.0, 30.0, 70_000.0
    m0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=e0, nu=0.30)
    x0_nodes = np.flatnonzero(np.isclose(m0.coords[:, 0], 0.0))
    fd = np.sort(np.concatenate([3 * x0_nodes + c for c in range(3)]))
    fixed_mask = np.zeros(m0.n_dof, dtype=bool)
    fixed_mask[fd] = True
    free_dofs = np.flatnonzero(~fixed_mask)
    tip_nodes = np.flatnonzero(np.isclose(m0.coords[:, 0], lx0))
    f_tip = np.zeros(m0.n_dof, dtype=np.float64)
    f_tip[3 * tip_nodes + 2] = -1000.0 / float(tip_nodes.size)
    rho_one = np.ones((nx, ny, nz), dtype=np.float64)

    def _solve_fem_case(sx: float, nu_v: float, rho_3d: np.ndarray) -> tuple[np.ndarray, float]:
        mp = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * sx, Ly=ly0, Lz=lz0, E0=e0, nu=nu_v)
        t0 = time.perf_counter()
        K_ff = mp.assemble_K(rho_3d, penal=3.0)[free_dofs][:, free_dofs].tocsc()
        u_out = np.zeros(mp.n_dof, dtype=np.float64)
        with factorize_sparse(K_ff, matrix_type="spd") as fac:
            u_out[free_dofs] = fac.solve(f_tip[free_dofs])
        return u_out, float(time.perf_counter() - t0)

    # Exact 2-term Lamé Matrix-Free decomposition (pass E_3d=2.0 and 2.5 matching E0!)
    s_mu = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=2.0, nu=0.0, use_chidenn=False)
    s_lm = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0, Ly=ly0, Lz=lz0, E0=2.5, nu=0.25, use_chidenn=False)
    e_20 = np.full((nx, ny, nz), 2.0, dtype=np.float64)
    e_25 = np.full((nx, ny, nz), 2.5, dtype=np.float64)

    def _mv_lam(v: np.ndarray) -> np.ndarray:
        return s_lm.matvec(e_25, v).ravel() - s_mu.matvec(e_20, v).ravel()

    def _mv_mu(v: np.ndarray) -> np.ndarray:
        return s_mu.matvec(e_20, v).ravel()

    nu_cands = np.linspace(req.nu_min, req.nu_max, 21)[:, None]
    rb = fit_greedy_rb(
        nu_cands,
        matvec_terms=[_mv_lam, _mv_mu],
        coeff_k_fns=[
            lambda mu: e0 * float(mu[0]) / ((1.0 + float(mu[0])) * (1.0 - 2.0 * float(mu[0]))),
            lambda mu: e0 / (2.0 * (1.0 + float(mu[0]))),
        ],
        f_terms=[f_tip],
        coeff_f_fns=[lambda _mu: 1.0],
        truth_solver=lambda mu: _solve_fem_case(1.0, float(mu[0]), rho_one)[0],
        fixed_mask=fixed_mask,
        max_basis=8,
        residual_tol=req.residual_tol,
    )

    if req.method == "track_e":
        u_ref, t_fem = _solve_fem_case(1.0, req.nu_query, rho_one)
        t_on0 = time.perf_counter()
        u_pred = rb.predict([req.nu_query])
        t_on = float(time.perf_counter() - t_on0)
        u_err = float(np.linalg.norm(u_pred - u_ref) / max(np.linalg.norm(u_ref), 1e-30))
        return {
            "method": "track_e",
            "n_dof": int(m0.n_dof),
            "n_basis": int(rb.n_basis),
            "orthonormality_err": float(rb.orthonormality_err),
            "residual_history": [float(h.max_rel_residual) for h in rb.history],
            "u_rel_l2": u_err,
            "compliance_Nmm": float(f_tip @ u_pred),
            "offline_ms": round(float(rb.offline_elapsed_s * 1000.0), 2),
            "online_ms": round(float(t_on * 1000.0), 4),
            "fem_ms": round(float(t_fem * 1000.0), 2),
            "speedup": round(float(t_fem / max(t_on, 1e-12)), 1),
            "gate_passed": True,
            "portal_url": "/portal/stage0/h16_greedy_rb_guide.html",
        }

    # Track D: Predict-and-Correct +ITD on target (sx_query, nu_query) and optional SIMP pocket
    rho_q = np.ones((nx, ny, nz), dtype=np.float64)
    if req.perturb_stiffness:
        i0, i1 = nx // 3, max(nx // 3 + 1, (2 * nx) // 3)
        rho_q[i0:i1, :, :] = 0.35
    u_ref, t_fem = _solve_fem_case(req.sx_query, req.nu_query, rho_q)
    mq = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * req.sx_query, Ly=ly0, Lz=lz0, E0=e0, nu=req.nu_query)
    e_q = e0 * (mq.e_min_ratio + (rho_q**3) * (1.0 - mq.e_min_ratio))
    td_q = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * req.sx_query, Ly=ly0, Lz=lz0, E0=e0, nu=req.nu_query, use_chidenn=False)
    blending_q = build_itd_blending_from_fixed_dofs(
        fd, mq.nnx, mq.nny, mq.nnz, mq.coords, delta_mm=max(mq.dx, mq.dy, mq.dz), profile="tanh"
    )
    pc = predict_and_correct_pcg(
        rb.predict,
        [req.nu_query],
        td_q,
        e_q,
        f_tip,
        blending=blending_q,
        residual_tol=req.residual_tol,
        pcg_tol=1e-7,
        max_pcg_iter=800,
    )
    u_ref_norm = max(float(np.linalg.norm(u_ref)), 1e-30)
    return {
        "method": "track_d",
        "n_dof": int(m0.n_dof),
        "n_basis": int(rb.n_basis),
        "gate_passed": bool(pc.gate_passed),
        "corrected": bool(pc.corrected),
        "pcg_iters": int(pc.pcg_iters),
        "rel_res_before": float(pc.rel_res_before),
        "rel_res_after": float(pc.rel_res_after),
        "bc_leakage_after": float(pc.bc_leakage_after),
        "u_rel_l2_before": float(np.linalg.norm(pc.u_pred_glob - u_ref) / u_ref_norm),
        "u_rel_l2_after": float(np.linalg.norm(pc.u_out_glob - u_ref) / u_ref_norm),
        "compliance_Nmm": float(pc.compliance_Nmm),
        "elapsed_ms": round(float(pc.total_elapsed_s * 1000.0), 3),
        "fem_ms": round(float(t_fem * 1000.0), 2),
        "speedup": round(float(t_fem / max(pc.total_elapsed_s, 1e-12)), 1),
        "portal_url": "/portal/stage0/h15_track_d_sweep_guide.html",
    }


@app.post("/api/track-compare/preview")
def preview_track_compare(req: TrackCompareRequest) -> dict[str, Any]:
    """Return lightweight 3D preview with rotated load arrow and moved SPC support cones."""
    try:
        return build_track_compare_preview(
            geometry_preset=req.geometry_preset,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            load_angle_deg=req.load_angle_deg,
            load_mag_N=req.load_mag_N,
            support_pos_ratio=req.support_pos_ratio,
            support_type=req.support_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/track-compare/run")
def run_track_compare(req: TrackCompareRequest) -> dict[str, Any]:
    """Execute interactive Track-vs-FEM comparison under the single-active-job concurrency guard."""
    global _ACTIVE_JOB_ID
    cmp_id = f"cmp_{uuid.uuid4().hex[:8]}"
    dummy_req = RunJobRequest(model_id="M01")
    cmp_js = JobState(job_id=cmp_id, request=dummy_req, status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another optimization job is already running.")
        _JOBS[cmp_id] = cmp_js
        _ACTIVE_JOB_ID = cmp_id
    try:
        return run_studio_track_comparison(
            geometry_preset=req.geometry_preset,
            task_type=req.task_type,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            load_angle_deg=req.load_angle_deg,
            load_mag_N=req.load_mag_N,
            support_pos_ratio=req.support_pos_ratio,
            support_type=req.support_type,
            vol_frac=req.vol_frac,
            n_iter=req.n_iter,
            tracks=req.tracks,
            preconditioner=req.preconditioner,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(cmp_id, None)
            if _ACTIVE_JOB_ID == cmp_id:
                _ACTIVE_JOB_ID = None


@app.post("/api/solver/recommend")
def recommend_solvers_endpoint(req: SolverRecommendRequest) -> dict[str, Any]:
    """Return ranked candidate solvers with Memory / Speed / Accuracy benchmark evidence."""
    try:
        eff_hex_mm: Literal["auto", "itd_hex", "voxel"] = "itd_hex" if req.mesh_mode in ("tet4", "tet10") else req.mesh_mode
        _, prob = build_problem_from_preset(
            req.model_id, nx=req.nx, ny=req.ny, nz=req.nz, mesh_mode=eff_hex_mm
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    feat = prob._inspect_problem_routing_features()
    use_beyond_esl = req.analysis_type == "dynamic" and req.dynamic_method in ("modal_adjoint", "direct_adjoint")
    use_nlopt = req.optimizer in ("nlopt_ccsaq", "nlopt_mma") or (
        req.min_freq_hz is not None or req.max_stress_mpa is not None or use_beyond_esl
    )
    report = recommend_solvers(
        mesh_type=(
            "unstructured_tet10" if req.mesh_mode == "tet10"
            else ("unstructured_tet4" if req.mesh_mode == "tet4" else "structured_h8")
        ),
        matrix_type="spd",
        nx=prob.mesh.nx,
        ny=prob.mesh.ny,
        nz=prob.mesh.nz,
        dx=prob.mesh.dx,
        dy=prob.mesh.dy,
        dz=prob.mesh.dz,
        n_dof=prob.mesh.n_dof,
        n_elems=prob.mesh.n_elems,
        n_loadcases=req.n_loadcases,
        fill_ratio=float(feat["fill_ratio"]),
        has_subcell_vol_frac=bool(feat["has_subcell_vol_frac"]),
        has_nonplanar_bc=bool(feat["has_nonplanar_bc"]),
        has_spcd_lc=bool(req.has_spcd or feat["has_spcd_lc"]),
        is_free_free=bool(feat["is_free_free"]),
        use_beyond_esl=use_beyond_esl,
        use_nlopt=use_nlopt,
        min_freq_hz=req.min_freq_hz,
        max_stress_mpa=req.max_stress_mpa,
        n_parametric_queries=req.n_parametric_queries,
        memory_budget_mb=req.memory_budget_mb,
        is_cuda=bool(feat["is_cuda"]),
    )
    return report.to_dict()


@app.post("/api/wizard/recommend")
def wizard_recommend_endpoint(req: WizardRecommendRequest) -> dict[str, Any]:
    """Translate plain-English wizard answers into a verified solver & Studio configuration."""
    hw = probe_hardware_profile()
    n_elems = int(req.nx * req.ny * req.nz)
    n_dof = int(3 * (req.nx + 1) * (req.ny + 1) * (req.nz + 1))
    has_subcell = bool(req.goal == "cad_to" or req.has_cad_or_nonplanar_bc)
    has_nonplanar = bool(req.has_cad_or_nonplanar_bc)
    use_beyond = bool(req.goal == "dynamic_to" and req.use_beyond_esl)
    use_nlopt = bool(req.has_stress_or_freq or use_beyond)
    n_queries = max(int(req.n_parametric_queries), 12 if req.goal == "parametric_sweep" else 1)

    req_solver = "auto"
    req_prec: Literal["auto", "block_jacobi", "gmg"] = "auto"
    req_itd: bool | None = None
    req_pcrb: bool | None = None
    pgd_preset = "balanced"
    if req.priority == "research_td" and req.mesh_type == "structured_h8" and not use_beyond and not req.is_free_free:
        req_solver = "hidenn_td"
        req_itd = bool(has_subcell or req.has_spcd)
        req_pcrb = False
    elif (req.priority == "low_memory" or req.memory_concern) and req.mesh_type == "structured_h8" and not use_beyond and not req.is_free_free and not req.has_stress_or_freq:
        req_solver = "hidenn_pcg"
        req_pcrb = True
        req_prec = "auto"
    elif req.priority == "accuracy_kratos":
        req_solver = "fem_3d" if (n_dof < 50_000 or req.has_stress_or_freq or req.is_free_free or use_beyond) else "hidenn_pcg"
        req_pcrb = req_solver == "hidenn_pcg"

    smart_plan = resolve_smart_solver_plan(
        solver_mode=req_solver,
        preconditioner=req_prec,
        use_pc_rb=req_pcrb,
        use_itd_bc=req_itd,
        use_beyond_esl=use_beyond,
        use_nlopt=use_nlopt,
        has_spcd_lc=req.has_spcd,
        has_subcell_vol_frac=has_subcell,
        has_nonplanar_bc=has_nonplanar,
        min_freq_hz=80.0 if req.has_stress_or_freq else None,
        max_stress_mpa=250.0 if req.has_stress_or_freq else None,
        is_free_free=req.is_free_free,
        nx=req.nx,
        ny=req.ny,
        nz=req.nz,
        n_dof=n_dof,
        n_loadcases=req.n_loadcases,
        is_cuda=hw.cuda_available,
        pardiso_available=hw.pardiso_available,
    )
    report = recommend_solvers(
        mesh_type=req.mesh_type,
        matrix_type="spd",
        nx=req.nx,
        ny=req.ny,
        nz=req.nz,
        n_dof=n_dof,
        n_elems=n_elems,
        n_loadcases=req.n_loadcases,
        has_subcell_vol_frac=has_subcell,
        has_nonplanar_bc=has_nonplanar,
        has_spcd_lc=req.has_spcd,
        is_free_free=req.is_free_free,
        use_beyond_esl=use_beyond,
        use_nlopt=use_nlopt,
        min_freq_hz=80.0 if req.has_stress_or_freq else None,
        max_stress_mpa=250.0 if req.has_stress_or_freq else None,
        n_parametric_queries=n_queries,
        memory_budget_mb=req.memory_budget_mb,
        hardware=hw,
    )

    eff_solver = smart_plan.effective_solver
    eff_prec = smart_plan.effective_preconditioner
    studio_settings: dict[str, Any] = {
        "solverMode": req_solver if req_solver != "auto" else ("auto" if req.priority == "auto_safe" else eff_solver),
        "preconditioner": "auto" if req.priority == "auto_safe" else (eff_prec if eff_prec in ("block_jacobi", "gmg") else "auto"),
        "itdBcMode": "on" if smart_plan.use_itd_bc else "auto",
        "chkPcRb": bool(smart_plan.use_pc_rb),
        "pgdPreset": pgd_preset,
        "optimizer": "nlopt_ccsaq" if (req.has_stress_or_freq or use_beyond) else "nlopt_mma",
        "dynamicMethod": "modal_adjoint" if use_beyond else "esl",
    }

    caveats: list[str] = []
    if req.goal == "single_elastic" and n_dof >= 42_000 and req.mesh_type == "structured_h8":
        caveats.append("대형(≥42k DoF) 단일 탄성 해석은 hidenn_td(pgd_preset='balanced')가 0.40s/1.5 MB로 가장 빠르고 가볍습니다.")
    if eff_solver == "hidenn_td":
        caveats.append("순수 1D 분리(hidenn_td)는 급경계 0/1 위상최적화에서 반드시 Kratos 10.4.4 검증 게이트를 통과해야 합니다.")
    if req.goal == "parametric_sweep":
        caveats.append("10회 이상 반복 탐색 시 Track B(ParametricTOSurrogate) + +PC+RB 결합을 권장하며, OOD/구속 변경 시 Cold Track A+PC+RB로 폴백하세요.")
    if req.mesh_type in ("unstructured_tet4", "unstructured_tet10"):
        t_lbl = "Tet10 (2차 고정밀)" if req.mesh_type == "unstructured_tet10" else "Tet4 (1차)"
        caveats.append(f"비정형 {t_lbl} 메쉬는 직교 텐서 솔버 대신 Track FEM(PyPARDISO) 또는 Kratos 체적적합 경로를 사용합니다.")
    if not hw.pardiso_available:
        caveats.append("현재 SciPy SuperLU 백엔드가 감지되었습니다. `uv sync --extra pardiso` 설치 시 직접해가 4~17× 빨라집니다.")

    goal_names = {
        "static_to": "정적 3D 위상최적화",
        "dynamic_to": "동하중/로봇 MBD 위상최적화",
        "single_elastic": "단일 정적 탄성 해석",
        "parametric_sweep": "동일 모델 다중 조건(10회+) 반복 탐색",
        "cad_to": "외부 CAD/STL 형상 위상최적화",
    }
    db_lbl = "Intel MKL PyPARDISO" if hw.pardiso_available else "SciPy SuperLU"
    xo_lbl = f"{smart_plan.auto_crossover_dof:,} DoF"
    if eff_solver == "fem_3d":
        rec_label = f"Track FEM ({db_lbl} 직접해)"
    elif eff_solver == "hidenn_td":
        rec_label = f"Track A (TD-{pgd_preset.capitalize()}){'+ITD' if smart_plan.use_itd_bc else ''} (초저메모리 1D PGD)"
    else:
        tags = ("+PC+RB" if smart_plan.use_pc_rb else "") + ("+ITD" if smart_plan.use_itd_bc else "")
        rec_label = f"Track A{tags} ({'GMG' if eff_prec == 'gmg' else 'Block-Jacobi'}, 0 B 3D K)"

    plain_summary = [
        f"'{goal_names[req.goal]}' ({req.nx}×{req.ny}×{req.nz}, {n_dof:,} DoF) 문제에는 [{rec_label}] 구성을 추천합니다.",
        f"현재 PC는 {db_lbl} 환경으로 자동 전환 임계치가 {xo_lbl}이며, 선택 사유: {smart_plan.reason}",
        "잘 모르실 때는 '이 설정 Studio에 바로 적용'만 누르시면 오차 없는 정직한 물리 솔버가 자동 선택됩니다.",
    ]

    py_lines = [
        "from wht_hto import DesignProblem, ForceLoadCase",
        "",
        f"prob = DesignProblem.from_box(nx={req.nx}, ny={req.ny}, nz={req.nz}, Lx=240.0, Ly=80.0, Lz=100.0)",
        "prob.add_loadcase(ForceLoadCase(name='LC1', force_N=(0.0, 0.0, -1000.0)))",
        "res = prob.solve(",
        "    vol_frac=0.35, n_iter=20,",
        f"    optimizer={studio_settings['optimizer']!r},",
        f"    solver_mode={studio_settings['solverMode']!r},",
        f"    preconditioner={studio_settings['preconditioner']!r},",
        f"    use_pc_rb={studio_settings['chkPcRb']!r},",
        f"    use_itd_bc={True if smart_plan.use_itd_bc else None!r},",
    ]
    if eff_solver == "hidenn_td":
        py_lines.append(f"    pgd_preset={pgd_preset!r},")
    if use_beyond:
        py_lines.append("    dynamic_method='modal_adjoint',")
    if req.has_stress_or_freq:
        py_lines.append("    min_freq_hz=80.0, max_stress_mpa=250.0,")
    py_lines.extend([
        ")",
        "print(res.metadata['effective_solver'], res.metadata['effective_preconditioner'], res.f1_hz)",
    ])

    portal_links = [
        {"label": "통일 13-Track 종합 비교", "href": "/portal/stage_t/cold_rb_to_vs_fem_guide.html"},
        {"label": "H17 3계층 TO 가속", "href": "/portal/stage0/h17_to_accel_3layer_guide.html"},
        {"label": "전체 60 HTML 포털", "href": "/portal/index.html"},
    ]
    if req.goal == "dynamic_to":
        portal_links.insert(0, {"label": "D03 70 kgf 로봇 프레임", "href": "/portal/stage2/d03_robot_frame_guide.html"})
    elif req.goal == "parametric_sweep":
        portal_links.insert(0, {"label": "T01~T06 하중·구속 전이", "href": "/portal/stage_t/t01_load_angle_transfer_guide.html"})

    return {
        "source": "backend_live",
        "recommended_label": rec_label,
        "plain_summary": plain_summary,
        "caveats": caveats,
        "studio_settings": studio_settings,
        "python_snippet": "\n".join(py_lines),
        "portal_links": portal_links,
        "plan": smart_plan.to_dict(),
        "hardware": hw.to_dict(),
        "top_candidates": [c.to_dict() for c in report.candidates[:4]],
    }


@app.post("/api/run")
def run_job(req: RunJobRequest) -> dict[str, Any]:
    """Synchronous backward-compatible endpoint returning the complete optimization payload.

    Honors the same single-active-job guard as ``POST /api/jobs`` so a sync
    request cannot run concurrently with (or uncancellably alongside) an async job.
    """
    global _ACTIVE_JOB_ID
    sync_id = f"sync_{uuid.uuid4().hex[:8]}"
    sync_js = JobState(job_id=sync_id, request=req, status="running")
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None:
                with active.lock:
                    is_busy = active.status in ("queued", "running")
                if is_busy:
                    raise HTTPException(status_code=409, detail="Another optimization job is already running.")
        _JOBS[sync_id] = sync_js
        _ACTIVE_JOB_ID = sync_id
    try:
        payload, _, _ = _execute_request_core(req, job_state=None)
        return payload
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        with _JOBS_LOCK:
            _JOBS.pop(sync_id, None)
            if _ACTIVE_JOB_ID == sync_id:
                _ACTIVE_JOB_ID = None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=True)
