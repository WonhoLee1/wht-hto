"""7 representative 3D static/dynamic TO model presets built on top of the core `DesignProblem` library API."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.api import DesignProblem
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.loadcases import DynamicMBDLoadCase, EnforcedMotionLoadCase, ForceLoadCase
from wht_hto.mbd.base_adapter import MBDTimeSeries


@dataclass(frozen=True)
class ModelPreset:
    id: str
    name: str
    category: Literal["static", "dynamic"]
    description: str
    nx: int
    ny: int
    nz: int
    Lx: float
    Ly: float
    Lz: float
    default_force_N: tuple[float, float, float]
    default_moment_Nmm: tuple[float, float, float]
    default_profile: str | None = None
    default_vol_frac: float = 0.35
    default_symmetry: str = "none"
    l_bracket_cutout: bool = False


MODEL_CATALOG: dict[str, ModelPreset] = {
    "M01": ModelPreset(
        id="M01", name="3D Cantilever Beam", category="static",
        description="표준 3D 외팔보 (좌단 고정, 우단 6-DoF 하중 또는 강제변위)",
        nx=14, ny=4, nz=5, Lx=400.0, Ly=80.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -1000.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M02": ModelPreset(
        id="M02", name="3D MBB Beam (Symmetry)", category="static",
        description="대칭 경계조건 + MINDIM 필터 검증용 3D 지지보",
        nx=16, ny=4, nz=5, Lx=480.0, Ly=80.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -1200.0), default_moment_Nmm=(0.0, 20000.0, 0.0),
        default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M03": ModelPreset(
        id="M03", name="3D L-Bracket (Re-entrant Corner)", category="static",
        description="내각 응력 집중 완화 검증용 3D L-브래킷 (상단 우측 비설계 공극)",
        nx=10, ny=3, nz=10, Lx=200.0, Ly=60.0, Lz=200.0,
        default_force_N=(0.0, 0.0, -800.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.38, default_symmetry="1-pln-y", l_bracket_cutout=True,
    ),
    "M04": ModelPreset(
        id="M04", name="3D Multi-Load Box (Bending + Torsion)", category="static",
        description="굽힘 + 비틀림 + 축력 6-DoF 멀티 로드 케이스 RBE 박스",
        nx=14, ny=5, nz=5, Lx=420.0, Ly=100.0, Lz=100.0,
        default_force_N=(-500.0, 300.0, -900.0), default_moment_Nmm=(80000.0, 40000.0, 0.0),
        default_vol_frac=0.35, default_symmetry="none",
    ),
    "M05": ModelPreset(
        id="M05", name="70 kgf Robot Shank (Walking / Running)", category="dynamic",
        description="70 kgf 휴머노이드 종아리 링크 — 보행/달리기 6-DoF + 관성하중 + ESL",
        nx=14, ny=4, nz=4, Lx=400.0, Ly=80.0, Lz=80.0,
        default_force_N=(-1682.0, 96.0, -220.0), default_moment_Nmm=(31500.0, 191800.0, 29400.0),
        default_profile="shank_running_70kg.csv", default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M06": ModelPreset(
        id="M06", name="70 kgf Robot Thigh (Running)", category="dynamic",
        description="70 kgf 휴머노이드 허벅지 링크 — 달리기 무릎/고관절 모멘트 + 원심 관성",
        nx=14, ny=4, nz=5, Lx=420.0, Ly=85.0, Lz=95.0,
        default_force_N=(-1614.0, 124.0, -260.0), default_moment_Nmm=(38500.0, 176400.0, 45500.0),
        default_profile="thigh_running_70kg.csv", default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M07": ModelPreset(
        id="M07", name="70 kgf Robot Ankle / Jump Landing", category="dynamic",
        description="70 kgf 발목·점프 착지 프레임 — 3.2 BW 급충격(15 ms) 정적 vs 동적 ESL 비교",
        nx=12, ny=5, nz=5, Lx=320.0, Ly=90.0, Lz=90.0,
        default_force_N=(-2294.0, 137.0, -330.0), default_moment_Nmm=(38500.0, 223700.0, 42000.0),
        default_profile="leg_jump_landing_70kg.csv", default_vol_frac=0.38, default_symmetry="1-pln-y",
    ),
}


def list_models() -> list[dict[str, Any]]:
    return [asdict(m) for m in MODEL_CATALOG.values()]


def build_problem_from_preset(
    model_id: str,
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
) -> tuple[ModelPreset, DesignProblem]:
    """Instantiate a ready-to-configure `DesignProblem` from one of the 7 representative presets."""
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model_id {model_id!r}; choose from {list(MODEL_CATALOG)}.")
    preset = MODEL_CATALOG[model_id]
    mesh = StructuredHexMesh3D(
        nx=preset.nx, ny=preset.ny, nz=preset.nz,
        Lx=preset.Lx, Ly=preset.Ly, Lz=preset.Lz,
        E0=float(E_mpa), nu=float(nu), rho_mat=float(density_kg_m3) * 1e-12,
    )
    void_mask = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    if preset.l_bracket_cutout:
        void_mask[int(0.45 * mesh.nx) :, :, int(0.45 * mesh.nz) :] = True
        non_design[: int(0.45 * mesh.nx), :, -1] = True
        non_design[-1, :, : int(0.45 * mesh.nz)] = True
        fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 2], mesh.zs[-1]) & (mesh.coords[:, 0] <= 0.45 * mesh.Lx + 1e-6))
        load_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx) & (mesh.coords[:, 2] <= mesh.zs[int(0.45 * mesh.nz)] + 1e-6))
        arrow_origin = [mesh.Lx, 0.0, -0.25 * mesh.Lz]
    else:
        non_design[0, :, :] = True
        non_design[-1, :, :] = True
        fixed_nodes = mesh.axis_A_nodes
        load_nodes = mesh.axis_B_nodes
        arrow_origin = [mesh.Lx, 0.0, 0.0]

    prob = DesignProblem(
        mesh=mesh, void_mask=void_mask, non_design_mask=non_design,
        fixed_nodes=fixed_nodes, load_nodes=load_nodes, arrow_origin=arrow_origin,
    )
    return preset, prob


def _resolve_safe_profile_path(pdir: Path, prof_name: str) -> Path:
    candidate = (pdir / prof_name).resolve()
    if candidate.parent != pdir.resolve() or candidate.suffix.lower() != ".csv" or not candidate.exists():
        raise ValueError(f"Invalid or missing CSV profile: {prof_name!r}")
    return candidate


def _synthetic_dynamic_case(wave_type: str, base_force: tuple[float, float, float], base_moment: tuple[float, float, float], load_scale: float) -> DynamicMBDLoadCase:
    dt = 0.002
    t = np.arange(0.0, 0.4 + 0.5 * dt, dt, dtype=np.float64)
    pulse = np.where((t >= 0.02) & (t <= 0.10), np.sin(np.pi * (t - 0.02) / 0.08), 0.0) if wave_type == "half_sine" else np.sin(2.0 * np.pi * 12.0 * t)
    F = pulse[:, None] * np.asarray(base_force, dtype=np.float64)[None, :]
    M = pulse[:, None] * np.asarray(base_moment, dtype=np.float64)[None, :]
    zeros = np.zeros_like(F)
    g = np.zeros_like(F); g[:, 2] = -9810.0
    ts = MBDTimeSeries(t=t, force_B=F, moment_B=M, a_G_B=zeros, omega_B=zeros, alpha_B=zeros, gravity_B=g, frame="body")
    return DynamicMBDLoadCase(name=wave_type, timeseries=ts, load_scale=load_scale, include_inertia=False)


def run_interactive_to_job(
    model_id: str = "M05",
    analysis_type: Literal["static", "dynamic"] = "dynamic",
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
    vol_frac: float = 0.35,
    n_iter: int = 8,
    force_N: list[float] | None = None,
    moment_Nmm: list[float] | None = None,
    load_scale: float = 1.0,
    static_loadcases: list[dict[str, Any]] | None = None,
    dynamic_source: str | None = None,
    custom_table: list[dict[str, float]] | None = None,
    process_constraint: str = "none",
    symmetry: str | None = None,
    aggregation: Literal["weighted_sum", "ks_minmax"] = "weighted_sum",
    profiles_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Thin web/CLI adapter delegating directly to `DesignProblem` + `LoadCaseSet`."""
    if load_scale <= 0.0:
        raise ValueError(f"load_scale must be positive, got {load_scale}.")
    preset, prob = build_problem_from_preset(model_id, E_mpa=E_mpa, nu=nu, density_kg_m3=density_kg_m3)
    f_def = tuple(force_N) if force_N is not None else preset.default_force_N
    m_def = tuple(moment_Nmm) if moment_Nmm is not None else preset.default_moment_Nmm

    if analysis_type == "static":
        cases_in = static_loadcases if (static_loadcases and len(static_loadcases) > 0) else [
            {"name": "LC-1", "weight": 1.0, "bc_type": "force", "force_N": list(f_def), "moment_Nmm": list(m_def)}
        ]
        for idx, lc in enumerate(cases_in, start=1):
            nm = str(lc.get("name", f"LC-{idx}"))
            w = float(lc.get("weight", 1.0))
            if lc.get("bc_type") == "displacement":
                prob.add_loadcase(EnforcedMotionLoadCase(
                    name=nm,
                    disp_mm=tuple(lc.get("disp_mm", [0.0, 0.0, -1.0])),  # type: ignore[arg-type]
                    rot_deg=tuple(lc.get("rot_deg", [0.0, 0.0, 0.0])),   # type: ignore[arg-type]
                    weight=w, load_scale=load_scale,
                ))
            else:
                prob.add_loadcase(ForceLoadCase(
                    name=nm,
                    force_N=tuple(lc.get("force_N", f_def)),      # type: ignore[arg-type]
                    moment_Nmm=tuple(lc.get("moment_Nmm", m_def)), # type: ignore[arg-type]
                    weight=w, load_scale=load_scale,
                ))
    else:
        if custom_table and len(custom_table) >= 2:
            prob.add_loadcase(DynamicMBDLoadCase.from_table(custom_table, name="CustomTable", load_scale=load_scale))
        elif dynamic_source in ("half_sine", "sine"):
            prob.add_loadcase(_synthetic_dynamic_case(dynamic_source, f_def, m_def, load_scale))
        else:
            prof_name = dynamic_source or preset.default_profile or "shank_running_70kg.csv"
            pdir = Path(profiles_dir) if profiles_dir is not None else (Path(__file__).resolve().parents[2] / "data" / "profiles")
            safe_path = _resolve_safe_profile_path(pdir, prof_name)
            prob.add_loadcase(DynamicMBDLoadCase.from_csv(safe_path, load_scale=load_scale))

    sym_mode = preset.default_symmetry if symmetry is None else symmetry
    result = prob.solve(
        vol_frac=vol_frac, n_iter=n_iter, symmetry=sym_mode,
        process_constraint=process_constraint, aggregation=aggregation,
    )
    return result.to_web_payload(asdict(preset), analysis_type=analysis_type)
