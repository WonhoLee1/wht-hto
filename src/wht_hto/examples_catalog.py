"""14 representative 3D static/dynamic TO model presets (M01~M14) built on top of `DesignProblem`."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.api import DesignProblem
from wht_hto.config import MaterialConfig
from wht_hto.geometry.cad_tet_mesher import (
    build_tet_surface_payload,
    compute_surface_mesh_volume,
    generate_tet4_from_surface_mesh,
    generate_tet10_from_surface_mesh,
)
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.surface_mesh_io import compute_surface_subcell_volume_fractions, load_surface_mesh
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D, load_unstructured_mesh
from wht_hto.geometry.voxel_sdf import voxelize_surface_triangles
from wht_hto.loadcases import DynamicMBDLoadCase, EnforcedMotionLoadCase, ForceLoadCase
from wht_hto.mbd.base_adapter import MBDTimeSeries

_REPO_ROOT = Path(__file__).resolve().parents[2]
MeshMode = Literal["auto", "voxel", "itd_hex", "tet4", "tet10"]
_TET10_CACHE: dict[tuple[str, float, float, float, float], UnstructuredMesh3D] = {}
_TET10_CACHE_LOCK = threading.Lock()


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
    robot_hub_link: bool = False
    r_sleeve_mm: float | None = None
    geometry_kind: str = "box"
    has_void: bool = False
    cad_path: str | None = None
    tet4_msh_path: str | None = None


MODEL_CATALOG: dict[str, ModelPreset] = {
    "M01": ModelPreset(
        id="M01", name="3D Cantilever Beam", category="static",
        description="표준 3D 외팔보 (좌단 고정, 우단 6-DoF 하중 또는 강제변위)",
        nx=28, ny=8, nz=10, Lx=400.0, Ly=80.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -1000.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M02": ModelPreset(
        id="M02", name="3D MBB Beam (Symmetry)", category="static",
        description="대칭 경계조건 + MINDIM 필터 검증용 3D 지지보",
        nx=32, ny=8, nz=10, Lx=480.0, Ly=80.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -1200.0), default_moment_Nmm=(0.0, 20000.0, 0.0),
        default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M03": ModelPreset(
        id="M03", name="3D L-Bracket (Re-entrant Corner)", category="static",
        description="내각 응력 집중 완화 검증용 3D L-브래킷 (상단 우측 비설계 공극)",
        nx=20, ny=6, nz=20, Lx=200.0, Ly=60.0, Lz=200.0,
        default_force_N=(0.0, 0.0, -800.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.38, default_symmetry="1-pln-y", l_bracket_cutout=True,
    ),
    "M04": ModelPreset(
        id="M04", name="3D Multi-Load Box (Bending + Torsion)", category="static",
        description="굽힘 + 비틀림 + 축력 6-DoF 멀티 로드 케이스 RBE 박스",
        nx=28, ny=10, nz=10, Lx=420.0, Ly=100.0, Lz=100.0,
        default_force_N=(-500.0, 300.0, -900.0), default_moment_Nmm=(80000.0, 40000.0, 0.0),
        default_vol_frac=0.35, default_symmetry="none",
    ),
    "M05": ModelPreset(
        id="M05", name="70 kgf Robot Shank (Walking / Running)", category="dynamic",
        description="70 kgf 휴머노이드 종아리 링크 — 보행/달리기 6-DoF + 관성하중 + ESL",
        nx=28, ny=8, nz=8, Lx=400.0, Ly=80.0, Lz=80.0,
        default_force_N=(-1682.0, 96.0, -220.0), default_moment_Nmm=(31500.0, 191800.0, 29400.0),
        default_profile="shank_running_70kg.csv", default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M06": ModelPreset(
        id="M06", name="70 kgf Robot Thigh (Running)", category="dynamic",
        description="70 kgf 휴머노이드 허벅지 링크 — 달리기 무릎/고관절 모멘트 + 원심 관성",
        nx=28, ny=8, nz=10, Lx=420.0, Ly=85.0, Lz=95.0,
        default_force_N=(-1614.0, 124.0, -260.0), default_moment_Nmm=(38500.0, 176400.0, 45500.0),
        default_profile="thigh_running_70kg.csv", default_vol_frac=0.35, default_symmetry="1-pln-y",
    ),
    "M07": ModelPreset(
        id="M07", name="70 kgf Robot Ankle / Jump Landing", category="dynamic",
        description="70 kgf 발목·점프 착지 프레임 — 3.2 BW 급충격(15 ms) 정적 vs 동적 ESL 비교",
        nx=24, ny=10, nz=10, Lx=320.0, Ly=90.0, Lz=90.0,
        default_force_N=(-2294.0, 137.0, -330.0), default_moment_Nmm=(38500.0, 223700.0, 42000.0),
        default_profile="leg_jump_landing_70kg.csv", default_vol_frac=0.38, default_symmetry="1-pln-y",
    ),
    "M08": ModelPreset(
        id="M08", name="Dual-Cylinder Hub Robot Link (70 kgf)", category="dynamic",
        description="양단 원통 액추에이터 허브(관통 보어·베어링 슬리브) + 중앙 빔 실전 로봇 링크 (70 kgf 점프 착지)",
        nx=48, ny=12, nz=24, Lx=384.0, Ly=80.0, Lz=120.0,
        default_force_N=(-2294.0, 137.0, -330.0), default_moment_Nmm=(38500.0, 223700.0, 42000.0),
        default_profile="leg_jump_landing_70kg.csv", default_vol_frac=0.40, default_symmetry="1-pln-y",
        robot_hub_link=True, r_sleeve_mm=44.0, has_void=True,
    ),
    "M09": ModelPreset(
        id="M09", name="3D 4-Legged Table / Canopy (High-Res)", category="static",
        description="S10 고해상도 4다리 캐노피/테이블 — 4모서리 핀 지지 + 상판 균일 하향 하중 (2-pln-xy 대칭)",
        nx=20, ny=20, nz=10, Lx=200.0, Ly=200.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -2000.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.28, default_symmetry="2-pln-xy",
        geometry_kind="table_4leg", has_void=False,
    ),
    "M10": ModelPreset(
        id="M10", name="3D GE-Style Jet Engine Bracket (High-Res)", category="static",
        description="S11 고해상도 GE형 항공 브래킷 — 바닥 4볼트 고정 + 상부 오프셋 러그 경사 하중",
        nx=32, ny=12, nz=12, Lx=320.0, Ly=120.0, Lz=120.0,
        default_force_N=(1000.0, 0.0, -1200.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.32, default_symmetry="1-pln-y",
        geometry_kind="ge_bracket", has_void=True,
    ),
    "M11": ModelPreset(
        id="M11", name="3D Keep-Out Void Torsion Frame (High-Res)", category="static",
        description="S12 고해상도 내부 관통 회피 공간(Void) 굽힘+비틀림 중공 프레임",
        nx=36, ny=10, nz=10, Lx=360.0, Ly=100.0, Lz=100.0,
        default_force_N=(0.0, 0.0, -800.0), default_moment_Nmm=(80000.0, 0.0, 0.0),
        default_vol_frac=0.35, default_symmetry="none",
        geometry_kind="void_torsion", has_void=True,
    ),
    "M12": ModelPreset(
        id="M12", name="3D C-Frame Press / Crane Hook (High-Res)", category="static",
        description="S13 고해상도 C-프레임 프레스/크레인 훅 — 전면 개구부 + 상/하 개방 인장 하중",
        nx=24, ny=8, nz=20, Lx=240.0, Ly=80.0, Lz=200.0,
        default_force_N=(0.0, 0.0, 1200.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.36, default_symmetry="1-pln-y",
        geometry_kind="c_frame", has_void=True,
    ),
    "M13": ModelPreset(
        id="M13", name="3D Suspension Bellcrank Rocker (High-Res)", category="static",
        description="S14 고해상도 서스펜션 벨크랭크/로커 — 피벗+반력 핀 고정 및 직교 힘 방향 전환",
        nx=28, ny=8, nz=16, Lx=280.0, Ly=80.0, Lz=160.0,
        default_force_N=(600.0, 0.0, -1000.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.34, default_symmetry="1-pln-y",
        geometry_kind="bellcrank", has_void=True,
    ),
    "M14": ModelPreset(
        id="M14", name="3D Dual-Wheel Portal Gantry (High-Res)", category="static",
        description="S15 고해상도 이중 휠 포털 갠트리 브리지 — 상부 데크 비설계 + 양단 교각 고정",
        nx=40, ny=8, nz=12, Lx=400.0, Ly=80.0, Lz=120.0,
        default_force_N=(0.0, 0.0, -1500.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.32, default_symmetry="2-pln-xy",
        geometry_kind="gantry_bridge", has_void=False,
    ),
}


ANALYSIS_MODEL_CATALOG: dict[str, ModelPreset] = {
    "A01": ModelPreset(
        id="A01", name="3D Ribbed L-Bracket (CAD)", category="static",
        description="실제 OCC CAD 보강 리브(거셋)+원형 보어 L-브래킷 — Tet4 / ITD 헥사+외형 / 0-1 복셀 교차 비교",
        nx=20, ny=8, nz=20, Lx=200.0, Ly=80.0, Lz=200.0,
        default_force_N=(300.0, 0.0, -1000.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_profile="leg_jump_landing_70kg.csv", default_vol_frac=1.0, default_symmetry="1-pln-y",
        geometry_kind="analysis_ribbed_lbracket", has_void=True,
        cad_path="data/cad/a01_ribbed_lbracket.stl",
        tet4_msh_path="data/cad/a01_ribbed_lbracket_tet4.msh",
    ),
    "A02": ModelPreset(
        id="A02", name="3D Perforated Clevis Plate (CAD)", category="static",
        description="실제 OCC CAD 중앙 원형 관통 보어+경사 숄더 클레비스 플레이트 — 인장/전단 응력 집중",
        nx=24, ny=6, nz=12, Lx=240.0, Ly=60.0, Lz=120.0,
        default_force_N=(1500.0, 0.0, -600.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_profile="shank_walking_70kg.csv", default_vol_frac=1.0, default_symmetry="1-pln-y",
        geometry_kind="analysis_holed_plate", has_void=True,
        cad_path="data/cad/a02_holed_clevis.stl",
        tet4_msh_path="data/cad/a02_holed_clevis_tet4.msh",
    ),
    "A03": ModelPreset(
        id="A03", name="3D Stepped I-Beam Cantilever (CAD)", category="static",
        description="실제 OCC CAD 계단형 테이퍼 3D I-형강 외팔보 — 굽힘·비틀림 복합 하중",
        nx=28, ny=8, nz=10, Lx=320.0, Ly=80.0, Lz=100.0,
        default_force_N=(0.0, 200.0, -1000.0), default_moment_Nmm=(50000.0, 0.0, 0.0),
        default_profile="thigh_running_70kg.csv", default_vol_frac=1.0, default_symmetry="none",
        geometry_kind="analysis_stepped_ibeam", has_void=True,
        cad_path="data/cad/a03_stepped_ibeam.stl",
        tet4_msh_path="data/cad/a03_stepped_ibeam_tet4.msh",
    ),
    "A04": ModelPreset(
        id="A04", name="3D Arched Hollow Portal Frame (CAD)", category="static",
        description="실제 OCC CAD 반타원 곡면 아치 포털 프레임 — 상부 모따기 숄더 + 양단 교각 고정",
        nx=24, ny=8, nz=12, Lx=280.0, Ly=80.0, Lz=140.0,
        default_force_N=(400.0, 0.0, -1500.0), default_moment_Nmm=(0.0, 0.0, 0.0),
        default_profile="ankle_multigait_70kg.csv", default_vol_frac=1.0, default_symmetry="1-pln-y",
        geometry_kind="analysis_arch_portal", has_void=True,
        cad_path="data/cad/a04_arch_portal.stl",
        tet4_msh_path="data/cad/a04_arch_portal_tet4.msh",
    ),
    "A05": ModelPreset(
        id="A05", name="3D Hollow Box Robot Arm (CAD)", category="dynamic",
        description="실제 OCC CAD 중공 박스 로봇 암(양측 원형 경량화 윈도우 2개) — 6축 로봇 동하중/고유모드",
        nx=24, ny=8, nz=8, Lx=300.0, Ly=80.0, Lz=80.0,
        default_force_N=(-1200.0, 200.0, -800.0), default_moment_Nmm=(40000.0, 80000.0, 20000.0),
        default_profile="shank_running_70kg.csv", default_vol_frac=1.0, default_symmetry="1-pln-y",
        geometry_kind="analysis_hollow_arm", has_void=True,
        cad_path="data/cad/a05_hollow_robot_arm.stl",
        tet4_msh_path="data/cad/a05_hollow_robot_arm_tet4.msh",
    ),
}


_UPLOADED_CADS: dict[str, dict[str, Any]] = {}
_UPLOADED_CADS_LOCK = threading.Lock()
_MAX_UPLOADED_CADS = 8


def register_uploaded_cad(
    cad_id: str,
    name: str,
    path: str | Path,
    bbox: tuple[float, float, float],
    *,
    default_nx: int = 20,
    default_ny: int = 8,
    default_nz: int = 8,
    n_sub: int = 2,
    fill_ratio: float = 1.0,
    n_triangles: int = 0,
) -> ModelPreset:
    """Register an uploaded external CAD/STL/OBJ mesh in the bounded runtime catalog."""
    lx, ly, lz = (float(bbox[0]), float(bbox[1]), float(bbox[2]))
    preset = ModelPreset(
        id=str(cad_id),
        name=str(name),
        category="static",
        description=(
            f"외부 CAD/STL 업로드 ({n_triangles:,} triangles, fill={fill_ratio * 100:.1f}%, "
            f"+ITD 서브셀 {n_sub}^3)"
        ),
        nx=int(default_nx),
        ny=int(default_ny),
        nz=int(default_nz),
        Lx=lx,
        Ly=ly,
        Lz=lz,
        default_force_N=(0.0, 0.0, -1000.0),
        default_moment_Nmm=(0.0, 0.0, 0.0),
        default_vol_frac=0.40,
        default_symmetry="none",
    )
    with _UPLOADED_CADS_LOCK:
        _UPLOADED_CADS[cad_id] = {
            "preset": preset,
            "path": str(Path(path).resolve()),
            "n_sub": int(n_sub),
            "fill_ratio": float(fill_ratio),
            "n_triangles": int(n_triangles),
        }
        while len(_UPLOADED_CADS) > _MAX_UPLOADED_CADS:
            oldest = next(iter(_UPLOADED_CADS))
            old_entry = _UPLOADED_CADS.pop(oldest, None)
            if old_entry is not None and "path" in old_entry:
                Path(old_entry["path"]).unlink(missing_ok=True)
    return preset


def list_uploaded_cads() -> list[dict[str, Any]]:
    """Return metadata dicts for currently registered external CAD uploads."""
    with _UPLOADED_CADS_LOCK:
        items = list(_UPLOADED_CADS.values())
    out: list[dict[str, Any]] = []
    for entry in items:
        d = asdict(entry["preset"])
        d["n_sub"] = entry["n_sub"]
        d["fill_ratio"] = round(float(entry["fill_ratio"]), 4)
        d["n_triangles"] = int(entry["n_triangles"])
        d["is_uploaded_cad"] = True
        out.append(d)
    return out


def list_models() -> list[dict[str, Any]]:
    return [asdict(m) for m in MODEL_CATALOG.values()]


def list_analysis_models() -> list[dict[str, Any]]:
    """Return metadata dicts for dedicated 3D structural analysis models (A01~A05)."""
    return [asdict(m) for m in ANALYSIS_MODEL_CATALOG.values()]


def _resolve_preset_cad_files(model_id: str) -> tuple[Path | None, Path | None]:
    """Return resolved ``(stl_path, tet4_msh_path)`` for built-in CAD models or uploaded CADs."""
    with _UPLOADED_CADS_LOCK:
        uploaded_entry = _UPLOADED_CADS.get(model_id)
    if uploaded_entry is not None:
        return Path(uploaded_entry["path"]), None
    preset = MODEL_CATALOG.get(model_id) or ANALYSIS_MODEL_CATALOG.get(model_id)
    if preset is None:
        return None, None
    stl_p = (_REPO_ROOT / preset.cad_path).resolve() if preset.cad_path else None
    msh_p = (_REPO_ROOT / preset.tet4_msh_path).resolve() if preset.tet4_msh_path else None
    return (
        stl_p if (stl_p and stl_p.exists()) else None,
        msh_p if (msh_p and msh_p.exists()) else None,
    )


def _select_cad_bc_nodes(
    geometry_kind: str,
    coords: np.ndarray,
    *,
    tol_mm: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Select consistent physical fixed/load boundary nodes and arrow origin across voxel, itd_hex, and tet4."""
    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    z_min, z_max = float(coords[:, 2].min()), float(coords[:, 2].max())
    lx = max(x_max - x_min, 1e-6)
    tol = max(float(tol_mm), 1e-3 * lx)
    if geometry_kind == "analysis_ribbed_lbracket":
        fixed = np.flatnonzero((coords[:, 2] >= z_max - tol) & (coords[:, 0] <= x_min + 90.0 + tol))
        load = np.flatnonzero((coords[:, 0] >= x_max - tol) & (coords[:, 2] <= z_min + 90.0 + tol))
    elif geometry_kind == "analysis_arch_portal":
        fixed = np.flatnonzero(coords[:, 2] <= z_min + tol)
        load = np.flatnonzero((coords[:, 2] >= z_max - tol) & (np.abs(coords[:, 0] - (x_min + 0.5 * lx)) <= 35.0 + tol))
    else:
        fixed = np.flatnonzero(coords[:, 0] <= x_min + tol)
        load = np.flatnonzero(coords[:, 0] >= x_max - tol)
    if fixed.size < 3:
        fixed = np.flatnonzero(coords[:, 0] <= x_min + max(tol, 0.05 * lx))
    if load.size < 1:
        load = np.flatnonzero(coords[:, 0] >= x_max - max(tol, 0.05 * lx))
    origin = [float(v) for v in np.mean(coords[load], axis=0)]
    return np.asarray(fixed, dtype=np.int64), np.asarray(load, dtype=np.int64), origin


def build_cad_overlay_payload(stl_path: Path) -> dict[str, Any]:
    """Serialize a CAD surface mesh into a compact overlay payload for Three.js wireframe/ghost rendering."""
    verts, faces = load_surface_mesh(stl_path)
    return {
        "vertices": [round(float(v), 2) for v in verts.ravel()],
        "faces": [int(i) for i in faces.ravel()],
        "cad_vol_mm3": round(compute_surface_mesh_volume(verts, faces), 1),
    }


def build_tet_problem_from_preset(
    model_id: str,
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
    *,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    cell_type: Literal["tet4", "tet10"] = "tet4",
) -> tuple[ModelPreset, UnstructuredMesh3D, np.ndarray, np.ndarray, list[float], float]:
    """Load or generate a conforming ``tet4`` or quadratic ``tet10`` mesh and BC nodes for a CAD preset."""
    with _UPLOADED_CADS_LOCK:
        uploaded_entry = _UPLOADED_CADS.get(model_id)
    if uploaded_entry is not None:
        preset = uploaded_entry["preset"]
    elif model_id in MODEL_CATALOG:
        preset = MODEL_CATALOG[model_id]
    elif model_id in ANALYSIS_MODEL_CATALOG:
        preset = ANALYSIS_MODEL_CATALOG[model_id]
    else:
        raise ValueError(f"Unknown model_id {model_id!r}.")

    stl_p, msh_p = _resolve_preset_cad_files(model_id)
    if stl_p is None:
        raise ValueError(f"Model {model_id!r} does not have an attached CAD surface mesh for {cell_type} meshing.")
    verts, faces = load_surface_mesh(stl_p)
    cad_vol = compute_surface_mesh_volume(verts, faces)
    rho_t = float(density_kg_m3) * 1e-12

    if cell_type == "tet10":
        nx_e = int(nx) if nx is not None else preset.nx
        ny_e = int(ny) if ny is not None else preset.ny
        nz_e = int(nz) if nz is not None else preset.nz
        bbox_span = np.max(verts, axis=0) - np.min(verts, axis=0)
        # Slightly coarser base spacing for quadratic Tet10 keeps solve time snappy while beating Tet4 accuracy.
        target_h = float(max(np.mean(bbox_span / np.array([nx_e, ny_e, nz_e])) * 1.15, np.min(bbox_span) / 18.0))
        cache_key = (model_id, round(target_h, 4), float(E_mpa), float(nu), float(rho_t))
        with _TET10_CACHE_LOCK:
            cached = _TET10_CACHE.get(cache_key)
        if cached is not None:
            tet_mesh = cached
        else:
            tet_mesh = generate_tet10_from_surface_mesh(
                verts, faces, target_h=target_h, E0=float(E_mpa), nu=float(nu), rho_mat=rho_t, stl_path=stl_p
            )
            with _TET10_CACHE_LOCK:
                if len(_TET10_CACHE) >= 24:
                    _TET10_CACHE.clear()
                _TET10_CACHE[cache_key] = tet_mesh
    else:
        use_prebuilt = (
            msh_p is not None
            and (nx is None or int(nx) == preset.nx)
            and (ny is None or int(ny) == preset.ny)
            and (nz is None or int(nz) == preset.nz)
        )
        if use_prebuilt and msh_p is not None:
            tet_mesh = load_unstructured_mesh(msh_p, E0=float(E_mpa), nu=float(nu), rho_mat=rho_t)
        else:
            nx_e = int(nx) if nx is not None else preset.nx
            ny_e = int(ny) if ny is not None else preset.ny
            nz_e = int(nz) if nz is not None else preset.nz
            bbox_span = np.max(verts, axis=0) - np.min(verts, axis=0)
            target_h = float(max(np.mean(bbox_span / np.array([nx_e, ny_e, nz_e])), np.min(bbox_span) / 14.0))
            tet_mesh = generate_tet4_from_surface_mesh(
                verts, faces, target_h=target_h, E0=float(E_mpa), nu=float(nu), rho_mat=rho_t, stl_path=stl_p
            )

    fixed_nodes, load_nodes, origin = _select_cad_bc_nodes(preset.geometry_kind, tet_mesh.coords, tol_mm=0.5)
    return preset, tet_mesh, fixed_nodes, load_nodes, origin, cad_vol


def build_tet4_problem_from_preset(
    model_id: str,
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
    *,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
) -> tuple[ModelPreset, UnstructuredMesh3D, np.ndarray, np.ndarray, list[float], float]:
    """Backward-compatible wrapper returning a conforming ``tet4`` mesh for a CAD preset."""
    return build_tet_problem_from_preset(
        model_id,
        E_mpa=E_mpa,
        nu=nu,
        density_kg_m3=density_kg_m3,
        nx=nx,
        ny=ny,
        nz=nz,
        cell_type="tet4",
    )


def preview_model_geometry(
    model_id: str,
    *,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    mesh_mode: MeshMode = "auto",
    n_sub: int = 2,
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "nlopt_mma",
    solver_mode: Literal["auto", "fem_3d", "hidenn_td", "hidenn_pcg"] = "auto",
    pgd_preset: Literal["base", "balanced", "refined"] | None = None,
    use_chidenn: bool = False,
    dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
    fast_iter: bool = False,
) -> dict[str, Any]:
    """Return initial geometry preview in ``voxel``, ``itd_hex``, ``tet4``, or ``tet10`` surface mode."""
    stl_p, _ = _resolve_preset_cad_files(model_id)
    eff_mode: Literal["voxel", "itd_hex", "tet4", "tet10"]
    if mesh_mode == "auto":
        eff_mode = "itd_hex" if stl_p is not None else "voxel"
    else:
        eff_mode = mesh_mode

    if eff_mode in ("tet4", "tet10") and stl_p is not None:
        preset, tet_mesh, fixed_nodes, load_nodes, origin, cad_vol = build_tet_problem_from_preset(
            model_id, nx=nx, ny=ny, nz=nz, cell_type=eff_mode  # type: ignore[arg-type]
        )
        surf_payload = build_tet_surface_payload(
            tet_mesh,
            fixed_nodes=fixed_nodes,
            load_nodes=load_nodes,
            cad_vol_mm3=cad_vol,
        )
        bmin = tet_mesh.bbox_min
        bmax = tet_mesh.bbox_max
        span = bmax - bmin
        mass_g = float(np.sum(tet_mesh.elem_volumes) * tet_mesh.rho_mat * 1e6)
        return {
            "preview": True,
            "mesh_mode": eff_mode,
            "has_cad": True,
            "model": asdict(preset),
            "bbox": [round(float(span[0]), 2), round(float(span[1]), 2), round(float(span[2]), 2)],
            "voxel_size": [round(float(span[0] / max(preset.nx, 1)), 2), round(float(span[1] / max(preset.ny, 1)), 2), round(float(span[2] / max(preset.nz, 1)), 2)],
            "voxels": [],
            "surface_mesh": surf_payload,
            "load_arrows": [
                {
                    "origin": origin,
                    "force": list(preset.default_force_N),
                    "moment": list(preset.default_moment_Nmm),
                    "label": "Default Load",
                }
            ],
            "rbe_origin": [round(float(v), 2) for v in origin],
            "load_points": [[round(float(tet_mesh.coords[n, 0]), 2), round(float(tet_mesh.coords[n, 1]), 2), round(float(tet_mesh.coords[n, 2]), 2)] for n in load_nodes],
            "fixed_points": [[round(float(tet_mesh.coords[n, 0]), 2), round(float(tet_mesh.coords[n, 1]), 2), round(float(tet_mesh.coords[n, 2]), 2)] for n in fixed_nodes],
            "metrics": {
                "solid_voxels": int(tet_mesh.n_elems),
                "n_tets": int(tet_mesh.n_elems),
                "n_nodes": int(tet_mesh.n_nodes),
                "mass_g": round(mass_g, 1),
                "cad_vol_mm3": surf_payload["cad_vol_mm3"],
                "mesh_vol_mm3": surf_payload["mesh_vol_mm3"],
                "vol_err_pct": surf_payload["vol_err_pct"],
                "f1_hz": None,
                "max_disp_mm": None,
            },
        }

    preset, prob = build_problem_from_preset(
        model_id, nx=nx, ny=ny, nz=nz, mesh_mode=eff_mode, n_sub=n_sub
    )
    mesh = prob.mesh
    void_flat = prob.void_mask.ravel()
    nd_flat = prob.non_design_mask.ravel()
    evf_flat = prob.elem_vol_frac.ravel() if prob.elem_vol_frac is not None else None
    centers = mesh.elem_centers
    load_elem_flat = mesh.elements_touching_nodes(prob.load_nodes)
    bc_elem_flat = mesh.elements_touching_nodes(prob.fixed_nodes)
    voxels: list[dict[str, Any]] = []
    mesh_vol = 0.0
    n_cut = 0
    for e in range(mesh.n_elems):
        if void_flat[e]:
            continue
        vf_e = float(evf_flat[e]) if evf_flat is not None else 1.0
        is_cut = bool(evf_flat is not None and 1e-4 < vf_e < 0.9999)
        if is_cut:
            n_cut += 1
        mesh_vol += vf_e * mesh.elem_vol
        is_nd = bool(nd_flat[e])
        is_load = bool(load_elem_flat[e])
        is_bc = bool(bc_elem_flat[e])
        region = "load" if is_load else ("bc" if is_bc else ("cut_cell" if is_cut else ("non_design" if is_nd else "design")))
        ii, rem = divmod(e, mesh.ny * mesh.nz)
        jj, kk = divmod(rem, mesh.nz)
        voxels.append({
            "elem_idx": int(e),
            "i": int(ii),
            "j": int(jj),
            "k": int(kk),
            "x": round(float(centers[e, 0]), 2),
            "y": round(float(centers[e, 1]), 2),
            "z": round(float(centers[e, 2]), 2),
            "rho": 1.0,
            "val": 0.85 if is_nd else (0.55 if is_cut else 0.25),
            "vol_frac": round(vf_e, 4),
            "is_cut_cell": is_cut,
            "role": "non_design" if is_nd else "design",
            "region": region,
            "is_load": is_load,
            "is_bc": is_bc,
        })
    full_mass_g = mesh_vol * mesh.rho_mat * 1e6
    cad_overlay = build_cad_overlay_payload(stl_p) if stl_p is not None else None
    cad_vol_mm3 = float(cad_overlay["cad_vol_mm3"]) if cad_overlay is not None else mesh_vol
    vol_err_pct = round(abs(mesh_vol - cad_vol_mm3) / max(abs(cad_vol_mm3), 1e-12) * 100.0, 3) if cad_overlay is not None else 0.0
    out: dict[str, Any] = {
        "preview": True,
        "mesh_mode": eff_mode,
        "has_cad": stl_p is not None,
        "model": asdict(preset),
        "bbox": [mesh.Lx, mesh.Ly, mesh.Lz],
        "voxel_size": [mesh.dx, mesh.dy, mesh.dz],
        "voxels": voxels,
        "load_arrows": [
            {
                "origin": list(prob.arrow_origin),
                "force": list(preset.default_force_N),
                "moment": list(preset.default_moment_Nmm),
                "label": "Default Load",
            }
        ],
        "rbe_origin": [round(float(v), 2) for v in prob.arrow_origin],
        "load_points": [
            [round(float(mesh.coords[n, 0]), 2), round(float(mesh.coords[n, 1]), 2), round(float(mesh.coords[n, 2]), 2)]
            for n in prob.load_nodes
        ],
        "fixed_points": [
            [round(float(mesh.coords[n, 0]), 2), round(float(mesh.coords[n, 1]), 2), round(float(mesh.coords[n, 2]), 2)]
            for n in prob.fixed_nodes
        ],
        "metrics": {
            "solid_voxels": len(voxels),
            "n_cut_cells": int(n_cut),
            "mass_g": round(float(full_mass_g), 1),
            "cad_vol_mm3": round(cad_vol_mm3, 1),
            "mesh_vol_mm3": round(mesh_vol, 1),
            "vol_err_pct": vol_err_pct,
            "f1_hz": None,
            "max_disp_mm": None,
        },
    }
    if cad_overlay is not None:
        out["cad_overlay"] = cad_overlay
    return out


def build_problem_from_preset(
    model_id: str,
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
    *,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    mesh_mode: MeshMode = "auto",
    n_sub: int = 2,
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
) -> tuple[ModelPreset, DesignProblem]:
    """Instantiate a ready-to-configure `DesignProblem` from a preset, CAD analysis model, or uploaded CAD."""
    with _UPLOADED_CADS_LOCK:
        uploaded_entry = _UPLOADED_CADS.get(model_id)
    if uploaded_entry is None and model_id not in MODEL_CATALOG and model_id not in ANALYSIS_MODEL_CATALOG:
        raise ValueError(
            f"Unknown model_id {model_id!r}; choose from {list(MODEL_CATALOG) + list(ANALYSIS_MODEL_CATALOG)}."
        )
    if uploaded_entry is not None:
        preset = uploaded_entry["preset"]
    elif model_id in MODEL_CATALOG:
        preset = MODEL_CATALOG[model_id]
    else:
        preset = ANALYSIS_MODEL_CATALOG[model_id]
    nx_eff = preset.nx if nx is None else int(nx)
    ny_eff = preset.ny if ny is None else int(ny)
    nz_eff = preset.nz if nz is None else int(nz)
    if nx_eff < 3 or ny_eff < 2 or nz_eff < 2:
        raise ValueError(f"Custom voxel counts must satisfy nx>=3, ny>=2, nz>=2; got ({nx_eff}, {ny_eff}, {nz_eff}).")
    if nx_eff * ny_eff * nz_eff > 20_000:
        raise ValueError(f"Total voxel count {nx_eff * ny_eff * nz_eff:,} exceeds interactive limit of 20,000.")
    eff_preset = replace(preset, nx=nx_eff, ny=ny_eff, nz=nz_eff)
    if uploaded_entry is not None:
        use_sub = 1 if mesh_mode == "voxel" else int(uploaded_entry["n_sub"] if mesh_mode == "auto" else n_sub)
        prob = DesignProblem.from_surface_mesh(
            uploaded_entry["path"],
            nx=nx_eff,
            ny=ny_eff,
            nz=nz_eff,
            n_sub=use_sub,
            material=MaterialConfig(E_mpa=float(E_mpa), nu=float(nu), density_kg_m3=float(density_kg_m3)),
        )
        if mesh_mode == "voxel":
            prob.elem_vol_frac = None
        if hex_formulation != "standard":
            m0 = prob.mesh
            prob.mesh = StructuredHexMesh3D(
                nx=m0.nx, ny=m0.ny, nz=m0.nz,
                Lx=m0.Lx, Ly=m0.Ly, Lz=m0.Lz,
                E0=m0.E0, nu=m0.nu, rho_mat=m0.rho_mat,
                e_min_ratio=m0.e_min_ratio, hex_formulation=hex_formulation,
            )
        return eff_preset, prob
    if eff_preset.cad_path is not None and (_REPO_ROOT / eff_preset.cad_path).exists():
        stl_p = (_REPO_ROOT / eff_preset.cad_path).resolve()
        verts, faces = load_surface_mesh(stl_p)
        vox = voxelize_surface_triangles(
            verts, faces, nx=nx_eff, ny=ny_eff, nz=nz_eff,
            E0=float(E_mpa), nu=float(nu), rho_mat=float(density_kg_m3) * 1e-12,
        )
        bmin = np.min(verts, axis=0)
        bmax = np.max(verts, axis=0)
        mesh = vox.mesh
        eff_hex_mode = "itd_hex" if mesh_mode in ("auto", "itd_hex", "tet4", "tet10") else "voxel"
        if eff_hex_mode == "itd_hex":
            evf = compute_surface_subcell_volume_fractions(
                verts, faces, vox, bmin=bmin, bmax=bmax, n_sub=max(2, int(n_sub)), alpha_min=1e-6
            )
            void_mask = evf <= 1e-4
        else:
            evf = None
            void_mask = vox.void_mask
        active_flat = np.flatnonzero(~void_mask.ravel())
        act_nodes = np.unique(mesh.conn[active_flat].ravel())
        f_cand, l_cand, origin = _select_cad_bc_nodes(eff_preset.geometry_kind, mesh.coords[act_nodes], tol_mm=0.5)
        fixed_nodes = act_nodes[f_cand]
        load_nodes = act_nodes[l_cand]
        nd_mask = (mesh.elements_touching_nodes(fixed_nodes) | mesh.elements_touching_nodes(load_nodes)).reshape(
            mesh.nx, mesh.ny, mesh.nz
        ) & (~void_mask)
        mesh = StructuredHexMesh3D(
            nx=mesh.nx, ny=mesh.ny, nz=mesh.nz,
            Lx=mesh.Lx, Ly=mesh.Ly, Lz=mesh.Lz,
            E0=mesh.E0, nu=mesh.nu, rho_mat=mesh.rho_mat,
            e_min_ratio=mesh.e_min_ratio, hex_formulation=hex_formulation,
        ) if hex_formulation != "standard" else mesh
        prob = DesignProblem(
            mesh=mesh,
            void_mask=void_mask,
            non_design_mask=nd_mask,
            fixed_nodes=fixed_nodes,
            load_nodes=load_nodes,
            arrow_origin=origin,
            elem_vol_frac=evf,
        )
        return eff_preset, prob
    if eff_preset.robot_hub_link:
        cell_max = max(eff_preset.Lx / nx_eff, eff_preset.Lz / nz_eff)
        rs_base = eff_preset.r_sleeve_mm if eff_preset.r_sleeve_mm is not None else 0.35 * eff_preset.Lz
        rs_safe = min(0.5 * eff_preset.Lz, max(rs_base, 0.22 * eff_preset.Lz + 1.05 * cell_max))
        prob = DesignProblem.from_robot_hub_link(
            nx=nx_eff,
            ny=ny_eff,
            nz=nz_eff,
            Lx=eff_preset.Lx,
            Ly=eff_preset.Ly,
            Lz=eff_preset.Lz,
            r_sleeve=rs_safe,
            material=MaterialConfig(E_mpa=float(E_mpa), nu=float(nu), density_kg_m3=float(density_kg_m3)),
        )
        if hex_formulation != "standard":
            m0 = prob.mesh
            prob.mesh = StructuredHexMesh3D(
                nx=m0.nx, ny=m0.ny, nz=m0.nz,
                Lx=m0.Lx, Ly=m0.Ly, Lz=m0.Lz,
                E0=m0.E0, nu=m0.nu, rho_mat=m0.rho_mat,
                e_min_ratio=m0.e_min_ratio, hex_formulation=hex_formulation,
            )
        return eff_preset, prob

    mesh = StructuredHexMesh3D(
        nx=nx_eff, ny=ny_eff, nz=nz_eff,
        Lx=eff_preset.Lx, Ly=eff_preset.Ly, Lz=eff_preset.Lz,
        E0=float(E_mpa), nu=float(nu), rho_mat=float(density_kg_m3) * 1e-12,
        hex_formulation=hex_formulation,
    )
    void_mask = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    non_design = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
    if eff_preset.l_bracket_cutout:
        cut_x = max(1, min(mesh.nx - 1, int(0.45 * mesh.nx)))
        cut_z = max(1, min(mesh.nz - 1, int(0.45 * mesh.nz)))
        void_mask[cut_x:, :, cut_z:] = True
        non_design[:cut_x, :, -1] = True
        non_design[-1, :, :cut_z] = True
        fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 2], mesh.zs[-1]) & (mesh.coords[:, 0] <= mesh.xs[cut_x] + 1e-6))
        load_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 0], mesh.Lx) & (mesh.coords[:, 2] <= mesh.zs[cut_z] + 1e-6))
        arrow_origin = [mesh.Lx, 0.0, -0.25 * mesh.Lz]
    elif eff_preset.geometry_kind == "table_4leg":
        # 4 corner footpads fixed on z=z_min, solid top deck non-design, uniform downward deck load
        px = max(1, mesh.nx // 10)
        py = max(1, mesh.ny // 10)
        non_design[:, :, -1] = True
        non_design[:px, :py, 0] = True
        non_design[-px:, :py, 0] = True
        non_design[:px, -py:, 0] = True
        non_design[-px:, -py:, 0] = True
        c = mesh.coords
        x_lo, x_hi = mesh.xs[px], mesh.xs[-px - 1]
        y_lo, y_hi = mesh.ys[py], mesh.ys[-py - 1]
        at_bot = np.isclose(c[:, 2], mesh.zs[0])
        in_x_end = (c[:, 0] <= x_lo + 1e-6) | (c[:, 0] >= x_hi - 1e-6)
        in_y_end = (c[:, 1] <= y_lo + 1e-6) | (c[:, 1] >= y_hi - 1e-6)
        fixed_nodes = np.flatnonzero(at_bot & in_x_end & in_y_end)
        load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]))
        arrow_origin = [0.5 * mesh.Lx, 0.0, mesh.zs[-1]]
    elif eff_preset.geometry_kind == "ge_bracket":
        # Upper outer shoulders void (leaving raised central offset lug), 4 bottom bolt pads fixed
        lug_x0 = max(1, int(0.34 * mesh.nx))
        lug_x1 = max(lug_x0 + 2, min(mesh.nx - 1, int(0.66 * mesh.nx)))
        lug_z0 = max(1, min(mesh.nz - 1, int(0.60 * mesh.nz)))
        void_mask[:lug_x0, :, lug_z0:] = True
        void_mask[lug_x1:, :, lug_z0:] = True
        non_design[lug_x0:lug_x1, :, -1] = True
        px = max(1, int(0.14 * mesh.nx))
        py = max(1, int(0.22 * mesh.ny))
        non_design[:px, :py, 0] = True
        non_design[-px:, :py, 0] = True
        non_design[:px, -py:, 0] = True
        non_design[-px:, -py:, 0] = True
        c = mesh.coords
        at_bot = np.isclose(c[:, 2], mesh.zs[0])
        in_x_end = (c[:, 0] <= mesh.xs[px] + 1e-6) | (c[:, 0] >= mesh.xs[-px - 1] - 1e-6)
        in_y_end = (c[:, 1] <= mesh.ys[py] + 1e-6) | (c[:, 1] >= mesh.ys[-py - 1] - 1e-6)
        fixed_nodes = np.flatnonzero(at_bot & in_x_end & in_y_end)
        load_nodes = np.flatnonzero(
            np.isclose(c[:, 2], mesh.zs[-1])
            & (c[:, 0] >= mesh.xs[lug_x0] - 1e-6)
            & (c[:, 0] <= mesh.xs[lug_x1] + 1e-6)
        )
        arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    elif eff_preset.geometry_kind == "void_torsion":
        # Central Y-through keep-out obstacle void box; left face fixed, right face bending+torsion
        vx0 = max(1, int(0.32 * mesh.nx))
        vx1 = max(vx0 + 1, min(mesh.nx - 1, int(0.68 * mesh.nx)))
        vz0 = max(1, int(0.25 * mesh.nz))
        vz1 = min(mesh.nz - 1, max(vz0 + 1, int(0.75 * mesh.nz)))
        if vx0 < vx1 and vz0 < vz1:
            void_mask[vx0:vx1, :, vz0:vz1] = True
        non_design[0, :, :] = True
        non_design[-1, :, :] = True
        fixed_nodes = mesh.axis_A_nodes
        load_nodes = mesh.axis_B_nodes
        arrow_origin = [mesh.Lx, 0.0, 0.0]
    elif eff_preset.geometry_kind == "c_frame":
        # Front-opening C-frame press/crane hook; bottom jaw clamped, upper jaw tip pulled upward
        back_x = max(1, min(mesh.nx - 2, int(0.42 * mesh.nx)))
        open_z0 = max(1, int(0.25 * mesh.nz))
        open_z1 = min(mesh.nz - 1, max(open_z0 + 1, int(0.75 * mesh.nz)))
        if open_z0 < open_z1:
            void_mask[back_x:, :, open_z0:open_z1] = True
        non_design[: max(2, back_x), :, 0] = True
        non_design[-max(1, mesh.nx // 8) :, :, -1] = True
        c = mesh.coords
        fixed_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[0]) & (c[:, 0] <= mesh.xs[max(2, back_x)] + 1e-6))
        load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & (c[:, 0] >= mesh.xs[-max(1, mesh.nx // 8) - 1] - 1e-6))
        arrow_origin = [float(v) for v in np.mean(c[load_nodes], axis=0)]
    elif eff_preset.geometry_kind == "bellcrank":
        # Upper-right cutout; left-bottom pivot + left-top reaction pin fixed, right-bottom lever tip loaded
        cut_x = max(1, min(mesh.nx - 1, int(0.45 * mesh.nx)))
        cut_z = max(1, min(mesh.nz - 1, int(0.48 * mesh.nz)))
        void_mask[cut_x:, :, cut_z:] = True
        px = max(1, min(cut_x, int(0.18 * mesh.nx)))
        pz = max(1, int(0.22 * mesh.nz))
        non_design[:px, :, :pz] = True
        non_design[:px, :, -pz:] = True
        non_design[-max(1, mesh.nx // 8) :, :, :pz] = True
        c = mesh.coords
        at_left = np.isclose(c[:, 0], mesh.xs[0])
        in_z_pins = (c[:, 2] <= mesh.zs[pz] + 1e-6) | (c[:, 2] >= mesh.zs[-pz - 1] - 1e-6)
        fixed_nodes = np.flatnonzero(at_left & in_z_pins)
        load_nodes = np.flatnonzero(np.isclose(c[:, 0], mesh.Lx) & (c[:, 2] <= mesh.zs[pz] + 1e-6))
        arrow_origin = [mesh.Lx, 0.0, mesh.zs[0] + 0.5 * (mesh.zs[pz] - mesh.zs[0])]
    elif eff_preset.geometry_kind == "gantry_bridge":
        # Full top deck non-design, dual bottom piers fixed, dual wheel patches at 0.30L and 0.70L
        px = max(1, int(0.10 * mesh.nx))
        non_design[:, :, -1] = True
        non_design[:px, :, 0] = True
        non_design[-px:, :, 0] = True
        c = mesh.coords
        at_bot = np.isclose(c[:, 2], mesh.zs[0])
        in_piers = (c[:, 0] <= mesh.xs[px] + 1e-6) | (c[:, 0] >= mesh.xs[-px - 1] - 1e-6)
        fixed_nodes = np.flatnonzero(at_bot & in_piers)
        half_w = max(mesh.dx, 0.06 * mesh.Lx)
        in_wheels = (np.abs(c[:, 0] - 0.30 * mesh.Lx) <= half_w) | (np.abs(c[:, 0] - 0.70 * mesh.Lx) <= half_w)
        load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & in_wheels)
        if load_nodes.size == 0:
            load_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]))
        arrow_origin = [0.5 * mesh.Lx, 0.0, mesh.zs[-1]]
    elif eff_preset.geometry_kind == "analysis_ribbed_lbracket":
        # A01: L-bracket with diagonal center-Y gusset reinforcement rib at re-entrant corner
        cut_x = max(2, min(mesh.nx - 2, int(0.45 * mesh.nx)))
        cut_z = max(2, min(mesh.nz - 2, int(0.45 * mesh.nz)))
        ii, jj, kk = np.indices((mesh.nx, mesh.ny, mesh.nz))
        cy_3d = (mesh.ys[0] + (jj + 0.5) * mesh.dy)
        in_cutout = (ii >= cut_x) & (kk >= cut_z)
        rib_half_w = max(0.18 * mesh.Ly, 0.55 * mesh.dy)
        rib_frac = ((ii - cut_x) / max(mesh.nx - cut_x, 1)) + ((kk - cut_z) / max(mesh.nz - cut_z, 1))
        in_gusset = in_cutout & (np.abs(cy_3d) <= rib_half_w) & (rib_frac <= 0.72)
        void_mask = in_cutout & (~in_gusset)
        non_design[:cut_x, :, -1] = True
        non_design[-1, :, :cut_z] = True
        c = mesh.coords
        fixed_nodes = np.flatnonzero(np.isclose(c[:, 2], mesh.zs[-1]) & (c[:, 0] <= mesh.xs[cut_x] + 1e-6))
        load_nodes = np.flatnonzero(np.isclose(c[:, 0], mesh.Lx) & (c[:, 2] <= mesh.zs[cut_z] + 1e-6))
        arrow_origin = [mesh.Lx, 0.0, float(np.mean(c[load_nodes, 2]))]
    elif eff_preset.geometry_kind == "analysis_holed_plate":
        # A02: Perforated clevis plate with central Y-through circular hole + right shoulder chamfers
        ii, _, kk = np.indices((mesh.nx, mesh.ny, mesh.nz))
        cx_3d = (ii + 0.5) * mesh.dx
        cz_3d = mesh.zs[0] + (kk + 0.5) * mesh.dz
        hole_r = 0.28 * mesh.Lz
        in_hole = np.hypot(cx_3d - 0.5 * mesh.Lx, cz_3d) <= hole_r
        in_chamfer = (cx_3d >= 0.80 * mesh.Lx) & (np.abs(cz_3d) >= 0.34 * mesh.Lz)
        void_mask = (in_hole | in_chamfer) & (ii > 0)
        # Keep a connected solid band on the right load face
        if not np.any(~void_mask[-1, :, :]):
            void_mask[-1, :, mesh.nz // 2] = False
        non_design[0, :, :] = True
        non_design[-1, :, :] = ~void_mask[-1, :, :]
        left_elems = np.flatnonzero(~void_mask.ravel() & (np.repeat(np.arange(mesh.nx), mesh.ny * mesh.nz) == 0))
        right_elems = np.flatnonzero(~void_mask.ravel() & (np.repeat(np.arange(mesh.nx), mesh.ny * mesh.nz) == mesh.nx - 1))
        ln_cand = np.unique(mesh.conn[left_elems].ravel())
        rn_cand = np.unique(mesh.conn[right_elems].ravel())
        fixed_nodes = ln_cand[np.isclose(mesh.coords[ln_cand, 0], 0.0, atol=1e-6)]
        load_nodes = rn_cand[np.isclose(mesh.coords[rn_cand, 0], mesh.Lx, atol=1e-6)]
        arrow_origin = [mesh.Lx, 0.0, float(np.mean(mesh.coords[load_nodes, 2]))]
    elif eff_preset.geometry_kind == "analysis_stepped_ibeam":
        # A03: Stepped 3D I-beam cantilever (web recesses on ±Y + flange height step-down on right)
        ii, jj, kk = np.indices((mesh.nx, mesh.ny, mesh.nz))
        cx_3d = (ii + 0.5) * mesh.dx
        cy_3d = mesh.ys[0] + (jj + 0.5) * mesh.dy
        cz_3d = mesh.zs[0] + (kk + 0.5) * mesh.dz
        web_half_w = max(0.16 * mesh.Ly, 0.55 * mesh.dy)
        web_half_h = 0.32 * mesh.Lz
        in_web_cut = (ii > 0) & (ii < mesh.nx - 1) & (np.abs(cy_3d) > web_half_w) & (np.abs(cz_3d) < web_half_h)
        step_cut = (cx_3d > 0.58 * mesh.Lx) & (ii < mesh.nx - 1) & (np.abs(cz_3d) > max(0.34 * mesh.Lz, 0.55 * mesh.dz))
        void_mask = in_web_cut | step_cut
        non_design[0, :, :] = ~void_mask[0, :, :]
        non_design[-1, :, :] = ~void_mask[-1, :, :]
        fixed_nodes = mesh.axis_A_nodes
        load_nodes = mesh.axis_B_nodes
        arrow_origin = [mesh.Lx, 0.0, 0.0]
    elif eff_preset.geometry_kind == "analysis_arch_portal":
        # A04: Arched hollow portal frame (bottom semi-elliptic arch opening)
        ii, _, kk = np.indices((mesh.nx, mesh.ny, mesh.nz))
        cx_3d = (ii + 0.5) * mesh.dx
        cz_3d = mesh.zs[0] + (kk + 0.5) * mesh.dz
        ell = ((cx_3d - 0.5 * mesh.Lx) / (0.30 * mesh.Lx)) ** 2 + ((cz_3d - mesh.zs[0]) / (0.62 * mesh.Lz)) ** 2
        void_mask = (ell <= 1.0) & (kk < mesh.nz - 1) & (ii > 0) & (ii < mesh.nx - 1)
        non_design[:, :, 0] = ~void_mask[:, :, 0]
        top_load_x = np.abs(cx_3d - 0.5 * mesh.Lx) <= max(0.125 * mesh.Lx, 0.6 * mesh.dx)
        non_design[:, :, -1] = top_load_x[:, :, -1]
        bot_elems_3d = (~void_mask[:, :, 0])
        b_active_3d = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
        b_active_3d[:, :, 0] = bot_elems_3d
        bn_cand = np.unique(mesh.conn[np.flatnonzero(b_active_3d.ravel())].ravel())
        fixed_nodes = bn_cand[np.isclose(mesh.coords[bn_cand, 2], mesh.zs[0], atol=1e-6)]
        t_active_3d = np.zeros((mesh.nx, mesh.ny, mesh.nz), dtype=bool)
        t_active_3d[:, :, -1] = top_load_x[:, :, -1]
        tn_cand = np.unique(mesh.conn[np.flatnonzero(t_active_3d.ravel())].ravel())
        load_nodes = tn_cand[np.isclose(mesh.coords[tn_cand, 2], mesh.zs[-1], atol=1e-6)]
        if fixed_nodes.size == 0:
            fixed_nodes = np.flatnonzero(np.isclose(mesh.coords[:, 2], mesh.zs[0]))
        arrow_origin = [0.5 * mesh.Lx, 0.0, mesh.zs[-1]]
    elif eff_preset.geometry_kind == "analysis_hollow_arm":
        # A05: Hollow box robot arm with 2 side lightening windows + solid end mounting caps
        ii, jj, kk = np.indices((mesh.nx, mesh.ny, mesh.nz))
        cx_3d = (ii + 0.5) * mesh.dx
        cy_3d = mesh.ys[0] + (jj + 0.5) * mesh.dy
        cz_3d = mesh.zs[0] + (kk + 0.5) * mesh.dz
        cap_i = 1 if mesh.nx >= 8 else 0
        inner_x = (ii > cap_i) & (ii < mesh.nx - 1 - cap_i)
        inner_cavity = inner_x & (np.abs(cy_3d) < 0.28 * mesh.Ly) & (np.abs(cz_3d) < 0.28 * mesh.Lz)
        win_x = ((cx_3d >= 0.24 * mesh.Lx) & (cx_3d <= 0.42 * mesh.Lx)) | ((cx_3d >= 0.58 * mesh.Lx) & (cx_3d <= 0.76 * mesh.Lx))
        side_windows = inner_x & win_x & (np.abs(cz_3d) < 0.24 * mesh.Lz)
        void_mask = inner_cavity | side_windows
        non_design[: max(1, cap_i + 1), :, :] = True
        non_design[-max(1, cap_i + 1) :, :, :] = True
        fixed_nodes = mesh.axis_A_nodes
        load_nodes = mesh.axis_B_nodes
        arrow_origin = [mesh.Lx, 0.0, 0.0]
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
    return eff_preset, prob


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
    analysis_type: Literal["static", "dynamic"] = "static",
    E_mpa: float = 70000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2700.0,
    vol_frac: float = 0.35,
    n_iter: int = 20,
    outer_esl_iters: int | None = None,
    inner_esl_iters: int | None = None,
    esl_tol: float = 0.03,
    force_N: list[float] | None = None,
    moment_Nmm: list[float] | None = None,
    load_scale: float = 1.0,
    axis_scales: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    static_loadcases: list[dict[str, Any]] | None = None,
    dynamic_source: str | None = None,
    custom_table: list[dict[str, float]] | None = None,
    process_constraint: str = "none",
    process_axis: int | None = None,
    draw_reverse: bool = False,
    split_index: int | None = None,
    symmetry: str | None = None,
    cyclic_order: int = 4,
    cyclic_axis: int = 0,
    mindim_voxels: int = 1,
    maxdim_mm: float | None = None,
    min_freq_hz: float | None = None,
    max_stress_mpa: float | None = None,
    aggregation: Literal["weighted_sum", "ks_minmax"] = "weighted_sum",
    profiles_dir: str | Path | None = None,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
    mesh_mode: Literal["auto", "itd_hex", "tet4", "tet10", "voxel"] = "auto",
    optimizer: Literal["oc", "nlopt_ccsaq", "nlopt_mma"] = "nlopt_mma",
    solver_mode: Literal["auto", "fem_3d", "hidenn_td", "hidenn_pcg"] = "auto",
    pgd_preset: Literal["base", "balanced", "refined"] | None = None,
    use_chidenn: bool = False,
    use_itd_bc: bool | None = None,
    use_pc_rb: bool | None = None,
    use_rb_recycle: bool | None = None,
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
    dynamic_method: Literal["esl", "modal_adjoint", "direct_adjoint"] = "esl",
    fast_iter: bool = False,
    include_inertia_sensitivity: bool = True,
    normalize_loadcases: bool = False,
    mma_obj_scale: float = 10.0,
    initial_density: float | None = None,
    warm_start_rho: np.ndarray | None = None,
    warm_start_is_design: bool = False,
    continue_state: dict[str, Any] | None = None,
    load_element_indices: list[int] | None = None,
    auto_verify_kratos: bool = False,
    on_step: Any = None,
    cancel_event: Any = None,
    return_result_object: bool = False,
) -> Any:
    """Thin web/CLI adapter delegating directly to `DesignProblem` + `LoadCaseSet`."""
    if load_scale <= 0.0:
        raise ValueError(f"load_scale must be positive, got {load_scale}.")
    if use_pc_rb is not None and use_rb_recycle is not None and bool(use_pc_rb) != bool(use_rb_recycle):
        raise ValueError("Conflicting values passed for use_pc_rb and legacy alias use_rb_recycle.")
    pc_rb_arg = use_pc_rb if use_pc_rb is not None else use_rb_recycle
    eff_to_mesh_mode: Literal["auto", "itd_hex", "voxel"] = (
        "itd_hex" if mesh_mode in ("tet4", "tet10") else mesh_mode
    )
    preset, prob = build_problem_from_preset(
        model_id,
        E_mpa=E_mpa,
        nu=nu,
        density_kg_m3=density_kg_m3,
        nx=nx,
        ny=ny,
        nz=nz,
        mesh_mode=eff_to_mesh_mode,
    )
    if warm_start_rho is not None and np.asarray(warm_start_rho).shape != (prob.mesh.nx, prob.mesh.ny, prob.mesh.nz):
        raise ValueError(
            f"warm_start_rho shape {np.asarray(warm_start_rho).shape} does not match model mesh "
            f"({prob.mesh.nx}, {prob.mesh.ny}, {prob.mesh.nz})."
        )
    if load_element_indices is not None:
        le_idx = np.asarray(load_element_indices, dtype=np.int64).ravel()
        if le_idx.size == 0:
            raise ValueError("load_element_indices must contain at least one element index (or null for default face).")
        if int(le_idx.min()) < 0 or int(le_idx.max()) >= prob.mesh.n_elems:
            raise ValueError(
                f"load_element_indices out of range [0, {prob.mesh.n_elems}): min={int(le_idx.min())}, max={int(le_idx.max())}."
            )
        le_uniq = np.unique(le_idx)
        if np.any(prob.void_mask.ravel()[le_uniq]):
            raise ValueError("load_element_indices must not include void elements.")
        prob.load_nodes = np.unique(prob.mesh.conn[le_uniq].ravel().astype(np.int64))
        prob.arrow_origin = [float(v) for v in np.mean(prob.mesh.coords[prob.load_nodes], axis=0)]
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
            prob.add_loadcase(
                DynamicMBDLoadCase.from_table(
                    custom_table, name="CustomTable", load_scale=load_scale, axis_scales=axis_scales
                )
            )
        elif dynamic_source in ("half_sine", "sine"):
            dyn_syn = _synthetic_dynamic_case(dynamic_source, f_def, m_def, load_scale)
            prob.add_loadcase(replace(dyn_syn, axis_scales=tuple(float(v) for v in axis_scales)))  # type: ignore[arg-type]
        else:
            prof_name = dynamic_source or preset.default_profile or "shank_running_70kg.csv"
            pdir = Path(profiles_dir) if profiles_dir is not None else (Path(__file__).resolve().parents[2] / "data" / "profiles")
            safe_path = _resolve_safe_profile_path(pdir, prof_name)
            prob.add_loadcase(
                DynamicMBDLoadCase.from_csv(safe_path, load_scale=load_scale, axis_scales=axis_scales)
            )

    sym_mode = preset.default_symmetry if symmetry is None else symmetry
    prob.set_manufacturing(
        symmetry=sym_mode,
        process_constraint=process_constraint,
        mindim_voxels=mindim_voxels,
    )
    t0 = time.perf_counter()
    result = prob.solve(
        vol_frac=vol_frac,
        n_iter=n_iter,
        outer_esl_iters=outer_esl_iters,
        inner_esl_iters=inner_esl_iters,
        esl_tol=esl_tol,
        symmetry=sym_mode,
        process_constraint=process_constraint,
        process_axis=process_axis,
        draw_reverse=draw_reverse,
        split_index=split_index,
        cyclic_order=cyclic_order,
        cyclic_axis=cyclic_axis,
        maxdim_mm=maxdim_mm,
        min_freq_hz=min_freq_hz,
        max_stress_mpa=max_stress_mpa,
        adaptive_stress_scale=(max_stress_mpa is not None),
        aggregation=aggregation,
        optimizer=optimizer,
        solver_mode=solver_mode,
        pgd_preset=pgd_preset,
        use_chidenn=use_chidenn,
        use_itd_bc=use_itd_bc,
        use_pc_rb=pc_rb_arg,
        preconditioner=preconditioner,
        fast_iter=fast_iter,
        include_inertia_sensitivity=include_inertia_sensitivity,
        normalize_loadcases=normalize_loadcases,
        mma_obj_scale=mma_obj_scale,
        initial_density=initial_density,
        warm_start_rho=warm_start_rho,
        warm_start_is_design=warm_start_is_design,
        continue_state=continue_state,
        on_step=on_step,
        cancel_event=cancel_event,
        dynamic_method=dynamic_method,
        two_stage_esl_warmstart=(dynamic_method in ("modal_adjoint", "direct_adjoint") and n_iter >= 6),
        auto_verify_kratos_binary=bool(auto_verify_kratos),
    )
    elapsed_s = time.perf_counter() - t0
    payload = result.to_web_payload(asdict(preset), analysis_type=analysis_type)
    eff_solver_out = result.metadata.get("effective_solver", solver_mode)
    resolved_mesh_mode = "itd_hex" if prob.elem_vol_frac is not None else "voxel"
    payload["solver_info"] = {
        "effective_solver": eff_solver_out,
        "effective_preconditioner": result.metadata.get("effective_preconditioner", "none"),
        "direct_backend": result.metadata.get("direct_backend", "scipy_splu"),
        "auto_crossover_dof": (result.metadata.get("router_decision") or {}).get("auto_crossover_dof"),
        "router_decision": result.metadata.get("router_decision"),
        "smart_suggestions": list(result.metadata.get("smart_suggestions", [])),
        "solver_rankings": list(result.metadata.get("solver_rankings", [])),
        "pgd_preset": (result.metadata.get("pgd_preset") if eff_solver_out == "hidenn_td" else None),
        "pgd_refined": bool(result.metadata.get("pgd_refined", False)) if eff_solver_out == "hidenn_td" else False,
        "optimizer": result.metadata.get("constraints", {}).get("optimizer", optimizer),
        "dynamic_method": dynamic_method,
        "use_chidenn": bool(use_chidenn and eff_solver_out != "fem_3d"),
        "use_itd_bc": bool(result.metadata.get("use_itd_bc", False)),
        "use_pc_rb": bool(result.metadata.get("use_pc_rb", result.metadata.get("use_rb_recycle", False))),
        "use_rb_recycle": bool(result.metadata.get("use_rb_recycle", False)),
        "total_pcg_iters": int(result.metadata.get("total_pcg_iters", 0)),
        "total_rb_matvecs": int(result.metadata.get("total_rb_matvecs", 0)),
        "itd_bc_leakage": float(result.metadata.get("itd_bc_leakage", 0.0)),
        "router_advisories": list(result.metadata.get("router_advisories", [])),
        "fast_iter": bool(fast_iter),
        "normalize_loadcases": bool(normalize_loadcases),
        "mma_obj_scale": float(mma_obj_scale),
        "initial_density": initial_density,
        "warm_start": bool(warm_start_rho is not None),
        "mesh_mode": resolved_mesh_mode,
        "requested_mesh_mode": mesh_mode,
        "continue_state": result.metadata.get("continue_state"),
        "load_element_count": 0 if load_element_indices is None else len(load_element_indices),
        "load_node_count": int(np.asarray(prob.load_nodes).size),
        "elapsed_s": round(elapsed_s, 2),
    }
    if return_result_object:
        return payload, result
    return payload
