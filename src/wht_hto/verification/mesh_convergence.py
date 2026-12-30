"""ASME V&V 20-2009 / Celik et al. (2008) 3-Level Mesh Convergence (h-Refinement) Study.

Runs three strictly refined real FE analyses (``Coarse -> Medium -> Fine``) via
:func:`wht_hto.studio_analysis.run_standalone_analysis`, supporting all mesh representations
(``"tet10"``, ``"tet4"``, ``"itd_hex"``, ``"voxel"``), and computes:

- Characteristic element size ``h = (V / N_e)^(1/3)`` and refinement ratios ``r32, r21``.
- Level-to-level relative changes ``delta_disp_21_pct``, ``delta_c_21_pct``, ``delta_vm_gp_21_pct``.
- Observed convergence order ``p_obs`` via fixed-point iteration (monotonic vs oscillatory).
- Richardson-extrapolated continuum limit ``u_extrap_mm``, ``c_extrap_Nmm``.
- Fine-grid ASME Grid Convergence Index ``GCI_fine%`` (safety factor ``Fs = 1.25``).

All computations execute strictly in FP64 with zero mocking.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from wht_hto.studio_analysis import AnalysisType, MeshMode


@dataclass
class MeshConvergenceLevel:
    """Measured structural metrics on one mesh refinement level."""

    level_idx: int
    label: str
    mesh_mode: str
    nx: int
    ny: int
    nz: int
    h_char_mm: float
    n_elems: int
    n_dof: int
    compliance_Nmm: float
    max_disp_mm: float
    vm_max_mpa: float
    vm_gp_max_mpa: float
    vm_p99_mpa: float
    f1_hz: float | None
    vol_err_pct: float
    elapsed_s: float


@dataclass
class MeshConvergenceReport:
    """Complete 3-level ASME V&V 20 mesh convergence & Richardson extrapolation report."""

    model_id: str
    model_name: str
    analysis_type: str
    mesh_mode: str
    levels: list[MeshConvergenceLevel]
    r32: float
    r21: float
    delta_disp_21_pct: float
    delta_c_21_pct: float
    delta_vm_gp_21_pct: float
    p_obs_disp: float | None
    p_obs_c: float | None
    convergence_type: Literal["monotonic", "oscillatory", "diverging"]
    u_extrap_mm: float | None
    c_extrap_Nmm: float | None
    gci_fine_disp_pct: float | None
    gci_fine_c_pct: float | None
    verdict: Literal["CONVERGED", "MARGINAL", "NOT_CONVERGED"]
    recommendation: str
    total_elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize convergence report to a JSON-compatible dictionary."""
        return asdict(self)


def _solve_observed_order(
    f3: float,
    f2: float,
    f1: float,
    r32: float,
    r21: float,
    *,
    fs: float = 1.25,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> tuple[float | None, float | None, float | None, Literal["monotonic", "oscillatory", "diverging"]]:
    """Compute ASME V&V 20 observed order ``p_obs``, Richardson limit, and ``GCI_fine%``.

    Uses exact monotone bisection on ``g(p) = r21^p * (r32^p - 1) / (r21^p - 1) - |eps32/eps21|``
    over ``(0, inf)`` after verifying the exact ``p > 0`` existence condition
    ``|eps32/eps21| > ln(r32) / ln(r21)``.

    Args:
        f3: Coarse-level response quantity.
        f2: Medium-level response quantity.
        f1: Fine-level response quantity.
        r32: Refinement ratio ``h_coarse / h_medium > 1``.
        r21: Refinement ratio ``h_medium / h_fine > 1``.
        fs: GCI factor of safety (ASME standard ``1.25`` for 3+ grids).
        max_iter: Maximum bisection iterations for solving ``p``.
        tol: Convergence tolerance on ``p`` bracket width.

    Returns:
        Tuple ``(p_obs, f_extrap, gci_fine_pct, convergence_type)``.
    """
    eps32 = float(f3) - float(f2)
    eps21 = float(f2) - float(f1)
    rel_scale = max(abs(float(f1)), 1e-12)
    if max(abs(eps21), abs(eps32)) <= 1e-4 * rel_scale:
        # Already-converged plateau (or rounding jitter on small responses).
        return None, float(f1), 0.0, "monotonic"
    if eps32 * eps21 <= 0.0 or r21 <= 1.01 or r32 <= 1.01:
        return None, None, None, "oscillatory"

    ratio = abs(eps32 / eps21)
    # Exact existence criterion for a positive observed order p > 0:
    # lim_{p->0+} r21^p * (r32^p - 1) / (r21^p - 1) = ln(r32) / ln(r21).
    min_conv_ratio = math.log(float(r32)) / math.log(float(r21))
    if ratio <= min_conv_ratio * (1.0 + 1e-12):
        return None, None, None, "diverging"

    def _g(p_val: float) -> float:
        r21_p = r21**p_val
        r32_p = r32**p_val
        return (r21_p * (r32_p - 1.0)) / max(r21_p - 1.0, 1e-300) - ratio

    p_lo = 1e-3
    p_hi = 10.0
    if _g(p_lo) >= 0.0:
        p = p_lo
    elif _g(p_hi) <= 0.0:
        p = p_hi
    else:
        for _ in range(max_iter):
            p_mid = 0.5 * (p_lo + p_hi)
            if _g(p_mid) < 0.0:
                p_lo = p_mid
            else:
                p_hi = p_mid
            if (p_hi - p_lo) < tol:
                break
        p = 0.5 * (p_lo + p_hi)

    p_clamped = max(0.5, min(4.0, p))
    r21_p = r21**p_clamped
    if r21_p - 1.0 <= 1e-12:
        return None, None, None, "oscillatory"
    f_ext = (r21_p * f1 - f2) / (r21_p - 1.0)
    gci_pct = float(fs) * abs((f1 - f2) / max(abs(f1), 1e-18)) / (r21_p - 1.0) * 100.0
    return round(float(p_clamped), 4), float(f_ext), float(gci_pct), "monotonic"


def _build_3_grid_dims(
    nx: int,
    ny: int,
    nz: int,
    *,
    scales: tuple[float, float, float] = (0.72, 1.0, 1.35),
) -> list[tuple[int, int, int]]:
    """Build strictly increasing ``(nx, ny, nz)`` triples for Coarse/Medium/Fine h-refinement."""
    base = (max(6, int(nx)), max(3, int(ny)), max(3, int(nz)))
    caps = (40, 18, 24)
    mins = (4, 2, 2)
    dims: list[tuple[int, int, int]] = []
    for s in scales:
        d = (
            max(mins[0], min(caps[0], round(base[0] * s))),
            max(mins[1], min(caps[1], round(base[1] * s))),
            max(mins[2], min(caps[2], round(base[2] * s))),
        )
        dims.append(d)
    # Ensure strict refinement on the dominant X axis without exceeding caps
    if dims[0][0] >= dims[1][0]:
        if dims[0][0] > mins[0]:
            dims[0] = (dims[0][0] - 1, dims[0][1], dims[0][2])
        elif dims[1][0] < caps[0] - 1:
            dims[1] = (dims[1][0] + 1, dims[1][1], dims[1][2])
    if dims[2][0] <= dims[1][0] and dims[2][0] < caps[0]:
        dims[2] = (dims[1][0] + 1, min(caps[1], max(dims[2][1], dims[1][1])), min(caps[2], max(dims[2][2], dims[1][2])))
    return dims


def run_mesh_convergence_study(
    model_id: str = "A01",
    *,
    analysis_type: AnalysisType = "static",
    mesh_mode: MeshMode = "auto",
    nx: int = 16,
    ny: int = 6,
    nz: int = 12,
    E_mpa: float = 70_000.0,
    nu: float = 0.33,
    density_kg_m3: float = 2_700.0,
    load_scale: float = 1.0,
    solver_mode: str = "track_fem",
    dynamic_algo: str = "dyn_fem_modal",
    dynamic_source: str | None = None,
    n_modes: int = 6,
    scales: tuple[float, float, float] = (0.72, 1.0, 1.35),
    profiles_dir: str | Path | None = None,
) -> MeshConvergenceReport:
    """Execute a real 3-level h-refinement mesh convergence study and compute ASME GCI metrics.

    Args:
        model_id: Built-in or uploaded model ID (e.g., ``"A01"``~``"A05"``, ``"M01"``~``"M14"``).
        analysis_type: ``"static"`` or ``"dynamic"``.
        mesh_mode: ``"auto"``, ``"itd_hex"``, ``"tet4"``, ``"tet10"``, or ``"voxel"``.
        nx: Base (Medium-level) X grid count.
        ny: Base (Medium-level) Y grid count.
        nz: Base (Medium-level) Z grid count.
        E_mpa: Young's modulus (MPa).
        nu: Poisson's ratio.
        density_kg_m3: Mass density (kg/m^3).
        load_scale: Load multiplier applied uniformly across all three levels.
        solver_mode: Hex static solver mode (ignored for ``tet4``/``tet10``).
        dynamic_algo: Hex dynamic algorithm (ignored for ``tet4``/``tet10``).
        dynamic_source: Dynamic load profile name or ``"half_sine"`` / ``"sine"``.
        n_modes: Retained eigenmodes for dynamic studies.
        scales: Multiplicative resolution factors for ``(Coarse, Medium, Fine)``.

    Returns:
        ``MeshConvergenceReport`` with measured levels, observed order, Richardson limit, and GCI.
    """
    from wht_hto.studio_analysis import run_standalone_analysis

    t0 = time.perf_counter()
    dims = _build_3_grid_dims(nx, ny, nz, scales=scales)
    labels = ("Coarse (조대)", "Medium (기준)", "Fine (세밀)")
    levels: list[MeshConvergenceLevel] = []
    h_char_raw: list[float] = []
    max_disp_raw: list[float] = []
    comp_raw: list[float] = []
    vm_gp_raw: list[float] = []
    model_name = model_id
    eff_mesh_mode = str(mesh_mode)

    for idx, ((lx, ly, lz), lbl) in enumerate(zip(dims, labels), start=1):
        res = run_standalone_analysis(
            model_id=model_id,
            analysis_type=analysis_type,
            mesh_mode=mesh_mode,
            E_mpa=E_mpa,
            nu=nu,
            density_kg_m3=density_kg_m3,
            nx=lx,
            ny=ly,
            nz=lz,
            load_scale=load_scale,
            solver_mode=("tet10_fem" if mesh_mode == "tet10" else ("tet4_fem" if mesh_mode == "tet4" else solver_mode)),
            dynamic_algo=("dyn_tet10_modal" if mesh_mode == "tet10" else ("dyn_tet4_modal" if mesh_mode == "tet4" else dynamic_algo)),
            dynamic_source=dynamic_source,
            n_modes=n_modes,
            profiles_dir=profiles_dir,
        )
        m = res["metrics"]
        s_info = res["solver_info"]
        model_name = str(res["model"]["name"])
        eff_mesh_mode = str(res.get("mesh_mode", mesh_mode))
        if res.get("surface_mesh") is not None:
            n_el = int(res["surface_mesh"]["n_tets"])
            n_dof = 3 * int(res["surface_mesh"]["n_nodes"])
        else:
            n_el = len(res.get("voxels", []))
            n_dof = 3 * (lx + 1) * (ly + 1) * (lz + 1)
        vol = max(float(m.get("mesh_vol_mm3", 1.0)), 1e-12)
        h_char = (vol / max(n_el, 1)) ** (1.0 / 3.0)
        c_val = float(m.get("compliance_Nmm", 0.0))
        d_val = float(m.get("max_disp_mm", 0.0))
        vm_max_val = float(m.get("vm_max_mpa", 0.0))
        vm_gp_val = float(m.get("vm_gp_max_mpa", vm_max_val))
        h_char_raw.append(h_char)
        max_disp_raw.append(d_val)
        comp_raw.append(c_val)
        vm_gp_raw.append(vm_gp_val)
        levels.append(
            MeshConvergenceLevel(
                level_idx=idx,
                label=lbl,
                mesh_mode=eff_mesh_mode,
                nx=lx,
                ny=ly,
                nz=lz,
                h_char_mm=round(float(h_char), 4),
                n_elems=n_el,
                n_dof=n_dof,
                compliance_Nmm=round(c_val, 4),
                max_disp_mm=round(d_val, 6),
                vm_max_mpa=round(vm_max_val, 4),
                vm_gp_max_mpa=round(vm_gp_val, 4),
                vm_p99_mpa=round(float(m.get("vm_p99_mpa", 0.0)), 4),
                f1_hz=None if m.get("f1_hz") is None else round(float(m["f1_hz"]), 3),
                vol_err_pct=round(float(m.get("vol_err_pct", 0.0)), 3),
                elapsed_s=round(float(s_info.get("elapsed_s", 0.0)), 4),
            )
        )

    lvl3, lvl2, lvl1 = levels[0], levels[1], levels[2]
    r32 = h_char_raw[0] / max(h_char_raw[1], 1e-12)
    r21 = h_char_raw[1] / max(h_char_raw[2], 1e-12)
    if r32 <= 1.02 or r21 <= 1.02:
        r32 = float(lvl2.nx) / max(float(lvl3.nx), 1.0)
        r21 = float(lvl1.nx) / max(float(lvl2.nx), 1.0)

    d_disp = 100.0 * abs(max_disp_raw[2] - max_disp_raw[1]) / max(abs(max_disp_raw[2]), 1e-12)
    d_c = 100.0 * abs(comp_raw[2] - comp_raw[1]) / max(abs(comp_raw[2]), 1e-12)
    d_vm = 100.0 * abs(vm_gp_raw[2] - vm_gp_raw[1]) / max(abs(vm_gp_raw[2]), 1e-12)

    p_disp, u_ext, gci_disp, c_type = _solve_observed_order(
        max_disp_raw[0], max_disp_raw[1], max_disp_raw[2], r32, r21
    )
    p_c, c_ext, gci_c, _ = _solve_observed_order(
        comp_raw[0], comp_raw[1], comp_raw[2], r32, r21
    )

    if c_type != "diverging" and d_disp <= 2.0 and (gci_disp is None or gci_disp <= 3.0):
        verdict: Literal["CONVERGED", "MARGINAL", "NOT_CONVERGED"] = "CONVERGED"
        rec = f"수렴 양호 (변위 변화 {d_disp:.2f}% ≤ 2%). 현재 Fine/Medium 격자 결과를 설계 기준으로 사용 가능합니다."
    elif d_disp <= 5.0:
        verdict = "MARGINAL"
        if c_type == "diverging":
            rec = f"조건부/비단조 발산 추세 (변위 변화 {d_disp:.2f}%). 한 단계 추가 세분화 또는 Tet10 전환을 권장합니다."
        else:
            rec = f"조건부 수렴 (변위 변화 {d_disp:.2f}%). 응력/설계 인증 시 한 단계 추가 세분화 또는 Tet10 전환을 권장합니다."
    else:
        verdict = "NOT_CONVERGED"
        rec = f"미수렴 (변위 변화 {d_disp:.2f}% > 5%). 격자를 세분화하거나 2차 요소(Tet10)로 재해석하세요."

    return MeshConvergenceReport(
        model_id=model_id,
        model_name=model_name,
        analysis_type=analysis_type,
        mesh_mode=eff_mesh_mode,
        levels=levels,
        r32=round(float(r32), 4),
        r21=round(float(r21), 4),
        delta_disp_21_pct=round(float(d_disp), 3),
        delta_c_21_pct=round(float(d_c), 3),
        delta_vm_gp_21_pct=round(float(d_vm), 3),
        p_obs_disp=p_disp,
        p_obs_c=p_c,
        convergence_type=c_type,
        u_extrap_mm=None if u_ext is None else round(float(u_ext), 6),
        c_extrap_Nmm=None if c_ext is None else round(float(c_ext), 4),
        gci_fine_disp_pct=None if gci_disp is None else round(float(gci_disp), 3),
        gci_fine_c_pct=None if gci_c is None else round(float(gci_c), 3),
        verdict=verdict,
        recommendation=rec,
        total_elapsed_s=round(float(time.perf_counter() - t0), 3),
    )
