"""Benchmark-backed Adaptive Solver Advisor for WHT-HTO (FP64, zero mocking).

Inspects both the user's **problem characteristics** (DoF, grid evenness, aspect ratio,
mesh type, loadcase count, BCs, constraints, matrix symmetry, parametric query count) and
**runtime hardware/backends** (RAM/VRAM, PyPARDISO, Warp / ``warp.fem``, CUDA, Kratos,
optional ``pyFANTOM``), then ranks all candidate solvers in recommended order with:

- **Estimated peak memory (MB)** & OOM budget warning (analytical FP64 model)
- **Verified benchmark speed evidence** (measured ``WHT-HTO`` runs; roadmap/external engines
  are labeled honestly as unmeasured locally)
- **Verified benchmark accuracy evidence** (``IoU``, ``ΔC%``, ``u_L2``, ``+ITD`` BC leakage)
- **Executable ``solve_kwargs``** for every ``ready`` candidate

Examples:
    >>> from wht_hto import DesignProblem, ForceLoadCase
    >>> prob = DesignProblem.from_box(nx=32, ny=12, nz=12, Lx=320, Ly=120, Lz=120)
    >>> prob.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
    >>> advice = prob.recommend_solvers(n_iter=20)
    >>> print(advice.format_table())
    >>> res = prob.solve(vol_frac=0.35, n_iter=20, **advice.top_ready.solve_kwargs)
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
from dataclasses import dataclass, field
from typing import Any, Literal

from wht_hto.solvers.direct_solver import is_pardiso_available
from wht_hto.solvers.smart_router import (
    AUTO_CAD_FILL_RATIO_WARN,
    AUTO_GMG_MAX_ASPECT_RATIO,
    AUTO_GMG_MAX_LOADCASES,
    AUTO_GMG_MIN_DOF_CPU,
    AUTO_GMG_MIN_DOF_CUDA,
    AUTO_HIDENN_PCG_MIN_DOF,
    AUTO_HIDENN_PCG_MIN_DOF_PARDISO,
    AUTO_MULTI_RHS_DIRECT_MAX_DOF,
    AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO,
    AUTO_MULTI_RHS_THRESHOLD,
    resolve_smart_solver_plan,
)

MeshType = Literal["structured_h8", "unstructured_tet4", "unstructured_tet10", "unstructured_hex8"]
MatrixType = Literal["spd", "symmetric_indefinite", "nonsymmetric"]
CandidateStatus = Literal["ready", "roadmap", "installable", "unavailable"]
MemoryTier = Literal["극저", "초저", "보통", "높음"]

_BYTES_PER_MB: float = 1024.0 * 1024.0
_OOM_SAFETY_RATIO: float = 0.75


@dataclass(frozen=True)
class HardwareProfile:
    """Detected local hardware & installed solver ecosystem profile."""

    total_ram_mb: float | None
    available_ram_mb: float | None
    cpu_count: int
    cuda_available: bool
    cuda_device_name: str | None
    vram_total_mb: float | None
    vram_free_mb: float | None
    warp_available: bool
    warp_fem_available: bool
    pardiso_available: bool
    kratos_available: bool
    pyfantom_available: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware profile cleanly for JSON / Studio API responses."""
        return {
            "total_ram_mb": None if self.total_ram_mb is None else round(self.total_ram_mb, 1),
            "available_ram_mb": None if self.available_ram_mb is None else round(self.available_ram_mb, 1),
            "cpu_count": int(self.cpu_count),
            "cuda_available": bool(self.cuda_available),
            "cuda_device_name": self.cuda_device_name,
            "vram_total_mb": None if self.vram_total_mb is None else round(self.vram_total_mb, 1),
            "vram_free_mb": None if self.vram_free_mb is None else round(self.vram_free_mb, 1),
            "warp_available": bool(self.warp_available),
            "warp_fem_available": bool(self.warp_fem_available),
            "pardiso_available": bool(self.pardiso_available),
            "kratos_available": bool(self.kratos_available),
            "pyfantom_available": bool(self.pyfantom_available),
        }


def _probe_system_memory_mb() -> tuple[float | None, float | None]:
    """Query total and available physical RAM (MB) without external dependencies."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return stat.ullTotalPhys / _BYTES_PER_MB, stat.ullAvailPhys / _BYTES_PER_MB
        except (OSError, AttributeError, ValueError):
            return None, None
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                    info[parts[0]] = int(parts[1])
        if "MemTotal:" in info and "MemAvailable:" in info:
            return info["MemTotal:"] / 1024.0, info["MemAvailable:"] / 1024.0
    except OSError:
        return None, None
    return None, None


def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


_STATIC_HW_CAPS: dict[str, Any] | None = None


def _probe_static_capabilities() -> dict[str, Any]:
    """Probe and cache static solver/GPU capabilities once per process."""
    global _STATIC_HW_CAPS
    if _STATIC_HW_CAPS is not None:
        return _STATIC_HW_CAPS
    cpu_cnt = int(os.cpu_count() or 1)
    warp_ok = False
    warp_fem_ok = False
    cuda_ok = False
    cuda_name: str | None = None
    vram_total: float | None = None
    try:
        import warp as wp  # type: ignore

        warp_ok = True
        warp_fem_ok = _module_exists("warp.fem")
        wp.init()
        cuda_ok = bool(wp.is_cuda_available())
        if cuda_ok:
            try:
                dev = wp.get_device("cuda:0")
                cuda_name = str(getattr(dev, "name", "CUDA GPU"))
                total_b = getattr(dev, "total_memory", None)
                if total_b is not None:
                    vram_total = float(total_b) / _BYTES_PER_MB
            except (RuntimeError, AttributeError, ValueError):
                cuda_name = "CUDA GPU"
    except (ImportError, OSError, RuntimeError):
        pass

    _STATIC_HW_CAPS = {
        "cpu_count": cpu_cnt,
        "warp_available": warp_ok,
        "warp_fem_available": warp_fem_ok,
        "cuda_available": cuda_ok,
        "cuda_device_name": cuda_name,
        "vram_total_mb": vram_total,
        "pardiso_available": bool(is_pardiso_available()),
        "kratos_available": _module_exists("KratosMultiphysics"),
        "pyfantom_available": _module_exists("pyfantom"),
    }
    return _STATIC_HW_CAPS


def probe_hardware_profile() -> HardwareProfile:
    """Safely probe local RAM, CPU count, CUDA/VRAM, Warp, PyPARDISO, Kratos, and pyFANTOM.

    Static library/device flags are cached once per process, while dynamic free RAM/VRAM
    is refreshed on every call.
    """
    total_ram, avail_ram = _probe_system_memory_mb()
    caps = _probe_static_capabilities()
    vram_free: float | None = None
    if caps["cuda_available"]:
        try:
            import warp as wp  # type: ignore

            dev = wp.get_device("cuda:0")
            free_b = getattr(dev, "free_memory", None)
            if free_b is not None:
                vram_free = float(free_b) / _BYTES_PER_MB
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
            pass

    return HardwareProfile(
        total_ram_mb=total_ram,
        available_ram_mb=avail_ram,
        cpu_count=int(caps["cpu_count"]),
        cuda_available=bool(caps["cuda_available"]),
        cuda_device_name=caps["cuda_device_name"],
        vram_total_mb=caps["vram_total_mb"],
        vram_free_mb=vram_free,
        warp_available=bool(caps["warp_available"]),
        warp_fem_available=bool(caps["warp_fem_available"]),
        pardiso_available=bool(caps["pardiso_available"]),
        kratos_available=bool(caps["kratos_available"]),
        pyfantom_available=bool(caps["pyfantom_available"]),
    )


def estimate_solver_memory_mb(
    solver_id: str,
    *,
    n_dof: int,
    n_elems: int,
    n_loadcases: int = 1,
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
    pardiso_available: bool = True,
) -> tuple[float, MemoryTier, str]:
    """Estimate peak FP64 working memory (MB) analytically for a candidate solver.

    Uses standard 3D H8 sparsity bounds (no random numbers, deterministic FP64 sizing):
    - Matrix-Free L0 solvers store element stiffnesses + PCG/RB vectors only (``0 B 3D K``).
    - Sparse direct solvers include empirical 3D nested-dissection fill-in ``O(N^1.35)``.
    - ``warp.fem`` BSR stores explicit 3x3 blocks (~27 neighbors) + preconditioner workspace.
    """
    nd = max(int(n_dof), 1)
    ne = max(int(n_elems), 1)
    nlc = max(int(n_loadcases), 1)
    n_nodes = max(nd / 3.0, 1.0)

    vec_b = nd * 8.0
    rhs_b = nd * nlc * 8.0

    if solver_id == "track_a_td":
        n_modes = 24
        bytes_est = ((nx + ny + nz) * 3.0 * n_modes * 8.0) + ne * 8.0 * 3.0 + 2.0 * vec_b
        detail = "0 B 3D K · 1D 인자 텐서만 저장"
    elif solver_id == "track_a_pc_rb_bj":
        # E_3d + rho/grad + ~10 PCG vectors + up to 10 RB basis vectors
        bytes_est = ne * 48.0 + 20.0 * vec_b + n_nodes * 9.0 * 8.0 + rhs_b
        detail = "0 B 3D K · 3×3 블록 대각 + RB 10기저"
    elif solver_id == "track_a_pc_rb_gmg":
        # L0 matrix-free + L1+ (1/8) Galerkin CSR + block inv/smoothers/RB
        coarse_csr_b = (ne / 8.0) * 27.0 * 9.0 * 12.0
        bytes_est = ne * 56.0 + 24.0 * vec_b + 1.18 * (n_nodes * 9.0 * 8.0) + coarse_csr_b + rhs_b
        detail = "0 B Fine K · L1+ Galerkin CSR + RB 10기저"
    elif solver_id == "pyfantom_external":
        # L0 matrix-free + L1+ (1/8) Galerkin CSR + W-Cycle
        coarse_csr_b = (ne / 8.0) * 27.0 * 9.0 * 12.0
        bytes_est = ne * 64.0 + 18.0 * vec_b + coarse_csr_b + rhs_b
        detail = "L0 Matrix-Free + L1+(1/8) Galerkin CSR"
    elif solver_id == "track_b_pc_rb":
        # 7 snapshot POD basis + online PC+RB working set
        bytes_est = 7.0 * vec_b + ne * 48.0 + 22.0 * vec_b + n_nodes * 9.0 * 8.0 + rhs_b
        detail = "POD 7스냅샷 기저 + 온라인 +PC+RB"
    elif solver_id == "warp_fem_bsr":
        # Explicit 3x3 BSR matrix (~27 neighbor blocks/node) + FSAI/TemporaryStore workspace
        bsr_b = n_nodes * 27.0 * (9.0 * 8.0 + 4.0)
        bytes_est = bsr_b * 1.45 + 16.0 * vec_b + rhs_b
        detail = "명시적 3×3 BsrMatrix + FSAI/Temp 버퍼"
    elif solver_id == "track_fem_pardiso":
        nnz_est = n_nodes * 27.0 * 9.0
        sparse_b = nnz_est * 12.0
        # 3D fill-in scales roughly as N^1.35; SuperLU generally needs ~1.7x more memory than MKL SPD.
        fill_mult = 1.0 if pardiso_available else 1.7
        factor_b = 1.25 * (nd**1.35) * 8.0 * fill_mult
        bytes_est = sparse_b + factor_b + 8.0 * vec_b + rhs_b
        backend_lbl = "PyPARDISO SPD" if pardiso_available else "SuperLU LU"
        detail = f"3D 희소 K + {backend_lbl} Fill-in"
    elif solver_id == "kratos_only":
        nnz_est = n_nodes * 27.0 * 9.0
        factor_b = 1.25 * (nd**1.35) * 8.0 * 1.8
        bytes_est = (nnz_est * 14.0 + factor_b) * 1.35 + ne * 256.0 + rhs_b
        detail = "Kratos ModelPart + Sparse LU"
    else:
        raise ValueError(f"Unknown solver_id={solver_id!r}")

    est_mb = max(round(bytes_est / _BYTES_PER_MB, 2), 0.1)
    bytes_per_elem = bytes_est / ne
    if bytes_per_elem < 80.0:
        tier: MemoryTier = "극저"
    elif bytes_per_elem < 550.0:
        tier = "초저"
    elif bytes_per_elem < 4000.0:
        tier = "보통"
    else:
        tier = "높음"
    return est_mb, tier, detail


@dataclass(frozen=True)
class SolverCandidate:
    """Single ranked candidate solver entry with benchmark-grounded metrics."""

    rank: int
    solver_id: str
    name: str
    status: CandidateStatus
    eligible: bool
    recommended_score: float
    speed_score: float
    memory_score: float
    accuracy_score: float
    est_peak_mem_mb: float
    memory_tier: MemoryTier
    memory_detail: str
    oom_risk: bool
    benchmark_speed: str
    benchmark_accuracy: str
    benchmark_source: str
    rationale: str
    caveat: str | None
    solve_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate cleanly for JSON / Studio UI."""
        return {
            "rank": int(self.rank),
            "solver_id": self.solver_id,
            "name": self.name,
            "status": self.status,
            "eligible": bool(self.eligible),
            "recommended_score": round(float(self.recommended_score), 1),
            "speed_score": round(float(self.speed_score), 1),
            "memory_score": round(float(self.memory_score), 1),
            "accuracy_score": round(float(self.accuracy_score), 1),
            "est_peak_mem_mb": round(float(self.est_peak_mem_mb), 2),
            "memory_tier": self.memory_tier,
            "memory_detail": self.memory_detail,
            "oom_risk": bool(self.oom_risk),
            "benchmark_speed": self.benchmark_speed,
            "benchmark_accuracy": self.benchmark_accuracy,
            "benchmark_source": self.benchmark_source,
            "rationale": self.rationale,
            "caveat": self.caveat,
            "solve_kwargs": dict(self.solve_kwargs),
        }


@dataclass(frozen=True)
class SolverRecommendationReport:
    """Full ranked solver advisory report with formatted Markdown/ASCII table."""

    problem_summary: dict[str, Any]
    hardware: HardwareProfile
    candidates: list[SolverCandidate]
    top_ready: SolverCandidate | None
    memory_budget_mb: float | None

    def format_table(self, *, markdown: bool = True) -> str:
        """Format ranked recommendations with Memory, Speed, and Accuracy benchmark evidence."""
        ps = self.problem_summary
        hw = self.hardware
        ram_txt = f"{hw.available_ram_mb:.0f} MB" if hw.available_ram_mb is not None else "미확인"
        gpu_txt = f"{hw.cuda_device_name} (VRAM {hw.vram_free_mb:.0f} MB)" if hw.cuda_available and hw.vram_free_mb else ("CUDA 활성" if hw.cuda_available else "CPU 전용")
        header = [
            "### Adaptive Solver Advisor 추천 순위표",
            f"- **문제**: `{ps['mesh_type']}` `{ps['nx']}×{ps['ny']}×{ps['nz']}` (`{ps['n_dof']:,} DoF`, 하중 `{ps['n_loadcases']}`개, 채움률 `{ps['fill_ratio']*100:.1f}%`, 행렬 `{ps['matrix_type']}`)",
            f"- **환경**: `{gpu_txt}` · 가용 RAM `{ram_txt}` · `PyPARDISO={'ON' if hw.pardiso_available else 'OFF'}` · `Warp={'ON' if hw.warp_available else 'OFF'}` · `warp.fem={'ON' if hw.warp_fem_available else 'OFF'}` · `pyFANTOM={'ON' if hw.pyfantom_available else '미설치'}`",
        ]
        if self.memory_budget_mb is not None:
            header.append(f"- **메모리 예산**: `{self.memory_budget_mb:.0f} MB` (75% 초과 시 OOM 경고 및 자동 강등)")
        header.append("")

        if markdown:
            lines = [
                *header,
                "| 순위 | 솔버 | 상태 | 점수 | 예상 메모리 | 벤치마크 속도 근거 | 벤치마크 정확도 근거 | 추천/제외 사유 |",
                "| :---: | :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
            ]
            for c in self.candidates:
                rk = f"**{c.rank}**" if c.eligible and c.rank == 1 else (str(c.rank) if c.eligible else "-")
                st_lbl = {
                    "ready": "READY",
                    "roadmap": "ROADMAP",
                    "installable": "INSTALLABLE",
                    "unavailable": "UNAVAIL",
                }[c.status]
                mem_lbl = f"`{c.est_peak_mem_mb:.1f} MB` ({c.memory_tier}{', OOM!' if c.oom_risk else ''})"
                note = c.rationale if not c.caveat else f"{c.rationale} *(주의: {c.caveat})*"
                lines.append(
                    f"| {rk} | {c.name} | `{st_lbl}` | {c.recommended_score:.1f} | {mem_lbl} | "
                    f"{c.benchmark_speed} | {c.benchmark_accuracy} | {note} |"
                )
        else:
            lines = [*header]
            for c in self.candidates:
                rk = f"#{c.rank}" if c.eligible else "[제외]"
                lines.append(
                    f"{rk:>6} {c.name:<38} [{c.status:<11}] {c.recommended_score:5.1f}점 | "
                    f"{c.est_peak_mem_mb:7.1f} MB ({c.memory_tier}) | 속도: {c.benchmark_speed} | 정확도: {c.benchmark_accuracy}"
                )

        if self.top_ready is not None:
            lines.append("")
            lines.append(
                f"> **1순위 즉시 실행(`READY`)**: **{self.top_ready.name}** — `solve_kwargs={self.top_ready.solve_kwargs}`"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete report for JSON / Studio REST API."""
        return {
            "problem_summary": dict(self.problem_summary),
            "hardware": self.hardware.to_dict(),
            "memory_budget_mb": None if self.memory_budget_mb is None else round(float(self.memory_budget_mb), 1),
            "top_ready_id": self.top_ready.solver_id if self.top_ready is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _benchmark_evidence(pardiso_available: bool) -> dict[str, tuple[str, str, str]]:
    """Return strictly verified WHT-HTO benchmark evidence tuples ``(speed, accuracy, source)``."""
    fem_ev = (
        (
            "실제 TO: 16×8×8 1.03s · 24×8×10 3.77s · 32×12×12 3.17s · 48×16×16 7.57s (단일 121k 5.28s)",
            "IoU 100.0% · ΔC 0.00% (err 4.7e-14~3.0e-13)",
            "v3.30.0 실측 (MKL 2026.3, Kratos 10.4.4 정합)",
        )
        if pardiso_available
        else (
            "실제 TO: 16×8×8 4.33s · 24×8×10 6.23s · 32×12×12 30.99s (SuperLU 기준선)",
            "IoU 100.0% · ΔC 0.00% (정확 직접해)",
            "v3.30.0 실측 (SciPy SuperLU, --extra pardiso 미설치)",
        )
    )
    return {
        "track_fem_pardiso": fem_ev,
        "track_a_pc_rb_bj": (
            "TO 24×8×10 4.59s · 32×12×12 8.14s (vs SuperLU 1.33~4.30×, vs PyPARDISO 중형 열세)",
            "IoU 100.0% · ΔC 0.00% (Kratos 1.19e-12, +ITD leak=0.0)",
            "v3.30.0 / S10~S15 분리 실측 (0 B 3D K)",
        ),
        "track_a_pc_rb_gmg": (
            "121k 단일 1.83s(균일)/3.07s(sharp01) vs PyPARDISO 5.28s · TO 48×16×16 13.06s(216it)",
            "IoU 100.0% · ΔC <1e-4% (Gather 1.9e-16, Galerkin P^T K P <1e-13, +ITD leak=0.0)",
            "v3.28~v3.30 실측 (Hybrid-GMG + PyPARDISO 최하위, 0 B Fine K)",
        ),
        "track_b_pc_rb": (
            "ID 온라인 1.74~4.68× (N_be=5~10회, 오프라인 19~33s)",
            "ID IoU 86.3~96.0% · ΔC 0.35~5.57% (OOD 43.6~69.8% 주의)",
            "v3.19~v3.24 실측 (Stage T T01~T06 Kratos 10.4.4)",
        ),
        "track_a_td": (
            "v3.29 PGD 캐시·Warm(12.8×↑): 121k DoF 0.40s(4.5× vs GMG, 1.5 MB) · 24×8×10 TO 7.9~11.5s",
            "단일 121k ΔC -0.10~-0.44% · 24×8×10 TO Bal 72.5% / Bal+ITD 90.1%(cp_err=0)",
            "v3.29.0 공정 재벤치마크 (4k~121k DoF + 15it TO)",
        ),
        "kratos_only": (
            "S06(30×6×10) 28.4s (~0.3× vs PCG)",
            "IoU 100.0% · ΔC 0.00% (최종 독립 인증 기준선)",
            "v3.0~v3.24 실측 (Kratos 10.4.4)",
        ),
        "warp_fem_bsr": (
            "GPU BSR+FSAI/MultiRHS 고속 기대 (로컬 미실측 — Phase W2)",
            "체적적합 Tet4/Tet10/Hex8 정확 FEM 기대 (로컬 미실측)",
            "warp-lang 1.20.1 API 실사 (Phase W2 로드맵)",
        ),
        "pyfantom_external": (
            "대형 정형 3D L0 Matrix-Free + L1+ Galerkin W-Cycle 고속 (로컬 미실측)",
            "정확 PCG-MG 기준 (외부 패키지 문헌 기준, 미실측)",
            "Nobari et al. pyFANTOM 문헌 (선택 비교 대상)",
        ),
    }


def _memory_score(est_mb: float, budget_mb: float | None, tier: MemoryTier) -> tuple[float, bool]:
    """Score memory efficiency in ``[0, 100]`` and flag OOM risk if exceeding 75% budget."""
    tier_base = {"극저": 98.0, "초저": 90.0, "보통": 62.0, "높음": 38.0}[tier]
    if budget_mb is None or budget_mb <= 0.0:
        return tier_base, False
    ratio = est_mb / budget_mb
    if ratio > _OOM_SAFETY_RATIO:
        return max(5.0, 25.0 * (1.0 - min(ratio - _OOM_SAFETY_RATIO, 1.0))), True
    if ratio > 0.45:
        return min(tier_base, 68.0), False
    return tier_base, False


def recommend_solvers(
    *,
    mesh_type: MeshType = "structured_h8",
    matrix_type: MatrixType = "spd",
    nx: int = 16,
    ny: int = 6,
    nz: int = 6,
    dx: float = 10.0,
    dy: float = 10.0,
    dz: float = 10.0,
    n_dof: int | None = None,
    n_elems: int | None = None,
    n_loadcases: int = 1,
    fill_ratio: float = 1.0,
    has_subcell_vol_frac: bool = False,
    has_nonplanar_bc: bool = False,
    has_spcd_lc: bool = False,
    is_free_free: bool = False,
    use_beyond_esl: bool = False,
    use_nlopt: bool = False,
    min_freq_hz: float | None = None,
    max_stress_mpa: float | None = None,
    n_parametric_queries: int = 1,
    memory_budget_mb: float | None = None,
    is_cuda: bool | None = None,
    pardiso_available: bool | None = None,
    hardware: HardwareProfile | None = None,
) -> SolverRecommendationReport:
    """Rank every candidate solver for the given problem & hardware with benchmark evidence.

    Weights: ``0.40 * speed + 0.25 * memory + 0.25 * accuracy + 0.10 * readiness``
    (switches to throughput-weighted ``0.55 / 0.20 / 0.15 / 0.10`` when
    ``n_parametric_queries >= 10`` and no direct-solver safety guard is active).
    Hard physical constraints (e.g., unstructured Tet4, Free-Free, non-SPD, Beyond-ESL,
    NLopt stress/frequency) separate ineligible solvers to the bottom with explicit reasons.
    """
    hw = probe_hardware_profile() if hardware is None else hardware
    cuda_eff = hw.cuda_available if is_cuda is None else bool(is_cuda)
    pardiso_eff = hw.pardiso_available if pardiso_available is None else bool(pardiso_available)

    elems_eff = int(n_elems) if n_elems is not None else max(int(nx) * int(ny) * int(nz), 1)
    dof_eff = int(n_dof) if n_dof is not None else 3 * (int(nx) + 1) * (int(ny) + 1) * (int(nz) + 1)
    budget_eff = (
        float(memory_budget_mb)
        if memory_budget_mb is not None
        else (hw.vram_free_mb if (cuda_eff and hw.vram_free_mb) else hw.available_ram_mb)
    )

    is_structured = mesh_type == "structured_h8"
    d_vals = [abs(float(dx)), abs(float(dy)), abs(float(dz))]
    aspect_ratio = max(d_vals) / max(min(d_vals), 1e-30)
    can_coarsen = is_structured and any((int(n) >= 4 and int(n) % 2 == 0) for n in (nx, ny, nz))
    gmg_ok = bool(
        is_structured
        and matrix_type == "spd"
        and can_coarsen
        and aspect_ratio <= AUTO_GMG_MAX_ASPECT_RATIO
        and int(n_loadcases) < AUTO_GMG_MAX_LOADCASES
        and not is_free_free
        and not use_beyond_esl
    )
    need_direct_guard = bool(
        use_beyond_esl
        or is_free_free
        or matrix_type != "spd"
        or (use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None))
        or (not is_structured)
    )
    eff_multi_rhs_max_dof = (
        AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO
        if (pardiso_eff and not cuda_eff)
        else AUTO_MULTI_RHS_DIRECT_MAX_DOF
    )
    multi_rhs_direct = bool(
        int(n_loadcases) >= AUTO_MULTI_RHS_THRESHOLD and dof_eff < eff_multi_rhs_max_dof
    )
    auto_itd = bool(has_subcell_vol_frac or has_nonplanar_bc or (has_spcd_lc and is_structured))
    min_gmg_dof = AUTO_GMG_MIN_DOF_CUDA if cuda_eff else AUTO_GMG_MIN_DOF_CPU
    eff_pcg_min_dof = (
        AUTO_HIDENN_PCG_MIN_DOF_PARDISO if (pardiso_eff and not cuda_eff) else AUTO_HIDENN_PCG_MIN_DOF
    )

    # Cross-check Smart Auto-Router so #1 READY stays aligned for standard auto calls.
    smart_plan = (
        resolve_smart_solver_plan(
            solver_mode="auto",
            preconditioner="auto",
            use_itd_bc=None,
            use_beyond_esl=use_beyond_esl,
            use_nlopt=use_nlopt,
            has_spcd_lc=has_spcd_lc,
            has_subcell_vol_frac=has_subcell_vol_frac,
            has_nonplanar_bc=has_nonplanar_bc,
            min_freq_hz=min_freq_hz,
            max_stress_mpa=max_stress_mpa,
            is_free_free=is_free_free,
            nx=nx,
            ny=ny,
            nz=nz,
            dx=dx,
            dy=dy,
            dz=dz,
            n_dof=dof_eff,
            n_loadcases=n_loadcases,
            fill_ratio=fill_ratio,
            is_cuda=cuda_eff,
            pardiso_available=pardiso_eff,
        )
        if is_structured and matrix_type == "spd"
        else None
    )

    ev_map = _benchmark_evidence(pardiso_eff)
    low_fill = float(fill_ratio) < AUTO_CAD_FILL_RATIO_WARN
    many_queries = int(n_parametric_queries) >= 10

    raw_specs: list[dict[str, Any]] = []

    def _add(
        solver_id: str,
        name: str,
        status: CandidateStatus,
        eligible: bool,
        speed_s: float,
        acc_s: float,
        rationale: str,
        caveat: str | None = None,
        solve_kwargs: dict[str, Any] | None = None,
    ) -> None:
        est_mb, tier, m_det = estimate_solver_memory_mb(
            solver_id,
            n_dof=dof_eff,
            n_elems=elems_eff,
            n_loadcases=n_loadcases,
            nx=nx,
            ny=ny,
            nz=nz,
            pardiso_available=pardiso_eff,
        )
        mem_s, oom = _memory_score(est_mb, budget_eff, tier)
        ready_s = {"ready": 100.0, "installable": 40.0, "roadmap": 30.0, "unavailable": 0.0}[status]
        if many_queries and not need_direct_guard:
            score = 0.55 * speed_s + 0.20 * mem_s + 0.15 * acc_s + 0.10 * ready_s
        else:
            score = 0.40 * speed_s + 0.25 * mem_s + 0.25 * acc_s + 0.10 * ready_s
        cav = caveat
        if oom:
            score = max(1.0, score - 45.0)
            oom_msg = f"예상 {est_mb:.1f} MB > 예산 75%({(budget_eff or 0.0) * _OOM_SAFETY_RATIO:.0f} MB)"
            cav = f"{oom_msg}; {cav}" if cav else oom_msg
        if not eligible:
            score = 0.0
        b_spd, b_acc, b_src = ev_map[solver_id]
        raw_specs.append({
            "solver_id": solver_id,
            "name": name,
            "status": status,
            "eligible": eligible,
            "score": score,
            "speed_s": speed_s,
            "mem_s": mem_s,
            "acc_s": acc_s,
            "est_mb": est_mb,
            "tier": tier,
            "m_det": m_det,
            "oom": oom,
            "b_spd": b_spd,
            "b_acc": b_acc,
            "b_src": b_src,
            "rationale": rationale,
            "caveat": cav,
            "solve_kwargs": solve_kwargs or {},
        })

    # 1. Track FEM (PyPARDISO mtype=2/-2/11 -> SuperLU fallback)
    fem_lbl = (
        f"Track FEM (PyPARDISO mtype={'2' if matrix_type == 'spd' else ('-2' if matrix_type == 'symmetric_indefinite' else '11')})"
        if pardiso_eff
        else "Track FEM (SciPy SuperLU)"
    )
    if need_direct_guard or (not has_subcell_vol_frac and (dof_eff < eff_pcg_min_dof or multi_rhs_direct)):
        fem_spd = 96.0 if pardiso_eff else 82.0
        fem_why = (
            "보호 가드(Beyond-ESL/Free-Free/응력·고유치/비-SPD/비정형)"
            if need_direct_guard
            else (
                "다중 하중 Multi-RHS 직접해 유리"
                if multi_rhs_direct
                else (
                    f"PyPARDISO 직접해 우위 구간({dof_eff:,} DoF < {eff_pcg_min_dof:,})"
                    if (pardiso_eff and not cuda_eff)
                    else f"소형 격자({dof_eff:,} DoF < {eff_pcg_min_dof:,}) 직접해 최속"
                )
            )
        )
    elif dof_eff < 65_000:
        fem_spd = 72.0 if pardiso_eff else 38.0
        fem_why = "대형 구간 진입 — Fill-in 메모리·시간 증가"
    else:
        fem_spd = 48.0 if pardiso_eff else 20.0
        fem_why = "초대형 3D Fill-in으로 메모리·시간 급증"
    _add(
        "track_fem_pardiso",
        fem_lbl,
        "ready",
        True,
        fem_spd,
        100.0,
        fem_why,
        None if pardiso_eff else "`uv sync --extra pardiso` 설치 시 4~10× 직접해 가속",
        {"solver_mode": "fem_3d", "preconditioner": "auto", "use_itd_bc": False, "use_pc_rb": False},
    )

    # 2. Track A+PC+RB (+ITD) · Block-Jacobi
    bj_elig = is_structured and matrix_type == "spd" and not use_beyond_esl and not is_free_free
    if bj_elig:
        if need_direct_guard:
            bj_spd = 55.0
            bj_why = "응력/고유치 NLopt 제약 시 직접해 폴백 권장"
        elif has_subcell_vol_frac:
            bj_spd = 92.0
            bj_why = "외부 CAD/STL 서브셀 +ITD 자동 강제 (누설 0.0)"
        elif dof_eff >= eff_pcg_min_dof and dof_eff >= min_gmg_dof and gmg_ok:
            bj_spd = 74.0
            bj_why = "셋업 0초, 단 대형 격자에서 GMG 대비 PCG 반복수 증가"
        elif dof_eff >= eff_pcg_min_dof and not multi_rhs_direct:
            bj_spd = 92.0
            bj_why = f"중·대형 격자({dof_eff:,} DoF) 최적 균형 + 0 B 3D K"
        else:
            bj_spd = 66.0
            bj_why = "0 B 3D K 초저메모리 (현재 구간은 직접해가 더 빠름)"
        bj_cav = "낮은 채움률(<45%) — Kratos 체적적합 재검증 권장" if low_fill else None
    else:
        bj_spd = 0.0
        bj_why = "직교 H8 SPD 전용 (비정형/비-SPD/Free-Free/Beyond-ESL 불가)"
        bj_cav = None
    _add(
        "track_a_pc_rb_bj",
        f"Track A+PC+RB{'+ITD' if auto_itd else ''} (Block-Jacobi)",
        "ready",
        bj_elig,
        bj_spd,
        99.5,
        bj_why,
        bj_cav,
        {"solver_mode": "hidenn_pcg", "preconditioner": "block_jacobi", "use_itd_bc": auto_itd, "use_pc_rb": True},
    )

    # 3. Track A+PC+RB (+ITD) · Matrix-Free 3D GMG
    gmg_elig = gmg_ok
    if gmg_elig:
        if need_direct_guard:
            gmg_spd = 52.0
            gmg_why = "응력/고유치 NLopt 제약 시 직접해 보호 가드 권장"
        elif (dof_eff >= eff_pcg_min_dof or has_subcell_vol_frac) and dof_eff >= min_gmg_dof and not multi_rhs_direct:
            gmg_spd = 98.0
            gmg_why = (
                f"CAD/STL 서브셀 +ITD + O(N) GMG ({dof_eff:,} DoF ≥ {min_gmg_dof:,})"
                if has_subcell_vol_frac
                else f"대형/GPU({dof_eff:,} DoF ≥ {max(eff_pcg_min_dof, min_gmg_dof):,}) O(N) V-cycle 최속"
            )
        else:
            gmg_spd = 62.0
            gmg_why = (
                f"PyPARDISO 우위 구간({dof_eff:,} < {eff_pcg_min_dof:,})에서는 직접해가 유리 (RAM 부족 시 GMG)"
                if (pardiso_eff and not cuda_eff and dof_eff >= min_gmg_dof)
                else "소·중형 격자에서는 V-cycle 셋업 비용으로 BJ/직접해가 유리"
            )
        gmg_cav = (
            "Level 1+ Galerkin CSR 메모리 증가(0 B Level 0 유지) · W-Cycle은 GPU/고대비 특화"
            if dof_eff >= max(eff_pcg_min_dof, min_gmg_dof)
            else None
        )
    else:
        gmg_spd = 0.0
        rej: list[str] = []
        if not is_structured:
            rej.append("비정형 메쉬")
        if matrix_type != "spd":
            rej.append("비-SPD")
        if is_free_free:
            rej.append("Free-Free")
        if use_beyond_esl:
            rej.append("Beyond-ESL")
        if is_structured and not can_coarsen:
            rej.append(f"홀수/소형 격자({nx}×{ny}×{nz})")
        if aspect_ratio > AUTO_GMG_MAX_ASPECT_RATIO:
            rej.append(f"종횡비 {aspect_ratio:.1f}>8")
        if int(n_loadcases) >= AUTO_GMG_MAX_LOADCASES:
            rej.append(f"다중 하중({n_loadcases}개≥10)")
        gmg_why = f"GMG 부적합 ({', '.join(rej) or '조건 미충족'})"
        gmg_cav = None
    _add(
        "track_a_pc_rb_gmg",
        f"Track A+PC+RB{'+ITD' if auto_itd else ''} (3D GMG)",
        "ready",
        gmg_elig,
        gmg_spd,
        99.0,
        gmg_why,
        gmg_cav,
        {"solver_mode": "hidenn_pcg", "preconditioner": "gmg", "use_itd_bc": auto_itd, "use_pc_rb": True},
    )

    # 4. Track B+PC+RB (+ITD) (ParametricTOSurrogate)
    tb_elig = is_structured and matrix_type == "spd" and not use_beyond_esl and not is_free_free
    if tb_elig and many_queries and not need_direct_guard:
        tb_spd = 99.0
        tb_why = f"반복 탐색({n_parametric_queries}회≥10) 손익분기 초과 → 온라인 2.5~4.7×"
        tb_cav = "OOD/구속 전환 시 Cold Track A+PC+RB 폴백 권장"
    elif tb_elig:
        tb_spd = 42.0
        tb_why = "단발/소수 탐색에서는 오프라인 학습 비용(19~33s) 불리"
        tb_cav = "10회+ 반복 파라메트릭 탐색 시 추천"
    else:
        tb_spd = 0.0
        tb_why = "직교 H8 파라메트릭 SPD 전용"
        tb_cav = None
    _add(
        "track_b_pc_rb",
        "Track B+PC+RB (+ITD) (ParametricTOSurrogate)",
        "ready",
        tb_elig,
        tb_spd,
        82.0,
        tb_why,
        tb_cav,
        {"solver_mode": "hidenn_pcg", "preconditioner": "auto", "use_itd_bc": auto_itd, "use_pc_rb": True},
    )

    # 5. warp.fem BSR + FSAI / MultiRHSOperator (Phase W2 roadmap)
    wf_elig = matrix_type != "nonsymmetric" and not use_beyond_esl
    wf_status: CandidateStatus = "roadmap"
    if not wf_elig:
        wf_spd = 0.0
        wf_why = "비대칭/Beyond-ESL 경로 미지원 (Phase W2 범위 외)"
    elif not is_structured or low_fill:
        wf_spd = 90.0 if cuda_eff else 76.0
        wf_why = "비정형 Tet4/Hex8·저채움 CAD(AdaptiveNanogrid) 최적 후보 (Phase W2)"
    elif multi_rhs_direct:
        wf_spd = 84.0 if cuda_eff else 70.0
        wf_why = "MultiRHSOperator 배치 풀이 강점 (Phase W2)"
    else:
        wf_spd = 68.0 if cuda_eff else 55.0
        wf_why = "정형 H8에서는 Matrix-Free 대비 BSR 메모리 부담 큼 (Phase W2)"
    _add(
        "warp_fem_bsr",
        "warp.fem (BsrMatrix + FSAI / AdaptiveNanogrid)",
        wf_status,
        wf_elig,
        wf_spd,
        96.0,
        wf_why,
        "로컬 미구현 — Phase W2 로드맵 완료 시 READY 승격",
    )

    # 6. External pyFANTOM (L0 Matrix-Free + L1+ Galerkin W-Cycle)
    pf_elig = is_structured and matrix_type == "spd" and not use_beyond_esl and not is_free_free
    pf_status: CandidateStatus = "ready" if hw.pyfantom_available else "installable"
    pf_spd = 92.0 if (pf_elig and dof_eff >= 16_000) else (60.0 if pf_elig else 0.0)
    pf_why = (
        "대형 정형 3D 초저메모리 W-Cycle 특화 (비교·연구용)"
        if pf_elig
        else "직교 H8 SPD 전용"
    )
    _add(
        "pyfantom_external",
        "pyFANTOM 외부 어댑터 (L0 MF + L1+ Galerkin W-Cycle)",
        pf_status,
        pf_elig,
        pf_spd,
        95.0,
        pf_why,
        None if hw.pyfantom_available else "선택 설치 외부 패키지 (로컬 비교용, 미설치 시 WHT-HTO GMG 사용)",
    )

    # 7. Track A (TD) — Pure 1D PGD-ALS (ultra-low memory; excels on >=42k DoF smooth/cavity)
    td_elig = is_structured and matrix_type == "spd" and not use_beyond_esl and not is_free_free
    if td_elig and dof_eff >= 42_000:
        td_spd = 78.0
        td_why = "대형(≥42k DoF) 극저메모리(1.5~8 MB)·상수시간 O(N^1/3) 강점 (단 급경계 0/1 TO 주의)"
    elif td_elig:
        td_spd = 42.0
        td_why = "극저 메모리(0 B 3D 벡터) — 소·중형 TO에서는 FEM/PCG 대비 정확도·속도 열세"
    else:
        td_spd = 0.0
        td_why = "직교 H8 SPD 전용"
    _add(
        "track_a_td",
        "Track A (TD-Balanced) (순수 1D PGD-ALS)",
        "ready",
        td_elig,
        td_spd,
        72.0,
        td_why,
        "단독 인증 금지 — 반드시 Kratos 10.4.4 검증 병행",
        {"solver_mode": "hidenn_td", "pgd_preset": "balanced", "use_itd_bc": False, "use_pc_rb": False},
    )

    # 8. Kratos 10.4.4 standalone (reference / certification baseline)
    kr_status: CandidateStatus = "ready" if hw.kratos_available else "unavailable"
    kr_elig = bool(hw.kratos_available)
    _add(
        "kratos_only",
        "Kratos Multiphysics 10.4.4 단독 (기준선·최종 인증)",
        kr_status,
        kr_elig,
        35.0 if kr_elig else 0.0,
        100.0,
        "최종 공학 인증 기준선 (탐색 반복용으로는 느림)" if kr_elig else "Kratos 10.4.4 미설치",
        "uv sync --extra kratos 필요" if not kr_elig else None,
    )

    # Ensure deterministic alignment with resolve_smart_solver_plan for #1 READY (non-OOM, <10 queries).
    if smart_plan is not None and not many_queries:
        target_id = (
            "track_fem_pardiso"
            if smart_plan.effective_solver == "fem_3d"
            else ("track_a_pc_rb_gmg" if smart_plan.effective_preconditioner == "gmg" else "track_a_pc_rb_bj")
        )
        ready_elig = [s for s in raw_specs if s["eligible"] and s["status"] == "ready" and not s["oom"]]
        if ready_elig:
            best_cur = max(ready_elig, key=lambda x: x["score"])
            target = next((s for s in ready_elig if s["solver_id"] == target_id), None)
            if target is not None and best_cur["solver_id"] != target_id:
                target["score"] = min(99.9, best_cur["score"] + 0.5)

    # Sort: eligible descending by score, then ineligible.
    raw_specs.sort(key=lambda x: (not x["eligible"], -x["score"], x["est_mb"]))

    candidates: list[SolverCandidate] = []
    rank_idx = 0
    top_ready: SolverCandidate | None = None
    for s in raw_specs:
        if s["eligible"]:
            rank_idx += 1
            rk = rank_idx
        else:
            rk = 0
        cand = SolverCandidate(
            rank=rk,
            solver_id=s["solver_id"],
            name=s["name"],
            status=s["status"],
            eligible=s["eligible"],
            recommended_score=s["score"],
            speed_score=s["speed_s"],
            memory_score=s["mem_s"],
            accuracy_score=s["acc_s"],
            est_peak_mem_mb=s["est_mb"],
            memory_tier=s["tier"],
            memory_detail=s["m_det"],
            oom_risk=s["oom"],
            benchmark_speed=s["b_spd"],
            benchmark_accuracy=s["b_acc"],
            benchmark_source=s["b_src"],
            rationale=s["rationale"],
            caveat=s["caveat"],
            solve_kwargs=s["solve_kwargs"],
        )
        candidates.append(cand)
        if top_ready is None and cand.eligible and cand.status == "ready":
            top_ready = cand

    summary = {
        "mesh_type": mesh_type,
        "matrix_type": matrix_type,
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "n_elems": elems_eff,
        "n_dof": dof_eff,
        "n_loadcases": int(n_loadcases),
        "fill_ratio": round(float(fill_ratio), 4),
        "aspect_ratio": round(float(aspect_ratio), 2),
        "has_subcell_vol_frac": bool(has_subcell_vol_frac),
        "has_nonplanar_bc": bool(has_nonplanar_bc),
        "has_spcd_lc": bool(has_spcd_lc),
        "is_free_free": bool(is_free_free),
        "use_beyond_esl": bool(use_beyond_esl),
        "n_parametric_queries": int(n_parametric_queries),
        "auto_crossover_dof": int(smart_plan.auto_crossover_dof) if smart_plan is not None else int(eff_pcg_min_dof),
    }
    return SolverRecommendationReport(
        problem_summary=summary,
        hardware=hw,
        candidates=candidates,
        top_ready=top_ready,
        memory_budget_mb=budget_eff,
    )
