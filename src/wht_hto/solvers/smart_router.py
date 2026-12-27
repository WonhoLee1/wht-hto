"""Smart Auto-Router selecting the safest, fastest solver/preconditioner/BC plan in FP64.

Guarantees that ``auto`` mode only ever selects physically exact engines (``Track FEM`` or
``Track A+PC+RB (+ITD)`` with ``block_jacobi`` or ``gmg`` — never low-rank ``TD-Base`` or
``Zero-Shot`` approximations), while emitting transparent decision reasons and actionable
``smart_suggestions`` for faster alternatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

# Empirical crossover thresholds (calibrated against Kratos 10.4.4 & CPU benchmarks).
# - SuperLU / CUDA fallback crossover: 6,000 DoF
# - Intel MKL PyPARDISO (mtype=2) CPU crossover: 50,000 DoF (PyPARDISO beats PCG/GMG on 4k~42k real TO;
#   GMG-PCG overtakes at >=50k DoF in both speed and memory)
AUTO_HIDENN_PCG_MIN_DOF: int = 6_000
AUTO_HIDENN_PCG_MIN_DOF_PARDISO: int = 50_000
AUTO_TD_SMOOTH_SUGGEST_MIN_DOF: int = 42_000
AUTO_GMG_MIN_DOF_CPU: int = 16_000
AUTO_GMG_MIN_DOF_CUDA: int = 10_000
AUTO_MULTI_RHS_DIRECT_MAX_DOF: int = 20_000
AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO: int = 60_000
AUTO_MULTI_RHS_THRESHOLD: int = 6
AUTO_GMG_MAX_ASPECT_RATIO: float = 8.0
AUTO_GMG_MAX_LOADCASES: int = 10
AUTO_CAD_FILL_RATIO_WARN: float = 0.45

_SOLVER_ALIASES: dict[str, Literal["fem_3d", "hidenn_td", "hidenn_pcg"]] = {
    "fem_3d": "fem_3d",
    "hidenn_td": "hidenn_td",
    "hidenn_pcg": "hidenn_pcg",
    "c_hidenn_td": "hidenn_td",
    "hybrid_pgd_pcg": "hidenn_pcg",
}


@dataclass(frozen=True)
class SmartSolverPlan:
    """Deterministic solver execution plan produced by :func:`resolve_smart_solver_plan`.

    Attributes:
        requested_solver_mode: Original caller argument (e.g. ``"auto"``).
        effective_solver: Normalized solver engine (``"fem_3d"``, ``"hidenn_td"``, ``"hidenn_pcg"``).
        effective_preconditioner: PCG preconditioner (``"block_jacobi"``, ``"gmg"``, or ``"none"``).
        use_pc_rb: Whether ``+PC+RB`` (Predict-Correct + On-the-Fly Deflated RB) is active.
        use_itd_bc: Whether ``+ITD`` SDF blending forced BC (0.0 leakage) is active.
        direct_backend: Active sparse direct solver (``"pypardiso"`` or ``"scipy_splu"``).
        gmg_eligible: ``True`` if the grid satisfies GMG coarsening/aspect/RHS safety checks.
        gmg_rejection_reason: Human-readable reason when GMG was bypassed, else ``None``.
        itd_auto_reason: Trigger summary when ``+ITD`` was enabled automatically, else ``None``.
        reason: Concise Korean summary explaining the chosen execution path.
        smart_suggestions: Actionable optimization tips (codes ``S01``–``S05``).
    """

    requested_solver_mode: str
    effective_solver: Literal["fem_3d", "hidenn_td", "hidenn_pcg"]
    effective_preconditioner: Literal["block_jacobi", "gmg", "none"]
    use_pc_rb: bool
    use_itd_bc: bool
    direct_backend: Literal["pypardiso", "scipy_splu"]
    auto_crossover_dof: int
    gmg_eligible: bool
    gmg_rejection_reason: str | None
    itd_auto_reason: str | None
    reason: str
    smart_suggestions: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan cleanly for JSON / Studio API metadata."""
        return {
            "requested_solver_mode": self.requested_solver_mode,
            "effective_solver": self.effective_solver,
            "effective_preconditioner": self.effective_preconditioner,
            "use_pc_rb": self.use_pc_rb,
            "use_itd_bc": self.use_itd_bc,
            "direct_backend": self.direct_backend,
            "auto_crossover_dof": int(self.auto_crossover_dof),
            "gmg_eligible": self.gmg_eligible,
            "gmg_rejection_reason": self.gmg_rejection_reason,
            "itd_auto_reason": self.itd_auto_reason,
            "reason": self.reason,
            "smart_suggestions": [dict(s) for s in self.smart_suggestions],
        }


def resolve_smart_solver_plan(
    *,
    solver_mode: str = "auto",
    preconditioner: Literal["auto", "block_jacobi", "gmg"] = "auto",
    use_pc_rb: bool | None = None,
    use_itd_bc: bool | None = None,
    use_chidenn: bool = False,
    use_beyond_esl: bool = False,
    use_nlopt: bool = False,
    has_spcd_lc: bool = False,
    has_subcell_vol_frac: bool = False,
    has_nonplanar_bc: bool = False,
    min_freq_hz: float | None = None,
    max_stress_mpa: float | None = None,
    is_free_free: bool = False,
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
    dx: float = 1.0,
    dy: float = 1.0,
    dz: float = 1.0,
    n_dof: int = 0,
    n_loadcases: int = 1,
    fill_ratio: float = 1.0,
    is_cuda: bool = False,
    pardiso_available: bool = False,
) -> SmartSolverPlan:
    """Resolve the safest, fastest solver plan without compromising physical accuracy.

    Decision Hierarchy (when ``solver_mode="auto"``):
        1. **Safety guards → ``fem_3d``** (``PyPARDISO mtype=2`` / ``scipy_splu``):
           ``use_beyond_esl=True``, ``is_free_free=True``, NLopt stress/eigenfrequency
           constraints, or non-ITD ``SPCD``.
        2. **CAD/STL sub-cell → ``hidenn_pcg + +PC+RB + +ITD``** (unless ``use_itd_bc=False``).
        3. **Multi-RHS sweet spot → ``fem_3d``**: ``n_loadcases >= 6`` and ``n_dof < 60_000``
           (CPU PyPARDISO) or ``n_dof < 20_000`` (SuperLU / CUDA).
        4. **Medium/large grid → ``hidenn_pcg + +PC+RB``**: ``n_dof >= 50_000`` (CPU PyPARDISO)
           or ``n_dof >= 6_000`` (SuperLU / CUDA) — 0 B 3D K, exact ``IoU 100%`` vs FEM.
        5. **Preconditioner (``preconditioner="auto"``)**: selects ``"gmg"`` when
           ``n_dof >= 16_000`` (CPU) / ``10_000`` (CUDA) AND the grid has at least one even
           axis ``>= 4``, aspect ratio ``<= 8.0``, and ``n_loadcases < 10``; otherwise falls
           back safely to ``"block_jacobi"``.
        6. **``+ITD`` auto-trigger (``use_itd_bc=None``)**: enabled automatically for CAD
           sub-cell (``elem_vol_frac``), non-planar/roller BCs, or ``SPCD`` on iterative modes.

    Examples:
        >>> from wht_hto import resolve_smart_solver_plan
        >>> plan = resolve_smart_solver_plan(n_dof=60_000, nx=48, ny=20, nz=20, pardiso_available=True)
        >>> print(plan.effective_solver, plan.effective_preconditioner, plan.use_pc_rb)
        hidenn_pcg gmg True
        >>> print(plan.reason)

    Raises:
        ValueError: If ``solver_mode`` or ``preconditioner`` is unsupported.
    """
    if preconditioner not in ("auto", "block_jacobi", "gmg"):
        raise ValueError(
            f"Unsupported preconditioner={preconditioner!r}; expected 'auto', 'block_jacobi', or 'gmg'."
        )
    if solver_mode != "auto" and solver_mode not in _SOLVER_ALIASES:
        raise ValueError(f"Unsupported solver_mode={solver_mode!r}")

    direct_backend: Literal["pypardiso", "scipy_splu"] = "pypardiso" if pardiso_available else "scipy_splu"
    eff_pcg_min_dof = (
        AUTO_HIDENN_PCG_MIN_DOF_PARDISO if (pardiso_available and not is_cuda) else AUTO_HIDENN_PCG_MIN_DOF
    )

    # Determine whether +ITD SDF blending should trigger automatically.
    itd_reasons: list[str] = []
    if has_subcell_vol_frac:
        itd_reasons.append("CAD/STL 서브셀(elem_vol_frac)")
    is_explicit_td = solver_mode in ("hidenn_td", "c_hidenn_td")
    if has_nonplanar_bc and not is_explicit_td:
        itd_reasons.append("비평면/롤러 혼합 구속 BC")
    explicit_iterative = solver_mode in ("hidenn_pcg", "hidenn_td", "c_hidenn_td", "hybrid_pgd_pcg")
    if has_spcd_lc and (explicit_iterative or (solver_mode == "auto" and n_dof >= eff_pcg_min_dof)):
        itd_reasons.append("SPCD 강제변위")
    itd_auto_trigger = bool(itd_reasons)
    itd_auto_reason = ", ".join(itd_reasons) if itd_reasons else None

    needs_direct_lu = bool(
        use_beyond_esl
        or is_free_free
        or (use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None))
        or (has_spcd_lc and (use_itd_bc is False or (use_itd_bc is None and not itd_auto_trigger)))
    )
    eff_multi_rhs_max_dof = (
        AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO
        if (pardiso_available and not is_cuda)
        else AUTO_MULTI_RHS_DIRECT_MAX_DOF
    )
    multi_rhs_direct = bool(
        n_loadcases >= AUTO_MULTI_RHS_THRESHOLD and n_dof < eff_multi_rhs_max_dof
    )

    effective_solver: Literal["fem_3d", "hidenn_td", "hidenn_pcg"]
    if solver_mode == "auto":
        if needs_direct_lu:
            effective_solver = "fem_3d"
        elif has_subcell_vol_frac and (use_itd_bc is not False):
            effective_solver = "hidenn_pcg"
        elif multi_rhs_direct:
            effective_solver = "fem_3d"
        elif n_dof >= eff_pcg_min_dof:
            effective_solver = "hidenn_pcg"
        else:
            effective_solver = "fem_3d"
    else:
        effective_solver = _SOLVER_ALIASES[solver_mode]

    # Preserve explicit contract: use_chidenn=True or explicit use_itd_bc=True promotes fem_3d -> hidenn_pcg,
    # except when Beyond-ESL, Free-Free/Inertia Relief, or auto-mode NLopt stress/freq requires direct LU.
    auto_nlopt_direct_guard = bool(
        solver_mode == "auto" and use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None)
    )
    if (
        (use_chidenn or (use_itd_bc is True))
        and effective_solver == "fem_3d"
        and not use_beyond_esl
        and not is_free_free
        and not auto_nlopt_direct_guard
    ):
        effective_solver = "hidenn_pcg"

    if use_itd_bc is not None:
        use_itd_bc_eff = bool(use_itd_bc and effective_solver in ("hidenn_pcg", "hidenn_td") and not use_beyond_esl)
    else:
        use_itd_bc_eff = bool(itd_auto_trigger and effective_solver in ("hidenn_pcg", "hidenn_td") and not use_beyond_esl)

    use_pc_rb_eff = (
        bool(solver_mode == "auto" and effective_solver == "hidenn_pcg" and not use_beyond_esl)
        if use_pc_rb is None
        else bool(use_pc_rb and effective_solver == "hidenn_pcg" and not use_beyond_esl)
    )

    # GMG eligibility checks (even coarsenable axis, bounded aspect ratio, bounded Multi-RHS count).
    can_coarsen = any((int(n) >= 4 and int(n) % 2 == 0) for n in (nx, ny, nz))
    d_vals = [abs(float(dx)), abs(float(dy)), abs(float(dz))]
    aspect_ratio = max(d_vals) / max(min(d_vals), 1e-30)
    aspect_ok = aspect_ratio <= AUTO_GMG_MAX_ASPECT_RATIO
    rhs_ok = int(n_loadcases) < AUTO_GMG_MAX_LOADCASES
    gmg_rejects: list[str] = []
    if not can_coarsen:
        gmg_rejects.append(f"홀수/소형 격자({nx}×{ny}×{nz})")
    if not aspect_ok:
        gmg_rejects.append(f"과도한 종횡비({aspect_ratio:.1f}>{AUTO_GMG_MAX_ASPECT_RATIO:.1f})")
    if not rhs_ok:
        gmg_rejects.append(f"다중 하중({n_loadcases}개≥{AUTO_GMG_MAX_LOADCASES})")
    gmg_eligible = len(gmg_rejects) == 0
    gmg_rejection_reason = ", ".join(gmg_rejects) if gmg_rejects else None

    min_gmg_dof = AUTO_GMG_MIN_DOF_CUDA if is_cuda else AUTO_GMG_MIN_DOF_CPU
    effective_preconditioner: Literal["block_jacobi", "gmg", "none"]
    if effective_solver != "hidenn_pcg":
        effective_preconditioner = "none"
    elif preconditioner == "gmg":
        effective_preconditioner = "gmg"
    elif preconditioner == "block_jacobi":
        effective_preconditioner = "block_jacobi"
    else:
        effective_preconditioner = "gmg" if (n_dof >= min_gmg_dof and gmg_eligible) else "block_jacobi"

    # Build concise Korean rationale.
    if effective_solver == "fem_3d":
        if use_beyond_esl:
            reason = f"Beyond-ESL 과도 수반 해석 필수 → Track FEM ({direct_backend}) 직접해 선택"
        elif is_free_free:
            reason = f"Free-Free/관성완화(RBM) 안전 보장 → Track FEM ({direct_backend}) 직접해 선택"
        elif use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None):
            reason = f"응력/고유진동수 NLopt 직접해 보호 가드 → Track FEM ({direct_backend}) 선택"
        elif has_spcd_lc and not use_itd_bc_eff:
            reason = f"비-ITD SPCD 강제변위 → Track FEM ({direct_backend}) 직접해 선택"
        elif multi_rhs_direct:
            reason = f"다중 하중({n_loadcases}개, {n_dof:,} DoF < {eff_multi_rhs_max_dof:,}) → Multi-RHS 유리한 Track FEM ({direct_backend}) 선택"
        elif solver_mode != "auto":
            reason = f"사용자 지정 Track FEM ({direct_backend}) 직접해 ({n_dof:,} DoF)"
        else:
            tier_lbl = "PyPARDISO 직접해 우위 구간" if (pardiso_available and not is_cuda) else "소형 격자"
            reason = f"{tier_lbl}({n_dof:,} DoF < {eff_pcg_min_dof:,}) → Track FEM ({direct_backend}) 직접해 선택"
    elif effective_solver == "hidenn_td":
        itd_tag = "+ITD" if use_itd_bc_eff else ""
        if has_spcd_lc and not use_itd_bc_eff:
            reason = f"사용자 지정 Track A (TD){itd_tag} (단, SPCD는 +ITD OFF로 직접 3D K 폴백)"
        else:
            reason = f"사용자 지정 Track A (TD){itd_tag} (비조립 1D PGD-ALS, 0 B 3D K)"
    else:
        tags: list[str] = []
        if use_pc_rb_eff:
            tags.append("+PC+RB")
        if use_itd_bc_eff:
            tags.append("+ITD")
        prec_lbl = "GMG" if effective_preconditioner == "gmg" else "Block-Jacobi"
        extra = ""
        if has_spcd_lc and not use_itd_bc_eff:
            extra = "SPCD는 +ITD OFF로 직접 3D K 폴백"
        elif effective_preconditioner == "gmg" and preconditioner == "auto":
            extra = f"대형/GPU({n_dof:,} DoF ≥ {min_gmg_dof:,}) O(N) GMG 조건 충족"
        elif effective_preconditioner == "block_jacobi" and preconditioner == "auto" and n_dof >= min_gmg_dof and not gmg_eligible:
            extra = f"GMG 안전 폴백({gmg_rejection_reason})"
        elif use_itd_bc_eff and itd_auto_reason and use_itd_bc is None:
            extra = f"{itd_auto_reason} 자동 감지"
        else:
            extra = f"{n_dof:,} DoF, 0 B 3D K"
        reason = f"Track A{''.join(tags)} ({prec_lbl}) — {extra}"

    # Generate actionable smart suggestions.
    suggestions: list[dict[str, str]] = []
    if (
        effective_solver == "hidenn_pcg"
        and effective_preconditioner == "block_jacobi"
        and n_dof >= min_gmg_dof
        and not can_coarsen
    ):
        suggestions.append({
            "code": "S01_ODD_GRID_GMG",
            "severity": "info",
            "title": "짝수 격자 조정 시 GMG 자동 활성화",
            "message": f"현재 격자({nx}×{ny}×{nz})는 코서닝 가능한 짝수 축(≥4)이 없어 Block-Jacobi로 실행됩니다. 짝수 격자로 맞추면 대형 격자에서 GMG가 자동 켜집니다.",
        })
    if float(fill_ratio) < AUTO_CAD_FILL_RATIO_WARN:
        suggestions.append({
            "code": "S02_LOW_FILL_UNSTRUCTURED",
            "severity": "caution",
            "title": "낮은 채움률 — 비정형 Tet4/Kratos 경로 권장",
            "message": f"Bounding-Box 채움률이 {fill_ratio * 100.0:.1f}%로 낮습니다(< 45%). 공극이 많은 복잡 CAD 형상은 HiDeNNFEMSolver3D(Tet4) 또는 Kratos 체적적합 메쉬 재검증을 권장합니다.",
        })
    if effective_solver == "fem_3d" and not pardiso_available and n_dof >= 3_000:
        suggestions.append({
            "code": "S03_INSTALL_PARDISO",
            "severity": "info",
            "title": "PyPARDISO 설치 시 직접해 8~20× 가속 가능",
            "message": "현재 SciPy SuperLU(단일 스레드)로 동작합니다. `uv sync --extra pardiso` 설치 시 멀티스레드 Intel MKL PyPARDISO(mtype=2/-2/11)로 자동 전환됩니다.",
        })
    if effective_solver == "hidenn_pcg" and n_dof >= AUTO_HIDENN_PCG_MIN_DOF:
        suggestions.append({
            "code": "S04_PARAMETRIC_SURROGATE",
            "severity": "info",
            "title": "10회+ 반복 파라메트릭 탐색 시 Track B 결합 팁",
            "message": "동일 형상에서 하중각/크기(1~2변수)를 10회 이상 반복 탐색할 계획이면 ParametricTOSurrogate(Track B+PC+RB+ITD)로 온라인 2.5~4.7× 추가 가속이 가능합니다.",
        })
    if (
        n_dof >= AUTO_TD_SMOOTH_SUGGEST_MIN_DOF
        and effective_solver != "hidenn_td"
        and not is_free_free
        and not use_beyond_esl
        and not (use_nlopt and (min_freq_hz is not None or max_stress_mpa is not None))
        and not (has_spcd_lc and not use_itd_bc_eff)
    ):
        suggestions.append({
            "code": "S05_LARGE_SMOOTH_TD",
            "severity": "info",
            "title": "대형(≥42k DoF) 단일 탄성 해석 시 hidenn_td 초저메모리 팁",
            "message": f"현재 격자({n_dof:,} DoF)에서 부드러운/공동 단일 탄성 해석만 수행한다면 solver_mode='hidenn_td', pgd_preset='balanced'가 O(N^1/3) 고속·초저메모리(121k: 0.40s/1.5 MB)로 우위입니다. 급경계 0/1 TO는 hidenn_pcg+GMG 및 Kratos 검증을 유지하세요.",
        })

    return SmartSolverPlan(
        requested_solver_mode=str(solver_mode),
        effective_solver=effective_solver,
        effective_preconditioner=effective_preconditioner,
        use_pc_rb=use_pc_rb_eff,
        use_itd_bc=use_itd_bc_eff,
        direct_backend=direct_backend,
        auto_crossover_dof=int(eff_pcg_min_dof),
        gmg_eligible=gmg_eligible,
        gmg_rejection_reason=gmg_rejection_reason,
        itd_auto_reason=itd_auto_reason,
        reason=reason,
        smart_suggestions=suggestions,
    )
