"""Track D Predict-and-Correct production API: fast surrogate prediction + Matrix-Free residual gate + PCG corrector.

Combines Track B (``INNTDParametricSurrogate``) or Track C (``ParametricSolution4D`` /
``ParametricSolution5D``) inference with an exact FP64 Matrix-Free equilibrium residual check
(``0 B 3D K``). When ``r_rel > residual_tol`` or ``bc_leakage > bc_tol``, automatically launches
either ``CHiDeNNTDSolver3D.solve_hybrid_pgd_pcg`` or ``solve_itd_blended_pcg`` warm-started from
the surrogate prediction so every returned field satisfies physics equilibrium within tolerance.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.itd_sdf_blending import ITDBlendingField, solve_itd_blended_pcg
from wht_hto.solvers.parametric_chidenn_td import ParametricSolution4D, ParametricSolution5D
from wht_hto.solvers.rom_inn_surrogate import INNTDParametricSurrogate, compute_relative_residual


@dataclass
class PredictCorrectResult:
    """Result container returned by :func:`predict_and_correct_pcg` (Track D).

    Attributes:
        u_pred_glob: Raw surrogate displacement vector ``(n_dof,)`` before correction.
        u_out_glob: Final verified displacement vector ``(n_dof,)`` after optional correction.
        rel_res_before: Relative equilibrium residual of ``u_pred_glob`` on free DOFs.
        rel_res_after: Relative equilibrium residual of ``u_out_glob`` on free DOFs.
        bc_leakage_before: Maximum absolute Dirichlet BC violation of ``u_pred_glob``.
        bc_leakage_after: Maximum absolute Dirichlet BC violation of ``u_out_glob``.
        gate_passed: ``True`` when raw prediction satisfied both residual and BC tolerances.
        corrected: ``True`` when Matrix-Free PCG correction was executed.
        predictor_kind: Identifier for the predictor backend used.
        corrector_kind: ``"none"``, ``"hidenn_pcg"``, or ``"itd_blended_pcg"``.
        pcg_iters: Number of PCG iterations executed by the corrector (``0`` if skipped).
        predict_elapsed_s: Wall-clock time (s) for surrogate evaluation.
        residual_check_elapsed_s: Wall-clock time (s) for Matrix-Free residual check(s).
        corrector_elapsed_s: Wall-clock time (s) for PCG correction (``0.0`` if skipped).
        total_elapsed_s: Total wall-clock time (s).
        compliance_Nmm: Physical compliance ``f^T u`` (or ``u^T K u`` for pure SPCD) in ``N*mm``.
    """

    u_pred_glob: np.ndarray
    u_out_glob: np.ndarray
    rel_res_before: float
    rel_res_after: float
    bc_leakage_before: float
    bc_leakage_after: float
    gate_passed: bool
    corrected: bool
    predictor_kind: str
    corrector_kind: str
    pcg_iters: int
    predict_elapsed_s: float
    residual_check_elapsed_s: float
    corrector_elapsed_s: float
    total_elapsed_s: float
    compliance_Nmm: float


def _build_default_fixed_mask(
    solver: CHiDeNNTDSolver3D,
    fixed_dofs: np.ndarray | None,
) -> np.ndarray:
    """Build boolean mask ``(n_dof,)`` matching ``CHiDeNNTDSolver3D`` BC conventions."""
    n_dof = 3 * solver.n_nodes
    if fixed_dofs is not None:
        mask = np.zeros(n_dof, dtype=bool)
        fd = np.asarray(fixed_dofs, dtype=np.int64).ravel()
        if fd.size > 0:
            if np.any(fd < 0) or np.any(fd >= n_dof):
                raise ValueError("fixed_dofs contains out-of-range DOF indices.")
            mask[fd] = True
        return mask
    fix_3d = np.zeros((solver.nnx, solver.nny, solver.nnz, 3), dtype=bool)
    fix_3d[0, :, :, :] = True
    return fix_3d.ravel()


def _eval_equilibrium_metrics(
    u_vec: np.ndarray,
    matvec_fn: Callable[[np.ndarray], np.ndarray],
    f_vec: np.ndarray,
    fixed_mask: np.ndarray,
    g_lift: np.ndarray,
    is_pure_spcd: bool,
) -> tuple[float, float]:
    """Compute Matrix-Free relative equilibrium residual and max Dirichlet BC leakage."""
    if np.any(fixed_mask):
        bc_leak = float(np.max(np.abs(u_vec[fixed_mask] - g_lift[fixed_mask])))
    else:
        bc_leak = 0.0

    if is_pure_spcd:
        r = f_vec - matvec_fn(u_vec)
        r[fixed_mask] = 0.0
        kg = matvec_fn(g_lift)
        kg[fixed_mask] = 0.0
        denom = max(float(np.linalg.norm(f_vec[~fixed_mask] - kg[~fixed_mask])), 1e-30)
        rel_res = float(np.linalg.norm(r)) / denom
    else:
        rel_res = compute_relative_residual(u_vec, matvec_fn, f_vec, fixed_mask=fixed_mask)
    return rel_res, bc_leak


def _dispatch_predictor(
    predictor: Any,
    mu: Sequence[float],
    expected_n_dof: int,
) -> tuple[np.ndarray, str]:
    """Evaluate Track B / Track C / custom callable predictor and return ``(u_pred, kind)``."""
    if isinstance(predictor, INNTDParametricSurrogate):
        u_pred = np.asarray(predictor.predict(mu), dtype=np.float64).ravel()
        kind = "track_b_inn_td"
    elif isinstance(predictor, ParametricSolution4D):
        if len(mu) < 1:
            raise ValueError("ParametricSolution4D requires at least 1 parameter value in mu.")
        u_pred = np.asarray(predictor.reconstruct_u_glob(float(mu[0])), dtype=np.float64).ravel()
        kind = "track_c_4d"
    elif isinstance(predictor, ParametricSolution5D):
        if len(mu) < 2:
            raise ValueError("ParametricSolution5D requires 2 parameter values in mu.")
        u_pred = np.asarray(
            predictor.reconstruct_u_glob(float(mu[0]), float(mu[1])), dtype=np.float64
        ).ravel()
        kind = "track_c_5d"
    elif callable(predictor):
        u_pred = np.asarray(predictor(mu), dtype=np.float64).ravel()
        kind = "custom"
    else:
        raise TypeError(
            "predictor must be INNTDParametricSurrogate, ParametricSolution4D, "
            f"ParametricSolution5D, or callable; got {type(predictor).__name__}."
        )

    if u_pred.size != expected_n_dof:
        raise ValueError(
            f"Predictor ({kind}) returned vector of length {u_pred.size}, expected {expected_n_dof}."
        )
    return u_pred, kind


def predict_and_correct_pcg(
    predictor: (
        INNTDParametricSurrogate
        | ParametricSolution4D
        | ParametricSolution5D
        | Callable[[Sequence[float]], np.ndarray]
    ),
    mu: Sequence[float],
    solver: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    f_glob: np.ndarray,
    *,
    fixed_dofs: np.ndarray | None = None,
    blending: ITDBlendingField | None = None,
    residual_tol: float = 1e-2,
    bc_tol: float = 1e-10,
    pcg_tol: float = 1e-7,
    max_pcg_iter: int = 800,
    pgd_modes: int = 0,
) -> PredictCorrectResult:
    """Run Track D Predict-and-Correct using a fast surrogate and Matrix-Free PCG gate.

    Args:
        predictor: Track B (``INNTDParametricSurrogate``), Track C (``ParametricSolution4D``
            or ``ParametricSolution5D``), or any callable ``fn(mu) -> u_glob``.
        mu: Parameter vector passed to ``predictor``.
        solver: Matrix-Free ``CHiDeNNTDSolver3D`` operator matching the target mesh.
        E_3d: Element Young's modulus field ``(nx, ny, nz)`` in FP64 (MPa).
        f_glob: Global nodal force vector ``(n_dof,)`` in FP64 (N).
        fixed_dofs: Optional global constrained DOF indices (defaults to ``x == 0`` plane).
        blending: Optional ``ITDBlendingField`` to check and enforce ``+ITD`` Dirichlet BCs.
        residual_tol: Maximum allowed free-DOF relative residual before triggering correction.
        bc_tol: Maximum allowed Dirichlet BC leakage before triggering correction.
        pcg_tol: Relative residual stopping tolerance for the PCG corrector.
        max_pcg_iter: Maximum PCG iterations allowed when correction triggers.
        pgd_modes: Number of PGD modes inside ``solve_hybrid_pgd_pcg`` (default ``0`` to
            preserve warm-start from ``u_pred_glob`` directly).

    Returns:
        :class:`PredictCorrectResult` containing raw/final fields, residuals, BC leakage,
        timings, and physical compliance.
    """
    t_total0 = time.perf_counter()
    if residual_tol < 0.0:
        raise ValueError(f"residual_tol must be >= 0, got {residual_tol}.")
    if bc_tol < 0.0:
        raise ValueError(f"bc_tol must be >= 0, got {bc_tol}.")
    if pcg_tol <= 0.0:
        raise ValueError(f"pcg_tol must be > 0, got {pcg_tol}.")

    n_dof = 3 * solver.n_nodes
    e_arr = np.asarray(E_3d, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
    f_vec = np.asarray(f_glob, dtype=np.float64).ravel()
    if f_vec.size != n_dof:
        raise ValueError(f"f_glob length ({f_vec.size}) must equal 3 * solver.n_nodes ({n_dof}).")

    # 1. Surrogate prediction
    t_pred0 = time.perf_counter()
    u_pred_glob, predictor_kind = _dispatch_predictor(predictor, mu, n_dof)
    predict_elapsed_s = float(time.perf_counter() - t_pred0)

    # 2. Matrix-Free physical equilibrium & BC leakage check (0 B 3D K)
    t_res0 = time.perf_counter()
    if blending is not None:
        if blending.elem_vol_frac is not None:
            e_eff = e_arr * np.asarray(blending.elem_vol_frac, dtype=np.float64).reshape(
                solver.nx, solver.ny, solver.nz
            )
        else:
            e_eff = e_arr
        phi_flat = blending.phi_3d.ravel()
        g_lift = blending.lift_g_3d.ravel()
        fixed_mask = phi_flat <= 0.0
    else:
        e_eff = e_arr
        fixed_mask = _build_default_fixed_mask(solver, fixed_dofs)
        g_lift = np.zeros(n_dof, dtype=np.float64)

    def _matvec_fn(vec: np.ndarray) -> np.ndarray:
        return solver.matvec(e_eff, vec).ravel()

    f_free_norm = float(np.linalg.norm(f_vec[~fixed_mask])) if np.any(~fixed_mask) else 0.0
    is_pure_spcd = (
        f_free_norm <= 1e-30 and blending is not None and bool(np.any(g_lift != 0.0))
    )

    rel_res_before, bc_leakage_before = _eval_equilibrium_metrics(
        u_pred_glob, _matvec_fn, f_vec, fixed_mask, g_lift, is_pure_spcd
    )
    residual_check_elapsed_s = float(time.perf_counter() - t_res0)

    gate_passed = (rel_res_before <= float(residual_tol)) and (
        bc_leakage_before <= float(bc_tol)
    )

    # 3. Automatic Matrix-Free PCG correction when residual or BC gate fails
    u_out = u_pred_glob
    corrected = False
    corrector_kind = "none"
    pcg_iters = 0
    corrector_elapsed_s = 0.0
    rel_res_after = rel_res_before
    bc_leakage_after = bc_leakage_before

    if not gate_passed:
        t_corr0 = time.perf_counter()
        if blending is not None:
            sol = solve_itd_blended_pcg(
                solver,
                e_arr,
                f_vec,
                blending,
                pcg_tol=pcg_tol,
                max_pcg_iter=max_pcg_iter,
                u_init=u_pred_glob,
            )
            corrector_kind = "itd_blended_pcg"
        else:
            sol = solver.solve_hybrid_pgd_pcg(
                e_arr,
                f_vec,
                fixed_dofs=fixed_dofs,
                pgd_modes=pgd_modes,
                pcg_tol=pcg_tol,
                max_pcg_iter=max_pcg_iter,
                u_init=u_pred_glob,
            )
            corrector_kind = "hidenn_pcg"
        u_out = sol.reconstruct_u_glob()
        pcg_iters = int(sol.pcg_iters)
        corrector_elapsed_s = float(time.perf_counter() - t_corr0)
        corrected = True

        t_res2 = time.perf_counter()
        rel_res_after, bc_leakage_after = _eval_equilibrium_metrics(
            u_out, _matvec_fn, f_vec, fixed_mask, g_lift, is_pure_spcd
        )
        residual_check_elapsed_s += float(time.perf_counter() - t_res2)

    if f_free_norm > 1e-30:
        compliance_Nmm = float(f_vec @ u_out)
    else:
        compliance_Nmm = float(u_out @ _matvec_fn(u_out))

    total_elapsed_s = float(time.perf_counter() - t_total0)
    return PredictCorrectResult(
        u_pred_glob=u_pred_glob,
        u_out_glob=u_out,
        rel_res_before=rel_res_before,
        rel_res_after=rel_res_after,
        bc_leakage_before=bc_leakage_before,
        bc_leakage_after=bc_leakage_after,
        gate_passed=gate_passed,
        corrected=corrected,
        predictor_kind=predictor_kind,
        corrector_kind=corrector_kind,
        pcg_iters=pcg_iters,
        predict_elapsed_s=predict_elapsed_s,
        residual_check_elapsed_s=residual_check_elapsed_s,
        corrector_elapsed_s=corrector_elapsed_s,
        total_elapsed_s=total_elapsed_s,
        compliance_Nmm=compliance_Nmm,
    )
