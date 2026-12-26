"""Orthogonal +ITD layer: Immersed Tensor Decomposition SDF blending (Zhang et al., 2026).

Enforces exact Dirichlet boundary conditions (including non-planar rollers, pin lines, curved
surfaces, and non-zero SPCD motion) on structured Cartesian background grids via:

    u(x) = g(x) + phi_SDF(x) * u_TD(x),    phi_SDF|_{Gamma_D} = 0

eliminating penalty parameters and body-fitted remeshing. Combines cleanly with:
  - Track A+ITD: ``solve_itd_blended_pcg`` (single geometry, 0 B 3D K)
  - Track B+ITD: ``ITDParametricSurrogate`` (fixed background-grid POD + exact OOD BC)
  - Track C+ITD: ``solve_parametric_itd_4d`` (zero-snapshot 4D affine + immersed geometry)
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D, PGDSolution3D
from wht_hto.solvers.parametric_chidenn_td import (
    AffineLoadTerm4D,
    AffineTerm4D,
    ParametricSolution4D,
    solve_parametric_chidenn_td_4d,
)
from wht_hto.solvers.rom_inn_surrogate import INNTDParametricSurrogate


@dataclass
class ITDBlendingField:
    """SDF blending field ``u = g + phi * u_tilde`` and optional immersed subcell fractions."""

    phi_3d: np.ndarray
    lift_g_3d: np.ndarray
    elem_vol_frac: np.ndarray | None = None
    delta_mm: float = 0.0
    profile: str = "tanh"


def build_itd_blending_from_fixed_dofs(
    fixed_dofs: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
    coords: np.ndarray,
    *,
    delta_mm: float,
    spcd_values: dict[int, float] | None = None,
    profile: Literal["tanh", "linear", "exact_mask"] = "tanh",
    elem_vol_frac: np.ndarray | None = None,
) -> ITDBlendingField:
    """Construct exact SDF-based Dirichlet blending field from component-wise ``fixed_dofs``.

    Uses ``scipy.spatial.cKDTree`` per Cartesian component so ``phi == 0.0`` exactly at every
    constrained DOF and ``0 < phi <= 1`` everywhere in the interior.
    """
    n_nodes = int(nnx) * int(nny) * int(nnz)
    c_arr = np.asarray(coords, dtype=np.float64).reshape(n_nodes, 3)
    if delta_mm <= 0.0:
        raise ValueError(f"delta_mm must be > 0, got {delta_mm}.")

    fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    if fd.size > 0 and (np.any(fd < 0) or np.any(fd >= 3 * n_nodes)):
        raise ValueError("fixed_dofs contains out-of-range DOF indices.")

    phi_flat = np.ones((n_nodes, 3), dtype=np.float64)
    lift_flat = np.zeros((n_nodes, 3), dtype=np.float64)

    for comp in range(3):
        c_dofs = fd[(fd % 3) == comp]
        if c_dofs.size == 0:
            continue
        c_nodes = c_dofs // 3
        if profile == "exact_mask":
            phi_flat[c_nodes, comp] = 0.0
        else:
            tree = cKDTree(c_arr[c_nodes])
            dists, _ = tree.query(c_arr)
            if profile == "tanh":
                phi_c = np.tanh(dists / float(delta_mm))
            elif profile == "linear":
                phi_c = np.minimum(dists / float(delta_mm), 1.0)
            else:
                raise ValueError(f"Unsupported ITD profile={profile!r}.")
            phi_c[c_nodes] = 0.0
            phi_flat[:, comp] = phi_c

    if spcd_values:
        for dof_id, val in spcd_values.items():
            di = int(dof_id)
            if di < 0 or di >= 3 * n_nodes:
                raise ValueError(f"SPCD dof_id {di} out of range [0, {3 * n_nodes}).")
            nd = di // 3
            cp = di % 3
            lift_flat[nd, cp] = float(val)
            phi_flat[nd, cp] = 0.0

    evf = None if elem_vol_frac is None else np.asarray(elem_vol_frac, dtype=np.float64).copy()
    return ITDBlendingField(
        phi_3d=phi_flat.reshape(nnx, nny, nnz, 3),
        lift_g_3d=lift_flat.reshape(nnx, nny, nnz, 3),
        elem_vol_frac=evf,
        delta_mm=float(delta_mm),
        profile=profile,
    )


def compute_subcell_volume_fractions(
    mesh: StructuredHexMesh3D,
    sdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    n_sub: int = 3,
    alpha_min: float = 1e-6,
) -> np.ndarray:
    """Compute immersed element volume fractions ``(nx, ny, nz)`` by ``n_sub^3`` sub-sampling.

    Evaluates ``sdf_fn(pts) <= 0`` on uniform sub-cell quadrature points inside each structured
    H8 element, softening staircased curved/hole boundaries on Cartesian background grids.
    """
    ns = max(1, int(n_sub))
    offs = (np.arange(ns, dtype=np.float64) + 0.5) / float(ns) - 0.5
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    rel = np.stack([ox.ravel() * mesh.dx, oy.ravel() * mesh.dy, oz.ravel() * mesh.dz], axis=1)  # (ns^3, 3)

    centers = mesh.elem_centers  # (n_elems, 3)
    pts = (centers[:, None, :] + rel[None, :, :]).reshape(-1, 3)
    sdf_vals = np.asarray(sdf_fn(pts), dtype=np.float64).reshape(mesh.n_elems, rel.shape[0])
    fracs = np.mean(sdf_vals <= 0.0, axis=1)
    fracs = np.maximum(fracs, float(alpha_min))
    return fracs.reshape(mesh.nx, mesh.ny, mesh.nz)


def solve_itd_blended_pcg(
    solver: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    f_glob: np.ndarray,
    blending: ITDBlendingField,
    *,
    pcg_tol: float = 1e-7,
    max_pcg_iter: int = 1000,
    u_init: np.ndarray | None = None,
    deflation_basis: np.ndarray | None = None,
    deflation_accept_tol: float | None = None,
) -> PGDSolution3D:
    """Solve Track A+ITD elasticity via Matrix-Free SDF-blended Block-Jacobi PCG (0 B 3D K).

    Solves ``Phi K Phi u_tilde = Phi (f - K g)`` and recovers ``u = g + Phi u_tilde``,
    guaranteeing exact machine-precision Dirichlet satisfaction (``0.0`` boundary leakage)
    without penalty tuning.

    Args:
        solver: Matrix-free 3D operator ``CHiDeNNTDSolver3D``.
        E_3d: Element Young's modulus field ``(nx, ny, nz)`` in FP64.
        f_glob: Global nodal force vector ``(3 * n_nodes,)``.
        blending: SDF blending field ``u = g + phi * u_tilde``.
        pcg_tol: Relative residual convergence tolerance for PCG.
        max_pcg_iter: Maximum PCG iteration count.
        u_init: Optional previous physical displacement field for Rayleigh warm-start.
        deflation_basis: Optional 2D array ``(k, 3 * n_nodes)`` of homogeneous
            physical displacement basis vectors (satisfying ``v = phi * u_tilde``,
            i.e., ``u - g`` on interior DOFs with ``0`` on constrained DOFs) used to
            build a true A-orthogonal Deflated PCG subspace inside blended
            ``u_tilde`` coordinates. When ``g`` vanishes on active DOFs (as in
            ``build_itd_blending_from_fixed_dofs``), orthonormalized snapshots from
            ``OnTheFlyRBSpace`` satisfy this contract directly.
        deflation_accept_tol: Optional relaxed relative residual threshold for accepting
            the initial deflated Galerkin projection in 0 PCG iterations.
    """
    t0 = time.perf_counter()
    e_arr = np.asarray(E_3d, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
    if blending.elem_vol_frac is not None:
        e_eff = e_arr * np.asarray(blending.elem_vol_frac, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
    else:
        e_eff = e_arr

    phi = blending.phi_3d.ravel()
    g = blending.lift_g_3d.ravel()
    f_vec = np.asarray(f_glob, dtype=np.float64).ravel()
    active = phi > 0.0
    safe_phi = np.where(active, phi, 1.0)

    if np.any(g != 0.0):
        kg = solver.matvec(e_eff, g).ravel()
    else:
        kg = np.zeros_like(f_vec)
    rhs_eff = phi * (f_vec - kg)
    rhs_eff[~active] = 0.0
    rhs_norm = float(np.linalg.norm(rhs_eff))

    if rhs_norm <= 1e-30:
        u_out = g.reshape(solver.nnx, solver.nny, solver.nnz, 3).copy()
        return PGDSolution3D(
            X_modes=np.zeros((1, 3, solver.nnx), dtype=np.float64),
            Y_modes=np.zeros((1, 3, solver.nny), dtype=np.float64),
            Z_modes=np.zeros((1, 3, solver.nnz), dtype=np.float64),
            compliance_Nmm=float(f_vec @ g),
            energy_history=[float(f_vec @ g)],
            n_modes=0,
            cp_rel_err=0.0,
            effective_cp_rank=0,
            elapsed_s=float(time.perf_counter() - t0),
            u_full_3d=u_out,
            pcg_iters=0,
            pcg_rel_res=0.0,
        )

    # Diagonal-scaled 3x3 nodal Block-Jacobi preconditioner for A_itd = Phi K Phi
    blocks = solver.block_diag_stiffness(e_eff)
    phi_n = blending.phi_3d.reshape(solver.n_nodes, 3)
    blocks = blocks * (phi_n[:, :, None] * phi_n[:, None, :])
    diag_vals = np.diagonal(blocks, axis1=1, axis2=2)
    max_diag = float(np.max(np.abs(diag_vals))) if diag_vals.size else 1.0
    tol_diag = max(1e-15 * max_diag, 1e-30)
    for c in range(3):
        zero_c = np.abs(blocks[:, c, c]) <= tol_diag
        if np.any(zero_c):
            blocks[zero_c, c, :] = 0.0
            blocks[zero_c, :, c] = 0.0
            blocks[zero_c, c, c] = 1.0
    try:
        b_inv = np.linalg.inv(blocks)
    except np.linalg.LinAlgError:
        b_inv = np.zeros_like(blocks)
        for c in range(3):
            dc = blocks[:, c, c]
            b_inv[:, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)
    bad_blk = ~np.all(np.isfinite(b_inv), axis=(1, 2))
    if np.any(bad_blk):
        b_inv[bad_blk] = 0.0
        for c in range(3):
            dc = blocks[bad_blk, c, c]
            b_inv[bad_blk, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)

    def _matvec_itd(v: np.ndarray) -> np.ndarray:
        pv = phi * v
        kpv = solver.matvec(e_eff, pv).ravel()
        out = phi * kpv
        out[~active] = 0.0
        return out

    def _precond(vec: np.ndarray) -> np.ndarray:
        z_out = np.einsum("nij,nj->ni", b_inv, vec.reshape(solver.n_nodes, 3)).ravel()
        z_out[~active] = 0.0
        return z_out

    u_tilde = np.zeros_like(f_vec)
    defl_active = False
    v_defl: np.ndarray | None = None
    w_defl: np.ndarray | None = None
    a_defl_inv: np.ndarray | None = None
    r_defl_init: np.ndarray | None = None

    if deflation_basis is not None and np.asarray(deflation_basis).size > 0:
        v_cand = np.asarray(deflation_basis, dtype=np.float64)
        if v_cand.ndim == 2 and v_cand.shape[0] >= 1 and v_cand.shape[1] == f_vec.size:
            phi_defl_mask = phi > 1e-12
            safe_phi_defl = np.where(phi_defl_mask, phi, 1.0)
            v_tilde = np.where(phi_defl_mask[None, :], v_cand / safe_phi_defl[None, :], 0.0)
            row_norms = np.linalg.norm(v_tilde, axis=1)
            keep_r = np.all(np.isfinite(v_tilde), axis=1) & np.isfinite(row_norms) & (row_norms > 1e-14)
            if np.any(keep_r):
                v_defl = v_tilde[keep_r] / row_norms[keep_r, None]
                w_defl = np.stack([_matvec_itd(v_defl[i]) for i in range(v_defl.shape[0])], axis=0)
                a_defl = 0.5 * (v_defl @ w_defl.T + w_defl @ v_defl.T)
                if np.all(np.isfinite(a_defl)):
                    evals_d, evecs_d = np.linalg.eigh(a_defl)
                    ev_max = float(np.max(evals_d)) if evals_d.size else 0.0
                    if ev_max > 0.0:
                        keep_ev = evals_d > 1e-10 * ev_max
                        if np.any(keep_ev):
                            ev_inv = np.where(keep_ev, 1.0 / np.where(keep_ev, evals_d, 1.0), 0.0)
                            a_defl_inv = (evecs_d * ev_inv[None, :]) @ evecs_d.T
                            q0 = a_defl_inv @ (v_defl @ rhs_eff)
                            u_tilde = v_defl.T @ q0
                            u_tilde[~active] = 0.0
                            r_defl_init = rhs_eff - (w_defl.T @ q0)
                            r_defl_init[~active] = 0.0
                            defl_active = True

    if not defl_active and u_init is not None:
        u_c = np.asarray(u_init, dtype=np.float64).ravel()
        u_tilde = np.where(active, (u_c - g) / safe_phi, 0.0)
        au = _matvec_itd(u_tilde)
        denom = float(u_tilde @ au)
        if denom > 1e-30:
            alpha0 = float(u_tilde @ rhs_eff) / denom
            if np.isfinite(alpha0) and alpha0 > 0.0:
                u_tilde *= alpha0
            else:
                u_tilde[:] = 0.0
        else:
            u_tilde[:] = 0.0

    r = r_defl_init if (defl_active and r_defl_init is not None) else (rhs_eff - _matvec_itd(u_tilde))
    r[~active] = 0.0
    rel_res = float(np.linalg.norm(r)) / rhs_norm
    accept_tol = (
        max(float(pcg_tol), float(deflation_accept_tol))
        if (defl_active and deflation_accept_tol is not None)
        else float(pcg_tol)
    )
    iters = 0

    if rel_res > accept_tol:
        z = _precond(r)
        if defl_active and v_defl is not None and w_defl is not None and a_defl_inv is not None:
            p = z - v_defl.T @ (a_defl_inv @ (w_defl @ z))
            p[~active] = 0.0
        else:
            p = z.copy()
        rz = float(r @ z)

        for it in range(1, max(1, int(max_pcg_iter)) + 1):
            if rel_res <= pcg_tol:
                break
            ap = _matvec_itd(p)
            pap = float(p @ ap)
            if not np.isfinite(pap) or pap <= 0.0:
                break
            alpha = rz / pap
            u_tilde += alpha * p
            r -= alpha * ap
            iters = it
            rel_res = float(np.linalg.norm(r)) / rhs_norm
            if rel_res <= pcg_tol:
                break
            refreshed = False
            if it % 80 == 0:
                refreshed = True
                r = rhs_eff - _matvec_itd(u_tilde)
                r[~active] = 0.0
                if defl_active and v_defl is not None and w_defl is not None and a_defl_inv is not None:
                    dq = a_defl_inv @ (v_defl @ r)
                    u_tilde += v_defl.T @ dq
                    r -= w_defl.T @ dq
                    r[~active] = 0.0
                rel_res = float(np.linalg.norm(r)) / rhs_norm
                if rel_res <= pcg_tol:
                    break
            z = _precond(r)
            rz_new = float(r @ z)
            if not np.isfinite(rz_new) or rz_new <= 0.0 or rz <= 0.0:
                break
            beta = rz_new / rz
            if defl_active and v_defl is not None and w_defl is not None and a_defl_inv is not None:
                if refreshed:
                    p_raw = z + beta * p
                    p = p_raw - v_defl.T @ (a_defl_inv @ (w_defl @ p_raw))
                else:
                    p = z - v_defl.T @ (a_defl_inv @ (w_defl @ z)) + beta * p
                p[~active] = 0.0
            else:
                p = z + beta * p
            rz = rz_new

    u_full = g + phi * u_tilde
    u_full[~active] = g[~active]
    c_val = float(f_vec @ u_full)
    return PGDSolution3D(
        X_modes=np.zeros((1, 3, solver.nnx), dtype=np.float64),
        Y_modes=np.zeros((1, 3, solver.nny), dtype=np.float64),
        Z_modes=np.zeros((1, 3, solver.nnz), dtype=np.float64),
        compliance_Nmm=c_val,
        energy_history=[c_val],
        n_modes=0,
        cp_rel_err=0.0,
        effective_cp_rank=0,
        elapsed_s=float(time.perf_counter() - t0),
        u_full_3d=u_full.reshape(solver.nnx, solver.nny, solver.nnz, 3),
        pcg_iters=iters,
        pcg_rel_res=rel_res,
    )


class ITDParametricSurrogate:
    """Track B+ITD surrogate combining fixed background-grid POD + 1D C-HiDeNN with SDF blending.

    Every ID and OOD prediction strictly satisfies ``u(theta*) = g(theta*) + phi(theta*) * u_tilde(theta*)``
    with zero Dirichlet boundary leakage.
    """

    def __init__(self) -> None:
        self.base_surrogate = INNTDParametricSurrogate()
        self.blending_fn: Callable[[float], ITDBlendingField] | None = None
        self.fit_elapsed_s: float = 0.0

    def fit(
        self,
        theta_knots: np.ndarray,
        u_tilde_snapshots: np.ndarray,
        blending_fn: Callable[[float], ITDBlendingField],
        *,
        max_spatial_modes: int = 16,
        energy_tol: float = 1e-5,
        interp_kind: Literal["chidenn_1d", "linear", "lagrange"] = "chidenn_1d",
        p_order: int = 2,
        s_patch: int = 1,
        a_dilation: float = 2.5,
    ) -> ITDParametricSurrogate:
        """Fit Track B+ITD surrogate on blended interior displacement snapshots ``u_tilde``."""
        t0 = time.perf_counter()
        self.blending_fn = blending_fn
        self.base_surrogate.fit(
            [np.asarray(theta_knots, dtype=np.float64).ravel()],
            np.asarray(u_tilde_snapshots, dtype=np.float64),
            max_spatial_modes=max_spatial_modes,
            energy_tol=energy_tol,
            interp_kind=interp_kind,
            p_order=p_order,
            s_patch=s_patch,
            a_dilation=a_dilation,
        )
        self.fit_elapsed_s = float(time.perf_counter() - t0)
        return self

    def predict(self, theta_val: float) -> np.ndarray:
        """Predict blended physical field ``g(theta*) + phi(theta*) * u_tilde_hat(theta*)``."""
        if self.blending_fn is None:
            raise RuntimeError("Call fit() before predict().")
        u_tilde = self.base_surrogate.predict([float(theta_val)])
        blend = self.blending_fn(float(theta_val))
        return blend.lift_g_3d + blend.phi_3d * u_tilde

    def predict_with_residual_gate(
        self,
        theta_val: float,
        matvec_fn: Callable[[np.ndarray], np.ndarray],
        f_vec: np.ndarray,
        fixed_mask: np.ndarray | None = None,
        *,
        tol: float = 0.01,
        corrector_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Predict ITD-blended field and report physical equilibrium residual."""
        from wht_hto.solvers.rom_inn_surrogate import compute_relative_residual

        t0 = time.perf_counter()
        u_hat = self.predict(theta_val)
        t_pred = float(time.perf_counter() - t0)
        rel_res = compute_relative_residual(u_hat, matvec_fn, f_vec, fixed_mask=fixed_mask)
        gate_passed = rel_res <= float(tol)
        u_out = u_hat
        t_corr = 0.0
        rel_after = rel_res
        corrected = False
        if not gate_passed and corrector_fn is not None:
            tc = time.perf_counter()
            u_out = np.asarray(corrector_fn(u_hat), dtype=np.float64).reshape(u_hat.shape)
            t_corr = float(time.perf_counter() - tc)
            rel_after = compute_relative_residual(u_out, matvec_fn, f_vec, fixed_mask=fixed_mask)
            corrected = True
        return {
            "u_pred": u_hat,
            "u_out": u_out,
            "rel_residual": rel_res,
            "rel_residual_after": rel_after,
            "gate_passed": gate_passed,
            "corrected": corrected,
            "predict_elapsed_s": t_pred,
            "corrector_elapsed_s": t_corr,
        }


def solve_parametric_itd_4d(
    terms: Sequence[AffineTerm4D],
    load_terms: Sequence[AffineLoadTerm4D],
    theta_knots: np.ndarray,
    blending: ITDBlendingField,
    *,
    max_modes: int = 16,
    n_als: int = 5,
    pgd_tol: float = 1e-5,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_dofs: np.ndarray | None = None,
    penalty_scale: float = 1e3,
    use_chidenn_theta: bool = True,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
    device: Literal["cpu", "cuda", "auto"] = "auto",
    seed: int = 7,
) -> tuple[ParametricSolution4D, Callable[[float], np.ndarray]]:
    """Solve Track C+ITD zero-snapshot 4D parametric problem with SDF blending projection.

    Returns ``(sol_4d, eval_blended_u3d)`` where ``eval_blended_u3d(theta)`` strictly enforces
    ``u = g + phi * u_TD(theta)`` with zero Dirichlet leakage on curved/immersed domains.
    """
    sol = solve_parametric_chidenn_td_4d(
        terms,
        load_terms,
        theta_knots,
        max_modes=max_modes,
        n_als=n_als,
        pgd_tol=pgd_tol,
        fixed_x_nodes=fixed_x_nodes,
        fixed_dofs=fixed_dofs,
        penalty_scale=penalty_scale,
        use_chidenn_theta=use_chidenn_theta,
        p_order=p_order,
        s_patch=s_patch,
        a_dilation=a_dilation,
        device=device,
        seed=seed,
    )

    def _eval_blended_u3d(theta_val: float) -> np.ndarray:
        u_raw = sol.reconstruct_u_3d(float(theta_val))
        return blending.lift_g_3d + blending.phi_3d * u_raw

    return sol, _eval_blended_u3d
