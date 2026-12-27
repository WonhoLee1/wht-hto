"""Orthogonal +ITD layer: Immersed Tensor Decomposition SDF blending (Zhang et al., 2026).

Enforces exact Dirichlet boundary conditions (including non-planar rollers, pin lines, curved
surfaces, and non-zero SPCD motion) on structured Cartesian background grids via:

    u(x) = g(x) + phi_SDF(x) * u_TD(x),    phi_SDF|_{Gamma_D} = 0

eliminating penalty parameters and body-fitted remeshing. Combines cleanly with:
  - Track A+ITD: ``solve_itd_blended_pcg`` / ``solve_itd_pure_pgd_als`` (single geometry, 0 B 3D K)
  - Track B+ITD: ``ITDParametricSurrogate`` (fixed background-grid POD + exact OOD BC)
  - Track C+ITD: ``solve_parametric_itd_4d`` (zero-snapshot 4D affine + immersed geometry)
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import solve as dense_solve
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
    preconditioner: Literal["block_jacobi", "gmg"] = "block_jacobi",
    gmg_config: Any | None = None,
    gmg_preconditioner: Any | None = None,
    gmg_factory: Any | None = None,
) -> PGDSolution3D:
    """Solve Track A+ITD elasticity via Matrix-Free SDF-blended PCG (0 B 3D K on fine levels).

    Solves ``Phi K Phi u_tilde = Phi (f - K g)`` and recovers ``u = g + Phi u_tilde``,
    guaranteeing exact machine-precision Dirichlet satisfaction (``0.0`` boundary leakage)
    without penalty tuning.

    Note:
        ``reconstruct_u_3d()`` returns the exact physical displacement ``u_full_3d = g + phi * u_tilde``.
        The stored separated factors ``X_modes, Y_modes, Z_modes`` represent the blended interior
        field ``u_tilde`` so that ``g + phi * einsum("mai,maj,mak->ijka", X_modes, Y_modes, Z_modes)``
        reproduces ``u_full_3d`` identically.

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
        preconditioner: ``"block_jacobi"`` (default) or ``"gmg"`` (Matrix-Free 3D Geometric
            Multigrid V-cycle preconditioner).
        gmg_config: Optional ``GMGConfig`` instance when ``preconditioner="gmg"``.
    """
    if preconditioner not in ("block_jacobi", "gmg"):
        raise ValueError(
            f"Unsupported preconditioner={preconditioner!r}; expected 'block_jacobi' or 'gmg'."
        )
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

    def _matvec_itd(v: np.ndarray) -> np.ndarray:
        pv = phi * v
        kpv = solver.matvec(e_eff, pv).ravel()
        out = phi * kpv
        out[~active] = 0.0
        return out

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
        phi_init_mask = phi > 1e-12
        safe_phi_init = np.where(phi_init_mask, phi, 1.0)
        u_tilde = np.where(phi_init_mask, (u_c - g) / safe_phi_init, 0.0)
        if np.all(np.isfinite(u_tilde)):
            au = _matvec_itd(u_tilde)
            denom = float(u_tilde @ au)
            if np.isfinite(denom) and denom > 1e-30:
                alpha0 = float(u_tilde @ rhs_eff) / denom
                if np.isfinite(alpha0) and alpha0 > 0.0:
                    u_tilde *= alpha0
                else:
                    u_tilde[:] = 0.0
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

    gmg_prec_owned: Any | None = None
    try:
      if rel_res > accept_tol:
        # Build preconditioner lazily so 0-iteration deflated +RB solves skip GMG setup.
        if preconditioner == "gmg":
            if gmg_preconditioner is not None:
                gmg_prec = gmg_preconditioner
            elif gmg_factory is not None:
                gmg_prec = gmg_factory()
            else:
                from wht_hto.solvers.gmg_preconditioner import GeometricMultigridPreconditioner3D

                gmg_prec = GeometricMultigridPreconditioner3D(
                    solver, e_eff, phi_3d=blending.phi_3d, config=gmg_config
                )
                gmg_prec_owned = gmg_prec
            _precond = gmg_prec.apply
        else:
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

            def _precond(vec: np.ndarray) -> np.ndarray:
                z_out = np.matmul(b_inv, vec.reshape(solver.n_nodes, 3, 1)).ravel()
                z_out[~active] = 0.0
                return z_out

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
    finally:
        if gmg_prec_owned is not None and hasattr(gmg_prec_owned, "close"):
            gmg_prec_owned.close()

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


def _axis_half_bandwidth(basis: dict[str, np.ndarray]) -> int:
    """Return exact maximum node-index half-bandwidth within any 1D element patch."""
    en = basis["elem_nodes"]
    na = basis["elem_n_act"]
    bw = 0
    for e in range(en.shape[0]):
        m = int(na[e])
        if m > 1:
            row = en[e, :m]
            bw = max(bw, int(np.max(row) - np.min(row)))
    return bw


def _solve_1d_symmetric(A_ax: np.ndarray, b_ax: np.ndarray) -> np.ndarray:
    """Solve a symmetric 1D ALS block on active DOFs with ridge + lstsq fallback."""
    n = b_ax.size
    a_sym = 0.5 * (A_ax + A_ax.T)
    diag_abs = np.abs(np.diag(a_sym))
    max_d = float(np.max(diag_abs)) if diag_abs.size else 0.0
    out = np.zeros(n, dtype=np.float64)
    if not np.isfinite(max_d) or max_d <= 1e-30:
        return out
    act = diag_abs > max(1e-15 * max_d, 1e-30)
    if not np.any(act):
        return out
    a_sub = a_sym[np.ix_(act, act)]
    b_sub = b_ax[act]
    try:
        sol = dense_solve(a_sub, b_sub, assume_a="sym")
        if not np.all(np.isfinite(sol)):
            raise np.linalg.LinAlgError("Non-finite solution in 1D ALS solve.")
    except np.linalg.LinAlgError:
        ridge = max(1e-12 * max_d, 1e-24)
        a_reg = a_sub + ridge * np.eye(a_sub.shape[0], dtype=np.float64)
        try:
            sol = dense_solve(a_reg, b_sub, assume_a="sym")
            if not np.all(np.isfinite(sol)):
                raise np.linalg.LinAlgError("Non-finite solution after ridge.")
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(a_reg, b_sub, rcond=1e-12)
            sol = np.where(np.isfinite(sol), sol, 0.0)
    out[act] = sol
    return out


def _assemble_colored_1d_block(
    axis: int,
    nnx: int,
    nny: int,
    nnz: int,
    half_bw: int,
    matvec_itd: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    r_4d: np.ndarray,
    probe_buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact banded 1D operator ``A_axis`` and RHS ``b_axis`` via graph coloring (0 B 3D K).

    Because ``stride = min(2 * half_bw + 1, nn_axis)`` separates every colored slice beyond
    the exact element stencil support, each color requires only 1 matrix-free matvec and
    recovers the exact entries of ``Phi K Phi`` contracted with the two fixed axes.
    """
    if axis == 0:
        nn_ax = nnx
        other_mats = [np.outer(Y[c], Z[c]) for c in range(3)]
    elif axis == 1:
        nn_ax = nny
        other_mats = [np.outer(X[c], Z[c]) for c in range(3)]
    else:
        nn_ax = nnz
        other_mats = [np.outer(X[c], Y[c]) for c in range(3)]

    other_flat = [m.ravel() for m in other_mats]
    other_nonzero = [bool(np.max(np.abs(m)) > 1e-30) for m in other_mats]
    stride = min(2 * max(0, int(half_bw)) + 1, nn_ax)

    A_ax = np.zeros((3 * nn_ax, 3 * nn_ax), dtype=np.float64)
    b_ax = np.zeros(3 * nn_ax, dtype=np.float64)

    for a in range(3):
        if not other_nonzero[a]:
            continue
        if axis == 0:
            b_ax[a * nn_ax : (a + 1) * nn_ax] = r_4d[:, :, :, a].reshape(nnx, -1) @ other_flat[a]
        elif axis == 1:
            b_ax[a * nn_ax : (a + 1) * nn_ax] = np.einsum("ijk,ik->j", r_4d[:, :, :, a], other_mats[a])
        else:
            b_ax[a * nn_ax : (a + 1) * nn_ax] = r_4d[:, :, :, a].reshape(-1, nnz).T @ other_flat[a]

    for c in range(3):
        if not other_nonzero[c]:
            continue
        om_c = other_mats[c]
        for col in range(stride):
            j_idx = np.arange(col, nn_ax, stride, dtype=np.int64)
            probe_buf.fill(0.0)
            if axis == 0:
                probe_buf[col::stride, :, :, c] = om_c[None, :, :]
            elif axis == 1:
                probe_buf[:, col::stride, :, c] = om_c[:, None, :]
            else:
                probe_buf[:, :, col::stride, c] = om_c[:, :, None]
            w_4d = matvec_itd(probe_buf.ravel()).reshape(nnx, nny, nnz, 3)
            for a in range(3):
                if not other_nonzero[a]:
                    continue
                if axis == 0:
                    col_vals = w_4d[:, :, :, a].reshape(nnx, -1) @ other_flat[a]
                elif axis == 1:
                    col_vals = np.transpose(w_4d[:, :, :, a], (1, 0, 2)).reshape(nn_ax, -1) @ other_flat[a]
                else:
                    col_vals = w_4d[:, :, :, a].reshape(-1, nnz).T @ other_flat[a]
                for j in j_idx:
                    ji = int(j)
                    i0 = max(0, ji - half_bw)
                    i1 = min(nn_ax, ji + half_bw + 1)
                    A_ax[a * nn_ax + i0 : a * nn_ax + i1, c * nn_ax + ji] = col_vals[i0:i1]

    return A_ax, b_ax


def _init_mode_from_residual_peak(
    r_4d: np.ndarray,
    active_4d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize 1D factor triples ``(X, Y, Z)`` from the peak entry of the residual tensor."""
    nnx, nny, nnz, _ = r_4d.shape
    abs_r = np.abs(r_4d)
    flat_peak = int(np.argmax(abs_r))
    i_pk, j_pk, k_pk, a_pk = np.unravel_index(flat_peak, abs_r.shape)
    r_peak = float(abs_r[i_pk, j_pk, k_pk, a_pk])

    X = np.zeros((3, nnx), dtype=np.float64)
    Y = np.zeros((3, nny), dtype=np.float64)
    Z = np.zeros((3, nnz), dtype=np.float64)

    def _safe_unit(vec: np.ndarray, fallback_mask: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(vec))
        if np.isfinite(nrm) and nrm > 1e-30:
            return vec / nrm
        fb = fallback_mask.astype(np.float64)
        fb_nrm = float(np.linalg.norm(fb))
        if fb_nrm > 0.0:
            return fb / fb_nrm
        out = np.ones_like(vec, dtype=np.float64)
        return out / float(np.linalg.norm(out))

    x_ref = _safe_unit(r_4d[:, j_pk, k_pk, a_pk], active_4d[:, j_pk, k_pk, a_pk])
    y_ref = _safe_unit(r_4d[i_pk, :, k_pk, a_pk], active_4d[i_pk, :, k_pk, a_pk])
    z_ref = _safe_unit(r_4d[i_pk, j_pk, :, a_pk], active_4d[i_pk, j_pk, :, a_pk])

    for a in range(3):
        if a == a_pk:
            X[a] = x_ref
            Y[a] = y_ref
            Z[a] = z_ref
        else:
            sx = r_4d[:, j_pk, k_pk, a]
            sy = r_4d[i_pk, :, k_pk, a]
            sz = r_4d[i_pk, j_pk, :, a]
            if r_peak > 0.0 and float(np.linalg.norm(sy)) > 1e-12 * r_peak and float(np.linalg.norm(sz)) > 1e-12 * r_peak:
                X[a] = _safe_unit(sx, np.any(active_4d[:, :, :, a], axis=(1, 2)))
                Y[a] = sy / float(np.linalg.norm(sy))
                Z[a] = sz / float(np.linalg.norm(sz))
            else:
                # Seed orthogonal components with the peak slice so coupled 1D solves
                # immediately capture Poisson coupling on the first ALS sweep.
                X[a] = x_ref.copy()
                Y[a] = y_ref.copy()
                Z[a] = z_ref.copy()
    return X, Y, Z


def _normalize_axis_factors(factors: np.ndarray) -> np.ndarray:
    """Normalize each Cartesian component row of a 1D factor array if non-zero."""
    out = factors.copy()
    for a in range(3):
        nrm = float(np.linalg.norm(out[a]))
        if np.isfinite(nrm) and nrm > 1e-30:
            out[a] /= nrm
        else:
            out[a] = 0.0
    return out


def _mode_component_basis(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    active_4d: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
) -> tuple[list[int], list[np.ndarray]]:
    """Build up to 3 unit-norm component rank-1 vectors ``v_{m,a}`` supported on active DOFs."""
    comps: list[int] = []
    vecs: list[np.ndarray] = []
    n_dof = 3 * nnx * nny * nnz
    for a in range(3):
        nx_a = float(np.linalg.norm(X[a]))
        ny_a = float(np.linalg.norm(Y[a]))
        nz_a = float(np.linalg.norm(Z[a]))
        if nx_a <= 1e-30 or ny_a <= 1e-30 or nz_a <= 1e-30:
            continue
        fld = np.einsum("i,j,k->ijk", X[a], Y[a], Z[a])
        fld *= active_4d[:, :, :, a]
        nrm = float(np.linalg.norm(fld))
        if not np.isfinite(nrm) or nrm <= 1e-30:
            continue
        v = np.zeros(n_dof, dtype=np.float64)
        v.reshape(nnx, nny, nnz, 3)[:, :, :, a] = fld / nrm
        comps.append(a)
        vecs.append(v)
    return comps, vecs


def _solve_galerkin_from_gram(
    a_g: np.ndarray,
    b_g: np.ndarray,
    w_list: list[np.ndarray],
    rhs_eff: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve reduced SPD Galerkin system from assembled symmetric Gram matrix ``a_g`` and ``b_g``."""
    k = b_g.size
    if k == 0:
        return np.zeros(0, dtype=np.float64), 0.0, rhs_eff.copy()
    evals, evecs = np.linalg.eigh(a_g)
    ev_max = float(np.max(evals)) if evals.size else 0.0
    if not np.isfinite(ev_max) or ev_max <= 1e-30:
        return np.zeros(k, dtype=np.float64), 0.0, rhs_eff.copy()
    keep = evals > 1e-12 * ev_max
    if not np.any(keep):
        return np.zeros(k, dtype=np.float64), 0.0, rhs_eff.copy()
    inv_ev = np.where(keep, 1.0 / np.where(keep, evals, 1.0), 0.0)
    q = (evecs * inv_ev[None, :]) @ (evecs.T @ b_g)
    W = np.stack(w_list, axis=0)
    r_new = rhs_eff - W.T @ q
    energy = float(q @ b_g)
    return q, energy, r_new


def _solve_galerkin_eigh(
    v_list: list[np.ndarray],
    w_list: list[np.ndarray],
    rhs_eff: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve reduced SPD Galerkin system ``(V W^T) q = V rhs_eff`` via ``eigh`` pseudoinverse."""
    k = len(v_list)
    if k == 0:
        return np.zeros(0, dtype=np.float64), 0.0, rhs_eff.copy()
    V = np.stack(v_list, axis=0)
    W = np.stack(w_list, axis=0)
    a_g = 0.5 * (V @ W.T + W @ V.T)
    b_g = V @ rhs_eff
    return _solve_galerkin_from_gram(a_g, b_g, w_list, rhs_eff)


def _append_galerkin_gram(
    g_prev: np.ndarray | None,
    b_prev: np.ndarray | None,
    v_prev: list[np.ndarray],
    w_prev: list[np.ndarray],
    v_new: list[np.ndarray],
    w_new: list[np.ndarray],
    rhs_eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Incrementally expand symmetric Galerkin Gram matrix ``G`` and RHS ``b`` (O(M·N))."""
    vn = np.stack(v_new, axis=0)
    wn = np.stack(w_new, axis=0)
    g_nn = 0.5 * (vn @ wn.T + wn @ vn.T)
    b_n = vn @ rhs_eff
    if g_prev is None or b_prev is None or not v_prev:
        return g_nn, b_n
    vo = np.stack(v_prev, axis=0)
    wo = np.stack(w_prev, axis=0)
    g_no = 0.5 * (vn @ wo.T + wn @ vo.T)
    k_old = g_prev.shape[0]
    k_new = vn.shape[0]
    g_out = np.empty((k_old + k_new, k_old + k_new), dtype=np.float64)
    g_out[:k_old, :k_old] = g_prev
    g_out[k_old:, :k_old] = g_no
    g_out[:k_old, k_old:] = g_no.T
    g_out[k_old:, k_old:] = g_nn
    b_out = np.concatenate([b_prev, b_n])
    return g_out, b_out


def _scale_mode_factors(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    active_4d: np.ndarray,
    comps: list[int],
    q_mode: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return balanced 1D mode factors scaled so their sum reproduces ``sum q_a v_{m,a}``."""
    Xo = np.zeros_like(X)
    Yo = np.zeros_like(Y)
    Zo = np.zeros_like(Z)
    for a, qa in zip(comps, q_mode):
        fld = np.einsum("i,j,k->ijk", X[a], Y[a], Z[a]) * active_4d[:, :, :, a]
        nrm = float(np.linalg.norm(fld))
        if nrm <= 1e-30:
            continue
        nx_a = float(np.linalg.norm(X[a]))
        ny_a = float(np.linalg.norm(Y[a]))
        nz_a = float(np.linalg.norm(Z[a]))
        if nx_a <= 1e-30 or ny_a <= 1e-30 or nz_a <= 1e-30:
            continue
        xa = X[a] / nx_a
        ya = Y[a] / ny_a
        za = Z[a] / nz_a
        raw_nrm = float(np.linalg.norm(np.einsum("i,j,k->ijk", xa, ya, za) * active_4d[:, :, :, a]))
        if raw_nrm <= 1e-30:
            continue
        amp = float(qa) / raw_nrm
        cbrt_amp = abs(amp) ** (1.0 / 3.0)
        sign_amp = -1.0 if amp < 0.0 else 1.0
        Xo[a] = (sign_amp * cbrt_amp) * xa
        Yo[a] = cbrt_amp * ya
        Zo[a] = cbrt_amp * za
    return Xo, Yo, Zo


def solve_itd_pure_pgd_als(
    solver: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    f_glob: np.ndarray,
    blending: ITDBlendingField,
    *,
    max_modes: int = 16,
    n_als: int = 3,
    pgd_tol: float = 1e-4,
    backfit_passes: int = 0,
    backfit_top_k: int = 0,
    inn_enhanced: bool = False,
    init_modes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> PGDSolution3D:
    """Solve Track A (TD)+ITD via exact graph-colored matrix-free PGD-ALS (0 B 3D K, zero CP error).

    Solves ``Phi K(E_eff) Phi u_tilde = Phi (f - K(E_eff) g)`` directly in strict FP64 without
    assembling any 3D stiffness matrix and without CP approximation of ``E_3d`` or ``phi_SDF``.
    Every 1D ALS block is recovered identically using graph coloring at stride
    ``min(2 * half_bw + 1, n_axis)`` (9 matvecs/axis for H8, 21 for C-HiDeNN ``p=2, s=1``),
    and global coefficients are updated via an SPD ``eigh`` Galerkin projection with up to
    3 component-wise rank-1 vectors per mode.

    Note:
        ``reconstruct_u_3d()`` returns the exact physical displacement ``u_full_3d = g + phi * u_tilde``.
        The stored separated factors ``X_modes, Y_modes, Z_modes`` represent the blended interior
        field ``u_tilde`` so that ``g + phi * einsum("mai,maj,mak->ijka", X_modes, Y_modes, Z_modes)``
        reproduces ``u_full_3d`` identically.

    Args:
        solver: Matrix-free 3D operator ``CHiDeNNTDSolver3D``.
        E_3d: Element Young's modulus field ``(nx, ny, nz)`` in FP64.
        f_glob: Global nodal force vector ``(3 * n_nodes,)``.
        blending: SDF blending field ``u = g + phi * u_tilde``.
        max_modes: Maximum number of separated PGD modes ``M``.
        n_als: Number of X-Y-Z alternating least squares sweeps per new mode.
        pgd_tol: Relative residual stopping tolerance ``||rhs_eff - A u_tilde|| / ||rhs_eff||``.
        backfit_passes: Optional number of post-loop monotone back-fitting passes.
        backfit_top_k: Maximum number of highest-contribution modes refreshed per back-fit pass.
        inn_enhanced: Metadata flag preserved for parity with ``PGDSolution3D``.
        init_modes: Optional warm-start ``(X_modes, Y_modes, Z_modes)`` from a previous TO step.
    """
    t0 = time.perf_counter()
    nnx, nny, nnz = int(solver.nnx), int(solver.nny), int(solver.nnz)
    e_arr = np.asarray(E_3d, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
    if blending.elem_vol_frac is not None:
        e_eff = e_arr * np.asarray(blending.elem_vol_frac, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
    else:
        e_eff = e_arr

    phi = np.asarray(blending.phi_3d, dtype=np.float64).ravel()
    g = np.asarray(blending.lift_g_3d, dtype=np.float64).ravel()
    f_vec = np.asarray(f_glob, dtype=np.float64).ravel()
    active = phi > 0.0
    active_4d = active.reshape(nnx, nny, nnz, 3)

    if np.any(g != 0.0):
        kg = solver.matvec(e_eff, g).ravel()
    else:
        kg = np.zeros_like(f_vec)
    rhs_eff = phi * (f_vec - kg)
    rhs_eff[~active] = 0.0
    rhs_norm = float(np.linalg.norm(rhs_eff))

    if rhs_norm <= 1e-30 or int(max_modes) <= 0:
        u_out = g.reshape(nnx, nny, nnz, 3).copy()
        return PGDSolution3D(
            X_modes=np.zeros((1, 3, nnx), dtype=np.float64),
            Y_modes=np.zeros((1, 3, nny), dtype=np.float64),
            Z_modes=np.zeros((1, 3, nnz), dtype=np.float64),
            compliance_Nmm=float(f_vec @ g),
            energy_history=[float(f_vec @ g)],
            n_modes=0,
            cp_rel_err=0.0,
            effective_cp_rank=0,
            elapsed_s=float(time.perf_counter() - t0),
            u_full_3d=u_out,
            pcg_iters=0,
            pcg_rel_res=0.0 if rhs_norm <= 1e-30 else 1.0,
            inn_enhanced=bool(inn_enhanced),
            backfit_accepted=0,
        )

    def _matvec_itd(v: np.ndarray) -> np.ndarray:
        pv = phi * v
        kpv = solver.matvec(e_eff, pv).ravel()
        out = phi * kpv
        out[~active] = 0.0
        return out

    half_bws = (
        _axis_half_bandwidth(solver.bx),
        _axis_half_bandwidth(solver.by),
        _axis_half_bandwidth(solver.bz),
    )
    probe_buf = np.zeros((nnx, nny, nnz, 3), dtype=np.float64)

    mode_xyz: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    mode_slices: list[tuple[int, int, list[int]]] = []  # (start_idx, count, comps)
    v_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    g_inc: np.ndarray | None = None
    b_inc: np.ndarray | None = None
    q_cur = np.zeros(0, dtype=np.float64)
    r_vec = rhs_eff.copy()
    energy_cur = 0.0
    energy_hist: list[float] = []
    rel_res = 1.0
    n_sweeps = max(1, int(n_als))

    # Optional warm-start from previous TO iteration's separated modes (re-projected via exact Galerkin).
    if init_modes is not None and len(init_modes) == 3:
        x_p = np.asarray(init_modes[0], dtype=np.float64)
        y_p = np.asarray(init_modes[1], dtype=np.float64)
        z_p = np.asarray(init_modes[2], dtype=np.float64)
        if (
            x_p.ndim == 3
            and y_p.ndim == 3
            and z_p.ndim == 3
            and x_p.shape[1:] == (3, nnx)
            and y_p.shape[1:] == (3, nny)
            and z_p.shape[1:] == (3, nnz)
            and x_p.shape[0] == y_p.shape[0] == z_p.shape[0]
            and x_p.shape[0] >= 1
        ):
            m0 = int(x_p.shape[0])
            k_keep = min(m0, max(1, int(max_modes) - 4))
            m_norms = np.array(
                [
                    float(np.linalg.norm(x_p[i]) * np.linalg.norm(y_p[i]) * np.linalg.norm(z_p[i]))
                    for i in range(m0)
                ],
                dtype=np.float64,
            )
            order = [int(i) for i in np.argsort(-m_norms) if np.isfinite(m_norms[i]) and m_norms[i] > 1e-30][:k_keep]
            for i_w in order:
                Xw = _normalize_axis_factors(x_p[i_w])
                Yw = _normalize_axis_factors(y_p[i_w])
                Zw = _normalize_axis_factors(z_p[i_w])
                comps_w, vecs_w = _mode_component_basis(Xw, Yw, Zw, active_4d, nnx, nny, nnz)
                if not vecs_w:
                    continue
                s0_w = len(v_list)
                v_list.extend(vecs_w)
                w_list.extend([_matvec_itd(v) for v in vecs_w])
                mode_xyz.append((Xw, Yw, Zw))
                mode_slices.append((s0_w, len(vecs_w), comps_w))
            if v_list:
                V_w = np.stack(v_list, axis=0)
                W_w = np.stack(w_list, axis=0)
                g_inc = 0.5 * (V_w @ W_w.T + W_w @ V_w.T)
                b_inc = V_w @ rhs_eff
                q_w, e_w, r_w = _solve_galerkin_from_gram(g_inc, b_inc, w_list, rhs_eff)
                if np.isfinite(e_w) and e_w > 0.0:
                    q_cur = q_w
                    r_vec = r_w
                    r_vec[~active] = 0.0
                    energy_cur = float(e_w)
                    energy_hist.append(float(energy_cur))
                    rel_res = float(np.linalg.norm(r_vec)) / rhs_norm
                else:
                    v_list.clear()
                    w_list.clear()
                    mode_xyz.clear()
                    mode_slices.clear()
                    g_inc = None
                    b_inc = None

    m_start = len(mode_xyz)
    for _m in range(m_start, int(max_modes)):
        if rel_res <= float(pgd_tol):
            break
        r_4d = r_vec.reshape(nnx, nny, nnz, 3)
        if float(np.max(np.abs(r_4d))) <= 1e-30:
            break
        Xm, Ym, Zm = _init_mode_from_residual_peak(r_4d, active_4d)
        for _sw in range(n_sweeps):
            Ax, bx = _assemble_colored_1d_block(
                0, nnx, nny, nnz, half_bws[0], _matvec_itd, Xm, Ym, Zm, r_4d, probe_buf
            )
            Xm = _normalize_axis_factors(_solve_1d_symmetric(Ax, bx).reshape(3, nnx))
            Ay, by = _assemble_colored_1d_block(
                1, nnx, nny, nnz, half_bws[1], _matvec_itd, Xm, Ym, Zm, r_4d, probe_buf
            )
            Ym = _normalize_axis_factors(_solve_1d_symmetric(Ay, by).reshape(3, nny))
            Az, bz = _assemble_colored_1d_block(
                2, nnx, nny, nnz, half_bws[2], _matvec_itd, Xm, Ym, Zm, r_4d, probe_buf
            )
            Zm = _normalize_axis_factors(_solve_1d_symmetric(Az, bz).reshape(3, nnz))

        comps_m, vecs_m = _mode_component_basis(Xm, Ym, Zm, active_4d, nnx, nny, nnz)
        if not vecs_m:
            break
        ws_m = [_matvec_itd(v) for v in vecs_m]
        start_idx = len(v_list)
        g_cand, b_cand = _append_galerkin_gram(g_inc, b_inc, v_list, w_list, vecs_m, ws_m, rhs_eff)
        w_cand = w_list + ws_m
        q_new, energy_new, r_new = _solve_galerkin_from_gram(g_cand, b_cand, w_cand, rhs_eff)
        if not np.isfinite(energy_new) or energy_new < energy_cur - 1e-12 * max(abs(energy_cur), 1.0):
            break
        rel_res_new = float(np.linalg.norm(r_new)) / rhs_norm
        stagnated = (
            energy_cur > 0.0
            and energy_new <= energy_cur + 1e-15 * max(abs(energy_cur), 1.0)
            and rel_res_new >= rel_res * (1.0 - 1e-12)
        )
        v_list = v_list + vecs_m
        w_list = w_cand
        g_inc = g_cand
        b_inc = b_cand
        q_cur = q_new
        r_vec = r_new
        r_vec[~active] = 0.0
        energy_cur = max(energy_cur, energy_new)
        mode_xyz.append((Xm, Ym, Zm))
        mode_slices.append((start_idx, len(vecs_m), comps_m))
        energy_hist.append(float(energy_cur))
        rel_res = rel_res_new
        if stagnated:
            break

    backfit_accepted = 0
    n_bf_passes = max(0, int(backfit_passes))
    n_bf_k = max(0, int(backfit_top_k))
    if n_bf_passes > 0 and n_bf_k > 0 and len(mode_xyz) > 1 and rel_res > float(pgd_tol):
        for _bp in range(n_bf_passes):
            if rel_res <= float(pgd_tol):
                break
            pass_accepted = 0
            mode_scores = [
                (float(np.linalg.norm(q_cur[s0 : s0 + cnt])), idx_m)
                for idx_m, (s0, cnt, _) in enumerate(mode_slices)
            ]
            mode_scores.sort(key=lambda item: item[0], reverse=True)
            for _, idx_m in mode_scores[: min(n_bf_k, len(mode_xyz))]:
                s0, cnt, _comps_old = mode_slices[idx_m]
                # Residual excluding mode idx_m
                r_excl = r_vec.copy()
                for loc_i in range(cnt):
                    r_excl += q_cur[s0 + loc_i] * w_list[s0 + loc_i]
                r_excl[~active] = 0.0
                r_excl_4d = r_excl.reshape(nnx, nny, nnz, 3)

                Xm_old, Ym_old, Zm_old = mode_xyz[idx_m]
                Xm_try, Ym_try, Zm_try = Xm_old.copy(), Ym_old.copy(), Zm_old.copy()
                Ax, bx = _assemble_colored_1d_block(
                    0, nnx, nny, nnz, half_bws[0], _matvec_itd, Xm_try, Ym_try, Zm_try, r_excl_4d, probe_buf
                )
                Xm_try = _normalize_axis_factors(_solve_1d_symmetric(Ax, bx).reshape(3, nnx))
                Ay, by = _assemble_colored_1d_block(
                    1, nnx, nny, nnz, half_bws[1], _matvec_itd, Xm_try, Ym_try, Zm_try, r_excl_4d, probe_buf
                )
                Ym_try = _normalize_axis_factors(_solve_1d_symmetric(Ay, by).reshape(3, nny))
                Az, bz = _assemble_colored_1d_block(
                    2, nnx, nny, nnz, half_bws[2], _matvec_itd, Xm_try, Ym_try, Zm_try, r_excl_4d, probe_buf
                )
                Zm_try = _normalize_axis_factors(_solve_1d_symmetric(Az, bz).reshape(3, nnz))

                comps_try, vecs_try = _mode_component_basis(Xm_try, Ym_try, Zm_try, active_4d, nnx, nny, nnz)
                if not vecs_try:
                    continue
                ws_try = [_matvec_itd(v) for v in vecs_try]
                v_cand = v_list[:s0] + vecs_try + v_list[s0 + cnt :]
                w_cand = w_list[:s0] + ws_try + w_list[s0 + cnt :]
                q_try, energy_try, r_try = _solve_galerkin_eigh(v_cand, w_cand, rhs_eff)
                if np.isfinite(energy_try) and energy_try > energy_cur + 1e-12 * max(abs(energy_cur), 1.0):
                    delta = len(vecs_try) - cnt
                    v_list = v_cand
                    w_list = w_cand
                    q_cur = q_try
                    r_vec = r_try
                    r_vec[~active] = 0.0
                    energy_cur = float(energy_try)
                    mode_xyz[idx_m] = (Xm_try, Ym_try, Zm_try)
                    mode_slices[idx_m] = (s0, len(vecs_try), comps_try)
                    if delta != 0:
                        for j_m in range(idx_m + 1, len(mode_slices)):
                            sj, cj, compj = mode_slices[j_m]
                            mode_slices[j_m] = (sj + delta, cj, compj)
                    energy_hist[-1] = float(energy_cur)
                    rel_res = float(np.linalg.norm(r_vec)) / rhs_norm
                    backfit_accepted += 1
                    pass_accepted += 1
                    if rel_res <= float(pgd_tol):
                        break
            if pass_accepted == 0:
                break

    u_tilde = np.zeros_like(rhs_eff)
    if v_list and q_cur.size:
        V_all = np.stack(v_list, axis=0)
        u_tilde = V_all.T @ q_cur
    u_tilde[~active] = 0.0
    u_full = g + phi * u_tilde
    u_full[~active] = g[~active]

    if mode_xyz:
        x_out_l: list[np.ndarray] = []
        y_out_l: list[np.ndarray] = []
        z_out_l: list[np.ndarray] = []
        for (Xm, Ym, Zm), (s0, cnt, comps_m) in zip(mode_xyz, mode_slices):
            Xo, Yo, Zo = _scale_mode_factors(Xm, Ym, Zm, active_4d, comps_m, q_cur[s0 : s0 + cnt])
            x_out_l.append(Xo)
            y_out_l.append(Yo)
            z_out_l.append(Zo)
        X_modes = np.stack(x_out_l, axis=0)
        Y_modes = np.stack(y_out_l, axis=0)
        Z_modes = np.stack(z_out_l, axis=0)
    else:
        X_modes = np.zeros((1, 3, nnx), dtype=np.float64)
        Y_modes = np.zeros((1, 3, nny), dtype=np.float64)
        Z_modes = np.zeros((1, 3, nnz), dtype=np.float64)

    c_val = float(f_vec @ u_full)
    return PGDSolution3D(
        X_modes=X_modes,
        Y_modes=Y_modes,
        Z_modes=Z_modes,
        compliance_Nmm=c_val,
        energy_history=energy_hist if energy_hist else [0.0],
        n_modes=len(mode_xyz),
        cp_rel_err=0.0,
        effective_cp_rank=0,
        elapsed_s=float(time.perf_counter() - t0),
        u_full_3d=u_full.reshape(nnx, nny, nnz, 3),
        pcg_iters=0,
        pcg_rel_res=rel_res,
        inn_enhanced=bool(inn_enhanced),
        backfit_accepted=backfit_accepted,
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
