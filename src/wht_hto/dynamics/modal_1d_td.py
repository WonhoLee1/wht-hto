"""1D-separated Rayleigh-Ritz modal estimators (1D beam bound & zero-3D-assembly 3D TD solver)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from wht_hto.dynamics.spacetime_pgd_solver import (
    _assemble_mass_block_X,
    _assemble_mass_block_Y,
    _assemble_mass_block_Z,
    _solve_reg,
    _unit_rows_comp,
    build_separated_mass_operator,
    mass_bilinear_3x3,
)
from wht_hto.solvers.chidenn_td_solver import (
    CHiDeNNTDSolver3D,
    _add_penalty_X,
    _add_penalty_Y,
    _add_penalty_Z,
    _apply_1d_dirichlet_comp,
    _assemble_block_X,
    _assemble_block_Y,
    _assemble_block_Z,
    build_separated_bcs_from_fixed_dofs,
    elastic_bilinear_3x3,
)
from wht_hto.solvers.node_morphing_td import MorphedGrid1D, build_morphed_operator_from_field


@dataclass
class SeparatedModalResult:
    """Result container for zero-3D-assembly 1D-separated Rayleigh-Ritz eigenmode solver."""

    freqs_hz: np.ndarray
    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    eigenvectors_red: np.ndarray
    n_basis_modes: int
    cp_rel_err_k: float
    cp_rel_err_m: float
    elapsed_s: float

    def reconstruct_mode_3d(self, mode_idx: int) -> np.ndarray:
        """Reconstruct 3D nodal mode shape `(nnx, nny, nnz, 3)` for eigenmode ``mode_idx``."""
        m_cnt = self.X_modes.shape[0]
        q_vec = self.eigenvectors_red[:, int(mode_idx)].reshape(m_cnt, 3)
        return np.einsum(
            "ma,mai,maj,mak->ijka",
            q_vec,
            self.X_modes,
            self.Y_modes,
            self.Z_modes,
            optimize=True,
        )


def solve_1d_beam_modal_upper_bound(K_x: np.ndarray, M_x: np.ndarray, n_modes: int = 3) -> np.ndarray:
    """Solve symmetric 1D cantilever generalized eigenproblem K_x v = lambda M_x v (clamped at index 0)."""
    ev, _ = eigh(K_x[1:, 1:], M_x[1:, 1:])
    ev = np.maximum(ev[:n_modes], 0.0)
    return np.sqrt(ev) / (2.0 * np.pi)


def solve_3d_separated_td_eigenmodes(
    geometry: CHiDeNNTDSolver3D | MorphedGrid1D,
    E_3d: np.ndarray,
    rho_m_3d: np.ndarray,
    *,
    n_modes: int = 6,
    n_basis_modes: int = 12,
    n_als: int = 4,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    fixed_dofs: np.ndarray | None = None,
    nu: float | None = None,
    cp_rank: int = 12,
    cp_max_rank: int = 24,
    cp_adaptive_tol: float = 0.05,
    penalty_scale: float = 1e3,
    seed: int = 7,
) -> SeparatedModalResult:
    """Compute 3D Rayleigh-Ritz eigenfrequencies via 1D-separated inverse-iteration ALS.

    Zero 3D global stiffness or mass matrix is ever assembled. Builds a compact basis of
    ``n_basis_modes`` 1D-separated displacement modes by solving ``K Phi_new ~ M Phi_seed``
    via 1D ALS sweeps, then solves the regularized ``3M x 3M`` generalized eigenproblem.

    Args:
        geometry: ``CHiDeNNTDSolver3D`` or non-uniform ``MorphedGrid1D``.
        E_3d: Element Young's modulus field `(nx, ny, nz)` (MPa).
        rho_m_3d: Element mass density field `(nx, ny, nz)` (`tonne/mm^3`).
        n_modes: Number of lowest eigenfrequencies to return.
        n_basis_modes: Number of 1D-separated spatial basis modes generated.
        n_als: 1D ALS sweeps per basis mode.
        fixed_x_nodes: Clamped X-planes when ``fixed_dofs`` is ``None``.
        fixed_y_nodes: Clamped Y-planes when ``fixed_dofs`` is ``None``.
        fixed_z_nodes: Clamped Z-planes when ``fixed_dofs`` is ``None``.
        fixed_dofs: Optional arbitrary component-wise fixed DOF array.
        nu: Poisson's ratio (required when ``geometry`` is ``MorphedGrid1D``).
        cp_rank: Initial non-negative CP rank.
        cp_max_rank: Maximum non-negative CP rank.
        cp_adaptive_tol: Adaptive CP relative error tolerance.
        penalty_scale: Penalty factor for non-plane ``fixed_dofs``.
        seed: Deterministic random seed for higher basis modes.

    Returns:
        ``SeparatedModalResult`` containing Rayleigh-Ritz frequencies (Hz) and separated modes.
    """
    t0 = time.perf_counter()
    if isinstance(geometry, CHiDeNNTDSolver3D):
        nx, ny, nz = geometry.nx, geometry.ny, geometry.nz
        nnx, nny, nnz = geometry.nnx, geometry.nny, geometry.nnz
        lx, ly, lz = geometry.Lx, geometry.Ly, geometry.Lz
        e_arr = np.asarray(E_3d, dtype=np.float64).reshape(nx, ny, nz)
        op_k = geometry.build_separated_operator(
            e_arr, rank_rho=cp_rank, max_rank=cp_max_rank, adaptive_tol=cp_adaptive_tol
        )
    elif isinstance(geometry, MorphedGrid1D):
        if nu is None:
            raise ValueError("nu must be provided when geometry is MorphedGrid1D.")
        nx, ny, nz = geometry.shape_elems
        nnx, nny, nnz = nx + 1, ny + 1, nz + 1
        lx, ly, lz = geometry.lengths
        e_arr = np.asarray(E_3d, dtype=np.float64).reshape(nx, ny, nz)
        op_k = build_morphed_operator_from_field(
            geometry, e_arr, float(nu), rank_rho=cp_rank, max_rank=cp_max_rank, adaptive_tol=cp_adaptive_tol
        )
    else:
        raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}.")

    op_m = build_separated_mass_operator(
        geometry, rho_m_3d, rank_rho=cp_rank, max_rank=cp_max_rank, adaptive_tol=cp_adaptive_tol
    )

    if fixed_dofs is not None:
        h_min = min(lx / nx, ly / ny, lz / nz)
        gamma = float(penalty_scale) * max(float(np.max(e_arr)), 1.0) * h_min
        fx_c, fy_c, fz_c, pen_bcs = build_separated_bcs_from_fixed_dofs(fixed_dofs, nnx, nny, nnz, gamma=gamma)
    else:
        fx_c = (fixed_x_nodes, fixed_x_nodes, fixed_x_nodes)
        fy_c = (fixed_y_nodes, fixed_y_nodes, fixed_y_nodes)
        fz_c = (fixed_z_nodes, fixed_z_nodes, fixed_z_nodes)
        pen_bcs = []

    c11_v, lam_v, mu_v = float(op_k.c11), float(op_k.lam), float(op_k.mu)
    Mx_k, Dx_k, Sx_k = np.stack(op_k.Mx), np.stack(op_k.Dx), np.stack(op_k.Sx)
    My_k, Dy_k, Sy_k = np.stack(op_k.My), np.stack(op_k.Dy), np.stack(op_k.Sy)
    Mz_k, Dz_k, Sz_k = np.stack(op_k.Mz), np.stack(op_k.Dz), np.stack(op_k.Sz)
    Mx_m, My_m, Mz_m = np.stack(op_m.Mx), np.stack(op_m.My), np.stack(op_m.Mz)

    s_x = np.linspace(0.0, 1.0, nnx, dtype=np.float64)
    s_y = np.linspace(-1.0, 1.0, nny, dtype=np.float64)
    s_z = np.linspace(-1.0, 1.0, nnz, dtype=np.float64)

    # Diverse kinematic inertial seeds (Euler-Bernoulli bending Z/Y, axial X, torsion, higher harmonics)
    seed_profiles = [
        (
            np.vstack([s_x, s_x, s_x**2]),
            np.ones((3, nny)),
            np.vstack([-s_z, np.ones(nnz), np.ones(nnz)]),
        ),
        (
            np.vstack([s_x, s_x**2, s_x]),
            np.vstack([-s_y, np.ones(nny), np.ones(nny)]),
            np.ones((3, nnz)),
        ),
        (
            np.vstack([s_x, s_x, s_x]),
            np.vstack([np.ones(nny), np.ones(nny), s_y]),
            np.vstack([np.ones(nnz), -s_z, np.ones(nnz)]),
        ),
        (
            np.vstack([np.sin(np.pi * s_x), np.sin(np.pi * s_x), np.sin(np.pi * s_x)]),
            np.vstack([np.ones(nny), -s_y, np.ones(nny)]),
            np.vstack([-s_z, np.ones(nnz), np.ones(nnz)]),
        ),
    ]

    rng = np.random.default_rng(seed)
    Xs: list[np.ndarray] = []
    Ys: list[np.ndarray] = []
    Zs: list[np.ndarray] = []

    def _solve_rr(xs_list: list[np.ndarray], ys_list: list[np.ndarray], zs_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        m_c = len(xs_list)
        k_r = np.zeros((3 * m_c, 3 * m_c), dtype=np.float64)
        m_r = np.zeros((3 * m_c, 3 * m_c), dtype=np.float64)
        for i in range(m_c):
            si = slice(3 * i, 3 * i + 3)
            for j in range(i, m_c):
                sj = slice(3 * j, 3 * j + 3)
                kb = elastic_bilinear_3x3(
                    c11_v, lam_v, mu_v,
                    Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k,
                    xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j],
                    penalty_bcs=pen_bcs,
                )
                mb = mass_bilinear_3x3(Mx_m, My_m, Mz_m, xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j])
                k_r[si, sj] = kb
                k_r[sj, si] = kb.T
                m_r[si, sj] = mb
                m_r[sj, si] = mb.T
        k_r = 0.5 * (k_r + k_r.T)
        m_r = 0.5 * (m_r + m_r.T)
        ev_m, vec_m = np.linalg.eigh(m_r)
        m_max = max(float(np.max(ev_m)), 1e-30)
        keep = ev_m > (1e-11 * m_max)
        w_m = vec_m[:, keep] / np.sqrt(ev_m[keep])[None, :]
        h_m = w_m.T @ k_r @ w_m
        h_m = 0.5 * (h_m + h_m.T)
        om_sq, q_h = eigh(h_m)
        om_sq = np.maximum(om_sq, 0.0)
        return om_sq, w_m @ q_h

    def _enrich_from_rr_residual(
        q_target: np.ndarray,
        lam_target: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute one rank-1 1D-ALS correction solving `K delta ~ lam_t M u_t - K u_t`."""
        m_cur = len(Xs)
        q_mat = q_target.reshape(m_cur, 3)
        y_loc = _unit_rows_comp(rng.standard_normal((3, nny)), fy_c)
        z_loc = _unit_rows_comp(rng.standard_normal((3, nnz)), fz_c)
        x_loc = np.zeros((3, nnx), dtype=np.float64)
        for _ in range(max(1, int(n_als))):
            ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, y_loc, z_loc, y_loc, z_loc)
            if pen_bcs:
                _add_penalty_X(ax, nnx, pen_bcs, y_loc, z_loc, y_loc, z_loc)
            bx = np.zeros(3 * nnx, dtype=np.float64)
            for j in range(m_cur):
                qj = q_mat[j]
                if float(np.max(np.abs(qj))) <= 1e-30:
                    continue
                xj_q = (Xs[j] * qj[:, None]).ravel()
                bm = _assemble_mass_block_X(Mx_m, My_m, Mz_m, y_loc, z_loc, Ys[j], Zs[j])
                bk = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, y_loc, z_loc, Ys[j], Zs[j])
                if pen_bcs:
                    _add_penalty_X(bk, nnx, pen_bcs, y_loc, z_loc, Ys[j], Zs[j])
                bx += (lam_target * (bm @ xj_q)) - (bk @ xj_q)
            _apply_1d_dirichlet_comp(ax, bx, nnx, fx_c)
            x_loc = _unit_rows_comp(_solve_reg(ax, bx).reshape(3, nnx), fx_c)

            ay = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, x_loc, z_loc, x_loc, z_loc)
            if pen_bcs:
                _add_penalty_Y(ay, nny, pen_bcs, x_loc, z_loc, x_loc, z_loc)
            by = np.zeros(3 * nny, dtype=np.float64)
            for j in range(m_cur):
                qj = q_mat[j]
                if float(np.max(np.abs(qj))) <= 1e-30:
                    continue
                yj_q = (Ys[j] * qj[:, None]).ravel()
                bm = _assemble_mass_block_Y(Mx_m, My_m, Mz_m, x_loc, z_loc, Xs[j], Zs[j])
                bk = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, x_loc, z_loc, Xs[j], Zs[j])
                if pen_bcs:
                    _add_penalty_Y(bk, nny, pen_bcs, x_loc, z_loc, Xs[j], Zs[j])
                by += (lam_target * (bm @ yj_q)) - (bk @ yj_q)
            _apply_1d_dirichlet_comp(ay, by, nny, fy_c)
            y_loc = _unit_rows_comp(_solve_reg(ay, by).reshape(3, nny), fy_c)

            az = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, x_loc, y_loc, x_loc, y_loc)
            if pen_bcs:
                _add_penalty_Z(az, nnz, pen_bcs, x_loc, y_loc, x_loc, y_loc)
            bz = np.zeros(3 * nnz, dtype=np.float64)
            for j in range(m_cur):
                qj = q_mat[j]
                if float(np.max(np.abs(qj))) <= 1e-30:
                    continue
                zj_q = (Zs[j] * qj[:, None]).ravel()
                bm = _assemble_mass_block_Z(Mx_m, My_m, Mz_m, x_loc, y_loc, Xs[j], Ys[j])
                bk = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, x_loc, y_loc, Xs[j], Ys[j])
                if pen_bcs:
                    _add_penalty_Z(bk, nnz, pen_bcs, x_loc, y_loc, Xs[j], Ys[j])
                bz += (lam_target * (bm @ zj_q)) - (bk @ zj_q)
            _apply_1d_dirichlet_comp(az, bz, nnz, fz_c)
            z_loc = _unit_rows_comp(_solve_reg(az, bz).reshape(3, nnz), fz_c)
        return x_loc, y_loc, z_loc

    m_target = max(int(n_basis_modes), int(n_modes))
    for m in range(m_target):
        if m < len(seed_profiles):
            xs_s, ys_s, zs_s = seed_profiles[m]
            xs_s = _unit_rows_comp(xs_s, fx_c)
            ys_s = _unit_rows_comp(ys_s, fy_c)
            zs_s = _unit_rows_comp(zs_s, fz_c)

            Y = _unit_rows_comp(ys_s.copy(), fy_c)
            Z = _unit_rows_comp(zs_s.copy(), fz_c)
            X = np.zeros((3, nnx), dtype=np.float64)

            for _ in range(max(1, int(n_als))):
                Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, Y, Z, Y, Z)
                if pen_bcs:
                    _add_penalty_X(Ax, nnx, pen_bcs, Y, Z, Y, Z)
                bx = _assemble_mass_block_X(Mx_m, My_m, Mz_m, Y, Z, ys_s, zs_s) @ xs_s.ravel()
                _apply_1d_dirichlet_comp(Ax, bx, nnx, fx_c)
                X = _unit_rows_comp(_solve_reg(Ax, bx).reshape(3, nnx), fx_c)

                Ay = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Z, X, Z)
                if pen_bcs:
                    _add_penalty_Y(Ay, nny, pen_bcs, X, Z, X, Z)
                by = _assemble_mass_block_Y(Mx_m, My_m, Mz_m, X, Z, xs_s, zs_s) @ ys_s.ravel()
                _apply_1d_dirichlet_comp(Ay, by, nny, fy_c)
                Y = _unit_rows_comp(_solve_reg(Ay, by).reshape(3, nny), fy_c)

                Az = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Y, X, Y)
                if pen_bcs:
                    _add_penalty_Z(Az, nnz, pen_bcs, X, Y, X, Y)
                bz = _assemble_mass_block_Z(Mx_m, My_m, Mz_m, X, Y, xs_s, ys_s) @ zs_s.ravel()
                _apply_1d_dirichlet_comp(Az, bz, nnz, fz_c)
                Z = _unit_rows_comp(_solve_reg(Az, bz).reshape(3, nnz), fz_c)
        else:
            # Separated PGD-LOBPCG residual enrichment targeting lowest n_modes
            om_sq_cur, vecs_cur = _solve_rr(Xs, Ys, Zs)
            t_idx = (m - len(seed_profiles)) % min(int(n_modes), om_sq_cur.size)
            X, Y, Z = _enrich_from_rr_residual(vecs_cur[:, t_idx], float(om_sq_cur[t_idx]))

        Xs.append(X)
        Ys.append(Y)
        Zs.append(Z)

    m_tot = len(Xs)
    omega_sq, evecs_all = _solve_rr(Xs, Ys, Zs)
    k_ret = min(int(n_modes), omega_sq.size)
    freqs_hz = np.sqrt(omega_sq[:k_ret]) / (2.0 * np.pi)
    evecs_red = evecs_all[:, :k_ret]

    return SeparatedModalResult(
        freqs_hz=freqs_hz,
        X_modes=np.stack(Xs, axis=0),
        Y_modes=np.stack(Ys, axis=0),
        Z_modes=np.stack(Zs, axis=0),
        eigenvectors_red=evecs_red,
        n_basis_modes=m_tot,
        cp_rel_err_k=float(op_k.cp_rel_err),
        cp_rel_err_m=float(op_m.cp_rel_err),
        elapsed_s=float(time.perf_counter() - t0),
    )
