"""Data-Free 4D Separated Space-Time PGD & Time-Slab PGD Elastodynamics Solver (Phase 5C, F-16).

Extends 1D-separated C-HiDeNN-TD (`CHiDeNNTDSolver3D`) and non-uniform node morphing
(`MorphedGrid1D`) into the time axis `t` with zero 3D global stiffness/mass assembly:

    u_d(x, y, z, t) = sum_{m=1}^{M} X_{m,d}(x) * Y_{m,d}(y) * Z_{m,d}(z) * T_{m,d}(t)

All computations execute strictly in FP64 using the internal `mm - N - s - MPa - tonne`
unit system under Rayleigh damping `C = alpha_M * M + beta_K * K`.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wht_hto.solvers.chidenn_td_solver import (
    CHiDeNNTDSolver3D,
    SeparatedOperator3D,
    SeparatedPenaltyBC,
    _add_penalty_X,
    _add_penalty_Y,
    _add_penalty_Z,
    _apply_1d_dirichlet_comp,
    _assemble_block_X,
    _assemble_block_Y,
    _assemble_block_Z,
    build_separated_bcs_from_fixed_dofs,
    decompose_load_vector_3d,
    elastic_bilinear_3x3,
)
from wht_hto.solvers.node_morphing_td import (
    MorphedGrid1D,
    assemble_1d_nonuniform_matrices,
    build_morphed_operator_from_field,
)
from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d, nonneg_cp_hals_3d


@dataclass
class SeparatedMassOperator3D:
    """1D-separated 3D consistent mass operator built from Non-Negative CP density factors."""

    R: int
    Mx: list[np.ndarray]
    My: list[np.ndarray]
    Mz: list[np.ndarray]
    cp_rel_err: float
    effective_rank: int = 0
    rank_history: list[tuple[int, float]] | None = None


@dataclass(frozen=True)
class SpaceTimePGDConfig:
    """Configuration for 4D separated Space-Time PGD / Time-Slab PGD dynamic solves."""

    max_modes_per_slab: int = 12
    min_modes_per_slab: int = 2
    max_carry_modes: int = 10
    n_als: int = 4
    pgd_tol: float = 1e-4
    n_slabs: int = 1
    alpha_m: float = 0.0
    beta_k: float = 0.0
    newmark_gamma: float = 0.5
    newmark_beta: float = 0.25
    cp_rank: int = 12
    cp_max_rank: int = 24
    cp_adaptive_tol: float = 0.05
    penalty_scale: float = 1e3
    seed: int = 7
    shift_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.max_modes_per_slab < 1:
            raise ValueError(f"max_modes_per_slab must be >= 1, got {self.max_modes_per_slab}.")
        if self.min_modes_per_slab < 1:
            raise ValueError(f"min_modes_per_slab must be >= 1, got {self.min_modes_per_slab}.")
        if self.max_carry_modes < 0:
            raise ValueError(f"max_carry_modes must be >= 0, got {self.max_carry_modes}.")
        if self.n_slabs < 1:
            raise ValueError(f"n_slabs must be >= 1, got {self.n_slabs}.")
        if self.n_als < 1:
            raise ValueError(f"n_als must be >= 1, got {self.n_als}.")
        if self.alpha_m < 0.0 or self.beta_k < 0.0:
            raise ValueError("Rayleigh damping coefficients alpha_m and beta_k must be >= 0.")
        if self.newmark_gamma < 0.5:
            raise ValueError(f"newmark_gamma must be >= 0.5 for stability, got {self.newmark_gamma}.")
        beta_min_stab = 0.25 * (self.newmark_gamma + 0.5) ** 2
        if self.newmark_beta < beta_min_stab - 1e-12:
            raise ValueError(
                f"newmark_beta must be >= 0.25*(gamma+0.5)^2={beta_min_stab:.6f} for unconditional stability, "
                f"got {self.newmark_beta}."
            )
        if self.shift_scale < 0.0:
            raise ValueError(f"shift_scale must be >= 0.0, got {self.shift_scale}.")


@dataclass
class SpaceTimeSlabResult:
    """Separated 4D solution representation over one contiguous time slab ``[step_start, step_end]``."""

    slab_index: int
    step_start: int
    step_end: int
    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    T_modes: np.ndarray
    Td_modes: np.ndarray
    Tdd_modes: np.ndarray
    K_red: np.ndarray
    M_red: np.ndarray
    energy_history: list[float]
    n_modes: int
    boundary_u_jump: float
    boundary_v_jump: float


@dataclass
class SpaceTimePGDSolution:
    """Multi-slab separated Space-Time PGD solution with zero full 4D materialization."""

    times: np.ndarray
    slabs: list[SpaceTimeSlabResult]
    nnx: int
    nny: int
    nnz: int
    cp_rel_err_k: float
    cp_rel_err_m: float
    compressed_bytes: int
    full_dense_bytes: int
    compression_ratio: float
    elapsed_s: float

    def _find_slab(self, step_idx: int) -> tuple[SpaceTimeSlabResult, int]:
        n_t = len(self.times)
        idx = int(step_idx)
        if idx < 0:
            idx += n_t
        if idx < 0 or idx >= n_t:
            raise IndexError(f"step_idx {step_idx} out of bounds for {n_t} time steps.")
        for slab in self.slabs:
            if slab.step_start <= idx <= slab.step_end:
                return slab, idx - slab.step_start
        raise RuntimeError(f"No slab covers time step {idx}.")

    def reconstruct_u_at_step(self, step_idx: int) -> np.ndarray:
        """Reconstruct 3D nodal displacement `(nnx, nny, nnz, 3)` (mm) at one time step."""
        slab, loc = self._find_slab(step_idx)
        t_vec = slab.T_modes[:, :, loc]
        return np.einsum(
            "ma,mai,maj,mak->ijka",
            t_vec,
            slab.X_modes,
            slab.Y_modes,
            slab.Z_modes,
            optimize=True,
        )

    def reconstruct_v_at_step(self, step_idx: int) -> np.ndarray:
        """Reconstruct 3D nodal velocity `(nnx, nny, nnz, 3)` (mm/s) at one time step."""
        slab, loc = self._find_slab(step_idx)
        td_vec = slab.Td_modes[:, :, loc]
        return np.einsum(
            "ma,mai,maj,mak->ijka",
            td_vec,
            slab.X_modes,
            slab.Y_modes,
            slab.Z_modes,
            optimize=True,
        )

    def evaluate_node_history(self, ix: int, iy: int, iz: int) -> np.ndarray:
        """Evaluate displacement history `(N_t, 3)` (mm) at a single grid node in `O(M * N_t)`."""
        out = np.empty((len(self.times), 3), dtype=np.float64)
        for slab in self.slabs:
            spatial = slab.X_modes[:, :, ix] * slab.Y_modes[:, :, iy] * slab.Z_modes[:, :, iz]
            vals = np.einsum("ma,man->na", spatial, slab.T_modes, optimize=True)
            out[slab.step_start : slab.step_end + 1, :] = vals
        return out

    def strain_energy_history(self) -> np.ndarray:
        """Evaluate exact strain energy `0.5 * u(t)^T K u(t)` (N*mm) over all time steps."""
        out = np.empty(len(self.times), dtype=np.float64)
        for slab in self.slabs:
            q_mat = slab.T_modes.reshape(3 * slab.n_modes, -1)
            kq = slab.K_red @ q_mat
            e_slab = 0.5 * np.sum(q_mat * kq, axis=0)
            out[slab.step_start : slab.step_end + 1] = np.maximum(e_slab, 0.0)
        return out

    def kinetic_energy_history(self) -> np.ndarray:
        """Evaluate exact kinetic energy `0.5 * v(t)^T M v(t)` (N*mm) over all time steps."""
        out = np.empty(len(self.times), dtype=np.float64)
        for slab in self.slabs:
            v_mat = slab.Td_modes.reshape(3 * slab.n_modes, -1)
            mv = slab.M_red @ v_mat
            e_slab = 0.5 * np.sum(v_mat * mv, axis=0)
            out[slab.step_start : slab.step_end + 1] = np.maximum(e_slab, 0.0)
        return out

    def time_integrated_strain_energy(self) -> float:
        """Return trapezoidal time integral of strain energy `int_0^T 0.5 u^T K u dt`."""
        return float(np.trapezoid(self.strain_energy_history(), self.times))


def _assemble_mass_1d_geometry(
    geometry: CHiDeNNTDSolver3D | MorphedGrid1D,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(geometry, CHiDeNNTDSolver3D):
        mx = geometry._assemble_1d(geometry.bx, wx)[0]
        my = geometry._assemble_1d(geometry.by, wy)[0]
        mz = geometry._assemble_1d(geometry.bz, wz)[0]
        return mx, my, mz
    if isinstance(geometry, MorphedGrid1D):
        mx = assemble_1d_nonuniform_matrices(geometry.xs, wx)[0]
        my = assemble_1d_nonuniform_matrices(geometry.ys, wy)[0]
        mz = assemble_1d_nonuniform_matrices(geometry.zs, wz)[0]
        return mx, my, mz
    raise TypeError(f"Unsupported geometry type for mass assembly: {type(geometry).__name__}.")


def build_separated_mass_operator(
    geometry: CHiDeNNTDSolver3D | MorphedGrid1D,
    rho_m_3d: np.ndarray,
    *,
    rank_rho: int = 12,
    n_als_cp: int = 20,
    adaptive_tol: float | None = 0.05,
    max_rank: int = 24,
    rank_step: int = 4,
) -> SeparatedMassOperator3D:
    """Build SPD 1D-separated consistent mass operator from a 3D density field (`tonne/mm^3`).

    Args:
        geometry: Either ``CHiDeNNTDSolver3D`` or non-uniform ``MorphedGrid1D``.
        rho_m_3d: Element mass density field `(nx, ny, nz)` in `tonne/mm^3`.
        rank_rho: Initial CP rank for non-uniform fields.
        n_als_cp: HALS iterations per CP stage.
        adaptive_tol: Relative error tolerance for adaptive rank growth (``None`` uses fixed rank).
        max_rank: Upper bound on CP rank.
        rank_step: Rank increment during adaptive growth.

    Returns:
        ``SeparatedMassOperator3D`` containing 1D factor mass matrices `(Mx, My, Mz)`.
    """
    if isinstance(geometry, CHiDeNNTDSolver3D):
        nx, ny, nz = geometry.nx, geometry.ny, geometry.nz
    elif isinstance(geometry, MorphedGrid1D):
        nx, ny, nz = geometry.shape_elems
    else:
        raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}.")

    arr = np.asarray(rho_m_3d, dtype=np.float64).reshape(nx, ny, nz)
    rho_min = float(np.min(arr))
    rho_max = float(np.max(arr))
    if rho_min < 0.0:
        raise ValueError(f"Mass density must be non-negative, got min={rho_min:.3e}.")

    # Exact single rank-0 term for uniform mass density
    if rho_max - rho_min <= 1e-15 * max(rho_max, 1.0):
        mx, my, mz = _assemble_mass_1d_geometry(
            geometry,
            np.full(nx, rho_max, dtype=np.float64),
            np.ones(ny, dtype=np.float64),
            np.ones(nz, dtype=np.float64),
        )
        return SeparatedMassOperator3D(
            R=1,
            Mx=[mx],
            My=[my],
            Mz=[mz],
            cp_rel_err=0.0,
            effective_rank=1,
            rank_history=[(1, 0.0)],
        )

    # Normalize by rho_max before CP decomposition so tonne/mm^3 (~1e-9) scales cleanly
    arr_scaled = arr / rho_max
    if adaptive_tol is not None:
        f0_s, fx, fy, fz, rel_err, rank_history = adaptive_nonneg_cp_hals_3d(
            arr_scaled,
            init_rank=rank_rho,
            max_rank=max_rank,
            rank_step=rank_step,
            target_rel_err=adaptive_tol,
            n_iter=n_als_cp,
        )
    else:
        f0_s, fx, fy, fz, rel_err = nonneg_cp_hals_3d(arr_scaled, rank=rank_rho, n_iter=n_als_cp)
        rank_history = [(int(fx.shape[1]), float(rel_err))]

    f0 = f0_s * rho_max
    fx = fx * rho_max

    mx_l: list[np.ndarray] = []
    my_l: list[np.ndarray] = []
    mz_l: list[np.ndarray] = []

    if f0 > 0.0:
        mx, my, mz = _assemble_mass_1d_geometry(
            geometry,
            np.full(nx, f0, dtype=np.float64),
            np.ones(ny, dtype=np.float64),
            np.ones(nz, dtype=np.float64),
        )
        mx_l.append(mx)
        my_l.append(my)
        mz_l.append(mz)

    r_cp = int(fx.shape[1])
    for r in range(r_cp):
        if float(np.max(fx[:, r]) * np.max(fy[:, r]) * np.max(fz[:, r])) < 1e-30:
            continue
        mx, my, mz = _assemble_mass_1d_geometry(geometry, fx[:, r], fy[:, r], fz[:, r])
        mx_l.append(mx)
        my_l.append(my)
        mz_l.append(mz)

    if not mx_l:
        mx, my, mz = _assemble_mass_1d_geometry(
            geometry,
            np.zeros(nx, dtype=np.float64),
            np.ones(ny, dtype=np.float64),
            np.ones(nz, dtype=np.float64),
        )
        mx_l.append(mx)
        my_l.append(my)
        mz_l.append(mz)

    return SeparatedMassOperator3D(
        R=len(mx_l),
        Mx=mx_l,
        My=my_l,
        Mz=mz_l,
        cp_rel_err=float(rel_err),
        effective_rank=r_cp,
        rank_history=rank_history,
    )


def mass_bilinear_3x3(
    Mx_s: np.ndarray,
    My_s: np.ndarray,
    Mz_s: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
) -> np.ndarray:
    """Evaluate exact `(3, 3)` diagonal component-separated mass block ``M_blk[a, a] = m(u1_a, u2_a)`` (BLAS)."""
    B = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        mx = np.sum((Mx_s @ X2[a]) * X1[a][None, :], axis=1)
        my = np.sum((My_s @ Y2[a]) * Y1[a][None, :], axis=1)
        mz = np.sum((Mz_s @ Z2[a]) * Z1[a][None, :], axis=1)
        B[a, a] = float(np.sum(mx * my * mz))
    return B


def _assemble_mass_block_X(
    Mx_s: np.ndarray,
    My_s: np.ndarray,
    Mz_s: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
) -> np.ndarray:
    nnx = Mx_s.shape[1]
    A = np.zeros((3 * nnx, 3 * nnx), dtype=np.float64)
    for a in range(3):
        wyz = np.sum((My_s @ Y2[a]) * Y1[a][None, :], axis=1) * np.sum((Mz_s @ Z2[a]) * Z1[a][None, :], axis=1)
        sl = slice(a * nnx, (a + 1) * nnx)
        A[sl, sl] = np.tensordot(wyz, Mx_s, axes=(0, 0))
    return A


def _assemble_mass_block_Y(
    Mx_s: np.ndarray,
    My_s: np.ndarray,
    Mz_s: np.ndarray,
    X1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Z2: np.ndarray,
) -> np.ndarray:
    nny = My_s.shape[1]
    A = np.zeros((3 * nny, 3 * nny), dtype=np.float64)
    for a in range(3):
        wxz = np.sum((Mx_s @ X2[a]) * X1[a][None, :], axis=1) * np.sum((Mz_s @ Z2[a]) * Z1[a][None, :], axis=1)
        sl = slice(a * nny, (a + 1) * nny)
        A[sl, sl] = np.tensordot(wxz, My_s, axes=(0, 0))
    return A


def _assemble_mass_block_Z(
    Mx_s: np.ndarray,
    My_s: np.ndarray,
    Mz_s: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
) -> np.ndarray:
    nnz = Mz_s.shape[1]
    A = np.zeros((3 * nnz, 3 * nnz), dtype=np.float64)
    for a in range(3):
        wxy = np.sum((Mx_s @ X2[a]) * X1[a][None, :], axis=1) * np.sum((My_s @ Y2[a]) * Y1[a][None, :], axis=1)
        sl = slice(a * nnz, (a + 1) * nnz)
        A[sl, sl] = np.tensordot(wxy, Mz_s, axes=(0, 0))
    return A


def decompose_spacetime_load(
    f_spatial: np.ndarray,
    g_time: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
    *,
    tol: float = 1e-12,
    max_spatial_rank: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose separated space-time load(s) into rank-1 `(Fx, Fy, Fz, G_t)` factors.

    Supports either a single spatial load `(n_dof,)` paired with `(N_t,)`, or multiple
    loads `(R_in, n_dof)` paired with `(R_in, N_t)` (e.g., 6 RBE load vectors times
    6 time histories).

    Returns:
        Tuple `(Fx, Fy, Fz, G_t)` with shapes `(R_f, 3, nnx)`, `(R_f, 3, nny)`,
        `(R_f, 3, nnz)`, and `(R_f, N_t)`.
    """
    fs = np.asarray(f_spatial, dtype=np.float64)
    gt = np.asarray(g_time, dtype=np.float64)
    n_dof = 3 * nnx * nny * nnz
    if fs.ndim == 1 and gt.ndim == 1:
        fs = fs[None, :]
        gt = gt[None, :]
    elif fs.ndim != 2 or gt.ndim != 2 or fs.shape[0] != gt.shape[0]:
        raise ValueError(
            f"Incompatible f_spatial {fs.shape} and g_time {gt.shape}; expected (n_dof,)/(N_t,) or (R, n_dof)/(R, N_t)."
        )
    if fs.shape[1] != n_dof:
        raise ValueError(f"Expected n_dof={n_dof}, got {fs.shape[1]}.")

    fx_all: list[np.ndarray] = []
    fy_all: list[np.ndarray] = []
    fz_all: list[np.ndarray] = []
    gt_all: list[np.ndarray] = []
    for k in range(fs.shape[0]):
        if float(np.linalg.norm(fs[k])) <= 1e-30 or float(np.linalg.norm(gt[k])) <= 1e-30:
            continue
        fx_k, fy_k, fz_k = decompose_load_vector_3d(
            fs[k], nnx, nny, nnz, tol=tol, max_rank=max_spatial_rank
        )
        for r in range(fx_k.shape[0]):
            fx_all.append(fx_k[r])
            fy_all.append(fy_k[r])
            fz_all.append(fz_k[r])
            gt_all.append(gt[k].copy())

    if not fx_all:
        return (
            np.zeros((1, 3, nnx), dtype=np.float64),
            np.zeros((1, 3, nny), dtype=np.float64),
            np.zeros((1, 3, nnz), dtype=np.float64),
            np.zeros((1, gt.shape[1]), dtype=np.float64),
        )
    return (
        np.stack(fx_all, axis=0),
        np.stack(fy_all, axis=0),
        np.stack(fz_all, axis=0),
        np.stack(gt_all, axis=0),
    )


def decompose_dense_spacetime_load(
    f_tx: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
    *,
    tol: float = 1e-10,
    max_time_rank: int = 8,
    max_spatial_rank: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose a dense load history `(N_t, n_dof)` via temporal SVD into `(Fx, Fy, Fz, G_t)`."""
    mat = np.asarray(f_tx, dtype=np.float64)
    n_dof = 3 * nnx * nny * nnz
    if mat.ndim != 2 or mat.shape[1] != n_dof:
        raise ValueError(f"Expected dense load shape (N_t, {n_dof}), got {mat.shape}.")
    if float(np.linalg.norm(mat)) <= 1e-30:
        return (
            np.zeros((1, 3, nnx), dtype=np.float64),
            np.zeros((1, 3, nny), dtype=np.float64),
            np.zeros((1, 3, nnz), dtype=np.float64),
            np.zeros((1, mat.shape[0]), dtype=np.float64),
        )
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    s_ref = max(float(s[0]), 1e-30)
    keep = min(int(np.sum(s > tol * s_ref)), max(1, int(max_time_rank)))
    g_time = (u[:, :keep] * s[:keep]).T
    f_spatial = vt[:keep, :]
    return decompose_spacetime_load(
        f_spatial, g_time, nnx, nny, nnz, tol=tol, max_spatial_rank=max_spatial_rank
    )


def _trapezoid_weights(t: np.ndarray) -> np.ndarray:
    n = len(t)
    w = np.zeros(n, dtype=np.float64)
    if n < 2:
        return w
    dt = np.diff(t)
    w[:-1] += 0.5 * dt
    w[1:] += 0.5 * dt
    return w


def _newmark_decoupled_integrate(
    omega_sq: np.ndarray,
    alpha_m: float,
    beta_k: float,
    p_t: np.ndarray,
    eta0: np.ndarray,
    etad0: np.ndarray,
    dt: float,
    gamma: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized FP64 Newmark-beta integration across `r` decoupled modal oscillators."""
    n_s, r = p_t.shape
    eta = np.empty((n_s, r), dtype=np.float64)
    etad = np.empty((n_s, r), dtype=np.float64)
    etadd = np.empty((n_s, r), dtype=np.float64)

    c_mod = alpha_m + beta_k * omega_sq
    eta[0] = eta0
    etad[0] = etad0
    etadd[0] = p_t[0] - c_mod * etad0 - omega_sq * eta0

    if n_s < 2:
        return eta, etad, etadd

    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)
    a6 = dt * (1.0 - gamma)
    a7 = gamma * dt

    inv_k_eff = 1.0 / (omega_sq + a1 * c_mod + a0)
    c_a1_eta = a0 + a1 * c_mod
    c_a2_etad = a2 + a4 * c_mod
    c_a3_etadd = a3 + a5 * c_mod

    for n in range(n_s - 1):
        u_n = eta[n]
        v_n = etad[n]
        acc_n = etadd[n]
        rhs = p_t[n + 1] + c_a1_eta * u_n + c_a2_etad * v_n + c_a3_etadd * acc_n
        u_np1 = rhs * inv_k_eff
        acc_np1 = a0 * (u_np1 - u_n) - a2 * v_n - a3 * acc_n
        v_np1 = v_n + a6 * acc_n + a7 * acc_np1
        eta[n + 1] = u_np1
        etad[n + 1] = v_np1
        etadd[n + 1] = acc_np1

    return eta, etad, etadd


def _integrate_reduced_newmark(
    K_red: np.ndarray,
    M_red: np.ndarray,
    alpha_m: float,
    beta_k: float,
    F_red: np.ndarray,
    q0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    gamma: float,
    beta: float,
    *,
    m_rcond: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve coupled reduced second-order system `M_red q'' + C_red q' + K_red q = F_red(t)`.

    Regularizes near-dependent spatial modes via ``M_red`` eigendecomposition filtering
    with relative threshold ``m_rcond``.
    """
    n_s, d = F_red.shape
    m_sym = 0.5 * (M_red + M_red.T)
    k_sym = 0.5 * (K_red + K_red.T)

    evals_m, evecs_m = np.linalg.eigh(m_sym)
    m_max = float(np.max(evals_m))
    if m_max <= 1e-30:
        z = np.zeros((d // 3, 3, n_s), dtype=np.float64)
        return z, z.copy(), z.copy()
    keep = evals_m > (m_rcond * m_max)
    if not np.any(keep):
        z = np.zeros((d // 3, 3, n_s), dtype=np.float64)
        return z, z.copy(), z.copy()

    W = evecs_m[:, keep] / np.sqrt(evals_m[keep])[None, :]
    H = W.T @ k_sym @ W
    H = 0.5 * (H + H.T)
    omega_sq, Q_h = np.linalg.eigh(H)
    omega_sq = np.maximum(omega_sq, 0.0)
    P = W @ Q_h

    eta0 = P.T @ (m_sym @ q0)
    etad0 = P.T @ (m_sym @ v0)
    p_t = F_red @ P

    eta, etad, etadd = _newmark_decoupled_integrate(
        omega_sq, alpha_m, beta_k, p_t, eta0, etad0, dt, gamma, beta
    )
    m_cnt = d // 3
    Q = (eta @ P.T).T.reshape(m_cnt, 3, n_s)
    V = (etad @ P.T).T.reshape(m_cnt, 3, n_s)
    A = (etadd @ P.T).T.reshape(m_cnt, 3, n_s)
    return Q, V, A


def _unit_rows_comp(
    mat: np.ndarray,
    fix_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> np.ndarray:
    out = mat.copy()
    for a in range(3):
        for ni in fix_comp[a]:
            out[a, int(ni)] = 0.0
        nrm = float(np.linalg.norm(out[a]))
        if nrm > 1e-15:
            out[a] /= nrm
        else:
            out[a, :] = 1.0
            for ni in fix_comp[a]:
                out[a, int(ni)] = 0.0
            nrm2 = float(np.linalg.norm(out[a]))
            if nrm2 > 1e-15:
                out[a] /= nrm2
    return out


def _solve_reg(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    diag_mean = max(float(np.mean(np.abs(np.diag(A)))), 1e-12)
    return np.linalg.solve(A + (1e-13 * diag_mean) * np.eye(A.shape[0], dtype=np.float64), b)


def _scalar_newmark_1dof(
    k_val: float,
    m_val: float,
    alpha_m: float,
    beta_k: float,
    r_t: np.ndarray,
    dt: float,
    gamma: float,
    beta: float,
) -> np.ndarray:
    if m_val <= 1e-30:
        return r_t / max(k_val, 1e-30)
    omega_sq = np.array([max(k_val / m_val, 0.0)], dtype=np.float64)
    p_t = (r_t / m_val)[:, None]
    z = np.zeros(1, dtype=np.float64)
    eta, _, _ = _newmark_decoupled_integrate(omega_sq, alpha_m, beta_k, p_t, z, z, dt, gamma, beta)
    return eta[:, 0]


def _estimate_probe_omega_sq(w: np.ndarray, dt: float) -> float:
    if len(w) < 3:
        return 0.0
    dw = np.gradient(w, dt)
    denom = float(w @ w)
    if denom <= 1e-30:
        return 0.0
    return max(float(dw @ dw) / denom, 0.0)


def solve_spacetime_pgd_slab(
    op_k: SeparatedOperator3D,
    op_m: SeparatedMassOperator3D,
    Fx_l: np.ndarray,
    Fy_l: np.ndarray,
    Fz_l: np.ndarray,
    G_slab: np.ndarray,
    times_slab: np.ndarray,
    cfg: SpaceTimePGDConfig,
    *,
    slab_index: int = 0,
    step_start: int = 0,
    step_end: int = 0,
    fixed_x_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    fixed_y_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    fixed_z_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    penalty_bcs: Sequence[SeparatedPenaltyBC] = (),
    prev_slab: SpaceTimeSlabResult | None = None,
) -> SpaceTimeSlabResult:
    """Solve one contiguous time slab via 4D separated Space-Time PGD-ALS + coupled Newmark."""
    c11_v = float(op_k.c11)
    lam_v = float(op_k.lam)
    mu_v = float(op_k.mu)
    Mx_k = np.stack(op_k.Mx, axis=0)
    Dx_k = np.stack(op_k.Dx, axis=0)
    Sx_k = np.stack(op_k.Sx, axis=0)
    My_k = np.stack(op_k.My, axis=0)
    Dy_k = np.stack(op_k.Dy, axis=0)
    Sy_k = np.stack(op_k.Sy, axis=0)
    Mz_k = np.stack(op_k.Mz, axis=0)
    Dz_k = np.stack(op_k.Dz, axis=0)
    Sz_k = np.stack(op_k.Sz, axis=0)

    Mx_m = np.stack(op_m.Mx, axis=0)
    My_m = np.stack(op_m.My, axis=0)
    Mz_m = np.stack(op_m.Mz, axis=0)

    nnx, nny, nnz = Mx_k.shape[1], My_k.shape[1], Mz_k.shape[1]
    n_s = len(times_slab)
    dt = float(times_slab[1] - times_slab[0])
    wt = _trapezoid_weights(times_slab)
    r_f = Fx_l.shape[0]

    # Spatial load magnitude weights used to pick dominant temporal SVD probes
    load_spatial_norms = np.array(
        [
            float(np.linalg.norm(Fx_l[q]) * np.linalg.norm(Fy_l[q]) * np.linalg.norm(Fz_l[q]))
            for q in range(r_f)
        ],
        dtype=np.float64,
    )
    g_weighted = G_slab * load_spatial_norms[:, None]
    if float(np.linalg.norm(g_weighted)) > 1e-30:
        _, s_g, vt_g = np.linalg.svd(g_weighted, full_matrices=False)
        n_g_svd = max(1, int(np.sum(s_g > 1e-10 * max(float(s_g[0]), 1e-30))))
        g_svd_vecs = vt_g[:n_g_svd]
    else:
        g_svd_vecs = np.zeros((1, n_s), dtype=np.float64)
        g_svd_vecs[0, :] = 1.0 / max(np.sqrt(float(n_s)), 1.0)

    Xs: list[np.ndarray] = []
    Ys: list[np.ndarray] = []
    Zs: list[np.ndarray] = []

    max_m = max(1, int(cfg.max_modes_per_slab))
    K_cache = np.zeros((3 * max_m, 3 * max_m), dtype=np.float64)
    M_cache = np.zeros((3 * max_m, 3 * max_m), dtype=np.float64)
    F_cache = np.zeros((n_s, 3 * max_m), dtype=np.float64)

    def _mode_load_projections(Xm: np.ndarray, Ym: np.ndarray, Zm: np.ndarray) -> np.ndarray:
        out = np.zeros((n_s, 3), dtype=np.float64)
        for q in range(r_f):
            gq = G_slab[q]
            for a in range(3):
                sc = (
                    float(Xm[a] @ Fx_l[q, a])
                    * float(Ym[a] @ Fy_l[q, a])
                    * float(Zm[a] @ Fz_l[q, a])
                )
                if sc != 0.0:
                    out[:, a] += sc * gq
        return out

    def _fill_mode_cache(i_mode: int) -> None:
        s_i = slice(3 * i_mode, 3 * i_mode + 3)
        Xi, Yi, Zi = Xs[i_mode], Ys[i_mode], Zs[i_mode]
        for j in range(len(Xs)):
            s_j = slice(3 * j, 3 * j + 3)
            k_blk = elastic_bilinear_3x3(
                c11_v, lam_v, mu_v,
                Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k,
                Xi, Yi, Zi, Xs[j], Ys[j], Zs[j],
                penalty_bcs=penalty_bcs,
            )
            m_blk = mass_bilinear_3x3(Mx_m, My_m, Mz_m, Xi, Yi, Zi, Xs[j], Ys[j], Zs[j])
            K_cache[s_i, s_j] = k_blk
            K_cache[s_j, s_i] = k_blk.T
            M_cache[s_i, s_j] = m_blk
            M_cache[s_j, s_i] = m_blk.T
        F_cache[:, s_i] = _mode_load_projections(Xi, Yi, Zi)

    # Carry-over spatial basis and exact/projected initial conditions from previous slab
    k_carry = 0
    q0_carry = np.zeros(0, dtype=np.float64)
    v0_carry = np.zeros(0, dtype=np.float64)
    boundary_u_jump = 0.0
    boundary_v_jump = 0.0
    T_cur = np.zeros((0, 3, n_s), dtype=np.float64)
    Td_cur = np.zeros((0, 3, n_s), dtype=np.float64)
    Tdd_cur = np.zeros((0, 3, n_s), dtype=np.float64)
    energy_history: list[float] = []

    if prev_slab is not None and prev_slab.n_modes > 0:
        n_prev = prev_slab.n_modes
        q_end_prev = prev_slab.T_modes[:, :, -1].ravel()
        v_end_prev = prev_slab.Td_modes[:, :, -1].ravel()
        if cfg.max_carry_modes >= n_prev:
            keep_ids = list(range(n_prev))
        elif cfg.max_carry_modes == 0:
            keep_ids = []
        else:
            scores = np.zeros(n_prev, dtype=np.float64)
            q_all = prev_slab.T_modes.reshape(3 * n_prev, -1)
            for i in range(n_prev):
                si = slice(3 * i, 3 * i + 3)
                qi = prev_slab.T_modes[i, :, -1]
                vi = prev_slab.Td_modes[i, :, -1]
                e_end = 0.5 * float(qi @ (prev_slab.K_red[si, si] @ qi) + vi @ (prev_slab.M_red[si, si] @ vi))
                e_avg = 0.5 * float(np.mean(np.sum(q_all[si] * (prev_slab.K_red[si, si] @ q_all[si]), axis=0)))
                scores[i] = e_end + e_avg
            keep_ids = [int(i) for i in np.argsort(-scores)[: cfg.max_carry_modes]]

        if keep_ids:
            max_m = max(max_m, len(keep_ids))
            if max_m * 3 > K_cache.shape[0]:
                K_cache = np.zeros((3 * max_m, 3 * max_m), dtype=np.float64)
                M_cache = np.zeros((3 * max_m, 3 * max_m), dtype=np.float64)
                F_cache = np.zeros((n_s, 3 * max_m), dtype=np.float64)
            for idx_k in keep_ids:
                Xs.append(prev_slab.X_modes[idx_k].copy())
                Ys.append(prev_slab.Y_modes[idx_k].copy())
                Zs.append(prev_slab.Z_modes[idx_k].copy())
            k_carry = len(Xs)
            for i in range(k_carry):
                _fill_mode_cache(i)

            if k_carry == n_prev:
                q0_carry = q_end_prev.copy()
                v0_carry = v_end_prev.copy()
                boundary_u_jump = 0.0
                boundary_v_jump = 0.0
            else:
                keep_dofs = np.array([3 * i + a for i in keep_ids for a in range(3)], dtype=np.int64)
                M_kk = prev_slab.M_red[np.ix_(keep_dofs, keep_dofs)]
                M_kp = prev_slab.M_red[keep_dofs, :]
                rhs_u = M_kp @ q_end_prev
                rhs_v = M_kp @ v_end_prev
                q0_carry, *_ = np.linalg.lstsq(M_kk, rhs_u, rcond=1e-11)
                v0_carry, *_ = np.linalg.lstsq(M_kk, rhs_v, rcond=1e-11)
                du_full = -q_end_prev.copy()
                dv_full = -v_end_prev.copy()
                du_full[keep_dofs] += q0_carry
                dv_full[keep_dofs] += v0_carry
                boundary_u_jump = float(np.sqrt(max(float(du_full @ (prev_slab.M_red @ du_full)), 0.0)))
                boundary_v_jump = float(np.sqrt(max(float(dv_full @ (prev_slab.M_red @ dv_full)), 0.0)))

            dim_c = 3 * k_carry
            T_cur, Td_cur, Tdd_cur = _integrate_reduced_newmark(
                K_cache[:dim_c, :dim_c],
                M_cache[:dim_c, :dim_c],
                cfg.alpha_m,
                cfg.beta_k,
                F_cache[:, :dim_c],
                q0_carry,
                v0_carry,
                dt,
                cfg.newmark_gamma,
                cfg.newmark_beta,
            )
            q_mat = T_cur.reshape(dim_c, -1)
            e_slab = float(np.trapezoid(np.maximum(0.5 * np.sum(q_mat * (K_cache[:dim_c, :dim_c] @ q_mat), axis=0), 0.0), times_slab))
            energy_history.append(e_slab)
        else:
            boundary_u_jump = float(np.sqrt(max(float(q_end_prev @ (prev_slab.M_red @ q_end_prev)), 0.0)))
            boundary_v_jump = float(np.sqrt(max(float(v_end_prev @ (prev_slab.M_red @ v_end_prev)), 0.0)))

    rng = np.random.default_rng(cfg.seed + 37 * slab_index)
    prev_e = energy_history[-1] if energy_history else 0.0
    consec_conv = 0
    probe_load_cursor = 0

    def _build_rhs_x(Y: np.ndarray, Z: np.ndarray, c_load: np.ndarray, c_K: np.ndarray, c_M: np.ndarray) -> np.ndarray:
        bx = np.zeros(3 * nnx, dtype=np.float64)
        for q in range(r_f):
            cw = float(c_load[q])
            if abs(cw) <= 1e-30:
                continue
            for a in range(3):
                bx[a * nnx : (a + 1) * nnx] += (
                    cw * float(Y[a] @ Fy_l[q, a]) * float(Z[a] @ Fz_l[q, a]) * Fx_l[q, a]
                )
        for j in range(len(Xs)):
            ck_j = c_K[j]
            cm_j = c_M[j]
            if float(np.max(np.abs(ck_j))) > 1e-30:
                xj_k = Xs[j] * ck_j[:, None]
                Bk = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, Y, Z, Ys[j], Zs[j])
                if penalty_bcs:
                    _add_penalty_X(Bk, nnx, penalty_bcs, Y, Z, Ys[j], Zs[j])
                bx -= Bk @ xj_k.ravel()
            if float(np.max(np.abs(cm_j))) > 1e-30:
                xj_m = Xs[j] * cm_j[:, None]
                Bm = _assemble_mass_block_X(Mx_m, My_m, Mz_m, Y, Z, Ys[j], Zs[j])
                bx -= Bm @ xj_m.ravel()
        return bx

    def _build_rhs_y(X: np.ndarray, Z: np.ndarray, c_load: np.ndarray, c_K: np.ndarray, c_M: np.ndarray) -> np.ndarray:
        by = np.zeros(3 * nny, dtype=np.float64)
        for q in range(r_f):
            cw = float(c_load[q])
            if abs(cw) <= 1e-30:
                continue
            for a in range(3):
                by[a * nny : (a + 1) * nny] += (
                    cw * float(X[a] @ Fx_l[q, a]) * float(Z[a] @ Fz_l[q, a]) * Fy_l[q, a]
                )
        for j in range(len(Xs)):
            ck_j = c_K[j]
            cm_j = c_M[j]
            if float(np.max(np.abs(ck_j))) > 1e-30:
                yj_k = Ys[j] * ck_j[:, None]
                Bk = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Z, Xs[j], Zs[j])
                if penalty_bcs:
                    _add_penalty_Y(Bk, nny, penalty_bcs, X, Z, Xs[j], Zs[j])
                by -= Bk @ yj_k.ravel()
            if float(np.max(np.abs(cm_j))) > 1e-30:
                yj_m = Ys[j] * cm_j[:, None]
                Bm = _assemble_mass_block_Y(Mx_m, My_m, Mz_m, X, Z, Xs[j], Zs[j])
                by -= Bm @ yj_m.ravel()
        return by

    def _build_rhs_z(X: np.ndarray, Y: np.ndarray, c_load: np.ndarray, c_K: np.ndarray, c_M: np.ndarray) -> np.ndarray:
        bz = np.zeros(3 * nnz, dtype=np.float64)
        for q in range(r_f):
            cw = float(c_load[q])
            if abs(cw) <= 1e-30:
                continue
            for a in range(3):
                bz[a * nnz : (a + 1) * nnz] += (
                    cw * float(X[a] @ Fx_l[q, a]) * float(Y[a] @ Fy_l[q, a]) * Fz_l[q, a]
                )
        for j in range(len(Xs)):
            ck_j = c_K[j]
            cm_j = c_M[j]
            if float(np.max(np.abs(ck_j))) > 1e-30:
                zj_k = Zs[j] * ck_j[:, None]
                Bk = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Y, Xs[j], Ys[j])
                if penalty_bcs:
                    _add_penalty_Z(Bk, nnz, penalty_bcs, X, Y, Xs[j], Ys[j])
                bz -= Bk @ zj_k.ravel()
            if float(np.max(np.abs(cm_j))) > 1e-30:
                zj_m = Zs[j] * cm_j[:, None]
                Bm = _assemble_mass_block_Z(Mx_m, My_m, Mz_m, X, Y, Xs[j], Ys[j])
                bz -= Bm @ zj_m.ravel()
        return bz

    # Enrich mode by mode up to max_modes_per_slab
    for m in range(k_carry, max_m):
        # Select strictly normalized temporal probe w_m(t) and non-negative SPD mass shift sigma_m
        use_static_probe = False
        if m == 0:
            w_m = g_svd_vecs[0].copy()
            probe_load_cursor = 1
            use_static_probe = True
        elif (m - k_carry) % 2 == 1 and len(Xs) > 0:
            # Inertial acceleration probe -> Krylov inverse-iteration K^{-1} M enrichment
            m_prev = len(Xs)
            acc_energy = np.sum(Tdd_cur * Tdd_cur, axis=2)  # (m_prev, 3)
            # Favor most recently added mode with strong acceleration response
            recency = np.linspace(0.5, 1.5, m_prev)[:, None]
            flat_id = int(np.argmax(acc_energy * recency))
            mi, ai = divmod(flat_id, 3)
            w_m = Tdd_cur[mi, ai].copy()
            if float(np.linalg.norm(w_m)) <= 1e-30:
                w_m = T_cur[mi, ai].copy()
        else:
            if probe_load_cursor < g_svd_vecs.shape[0]:
                w_m = g_svd_vecs[probe_load_cursor].copy()
                probe_load_cursor += 1
                use_static_probe = True
            elif len(Xs) > 0:
                m_prev = len(Xs)
                disp_energy = np.sum(T_cur * T_cur, axis=2)
                flat_id = int(np.argmax(disp_energy))
                mi, ai = divmod(flat_id, 3)
                w_m = T_cur[mi, ai].copy()
                use_static_probe = False
            else:
                w_m = g_svd_vecs[0].copy()
                use_static_probe = True

        w_norm = float(np.linalg.norm(w_m))
        if w_norm <= 1e-30:
            w_m = np.ones(n_s, dtype=np.float64) / np.sqrt(float(n_s))
        else:
            w_m /= w_norm

        sigma_m = 0.0 if use_static_probe else cfg.shift_scale * _estimate_probe_omega_sq(w_m, dt)

        # Initialize Y and Z spatial seeds
        if m == 0:
            Y = np.ones((3, nny), dtype=np.float64)
            Y[1] = np.linspace(-1.0, 1.0, nny)
            Z = np.ones((3, nnz), dtype=np.float64)
            Z[0] = np.linspace(-1.0, 1.0, nnz)
        else:
            Y = rng.standard_normal((3, nny))
            Z = rng.standard_normal((3, nnz))
        Y = _unit_rows_comp(Y, fixed_y_comp)
        Z = _unit_rows_comp(Z, fixed_z_comp)
        X = np.zeros((3, nnx), dtype=np.float64)

        n_prev_m = len(Xs)
        for als_it in range(cfg.n_als):
            ww = wt * w_m
            c_load = G_slab @ ww
            c_K = np.zeros((n_prev_m, 3), dtype=np.float64)
            c_M = np.zeros((n_prev_m, 3), dtype=np.float64)
            for j in range(n_prev_m):
                c_K[j] = (T_cur[j] + cfg.beta_k * Td_cur[j]) @ ww
                c_M[j] = (Tdd_cur[j] + cfg.alpha_m * Td_cur[j]) @ ww

            # X-update on strictly SPD operator K + sigma_m * M
            Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, Y, Z, Y, Z)
            if sigma_m > 0.0:
                Ax += sigma_m * _assemble_mass_block_X(Mx_m, My_m, Mz_m, Y, Z, Y, Z)
            if penalty_bcs:
                _add_penalty_X(Ax, nnx, penalty_bcs, Y, Z, Y, Z)
            bx = _build_rhs_x(Y, Z, c_load, c_K, c_M)
            _apply_1d_dirichlet_comp(Ax, bx, nnx, fixed_x_comp)
            X = _unit_rows_comp(_solve_reg(Ax, bx).reshape(3, nnx), fixed_x_comp)

            # Y-update
            Ay = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Z, X, Z)
            if sigma_m > 0.0:
                Ay += sigma_m * _assemble_mass_block_Y(Mx_m, My_m, Mz_m, X, Z, X, Z)
            if penalty_bcs:
                _add_penalty_Y(Ay, nny, penalty_bcs, X, Z, X, Z)
            by = _build_rhs_y(X, Z, c_load, c_K, c_M)
            _apply_1d_dirichlet_comp(Ay, by, nny, fixed_y_comp)
            Y = _unit_rows_comp(_solve_reg(Ay, by).reshape(3, nny), fixed_y_comp)

            # Z-update
            Az = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, X, Y, X, Y)
            if sigma_m > 0.0:
                Az += sigma_m * _assemble_mass_block_Z(Mx_m, My_m, Mz_m, X, Y, X, Y)
            if penalty_bcs:
                _add_penalty_Z(Az, nnz, penalty_bcs, X, Y, X, Y)
            bz = _build_rhs_z(X, Y, c_load, c_K, c_M)
            _apply_1d_dirichlet_comp(Az, bz, nnz, fixed_z_comp)
            Z = _unit_rows_comp(_solve_reg(Az, bz).reshape(3, nnz), fixed_z_comp)

            # Final X refresh
            Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k, Y, Z, Y, Z)
            if sigma_m > 0.0:
                Ax += sigma_m * _assemble_mass_block_X(Mx_m, My_m, Mz_m, Y, Z, Y, Z)
            if penalty_bcs:
                _add_penalty_X(Ax, nnx, penalty_bcs, Y, Z, Y, Z)
            bx = _build_rhs_x(Y, Z, c_load, c_K, c_M)
            _apply_1d_dirichlet_comp(Ax, bx, nnx, fixed_x_comp)
            X = _unit_rows_comp(_solve_reg(Ax, bx).reshape(3, nnx), fixed_x_comp)

            # 1D time-mode refinement inside ALS sweep (skipped on last iteration)
            if als_it < cfg.n_als - 1:
                k_blk = elastic_bilinear_3x3(
                    c11_v, lam_v, mu_v,
                    Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k,
                    X, Y, Z, X, Y, Z,
                    penalty_bcs=penalty_bcs,
                )
                m_blk = mass_bilinear_3x3(Mx_m, My_m, Mz_m, X, Y, Z, X, Y, Z)
                r_t = np.sum(_mode_load_projections(X, Y, Z), axis=1)
                for j in range(n_prev_m):
                    k_mj = elastic_bilinear_3x3(
                        c11_v, lam_v, mu_v,
                        Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k,
                        X, Y, Z, Xs[j], Ys[j], Zs[j],
                        penalty_bcs=penalty_bcs,
                    )
                    m_mj = mass_bilinear_3x3(Mx_m, My_m, Mz_m, X, Y, Z, Xs[j], Ys[j], Zs[j])
                    r_t -= np.sum(m_mj @ (Tdd_cur[j] + cfg.alpha_m * Td_cur[j]), axis=0)
                    r_t -= np.sum(k_mj @ (T_cur[j] + cfg.beta_k * Td_cur[j]), axis=0)
                k_mm = max(float(np.sum(k_blk)), 0.0)
                m_mm = max(float(np.sum(m_blk)), 0.0)
                t_try = _scalar_newmark_1dof(
                    k_mm, m_mm, cfg.alpha_m, cfg.beta_k, r_t, dt, cfg.newmark_gamma, cfg.newmark_beta
                )
                tn = float(np.linalg.norm(t_try))
                if np.isfinite(tn) and tn > 1e-30:
                    w_m = t_try / tn
                    if not use_static_probe:
                        sigma_m = cfg.shift_scale * _estimate_probe_omega_sq(w_m, dt)

        Xs.append(X)
        Ys.append(Y)
        Zs.append(Z)
        i_new = len(Xs) - 1
        _fill_mode_cache(i_new)

        m_tot = len(Xs)
        dim = 3 * m_tot
        q0_full = np.zeros(dim, dtype=np.float64)
        v0_full = np.zeros(dim, dtype=np.float64)
        if k_carry > 0:
            q0_full[: 3 * k_carry] = q0_carry
            v0_full[: 3 * k_carry] = v0_carry

        T_cur, Td_cur, Tdd_cur = _integrate_reduced_newmark(
            K_cache[:dim, :dim],
            M_cache[:dim, :dim],
            cfg.alpha_m,
            cfg.beta_k,
            F_cache[:, :dim],
            q0_full,
            v0_full,
            dt,
            cfg.newmark_gamma,
            cfg.newmark_beta,
        )
        q_mat = T_cur.reshape(dim, -1)
        e_slab = float(
            np.trapezoid(
                np.maximum(0.5 * np.sum(q_mat * (K_cache[:dim, :dim] @ q_mat), axis=0), 0.0),
                times_slab,
            )
        )
        energy_history.append(e_slab)

        rel_inc = abs(e_slab - prev_e) / max(abs(e_slab), 1e-30)
        if m_tot >= max(cfg.min_modes_per_slab, k_carry + 1) and rel_inc < cfg.pgd_tol:
            consec_conv += 1
            if consec_conv >= 2:
                break
        else:
            consec_conv = 0
        prev_e = e_slab

    m_final = len(Xs)
    dim_final = 3 * m_final
    return SpaceTimeSlabResult(
        slab_index=slab_index,
        step_start=step_start,
        step_end=step_end,
        X_modes=np.stack(Xs, axis=0),
        Y_modes=np.stack(Ys, axis=0),
        Z_modes=np.stack(Zs, axis=0),
        T_modes=T_cur,
        Td_modes=Td_cur,
        Tdd_modes=Tdd_cur,
        K_red=0.5 * (K_cache[:dim_final, :dim_final] + K_cache[:dim_final, :dim_final].T),
        M_red=0.5 * (M_cache[:dim_final, :dim_final] + M_cache[:dim_final, :dim_final].T),
        energy_history=energy_history,
        n_modes=m_final,
        boundary_u_jump=boundary_u_jump,
        boundary_v_jump=boundary_v_jump,
    )


def solve_spacetime_pgd_3d(
    geometry: CHiDeNNTDSolver3D | MorphedGrid1D,
    E_3d: np.ndarray,
    rho_m_3d: np.ndarray,
    times: np.ndarray,
    f_spatial: np.ndarray,
    g_time: np.ndarray,
    *,
    nu: float | None = None,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    fixed_dofs: np.ndarray | None = None,
    config: SpaceTimePGDConfig | None = None,
) -> SpaceTimePGDSolution:
    """Solve 3D linear elastodynamics via 4D separated Space-Time PGD / Time-Slab PGD.

    Zero 3D global stiffness or mass matrix is ever assembled. Works natively with both
    ``CHiDeNNTDSolver3D`` (including 3-axis C-HiDeNN convolution patches) and non-uniform
    ``MorphedGrid1D``.

    Args:
        geometry: ``CHiDeNNTDSolver3D`` or ``MorphedGrid1D`` defining the 1D tensor grid.
        E_3d: Element Young's modulus field `(nx, ny, nz)` (MPa).
        rho_m_3d: Element mass density field `(nx, ny, nz)` (`tonne/mm^3`).
        times: Uniformly spaced 1D time grid `(N_t,)` (s) with `N_t >= 2`.
        f_spatial: Spatial load vector `(n_dof,)` or `(R_in, n_dof)` (N).
        g_time: Temporal load scaling `(N_t,)` or `(R_in, N_t)`.
        nu: Poisson's ratio (required when `geometry` is `MorphedGrid1D`).
        fixed_x_nodes: X-plane indices fully clamped when `fixed_dofs` is ``None``.
        fixed_y_nodes: Y-plane indices fully clamped when `fixed_dofs` is ``None``.
        fixed_z_nodes: Z-plane indices fully clamped when `fixed_dofs` is ``None``.
        fixed_dofs: Optional arbitrary component-wise constrained DOF indices.
        config: ``SpaceTimePGDConfig`` controlling slabs, modes, Rayleigh damping, and CP rank.

    Returns:
        ``SpaceTimePGDSolution`` holding compressed slab modes and lazy evaluation utilities.
    """
    t0 = time.perf_counter()
    cfg = SpaceTimePGDConfig() if config is None else config
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    n_t = len(t_arr)
    if n_t < 2:
        raise ValueError(f"times must contain at least 2 points, got {n_t}.")
    dts = np.diff(t_arr)
    if np.any(dts <= 0.0) or not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("times must be strictly increasing with uniform spacing dt.")

    if isinstance(geometry, CHiDeNNTDSolver3D):
        nx, ny, nz = geometry.nx, geometry.ny, geometry.nz
        nnx, nny, nnz = geometry.nnx, geometry.nny, geometry.nnz
        lx, ly, lz = geometry.Lx, geometry.Ly, geometry.Lz
        e_arr = np.asarray(E_3d, dtype=np.float64).reshape(nx, ny, nz)
        op_k = geometry.build_separated_operator(
            e_arr,
            rank_rho=cfg.cp_rank,
            max_rank=cfg.cp_max_rank,
            adaptive_tol=cfg.cp_adaptive_tol,
        )
    elif isinstance(geometry, MorphedGrid1D):
        if nu is None:
            raise ValueError("nu must be provided when geometry is MorphedGrid1D.")
        nx, ny, nz = geometry.shape_elems
        nnx, nny, nnz = nx + 1, ny + 1, nz + 1
        lx, ly, lz = geometry.lengths
        e_arr = np.asarray(E_3d, dtype=np.float64).reshape(nx, ny, nz)
        op_k = build_morphed_operator_from_field(
            geometry,
            e_arr,
            float(nu),
            rank_rho=cfg.cp_rank,
            max_rank=cfg.cp_max_rank,
            adaptive_tol=cfg.cp_adaptive_tol,
        )
    else:
        raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}.")

    op_m = build_separated_mass_operator(
        geometry,
        rho_m_3d,
        rank_rho=cfg.cp_rank,
        max_rank=cfg.cp_max_rank,
        adaptive_tol=cfg.cp_adaptive_tol,
    )

    if fixed_dofs is not None:
        h_min = min(lx / nx, ly / ny, lz / nz)
        e_ref = max(float(np.max(e_arr)), 1.0)
        gamma_pen = float(cfg.penalty_scale) * e_ref * h_min
        fx_c, fy_c, fz_c, pen_bcs = build_separated_bcs_from_fixed_dofs(
            fixed_dofs, nnx, nny, nnz, gamma=gamma_pen
        )
    else:
        fx_c = (fixed_x_nodes, fixed_x_nodes, fixed_x_nodes)
        fy_c = (fixed_y_nodes, fixed_y_nodes, fixed_y_nodes)
        fz_c = (fixed_z_nodes, fixed_z_nodes, fixed_z_nodes)
        pen_bcs = []

    Fx_l, Fy_l, Fz_l, G_t = decompose_spacetime_load(f_spatial, g_time, nnx, nny, nnz)
    if G_t.shape[1] != n_t:
        raise ValueError(f"g_time length ({G_t.shape[1]}) must match times length ({n_t}).")

    # Partition [0, n_t - 1] into n_slabs contiguous overlapping-endpoint slabs
    n_slabs_eff = min(cfg.n_slabs, n_t - 1)
    bounds = np.linspace(0, n_t - 1, n_slabs_eff + 1, dtype=int)
    slabs: list[SpaceTimeSlabResult] = []
    prev_slab: SpaceTimeSlabResult | None = None
    for s_idx in range(n_slabs_eff):
        i0 = int(bounds[s_idx])
        i1 = int(bounds[s_idx + 1])
        slab = solve_spacetime_pgd_slab(
            op_k,
            op_m,
            Fx_l,
            Fy_l,
            Fz_l,
            G_t[:, i0 : i1 + 1],
            t_arr[i0 : i1 + 1],
            cfg,
            slab_index=s_idx,
            step_start=i0,
            step_end=i1,
            fixed_x_comp=fx_c,
            fixed_y_comp=fy_c,
            fixed_z_comp=fz_c,
            penalty_bcs=pen_bcs,
            prev_slab=prev_slab,
        )
        slabs.append(slab)
        prev_slab = slab

    comp_bytes = int(
        sum(
            s.X_modes.nbytes + s.Y_modes.nbytes + s.Z_modes.nbytes + s.T_modes.nbytes + s.Td_modes.nbytes
            for s in slabs
        )
    )
    full_bytes = int(3 * nnx * nny * nnz * n_t * 8)
    ratio = float(full_bytes / max(comp_bytes, 1))
    return SpaceTimePGDSolution(
        times=t_arr,
        slabs=slabs,
        nnx=nnx,
        nny=nny,
        nnz=nnz,
        cp_rel_err_k=float(op_k.cp_rel_err),
        cp_rel_err_m=float(op_m.cp_rel_err),
        compressed_bytes=comp_bytes,
        full_dense_bytes=full_bytes,
        compression_ratio=ratio,
        elapsed_s=float(time.perf_counter() - t0),
    )
