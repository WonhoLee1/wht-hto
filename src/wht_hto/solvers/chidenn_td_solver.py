"""Data-Free 1D-Separated C-HiDeNN-TD & Matrix-Free PGD/ALS 3D Elasticity Solver (zero 3D assembly)."""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import solve as scipy_solve

from wht_hto.solvers.chidenn_1d_basis import build_1d_element_basis
from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d, nonneg_cp_hals_3d


@dataclass
class SeparatedOperator3D:
    """1D-separated 3D linear elasticity operator assembled from Non-Negative CP factors."""

    R: int
    Mx: list[np.ndarray]
    Dx: list[np.ndarray]
    Sx: list[np.ndarray]
    My: list[np.ndarray]
    Dy: list[np.ndarray]
    Sy: list[np.ndarray]
    Mz: list[np.ndarray]
    Dz: list[np.ndarray]
    Sz: list[np.ndarray]
    cp_rel_err: float
    c11: float | None = None
    lam: float | None = None
    mu: float | None = None
    effective_rank: int = 0
    rank_history: list[tuple[int, float]] | None = None
    cp_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    c11_terms: np.ndarray | None = None
    lam_terms: np.ndarray | None = None
    mu_terms: np.ndarray | None = None


@dataclass
class PGDSolution3D:
    """Result container for Matrix-Free 3D PGD/ALS and Hybrid PGD-PCG displacement solves in FP64."""

    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    compliance_Nmm: float
    energy_history: list[float]
    n_modes: int
    cp_rel_err: float
    effective_cp_rank: int
    elapsed_s: float
    u_full_3d: np.ndarray | None = None
    pcg_iters: int = 0
    pcg_rel_res: float | None = None
    inn_enhanced: bool = False
    backfit_accepted: int = 0

    def reconstruct_u_3d(self) -> np.ndarray:
        """Reconstruct 3D nodal displacement tensor of shape `(nnx, nny, nnz, 3)` in mm."""
        if self.u_full_3d is not None:
            return self.u_full_3d.copy()
        return np.einsum("mai,maj,mak->ijka", self.X_modes, self.Y_modes, self.Z_modes, optimize=True)

    def reconstruct_u_glob(self) -> np.ndarray:
        """Reconstruct flat global displacement vector `(3 * nnx * nny * nnz,)` in mm."""
        return self.reconstruct_u_3d().ravel()

    def max_disp_mm(self) -> float:
        """Return peak absolute nodal displacement component (mm)."""
        return float(np.max(np.abs(self.reconstruct_u_3d())))


def decompose_load_vector_3d(
    f_glob: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
    *,
    tol: float = 1e-12,
    max_rank: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose a 3D nodal force vector `(3*nnx*nny*nnz,)` into separated rank-1 terms via SVD.

    Args:
        f_glob: Flat global nodal force vector matching `StructuredHexMesh3D` ordering.
        nnx: Number of nodes along X.
        nny: Number of nodes along Y.
        nnz: Number of nodes along Z.
        tol: Relative singular value truncation tolerance.
        max_rank: Maximum number of separated terms kept per Cartesian component.

    Returns:
        Tuple `(Fx, Fy, Fz)` with shapes `(R_f, 3, nnx)`, `(R_f, 3, nny)`, `(R_f, 3, nnz)`.
    """
    f_4d = np.asarray(f_glob, dtype=np.float64).reshape(nnx, nny, nnz, 3)
    fx_terms: list[np.ndarray] = []
    fy_terms: list[np.ndarray] = []
    fz_terms: list[np.ndarray] = []

    for comp in range(3):
        f_c = f_4d[:, :, :, comp]
        if float(np.linalg.norm(f_c)) <= 1e-30:
            continue
        m1 = f_c.reshape(nnx, nny * nnz)
        u1, s1, vt1 = np.linalg.svd(m1, full_matrices=False)
        s1_ref = max(float(s1[0]), 1e-30)
        comp_terms: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(s1.size):
            if s1[p] <= tol * s1_ref:
                break
            m2 = (s1[p] * vt1[p]).reshape(nny, nnz)
            u2, s2, vt2 = np.linalg.svd(m2, full_matrices=False)
            s2_ref = max(float(s2[0]), 1e-30)
            for q in range(s2.size):
                if s2[q] <= tol * s2_ref:
                    break
                comp_terms.append((float(s2[q]), u1[:, p], u2[:, q], s2[q] * vt2[q, :]))
        comp_terms.sort(key=lambda item: item[0], reverse=True)
        for _, vx, vy, vz in comp_terms[:max_rank]:
            fx = np.zeros((3, nnx), dtype=np.float64)
            fy = np.zeros((3, nny), dtype=np.float64)
            fz = np.zeros((3, nnz), dtype=np.float64)
            fx[comp] = vx
            fy[comp] = vy
            fz[comp] = vz
            fx_terms.append(fx)
            fy_terms.append(fy)
            fz_terms.append(fz)

    if not fx_terms:
        return (
            np.zeros((1, 3, nnx), dtype=np.float64),
            np.zeros((1, 3, nny), dtype=np.float64),
            np.zeros((1, 3, nnz), dtype=np.float64),
        )
    return np.stack(fx_terms, axis=0), np.stack(fy_terms, axis=0), np.stack(fz_terms, axis=0)


def _bilinear_form_stacked(
    c11: float,
    lam: float,
    mu: float,
    Mx_s: np.ndarray,
    Dx_s: np.ndarray,
    Sx_s: np.ndarray,
    My_s: np.ndarray,
    Dy_s: np.ndarray,
    Sy_s: np.ndarray,
    Mz_s: np.ndarray,
    Dz_s: np.ndarray,
    Sz_s: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
) -> float:
    """Fast vectorized 1D bilinear form evaluation `a(u1, u2)` across all CP terms (BLAS)."""
    def _qf(v1: np.ndarray, M_s: np.ndarray, v2: np.ndarray) -> np.ndarray:
        return np.sum((M_s @ v2) * v1[None, :], axis=1)

    def _qft(v1: np.ndarray, M_s: np.ndarray, v2: np.ndarray) -> np.ndarray:
        return np.sum((M_s @ v1) * v2[None, :], axis=1)

    total = 0.0
    for a in range(3):
        mx = _qf(X1[a], Mx_s, X2[a])
        sx = _qf(X1[a], Sx_s, X2[a])
        my = _qf(Y1[a], My_s, Y2[a])
        sy = _qf(Y1[a], Sy_s, Y2[a])
        mz = _qf(Z1[a], Mz_s, Z2[a])
        sz = _qf(Z1[a], Sz_s, Z2[a])
        if a == 0:
            total += float(np.sum(c11 * sx * my * mz + mu * mx * sy * mz + mu * mx * my * sz))
        elif a == 1:
            total += float(np.sum(mu * sx * my * mz + c11 * mx * sy * mz + mu * mx * my * sz))
        else:
            total += float(np.sum(mu * sx * my * mz + mu * mx * sy * mz + c11 * mx * my * sz))

    # Cross terms (0,1), (0,2), (1,2)
    dx_t_01 = _qft(X1[0], Dx_s, X2[1])
    dx_01 = _qf(X1[0], Dx_s, X2[1])
    dy_01 = _qf(Y1[0], Dy_s, Y2[1])
    dy_t_01 = _qft(Y1[0], Dy_s, Y2[1])
    mz_01 = _qf(Z1[0], Mz_s, Z2[1])
    total += float(np.sum((lam * dx_t_01 * dy_01 + mu * dx_01 * dy_t_01) * mz_01))

    dx_10 = _qf(X1[1], Dx_s, X2[0])
    dx_t_10 = _qft(X1[1], Dx_s, X2[0])
    dy_t_10 = _qft(Y1[1], Dy_s, Y2[0])
    dy_10 = _qf(Y1[1], Dy_s, Y2[0])
    mz_10 = _qf(Z1[1], Mz_s, Z2[0])
    total += float(np.sum((lam * dx_10 * dy_t_10 + mu * dx_t_10 * dy_10) * mz_10))

    dx_t_02 = _qft(X1[0], Dx_s, X2[2])
    dx_02 = _qf(X1[0], Dx_s, X2[2])
    my_02 = _qf(Y1[0], My_s, Y2[2])
    dz_02 = _qf(Z1[0], Dz_s, Z2[2])
    dz_t_02 = _qft(Z1[0], Dz_s, Z2[2])
    total += float(np.sum((lam * dx_t_02 * dz_02 + mu * dx_02 * dz_t_02) * my_02))

    dx_20 = _qf(X1[2], Dx_s, X2[0])
    dx_t_20 = _qft(X1[2], Dx_s, X2[0])
    my_20 = _qf(Y1[2], My_s, Y2[0])
    dz_t_20 = _qft(Z1[2], Dz_s, Z2[0])
    dz_20 = _qf(Z1[2], Dz_s, Z2[0])
    total += float(np.sum((lam * dx_20 * dz_t_20 + mu * dx_t_20 * dz_20) * my_20))

    mx_12 = _qf(X1[1], Mx_s, X2[2])
    dy_t_12 = _qft(Y1[1], Dy_s, Y2[2])
    dy_12 = _qf(Y1[1], Dy_s, Y2[2])
    dz_12 = _qf(Z1[1], Dz_s, Z2[2])
    dz_t_12 = _qft(Z1[1], Dz_s, Z2[2])
    total += float(np.sum((lam * dy_t_12 * dz_12 + mu * dy_12 * dz_t_12) * mx_12))

    mx_21 = _qf(X1[2], Mx_s, X2[1])
    dy_21 = _qf(Y1[2], Dy_s, Y2[1])
    dy_t_21 = _qft(Y1[2], Dy_s, Y2[1])
    dz_t_21 = _qft(Z1[2], Dz_s, Z2[1])
    dz_21 = _qf(Z1[2], Dz_s, Z2[1])
    total += float(np.sum((lam * dy_21 * dz_t_21 + mu * dy_t_21 * dz_21) * mx_21))
    return total


def _assemble_block_X(
    c11: float,
    lam: float,
    mu: float,
    Mx_s: np.ndarray,
    Dx_s: np.ndarray,
    Sx_s: np.ndarray,
    My_s: np.ndarray,
    Dy_s: np.ndarray,
    Sy_s: np.ndarray,
    Mz_s: np.ndarray,
    Dz_s: np.ndarray,
    Sz_s: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
    Dx_t: np.ndarray | None = None,
) -> np.ndarray:
    nnx = Mx_s.shape[1]
    A = np.zeros((3 * nnx, 3 * nnx), dtype=np.float64)
    dx_t_s = np.swapaxes(Dx_s, 1, 2) if Dx_t is None else Dx_t
    my_v = [My_s @ Y2[b] for b in range(3)]
    dy_v = [Dy_s @ Y2[b] for b in range(3)]
    sy_v = [Sy_s @ Y2[b] for b in range(3)]
    mz_v = [Mz_s @ Z2[b] for b in range(3)]
    dz_v = [Dz_s @ Z2[b] for b in range(3)]
    sz_v = [Sz_s @ Z2[b] for b in range(3)]
    same_y = Y1 is Y2
    same_z = Z1 is Z2

    for a in range(3):
        my = my_v[a] @ Y1[a]
        sy = sy_v[a] @ Y1[a]
        mz = mz_v[a] @ Z1[a]
        sz = sz_v[a] @ Z1[a]
        sl = slice(a * nnx, (a + 1) * nnx)
        if a == 0:
            ws = c11 * my * mz
            wm = mu * sy * mz + mu * my * sz
        elif a == 1:
            ws = mu * my * mz
            wm = c11 * sy * mz + mu * my * sz
        else:
            ws = mu * my * mz
            wm = mu * sy * mz + c11 * my * sz
        A[sl, sl] = np.tensordot(ws, Sx_s, axes=(0, 0)) + np.tensordot(wm, Mx_s, axes=(0, 0))

    s0, s1, s2 = slice(0, nnx), slice(nnx, 2 * nnx), slice(2 * nnx, 3 * nnx)
    dy_01 = dy_v[1] @ Y1[0]
    dy_t_01 = (dy_v[0] @ Y1[1]) if same_y else ((Dy_s @ Y1[0]) @ Y2[1])
    mz_01 = mz_v[1] @ Z1[0]
    A[s0, s1] = np.tensordot(lam * dy_01 * mz_01, dx_t_s, axes=(0, 0)) + np.tensordot(
        mu * dy_t_01 * mz_01, Dx_s, axes=(0, 0)
    )

    dy_10 = dy_v[0] @ Y1[1]
    dy_t_10 = (dy_v[1] @ Y1[0]) if same_y else ((Dy_s @ Y1[1]) @ Y2[0])
    mz_10 = mz_v[0] @ Z1[1]
    A[s1, s0] = np.tensordot(lam * dy_t_10 * mz_10, Dx_s, axes=(0, 0)) + np.tensordot(
        mu * dy_10 * mz_10, dx_t_s, axes=(0, 0)
    )

    my_02 = my_v[2] @ Y1[0]
    dz_02 = dz_v[2] @ Z1[0]
    dz_t_02 = (dz_v[0] @ Z1[2]) if same_z else ((Dz_s @ Z1[0]) @ Z2[2])
    A[s0, s2] = np.tensordot(lam * my_02 * dz_02, dx_t_s, axes=(0, 0)) + np.tensordot(
        mu * my_02 * dz_t_02, Dx_s, axes=(0, 0)
    )

    my_20 = my_v[0] @ Y1[2]
    dz_20 = dz_v[0] @ Z1[2]
    dz_t_20 = (dz_v[2] @ Z1[0]) if same_z else ((Dz_s @ Z1[2]) @ Z2[0])
    A[s2, s0] = np.tensordot(lam * my_20 * dz_t_20, Dx_s, axes=(0, 0)) + np.tensordot(
        mu * my_20 * dz_20, dx_t_s, axes=(0, 0)
    )

    dy_12 = dy_v[2] @ Y1[1]
    dy_t_12 = (dy_v[1] @ Y1[2]) if same_y else ((Dy_s @ Y1[1]) @ Y2[2])
    dz_12 = dz_v[2] @ Z1[1]
    dz_t_12 = (dz_v[1] @ Z1[2]) if same_z else ((Dz_s @ Z1[1]) @ Z2[2])
    A[s1, s2] = np.tensordot(lam * dy_t_12 * dz_12 + mu * dy_12 * dz_t_12, Mx_s, axes=(0, 0))

    dy_21 = dy_v[1] @ Y1[2]
    dy_t_21 = (dy_v[2] @ Y1[1]) if same_y else ((Dy_s @ Y1[2]) @ Y2[1])
    dz_21 = dz_v[1] @ Z1[2]
    dz_t_21 = (dz_v[2] @ Z1[1]) if same_z else ((Dz_s @ Z1[2]) @ Z2[1])
    A[s2, s1] = np.tensordot(lam * dy_21 * dz_t_21 + mu * dy_t_21 * dz_21, Mx_s, axes=(0, 0))
    return A


def _assemble_block_Y(
    c11: float,
    lam: float,
    mu: float,
    Mx_s: np.ndarray,
    Dx_s: np.ndarray,
    Sx_s: np.ndarray,
    My_s: np.ndarray,
    Dy_s: np.ndarray,
    Sy_s: np.ndarray,
    Mz_s: np.ndarray,
    Dz_s: np.ndarray,
    Sz_s: np.ndarray,
    X1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Z2: np.ndarray,
    Dy_t: np.ndarray | None = None,
) -> np.ndarray:
    nny = My_s.shape[1]
    A = np.zeros((3 * nny, 3 * nny), dtype=np.float64)
    dy_t_s = np.swapaxes(Dy_s, 1, 2) if Dy_t is None else Dy_t
    mx_v = [Mx_s @ X2[b] for b in range(3)]
    dx_v = [Dx_s @ X2[b] for b in range(3)]
    sx_v = [Sx_s @ X2[b] for b in range(3)]
    mz_v = [Mz_s @ Z2[b] for b in range(3)]
    dz_v = [Dz_s @ Z2[b] for b in range(3)]
    sz_v = [Sz_s @ Z2[b] for b in range(3)]
    same_x = X1 is X2
    same_z = Z1 is Z2

    for a in range(3):
        mx = mx_v[a] @ X1[a]
        sx = sx_v[a] @ X1[a]
        mz = mz_v[a] @ Z1[a]
        sz = sz_v[a] @ Z1[a]
        sl = slice(a * nny, (a + 1) * nny)
        if a == 0:
            ws = mu * mx * mz
            wm = c11 * sx * mz + mu * mx * sz
        elif a == 1:
            ws = c11 * mx * mz
            wm = mu * sx * mz + mu * mx * sz
        else:
            ws = mu * mx * mz
            wm = mu * sx * mz + c11 * mx * sz
        A[sl, sl] = np.tensordot(ws, Sy_s, axes=(0, 0)) + np.tensordot(wm, My_s, axes=(0, 0))

    s0, s1, s2 = slice(0, nny), slice(nny, 2 * nny), slice(2 * nny, 3 * nny)
    dx_01 = dx_v[1] @ X1[0]
    dx_t_01 = (dx_v[0] @ X1[1]) if same_x else ((Dx_s @ X1[0]) @ X2[1])
    mz_01 = mz_v[1] @ Z1[0]
    A[s0, s1] = np.tensordot(lam * dx_t_01 * mz_01, Dy_s, axes=(0, 0)) + np.tensordot(
        mu * dx_01 * mz_01, dy_t_s, axes=(0, 0)
    )

    dx_10 = dx_v[0] @ X1[1]
    dx_t_10 = (dx_v[1] @ X1[0]) if same_x else ((Dx_s @ X1[1]) @ X2[0])
    mz_10 = mz_v[0] @ Z1[1]
    A[s1, s0] = np.tensordot(lam * dx_10 * mz_10, dy_t_s, axes=(0, 0)) + np.tensordot(
        mu * dx_t_10 * mz_10, Dy_s, axes=(0, 0)
    )

    dx_02 = dx_v[2] @ X1[0]
    dx_t_02 = (dx_v[0] @ X1[2]) if same_x else ((Dx_s @ X1[0]) @ X2[2])
    dz_02 = dz_v[2] @ Z1[0]
    dz_t_02 = (dz_v[0] @ Z1[2]) if same_z else ((Dz_s @ Z1[0]) @ Z2[2])
    A[s0, s2] = np.tensordot(lam * dx_t_02 * dz_02 + mu * dx_02 * dz_t_02, My_s, axes=(0, 0))

    dx_20 = dx_v[0] @ X1[2]
    dx_t_20 = (dx_v[2] @ X1[0]) if same_x else ((Dx_s @ X1[2]) @ X2[0])
    dz_20 = dz_v[0] @ Z1[2]
    dz_t_20 = (dz_v[2] @ Z1[0]) if same_z else ((Dz_s @ Z1[2]) @ Z2[0])
    A[s2, s0] = np.tensordot(lam * dx_20 * dz_t_20 + mu * dx_t_20 * dz_20, My_s, axes=(0, 0))

    mx_12 = mx_v[2] @ X1[1]
    dz_12 = dz_v[2] @ Z1[1]
    dz_t_12 = (dz_v[1] @ Z1[2]) if same_z else ((Dz_s @ Z1[1]) @ Z2[2])
    A[s1, s2] = np.tensordot(lam * mx_12 * dz_12, dy_t_s, axes=(0, 0)) + np.tensordot(
        mu * mx_12 * dz_t_12, Dy_s, axes=(0, 0)
    )

    mx_21 = mx_v[1] @ X1[2]
    dz_21 = dz_v[1] @ Z1[2]
    dz_t_21 = (dz_v[2] @ Z1[1]) if same_z else ((Dz_s @ Z1[2]) @ Z2[1])
    A[s2, s1] = np.tensordot(lam * mx_21 * dz_t_21, Dy_s, axes=(0, 0)) + np.tensordot(
        mu * mx_21 * dz_21, dy_t_s, axes=(0, 0)
    )
    return A


def _assemble_block_Z(
    c11: float,
    lam: float,
    mu: float,
    Mx_s: np.ndarray,
    Dx_s: np.ndarray,
    Sx_s: np.ndarray,
    My_s: np.ndarray,
    Dy_s: np.ndarray,
    Sy_s: np.ndarray,
    Mz_s: np.ndarray,
    Dz_s: np.ndarray,
    Sz_s: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
    Dz_t: np.ndarray | None = None,
) -> np.ndarray:
    nnz = Mz_s.shape[1]
    A = np.zeros((3 * nnz, 3 * nnz), dtype=np.float64)
    dz_t_s = np.swapaxes(Dz_s, 1, 2) if Dz_t is None else Dz_t
    mx_v = [Mx_s @ X2[b] for b in range(3)]
    dx_v = [Dx_s @ X2[b] for b in range(3)]
    sx_v = [Sx_s @ X2[b] for b in range(3)]
    my_v = [My_s @ Y2[b] for b in range(3)]
    dy_v = [Dy_s @ Y2[b] for b in range(3)]
    sy_v = [Sy_s @ Y2[b] for b in range(3)]
    same_x = X1 is X2
    same_y = Y1 is Y2

    for a in range(3):
        mx = mx_v[a] @ X1[a]
        sx = sx_v[a] @ X1[a]
        my = my_v[a] @ Y1[a]
        sy = sy_v[a] @ Y1[a]
        sl = slice(a * nnz, (a + 1) * nnz)
        if a == 0:
            ws = mu * mx * my
            wm = c11 * sx * my + mu * mx * sy
        elif a == 1:
            ws = mu * mx * my
            wm = mu * sx * my + c11 * mx * sy
        else:
            ws = c11 * mx * my
            wm = mu * sx * my + mu * mx * sy
        A[sl, sl] = np.tensordot(ws, Sz_s, axes=(0, 0)) + np.tensordot(wm, Mz_s, axes=(0, 0))

    s0, s1, s2 = slice(0, nnz), slice(nnz, 2 * nnz), slice(2 * nnz, 3 * nnz)
    dx_01 = dx_v[1] @ X1[0]
    dx_t_01 = (dx_v[0] @ X1[1]) if same_x else ((Dx_s @ X1[0]) @ X2[1])
    dy_01 = dy_v[1] @ Y1[0]
    dy_t_01 = (dy_v[0] @ Y1[1]) if same_y else ((Dy_s @ Y1[0]) @ Y2[1])
    A[s0, s1] = np.tensordot(lam * dx_t_01 * dy_01 + mu * dx_01 * dy_t_01, Mz_s, axes=(0, 0))

    dx_10 = dx_v[0] @ X1[1]
    dx_t_10 = (dx_v[1] @ X1[0]) if same_x else ((Dx_s @ X1[1]) @ X2[0])
    dy_10 = dy_v[0] @ Y1[1]
    dy_t_10 = (dy_v[1] @ Y1[0]) if same_y else ((Dy_s @ Y1[1]) @ Y2[0])
    A[s1, s0] = np.tensordot(lam * dx_10 * dy_t_10 + mu * dx_t_10 * dy_10, Mz_s, axes=(0, 0))

    dx_02 = dx_v[2] @ X1[0]
    dx_t_02 = (dx_v[0] @ X1[2]) if same_x else ((Dx_s @ X1[0]) @ X2[2])
    my_02 = my_v[2] @ Y1[0]
    A[s0, s2] = np.tensordot(lam * dx_t_02 * my_02, Dz_s, axes=(0, 0)) + np.tensordot(
        mu * dx_02 * my_02, dz_t_s, axes=(0, 0)
    )

    dx_20 = dx_v[0] @ X1[2]
    dx_t_20 = (dx_v[2] @ X1[0]) if same_x else ((Dx_s @ X1[2]) @ X2[0])
    my_20 = my_v[0] @ Y1[2]
    A[s2, s0] = np.tensordot(lam * dx_20 * my_20, dz_t_s, axes=(0, 0)) + np.tensordot(
        mu * dx_t_20 * my_20, Dz_s, axes=(0, 0)
    )

    mx_12 = mx_v[2] @ X1[1]
    dy_12 = dy_v[2] @ Y1[1]
    dy_t_12 = (dy_v[1] @ Y1[2]) if same_y else ((Dy_s @ Y1[1]) @ Y2[2])
    A[s1, s2] = np.tensordot(lam * mx_12 * dy_t_12, Dz_s, axes=(0, 0)) + np.tensordot(
        mu * mx_12 * dy_12, dz_t_s, axes=(0, 0)
    )

    mx_21 = mx_v[1] @ X1[2]
    dy_21 = dy_v[1] @ Y1[2]
    dy_t_21 = (dy_v[2] @ Y1[1]) if same_y else ((Dy_s @ Y1[2]) @ Y2[1])
    A[s2, s1] = np.tensordot(lam * mx_21 * dy_21, dz_t_s, axes=(0, 0)) + np.tensordot(
        mu * mx_21 * dy_t_21, Dz_s, axes=(0, 0)
    )
    return A


@dataclass(frozen=True)
class SeparatedPenaltyBC:
    """Rank-1 separable Dirichlet penalty term ``gamma * (wx (x) wy (x) wz)`` for displacement component ``comp``."""

    comp: int
    gamma: float
    wx: np.ndarray
    wy: np.ndarray
    wz: np.ndarray


def build_separated_bcs_from_fixed_dofs(
    fixed_dofs: np.ndarray,
    nnx: int,
    nny: int,
    nnz: int,
    gamma: float,
) -> tuple[
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    list[SeparatedPenaltyBC],
]:
    """Decompose arbitrary component-wise ``fixed_dofs`` into exact 1D Dirichlet planes and Rank-1 penalties.

    Extracts full X/Y/Z planes into exact 1D strong Dirichlet conditions per Cartesian component
    and groups remaining localized nodes (e.g., roller edges, bridge pin lines, anchor corners)
    into minimal exact Rank-1 ``SeparatedPenaltyBC`` terms without assembling any 3D matrix.
    """
    mask_all = np.zeros((nnx, nny, nnz, 3), dtype=bool)
    fd = np.asarray(fixed_dofs, dtype=np.int64).ravel()
    if fd.size > 0:
        nodes = fd // 3
        comps = fd % 3
        ix_arr, iy_arr, iz_arr = np.unravel_index(nodes, (nnx, nny, nnz))
        mask_all[ix_arr, iy_arr, iz_arr, comps] = True

    fx_comp: list[tuple[int, ...]] = []
    fy_comp: list[tuple[int, ...]] = []
    fz_comp: list[tuple[int, ...]] = []
    penalties: list[SeparatedPenaltyBC] = []

    for a in range(3):
        m = mask_all[:, :, :, a].copy()
        fx_idx = tuple(int(ix) for ix in range(nnx) if bool(np.all(m[ix, :, :])))
        if fx_idx:
            m[list(fx_idx), :, :] = False
        fy_idx = tuple(int(iy) for iy in range(nny) if bool(np.all(m[:, iy, :])))
        if fy_idx:
            m[:, list(fy_idx), :] = False
        fz_idx = tuple(int(iz) for iz in range(nnz) if bool(np.all(m[:, :, iz])))
        if fz_idx:
            m[:, :, list(fz_idx)] = False
        fx_comp.append(fx_idx)
        fy_comp.append(fy_idx)
        fz_comp.append(fz_idx)

        if not np.any(m):
            continue
        by_wy: dict[tuple[bool, ...], list[tuple[int, int]]] = {}
        for ix in range(nnx):
            for iz in range(nnz):
                col = m[ix, :, iz]
                if np.any(col):
                    key = tuple(bool(v) for v in col)
                    by_wy.setdefault(key, []).append((ix, iz))
        for wy_key, pairs in by_wy.items():
            wy = np.asarray(wy_key, dtype=np.float64)
            by_ix: dict[int, list[int]] = {}
            for ix, iz in pairs:
                by_ix.setdefault(ix, []).append(iz)
            by_wz: dict[tuple[bool, ...], list[int]] = {}
            for ix, iz_list in by_ix.items():
                wz_bool = np.zeros(nnz, dtype=bool)
                wz_bool[iz_list] = True
                by_wz.setdefault(tuple(bool(v) for v in wz_bool), []).append(ix)
            for wz_key, ix_list in by_wz.items():
                wx = np.zeros(nnx, dtype=np.float64)
                wx[ix_list] = 1.0
                wz = np.asarray(wz_key, dtype=np.float64)
                penalties.append(SeparatedPenaltyBC(comp=a, gamma=float(gamma), wx=wx, wy=wy, wz=wz))

    return (
        (fx_comp[0], fx_comp[1], fx_comp[2]),
        (fy_comp[0], fy_comp[1], fy_comp[2]),
        (fz_comp[0], fz_comp[1], fz_comp[2]),
        penalties,
    )


def _apply_1d_dirichlet(A: np.ndarray, b: np.ndarray, nn_axis: int, fixed_idx: tuple[int, ...]) -> None:
    if not fixed_idx:
        return
    for a in range(3):
        for ni in fixed_idx:
            row = a * nn_axis + int(ni)
            A[row, :] = 0.0
            A[:, row] = 0.0
            A[row, row] = 1.0
            b[row] = 0.0


def _apply_1d_dirichlet_comp(
    A: np.ndarray,
    b: np.ndarray,
    nn_axis: int,
    fixed_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> None:
    for a in range(3):
        for ni in fixed_comp[a]:
            row = a * nn_axis + int(ni)
            A[row, :] = 0.0
            A[:, row] = 0.0
            A[row, row] = 1.0
            b[row] = 0.0


def _add_penalty_X(
    A: np.ndarray,
    nnx: int,
    penalties: Sequence[SeparatedPenaltyBC],
    Y1: np.ndarray,
    Z1: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
) -> None:
    for p in penalties:
        c = p.comp
        s = p.gamma * float((Y1[c] * p.wy) @ Y2[c]) * float((Z1[c] * p.wz) @ Z2[c])
        if s != 0.0:
            idx = np.arange(nnx) + c * nnx
            A[idx, idx] += s * p.wx


def _add_penalty_Y(
    A: np.ndarray,
    nny: int,
    penalties: Sequence[SeparatedPenaltyBC],
    X1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Z2: np.ndarray,
) -> None:
    for p in penalties:
        c = p.comp
        s = p.gamma * float((X1[c] * p.wx) @ X2[c]) * float((Z1[c] * p.wz) @ Z2[c])
        if s != 0.0:
            idx = np.arange(nny) + c * nny
            A[idx, idx] += s * p.wy


def _add_penalty_Z(
    A: np.ndarray,
    nnz: int,
    penalties: Sequence[SeparatedPenaltyBC],
    X1: np.ndarray,
    Y1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
) -> None:
    for p in penalties:
        c = p.comp
        s = p.gamma * float((X1[c] * p.wx) @ X2[c]) * float((Y1[c] * p.wy) @ Y2[c])
        if s != 0.0:
            idx = np.arange(nnz) + c * nnz
            A[idx, idx] += s * p.wz


def _penalty_bilinear_form(
    penalties: Sequence[SeparatedPenaltyBC],
    X1: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
) -> float:
    val = 0.0
    for p in penalties:
        c = p.comp
        val += (
            p.gamma
            * float((X1[c] * p.wx) @ X2[c])
            * float((Y1[c] * p.wy) @ Y2[c])
            * float((Z1[c] * p.wz) @ Z2[c])
        )
    return val


def elastic_bilinear_3x3(
    c11: float,
    lam: float,
    mu: float,
    Mx_s: np.ndarray,
    Dx_s: np.ndarray,
    Sx_s: np.ndarray,
    My_s: np.ndarray,
    Dy_s: np.ndarray,
    Sy_s: np.ndarray,
    Mz_s: np.ndarray,
    Dz_s: np.ndarray,
    Sz_s: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    Z1: np.ndarray,
    X2: np.ndarray,
    Y2: np.ndarray,
    Z2: np.ndarray,
    penalty_bcs: Sequence[SeparatedPenaltyBC] = (),
) -> np.ndarray:
    """Evaluate exact `(3, 3)` component-separated elastic bilinear block ``B[a, b] = a(u1_a, u2_b)`` (BLAS)."""
    def _qf(v1: np.ndarray, M_s: np.ndarray, v2: np.ndarray) -> np.ndarray:
        return np.sum((M_s @ v2) * v1[None, :], axis=1)

    def _qft(v1: np.ndarray, M_s: np.ndarray, v2: np.ndarray) -> np.ndarray:
        return np.sum((M_s @ v1) * v2[None, :], axis=1)

    B = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        mx = _qf(X1[a], Mx_s, X2[a])
        sx = _qf(X1[a], Sx_s, X2[a])
        my = _qf(Y1[a], My_s, Y2[a])
        sy = _qf(Y1[a], Sy_s, Y2[a])
        mz = _qf(Z1[a], Mz_s, Z2[a])
        sz = _qf(Z1[a], Sz_s, Z2[a])
        if a == 0:
            B[0, 0] = float(np.sum(c11 * sx * my * mz + mu * mx * sy * mz + mu * mx * my * sz))
        elif a == 1:
            B[1, 1] = float(np.sum(mu * sx * my * mz + c11 * mx * sy * mz + mu * mx * my * sz))
        else:
            B[2, 2] = float(np.sum(mu * sx * my * mz + mu * mx * sy * mz + c11 * mx * my * sz))

    # Cross terms (0,1), (1,0), (0,2), (2,0), (1,2), (2,1)
    dx_t_01 = _qft(X1[0], Dx_s, X2[1])
    dx_01 = _qf(X1[0], Dx_s, X2[1])
    dy_01 = _qf(Y1[0], Dy_s, Y2[1])
    dy_t_01 = _qft(Y1[0], Dy_s, Y2[1])
    mz_01 = _qf(Z1[0], Mz_s, Z2[1])
    B[0, 1] = float(np.sum((lam * dx_t_01 * dy_01 + mu * dx_01 * dy_t_01) * mz_01))

    dx_10 = _qf(X1[1], Dx_s, X2[0])
    dx_t_10 = _qft(X1[1], Dx_s, X2[0])
    dy_t_10 = _qft(Y1[1], Dy_s, Y2[0])
    dy_10 = _qf(Y1[1], Dy_s, Y2[0])
    mz_10 = _qf(Z1[1], Mz_s, Z2[0])
    B[1, 0] = float(np.sum((lam * dx_10 * dy_t_10 + mu * dx_t_10 * dy_10) * mz_10))

    dx_t_02 = _qft(X1[0], Dx_s, X2[2])
    dx_02 = _qf(X1[0], Dx_s, X2[2])
    my_02 = _qf(Y1[0], My_s, Y2[2])
    dz_02 = _qf(Z1[0], Dz_s, Z2[2])
    dz_t_02 = _qft(Z1[0], Dz_s, Z2[2])
    B[0, 2] = float(np.sum((lam * dx_t_02 * dz_02 + mu * dx_02 * dz_t_02) * my_02))

    dx_20 = _qf(X1[2], Dx_s, X2[0])
    dx_t_20 = _qft(X1[2], Dx_s, X2[0])
    my_20 = _qf(Y1[2], My_s, Y2[0])
    dz_t_20 = _qft(Z1[2], Dz_s, Z2[0])
    dz_20 = _qf(Z1[2], Dz_s, Z2[0])
    B[2, 0] = float(np.sum((lam * dx_20 * dz_t_20 + mu * dx_t_20 * dz_20) * my_20))

    mx_12 = _qf(X1[1], Mx_s, X2[2])
    dy_t_12 = _qft(Y1[1], Dy_s, Y2[2])
    dy_12 = _qf(Y1[1], Dy_s, Y2[2])
    dz_12 = _qf(Z1[1], Dz_s, Z2[2])
    dz_t_12 = _qft(Z1[1], Dz_s, Z2[2])
    B[1, 2] = float(np.sum((lam * dy_t_12 * dz_12 + mu * dy_12 * dz_t_12) * mx_12))

    mx_21 = _qf(X1[2], Mx_s, X2[1])
    dy_21 = _qf(Y1[2], Dy_s, Y2[1])
    dy_t_21 = _qft(Y1[2], Dy_s, Y2[1])
    dz_t_21 = _qft(Z1[2], Dz_s, Z2[1])
    dz_21 = _qf(Z1[2], Dz_s, Z2[1])
    B[2, 1] = float(np.sum((lam * dy_21 * dz_t_21 + mu * dy_t_21 * dz_21) * mx_21))

    for p in penalty_bcs:
        c = p.comp
        B[c, c] += (
            p.gamma
            * float((X1[c] * p.wx) @ X2[c])
            * float((Y1[c] * p.wy) @ Y2[c])
            * float((Z1[c] * p.wz) @ Z2[c])
        )
    return B


PGD_PRESETS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "TD-Base (원 논문·고속)",
        "inn_enhanced": False,
        "adaptive_mode_cap": False,
        "max_modes": 12,
        "pgd_tol": 1e-3,
        "backfit_passes": 0,
        "backfit_top_k": 0,
    },
    "balanced": {
        "label": "TD-Balanced (균형·권장)",
        "inn_enhanced": True,
        "adaptive_mode_cap": False,
        "max_modes": 16,
        "pgd_tol": 2e-3,
        "backfit_passes": 1,
        "backfit_top_k": 3,
    },
    "refined": {
        "label": "TD-Refined (최고 정밀)",
        "inn_enhanced": True,
        "adaptive_mode_cap": True,
        "max_modes": 24,
        "pgd_tol": 1e-4,
        "backfit_passes": 2,
        "backfit_top_k": 6,
    },
}


def resolve_pgd_preset(
    pgd_preset: str | None = None,
    *,
    pgd_refined: bool | None = None,
    inn_enhanced: bool = True,
    pgd_n_modes: int = 12,
    pgd_tol: float = 1e-4,
) -> dict[str, Any]:
    """Resolve user-friendly ``pgd_preset`` (``base`` | ``balanced`` | ``refined``) with legacy fallback.

    Args:
        pgd_preset: High-level 1D PGD accuracy/speed preset (``None`` keeps legacy parameters).
        pgd_refined: Preferred replacement alias for ``inn_enhanced`` when ``pgd_preset is None``.
        inn_enhanced: Legacy boolean flag preserved for backward compatibility.
        pgd_n_modes: Legacy maximum PGD decomposition modes ``M``.
        pgd_tol: Legacy relative energy increment stopping tolerance.

    Returns:
        Dictionary with resolved ``preset_name``, ``inn_enhanced``, ``adaptive_mode_cap``,
        ``max_modes``, ``pgd_tol``, ``backfit_passes``, and ``backfit_top_k``.
    """
    if pgd_preset is not None:
        key = str(pgd_preset).strip().lower()
        if key not in PGD_PRESETS:
            raise ValueError(f"Unsupported pgd_preset={pgd_preset!r}; choose from {tuple(PGD_PRESETS.keys())}.")
        cfg = dict(PGD_PRESETS[key])
        cfg["preset_name"] = key
        return cfg

    refined_eff = bool(pgd_refined) if pgd_refined is not None else bool(inn_enhanced)
    return {
        "preset_name": None,
        "label": "TD-Refined (Legacy)" if refined_eff else "TD-Base (Legacy)",
        "inn_enhanced": refined_eff,
        "adaptive_mode_cap": True,
        "max_modes": int(pgd_n_modes),
        "pgd_tol": float(pgd_tol),
        "backfit_passes": 2 if refined_eff else 0,
        "backfit_top_k": 6 if refined_eff else 0,
    }


def solve_pure_pgd_als(
    op: SeparatedOperator3D,
    f_glob: np.ndarray,
    *,
    c11: float | None = None,
    lam: float | None = None,
    mu: float | None = None,
    max_modes: int = 12,
    n_als: int = 5,
    pgd_tol: float = 1e-5,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    fixed_x_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    fixed_y_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    fixed_z_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    penalty_bcs: Sequence[SeparatedPenaltyBC] = (),
    load_svd_tol: float = 1e-12,
    seed: int = 7,
    inn_enhanced: bool = False,
    adaptive_mode_cap: bool = True,
    backfit_passes: int = 2,
    backfit_top_k: int = 6,
    init_modes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> PGDSolution3D:
    """Solve 3D linear elasticity purely via 1D-separated PGD-ALS (zero 3D matrix assembly).

    Uses precomputed 1D mode-operator caches for ``O(M * R * n)`` RHS projections and
    vectorized Gram-matrix updates (no ``O(M^2 * R * n^2)`` dense block reassembly).
    Supports optional ``init_modes=(X_prev, Y_prev, Z_prev)`` warm-start across TO steps.

    When ``inn_enhanced=False`` (paper baseline), uses scalar ``M x M`` Global Galerkin projection.
    When ``inn_enhanced=True`` (PGD-Refined), enables:
      (a) component-separated ``3M x 3M`` Global Galerkin with incremental ``G_cache``,
      (b) mesh-coupled adaptive mode cap ``max(max_modes, min(24, nx + nz))`` and 2-step
          consecutive convergence check,
      (c) top-``k`` mode 1D ALS Back-Fitting re-sweep guarded by variational monotonicity.
    """
    t0 = time.perf_counter()
    c11_v = op.c11_terms if op.c11_terms is not None else (op.c11 if c11 is None else float(c11))
    lam_v = op.lam_terms if op.lam_terms is not None else (op.lam if lam is None else float(lam))
    mu_v = op.mu_terms if op.mu_terms is not None else (op.mu if mu is None else float(mu))
    if c11_v is None or lam_v is None or mu_v is None:
        raise ValueError("Constitutive constants (c11, lam, mu) must be present on `op` or passed explicitly.")

    fx_c = (fixed_x_nodes, fixed_x_nodes, fixed_x_nodes) if fixed_x_comp is None else fixed_x_comp
    fy_c = (fixed_y_nodes, fixed_y_nodes, fixed_y_nodes) if fixed_y_comp is None else fixed_y_comp
    fz_c = (fixed_z_nodes, fixed_z_nodes, fixed_z_nodes) if fixed_z_comp is None else fixed_z_comp

    Mx_s = np.stack(op.Mx, axis=0)
    Dx_s = np.stack(op.Dx, axis=0)
    Sx_s = np.stack(op.Sx, axis=0)
    My_s = np.stack(op.My, axis=0)
    Dy_s = np.stack(op.Dy, axis=0)
    Sy_s = np.stack(op.Sy, axis=0)
    Mz_s = np.stack(op.Mz, axis=0)
    Dz_s = np.stack(op.Dz, axis=0)
    Sz_s = np.stack(op.Sz, axis=0)

    nnx, nny, nnz = Mx_s.shape[1], My_s.shape[1], Mz_s.shape[1]
    nx_el, nz_el = max(nnx - 1, 1), max(nnz - 1, 1)
    max_modes_eff = (
        max(int(max_modes), min(24, nx_el + nz_el))
        if (inn_enhanced and adaptive_mode_cap)
        else max(1, int(max_modes))
    )

    fx_l, fy_l, fz_l = decompose_load_vector_3d(f_glob, nnx, nny, nnz, tol=load_svd_tol)
    r_f = fx_l.shape[0]
    if float(np.linalg.norm(f_glob)) <= 1e-30:
        return PGDSolution3D(
            X_modes=np.zeros((1, 3, nnx), dtype=np.float64),
            Y_modes=np.zeros((1, 3, nny), dtype=np.float64),
            Z_modes=np.zeros((1, 3, nnz), dtype=np.float64),
            compliance_Nmm=0.0,
            energy_history=[0.0],
            n_modes=0,
            cp_rel_err=op.cp_rel_err,
            effective_cp_rank=op.effective_rank or op.R,
            elapsed_s=float(time.perf_counter() - t0),
            inn_enhanced=inn_enhanced,
        )

    rng = np.random.default_rng(seed)
    r_op = Mx_s.shape[0]
    Dx_t_s = np.ascontiguousarray(np.swapaxes(Dx_s, 1, 2))
    Dy_t_s = np.ascontiguousarray(np.swapaxes(Dy_s, 1, 2))
    Dz_t_s = np.ascontiguousarray(np.swapaxes(Dz_s, 1, 2))

    # Precomputed 1D mode-operator caches: eliminate O(M^2 * R * n^2) dense Bk reassembly!
    MxX_c = np.zeros((max_modes_eff, 3, r_op, nnx), dtype=np.float64)
    DxX_c = np.zeros((max_modes_eff, 3, r_op, nnx), dtype=np.float64)
    DxTX_c = np.zeros((max_modes_eff, 3, r_op, nnx), dtype=np.float64)
    SxX_c = np.zeros((max_modes_eff, 3, r_op, nnx), dtype=np.float64)

    MyY_c = np.zeros((max_modes_eff, 3, r_op, nny), dtype=np.float64)
    DyY_c = np.zeros((max_modes_eff, 3, r_op, nny), dtype=np.float64)
    DyTY_c = np.zeros((max_modes_eff, 3, r_op, nny), dtype=np.float64)
    SyY_c = np.zeros((max_modes_eff, 3, r_op, nny), dtype=np.float64)

    MzZ_c = np.zeros((max_modes_eff, 3, r_op, nnz), dtype=np.float64)
    DzZ_c = np.zeros((max_modes_eff, 3, r_op, nnz), dtype=np.float64)
    DzTZ_c = np.zeros((max_modes_eff, 3, r_op, nnz), dtype=np.float64)
    SzZ_c = np.zeros((max_modes_eff, 3, r_op, nnz), dtype=np.float64)

    Xs: list[np.ndarray] = []
    Ys: list[np.ndarray] = []
    Zs: list[np.ndarray] = []
    Xs_w: list[np.ndarray] = []
    energy_history: list[float] = []
    g_cache = np.zeros((3 * max_modes_eff, 3 * max_modes_eff), dtype=np.float64)
    rhs_blocks = np.zeros((max_modes_eff, 3), dtype=np.float64)
    g_scalar = np.zeros((max_modes_eff, max_modes_eff), dtype=np.float64)
    rhs_scalar = np.zeros(max_modes_eff, dtype=np.float64)
    alpha_cur = np.zeros(0, dtype=np.float64)
    alpha_w = np.zeros((0, 3), dtype=np.float64)
    prev_c = 0.0
    consec_conv = 0
    backfit_accepted = 0

    def _store_mode_cache(k: int, Xk: np.ndarray, Yk: np.ndarray, Zk: np.ndarray) -> None:
        for a in range(3):
            xa, ya, za = Xk[a], Yk[a], Zk[a]
            MxX_c[k, a] = Mx_s @ xa
            DxX_c[k, a] = Dx_s @ xa
            DxTX_c[k, a] = Dx_t_s @ xa
            SxX_c[k, a] = Sx_s @ xa
            MyY_c[k, a] = My_s @ ya
            DyY_c[k, a] = Dy_s @ ya
            DyTY_c[k, a] = Dy_t_s @ ya
            SyY_c[k, a] = Sy_s @ ya
            MzZ_c[k, a] = Mz_s @ za
            DzZ_c[k, a] = Dz_s @ za
            DzTZ_c[k, a] = Dz_t_s @ za
            SzZ_c[k, a] = Sz_s @ za

    def _overlap_axis(
        V: np.ndarray,
        M_c: np.ndarray,
        D_c: np.ndarray,
        DT_c: np.ndarray,
        S_c: np.ndarray,
        m_cur: int,
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], list[list[np.ndarray]], list[list[np.ndarray]]]:
        nn = V.shape[1]
        m_ab = [[np.empty(0) for _ in range(3)] for _ in range(3)]
        d_ab = [[np.empty(0) for _ in range(3)] for _ in range(3)]
        dt_ab = [[np.empty(0) for _ in range(3)] for _ in range(3)]
        s_ab = [[np.empty(0) for _ in range(3)] for _ in range(3)]
        mr = m_cur * r_op
        for b in range(3):
            mb = M_c[:m_cur, b].reshape(mr, nn)
            db = D_c[:m_cur, b].reshape(mr, nn)
            dtb = DT_c[:m_cur, b].reshape(mr, nn)
            sb = S_c[:m_cur, b].reshape(mr, nn)
            for a in range(3):
                va = V[a]
                m_ab[a][b] = (mb @ va).reshape(m_cur, r_op)
                d_ab[a][b] = (db @ va).reshape(m_cur, r_op)
                dt_ab[a][b] = (dtb @ va).reshape(m_cur, r_op)
                s_ab[a][b] = (sb @ va).reshape(m_cur, r_op)
        return m_ab, d_ab, dt_ab, s_ab

    def _update_gram_row(i_idx: int, Xi: np.ndarray, Yi: np.ndarray, Zi: np.ndarray, m_cur: int) -> None:
        mx, dx, dxT, sx = _overlap_axis(Xi, MxX_c, DxX_c, DxTX_c, SxX_c, m_cur)
        my, dy, dyT, sy = _overlap_axis(Yi, MyY_c, DyY_c, DyTY_c, SyY_c, m_cur)
        mz, dz, dzT, sz = _overlap_axis(Zi, MzZ_c, DzZ_c, DzTZ_c, SzZ_c, m_cur)

        B = np.empty((m_cur, 3, 3), dtype=np.float64)
        B[:, 0, 0] = np.sum(c11_v * sx[0][0] * my[0][0] * mz[0][0] + mu_v * mx[0][0] * sy[0][0] * mz[0][0] + mu_v * mx[0][0] * my[0][0] * sz[0][0], axis=1)
        B[:, 1, 1] = np.sum(mu_v * sx[1][1] * my[1][1] * mz[1][1] + c11_v * mx[1][1] * sy[1][1] * mz[1][1] + mu_v * mx[1][1] * my[1][1] * sz[1][1], axis=1)
        B[:, 2, 2] = np.sum(mu_v * sx[2][2] * my[2][2] * mz[2][2] + mu_v * mx[2][2] * sy[2][2] * mz[2][2] + c11_v * mx[2][2] * my[2][2] * sz[2][2], axis=1)
        B[:, 0, 1] = np.sum((lam_v * dxT[0][1] * dy[0][1] + mu_v * dx[0][1] * dyT[0][1]) * mz[0][1], axis=1)
        B[:, 1, 0] = np.sum((lam_v * dx[1][0] * dyT[1][0] + mu_v * dxT[1][0] * dy[1][0]) * mz[1][0], axis=1)
        B[:, 0, 2] = np.sum((lam_v * dxT[0][2] * dz[0][2] + mu_v * dx[0][2] * dzT[0][2]) * my[0][2], axis=1)
        B[:, 2, 0] = np.sum((lam_v * dx[2][0] * dzT[2][0] + mu_v * dxT[2][0] * dz[2][0]) * my[2][0], axis=1)
        B[:, 1, 2] = np.sum((lam_v * dyT[1][2] * dz[1][2] + mu_v * dy[1][2] * dzT[1][2]) * mx[1][2], axis=1)
        B[:, 2, 1] = np.sum((lam_v * dy[2][1] * dzT[2][1] + mu_v * dyT[2][1] * dz[2][1]) * mx[2][1], axis=1)

        if penalty_bcs:
            for p in penalty_bcs:
                c = p.comp
                xc = Xi[c] * p.wx
                yc = Yi[c] * p.wy
                zc = Zi[c] * p.wz
                for j in range(m_cur):
                    B[j, c, c] += p.gamma * float(xc @ Xs[j][c]) * float(yc @ Ys[j][c]) * float(zc @ Zs[j][c])

        if inn_enhanced:
            s_i = slice(3 * i_idx, 3 * i_idx + 3)
            # B has shape (m_cur, a=row_i, b=col_j); reorder to (a, m_cur*b) = (3, 3*m_cur)
            b_flat = np.transpose(B, (1, 0, 2)).reshape(3, 3 * m_cur)
            g_cache[s_i, : 3 * m_cur] = b_flat
            g_cache[: 3 * m_cur, s_i] = b_flat.T
        else:
            vals = np.sum(B, axis=(1, 2))
            g_scalar[i_idx, :m_cur] = vals
            g_scalar[:m_cur, i_idx] = vals

    def _solve_reg(A: np.ndarray, b: np.ndarray) -> np.ndarray:
        diag_mean = max(float(np.mean(np.abs(np.diag(A)))), 1e-12)
        a_reg = A + (1e-13 * diag_mean) * np.eye(A.shape[0], dtype=np.float64)
        try:
            return np.asarray(scipy_solve(a_reg, b, assume_a="sym", check_finite=False), dtype=np.float64)
        except np.linalg.LinAlgError:
            return np.linalg.solve(a_reg, b)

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

    def _unit_global(
        mat: np.ndarray,
        fix_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    ) -> np.ndarray:
        out = mat.copy()
        for a in range(3):
            for ni in fix_comp[a]:
                out[a, int(ni)] = 0.0
        nrm = float(np.linalg.norm(out))
        if nrm > 1e-15:
            out /= nrm
        return out

    def _rhs_x(Y: np.ndarray, Z: np.ndarray, exclude_k: int = -1) -> np.ndarray:
        bx = np.zeros(3 * nnx, dtype=np.float64)
        for q in range(r_f):
            for a in range(3):
                bx[a * nnx : (a + 1) * nnx] += float(Y[a] @ fy_l[q, a]) * float(Z[a] @ fz_l[q, a]) * fx_l[q, a]
        m_cur = len(Xs)
        if m_cur == 0:
            return bx
        my, dy, dyT, sy = _overlap_axis(Y, MyY_c, DyY_c, DyTY_c, SyY_c, m_cur)
        mz, dz, dzT, sz = _overlap_axis(Z, MzZ_c, DzZ_c, DzTZ_c, SzZ_c, m_cur)
        aw = alpha_w
        if 0 <= exclude_k < m_cur:
            aw = alpha_w.copy()
            aw[exclude_k] = 0.0
        mr = m_cur * r_op
        s0, s1, s2 = slice(0, nnx), slice(nnx, 2 * nnx), slice(2 * nnx, 3 * nnx)
        # Diagonal blocks (a, a)
        bx[s0] -= (aw[:, 0:1] * (c11_v * my[0][0] * mz[0][0])).ravel() @ SxX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s0] -= (aw[:, 0:1] * (mu_v * (sy[0][0] * mz[0][0] + my[0][0] * sz[0][0]))).ravel() @ MxX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s1] -= (aw[:, 1:2] * (mu_v * my[1][1] * mz[1][1])).ravel() @ SxX_c[:m_cur, 1].reshape(mr, nnx)
        bx[s1] -= (aw[:, 1:2] * (c11_v * sy[1][1] * mz[1][1] + mu_v * my[1][1] * sz[1][1])).ravel() @ MxX_c[:m_cur, 1].reshape(mr, nnx)
        bx[s2] -= (aw[:, 2:3] * (mu_v * my[2][2] * mz[2][2])).ravel() @ SxX_c[:m_cur, 2].reshape(mr, nnx)
        bx[s2] -= (aw[:, 2:3] * (mu_v * sy[2][2] * mz[2][2] + c11_v * my[2][2] * sz[2][2])).ravel() @ MxX_c[:m_cur, 2].reshape(mr, nnx)
        # Off-diagonal blocks (a, b)
        bx[s0] -= (aw[:, 1:2] * (lam_v * dy[0][1] * mz[0][1])).ravel() @ DxTX_c[:m_cur, 1].reshape(mr, nnx)
        bx[s0] -= (aw[:, 1:2] * (mu_v * dyT[0][1] * mz[0][1])).ravel() @ DxX_c[:m_cur, 1].reshape(mr, nnx)
        bx[s1] -= (aw[:, 0:1] * (lam_v * dyT[1][0] * mz[1][0])).ravel() @ DxX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s1] -= (aw[:, 0:1] * (mu_v * dy[1][0] * mz[1][0])).ravel() @ DxTX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s0] -= (aw[:, 2:3] * (lam_v * my[0][2] * dz[0][2])).ravel() @ DxTX_c[:m_cur, 2].reshape(mr, nnx)
        bx[s0] -= (aw[:, 2:3] * (mu_v * my[0][2] * dzT[0][2])).ravel() @ DxX_c[:m_cur, 2].reshape(mr, nnx)
        bx[s2] -= (aw[:, 0:1] * (lam_v * my[2][0] * dzT[2][0])).ravel() @ DxX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s2] -= (aw[:, 0:1] * (mu_v * my[2][0] * dz[2][0])).ravel() @ DxTX_c[:m_cur, 0].reshape(mr, nnx)
        bx[s1] -= (aw[:, 2:3] * (lam_v * dyT[1][2] * dz[1][2] + mu_v * dy[1][2] * dzT[1][2])).ravel() @ MxX_c[:m_cur, 2].reshape(mr, nnx)
        bx[s2] -= (aw[:, 1:2] * (lam_v * dy[2][1] * dzT[2][1] + mu_v * dyT[2][1] * dz[2][1])).ravel() @ MxX_c[:m_cur, 1].reshape(mr, nnx)
        if penalty_bcs:
            for p in penalty_bcs:
                c = p.comp
                sl = slice(c * nnx, (c + 1) * nnx)
                yc = Y[c] * p.wy
                zc = Z[c] * p.wz
                for k in range(m_cur):
                    if k == exclude_k:
                        continue
                    s_val = p.gamma * float(yc @ Ys[k][c]) * float(zc @ Zs[k][c]) * float(aw[k, c])
                    if s_val != 0.0:
                        bx[sl] -= s_val * (p.wx * Xs[k][c])
        return bx

    def _rhs_y(X: np.ndarray, Z: np.ndarray, exclude_k: int = -1) -> np.ndarray:
        by = np.zeros(3 * nny, dtype=np.float64)
        for q in range(r_f):
            for a in range(3):
                by[a * nny : (a + 1) * nny] += float(X[a] @ fx_l[q, a]) * float(Z[a] @ fz_l[q, a]) * fy_l[q, a]
        m_cur = len(Xs)
        if m_cur == 0:
            return by
        mx, dx, dxT, sx = _overlap_axis(X, MxX_c, DxX_c, DxTX_c, SxX_c, m_cur)
        mz, dz, dzT, sz = _overlap_axis(Z, MzZ_c, DzZ_c, DzTZ_c, SzZ_c, m_cur)
        aw = alpha_w
        if 0 <= exclude_k < m_cur:
            aw = alpha_w.copy()
            aw[exclude_k] = 0.0
        mr = m_cur * r_op
        s0, s1, s2 = slice(0, nny), slice(nny, 2 * nny), slice(2 * nny, 3 * nny)
        by[s0] -= (aw[:, 0:1] * (mu_v * mx[0][0] * mz[0][0])).ravel() @ SyY_c[:m_cur, 0].reshape(mr, nny)
        by[s0] -= (aw[:, 0:1] * (c11_v * sx[0][0] * mz[0][0] + mu_v * mx[0][0] * sz[0][0])).ravel() @ MyY_c[:m_cur, 0].reshape(mr, nny)
        by[s1] -= (aw[:, 1:2] * (c11_v * mx[1][1] * mz[1][1])).ravel() @ SyY_c[:m_cur, 1].reshape(mr, nny)
        by[s1] -= (aw[:, 1:2] * (mu_v * sx[1][1] * mz[1][1] + mu_v * mx[1][1] * sz[1][1])).ravel() @ MyY_c[:m_cur, 1].reshape(mr, nny)
        by[s2] -= (aw[:, 2:3] * (mu_v * mx[2][2] * mz[2][2])).ravel() @ SyY_c[:m_cur, 2].reshape(mr, nny)
        by[s2] -= (aw[:, 2:3] * (mu_v * sx[2][2] * mz[2][2] + c11_v * mx[2][2] * sz[2][2])).ravel() @ MyY_c[:m_cur, 2].reshape(mr, nny)
        by[s0] -= (aw[:, 1:2] * (lam_v * dxT[0][1] * mz[0][1])).ravel() @ DyY_c[:m_cur, 1].reshape(mr, nny)
        by[s0] -= (aw[:, 1:2] * (mu_v * dx[0][1] * mz[0][1])).ravel() @ DyTY_c[:m_cur, 1].reshape(mr, nny)
        by[s1] -= (aw[:, 0:1] * (lam_v * dx[1][0] * mz[1][0])).ravel() @ DyTY_c[:m_cur, 0].reshape(mr, nny)
        by[s1] -= (aw[:, 0:1] * (mu_v * dxT[1][0] * mz[1][0])).ravel() @ DyY_c[:m_cur, 0].reshape(mr, nny)
        by[s0] -= (aw[:, 2:3] * (lam_v * dxT[0][2] * dz[0][2] + mu_v * dx[0][2] * dzT[0][2])).ravel() @ MyY_c[:m_cur, 2].reshape(mr, nny)
        by[s2] -= (aw[:, 0:1] * (lam_v * dx[2][0] * dzT[2][0] + mu_v * dxT[2][0] * dz[2][0])).ravel() @ MyY_c[:m_cur, 0].reshape(mr, nny)
        by[s1] -= (aw[:, 2:3] * (lam_v * mx[1][2] * dz[1][2])).ravel() @ DyTY_c[:m_cur, 2].reshape(mr, nny)
        by[s1] -= (aw[:, 2:3] * (mu_v * mx[1][2] * dzT[1][2])).ravel() @ DyY_c[:m_cur, 2].reshape(mr, nny)
        by[s2] -= (aw[:, 1:2] * (lam_v * mx[2][1] * dzT[2][1])).ravel() @ DyY_c[:m_cur, 1].reshape(mr, nny)
        by[s2] -= (aw[:, 1:2] * (mu_v * mx[2][1] * dz[2][1])).ravel() @ DyTY_c[:m_cur, 1].reshape(mr, nny)
        if penalty_bcs:
            for p in penalty_bcs:
                c = p.comp
                sl = slice(c * nny, (c + 1) * nny)
                xc = X[c] * p.wx
                zc = Z[c] * p.wz
                for k in range(m_cur):
                    if k == exclude_k:
                        continue
                    s_val = p.gamma * float(xc @ Xs[k][c]) * float(zc @ Zs[k][c]) * float(aw[k, c])
                    if s_val != 0.0:
                        by[sl] -= s_val * (p.wy * Ys[k][c])
        return by

    def _rhs_z(X: np.ndarray, Y: np.ndarray, exclude_k: int = -1) -> np.ndarray:
        bz = np.zeros(3 * nnz, dtype=np.float64)
        for q in range(r_f):
            for a in range(3):
                bz[a * nnz : (a + 1) * nnz] += float(X[a] @ fx_l[q, a]) * float(Y[a] @ fy_l[q, a]) * fz_l[q, a]
        m_cur = len(Xs)
        if m_cur == 0:
            return bz
        mx, dx, dxT, sx = _overlap_axis(X, MxX_c, DxX_c, DxTX_c, SxX_c, m_cur)
        my, dy, dyT, sy = _overlap_axis(Y, MyY_c, DyY_c, DyTY_c, SyY_c, m_cur)
        aw = alpha_w
        if 0 <= exclude_k < m_cur:
            aw = alpha_w.copy()
            aw[exclude_k] = 0.0
        mr = m_cur * r_op
        s0, s1, s2 = slice(0, nnz), slice(nnz, 2 * nnz), slice(2 * nnz, 3 * nnz)
        bz[s0] -= (aw[:, 0:1] * (mu_v * mx[0][0] * my[0][0])).ravel() @ SzZ_c[:m_cur, 0].reshape(mr, nnz)
        bz[s0] -= (aw[:, 0:1] * (c11_v * sx[0][0] * my[0][0] + mu_v * mx[0][0] * sy[0][0])).ravel() @ MzZ_c[:m_cur, 0].reshape(mr, nnz)
        bz[s1] -= (aw[:, 1:2] * (mu_v * mx[1][1] * my[1][1])).ravel() @ SzZ_c[:m_cur, 1].reshape(mr, nnz)
        bz[s1] -= (aw[:, 1:2] * (mu_v * sx[1][1] * my[1][1] + c11_v * mx[1][1] * sy[1][1])).ravel() @ MzZ_c[:m_cur, 1].reshape(mr, nnz)
        bz[s2] -= (aw[:, 2:3] * (c11_v * mx[2][2] * my[2][2])).ravel() @ SzZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s2] -= (aw[:, 2:3] * (mu_v * sx[2][2] * my[2][2] + mu_v * mx[2][2] * sy[2][2])).ravel() @ MzZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s0] -= (aw[:, 1:2] * (lam_v * dxT[0][1] * dy[0][1] + mu_v * dx[0][1] * dyT[0][1])).ravel() @ MzZ_c[:m_cur, 1].reshape(mr, nnz)
        bz[s1] -= (aw[:, 0:1] * (lam_v * dx[1][0] * dyT[1][0] + mu_v * dxT[1][0] * dy[1][0])).ravel() @ MzZ_c[:m_cur, 0].reshape(mr, nnz)
        bz[s0] -= (aw[:, 2:3] * (lam_v * dxT[0][2] * my[0][2])).ravel() @ DzZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s0] -= (aw[:, 2:3] * (mu_v * dx[0][2] * my[0][2])).ravel() @ DzTZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s2] -= (aw[:, 0:1] * (lam_v * dx[2][0] * my[2][0])).ravel() @ DzTZ_c[:m_cur, 0].reshape(mr, nnz)
        bz[s2] -= (aw[:, 0:1] * (mu_v * dxT[2][0] * my[2][0])).ravel() @ DzZ_c[:m_cur, 0].reshape(mr, nnz)
        bz[s1] -= (aw[:, 2:3] * (lam_v * mx[1][2] * dyT[1][2])).ravel() @ DzZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s1] -= (aw[:, 2:3] * (mu_v * mx[1][2] * dy[1][2])).ravel() @ DzTZ_c[:m_cur, 2].reshape(mr, nnz)
        bz[s2] -= (aw[:, 1:2] * (lam_v * mx[2][1] * dy[2][1])).ravel() @ DzTZ_c[:m_cur, 1].reshape(mr, nnz)
        bz[s2] -= (aw[:, 1:2] * (mu_v * mx[2][1] * dyT[2][1])).ravel() @ DzZ_c[:m_cur, 1].reshape(mr, nnz)
        if penalty_bcs:
            for p in penalty_bcs:
                c = p.comp
                sl = slice(c * nnz, (c + 1) * nnz)
                xc = X[c] * p.wx
                yc = Y[c] * p.wy
                for k in range(m_cur):
                    if k == exclude_k:
                        continue
                    s_val = p.gamma * float(xc @ Xs[k][c]) * float(yc @ Ys[k][c]) * float(aw[k, c])
                    if s_val != 0.0:
                        bz[sl] -= s_val * (p.wz * Zs[k][c])
        return bz

    def _mode_rhs_vec(Xm: np.ndarray, Ym: np.ndarray, Zm: np.ndarray) -> np.ndarray:
        rv = np.zeros(3, dtype=np.float64)
        for a in range(3):
            val = 0.0
            for q in range(r_f):
                val += float(Xm[a] @ fx_l[q, a]) * float(Ym[a] @ fy_l[q, a]) * float(Zm[a] @ fz_l[q, a])
            rv[a] = val
        return rv

    def _solve_galerkin_3x3(m_cur: int) -> tuple[np.ndarray, float]:
        dim = 3 * m_cur
        g_sub = g_cache[:dim, :dim]
        g_sym = 0.5 * (g_sub + g_sub.T)
        r_sub = rhs_blocks[:m_cur].ravel()
        d = np.sqrt(np.maximum(np.diag(g_sym), 1e-30))
        g_n = g_sym / np.outer(d, d)
        g_n[np.diag_indices(dim)] += 1e-11
        alpha_n, *_ = np.linalg.lstsq(g_n, r_sub / d, rcond=1e-9)
        alpha_vec = alpha_n / d
        # Exact variational objective -2 * Pi(u) = 2 * alpha^T r - alpha^T G alpha
        e_var = float(2.0 * (alpha_vec @ r_sub) - alpha_vec @ (g_sym @ alpha_vec))
        return alpha_vec.reshape(m_cur, 3), e_var

    def _solve_galerkin_scalar(m_cur: int) -> tuple[np.ndarray, float]:
        g_sub = g_scalar[:m_cur, :m_cur]
        g_sym = 0.5 * (g_sub + g_sub.T)
        r_sub = rhs_scalar[:m_cur]
        ridge = 1e-13 * max(float(np.trace(g_sym)) / m_cur, 1e-12)
        alpha_s = np.linalg.solve(g_sym + ridge * np.eye(m_cur, dtype=np.float64), r_sub)
        e_var = float(2.0 * (alpha_s @ r_sub) - alpha_s @ (g_sym @ alpha_s))
        return alpha_s, e_var

    # Optional warm-start from previous TO iteration's separated PGD modes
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
            k_keep = min(m0, max(1, max_modes_eff - 4))
            m_norms = np.array(
                [
                    float(np.linalg.norm(x_p[i]) * np.linalg.norm(y_p[i]) * np.linalg.norm(z_p[i]))
                    for i in range(m0)
                ],
                dtype=np.float64,
            )
            order = [int(i) for i in np.argsort(-m_norms) if np.isfinite(m_norms[i]) and m_norms[i] > 1e-30][:k_keep]
            for i_w in order:
                Xw = _unit_rows_comp(x_p[i_w], fx_c) if inn_enhanced else _unit_global(x_p[i_w], fx_c)
                Yw = _unit_rows_comp(y_p[i_w], fy_c)
                Zw = _unit_rows_comp(z_p[i_w], fz_c)
                idx_w = len(Xs)
                Xs.append(Xw)
                Ys.append(Yw)
                Zs.append(Zw)
                _store_mode_cache(idx_w, Xw, Yw, Zw)
                if inn_enhanced:
                    rhs_blocks[idx_w] = _mode_rhs_vec(Xw, Yw, Zw)
                else:
                    rhs_scalar[idx_w] = float(np.sum(_mode_rhs_vec(Xw, Yw, Zw)))
                _update_gram_row(idx_w, Xw, Yw, Zw, idx_w + 1)
            if Xs:
                m_w = len(Xs)
                if inn_enhanced:
                    alpha_mat, c_w = _solve_galerkin_3x3(m_w)
                    alpha_cur = alpha_mat
                    alpha_w = alpha_mat
                    Xs_w = [Xs[i] * alpha_mat[i, :, None] for i in range(m_w)]
                else:
                    alpha_s, c_w = _solve_galerkin_scalar(m_w)
                    alpha_cur = alpha_s
                    alpha_w = np.repeat(alpha_s[:, None], 3, axis=1)
                    Xs_w = [Xs[i] * float(alpha_s[i]) for i in range(m_w)]
                if np.isfinite(c_w) and c_w > 0.0:
                    prev_c = c_w
                    energy_history.append(c_w)
                else:
                    Xs.clear()
                    Ys.clear()
                    Zs.clear()
                    Xs_w.clear()
                    alpha_cur = np.zeros(0, dtype=np.float64)
                    alpha_w = np.zeros((0, 3), dtype=np.float64)

    m_start = len(Xs)
    for m in range(m_start, max_modes_eff):
        if m == 0:
            Y = np.ones((3, nny), dtype=np.float64)
            Y[1] = np.linspace(-1.0, 1.0, nny)
            Z = np.ones((3, nnz), dtype=np.float64)
            Z[0] = np.linspace(-1.0, 1.0, nnz)
        elif inn_enhanced and m in (1, 2, 3):
            ys_n = np.linspace(-1.0, 1.0, nny)
            zs_n = np.linspace(-1.0, 1.0, nnz)
            if m == 1:
                Y = np.vstack([ys_n, np.cos(0.5 * np.pi * ys_n), np.ones(nny)])
                Z = np.vstack([np.ones(nnz), zs_n, np.cos(0.5 * np.pi * zs_n)])
            elif m == 2:
                Y = np.vstack([np.cos(0.5 * np.pi * ys_n), ys_n, np.sin(np.pi * ys_n)])
                Z = np.vstack([np.sin(np.pi * zs_n), np.ones(nnz), zs_n])
            else:
                Y = np.vstack([np.sin(np.pi * ys_n), np.cos(np.pi * ys_n), ys_n])
                Z = np.vstack([np.cos(np.pi * zs_n), np.sin(np.pi * zs_n), np.ones(nnz)])
        else:
            Y = rng.standard_normal((3, nny))
            Z = rng.standard_normal((3, nnz))
        Y = _unit_rows_comp(Y, fy_c)
        Z = _unit_rows_comp(Z, fz_c)
        X = np.zeros((3, nnx), dtype=np.float64)

        for _ in range(max(1, int(n_als))):
            Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, Y, Z, Y, Z, Dx_t=Dx_t_s)
            if penalty_bcs:
                _add_penalty_X(Ax, nnx, penalty_bcs, Y, Z, Y, Z)
            bx = _rhs_x(Y, Z)
            _apply_1d_dirichlet_comp(Ax, bx, nnx, fx_c)
            X = _solve_reg(Ax, bx).reshape(3, nnx)
            for a in range(3):
                for ni in fx_c[a]:
                    X[a, int(ni)] = 0.0

            X_unit = _unit_rows_comp(X, fx_c)
            Ay = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X_unit, Z, X_unit, Z, Dy_t=Dy_t_s)
            if penalty_bcs:
                _add_penalty_Y(Ay, nny, penalty_bcs, X_unit, Z, X_unit, Z)
            by = _rhs_y(X_unit, Z)
            _apply_1d_dirichlet_comp(Ay, by, nny, fy_c)
            Y = _unit_rows_comp(_solve_reg(Ay, by).reshape(3, nny), fy_c)

            Az = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X_unit, Y, X_unit, Y, Dz_t=Dz_t_s)
            if penalty_bcs:
                _add_penalty_Z(Az, nnz, penalty_bcs, X_unit, Y, X_unit, Y)
            bz = _rhs_z(X_unit, Y)
            _apply_1d_dirichlet_comp(Az, bz, nnz, fz_c)
            Z = _unit_rows_comp(_solve_reg(Az, bz).reshape(3, nnz), fz_c)

        Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, Y, Z, Y, Z, Dx_t=Dx_t_s)
        if penalty_bcs:
            _add_penalty_X(Ax, nnx, penalty_bcs, Y, Z, Y, Z)
        bx = _rhs_x(Y, Z)
        _apply_1d_dirichlet_comp(Ax, bx, nnx, fx_c)
        X = _solve_reg(Ax, bx).reshape(3, nnx)
        X_s = _unit_rows_comp(X, fx_c) if inn_enhanced else _unit_global(X, fx_c)

        Xs.append(X_s)
        Ys.append(Y)
        Zs.append(Z)
        m_cur = len(Xs)
        i_last = m_cur - 1
        _store_mode_cache(i_last, X_s, Y, Z)

        if inn_enhanced:
            rhs_blocks[i_last] = _mode_rhs_vec(X_s, Y, Z)
            _update_gram_row(i_last, X_s, Y, Z, m_cur)
            alpha_mat, c_pgd = _solve_galerkin_3x3(m_cur)
            alpha_cur = alpha_mat
            alpha_w = alpha_mat
            Xs_w = [Xs[i] * alpha_mat[i, :, None] for i in range(m_cur)]
        else:
            rhs_scalar[i_last] = float(np.sum(_mode_rhs_vec(X_s, Y, Z)))
            _update_gram_row(i_last, X_s, Y, Z, m_cur)
            alpha_s, c_pgd = _solve_galerkin_scalar(m_cur)
            alpha_cur = alpha_s
            alpha_w = np.repeat(alpha_s[:, None], 3, axis=1)
            Xs_w = [Xs[i] * float(alpha_s[i]) for i in range(m_cur)]

        energy_history.append(c_pgd)
        rel_inc = abs(c_pgd - prev_c) / max(abs(c_pgd), 1e-18)
        if inn_enhanced:
            if m >= 3 and rel_inc < pgd_tol:
                consec_conv += 1
                if consec_conv >= 2:
                    break
            else:
                consec_conv = 0
        else:
            if m >= 2 and rel_inc < pgd_tol:
                break
        prev_c = c_pgd

    m_tot = len(Xs)
    # Configurable PGD-Refined Back-Fitting re-sweep guarded by strict variational monotonicity
    if inn_enhanced and m_tot >= 2 and backfit_passes > 0 and backfit_top_k > 0:
        old_e = float(energy_history[-1])
        for _pass in range(int(backfit_passes)):
            mode_energy = np.array(
                [abs(float(alpha_cur[k] @ rhs_blocks[k])) for k in range(m_tot)],
                dtype=np.float64,
            )
            top_ids = [int(k) for k in np.argsort(-mode_energy)[: min(int(backfit_top_k), m_tot)]]
            pass_accepted = 0
            for k in top_ids:
                X_old, Y_old, Z_old = Xs[k], Ys[k], Zs[k]
                rhs_old = rhs_blocks[k].copy()
                s_k = slice(3 * k, 3 * k + 3)
                g_row_old = g_cache[s_k, : 3 * m_tot].copy()
                g_col_old = g_cache[: 3 * m_tot, s_k].copy()

                Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, Y_old, Z_old, Y_old, Z_old, Dx_t=Dx_t_s)
                if penalty_bcs:
                    _add_penalty_X(Ax, nnx, penalty_bcs, Y_old, Z_old, Y_old, Z_old)
                bx = _rhs_x(Y_old, Z_old, exclude_k=k)
                _apply_1d_dirichlet_comp(Ax, bx, nnx, fx_c)
                X_try = _unit_rows_comp(_solve_reg(Ax, bx).reshape(3, nnx), fx_c)

                Ay = _assemble_block_Y(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X_try, Z_old, X_try, Z_old, Dy_t=Dy_t_s)
                if penalty_bcs:
                    _add_penalty_Y(Ay, nny, penalty_bcs, X_try, Z_old, X_try, Z_old)
                by = _rhs_y(X_try, Z_old, exclude_k=k)
                _apply_1d_dirichlet_comp(Ay, by, nny, fy_c)
                Y_try = _unit_rows_comp(_solve_reg(Ay, by).reshape(3, nny), fy_c)

                Az = _assemble_block_Z(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X_try, Y_try, X_try, Y_try, Dz_t=Dz_t_s)
                if penalty_bcs:
                    _add_penalty_Z(Az, nnz, penalty_bcs, X_try, Y_try, X_try, Y_try)
                bz = _rhs_z(X_try, Y_try, exclude_k=k)
                _apply_1d_dirichlet_comp(Az, bz, nnz, fz_c)
                Z_try = _unit_rows_comp(_solve_reg(Az, bz).reshape(3, nnz), fz_c)

                Ax = _assemble_block_X(c11_v, lam_v, mu_v, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, Y_try, Z_try, Y_try, Z_try, Dx_t=Dx_t_s)
                if penalty_bcs:
                    _add_penalty_X(Ax, nnx, penalty_bcs, Y_try, Z_try, Y_try, Z_try)
                bx = _rhs_x(Y_try, Z_try, exclude_k=k)
                _apply_1d_dirichlet_comp(Ax, bx, nnx, fx_c)
                X_try = _unit_rows_comp(_solve_reg(Ax, bx).reshape(3, nnx), fx_c)

                Xs[k], Ys[k], Zs[k] = X_try, Y_try, Z_try
                _store_mode_cache(k, X_try, Y_try, Z_try)
                rhs_blocks[k] = _mode_rhs_vec(X_try, Y_try, Z_try)
                _update_gram_row(k, X_try, Y_try, Z_try, m_tot)
                alpha_try, e_try = _solve_galerkin_3x3(m_tot)
                if np.isfinite(e_try) and e_try >= old_e:
                    old_e = e_try
                    alpha_cur = alpha_try
                    alpha_w = alpha_try
                    Xs_w = [Xs[i] * alpha_try[i, :, None] for i in range(m_tot)]
                    backfit_accepted += 1
                    pass_accepted += 1
                else:
                    Xs[k], Ys[k], Zs[k] = X_old, Y_old, Z_old
                    _store_mode_cache(k, X_old, Y_old, Z_old)
                    rhs_blocks[k] = rhs_old
                    g_cache[s_k, : 3 * m_tot] = g_row_old
                    g_cache[: 3 * m_tot, s_k] = g_col_old
            if pass_accepted == 0:
                break
        if backfit_accepted > 0:
            energy_history[-1] = old_e

    x_out = np.stack(Xs_w, axis=0)
    y_out = np.stack(Ys, axis=0)
    z_out = np.stack(Zs, axis=0)
    return PGDSolution3D(
        X_modes=x_out,
        Y_modes=y_out,
        Z_modes=z_out,
        compliance_Nmm=float(energy_history[-1]),
        energy_history=energy_history,
        n_modes=m_tot,
        cp_rel_err=float(op.cp_rel_err),
        effective_cp_rank=int(op.effective_rank or op.R),
        elapsed_s=float(time.perf_counter() - t0),
        inn_enhanced=inn_enhanced,
        backfit_accepted=backfit_accepted,
    )


def solve_pgd_separated_3d(
    op: SeparatedOperator3D,
    f_glob: np.ndarray,
    *,
    c11: float | None = None,
    lam: float | None = None,
    mu: float | None = None,
    n_modes: int = 12,
    n_als: int = 5,
    pgd_tol: float = 1e-5,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    fixed_x_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    fixed_y_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    fixed_z_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    penalty_bcs: Sequence[SeparatedPenaltyBC] = (),
    load_svd_tol: float = 1e-12,
    seed: int = 7,
    inn_enhanced: bool = True,
) -> PGDSolution3D:
    """Backward-compatible wrapper dispatching to ``solve_pure_pgd_als``."""
    return solve_pure_pgd_als(
        op,
        f_glob,
        c11=c11,
        lam=lam,
        mu=mu,
        max_modes=n_modes,
        n_als=n_als,
        pgd_tol=pgd_tol,
        fixed_x_nodes=fixed_x_nodes,
        fixed_y_nodes=fixed_y_nodes,
        fixed_z_nodes=fixed_z_nodes,
        fixed_x_comp=fixed_x_comp,
        fixed_y_comp=fixed_y_comp,
        fixed_z_comp=fixed_z_comp,
        penalty_bcs=penalty_bcs,
        load_svd_tol=load_svd_tol,
        seed=seed,
        inn_enhanced=inn_enhanced,
    )


class CHiDeNNTDSolver3D:
    """Authentic Data-Free 3D C-HiDeNN-TD elasticity solver (Li et al. 2023).

    Zero 3D global stiffness matrix assembly; exact Kronecker equivalence with 3D H8 FEM
    when `use_chidenn_x=False`.
    """

    def __init__(
        self,
        nx: int = 24,
        ny: int = 6,
        nz: int = 6,
        Lx: float = 600.0,
        Ly: float = 120.0,
        Lz: float = 120.0,
        E0: float = 70000.0,
        nu: float = 0.33,
        use_chidenn_x: bool = True,
        use_chidenn: bool | None = None,
        p_order: int = 2,
        s_patch: int = 1,
        a_dilation: float = 2.5,
        hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
        reduced_volumetric: bool = False,
        material_aware_mask: np.ndarray | None = None,
    ) -> None:
        if hex_formulation not in ("standard", "b_bar", "q1m6"):
            raise ValueError(
                f"hex_formulation must be one of ('standard', 'b_bar', 'q1m6'), got {hex_formulation!r}."
            )
        self.hex_formulation: Literal["standard", "b_bar", "q1m6"] = hex_formulation
        self.reduced_volumetric: bool = bool(reduced_volumetric)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.nnx, self.nny, self.nnz = nx + 1, ny + 1, nz + 1
        self.n_nodes = self.nnx * self.nny * self.nnz
        self.n_elems = nx * ny * nz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.E0, self.nu = E0, nu
        self.lam_unit = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.mu_unit = 0.5 / (1.0 + nu)
        self.c11_unit = self.lam_unit + 2.0 * self.mu_unit
        self.s_patch = int(s_patch)

        if use_chidenn is True:
            cx, cy, cz = (nx >= 2), (ny >= 2), (nz >= 2)
        elif use_chidenn is False:
            cx, cy, cz = False, False, False
        else:
            cx, cy, cz = bool(use_chidenn_x), False, False
        self.use_chidenn = use_chidenn
        self.use_chidenn_axes = (cx, cy, cz)

        self.bx = build_1d_element_basis(
            nx, Lx, use_chidenn=cx, p_order=p_order, s_patch=s_patch, a_dilation=a_dilation
        )
        self.by = build_1d_element_basis(
            ny, Ly, use_chidenn=cy, p_order=p_order, s_patch=s_patch, a_dilation=a_dilation
        )
        self.bz = build_1d_element_basis(
            nz, Lz, use_chidenn=cz, p_order=p_order, s_patch=s_patch, a_dilation=a_dilation
        )
        self.xs = self.bx["xs"]
        self.ys = self.by["xs"] - 0.5 * Ly
        self.zs = self.bz["xs"] - 0.5 * Lz

        # Cached transpose derivative blocks & flat gather/scatter node indices
        self._dx_t = np.swapaxes(self.bx["De"], 1, 2)
        self._dy_t = np.swapaxes(self.by["De"], 1, 2)
        self._dz_t = np.swapaxes(self.bz["De"], 1, 2)
        self._dx1_t = np.swapaxes(self.bx["De_1pt"], 1, 2)
        self._dy1_t = np.swapaxes(self.by["De_1pt"], 1, 2)
        self._dz1_t = np.swapaxes(self.bz["De_1pt"], 1, 2)
        ix = self.bx["elem_nodes"]
        iy = self.by["elem_nodes"]
        iz = self.bz["elem_nodes"]
        self._ix = ix
        self._iy = iy
        self._iz = iz
        node_ids = (
            ix[:, None, None, :, None, None].astype(np.int64) * (self.nny * self.nnz)
            + iy[None, :, None, None, :, None].astype(np.int64) * self.nnz
            + iz[None, None, :, None, None, :].astype(np.int64)
        )
        self._node_ids_flat = node_ids.ravel()

        # Precompute exact 24x24 unit H8 element matrix when convolution patches are disabled
        self._ke_h8_24: np.ndarray | None = None
        self._edofs_h8: np.ndarray | None = None
        if not any(self.use_chidenn_axes):
            if self.hex_formulation in ("b_bar", "q1m6"):
                from wht_hto.geometry.mesh_model import (
                    unit_h8_b_bar_stiffness_and_stress,
                    unit_h8_q1m6_stiffness_and_stress,
                )

                dx_e, dy_e, dz_e = Lx / nx, Ly / ny, Lz / nz
                if self.hex_formulation == "b_bar":
                    ke_ccw, _, _ = unit_h8_b_bar_stiffness_and_stress(dx_e, dy_e, dz_e, 1.0, nu)
                else:
                    ke_ccw, _, _ = unit_h8_q1m6_stiffness_and_stress(dx_e, dy_e, dz_e, 1.0, nu)
                # Permute CCW H8 ordering to lexicographic 4*i + 2*j + k ordering
                node_perm = (0, 4, 3, 7, 1, 5, 2, 6)
                dof_perm = np.array([3 * p + c for p in node_perm for c in range(3)], dtype=np.int64)
                ke_lex = ke_ccw[np.ix_(dof_perm, dof_perm)]
                self._ke_h8_24 = 0.5 * (ke_lex + ke_lex.T)
            else:
                mx0, dx0, sx0 = self.bx["Me"][0], self.bx["De"][0], self.bx["Se"][0]
                my0, dy0, sy0 = self.by["Me"][0], self.by["De"][0], self.by["Se"][0]
                mz0, dz0, sz0 = self.bz["Me"][0], self.bz["De"][0], self.bz["Se"][0]
                ke = np.zeros((24, 24), dtype=np.float64)
                c11, lam, mu = self.c11_unit, self.lam_unit, self.mu_unit

                # Local node ordering (i, j, k) -> idx = 4*i + 2*j + k, dof = 3*idx + comp
                def _kron3(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
                    return np.kron(np.kron(A, B), C)

                k_smm = _kron3(sx0, my0, mz0)
                k_msm = _kron3(mx0, sy0, mz0)
                k_mms = _kron3(mx0, my0, sz0)
                d_01 = lam * _kron3(dx0.T, dy0, mz0) + mu * _kron3(dx0, dy0.T, mz0)
                d_02 = lam * _kron3(dx0.T, my0, dz0) + mu * _kron3(dx0, my0, dz0.T)
                d_12 = lam * _kron3(mx0, dy0.T, dz0) + mu * _kron3(mx0, dy0, dz0.T)
                ke[0::3, 0::3] = c11 * k_smm + mu * k_msm + mu * k_mms
                ke[1::3, 1::3] = mu * k_smm + c11 * k_msm + mu * k_mms
                ke[2::3, 2::3] = mu * k_smm + mu * k_msm + c11 * k_mms
                ke[0::3, 1::3] = d_01
                ke[1::3, 0::3] = d_01.T
                ke[0::3, 2::3] = d_02
                ke[2::3, 0::3] = d_02.T
                ke[1::3, 2::3] = d_12
                ke[2::3, 1::3] = d_12.T
                self._ke_h8_24 = 0.5 * (ke + ke.T)
            self._edofs_h8 = np.empty((self.n_elems, 24), dtype=np.int32)
            n_flat = node_ids.reshape(self.n_elems, 8)
            for a in range(8):
                self._edofs_h8[:, 3 * a + 0] = 3 * n_flat[:, a] + 0
                self._edofs_h8[:, 3 * a + 1] = 3 * n_flat[:, a] + 1
                self._edofs_h8[:, 3 * a + 2] = 3 * n_flat[:, a] + 2

        # Material-aware patch clipping: use local SPD H8/B-bar/Q1M6 on void & interface elements
        self._local_patch_mask: np.ndarray | None = None
        self._ke_local_24: np.ndarray | None = None
        self._edofs_h8_local: np.ndarray | None = None
        if material_aware_mask is not None and any(self.use_chidenn_axes):
            vm = np.asarray(material_aware_mask, dtype=bool).reshape(nx, ny, nz)
            local_m = vm.copy()
            pad = max(1, int(s_patch))
            for ox in range(-pad, pad + 1):
                for oy in range(-pad, pad + 1):
                    for oz in range(-pad, pad + 1):
                        if ox == 0 and oy == 0 and oz == 0:
                            continue
                        if abs(ox) + abs(oy) + abs(oz) > pad:
                            continue
                        sx_src = slice(max(0, -ox), nx - max(0, ox))
                        sx_dst = slice(max(0, ox), nx - max(0, -ox))
                        sy_src = slice(max(0, -oy), ny - max(0, oy))
                        sy_dst = slice(max(0, oy), ny - max(0, -oy))
                        sz_src = slice(max(0, -oz), nz - max(0, oz))
                        sz_dst = slice(max(0, oz), nz - max(0, -oz))
                        local_m[sx_dst, sy_dst, sz_dst] |= vm[sx_src, sy_src, sz_src]
            if bool(np.any(local_m)):
                from wht_hto.geometry.mesh_model import (
                    unit_h8_b_bar_stiffness_and_stress,
                    unit_h8_q1m6_stiffness_and_stress,
                )

                dx_e, dy_e, dz_e = Lx / nx, Ly / ny, Lz / nz
                if self.reduced_volumetric or self.hex_formulation == "b_bar":
                    ke_ccw, _, _ = unit_h8_b_bar_stiffness_and_stress(dx_e, dy_e, dz_e, 1.0, nu)
                else:
                    ke_ccw, _, _ = unit_h8_q1m6_stiffness_and_stress(dx_e, dy_e, dz_e, 1.0, nu)
                node_perm = (0, 4, 3, 7, 1, 5, 2, 6)
                dof_perm = np.array([3 * p + c for p in node_perm for c in range(3)], dtype=np.int64)
                ke_lex = ke_ccw[np.ix_(dof_perm, dof_perm)]
                self._ke_local_24 = 0.5 * (ke_lex + ke_lex.T)
                self._local_patch_mask = local_m
                ii_l = np.arange(nx, dtype=np.int32)[:, None, None]
                jj_l = np.arange(ny, dtype=np.int32)[None, :, None]
                kk_l = np.arange(nz, dtype=np.int32)[None, None, :]
                c_nodes = np.stack(
                    [
                        ((ii_l + di) * self.nny + (jj_l + dj)) * self.nnz + (kk_l + dk)
                        for di in (0, 1)
                        for dj in (0, 1)
                        for dk in (0, 1)
                    ],
                    axis=-1,
                ).reshape(self.n_elems, 8)
                edofs_loc = np.empty((self.n_elems, 24), dtype=np.int32)
                for a in range(8):
                    edofs_loc[:, 3 * a + 0] = 3 * c_nodes[:, a] + 0
                    edofs_loc[:, 3 * a + 1] = 3 * c_nodes[:, a] + 1
                    edofs_loc[:, 3 * a + 2] = 3 * c_nodes[:, a] + 2
                self._edofs_h8_local = edofs_loc

    @staticmethod
    def _assemble_1d(
        basis: dict[str, np.ndarray], weights: np.ndarray, *, reduced_1pt: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_nodes = len(basis["xs"])
        M = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        D = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        S = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        enodes = basis["elem_nodes"]
        n_act = basis["elem_n_act"]
        key_sfx = "_1pt" if reduced_1pt else ""
        Me, De, Se = basis[f"Me{key_sfx}"], basis[f"De{key_sfx}"], basis[f"Se{key_sfx}"]
        w_arr = np.asarray(weights, dtype=np.float64)
        # Fast vectorized path when all elements share the same active node count (e.g. standard H8).
        if enodes.shape[0] > 0 and bool(np.all(n_act == n_act[0])):
            m_act = int(n_act[0])
            idx = enodes[:, :m_act]
            rr = np.repeat(idx, m_act, axis=1).ravel()
            cc = np.tile(idx, (1, m_act)).ravel()
            np.add.at(M, (rr, cc), (w_arr[:, None, None] * Me[:, :m_act, :m_act]).ravel())
            np.add.at(D, (rr, cc), (w_arr[:, None, None] * De[:, :m_act, :m_act]).ravel())
            np.add.at(S, (rr, cc), (w_arr[:, None, None] * Se[:, :m_act, :m_act]).ravel())
            return M, D, S
        for e, w in enumerate(w_arr):
            if abs(w) < 1e-18:
                continue
            m = int(n_act[e])
            idx = enodes[e, :m]
            ix = np.ix_(idx, idx)
            M[ix] += w * Me[e, :m, :m]
            D[ix] += w * De[e, :m, :m]
            S[ix] += w * Se[e, :m, :m]
        return M, D, S

    def build_separated_operator(
        self,
        E_field: np.ndarray,
        rank_rho: int = 12,
        n_als_cp: int = 20,
        adaptive_tol: float | None = 0.05,
        max_rank: int = 24,
        rank_step: int = 4,
        init_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> SeparatedOperator3D:
        """Build SPD 1D-separated stiffness operator via Adaptive Non-Negative HALS CP."""
        if adaptive_tol is not None:
            f0, fx, fy, fz, rel_err, rank_history = adaptive_nonneg_cp_hals_3d(
                E_field,
                init_rank=rank_rho,
                max_rank=max_rank,
                rank_step=rank_step,
                target_rel_err=adaptive_tol,
                n_iter=n_als_cp,
                init_factors=init_factors,
            )
        else:
            f0, fx, fy, fz, rel_err = nonneg_cp_hals_3d(
                E_field, rank=rank_rho, n_iter=n_als_cp, init_factors=init_factors
            )
            rank_history = [(int(fx.shape[1]), float(rel_err))]

        Mx_l, Dx_l, Sx_l = [], [], []
        My_l, Dy_l, Sy_l = [], [], []
        Mz_l, Dz_l, Sz_l = [], [], []

        if f0 > 0.0:
            mx, dx, sx = self._assemble_1d(self.bx, np.full(self.nx, f0))
            my, dy, sy = self._assemble_1d(self.by, np.ones(self.ny))
            mz, dz, sz = self._assemble_1d(self.bz, np.ones(self.nz))
            Mx_l.append(mx)
            Dx_l.append(dx)
            Sx_l.append(sx)
            My_l.append(my)
            Dy_l.append(dy)
            Sy_l.append(sy)
            Mz_l.append(mz)
            Dz_l.append(dz)
            Sz_l.append(sz)

        R_cp = fx.shape[1]
        for r in range(R_cp):
            if np.max(fx[:, r]) * np.max(fy[:, r]) * np.max(fz[:, r]) < 1e-18:
                continue
            mx, dx, sx = self._assemble_1d(self.bx, fx[:, r])
            my, dy, sy = self._assemble_1d(self.by, fy[:, r])
            mz, dz, sz = self._assemble_1d(self.bz, fz[:, r])
            Mx_l.append(mx)
            Dx_l.append(dx)
            Sx_l.append(sx)
            My_l.append(my)
            Dy_l.append(dy)
            Sy_l.append(sy)
            Mz_l.append(mz)
            Dz_l.append(dz)
            Sz_l.append(sz)

        if not Mx_l:
            Mx_l.append(np.zeros((3, self.nnx, self.nnx), dtype=np.float64))
            Dx_l.append(np.zeros((3, self.nnx, self.nnx), dtype=np.float64))
            Sx_l.append(np.zeros((3, self.nnx, self.nnx), dtype=np.float64))
            My_l.append(np.zeros((3, self.nny, self.nny), dtype=np.float64))
            Dy_l.append(np.zeros((3, self.nny, self.nny), dtype=np.float64))
            Sy_l.append(np.zeros((3, self.nny, self.nny), dtype=np.float64))
            Mz_l.append(np.zeros((3, self.nnz, self.nnz), dtype=np.float64))
            Dz_l.append(np.zeros((3, self.nnz, self.nnz), dtype=np.float64))
            Sz_l.append(np.zeros((3, self.nnz, self.nnz), dtype=np.float64))

        c11_terms: np.ndarray | None = None
        lam_terms: np.ndarray | None = None
        mu_terms: np.ndarray | None = None
        if self.reduced_volumetric:
            n_full = len(Mx_l)
            vol_weights: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            if f0 > 0.0:
                vol_weights.append((np.full(self.nx, f0), np.ones(self.ny), np.ones(self.nz)))
            for r in range(R_cp):
                if np.max(fx[:, r]) * np.max(fy[:, r]) * np.max(fz[:, r]) < 1e-18:
                    continue
                vol_weights.append((fx[:, r], fy[:, r], fz[:, r]))
            for wx, wy, wz in vol_weights:
                mx1, dx1, sx1 = self._assemble_1d(self.bx, wx, reduced_1pt=True)
                my1, dy1, sy1 = self._assemble_1d(self.by, wy, reduced_1pt=True)
                mz1, dz1, sz1 = self._assemble_1d(self.bz, wz, reduced_1pt=True)
                Mx_l.append(mx1)
                Dx_l.append(dx1)
                Sx_l.append(sx1)
                My_l.append(my1)
                Dy_l.append(dy1)
                Sy_l.append(sy1)
                Mz_l.append(mz1)
                Dz_l.append(dz1)
                Sz_l.append(sz1)
            n_vol = len(Mx_l) - n_full
            two_mu = 2.0 * self.mu_unit
            c11_terms = np.concatenate(
                [np.full(n_full, two_mu, dtype=np.float64), np.full(n_vol, self.lam_unit, dtype=np.float64)]
            )
            lam_terms = np.concatenate(
                [np.zeros(n_full, dtype=np.float64), np.full(n_vol, self.lam_unit, dtype=np.float64)]
            )
            mu_terms = np.concatenate(
                [np.full(n_full, self.mu_unit, dtype=np.float64), np.zeros(n_vol, dtype=np.float64)]
            )

        return SeparatedOperator3D(
            R=len(Mx_l),
            Mx=Mx_l, Dx=Dx_l, Sx=Sx_l,
            My=My_l, Dy=Dy_l, Sy=Sy_l,
            Mz=Mz_l, Dz=Dz_l, Sz=Sz_l,
            cp_rel_err=rel_err,
            c11=self.c11_unit,
            lam=self.lam_unit,
            mu=self.mu_unit,
            effective_rank=int(R_cp),
            rank_history=rank_history,
            cp_factors=(fx, fy, fz),
            c11_terms=c11_terms,
            lam_terms=lam_terms,
            mu_terms=mu_terms,
        )

    def elastic_bilinear_form(
        self,
        op: SeparatedOperator3D,
        X1: np.ndarray,
        Y1: np.ndarray,
        Z1: np.ndarray,
        X2: np.ndarray,
        Y2: np.ndarray,
        Z2: np.ndarray,
    ) -> float:
        """Evaluate exact 3D elastic bilinear form `a(u1, u2) = u1^T K u2` purely via 1D contractions."""
        return _bilinear_form_stacked(
            op.c11_terms if op.c11_terms is not None else self.c11_unit,
            op.lam_terms if op.lam_terms is not None else self.lam_unit,
            op.mu_terms if op.mu_terms is not None else self.mu_unit,
            np.stack(op.Mx, axis=0),
            np.stack(op.Dx, axis=0),
            np.stack(op.Sx, axis=0),
            np.stack(op.My, axis=0),
            np.stack(op.Dy, axis=0),
            np.stack(op.Sy, axis=0),
            np.stack(op.Mz, axis=0),
            np.stack(op.Dz, axis=0),
            np.stack(op.Sz, axis=0),
            X1,
            Y1,
            Z1,
            X2,
            Y2,
            Z2,
        )

    @staticmethod
    def _contract3(u_loc: np.ndarray, Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray) -> np.ndarray:
        """Apply separable element operator ``(Bx ⊗ By ⊗ Bz)`` to local tensor ``(nx,ny,nz,mx,my,mz)``."""
        t1 = np.einsum("xip,xyzpqr->xyziqr", Bx, u_loc)
        t2 = np.einsum("yjq,xyziqr->xyzijr", By, t1)
        return np.einsum("zkr,xyzijr->xyzijk", Bz, t2)

    def _unit_element_forces_tensor(
        self, u_3d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute local patch displacements and unit-modulus nodal force tensors ``(U, W0, W1, W2)``.

        Caches shared X- and Y-axis 1D contractions across the 21 elastic bilinear terms
        for exact equivalence with ``_contract3`` at lower FLOP cost.
        """
        U = u_3d[
            self._ix[:, None, None, :, None, None],
            self._iy[None, :, None, None, :, None],
            self._iz[None, None, :, None, None, :],
            :,
        ]
        u0, u1, u2 = U[..., 0], U[..., 1], U[..., 2]
        Mx, Dx, Dx_t, Sx = self.bx["Me"], self.bx["De"], self._dx_t, self.bx["Se"]
        My, Dy, Dy_t, Sy = self.by["Me"], self.by["De"], self._dy_t, self.by["Se"]
        Mz, Dz, Dz_t, Sz = self.bz["Me"], self.bz["De"], self._dz_t, self.bz["Se"]
        c11, lam, mu = self.c11_unit, self.lam_unit, self.mu_unit

        nx, ny, nz = self.nx, self.ny, self.nz
        mx = Mx.shape[1]
        my = My.shape[1]
        mz = Mz.shape[1]

        def _cx(arr: np.ndarray, B: np.ndarray) -> np.ndarray:
            t = np.matmul(B, arr.transpose(0, 3, 1, 2, 4, 5).reshape(nx, mx, -1))
            return t.reshape(nx, mx, ny, nz, my, mz).transpose(0, 2, 3, 1, 4, 5)

        def _cy(arr: np.ndarray, B: np.ndarray) -> np.ndarray:
            t = np.matmul(B, arr.transpose(1, 4, 0, 2, 3, 5).reshape(ny, my, -1))
            return t.reshape(ny, my, nx, nz, mx, mz).transpose(2, 0, 3, 4, 1, 5)

        def _cz(arr: np.ndarray, B: np.ndarray) -> np.ndarray:
            t = np.matmul(B, arr.transpose(2, 5, 0, 1, 3, 4).reshape(nz, mz, -1))
            return t.reshape(nz, mz, nx, ny, mx, my).transpose(2, 3, 0, 4, 5, 1)

        u0_Mx, u0_Sx, u0_Dx, u0_Dxt = _cx(u0, Mx), _cx(u0, Sx), _cx(u0, Dx), _cx(u0, Dx_t)
        u1_Mx, u1_Sx, u1_Dx, u1_Dxt = _cx(u1, Mx), _cx(u1, Sx), _cx(u1, Dx), _cx(u1, Dx_t)
        u2_Mx, u2_Sx, u2_Dx, u2_Dxt = _cx(u2, Mx), _cx(u2, Sx), _cx(u2, Dx), _cx(u2, Dx_t)

        u0_Mx_My = _cy(u0_Mx, My)
        u1_Mx_My = _cy(u1_Mx, My)
        u2_Mx_My = _cy(u2_Mx, My)

        if self.reduced_volumetric:
            # Split into SPD full-Gauss deviatoric/shear (2*mu) + 1-pt midpoint volumetric (lam)
            two_mu = 2.0 * mu
            W0 = (
                _cz(two_mu * _cy(u0_Sx, My) + mu * _cy(u0_Mx, Sy) + mu * _cy(u1_Dx, Dy_t), Mz)
                + mu * _cz(u0_Mx_My, Sz)
                + mu * _cz(_cy(u2_Dx, My), Dz_t)
            )
            W1 = (
                _cz(mu * _cy(u0_Dxt, Dy) + mu * _cy(u1_Sx, My) + two_mu * _cy(u1_Mx, Sy), Mz)
                + mu * _cz(u1_Mx_My, Sz)
                + mu * _cz(_cy(u2_Mx, Dy), Dz_t)
            )
            W2 = (
                _cz(mu * _cy(u2_Sx, My) + mu * _cy(u2_Mx, Sy), Mz)
                + two_mu * _cz(u2_Mx_My, Sz)
                + _cz(mu * _cy(u0_Dxt, My) + mu * _cy(u1_Mx, Dy_t), Dz)
            )
            Mx1, Dx1, Dx1_t, Sx1 = self.bx["Me_1pt"], self.bx["De_1pt"], self._dx1_t, self.bx["Se_1pt"]
            My1, Dy1, Dy1_t, Sy1 = self.by["Me_1pt"], self.by["De_1pt"], self._dy1_t, self.by["Se_1pt"]
            Mz1, Dz1, Dz1_t, Sz1 = self.bz["Me_1pt"], self.bz["De_1pt"], self._dz1_t, self.bz["Se_1pt"]
            u0_Sx1, u0_Dx1 = _cx(u0, Sx1), _cx(u0, Dx1)
            u1_Mx1, u1_Dxt1 = _cx(u1, Mx1), _cx(u1, Dx1_t)
            u2_Mx1, u2_Dxt1 = _cx(u2, Mx1), _cx(u2, Dx1_t)
            W0 = W0 + lam * (
                _cz(_cy(u0_Sx1, My1) + _cy(u1_Dxt1, Dy1), Mz1)
                + _cz(_cy(u2_Dxt1, My1), Dz1)
            )
            W1 = W1 + lam * (
                _cz(_cy(u0_Dx1, Dy1_t) + _cy(u1_Mx1, Sy1), Mz1)
                + _cz(_cy(u2_Mx1, Dy1_t), Dz1)
            )
            W2 = W2 + lam * (
                _cz(_cy(u2_Mx1, My1), Sz1)
                + _cz(_cy(u0_Dx1, My1) + _cy(u1_Mx1, Dy1), Dz1_t)
            )
            return U, W0, W1, W2

        W0 = (
            _cz(c11 * _cy(u0_Sx, My) + mu * _cy(u0_Mx, Sy) + lam * _cy(u1_Dxt, Dy) + mu * _cy(u1_Dx, Dy_t), Mz)
            + mu * _cz(u0_Mx_My, Sz)
            + lam * _cz(_cy(u2_Dxt, My), Dz)
            + mu * _cz(_cy(u2_Dx, My), Dz_t)
        )
        W1 = (
            _cz(lam * _cy(u0_Dx, Dy_t) + mu * _cy(u0_Dxt, Dy) + mu * _cy(u1_Sx, My) + c11 * _cy(u1_Mx, Sy), Mz)
            + mu * _cz(u1_Mx_My, Sz)
            + lam * _cz(_cy(u2_Mx, Dy_t), Dz)
            + mu * _cz(_cy(u2_Mx, Dy), Dz_t)
        )
        W2 = (
            _cz(mu * _cy(u2_Sx, My) + mu * _cy(u2_Mx, Sy), Mz)
            + c11 * _cz(u2_Mx_My, Sz)
            + _cz(lam * _cy(u0_Dx, My) + lam * _cy(u1_Mx, Dy), Dz_t)
            + _cz(mu * _cy(u0_Dxt, My) + mu * _cy(u1_Mx, Dy_t), Dz)
        )
        return U, W0, W1, W2

    def compute_element_strain_energies(self, u_3d: np.ndarray) -> np.ndarray:
        """Compute exact unit-modulus element strain energies ``ce`` of shape ``(nx, ny, nz)`` in FP64.

        Uses the exact convolution patch basis ``(bx, by, bz)`` so that
        ``sum(E_3d * ce) == u^T K_td u`` holds to machine precision (``< 1e-12``).
        """
        u_arr = np.asarray(u_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        if self._ke_h8_24 is not None and self._edofs_h8 is not None:
            ue = u_arr.ravel()[self._edofs_h8]
            ce = np.einsum("ei,ij,ej->e", ue, self._ke_h8_24, ue)
            return ce.reshape(self.nx, self.ny, self.nz)
        U, W0, W1, W2 = self._unit_element_forces_tensor(u_arr)
        ce = np.sum(U[..., 0] * W0 + U[..., 1] * W1 + U[..., 2] * W2, axis=(3, 4, 5)).astype(np.float64)
        if self._local_patch_mask is not None and self._ke_local_24 is not None and self._edofs_h8_local is not None:
            lm = self._local_patch_mask.ravel()
            ue_l = u_arr.ravel()[self._edofs_h8_local[lm]]
            ce_l = np.einsum("ei,ij,ej->e", ue_l, self._ke_local_24, ue_l)
            ce_flat = ce.ravel()
            ce_flat[lm] = ce_l
            return ce_flat.reshape(self.nx, self.ny, self.nz)
        return ce

    def _eval_grad_at_1d_weights(
        self,
        U: np.ndarray,
        px: np.ndarray,
        dx_w: np.ndarray,
        py: np.ndarray,
        dy_w: np.ndarray,
        pz: np.ndarray,
        dz_w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate spatial displacement gradients ``(du/dx, du/dy, du/dz)`` of shape ``(nx, ny, nz, 3)``."""
        du_dx = np.einsum("xyzpqra,xp,yq,zr->xyza", U, dx_w, py, pz)
        du_dy = np.einsum("xyzpqra,xp,yq,zr->xyza", U, px, dy_w, pz)
        du_dz = np.einsum("xyzpqra,xp,yq,zr->xyza", U, px, py, dz_w)
        return du_dx, du_dy, du_dz

    def _eval_vm_at_1d_weights(
        self,
        U: np.ndarray,
        px: np.ndarray,
        dx_w: np.ndarray,
        py: np.ndarray,
        dy_w: np.ndarray,
        pz: np.ndarray,
        dz_w: np.ndarray,
        eps_mpa: float = 1e-12,
        div_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate 3D von Mises stress ``(nx, ny, nz)`` (MPa) from 1D basis values & derivatives."""
        du_dx, du_dy, du_dz = self._eval_grad_at_1d_weights(U, px, dx_w, py, dy_w, pz, dz_w)

        e00 = du_dx[..., 0]
        e11 = du_dy[..., 1]
        e22 = du_dz[..., 2]
        g01 = du_dy[..., 0] + du_dx[..., 1]
        g12 = du_dz[..., 1] + du_dy[..., 2]
        g02 = du_dz[..., 0] + du_dx[..., 2]

        c11 = self.E0 * self.c11_unit
        lam = self.E0 * self.lam_unit
        mu = self.E0 * self.mu_unit
        div_e = (e00 + e11 + e22) if div_override is None else div_override
        sxx = (c11 - lam) * e00 + lam * div_e
        syy = (c11 - lam) * e11 + lam * div_e
        szz = (c11 - lam) * e22 + lam * div_e
        sxy = mu * g01
        syz = mu * g12
        szx = mu * g02
        vm_sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            sxy * sxy + syz * syz + szx * szx
        )
        return np.sqrt(np.maximum(vm_sq, 0.0) + float(eps_mpa) ** 2)

    def compute_element_von_mises(
        self,
        u_3d: np.ndarray,
        *,
        return_gp_max: bool = False,
        eps_mpa: float = 1e-12,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute solid von Mises stress (MPa) using the exact 1D C-HiDeNN/FEM basis derivatives.

        When ``use_chidenn=False``, matches ``compute_element_von_mises_3d`` (and
        ``compute_element_von_mises_gp_3d`` when ``return_gp_max=True``) to machine precision.
        When ``use_chidenn=True``, uses the actual ``p=2`` convolution patch derivatives rather
        than falling back to linear P1 operators.

        Args:
            u_3d: Nodal displacement array of shape ``(nnx, nny, nnz, 3)`` or flat ``(3*n_nodes,)``.
            return_gp_max: When ``True``, also evaluate all ``2x2x2`` Gauss points and return
                ``(vm_centroid_3d, vm_gp_max_3d)``.
            eps_mpa: Small smoothing constant (MPa).

        Returns:
            ``vm_centroid_3d`` of shape ``(nx, ny, nz)``, or ``(vm_centroid_3d, vm_gp_max_3d)``.
        """
        u_arr = np.asarray(u_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        U = u_arr[
            self._ix[:, None, None, :, None, None],
            self._iy[None, :, None, None, :, None],
            self._iz[None, None, :, None, None, :],
            :,
        ]
        vm_mid = self._eval_vm_at_1d_weights(
            U,
            self.bx["phi_mid"],
            self.bx["dphi_mid"],
            self.by["phi_mid"],
            self.by["dphi_mid"],
            self.bz["phi_mid"],
            self.bz["dphi_mid"],
            eps_mpa=eps_mpa,
        )
        if not return_gp_max:
            return vm_mid
        div_mid: np.ndarray | None = None
        if self.reduced_volumetric:
            dm_x, dm_y, dm_z = self._eval_grad_at_1d_weights(
                U,
                self.bx["phi_mid"], self.bx["dphi_mid"],
                self.by["phi_mid"], self.by["dphi_mid"],
                self.bz["phi_mid"], self.bz["dphi_mid"],
            )
            div_mid = dm_x[..., 0] + dm_y[..., 1] + dm_z[..., 2]
        vm_gp_max = np.zeros_like(vm_mid)
        for gx in range(2):
            for gy in range(2):
                for gz in range(2):
                    vm_g = self._eval_vm_at_1d_weights(
                        U,
                        self.bx["phi_gp2"][:, gx, :],
                        self.bx["dphi_gp2"][:, gx, :],
                        self.by["phi_gp2"][:, gy, :],
                        self.by["dphi_gp2"][:, gy, :],
                        self.bz["phi_gp2"][:, gz, :],
                        self.bz["dphi_gp2"][:, gz, :],
                        eps_mpa=eps_mpa,
                        div_override=div_mid,
                    )
                    vm_gp_max = np.maximum(vm_gp_max, vm_g)
        return vm_mid, vm_gp_max

    def matvec(self, E_3d: np.ndarray, u_3d: np.ndarray) -> np.ndarray:
        """Matrix-free exact operator action ``K_td(E) @ u`` returning shape ``(nnx, nny, nnz, 3)``."""
        E_arr = np.asarray(E_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        u_arr = np.asarray(u_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        if self._ke_h8_24 is not None and self._edofs_h8 is not None:
            ue = u_arr.ravel()[self._edofs_h8]
            fe = (ue @ self._ke_h8_24.T) * E_arr.ravel()[:, None]
            out = np.bincount(
                self._edofs_h8.ravel(),
                weights=fe.ravel(),
                minlength=3 * self.n_nodes,
            )
            return out.reshape(self.nnx, self.nny, self.nnz, 3)
        _, W0, W1, W2 = self._unit_element_forces_tensor(u_arr)
        has_local = (
            self._local_patch_mask is not None
            and self._ke_local_24 is not None
            and self._edofs_h8_local is not None
        )
        e_td = np.where(self._local_patch_mask, 0.0, E_arr) if has_local else E_arr
        E_exp = e_td[:, :, :, None, None, None]
        out = np.empty((self.nnx, self.nny, self.nnz, 3), dtype=np.float64)
        out[..., 0] = np.bincount(self._node_ids_flat, weights=(E_exp * W0).ravel(), minlength=self.n_nodes).reshape(
            self.nnx, self.nny, self.nnz
        )
        out[..., 1] = np.bincount(self._node_ids_flat, weights=(E_exp * W1).ravel(), minlength=self.n_nodes).reshape(
            self.nnx, self.nny, self.nnz
        )
        out[..., 2] = np.bincount(self._node_ids_flat, weights=(E_exp * W2).ravel(), minlength=self.n_nodes).reshape(
            self.nnx, self.nny, self.nnz
        )
        if has_local:
            assert self._local_patch_mask is not None and self._ke_local_24 is not None and self._edofs_h8_local is not None
            lm = self._local_patch_mask.ravel()
            ed_l = self._edofs_h8_local[lm]
            ue_l = u_arr.ravel()[ed_l]
            fe_l = (ue_l @ self._ke_local_24.T) * E_arr.ravel()[lm, None]
            out_flat = out.ravel()
            out_flat += np.bincount(ed_l.ravel(), weights=fe_l.ravel(), minlength=3 * self.n_nodes)
            return out_flat.reshape(self.nnx, self.nny, self.nnz, 3)
        return out

    def matvec_M(self, rho_m_3d: np.ndarray, u_3d: np.ndarray) -> np.ndarray:
        """Matrix-free exact consistent mass action ``M_td(rho) @ u`` (``0 B 3D M``, FP64).

        Works identically for both H8 (``use_chidenn=False``) and ``p=2`` C-HiDeNN
        (``use_chidenn=True``) consistent mass matrices ``Mx ⊗ My ⊗ Mz``.
        """
        rho_arr = np.asarray(rho_m_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        u_arr = np.asarray(u_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        U = u_arr[
            self._ix[:, None, None, :, None, None],
            self._iy[None, :, None, None, :, None],
            self._iz[None, None, :, None, None, :],
            :,
        ]
        Mx, My, Mz = self.bx["Me"], self.by["Me"], self.bz["Me"]
        nx, ny, nz = self.nx, self.ny, self.nz
        mx, my, mz = Mx.shape[1], My.shape[1], Mz.shape[1]
        r_exp = rho_arr[:, :, :, None, None, None]
        out = np.empty((self.nnx, self.nny, self.nnz, 3), dtype=np.float64)
        for c in range(3):
            t1 = np.matmul(Mx, U[..., c].transpose(0, 3, 1, 2, 4, 5).reshape(nx, mx, -1))
            t1 = t1.reshape(nx, mx, ny, nz, my, mz).transpose(0, 2, 3, 1, 4, 5)
            t2 = np.matmul(My, t1.transpose(1, 4, 0, 2, 3, 5).reshape(ny, my, -1))
            t2 = t2.reshape(ny, my, nx, nz, mx, mz).transpose(2, 0, 3, 4, 1, 5)
            t3 = np.matmul(Mz, t2.transpose(2, 5, 0, 1, 3, 4).reshape(nz, mz, -1))
            t3 = t3.reshape(nz, mz, nx, ny, mx, my).transpose(2, 3, 0, 4, 5, 1)
            out[..., c] = np.bincount(
                self._node_ids_flat, weights=(r_exp * t3).ravel(), minlength=self.n_nodes
            ).reshape(self.nnx, self.nny, self.nnz)
        return out

    def matvec_KG(
        self,
        E_3d: np.ndarray,
        u_pre_3d: np.ndarray,
        v_3d: np.ndarray,
        *,
        void_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Matrix-free exact geometric stiffness action ``K_G(E, u_pre) @ v`` (``0 B 3D K_G``, FP64).

        Evaluates prestress ``Sigma`` at all ``2x2x2`` Gauss points using the exact 1D C-HiDeNN/FEM
        basis derivatives (respecting ``reduced_volumetric`` midpoint volumetric trace and
        ``void_mask`` zeroing), then projects ``Sigma @ grad(v)`` back via adjoint 1D basis weights.
        """
        e_arr = np.asarray(E_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        if void_mask is not None:
            e_arr = np.where(np.asarray(void_mask, dtype=bool).reshape(self.nx, self.ny, self.nz), 0.0, e_arr)
        u_arr = np.asarray(u_pre_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        v_arr = np.asarray(v_3d, dtype=np.float64).reshape(self.nnx, self.nny, self.nnz, 3)
        U = u_arr[
            self._ix[:, None, None, :, None, None],
            self._iy[None, :, None, None, :, None],
            self._iz[None, None, :, None, None, :],
            :,
        ]
        V = v_arr[
            self._ix[:, None, None, :, None, None],
            self._iy[None, :, None, None, :, None],
            self._iz[None, None, :, None, None, :],
            :,
        ]
        div_mid: np.ndarray | None = None
        if self.reduced_volumetric:
            dm_x, dm_y, dm_z = self._eval_grad_at_1d_weights(
                U,
                self.bx["phi_mid"], self.bx["dphi_mid"],
                self.by["phi_mid"], self.by["dphi_mid"],
                self.bz["phi_mid"], self.bz["dphi_mid"],
            )
            div_mid = dm_x[..., 0] + dm_y[..., 1] + dm_z[..., 2]

        lam_e = e_arr * self.lam_unit
        mu_e = e_arr * self.mu_unit
        two_mu_e = 2.0 * mu_e
        jw = (self.Lx / self.nx) * (self.Ly / self.ny) * (self.Lz / self.nz) / 8.0
        out_loc = np.zeros_like(V, dtype=np.float64)

        for gx in range(2):
            px, dx_w = self.bx["phi_gp2"][:, gx, :], self.bx["dphi_gp2"][:, gx, :]
            for gy in range(2):
                py, dy_w = self.by["phi_gp2"][:, gy, :], self.by["dphi_gp2"][:, gy, :]
                for gz in range(2):
                    pz, dz_w = self.bz["phi_gp2"][:, gz, :], self.bz["dphi_gp2"][:, gz, :]
                    du_x, du_y, du_z = self._eval_grad_at_1d_weights(U, px, dx_w, py, dy_w, pz, dz_w)
                    dv_x, dv_y, dv_z = self._eval_grad_at_1d_weights(V, px, dx_w, py, dy_w, pz, dz_w)

                    e00, e11, e22 = du_x[..., 0], du_y[..., 1], du_z[..., 2]
                    div_e = (e00 + e11 + e22) if div_mid is None else div_mid
                    sxx = two_mu_e * e00 + lam_e * div_e
                    syy = two_mu_e * e11 + lam_e * div_e
                    szz = two_mu_e * e22 + lam_e * div_e
                    sxy = mu_e * (du_y[..., 0] + du_x[..., 1])
                    syz = mu_e * (du_z[..., 1] + du_y[..., 2])
                    szx = mu_e * (du_z[..., 0] + du_x[..., 2])

                    # q_i = Sigma_{ij} * (dv/dx_j) for each displacement component a in {0,1,2}
                    qx = (sxx[..., None] * dv_x + sxy[..., None] * dv_y + szx[..., None] * dv_z) * jw
                    qy = (sxy[..., None] * dv_x + syy[..., None] * dv_y + syz[..., None] * dv_z) * jw
                    qz = (szx[..., None] * dv_x + syz[..., None] * dv_y + szz[..., None] * dv_z) * jw

                    out_loc += (
                        np.einsum("xyza,xp,yq,zr->xyzpqra", qx, dx_w, py, pz)
                        + np.einsum("xyza,xp,yq,zr->xyzpqra", qy, px, dy_w, pz)
                        + np.einsum("xyza,xp,yq,zr->xyzpqra", qz, px, py, dz_w)
                    )

        out = np.empty((self.nnx, self.nny, self.nnz, 3), dtype=np.float64)
        for c in range(3):
            out[..., c] = np.bincount(
                self._node_ids_flat, weights=out_loc[..., c].ravel(), minlength=self.n_nodes
            ).reshape(self.nnx, self.nny, self.nnz)
        return out

    def diag_stiffness(self, E_3d: np.ndarray) -> np.ndarray:
        """Exact matrix-free stiffness diagonal ``diag(K_td(E))`` for Jacobi PCG preconditioning."""
        E_arr = np.asarray(E_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        has_local = (
            self._local_patch_mask is not None
            and self._ke_local_24 is not None
            and self._edofs_h8_local is not None
        )
        e_td = np.where(self._local_patch_mask, 0.0, E_arr) if has_local else E_arr
        mx_d = np.diagonal(self.bx["Me"], axis1=1, axis2=2)
        sx_d = np.diagonal(self.bx["Se"], axis1=1, axis2=2)
        my_d = np.diagonal(self.by["Me"], axis1=1, axis2=2)
        sy_d = np.diagonal(self.by["Se"], axis1=1, axis2=2)
        mz_d = np.diagonal(self.bz["Me"], axis1=1, axis2=2)
        sz_d = np.diagonal(self.bz["Se"], axis1=1, axis2=2)
        k_smm = sx_d[:, None, None, :, None, None] * my_d[None, :, None, None, :, None] * mz_d[None, None, :, None, None, :]
        k_msm = mx_d[:, None, None, :, None, None] * sy_d[None, :, None, None, :, None] * mz_d[None, None, :, None, None, :]
        k_mms = mx_d[:, None, None, :, None, None] * my_d[None, :, None, None, :, None] * sz_d[None, None, :, None, None, :]
        c11, lam, mu = self.c11_unit, self.lam_unit, self.mu_unit
        E_exp = e_td[:, :, :, None, None, None]
        if self.reduced_volumetric:
            two_mu = 2.0 * mu
            mx1_d = np.diagonal(self.bx["Me_1pt"], axis1=1, axis2=2)
            sx1_d = np.diagonal(self.bx["Se_1pt"], axis1=1, axis2=2)
            my1_d = np.diagonal(self.by["Me_1pt"], axis1=1, axis2=2)
            sy1_d = np.diagonal(self.by["Se_1pt"], axis1=1, axis2=2)
            mz1_d = np.diagonal(self.bz["Me_1pt"], axis1=1, axis2=2)
            sz1_d = np.diagonal(self.bz["Se_1pt"], axis1=1, axis2=2)
            k1_smm = sx1_d[:, None, None, :, None, None] * my1_d[None, :, None, None, :, None] * mz1_d[None, None, :, None, None, :]
            k1_msm = mx1_d[:, None, None, :, None, None] * sy1_d[None, :, None, None, :, None] * mz1_d[None, None, :, None, None, :]
            k1_mms = mx1_d[:, None, None, :, None, None] * my1_d[None, :, None, None, :, None] * sz1_d[None, None, :, None, None, :]
            d0 = E_exp * (two_mu * k_smm + mu * k_msm + mu * k_mms + lam * k1_smm)
            d1 = E_exp * (mu * k_smm + two_mu * k_msm + mu * k_mms + lam * k1_msm)
            d2 = E_exp * (mu * k_smm + mu * k_msm + two_mu * k_mms + lam * k1_mms)
        else:
            d0 = E_exp * (c11 * k_smm + mu * k_msm + mu * k_mms)
            d1 = E_exp * (mu * k_smm + c11 * k_msm + mu * k_mms)
            d2 = E_exp * (mu * k_smm + mu * k_msm + c11 * k_mms)
        out = np.empty((self.nnx, self.nny, self.nnz, 3), dtype=np.float64)
        out[..., 0] = np.bincount(self._node_ids_flat, weights=d0.ravel(), minlength=self.n_nodes).reshape(self.nnx, self.nny, self.nnz)
        out[..., 1] = np.bincount(self._node_ids_flat, weights=d1.ravel(), minlength=self.n_nodes).reshape(self.nnx, self.nny, self.nnz)
        out[..., 2] = np.bincount(self._node_ids_flat, weights=d2.ravel(), minlength=self.n_nodes).reshape(self.nnx, self.nny, self.nnz)
        if has_local:
            assert self._local_patch_mask is not None and self._ke_local_24 is not None and self._edofs_h8_local is not None
            lm = self._local_patch_mask.ravel()
            ed_l = self._edofs_h8_local[lm]
            ke_d = np.diag(self._ke_local_24)
            de_l = E_arr.ravel()[lm, None] * ke_d[None, :]
            out_flat = out.ravel()
            out_flat += np.bincount(ed_l.ravel(), weights=de_l.ravel(), minlength=3 * self.n_nodes)
            return out_flat.reshape(self.nnx, self.nny, self.nnz, 3)
        return out

    def block_diag_stiffness(self, E_3d: np.ndarray) -> np.ndarray:
        """Exact matrix-free nodal `3x3` diagonal stiffness blocks of shape `(n_nodes, 3, 3)` in FP64."""
        E_arr = np.asarray(E_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        diag_k = self.diag_stiffness(E_arr).reshape(self.n_nodes, 3)
        has_local = (
            self._local_patch_mask is not None
            and self._ke_local_24 is not None
            and self._edofs_h8_local is not None
        )
        e_td = np.where(self._local_patch_mask, 0.0, E_arr) if has_local else E_arr

        mx_d = np.diagonal(self.bx["Me"], axis1=1, axis2=2)
        dx_d = np.diagonal(self.bx["De"], axis1=1, axis2=2)
        my_d = np.diagonal(self.by["Me"], axis1=1, axis2=2)
        dy_d = np.diagonal(self.by["De"], axis1=1, axis2=2)
        mz_d = np.diagonal(self.bz["Me"], axis1=1, axis2=2)
        dz_d = np.diagonal(self.bz["De"], axis1=1, axis2=2)

        lam, mu = self.lam_unit, self.mu_unit
        e_exp = e_td[:, :, :, None, None, None]
        if self.reduced_volumetric:
            mx1_d = np.diagonal(self.bx["Me_1pt"], axis1=1, axis2=2)
            dx1_d = np.diagonal(self.bx["De_1pt"], axis1=1, axis2=2)
            my1_d = np.diagonal(self.by["Me_1pt"], axis1=1, axis2=2)
            dy1_d = np.diagonal(self.by["De_1pt"], axis1=1, axis2=2)
            mz1_d = np.diagonal(self.bz["Me_1pt"], axis1=1, axis2=2)
            dz1_d = np.diagonal(self.bz["De_1pt"], axis1=1, axis2=2)
            w_01 = e_exp * (
                mu * dx_d[:, None, None, :, None, None] * dy_d[None, :, None, None, :, None] * mz_d[None, None, :, None, None, :]
                + lam * dx1_d[:, None, None, :, None, None] * dy1_d[None, :, None, None, :, None] * mz1_d[None, None, :, None, None, :]
            )
            w_02 = e_exp * (
                mu * dx_d[:, None, None, :, None, None] * my_d[None, :, None, None, :, None] * dz_d[None, None, :, None, None, :]
                + lam * dx1_d[:, None, None, :, None, None] * my1_d[None, :, None, None, :, None] * dz1_d[None, None, :, None, None, :]
            )
            w_12 = e_exp * (
                mu * mx_d[:, None, None, :, None, None] * dy_d[None, :, None, None, :, None] * dz_d[None, None, :, None, None, :]
                + lam * mx1_d[:, None, None, :, None, None] * dy1_d[None, :, None, None, :, None] * dz1_d[None, None, :, None, None, :]
            )
        else:
            # Since diagonal of D^T equals diagonal of D, (lam + mu) multiplies d_a * d_b * m_c!
            w_01 = (lam + mu) * e_exp * (
                dx_d[:, None, None, :, None, None]
                * dy_d[None, :, None, None, :, None]
                * mz_d[None, None, :, None, None, :]
            )
            w_02 = (lam + mu) * e_exp * (
                dx_d[:, None, None, :, None, None]
                * my_d[None, :, None, None, :, None]
                * dz_d[None, None, :, None, None, :]
            )
            w_12 = (lam + mu) * e_exp * (
                mx_d[:, None, None, :, None, None]
                * dy_d[None, :, None, None, :, None]
                * dz_d[None, None, :, None, None, :]
            )
        b01 = np.bincount(self._node_ids_flat, weights=w_01.ravel(), minlength=self.n_nodes)
        b02 = np.bincount(self._node_ids_flat, weights=w_02.ravel(), minlength=self.n_nodes)
        b12 = np.bincount(self._node_ids_flat, weights=w_12.ravel(), minlength=self.n_nodes)
        if has_local:
            assert self._local_patch_mask is not None and self._ke_local_24 is not None and self._edofs_h8_local is not None
            lm = self._local_patch_mask.ravel()
            ed_l = self._edofs_h8_local[lm]
            e_lm = E_arr.ravel()[lm]
            ke_l = self._ke_local_24
            for a in range(8):
                nd_a = ed_l[:, 3 * a] // 3
                b01 += np.bincount(nd_a, weights=e_lm * ke_l[3 * a + 0, 3 * a + 1], minlength=self.n_nodes)
                b02 += np.bincount(nd_a, weights=e_lm * ke_l[3 * a + 0, 3 * a + 2], minlength=self.n_nodes)
                b12 += np.bincount(nd_a, weights=e_lm * ke_l[3 * a + 1, 3 * a + 2], minlength=self.n_nodes)

        blocks = np.zeros((self.n_nodes, 3, 3), dtype=np.float64)
        blocks[:, 0, 0] = diag_k[:, 0]
        blocks[:, 1, 1] = diag_k[:, 1]
        blocks[:, 2, 2] = diag_k[:, 2]
        blocks[:, 0, 1] = b01
        blocks[:, 1, 0] = b01
        blocks[:, 0, 2] = b02
        blocks[:, 2, 0] = b02
        blocks[:, 1, 2] = b12
        blocks[:, 2, 1] = b12
        return blocks

    def _decompose_bcs(
        self,
        fixed_x_nodes: tuple[int, ...],
        fixed_y_nodes: tuple[int, ...],
        fixed_z_nodes: tuple[int, ...],
        fixed_dofs: np.ndarray | None,
        penalty_scale: float,
    ) -> tuple[Any, Any, Any, list[SeparatedPenaltyBC]]:
        if fixed_dofs is None:
            return None, None, None, []
        h_min = min(self.Lx / self.nx, self.Ly / self.ny, self.Lz / self.nz)
        gamma = float(penalty_scale) * self.E0 * h_min
        return build_separated_bcs_from_fixed_dofs(fixed_dofs, self.nnx, self.nny, self.nnz, gamma=gamma)

    def solve_pure_pgd_als(
        self,
        op: SeparatedOperator3D,
        f_glob: np.ndarray,
        *,
        max_modes: int = 12,
        n_als: int = 5,
        pgd_tol: float = 1e-5,
        fixed_x_nodes: tuple[int, ...] = (0,),
        fixed_y_nodes: tuple[int, ...] = (),
        fixed_z_nodes: tuple[int, ...] = (),
        fixed_dofs: np.ndarray | None = None,
        penalty_scale: float = 1e3,
        load_svd_tol: float = 1e-12,
        seed: int = 7,
        inn_enhanced: bool = False,
        adaptive_mode_cap: bool = True,
        backfit_passes: int = 2,
        backfit_top_k: int = 6,
        init_modes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> PGDSolution3D:
        """Solve 3D linear elasticity purely via 1D PGD-ALS with optional PGD-Refined enhancements."""
        fx_comp, fy_comp, fz_comp, penalties = self._decompose_bcs(
            fixed_x_nodes, fixed_y_nodes, fixed_z_nodes, fixed_dofs, penalty_scale
        )
        return solve_pure_pgd_als(
            op,
            f_glob,
            c11=self.c11_unit,
            lam=self.lam_unit,
            mu=self.mu_unit,
            max_modes=max_modes,
            n_als=n_als,
            pgd_tol=pgd_tol,
            fixed_x_nodes=fixed_x_nodes,
            fixed_y_nodes=fixed_y_nodes,
            fixed_z_nodes=fixed_z_nodes,
            fixed_x_comp=fx_comp,
            fixed_y_comp=fy_comp,
            fixed_z_comp=fz_comp,
            penalty_bcs=penalties,
            load_svd_tol=load_svd_tol,
            seed=seed,
            inn_enhanced=inn_enhanced,
            adaptive_mode_cap=adaptive_mode_cap,
            backfit_passes=backfit_passes,
            backfit_top_k=backfit_top_k,
            init_modes=init_modes,
        )

    def solve_hybrid_pgd_pcg(
        self,
        E_3d: np.ndarray,
        f_glob: np.ndarray,
        *,
        op: SeparatedOperator3D | None = None,
        fixed_dofs: np.ndarray | None = None,
        fixed_x_nodes: tuple[int, ...] = (0,),
        inn_enhanced: bool = True,
        pgd_modes: int = 8,
        pgd_als: int = 4,
        pcg_tol: float = 1e-6,
        max_pcg_iter: int = 800,
        u_init: np.ndarray | None = None,
        penalty_scale: float = 1e3,
        deflation_basis: np.ndarray | None = None,
        deflation_accept_tol: float | None = None,
        preconditioner: Literal["block_jacobi", "gmg"] = "block_jacobi",
        gmg_config: Any | None = None,
        gmg_preconditioner: Any | None = None,
        gmg_factory: Any | None = None,
    ) -> PGDSolution3D:
        """Matrix-free hybrid solver: PGD-ALS warm-start followed by preconditioned PCG on exact ``K_td(E)``.

        Zero 3D global stiffness matrix is assembled on fine levels. Set
        ``preconditioner="gmg"`` for the symmetric SPD Matrix-Free 3D Geometric Multigrid
        V-cycle preconditioner (defaults to ``"block_jacobi"``).
        """
        if preconditioner not in ("block_jacobi", "gmg"):
            raise ValueError(
                f"Unsupported preconditioner={preconditioner!r}; expected 'block_jacobi' or 'gmg'."
            )
        t0 = time.perf_counter()
        E_arr = np.asarray(E_3d, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        f_vec = np.asarray(f_glob, dtype=np.float64).ravel()
        fixed_mask = np.zeros(3 * self.n_nodes, dtype=bool)
        if fixed_dofs is not None:
            fixed_mask[np.asarray(fixed_dofs, dtype=np.int64).ravel()] = True
        else:
            fx_arr = np.asarray(fixed_x_nodes, dtype=np.int64)
            for ix_n in fx_arr:
                n_start = int(ix_n) * self.nny * self.nnz
                n_end = (int(ix_n) + 1) * self.nny * self.nnz
                for c in range(3):
                    fixed_mask[3 * n_start + c : 3 * n_end : 3] = True
        free_mask = ~fixed_mask
        f_free_norm = float(np.linalg.norm(f_vec[free_mask]))
        if f_free_norm <= 1e-30:
            z3 = np.zeros((self.nnx, self.nny, self.nnz, 3), dtype=np.float64)
            return PGDSolution3D(
                X_modes=np.zeros((1, 3, self.nnx), dtype=np.float64),
                Y_modes=np.zeros((1, 3, self.nny), dtype=np.float64),
                Z_modes=np.zeros((1, 3, self.nnz), dtype=np.float64),
                compliance_Nmm=0.0,
                energy_history=[0.0],
                n_modes=0,
                cp_rel_err=0.0 if op is None else float(op.cp_rel_err),
                effective_cp_rank=0 if op is None else int(op.effective_rank or op.R),
                elapsed_s=float(time.perf_counter() - t0),
                u_full_3d=z3,
                pcg_iters=0,
                pcg_rel_res=0.0,
                inn_enhanced=inn_enhanced,
            )

        # Warm-start selection: Rayleigh-scaled previous displacement skips CP/PGD rebuild inside TO loops
        u = np.zeros(3 * self.n_nodes, dtype=np.float64)
        n_pgd_modes = 0
        cp_err = 0.0 if op is None else float(op.cp_rel_err)
        cp_rank = 0 if op is None else int(op.effective_rank or op.R)
        backfit_acc = 0
        use_u_init = False
        defl_active = False
        v_defl: np.ndarray | None = None
        w_defl: np.ndarray | None = None
        a_defl_inv: np.ndarray | None = None
        r_defl_init: np.ndarray | None = None
        if deflation_basis is not None and np.asarray(deflation_basis).size > 0:
            v_cand = np.asarray(deflation_basis, dtype=np.float64)
            if v_cand.ndim == 2 and v_cand.shape[0] >= 1:
                v_defl = v_cand.copy()
                v_defl[:, fixed_mask] = 0.0
                w_defl = np.stack(
                    [np.where(fixed_mask, 0.0, self.matvec(E_arr, v_defl[i]).ravel()) for i in range(v_defl.shape[0])],
                    axis=0,
                )
                a_defl = 0.5 * (v_defl @ w_defl.T + w_defl @ v_defl.T)
                evals_d, evecs_d = np.linalg.eigh(a_defl)
                ev_max = float(np.max(evals_d)) if evals_d.size else 0.0
                if ev_max > 0.0:
                    keep_ev = evals_d > 1e-10 * ev_max
                    if np.any(keep_ev):
                        ev_inv = np.where(keep_ev, 1.0 / np.where(keep_ev, evals_d, 1.0), 0.0)
                        a_defl_inv = (evecs_d * ev_inv[None, :]) @ evecs_d.T
                        q0 = a_defl_inv @ (v_defl @ f_vec)
                        u = v_defl.T @ q0
                        u[fixed_mask] = 0.0
                        r_defl_init = f_vec - (w_defl.T @ q0)
                        r_defl_init[fixed_mask] = 0.0
                        use_u_init = True
                        defl_active = True
        if not use_u_init and u_init is not None:
            u_cand = np.asarray(u_init, dtype=np.float64).ravel().copy()
            u_cand[fixed_mask] = 0.0
            ku_cand = self.matvec(E_arr, u_cand).ravel()
            ku_cand[fixed_mask] = 0.0
            denom = float(u_cand @ ku_cand)
            numer = float(u_cand @ f_vec)
            if denom > 1e-30:
                alpha0 = numer / denom
                if np.isfinite(alpha0):
                    u = alpha0 * u_cand
                    use_u_init = True
        if not use_u_init and pgd_modes > 0:
            op_loc = op
            if op_loc is None:
                op_loc = self.build_separated_operator(E_arr, rank_rho=12, max_rank=24, adaptive_tol=0.05, n_als_cp=15)
            cp_err = float(op_loc.cp_rel_err)
            cp_rank = int(op_loc.effective_rank or op_loc.R)
            pgd_sol = self.solve_pure_pgd_als(
                op_loc,
                f_vec,
                max_modes=pgd_modes,
                n_als=pgd_als,
                pgd_tol=1e-4,
                fixed_x_nodes=fixed_x_nodes,
                fixed_dofs=fixed_dofs,
                penalty_scale=penalty_scale,
                inn_enhanced=inn_enhanced,
                adaptive_mode_cap=False,
            )
            u_pgd = pgd_sol.reconstruct_u_glob()
            u_pgd[fixed_mask] = 0.0
            # Accept PGD warm-start only if it lowers variational energy vs zero (or u_init)
            ku_p = self.matvec(E_arr, u_pgd).ravel()
            e_pgd = 0.5 * float(u_pgd @ ku_p) - float(f_vec @ u_pgd)
            e_best = 0.0
            if u_init is not None:
                u_c = np.asarray(u_init, dtype=np.float64).ravel().copy()
                u_c[fixed_mask] = 0.0
                e_c = 0.5 * float(u_c @ self.matvec(E_arr, u_c).ravel()) - float(f_vec @ u_c)
                if e_c < e_best:
                    e_best = e_c
                    u = u_c
            if e_pgd < e_best:
                u = u_pgd
            n_pgd_modes = pgd_sol.n_modes
            backfit_acc = pgd_sol.backfit_accepted

        r = r_defl_init if (defl_active and r_defl_init is not None) else (f_vec - self.matvec(E_arr, u).ravel())
        r[fixed_mask] = 0.0
        rel_res = float(np.linalg.norm(r)) / f_free_norm
        accept_tol = (
            max(float(pcg_tol), float(deflation_accept_tol))
            if (defl_active and deflation_accept_tol is not None)
            else float(pcg_tol)
        )
        energy_hist: list[float] = [float(f_vec @ u)]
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
                        self, E_arr, fixed_mask=fixed_mask, config=gmg_config
                    )
                    gmg_prec_owned = gmg_prec
                _apply_precond = gmg_prec.apply
            else:
                blocks = self.block_diag_stiffness(E_arr)
                fix_n = fixed_mask.reshape(self.n_nodes, 3)
                for c in range(3):
                    fc = fix_n[:, c]
                    if np.any(fc):
                        blocks[fc, c, :] = 0.0
                        blocks[fc, :, c] = 0.0
                        blocks[fc, c, c] = 1.0
                diag_vals = np.diagonal(blocks, axis1=1, axis2=2)
                max_diag = float(np.max(np.abs(diag_vals))) if diag_vals.size else 1.0
                tol_diag = max(1e-15 * max_diag, 1e-30)
                for c in range(3):
                    bad = np.abs(blocks[:, c, c]) <= tol_diag
                    if np.any(bad):
                        blocks[bad, c, :] = 0.0
                        blocks[bad, :, c] = 0.0
                        blocks[bad, c, c] = 1.0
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

                def _apply_precond(vec: np.ndarray) -> np.ndarray:
                    out_p = np.matmul(b_inv, vec.reshape(self.n_nodes, 3, 1)).ravel()
                    out_p[fixed_mask] = 0.0
                    return out_p

            z = _apply_precond(r)
            if defl_active and v_defl is not None and w_defl is not None and a_defl_inv is not None:
                p = z - v_defl.T @ (a_defl_inv @ (w_defl @ z))
                p[fixed_mask] = 0.0
            else:
                p = z.copy()
            rz = float(r @ z)
            for it in range(1, max(1, int(max_pcg_iter)) + 1):
                if rel_res <= pcg_tol:
                    break
                Ap = self.matvec(E_arr, p).ravel()
                Ap[fixed_mask] = 0.0
                pAp = float(p @ Ap)
                if not np.isfinite(pAp) or pAp <= 0.0:
                    break
                alpha = rz / pAp
                u += alpha * p
                r -= alpha * Ap
                iters = it
                rel_res = float(np.linalg.norm(r)) / f_free_norm
                if rel_res <= pcg_tol:
                    energy_hist.append(float(f_vec @ u))
                    break
                # Periodic exact residual refresh guards FP64 drift on high-contrast SIMP
                refreshed = False
                if it % 80 == 0:
                    refreshed = True
                    r = f_vec - self.matvec(E_arr, u).ravel()
                    r[fixed_mask] = 0.0
                    if defl_active and v_defl is not None and w_defl is not None and a_defl_inv is not None:
                        dq = a_defl_inv @ (v_defl @ r)
                        u += v_defl.T @ dq
                        r -= w_defl.T @ dq
                        r[fixed_mask] = 0.0
                    rel_res = float(np.linalg.norm(r)) / f_free_norm
                    if rel_res <= pcg_tol:
                        energy_hist.append(float(f_vec @ u))
                        break
                z = _apply_precond(r)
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
                    p[fixed_mask] = 0.0
                else:
                    p = z + beta * p
                rz = rz_new
        finally:
            if gmg_prec_owned is not None and hasattr(gmg_prec_owned, "close"):
                gmg_prec_owned.close()

        u_3d = u.reshape(self.nnx, self.nny, self.nnz, 3)
        c_val = float(f_vec @ u)
        energy_hist[-1] = c_val
        return PGDSolution3D(
            X_modes=np.zeros((1, 3, self.nnx), dtype=np.float64),
            Y_modes=np.zeros((1, 3, self.nny), dtype=np.float64),
            Z_modes=np.zeros((1, 3, self.nnz), dtype=np.float64),
            compliance_Nmm=c_val,
            energy_history=energy_hist,
            n_modes=n_pgd_modes,
            cp_rel_err=cp_err,
            effective_cp_rank=cp_rank,
            elapsed_s=float(time.perf_counter() - t0),
            u_full_3d=u_3d,
            pcg_iters=iters,
            pcg_rel_res=rel_res,
            inn_enhanced=inn_enhanced,
            backfit_accepted=backfit_acc,
        )

    def solve_pgd_displacement(
        self,
        op: SeparatedOperator3D,
        f_glob: np.ndarray,
        *,
        n_modes: int = 12,
        n_als: int = 5,
        pgd_tol: float = 1e-5,
        fixed_x_nodes: tuple[int, ...] = (0,),
        fixed_y_nodes: tuple[int, ...] = (),
        fixed_z_nodes: tuple[int, ...] = (),
        fixed_dofs: np.ndarray | None = None,
        penalty_scale: float = 1e3,
        load_svd_tol: float = 1e-12,
        seed: int = 7,
        inn_enhanced: bool = True,
    ) -> PGDSolution3D:
        """Backward-compatible wrapper calling ``solve_pure_pgd_als``."""
        return self.solve_pure_pgd_als(
            op,
            f_glob,
            max_modes=n_modes,
            n_als=n_als,
            pgd_tol=pgd_tol,
            fixed_x_nodes=fixed_x_nodes,
            fixed_y_nodes=fixed_y_nodes,
            fixed_z_nodes=fixed_z_nodes,
            fixed_dofs=fixed_dofs,
            penalty_scale=penalty_scale,
            load_svd_tol=load_svd_tol,
            seed=seed,
            inn_enhanced=inn_enhanced,
        )


def solve_hybrid_pgd_pcg(
    solver: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    f_glob: np.ndarray,
    *,
    op: SeparatedOperator3D | None = None,
    fixed_dofs: np.ndarray | None = None,
    fixed_x_nodes: tuple[int, ...] = (0,),
    inn_enhanced: bool = True,
    pgd_modes: int = 8,
    pgd_als: int = 4,
    pcg_tol: float = 1e-6,
    max_pcg_iter: int = 800,
    u_init: np.ndarray | None = None,
    penalty_scale: float = 1e3,
    deflation_basis: np.ndarray | None = None,
    deflation_accept_tol: float | None = None,
    preconditioner: Literal["block_jacobi", "gmg"] = "block_jacobi",
    gmg_config: Any | None = None,
    gmg_preconditioner: Any | None = None,
) -> PGDSolution3D:
    """Functional entry point for matrix-free hybrid PGD-ALS + preconditioned PCG solve."""
    return solver.solve_hybrid_pgd_pcg(
        E_3d,
        f_glob,
        op=op,
        fixed_dofs=fixed_dofs,
        fixed_x_nodes=fixed_x_nodes,
        inn_enhanced=inn_enhanced,
        pgd_modes=pgd_modes,
        pgd_als=pgd_als,
        pcg_tol=pcg_tol,
        max_pcg_iter=max_pcg_iter,
        u_init=u_init,
        penalty_scale=penalty_scale,
        deflation_basis=deflation_basis,
        deflation_accept_tol=deflation_accept_tol,
        preconditioner=preconditioner,
        gmg_config=gmg_config,
        gmg_preconditioner=gmg_preconditioner,
    )
