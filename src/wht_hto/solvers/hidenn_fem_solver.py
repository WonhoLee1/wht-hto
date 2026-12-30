"""Unstructured 3D Tet4/Hex8 differentiable HiDeNN-FEM solver with JAX FP64 r-adaptivity."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.solvers.base_solver import BasePhysicsSolver
from wht_hto.solvers.direct_solver import factorize_sparse

_HEX_XI_N = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_HEX_ET_N = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_HEX_ZT_N = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

# 4-point Hammer-Stroud quadrature on reference tetrahedron (degree 2; weights sum to 1/6)
_TET10_GP4_A: float = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
_TET10_GP4_B: float = (5.0 - math.sqrt(5.0)) / 20.0
_TET10_GP4: tuple[tuple[float, float, float, float], ...] = (
    (_TET10_GP4_A, _TET10_GP4_B, _TET10_GP4_B, 1.0 / 24.0),
    (_TET10_GP4_B, _TET10_GP4_A, _TET10_GP4_B, 1.0 / 24.0),
    (_TET10_GP4_B, _TET10_GP4_B, _TET10_GP4_A, 1.0 / 24.0),
    (_TET10_GP4_B, _TET10_GP4_B, _TET10_GP4_B, 1.0 / 24.0),
)

# 11-point Keast degree-4 quadrature on reference tetrahedron (exact for deg <= 4; weights sum to 1/6)
_KEAST_W1: float = -74.0 / 5625.0
_KEAST_W2: float = 343.0 / 45000.0
_KEAST_W3: float = 56.0 / 2250.0
_KEAST_A2: float = 11.0 / 14.0
_KEAST_B2: float = 1.0 / 14.0
_KEAST_S3: float = math.sqrt(5.0 / 14.0)
_KEAST_A3: float = 0.25 * (1.0 + _KEAST_S3)
_KEAST_B3: float = 0.25 * (1.0 - _KEAST_S3)
_TET10_MASS_GP11: tuple[tuple[float, float, float, float], ...] = (
    (0.25, 0.25, 0.25, _KEAST_W1),
    (_KEAST_A2, _KEAST_B2, _KEAST_B2, _KEAST_W2),
    (_KEAST_B2, _KEAST_A2, _KEAST_B2, _KEAST_W2),
    (_KEAST_B2, _KEAST_B2, _KEAST_A2, _KEAST_W2),
    (_KEAST_B2, _KEAST_B2, _KEAST_B2, _KEAST_W2),
    (_KEAST_A3, _KEAST_A3, _KEAST_B3, _KEAST_W3),
    (_KEAST_A3, _KEAST_B3, _KEAST_A3, _KEAST_W3),
    (_KEAST_A3, _KEAST_B3, _KEAST_B3, _KEAST_W3),
    (_KEAST_B3, _KEAST_A3, _KEAST_A3, _KEAST_W3),
    (_KEAST_B3, _KEAST_A3, _KEAST_B3, _KEAST_W3),
    (_KEAST_B3, _KEAST_B3, _KEAST_A3, _KEAST_W3),
)


def _tet10_shape_and_derivs(xi: float, et: float, zt: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate canonical 10-node quadratic tetrahedron shape functions and local derivatives.

    Canonical node ordering (Kratos ``SmallDisplacementElement3D10N`` / VTK ``24``):
        corners ``0..3``; edge midnodes ``4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3)``.

    Args:
        xi: Reference coordinate ``L1``.
        et: Reference coordinate ``L2``.
        zt: Reference coordinate ``L3``.

    Returns:
        Tuple ``(N, dN_dxi)`` with shapes ``(10,)`` and ``(3, 10)`` in FP64.
    """
    l0 = 1.0 - xi - et - zt
    l1, l2, l3 = xi, et, zt
    n_vec = np.array(
        [
            l0 * (2.0 * l0 - 1.0),
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            l3 * (2.0 * l3 - 1.0),
            4.0 * l0 * l1,
            4.0 * l1 * l2,
            4.0 * l2 * l0,
            4.0 * l0 * l3,
            4.0 * l1 * l3,
            4.0 * l2 * l3,
        ],
        dtype=np.float64,
    )
    dn_dl0 = np.array([4.0 * l0 - 1.0, 0.0, 0.0, 0.0, 4.0 * l1, 0.0, 4.0 * l2, 4.0 * l3, 0.0, 0.0])
    dn_dl1 = np.array([0.0, 4.0 * l1 - 1.0, 0.0, 0.0, 4.0 * l0, 4.0 * l2, 0.0, 0.0, 4.0 * l3, 0.0])
    dn_dl2 = np.array([0.0, 0.0, 4.0 * l2 - 1.0, 0.0, 0.0, 4.0 * l1, 4.0 * l0, 0.0, 0.0, 4.0 * l3])
    dn_dl3 = np.array([0.0, 0.0, 0.0, 4.0 * l3 - 1.0, 0.0, 0.0, 0.0, 4.0 * l0, 4.0 * l1, 4.0 * l2])
    dn_dxi = np.vstack([dn_dl1 - dn_dl0, dn_dl2 - dn_dl0, dn_dl3 - dn_dl0])
    return n_vec, dn_dxi


_TET10_DN_GP4: tuple[np.ndarray, ...] = tuple(_tet10_shape_and_derivs(x, y, z)[1] for x, y, z, _ in _TET10_GP4)
_TET10_N_DN_MASS11: tuple[tuple[np.ndarray, np.ndarray, float], ...] = tuple(
    (*_tet10_shape_and_derivs(x, y, z), w) for x, y, z, w in _TET10_MASS_GP11
)


def _tet10_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Exact 4-point Hammer-Stroud 30x30 unit-modulus stiffness matrix for one ``tet10`` (FP64)."""
    ke = np.zeros((30, 30), dtype=np.float64)
    for g, dn_dxi in enumerate(_TET10_DN_GP4):
        jac = dn_dxi @ xe
        det_j = float(np.linalg.det(jac))
        if abs(det_j) <= 1e-18:
            raise ValueError(f"Degenerate Tet10 element with det(J)={det_j:.3e} at GP {g}.")
        dn_dx = np.linalg.solve(jac, dn_dxi)
        b_mat = np.zeros((6, 30), dtype=np.float64)
        for a in range(10):
            b_mat[0, 3 * a + 0] = dn_dx[0, a]
            b_mat[1, 3 * a + 1] = dn_dx[1, a]
            b_mat[2, 3 * a + 2] = dn_dx[2, a]
            b_mat[3, 3 * a + 0] = dn_dx[1, a]
            b_mat[3, 3 * a + 1] = dn_dx[0, a]
            b_mat[4, 3 * a + 1] = dn_dx[2, a]
            b_mat[4, 3 * a + 2] = dn_dx[1, a]
            b_mat[5, 3 * a + 0] = dn_dx[2, a]
            b_mat[5, 3 * a + 2] = dn_dx[0, a]
        ke += (b_mat.T @ d_unit @ b_mat) * (abs(det_j) * _TET10_GP4[g][3])
    return 0.5 * (ke + ke.T)


def _tet10_consistent_mass(xe: np.ndarray, rho_mat: float) -> np.ndarray:
    """Exact 11-point Keast degree-4 SPD consistent mass matrix ``30x30`` for one ``tet10`` (FP64)."""
    m10 = np.zeros((10, 10), dtype=np.float64)
    for n_vec, dn_dxi, w in _TET10_N_DN_MASS11:
        det_j = abs(float(np.linalg.det(dn_dxi @ xe)))
        m10 += (w * rho_mat * det_j) * np.outer(n_vec, n_vec)
    m10 = 0.5 * (m10 + m10.T)
    return np.kron(m10, np.eye(3, dtype=np.float64))


def _isotropic_unit_d(nu: float) -> np.ndarray:
    c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return c * np.array(
        [
            [1.0 - nu, nu, nu, 0.0, 0.0, 0.0],
            [nu, 1.0 - nu, nu, 0.0, 0.0, 0.0],
            [nu, nu, 1.0 - nu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu), 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ],
        dtype=np.float64,
    )


def _tet4_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Exact 12x12 unit-modulus stiffness matrix for one 4-node tetrahedron (FP64)."""
    ones = np.ones((4, 1), dtype=np.float64)
    mat = np.hstack([ones, xe])
    det = float(np.linalg.det(mat))
    vol = abs(det) / 6.0
    if vol <= 1e-18:
        raise ValueError(f"Degenerate Tet4 element with volume={vol:.3e}.")
    inv_m = np.linalg.inv(mat)
    # Rows 1, 2, 3 of inv(M) hold [dN/dx, dN/dy, dN/dz] for the 4 nodes
    dN_dx = inv_m[1, :]
    dN_dy = inv_m[2, :]
    dN_dz = inv_m[3, :]
    B = np.zeros((6, 12), dtype=np.float64)
    for a in range(4):
        B[0, 3 * a + 0] = dN_dx[a]
        B[1, 3 * a + 1] = dN_dy[a]
        B[2, 3 * a + 2] = dN_dz[a]
        B[3, 3 * a + 0] = dN_dy[a]
        B[3, 3 * a + 1] = dN_dx[a]
        B[4, 3 * a + 1] = dN_dz[a]
        B[4, 3 * a + 2] = dN_dy[a]
        B[5, 3 * a + 0] = dN_dz[a]
        B[5, 3 * a + 2] = dN_dx[a]
    ke = (B.T @ d_unit @ B) * vol
    return 0.5 * (ke + ke.T)


_HEX_VOIGT_M = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_HEX_GP2 = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
_HEX_GP2_PTS: tuple[tuple[float, float, float], ...] = tuple(
    (xi, et, zt) for xi in _HEX_GP2 for et in _HEX_GP2 for zt in _HEX_GP2
)


def _hex8_dn_dxi(xi: float, et: float, zt: float) -> np.ndarray:
    """Evaluate 3x8 reference derivatives of trilinear H8 shape functions."""
    return np.vstack(
        [
            0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
            0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
            0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
        ]
    )


def _hex8_b_from_dn_dx(dn_dx: np.ndarray) -> np.ndarray:
    """Build 6x24 Voigt strain-displacement matrix from 3x8 spatial derivatives."""
    b_mat = np.zeros((6, 24), dtype=np.float64)
    for a in range(8):
        b_mat[0, 3 * a + 0] = dn_dx[0, a]
        b_mat[1, 3 * a + 1] = dn_dx[1, a]
        b_mat[2, 3 * a + 2] = dn_dx[2, a]
        b_mat[3, 3 * a + 0] = dn_dx[1, a]
        b_mat[3, 3 * a + 1] = dn_dx[0, a]
        b_mat[4, 3 * a + 1] = dn_dx[2, a]
        b_mat[4, 3 * a + 2] = dn_dx[1, a]
        b_mat[5, 3 * a + 0] = dn_dx[2, a]
        b_mat[5, 3 * a + 2] = dn_dx[0, a]
    return b_mat


def _hex8_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Exact 2x2x2 Gauss 24x24 unit-modulus stiffness matrix for one isoparametric Hex8 (FP64)."""
    ke = np.zeros((24, 24), dtype=np.float64)
    for xi, et, zt in _HEX_GP2_PTS:
        dN_dxi = _hex8_dn_dxi(xi, et, zt)
        jac = dN_dxi @ xe
        det_j = float(np.linalg.det(jac))
        if abs(det_j) <= 1e-18:
            raise ValueError(f"Degenerate Hex8 element with det(J)={det_j:.3e}.")
        dN_dx = np.linalg.solve(jac, dN_dxi)
        B = _hex8_b_from_dn_dx(dN_dx)
        ke += (B.T @ d_unit @ B) * abs(det_j)
    return 0.5 * (ke + ke.T)


def _hex8_b_bar_gp_data(
    xe: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Compute volume-averaged ``B-bar`` strain matrices, spatial gradients, and ``|det J|`` at 8 GPs."""
    p_vol = (1.0 / 3.0) * np.outer(_HEX_VOIGT_M, _HEX_VOIGT_M)
    b_list: list[np.ndarray] = []
    dn_dx_list: list[np.ndarray] = []
    det_list: list[float] = []
    b_vol_sum = np.zeros((6, 24), dtype=np.float64)
    vol_sum = 0.0
    for xi, et, zt in _HEX_GP2_PTS:
        dN_dxi = _hex8_dn_dxi(xi, et, zt)
        jac = dN_dxi @ xe
        det_j = abs(float(np.linalg.det(jac)))
        if det_j <= 1e-18:
            raise ValueError(f"Degenerate Hex8 element with det(J)={det_j:.3e}.")
        dN_dx = np.linalg.solve(jac, dN_dxi)
        b_g = _hex8_b_from_dn_dx(dN_dx)
        b_list.append(b_g)
        dn_dx_list.append(dN_dx)
        det_list.append(det_j)
        b_vol_sum += (p_vol @ b_g) * det_j
        vol_sum += det_j
    b_vol_bar = b_vol_sum / vol_sum
    b_bar_list = [b_g - (p_vol @ b_g) + b_vol_bar for b_g in b_list]
    return b_bar_list, dn_dx_list, det_list


def _hex8_b_bar_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Hughes (1980) selective-reduced volumetric ``B-bar`` 24x24 stiffness for distorted Hex8."""
    b_bar_list, _, det_list = _hex8_b_bar_gp_data(xe)
    ke = np.zeros((24, 24), dtype=np.float64)
    for b_bar, det_j in zip(b_bar_list, det_list):
        ke += (b_bar.T @ d_unit @ b_bar) * det_j
    return 0.5 * (ke + ke.T)


def _hex8_q1m6_gp_data(
    xe: np.ndarray, d_unit: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[float]]:
    """Compute patch-test-exact Taylor-Beresford-Wilson ``Q1M6`` stiffness & condensed 8-GP ``B_eff``.

    Uses ``G_inc(xi) = (|det J0| / |det J(xi)|) * J0^{-1} * dN_inc_dxi`` so the integral of
    incompatible strain over any distorted hexahedron vanishes identically (constant-strain patch < 1e-12).
    """
    j0 = _hex8_dn_dxi(0.0, 0.0, 0.0) @ xe
    det_j0 = abs(float(np.linalg.det(j0)))
    if det_j0 <= 1e-18:
        raise ValueError(f"Degenerate Hex8 element at center with det(J0)={det_j0:.3e}.")

    k_uu = np.zeros((24, 24), dtype=np.float64)
    k_ua = np.zeros((24, 9), dtype=np.float64)
    k_aa = np.zeros((9, 9), dtype=np.float64)
    bu_list: list[np.ndarray] = []
    ba_list: list[np.ndarray] = []
    dn_dx_list: list[np.ndarray] = []
    det_list: list[float] = []

    for xi, et, zt in _HEX_GP2_PTS:
        dN_dxi = _hex8_dn_dxi(xi, et, zt)
        jac = dN_dxi @ xe
        det_j = abs(float(np.linalg.det(jac)))
        if det_j <= 1e-18:
            raise ValueError(f"Degenerate Hex8 element with det(J)={det_j:.3e}.")
        dN_dx = np.linalg.solve(jac, dN_dxi)
        b_u = _hex8_b_from_dn_dx(dN_dx)

        # Bubble modes N9=1-xi^2, N10=1-et^2, N11=1-zt^2 -> exact patch-test-preserving gradient map
        dN_inc_dxi = np.diag([-2.0 * xi, -2.0 * et, -2.0 * zt])
        g_inc = (det_j0 / det_j) * np.linalg.solve(j0, dN_inc_dxi)
        b_a = np.zeros((6, 9), dtype=np.float64)
        for m in range(3):
            gx, gy, gz = g_inc[0, m], g_inc[1, m], g_inc[2, m]
            b_a[0, 3 * m + 0] = gx
            b_a[1, 3 * m + 1] = gy
            b_a[2, 3 * m + 2] = gz
            b_a[3, 3 * m + 0] = gy
            b_a[3, 3 * m + 1] = gx
            b_a[4, 3 * m + 1] = gz
            b_a[4, 3 * m + 2] = gy
            b_a[5, 3 * m + 0] = gz
            b_a[5, 3 * m + 2] = gx

        k_uu += (b_u.T @ d_unit @ b_u) * det_j
        k_ua += (b_u.T @ d_unit @ b_a) * det_j
        k_aa += (b_a.T @ d_unit @ b_a) * det_j
        bu_list.append(b_u)
        ba_list.append(b_a)
        dn_dx_list.append(dN_dx)
        det_list.append(det_j)

    k_aa = 0.5 * (k_aa + k_aa.T)
    t_cond = np.linalg.solve(k_aa, k_ua.T)
    ke = 0.5 * ((k_uu - k_ua @ t_cond) + (k_uu - k_ua @ t_cond).T)
    b_eff_list = [b_u - b_a @ t_cond for b_u, b_a in zip(bu_list, ba_list)]
    return ke, b_eff_list, dn_dx_list, det_list


def _hex8_q1m6_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Taylor-Beresford-Wilson ``Q1M6`` statically condensed 24x24 stiffness for distorted Hex8."""
    return _hex8_q1m6_gp_data(xe, d_unit)[0]


@dataclass
class RAdaptivityResult:
    """Result container for iterative Jacobian-guarded ``r``-adaptivity node relocation."""

    initial_compliance_Nmm: float
    final_compliance_Nmm: float
    compliance_history: list[float]
    min_det_j_history: list[float]
    step_sizes_accepted: list[float]
    n_steps_accepted: int
    final_coords: np.ndarray
    final_u_glob: np.ndarray
    elapsed_s: float


class HiDeNNFEMSolver3D(BasePhysicsSolver):
    """Differentiable unstructured 3D Tet4/Tet10/Hex8 HiDeNN-FEM solver with FP64 r-adaptivity (`dC/dX`)."""

    def __init__(
        self,
        mesh: UnstructuredMesh3D,
        fixed_dofs: np.ndarray,
        *,
        e_min_ratio: float = 1e-6,
        penal: float = 3.0,
        hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
    ) -> None:
        if hex_formulation not in ("standard", "b_bar", "q1m6"):
            raise ValueError(
                f"hex_formulation must be one of ('standard', 'b_bar', 'q1m6'), got {hex_formulation!r}."
            )
        self.mesh = mesh
        self.e_min_ratio = float(e_min_ratio)
        self.penal = float(penal)
        self.hex_formulation: Literal["standard", "b_bar", "q1m6"] = hex_formulation
        self.n_nodes = mesh.n_nodes
        self.n_elems = mesh.n_elems
        self.n_dof = 3 * mesh.n_nodes
        self.k_nodes = 4 if mesh.cell_type == "tet4" else (10 if mesh.cell_type == "tet10" else 8)
        self.n_edof = 3 * self.k_nodes

        fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
        if fd.size > 0 and (np.any(fd < 0) or np.any(fd >= self.n_dof)):
            raise ValueError("fixed_dofs contains out-of-range DOF indices.")
        self.fixed_dofs = fd
        mask = np.ones(self.n_dof, dtype=bool)
        if fd.size > 0:
            mask[fd] = False
        self.free_dofs = np.flatnonzero(mask)

        self.d_unit = _isotropic_unit_d(mesh.nu)
        self.edofs = np.empty((self.n_elems, self.n_edof), dtype=np.int64)
        for a in range(self.k_nodes):
            self.edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
            self.edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
            self.edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

        self.Ke_unit_list = np.empty((self.n_elems, self.n_edof, self.n_edof), dtype=np.float64)
        for e in range(self.n_elems):
            xe = mesh.coords[mesh.conn[e]]
            if mesh.cell_type == "tet4":
                self.Ke_unit_list[e] = _tet4_unit_stiffness(xe, self.d_unit)
            elif mesh.cell_type == "tet10":
                self.Ke_unit_list[e] = _tet10_unit_stiffness(xe, self.d_unit)
            elif self.hex_formulation == "b_bar":
                self.Ke_unit_list[e] = _hex8_b_bar_unit_stiffness(xe, self.d_unit)
            elif self.hex_formulation == "q1m6":
                self.Ke_unit_list[e] = _hex8_q1m6_unit_stiffness(xe, self.d_unit)
            else:
                self.Ke_unit_list[e] = _hex8_unit_stiffness(xe, self.d_unit)

        self._rows = np.repeat(self.edofs, self.n_edof, axis=1).ravel()
        self._cols = np.tile(self.edofs, (1, self.n_edof)).ravel()

    def _element_moduli(self, rho_field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rf = np.asarray(rho_field, dtype=np.float64).ravel()
        if rf.size != self.n_elems:
            raise ValueError(f"rho_field must have {self.n_elems} elements, got {rf.size}.")
        e_min = self.e_min_ratio * self.mesh.E0
        e_el = e_min + (rf ** self.penal) * (self.mesh.E0 - e_min)
        de_dr = self.penal * (rf ** (self.penal - 1.0)) * (self.mesh.E0 - e_min)
        return rf, e_el, de_dr

    def assemble_K(self, rho_field: np.ndarray) -> csc_matrix:
        """Assemble global sparse CSC stiffness matrix `K(rho)` in FP64 (`N/mm`)."""
        _, e_el, _ = self._element_moduli(rho_field)
        vals = (e_el[:, None, None] * self.Ke_unit_list).ravel()
        return coo_matrix((vals, (self._rows, self._cols)), shape=(self.n_dof, self.n_dof)).tocsc()

    def assemble_consistent_M(self, rho_field: np.ndarray | None = None) -> csc_matrix:
        """Assemble global SPD consistent mass matrix ``M`` in FP64 (``tonne``).

        Uses exact 11-point Keast degree-4 quadrature for ``tet10`` (strictly SPD, avoiding
        negative corner masses from row-sum lumping), exact analytical ``(I + 11^T)/20 * m_e``
        for ``tet4``, and 2x2x2 Gauss quadrature for ``hex8``.

        Args:
            rho_field: Optional element density scaling ``(n_elems,)``; defaults to solid ``1.0``.

        Returns:
            Symmetric positive-definite CSC mass matrix of shape ``(n_dof, n_dof)``.
        """
        if rho_field is None:
            rf = np.ones(self.n_elems, dtype=np.float64)
        else:
            rf = np.asarray(rho_field, dtype=np.float64).ravel()
            if rf.size != self.n_elems:
                raise ValueError(f"rho_field must have {self.n_elems} elements, got {rf.size}.")

        me_list = np.empty((self.n_elems, self.n_edof, self.n_edof), dtype=np.float64)
        if self.mesh.cell_type == "tet10":
            for e in range(self.n_elems):
                xe = self.mesh.coords[self.mesh.conn[e]]
                me_list[e] = rf[e] * _tet10_consistent_mass(xe, self.mesh.rho_mat)
        elif self.mesh.cell_type == "tet4":
            vols = self.mesh.elem_volumes
            base4 = (np.eye(4, dtype=np.float64) + 1.0) / 20.0
            for e in range(self.n_elems):
                m_e = rf[e] * self.mesh.rho_mat * float(vols[e])
                me_list[e] = np.kron(m_e * base4, np.eye(3, dtype=np.float64))
        else:
            gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
            n_dn_gp = []
            for xi in gp:
                for et in gp:
                    for zt in gp:
                        n_v = 0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt)
                        dn = np.vstack(
                            [
                                0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
                                0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
                                0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
                            ]
                        )
                        n_dn_gp.append((n_v, dn))
            for e in range(self.n_elems):
                xe = self.mesh.coords[self.mesh.conn[e]]
                m8 = np.zeros((8, 8), dtype=np.float64)
                for n_v, dn in n_dn_gp:
                    det_j = abs(float(np.linalg.det(dn @ xe)))
                    m8 += (rf[e] * self.mesh.rho_mat * det_j) * np.outer(n_v, n_v)
                me_list[e] = np.kron(0.5 * (m8 + m8.T), np.eye(3, dtype=np.float64))

        m_mat = coo_matrix((me_list.ravel(), (self._rows, self._cols)), shape=(self.n_dof, self.n_dof)).tocsc()
        return 0.5 * (m_mat + m_mat.T)

    def solve_static(self, rho_field: np.ndarray, load_spec: Any) -> dict[str, Any]:
        """Solve `K(rho) u = f` via sparse LU and return compliance, field, and adjoint `dC/drho`."""
        t0 = time.perf_counter()
        if isinstance(load_spec, dict):
            f_glob = np.asarray(load_spec["f_glob"], dtype=np.float64).ravel()
        else:
            f_glob = np.asarray(load_spec, dtype=np.float64).ravel()
        if f_glob.size != self.n_dof:
            raise ValueError(f"load vector must have length {self.n_dof}, got {f_glob.size}.")

        _, e_el, de_dr = self._element_moduli(rho_field)
        k_glob = self.assemble_K(rho_field)
        k_ff = k_glob[self.free_dofs][:, self.free_dofs].tocsc()
        u = np.zeros(self.n_dof, dtype=np.float64)
        u[self.free_dofs] = factorize_sparse(k_ff, matrix_type="spd").solve(f_glob[self.free_dofs])

        ue = u[self.edofs]
        ce = np.einsum("ei,eij,ej->e", ue, self.Ke_unit_list, ue)
        comp = float(f_glob @ u)
        grad_rho = -de_dr * ce
        max_disp = float(np.max(np.linalg.norm(u.reshape(self.n_nodes, 3), axis=1)))
        return {
            "u_glob": u,
            "compliance_Nmm": comp,
            "elem_strain_energies": ce,
            "elem_moduli_mpa": e_el,
            "grad_rho": grad_rho,
            "max_disp_mm": max_disp,
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def compute_node_coordinate_sensitivity(self, rho_field: np.ndarray, u_glob: np.ndarray) -> np.ndarray:
        """Compute exact r-adaptivity nodal gradient `dC/dX` `(n_nodes, 3)` via JAX FP64 AD.

        Uses the exact adjoint identity for self-adjoint compliance `C = u^T K(X) u`:
            `dC/dX = -d/dX [ sum_e E_e * u_e^T Ke_unit(X_e) u_e ]`.
        """
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        _, e_el, _ = self._element_moduli(rho_field)
        u_arr = np.asarray(u_glob, dtype=np.float64).ravel()
        if u_arr.size != self.n_dof:
            raise ValueError(f"u_glob must have length {self.n_dof}, got {u_arr.size}.")

        coords_j = jnp.asarray(self.mesh.coords, dtype=jnp.float64)
        conn_j = jnp.asarray(self.mesh.conn, dtype=jnp.int64)
        ue_j = jnp.asarray(u_arr[self.edofs], dtype=jnp.float64)
        e_el_j = jnp.asarray(e_el, dtype=jnp.float64)
        d_j = jnp.asarray(self.d_unit, dtype=jnp.float64)

        def _strain_energy_voigt(grad_u: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.array(
                [
                    grad_u[0, 0],
                    grad_u[1, 1],
                    grad_u[2, 2],
                    grad_u[0, 1] + grad_u[1, 0],
                    grad_u[1, 2] + grad_u[2, 1],
                    grad_u[0, 2] + grad_u[2, 0],
                ],
                dtype=jnp.float64,
            )
            return eps @ (d_j @ eps)

        if self.mesh.cell_type == "tet10":
            dn_gp4_j = jnp.asarray(np.stack(_TET10_DN_GP4, axis=0), dtype=jnp.float64)  # (4, 3, 10)

            def _elem_energy_tet10(xe: jnp.ndarray, ue_e: jnp.ndarray) -> jnp.ndarray:
                u_mat = ue_e.reshape(10, 3)

                def _gp_contrib(dn_dxi: jnp.ndarray) -> jnp.ndarray:
                    jac = dn_dxi @ xe
                    det_j = jnp.abs(jnp.linalg.det(jac))
                    dn_dx = jnp.linalg.solve(jac, dn_dxi)
                    grad_u = u_mat.T @ dn_dx.T
                    return _strain_energy_voigt(grad_u) * (det_j * (1.0 / 24.0))

                return jnp.sum(jax.vmap(_gp_contrib)(dn_gp4_j))

            def _total_energy(x_all: jnp.ndarray) -> jnp.ndarray:
                xe_all = x_all[conn_j]
                ee = jax.vmap(_elem_energy_tet10)(xe_all, ue_j)
                return jnp.sum(e_el_j * ee)
        elif self.mesh.cell_type == "tet4":
            def _elem_energy_tet4(xe: jnp.ndarray, ue_e: jnp.ndarray) -> jnp.ndarray:
                mat = jnp.concatenate([jnp.ones((4, 1), dtype=jnp.float64), xe], axis=1)
                vol = jnp.abs(jnp.linalg.det(mat)) / 6.0
                inv_m = jnp.linalg.inv(mat)
                dn_dx = inv_m[1:, :]  # (3, 4)
                u_mat = ue_e.reshape(4, 3)
                grad_u = u_mat.T @ dn_dx.T  # (3, 3): grad_u[i, j] = du_i / dx_j
                return _strain_energy_voigt(grad_u) * vol

            def _total_energy(x_all: jnp.ndarray) -> jnp.ndarray:
                xe_all = x_all[conn_j]
                ee = jax.vmap(_elem_energy_tet4)(xe_all, ue_j)
                return jnp.sum(e_el_j * ee)
        else:
            gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
            dn_list = []
            for xi in gp:
                for et in gp:
                    for zt in gp:
                        dn_list.append(
                            np.vstack(
                                [
                                    0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
                                    0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
                                    0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
                                ]
                            )
                        )
            dn_gp_j = jnp.asarray(np.stack(dn_list, axis=0), dtype=jnp.float64)  # (8, 3, 8)
            if self.hex_formulation == "b_bar":
                p_vol_j = jnp.asarray((1.0 / 3.0) * np.outer(_HEX_VOIGT_M, _HEX_VOIGT_M), dtype=jnp.float64)

                def _b_from_dn_j(dn_dx: jnp.ndarray) -> jnp.ndarray:
                    b = jnp.zeros((6, 24), dtype=jnp.float64)
                    for a in range(8):
                        b = b.at[0, 3 * a + 0].set(dn_dx[0, a])
                        b = b.at[1, 3 * a + 1].set(dn_dx[1, a])
                        b = b.at[2, 3 * a + 2].set(dn_dx[2, a])
                        b = b.at[3, 3 * a + 0].set(dn_dx[1, a])
                        b = b.at[3, 3 * a + 1].set(dn_dx[0, a])
                        b = b.at[4, 3 * a + 1].set(dn_dx[2, a])
                        b = b.at[4, 3 * a + 2].set(dn_dx[1, a])
                        b = b.at[5, 3 * a + 0].set(dn_dx[2, a])
                        b = b.at[5, 3 * a + 2].set(dn_dx[0, a])
                    return b

                def _elem_energy_hex8_bbar(xe: jnp.ndarray, ue_e: jnp.ndarray) -> jnp.ndarray:
                    def _gp_b_det(dn_dxi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
                        jac = dn_dxi @ xe
                        det_j = jnp.abs(jnp.linalg.det(jac))
                        dn_dx = jnp.linalg.solve(jac, dn_dxi)
                        return _b_from_dn_j(dn_dx), det_j

                    b_all, det_all = jax.vmap(_gp_b_det)(dn_gp_j)  # (8, 6, 24), (8,)
                    b_vol_all = jax.vmap(lambda bg: p_vol_j @ bg)(b_all)
                    b_vol_bar = jnp.sum(b_vol_all * det_all[:, None, None], axis=0) / jnp.sum(det_all)
                    b_bar_all = b_all - b_vol_all + b_vol_bar[None, :, :]
                    eps_all = jax.vmap(lambda bb: bb @ ue_e)(b_bar_all)
                    return jnp.sum(jax.vmap(lambda e: e @ (d_j @ e))(eps_all) * det_all)

                def _total_energy(x_all: jnp.ndarray) -> jnp.ndarray:
                    xe_all = x_all[conn_j]
                    ee = jax.vmap(_elem_energy_hex8_bbar)(xe_all, ue_j)
                    return jnp.sum(e_el_j * ee)
            elif self.hex_formulation == "q1m6":
                dn0_j = jnp.asarray(_hex8_dn_dxi(0.0, 0.0, 0.0), dtype=jnp.float64)
                dn_inc_all_j = jnp.asarray(
                    np.stack([np.diag([-2.0 * xi, -2.0 * et, -2.0 * zt]) for xi, et, zt in _HEX_GP2_PTS], axis=0),
                    dtype=jnp.float64,
                )

                def _b_from_dn_j(dn_dx: jnp.ndarray) -> jnp.ndarray:
                    b = jnp.zeros((6, 24), dtype=jnp.float64)
                    for a in range(8):
                        b = b.at[0, 3 * a + 0].set(dn_dx[0, a])
                        b = b.at[1, 3 * a + 1].set(dn_dx[1, a])
                        b = b.at[2, 3 * a + 2].set(dn_dx[2, a])
                        b = b.at[3, 3 * a + 0].set(dn_dx[1, a])
                        b = b.at[3, 3 * a + 1].set(dn_dx[0, a])
                        b = b.at[4, 3 * a + 1].set(dn_dx[2, a])
                        b = b.at[4, 3 * a + 2].set(dn_dx[1, a])
                        b = b.at[5, 3 * a + 0].set(dn_dx[2, a])
                        b = b.at[5, 3 * a + 2].set(dn_dx[0, a])
                    return b

                def _ba_from_g_j(g_inc: jnp.ndarray) -> jnp.ndarray:
                    ba = jnp.zeros((6, 9), dtype=jnp.float64)
                    for m in range(3):
                        gx, gy, gz = g_inc[0, m], g_inc[1, m], g_inc[2, m]
                        ba = ba.at[0, 3 * m + 0].set(gx)
                        ba = ba.at[1, 3 * m + 1].set(gy)
                        ba = ba.at[2, 3 * m + 2].set(gz)
                        ba = ba.at[3, 3 * m + 0].set(gy)
                        ba = ba.at[3, 3 * m + 1].set(gx)
                        ba = ba.at[4, 3 * m + 1].set(gz)
                        ba = ba.at[4, 3 * m + 2].set(gy)
                        ba = ba.at[5, 3 * m + 0].set(gz)
                        ba = ba.at[5, 3 * m + 2].set(gx)
                    return ba

                def _elem_energy_hex8_q1m6(xe: jnp.ndarray, ue_e: jnp.ndarray) -> jnp.ndarray:
                    j0 = dn0_j @ xe
                    det_j0 = jnp.abs(jnp.linalg.det(j0))

                    def _gp_mats(
                        dn_dxi: jnp.ndarray, dn_inc_dxi: jnp.ndarray
                    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                        jac = dn_dxi @ xe
                        det_j = jnp.abs(jnp.linalg.det(jac))
                        dn_dx = jnp.linalg.solve(jac, dn_dxi)
                        b_u = _b_from_dn_j(dn_dx)
                        g_inc = (det_j0 / det_j) * jnp.linalg.solve(j0, dn_inc_dxi)
                        b_a = _ba_from_g_j(g_inc)
                        k_uu = (b_u.T @ d_j @ b_u) * det_j
                        k_ua = (b_u.T @ d_j @ b_a) * det_j
                        k_aa = (b_a.T @ d_j @ b_a) * det_j
                        return k_uu, k_ua, k_aa

                    k_uu_all, k_ua_all, k_aa_all = jax.vmap(_gp_mats)(dn_gp_j, dn_inc_all_j)
                    k_uu = jnp.sum(k_uu_all, axis=0)
                    k_ua = jnp.sum(k_ua_all, axis=0)
                    k_aa = jnp.sum(k_aa_all, axis=0)
                    k_aa = 0.5 * (k_aa + k_aa.T)
                    alpha = -jnp.linalg.solve(k_aa, k_ua.T @ ue_e)
                    return ue_e @ (k_uu @ ue_e + k_ua @ alpha)

                def _total_energy(x_all: jnp.ndarray) -> jnp.ndarray:
                    xe_all = x_all[conn_j]
                    ee = jax.vmap(_elem_energy_hex8_q1m6)(xe_all, ue_j)
                    return jnp.sum(e_el_j * ee)
            else:
                def _elem_energy_hex8(xe: jnp.ndarray, ue_e: jnp.ndarray) -> jnp.ndarray:
                    u_mat = ue_e.reshape(8, 3)

                    def _gp_contrib(dn_dxi: jnp.ndarray) -> jnp.ndarray:
                        jac = dn_dxi @ xe
                        det_j = jnp.abs(jnp.linalg.det(jac))
                        dn_dx = jnp.linalg.solve(jac, dn_dxi)
                        grad_u = u_mat.T @ dn_dx.T
                        return _strain_energy_voigt(grad_u) * det_j

                    return jnp.sum(jax.vmap(_gp_contrib)(dn_gp_j))

                def _total_energy(x_all: jnp.ndarray) -> jnp.ndarray:
                    xe_all = x_all[conn_j]
                    ee = jax.vmap(_elem_energy_hex8)(xe_all, ue_j)
                    return jnp.sum(e_el_j * ee)

        grad_x = -jax.grad(_total_energy)(coords_j)
        return np.asarray(grad_x, dtype=np.float64)

    def _compute_min_det_j(self, coords: np.ndarray) -> float:
        """Return minimum signed Jacobian determinant across all elements (positive iff uninverted)."""
        if self.mesh.cell_type == "tet4":
            min_det = float("inf")
            ones = np.ones((4, 1), dtype=np.float64)
            for e in range(self.n_elems):
                xe = coords[self.mesh.conn[e]]
                det_v = float(np.linalg.det(np.hstack([ones, xe]))) / 6.0
                min_det = min(min_det, det_v)
            return min_det

        if self.mesh.cell_type == "tet10":
            min_det = float("inf")
            for e in range(self.n_elems):
                xe = coords[self.mesh.conn[e]]
                for dn_dxi in _TET10_DN_GP4:
                    det_j = float(np.linalg.det(dn_dxi @ xe))
                    min_det = min(min_det, det_j)
            return min_det

        gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        dn_gp = []
        for xi in gp:
            for et in gp:
                for zt in gp:
                    dn_gp.append(
                        np.vstack(
                            [
                                0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
                                0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
                                0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
                            ]
                        )
                    )
        min_det = float("inf")
        for e in range(self.n_elems):
            xe = coords[self.mesh.conn[e]]
            for dn_dxi in dn_gp:
                det_j = float(np.linalg.det(dn_dxi @ xe))
                min_det = min(min_det, det_j)
        return min_det

    def rebuild_stiffness_from_coords(self, new_coords: np.ndarray) -> float:
        """Rebuild unit element stiffness matrices after verifying strictly positive Jacobians.

        If any element becomes inverted/degenerate (``det(J) <= 0``), leaves solver state intact
        and returns the non-positive minimum determinant.
        """
        c_arr = np.asarray(new_coords, dtype=np.float64)
        if c_arr.shape != self.mesh.coords.shape:
            raise ValueError(f"Expected coords shape {self.mesh.coords.shape}, got {c_arr.shape}.")
        min_det_j = self._compute_min_det_j(c_arr)
        if not np.isfinite(min_det_j) or min_det_j <= 0.0:
            return float(min_det_j)
        new_ke = np.empty_like(self.Ke_unit_list)
        for e in range(self.n_elems):
            xe = c_arr[self.mesh.conn[e]]
            if self.mesh.cell_type == "tet4":
                new_ke[e] = _tet4_unit_stiffness(xe, self.d_unit)
            elif self.mesh.cell_type == "tet10":
                new_ke[e] = _tet10_unit_stiffness(xe, self.d_unit)
            elif self.hex_formulation == "b_bar":
                new_ke[e] = _hex8_b_bar_unit_stiffness(xe, self.d_unit)
            elif self.hex_formulation == "q1m6":
                new_ke[e] = _hex8_q1m6_unit_stiffness(xe, self.d_unit)
            else:
                new_ke[e] = _hex8_unit_stiffness(xe, self.d_unit)
        self.mesh = UnstructuredMesh3D(
            coords=c_arr.copy(),
            conn=self.mesh.conn,
            cell_type=self.mesh.cell_type,
            E0=self.mesh.E0,
            nu=self.mesh.nu,
            rho_mat=self.mesh.rho_mat,
        )
        self.Ke_unit_list = new_ke
        return float(min_det_j)

    def _default_movable_mask(self, f_glob: np.ndarray) -> np.ndarray:
        """Default interior-node mask excluding bbox faces, constrained nodes, and loaded nodes."""
        c = self.mesh.coords
        bmin = np.min(c, axis=0)
        bmax = np.max(c, axis=0)
        span = np.maximum(bmax - bmin, 1e-12)
        tol = 1e-6 * span
        on_bbox = np.any((c <= bmin[None, :] + tol[None, :]) | (c >= bmax[None, :] - tol[None, :]), axis=1)
        movable = ~on_bbox
        if self.fixed_dofs.size > 0:
            movable[np.unique(self.fixed_dofs // 3)] = False
        f_mat = np.asarray(f_glob, dtype=np.float64).reshape(self.n_nodes, 3)
        loaded = np.linalg.norm(f_mat, axis=1) > 1e-15
        movable[loaded] = False
        return movable

    def run_r_adaptivity_steps(
        self,
        rho_field: np.ndarray,
        f_glob: np.ndarray,
        *,
        movable_node_mask: np.ndarray | None = None,
        n_steps: int = 5,
        step_scale: float = 0.15,
        max_backtrack: int = 8,
        min_det_j_ratio: float = 0.25,
    ) -> RAdaptivityResult:
        """Run iterative ``r``-adaptivity minimizing total potential energy ``Pi(X) = -0.5 C(X)``.

        Moves movable nodes strictly along the **+dC/dX ascending compliance direction** with
        backtracking line search enforcing positive Jacobians (``min det(J) >= ratio * init``)
        and strict potential energy decrease (``C_try > C_cur``).
        """
        t0 = time.perf_counter()
        f_vec = np.asarray(f_glob, dtype=np.float64).ravel()
        rf = np.asarray(rho_field, dtype=np.float64).ravel()
        if movable_node_mask is None:
            movable = self._default_movable_mask(f_vec)
        else:
            movable = np.asarray(movable_node_mask, dtype=bool).ravel()
            if movable.size != self.n_nodes:
                raise ValueError(f"movable_node_mask must have length {self.n_nodes}, got {movable.size}.")

        # Estimate characteristic element edge length from first element bounding box
        xe0 = self.mesh.coords[self.mesh.conn[0]]
        h_char = max(float(np.mean(np.max(xe0, axis=0) - np.min(xe0, axis=0))), 1e-9)
        if h_char <= 1e-8:
            span = np.max(self.mesh.coords, axis=0) - np.min(self.mesh.coords, axis=0)
            h_char = float(np.linalg.norm(span)) / max(float(self.n_elems) ** (1.0 / 3.0), 1.0)

        init_det_j = self._compute_min_det_j(self.mesh.coords)
        det_j_floor = max(float(min_det_j_ratio) * init_det_j, 1e-18)

        cur_sol = self.solve_static(rf, f_vec)
        c_init = float(cur_sol["compliance_Nmm"])
        c_cur = c_init
        u_cur = np.asarray(cur_sol["u_glob"], dtype=np.float64)
        det_cur = init_det_j
        c_hist = [c_cur]
        det_hist = [det_cur]
        step_hist: list[float] = []
        accepted = 0

        if np.any(movable) and n_steps > 0:
            for _ in range(int(n_steps)):
                grad_x = self.compute_node_coordinate_sensitivity(rf, u_cur).copy()
                grad_x[~movable, :] = 0.0
                norms = np.linalg.norm(grad_x, axis=1)
                g_max = float(np.max(norms))
                if not np.isfinite(g_max) or g_max <= 1e-30:
                    break
                # Ascent direction for compliance C(X) == descent direction for potential energy Pi(X)
                direction = grad_x / g_max
                base_disp = float(step_scale) * h_char
                old_coords = self.mesh.coords.copy()
                old_ke = self.Ke_unit_list.copy()

                step_ok = False
                for bt in range(max(1, int(max_backtrack))):
                    alpha = 0.5 ** bt
                    try_coords = old_coords + (alpha * base_disp) * direction
                    min_dj = self._compute_min_det_j(try_coords)
                    if not np.isfinite(min_dj) or min_dj < det_j_floor:
                        continue
                    rebuilt_dj = self.rebuild_stiffness_from_coords(try_coords)
                    if not np.isfinite(rebuilt_dj) or rebuilt_dj < det_j_floor:
                        self.mesh = UnstructuredMesh3D(
                            coords=old_coords,
                            conn=self.mesh.conn,
                            cell_type=self.mesh.cell_type,
                            E0=self.mesh.E0,
                            nu=self.mesh.nu,
                            rho_mat=self.mesh.rho_mat,
                        )
                        self.Ke_unit_list = old_ke
                        continue
                    try_sol = self.solve_static(rf, f_vec)
                    c_try = float(try_sol["compliance_Nmm"])
                    if np.isfinite(c_try) and c_try > c_cur * (1.0 + 1e-12):
                        c_cur = c_try
                        u_cur = np.asarray(try_sol["u_glob"], dtype=np.float64)
                        det_cur = rebuilt_dj
                        c_hist.append(c_cur)
                        det_hist.append(det_cur)
                        step_hist.append(alpha * base_disp)
                        accepted += 1
                        step_ok = True
                        break
                    # Reject and restore exact prior geometry and stiffness
                    self.mesh = UnstructuredMesh3D(
                        coords=old_coords,
                        conn=self.mesh.conn,
                        cell_type=self.mesh.cell_type,
                        E0=self.mesh.E0,
                        nu=self.mesh.nu,
                        rho_mat=self.mesh.rho_mat,
                    )
                    self.Ke_unit_list = old_ke
                if not step_ok:
                    break

        return RAdaptivityResult(
            initial_compliance_Nmm=c_init,
            final_compliance_Nmm=c_cur,
            compliance_history=c_hist,
            min_det_j_history=det_hist,
            step_sizes_accepted=step_hist,
            n_steps_accepted=accepted,
            final_coords=self.mesh.coords.copy(),
            final_u_glob=u_cur,
            elapsed_s=float(time.perf_counter() - t0),
        )

    def _von_mises_from_grad_u(self, e_mod: float, grad_u: np.ndarray) -> float:
        """Compute scalar von Mises stress (MPa) from displacement gradient ``du_i/dx_j``."""
        eps = np.array(
            [
                grad_u[0, 0],
                grad_u[1, 1],
                grad_u[2, 2],
                grad_u[0, 1] + grad_u[1, 0],
                grad_u[1, 2] + grad_u[2, 1],
                grad_u[0, 2] + grad_u[2, 0],
            ],
            dtype=np.float64,
        )
        sig = e_mod * (self.d_unit @ eps)
        sxx, syy, szz, sxy, syz, szx = sig
        vm_sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            sxy**2 + syz**2 + szx**2
        )
        return math.sqrt(max(float(vm_sq), 0.0))

    def compute_element_von_mises(self, rho_field: np.ndarray, u_glob: np.ndarray) -> np.ndarray:
        """Compute element-centroid 3D von Mises stress ``(n_elems,)`` in MPa (FP64)."""
        _, e_el, _ = self._element_moduli(rho_field)
        u_arr = np.asarray(u_glob, dtype=np.float64).ravel()
        if u_arr.size != self.n_dof:
            raise ValueError(f"u_glob must have length {self.n_dof}, got {u_arr.size}.")

        vm = np.zeros(self.n_elems, dtype=np.float64)
        ones4 = np.ones((4, 1), dtype=np.float64)
        _, dn_tet10_center = _tet10_shape_and_derivs(0.25, 0.25, 0.25)
        dn_hex_center = np.vstack(
            [
                0.125 * _HEX_XI_N,
                0.125 * _HEX_ET_N,
                0.125 * _HEX_ZT_N,
            ]
        )
        for e in range(self.n_elems):
            xe = self.mesh.coords[self.mesh.conn[e]]
            ue_mat = u_arr[self.edofs[e]].reshape(self.k_nodes, 3)
            if self.mesh.cell_type == "tet4":
                inv_m = np.linalg.inv(np.hstack([ones4, xe]))
                dn_dx = inv_m[1:, :]
            elif self.mesh.cell_type == "tet10":
                jac = dn_tet10_center @ xe
                dn_dx = np.linalg.solve(jac, dn_tet10_center)
            else:
                jac = dn_hex_center @ xe
                dn_dx = np.linalg.solve(jac, dn_hex_center)
            vm[e] = self._von_mises_from_grad_u(float(e_el[e]), ue_mat.T @ dn_dx.T)
        return vm

    def compute_element_von_mises_gp(
        self, rho_field: np.ndarray, u_glob: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Gauss-point von Mises stresses (MPa) for every element in FP64.

        - ``tet4``: constant strain, shape ``(n_elems, 1)``.
        - ``tet10``: 4 Hammer-Stroud Gauss points, shape ``(n_elems, 4)``.
        - ``hex8``: 8 ``2x2x2`` Gauss points, shape ``(n_elems, 8)``.

        Returns:
            Tuple ``(vm_gp_max, vm_gp_all)`` with shapes ``(n_elems,)`` and ``(n_elems, n_gp)``.
        """
        _, e_el, _ = self._element_moduli(rho_field)
        u_arr = np.asarray(u_glob, dtype=np.float64).ravel()
        if u_arr.size != self.n_dof:
            raise ValueError(f"u_glob must have length {self.n_dof}, got {u_arr.size}.")

        if self.mesh.cell_type == "tet4":
            vm_c = self.compute_element_von_mises(rho_field, u_arr)
            return vm_c.copy(), vm_c[:, None]

        if self.mesh.cell_type == "tet10":
            vm_all = np.empty((self.n_elems, 4), dtype=np.float64)
            for e in range(self.n_elems):
                xe = self.mesh.coords[self.mesh.conn[e]]
                ue_mat = u_arr[self.edofs[e]].reshape(10, 3)
                ee = float(e_el[e])
                for g, dn_dxi in enumerate(_TET10_DN_GP4):
                    dn_dx = np.linalg.solve(dn_dxi @ xe, dn_dxi)
                    vm_all[e, g] = self._von_mises_from_grad_u(ee, ue_mat.T @ dn_dx.T)
            return np.max(vm_all, axis=1), vm_all

        gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        dn_gp = [
            np.vstack(
                [
                    0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
                    0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
                    0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
                ]
            )
            for xi in gp
            for et in gp
            for zt in gp
        ]
        vm_all = np.empty((self.n_elems, 8), dtype=np.float64)
        for e in range(self.n_elems):
            xe = self.mesh.coords[self.mesh.conn[e]]
            ue_flat = u_arr[self.edofs[e]]
            ee = float(e_el[e])
            if self.hex_formulation == "b_bar":
                b_eff_list, _, _ = _hex8_b_bar_gp_data(xe)
            elif self.hex_formulation == "q1m6":
                _, b_eff_list, _, _ = _hex8_q1m6_gp_data(xe, self.d_unit)
            else:
                b_eff_list = None
            if b_eff_list is not None:
                d_mat = ee * self.d_unit
                for g, b_eff in enumerate(b_eff_list):
                    sxx, syy, szz, sxy, syz, szx = d_mat @ (b_eff @ ue_flat)
                    vm_all[e, g] = math.sqrt(
                        max(
                            0.0,
                            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                            + 3.0 * (sxy**2 + syz**2 + szx**2),
                        )
                    )
            else:
                ue_mat = ue_flat.reshape(8, 3)
                for g, dn_dxi in enumerate(dn_gp):
                    dn_dx = np.linalg.solve(dn_dxi @ xe, dn_dxi)
                    vm_all[e, g] = self._von_mises_from_grad_u(ee, ue_mat.T @ dn_dx.T)
        return np.max(vm_all, axis=1), vm_all
