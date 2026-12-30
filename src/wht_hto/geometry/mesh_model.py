"""3D structured H8 mesh model with unit-modulus element stiffness, sparse assembly, and design/non-design masks."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse

HexFormulation = Literal["standard", "b_bar", "q1m6"]

_HEX_XI_N = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
_HEX_ET_N = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
_HEX_ZT_N = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
_VOIGT_M = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _isotropic_elastic_matrix(E: float, nu: float) -> np.ndarray:
    """Build 6x6 isotropic linear-elastic constitutive matrix ``D`` in FP64."""
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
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


def _hex8_b_matrix_rect(xi: float, et: float, zt: float, dx: float, dy: float, dz: float) -> np.ndarray:
    """Evaluate 6x24 strain-displacement matrix ``B`` on a rectangular H8 element."""
    dN_dx = 0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt) * (2.0 / dx)
    dN_dy = 0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt) * (2.0 / dy)
    dN_dz = 0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N * (2.0 / dz)
    B = np.zeros((6, 24), dtype=np.float64)
    for a in range(8):
        B[0, 3 * a + 0] = dN_dx[a]
        B[1, 3 * a + 1] = dN_dy[a]
        B[2, 3 * a + 2] = dN_dz[a]
        B[3, 3 * a + 0] = dN_dy[a]
        B[3, 3 * a + 1] = dN_dx[a]
        B[4, 3 * a + 1] = dN_dz[a]
        B[4, 3 * a + 2] = dN_dy[a]
        B[5, 3 * a + 0] = dN_dz[a]
        B[5, 3 * a + 2] = dN_dx[a]
    return B


def unit_h8_b_bar_stiffness_and_stress(
    dx: float, dy: float, dz: float, E0: float, nu: float = 0.33
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Hughes (1980) ``B-bar`` H8 unit stiffness and centroid/8-GP stress operators.

    Replaces the dilatational part of ``B(xi_g)`` at every ``2x2x2`` Gauss point with its
    element-averaged volumetric strain operator to eliminate volumetric locking for
    near-incompressible materials (``nu -> 0.5``) while preserving exact 6 RBMs and patch test.

    Args:
        dx: Element length along X (mm).
        dy: Element length along Y (mm).
        dz: Element length along Z (mm).
        E0: Base solid Young's modulus (MPa).
        nu: Poisson's ratio in ``[0, 0.5)``.

    Returns:
        Tuple ``(Ke_unit, S0_centroid, S0_gp)`` with shapes ``(24, 24)``, ``(6, 24)``, ``(8, 6, 24)``.
    """
    D_unit = _isotropic_elastic_matrix(1.0, nu)
    D0 = E0 * D_unit
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    detJ = 0.125 * dx * dy * dz
    p_vol = (1.0 / 3.0) * np.outer(_VOIGT_M, _VOIGT_M)

    b_list = [_hex8_b_matrix_rect(xi, et, zt, dx, dy, dz) for xi in gp for et in gp for zt in gp]
    b_vol_list = [p_vol @ b_g for b_g in b_list]
    b_vol_bar = sum(b_vol_list) / 8.0

    ke = np.zeros((24, 24), dtype=np.float64)
    s0_gp = np.empty((8, 6, 24), dtype=np.float64)
    for g, (b_g, b_vol_g) in enumerate(zip(b_list, b_vol_list)):
        b_bar = b_g - b_vol_g + b_vol_bar
        ke += (b_bar.T @ D_unit @ b_bar) * detJ
        s0_gp[g] = D0 @ b_bar

    s0_centroid = unit_h8_centroid_stress_matrix(dx, dy, dz, E0, nu)
    return 0.5 * (ke + ke.T), s0_centroid, s0_gp


def unit_h8_q1m6_stiffness_and_stress(
    dx: float, dy: float, dz: float, E0: float, nu: float = 0.33
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Wilson-Taylor ``Q1M6`` (QM6) incompatible-modes H8 unit stiffness and stress operators.

    Augments trilinear H8 with 3 quadratic bubble modes (9 internal DOFs) statically condensed
    at element level via Schur complement ``Ke = K_uu - K_ua K_aa^{-1} K_ua^T``. Eliminates both
    bending shear locking on slender beams and volumetric locking near ``nu -> 0.5``.

    Args:
        dx: Element length along X (mm).
        dy: Element length along Y (mm).
        dz: Element length along Z (mm).
        E0: Base solid Young's modulus (MPa).
        nu: Poisson's ratio in ``[0, 0.5)``.

    Returns:
        Tuple ``(Ke_unit, S0_centroid, S0_gp)`` with shapes ``(24, 24)``, ``(6, 24)``, ``(8, 6, 24)``.
    """
    D_unit = _isotropic_elastic_matrix(1.0, nu)
    D0 = E0 * D_unit
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    detJ = 0.125 * dx * dy * dz

    k_uu = np.zeros((24, 24), dtype=np.float64)
    k_ua = np.zeros((24, 9), dtype=np.float64)
    k_aa = np.zeros((9, 9), dtype=np.float64)
    bu_list: list[np.ndarray] = []
    ba_list: list[np.ndarray] = []

    for xi in gp:
        for et in gp:
            for zt in gp:
                b_u = _hex8_b_matrix_rect(xi, et, zt, dx, dy, dz)
                # Incompatible bubble derivatives: N9=1-xi^2, N10=1-et^2, N11=1-zt^2
                g_a = np.array(
                    [
                        [-4.0 * xi / dx, 0.0, 0.0],
                        [0.0, -4.0 * et / dy, 0.0],
                        [0.0, 0.0, -4.0 * zt / dz],
                    ],
                    dtype=np.float64,
                )
                b_a = np.zeros((6, 9), dtype=np.float64)
                for m in range(3):
                    gx, gy, gz = g_a[0, m], g_a[1, m], g_a[2, m]
                    b_a[0, 3 * m + 0] = gx
                    b_a[1, 3 * m + 1] = gy
                    b_a[2, 3 * m + 2] = gz
                    b_a[3, 3 * m + 0] = gy
                    b_a[3, 3 * m + 1] = gx
                    b_a[4, 3 * m + 1] = gz
                    b_a[4, 3 * m + 2] = gy
                    b_a[5, 3 * m + 0] = gz
                    b_a[5, 3 * m + 2] = gx
                k_uu += (b_u.T @ D_unit @ b_u) * detJ
                k_ua += (b_u.T @ D_unit @ b_a) * detJ
                k_aa += (b_a.T @ D_unit @ b_a) * detJ
                bu_list.append(b_u)
                ba_list.append(b_a)

    k_aa = 0.5 * (k_aa + k_aa.T)
    t_cond = np.linalg.solve(k_aa, k_ua.T)  # (9, 24)
    ke = k_uu - k_ua @ t_cond
    s0_gp = np.empty((8, 6, 24), dtype=np.float64)
    for g, (b_u, b_a) in enumerate(zip(bu_list, ba_list)):
        s0_gp[g] = D0 @ (b_u - b_a @ t_cond)

    # At element centroid (0,0,0), bubble derivatives vanish identically so S0_centroid is unchanged.
    s0_centroid = unit_h8_centroid_stress_matrix(dx, dy, dz, E0, nu)
    return 0.5 * (ke + ke.T), s0_centroid, s0_gp


def unit_h8_stiffness_matrix(dx: float, dy: float, dz: float, nu: float = 0.33) -> np.ndarray:
    """24x24 H8 hexahedral element stiffness matrix for E = 1.0 (2x2x2 Gauss quadrature, FP64)."""
    c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = c * np.array(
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
    # Local node ordering: (0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)
    xi_n = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    et_n = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    zt_n = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    detJ = 0.125 * dx * dy * dz

    Ke = np.zeros((24, 24), dtype=np.float64)
    for xi in gp:
        for et in gp:
            for zt in gp:
                dN_dxi = 0.125 * xi_n * (1.0 + et_n * et) * (1.0 + zt_n * zt)
                dN_det = 0.125 * (1.0 + xi_n * xi) * et_n * (1.0 + zt_n * zt)
                dN_dzt = 0.125 * (1.0 + xi_n * xi) * (1.0 + et_n * et) * zt_n
                dN_dx = dN_dxi * (2.0 / dx)
                dN_dy = dN_det * (2.0 / dy)
                dN_dz = dN_dzt * (2.0 / dz)
                B = np.zeros((6, 24), dtype=np.float64)
                for a in range(8):
                    B[0, 3 * a + 0] = dN_dx[a]
                    B[1, 3 * a + 1] = dN_dy[a]
                    B[2, 3 * a + 2] = dN_dz[a]
                    B[3, 3 * a + 0] = dN_dy[a]
                    B[3, 3 * a + 1] = dN_dx[a]
                    B[4, 3 * a + 1] = dN_dz[a]
                    B[4, 3 * a + 2] = dN_dy[a]
                    B[5, 3 * a + 0] = dN_dz[a]
                    B[5, 3 * a + 2] = dN_dx[a]
                Ke += (B.T @ D @ B) * detJ
    return 0.5 * (Ke + Ke.T)


def unit_h8_centroid_stress_matrix(dx: float, dy: float, dz: float, E0: float, nu: float = 0.33) -> np.ndarray:
    """Compute the `(6, 24)` solid stress operator `S0 = D0 @ B0` at H8 element centroid in FP64.

    Args:
        dx: Element length along X (mm).
        dy: Element length along Y (mm).
        dz: Element length along Z (mm).
        E0: Base solid Young's modulus (MPa).
        nu: Poisson's ratio in `[0, 0.5)`.

    Returns:
        `(6, 24)` `np.float64` matrix mapping 24-DOF element displacement (mm) to Voigt stress (MPa).
    """
    c = E0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D0 = c * np.array(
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
    xi_n = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    et_n = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    zt_n = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    B0 = np.zeros((6, 24), dtype=np.float64)
    for a in range(8):
        dN_dx = 0.25 * xi_n[a] / dx
        dN_dy = 0.25 * et_n[a] / dy
        dN_dz = 0.25 * zt_n[a] / dz
        B0[0, 3 * a + 0] = dN_dx
        B0[1, 3 * a + 1] = dN_dy
        B0[2, 3 * a + 2] = dN_dz
        B0[3, 3 * a + 0] = dN_dy
        B0[3, 3 * a + 1] = dN_dx
        B0[4, 3 * a + 1] = dN_dz
        B0[4, 3 * a + 2] = dN_dy
        B0[5, 3 * a + 0] = dN_dz
        B0[5, 3 * a + 2] = dN_dx
    return D0 @ B0


def unit_h8_gp_stress_matrices(dx: float, dy: float, dz: float, E0: float, nu: float = 0.33) -> np.ndarray:
    """Compute the ``(8, 6, 24)`` solid stress operators ``S_g = D0 @ B(xi_g)`` at ``2x2x2`` Gauss points.

    Args:
        dx: Element length along X (mm).
        dy: Element length along Y (mm).
        dz: Element length along Z (mm).
        E0: Base solid Young's modulus (MPa).
        nu: Poisson's ratio in ``[0, 0.5)``.

    Returns:
        ``(8, 6, 24)`` FP64 array mapping 24-DOF element displacement (mm) to Voigt stress (MPa)
        at the 8 Gauss points ordered by nested loops ``(xi, eta, zeta) in (-1/sqrt(3), +1/sqrt(3))``.
    """
    c = E0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D0 = c * np.array(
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
    xi_n = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    et_n = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    zt_n = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    out = np.empty((8, 6, 24), dtype=np.float64)
    idx = 0
    for xi in gp:
        for et in gp:
            for zt in gp:
                dN_dx = 0.125 * xi_n * (1.0 + et_n * et) * (1.0 + zt_n * zt) * (2.0 / dx)
                dN_dy = 0.125 * (1.0 + xi_n * xi) * et_n * (1.0 + zt_n * zt) * (2.0 / dy)
                dN_dz = 0.125 * (1.0 + xi_n * xi) * (1.0 + et_n * et) * zt_n * (2.0 / dz)
                B = np.zeros((6, 24), dtype=np.float64)
                for a in range(8):
                    B[0, 3 * a + 0] = dN_dx[a]
                    B[1, 3 * a + 1] = dN_dy[a]
                    B[2, 3 * a + 2] = dN_dz[a]
                    B[3, 3 * a + 0] = dN_dy[a]
                    B[3, 3 * a + 1] = dN_dx[a]
                    B[4, 3 * a + 1] = dN_dz[a]
                    B[4, 3 * a + 2] = dN_dy[a]
                    B[5, 3 * a + 0] = dN_dz[a]
                    B[5, 3 * a + 2] = dN_dx[a]
                out[idx] = D0 @ B
                idx += 1
    return out


@dataclass
class StructuredHexMesh3D:
    """Structured 3D H8 mesh for robot frame design & verification (consistent units, FP64)."""

    nx: int = 24
    ny: int = 6
    nz: int = 6
    Lx: float = 600.0
    Ly: float = 120.0
    Lz: float = 120.0
    E0: float = 70000.0       # MPa (Aluminum)
    nu: float = 0.33
    rho_mat: float = 2.7e-9   # tonne / mm^3
    e_min_ratio: float = 1e-3
    hex_formulation: HexFormulation = "standard"

    def __post_init__(self) -> None:
        if min(self.nx, self.ny, self.nz) < 1:
            raise ValueError("Mesh counts nx, ny, nz must all be >= 1.")
        if min(self.Lx, self.Ly, self.Lz, self.E0, self.rho_mat) <= 0.0:
            raise ValueError("Dimensions Lx, Ly, Lz, E0, and rho_mat must be positive.")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(f"Poisson ratio nu must lie in [0, 0.5), got {self.nu}.")
        if self.hex_formulation not in ("standard", "b_bar", "q1m6"):
            raise ValueError(
                f"hex_formulation must be one of ('standard', 'b_bar', 'q1m6'), got {self.hex_formulation!r}."
            )
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny
        self.dz = self.Lz / self.nz
        self.nnx = self.nx + 1
        self.nny = self.ny + 1
        self.nnz = self.nz + 1
        self.n_elems = self.nx * self.ny * self.nz
        self.n_nodes = self.nnx * self.nny * self.nnz
        self.n_dof = 3 * self.n_nodes

        self.xs = np.linspace(0.0, self.Lx, self.nnx, dtype=np.float64)
        self.ys = np.linspace(-0.5 * self.Ly, 0.5 * self.Ly, self.nny, dtype=np.float64)
        self.zs = np.linspace(-0.5 * self.Lz, 0.5 * self.Lz, self.nnz, dtype=np.float64)

        X, Y, Z = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        self.coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

        # Element connectivity (n_elems, 8) matching unit_h8_stiffness_matrix ordering
        ix = np.arange(self.nx)[:, None, None]
        iy = np.arange(self.ny)[None, :, None]
        iz = np.arange(self.nz)[None, None, :]

        def nid(i, j, k):
            return (i * self.nny + j) * self.nnz + k

        self.conn = np.stack(
            [
                nid(ix, iy, iz),
                nid(ix + 1, iy, iz),
                nid(ix + 1, iy + 1, iz),
                nid(ix, iy + 1, iz),
                nid(ix, iy, iz + 1),
                nid(ix + 1, iy, iz + 1),
                nid(ix + 1, iy + 1, iz + 1),
                nid(ix, iy + 1, iz + 1),
            ],
            axis=-1,
        ).reshape(-1, 8).astype(np.int32)

        self.elem_centers = np.mean(self.coords[self.conn], axis=1)
        self.elem_vol = self.dx * self.dy * self.dz
        if self.hex_formulation == "b_bar":
            self.Ke_unit, self.S0_centroid, self.S0_gp = unit_h8_b_bar_stiffness_and_stress(
                self.dx, self.dy, self.dz, self.E0, self.nu
            )
        elif self.hex_formulation == "q1m6":
            self.Ke_unit, self.S0_centroid, self.S0_gp = unit_h8_q1m6_stiffness_and_stress(
                self.dx, self.dy, self.dz, self.E0, self.nu
            )
        else:
            self.Ke_unit = unit_h8_stiffness_matrix(self.dx, self.dy, self.dz, self.nu)
            self.S0_centroid = unit_h8_centroid_stress_matrix(self.dx, self.dy, self.dz, self.E0, self.nu)
            self.S0_gp = unit_h8_gp_stress_matrices(self.dx, self.dy, self.dz, self.E0, self.nu)

        self.axis_A_nodes = np.flatnonzero(np.isclose(self.coords[:, 0], 0.0))
        self.axis_B_nodes = np.flatnonzero(np.isclose(self.coords[:, 0], self.Lx))

    def elements_touching_nodes(self, node_ids: np.ndarray | None) -> np.ndarray:
        """Return flat bool mask (``n_elems``) of elements sharing at least one node with ``node_ids``.

        Args:
            node_ids: 0-based node indices (may be ``None``/empty -> all ``False``).

        Returns:
            Boolean array of shape ``(n_elems,)`` in C-order (``i*ny*nz + j*nz + k``).
        """
        mask = np.zeros(self.n_elems, dtype=bool)
        if node_ids is None:
            return mask
        ids = np.asarray(node_ids, dtype=np.int64).ravel()
        if ids.size == 0:
            return mask
        if int(ids.min()) < 0 or int(ids.max()) >= self.n_nodes:
            raise ValueError(
                f"node_ids out of range [0, {self.n_nodes}): min={int(ids.min())}, max={int(ids.max())}."
            )
        node_flag = np.zeros(self.n_nodes, dtype=bool)
        node_flag[ids] = True
        return np.any(node_flag[self.conn], axis=1)

    def assemble_K(self, rho_field: np.ndarray, penal: float = 3.0) -> sparse.csc_matrix:
        """Assemble global 3D sparse stiffness matrix K(rho) in FP64 with cached CSC topology."""
        rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
        if rho_flat.size != self.n_elems:
            raise ValueError(f"Expected {self.n_elems} element densities, got {rho_flat.size}.")
        E_min = self.e_min_ratio * self.E0
        E_elem = E_min + (rho_flat**penal) * (self.E0 - E_min)
        vals = (E_elem[:, None, None] * self.Ke_unit[None, :, :]).ravel()
        if not hasattr(self, "_k_csc_idx"):
            edofs = np.empty((self.n_elems, 24), dtype=np.int32)
            for a in range(8):
                edofs[:, 3 * a + 0] = 3 * self.conn[:, a] + 0
                edofs[:, 3 * a + 1] = 3 * self.conn[:, a] + 1
                edofs[:, 3 * a + 2] = 3 * self.conn[:, a] + 2
            rows = np.repeat(edofs, 24, axis=1).ravel()
            cols = np.tile(edofs, (1, 24)).ravel()
            # Build canonical sorted CSC sparsity pattern once, then map each COO entry to its CSC slot.
            pattern = sparse.coo_matrix(
                (np.ones(vals.size, dtype=np.int8), (rows, cols)),
                shape=(self.n_dof, self.n_dof),
            ).tocsc()
            pattern.sum_duplicates()
            pattern.sort_indices()
            indptr = pattern.indptr
            indices = pattern.indices
            col_starts = indptr[cols]
            col_ends = indptr[cols + 1]
            # Vectorized binary search within each column slice for exact slot mapping.
            lo = col_starts.copy()
            hi = col_ends - 1
            while True:
                active = lo < hi
                if not np.any(active):
                    break
                mid = (lo + hi) >> 1
                go_right = indices[mid] < rows
                lo = np.where(active & go_right, mid + 1, lo)
                hi = np.where(active & (~go_right), mid, hi)
            self._k_indptr = indptr
            self._k_indices = indices
            self._k_csc_idx = lo
            self._k_nnz = int(indices.size)
        data = np.bincount(self._k_csc_idx, weights=vals, minlength=self._k_nnz)
        return sparse.csc_matrix(
            (data, self._k_indices.copy(), self._k_indptr.copy()),
            shape=(self.n_dof, self.n_dof),
        )

    def lumped_mass_vector(
        self,
        rho_field: np.ndarray,
        pedersen_cutoff: float = 0.1,
        elem_vol_frac: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lumped nodal mass vector with Pedersen (2000) low-density modification to prevent void modes.

        Args:
            rho_field: Element density array of size ``n_elems``.
            pedersen_cutoff: Density threshold below which mass is sharply penalized (Pedersen 2000).
            elem_vol_frac: Optional sub-cell volume fraction array (CAD cut-cells). When provided,
                element mass is scaled proportionally to match cut-cell stiffness scaling.

        Returns:
            Lumped nodal mass vector of size ``n_dof`` (repeated per x, y, z DOF).
        """
        rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
        if rho_flat.size != self.n_elems:
            raise ValueError(f"Expected {self.n_elems} element densities, got {rho_flat.size}.")
        # Pedersen (2000): penalize mass sharply when rho < cutoff so E/M does not vanish
        rho_m = np.where(rho_flat >= pedersen_cutoff, rho_flat, (rho_flat / pedersen_cutoff) ** 6 * pedersen_cutoff)
        m_elem = self.rho_mat * self.elem_vol * rho_m
        if elem_vol_frac is not None:
            vf_flat = np.asarray(elem_vol_frac, dtype=np.float64).ravel()
            if vf_flat.size != self.n_elems:
                raise ValueError(f"Expected {self.n_elems} elem_vol_frac entries, got {vf_flat.size}.")
            m_elem = m_elem * vf_flat
        m_node = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(m_node, self.conn.ravel(), np.repeat(m_elem / 8.0, 8))
        return np.repeat(m_node, 3)
