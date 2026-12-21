"""Unstructured 3D Tet4/Hex8 differentiable HiDeNN-FEM solver with JAX FP64 r-adaptivity."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.solvers.base_solver import BasePhysicsSolver

_HEX_XI_N = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_HEX_ET_N = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_HEX_ZT_N = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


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


def _hex8_unit_stiffness(xe: np.ndarray, d_unit: np.ndarray) -> np.ndarray:
    """Exact 2x2x2 Gauss 24x24 unit-modulus stiffness matrix for one isoparametric Hex8 (FP64)."""
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    ke = np.zeros((24, 24), dtype=np.float64)
    for xi in gp:
        for et in gp:
            for zt in gp:
                dN_dxi = np.vstack(
                    [
                        0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt),
                        0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt),
                        0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N,
                    ]
                )
                jac = dN_dxi @ xe
                det_j = float(np.linalg.det(jac))
                if abs(det_j) <= 1e-18:
                    raise ValueError(f"Degenerate Hex8 element with det(J)={det_j:.3e}.")
                dN_dx = np.linalg.solve(jac, dN_dxi)
                B = np.zeros((6, 24), dtype=np.float64)
                for a in range(8):
                    B[0, 3 * a + 0] = dN_dx[0, a]
                    B[1, 3 * a + 1] = dN_dx[1, a]
                    B[2, 3 * a + 2] = dN_dx[2, a]
                    B[3, 3 * a + 0] = dN_dx[1, a]
                    B[3, 3 * a + 1] = dN_dx[0, a]
                    B[4, 3 * a + 1] = dN_dx[2, a]
                    B[4, 3 * a + 2] = dN_dx[1, a]
                    B[5, 3 * a + 0] = dN_dx[2, a]
                    B[5, 3 * a + 2] = dN_dx[0, a]
                ke += (B.T @ d_unit @ B) * abs(det_j)
    return 0.5 * (ke + ke.T)


class HiDeNNFEMSolver3D(BasePhysicsSolver):
    """Differentiable unstructured 3D Tet4/Hex8 HiDeNN-FEM solver with FP64 r-adaptivity (`dC/dX`)."""

    def __init__(
        self,
        mesh: UnstructuredMesh3D,
        fixed_dofs: np.ndarray,
        *,
        e_min_ratio: float = 1e-6,
        penal: float = 3.0,
    ) -> None:
        self.mesh = mesh
        self.e_min_ratio = float(e_min_ratio)
        self.penal = float(penal)
        self.n_nodes = mesh.n_nodes
        self.n_elems = mesh.n_elems
        self.n_dof = 3 * mesh.n_nodes
        self.k_nodes = 4 if mesh.cell_type == "tet4" else 8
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
        u[self.free_dofs] = splu(k_ff).solve(f_glob[self.free_dofs])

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

        if self.mesh.cell_type == "tet4":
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
