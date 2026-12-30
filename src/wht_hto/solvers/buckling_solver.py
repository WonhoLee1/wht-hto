"""3D Linear Elastic Buckling Solver (Geometric Stiffness ``K_G`` & Generalized Eigenproblem).

Solves the classical linear stability problem in strict FP64:

.. math::
    (\\mathbf{K} + \\lambda \\mathbf{K}_G)\\,\\boldsymbol{\\phi} = \\mathbf{0}
    \\quad\\Longleftrightarrow\\quad
    (-\\mathbf{K}_G)\\,\\boldsymbol{\\phi} = \\mu\\,\\mathbf{K}\\,\\boldsymbol{\\phi},
    \\quad \\lambda = 1/\\mu

Supports:
- Structured H8 meshes (``standard``, ``b_bar``, and ``q1m6`` — using ``mesh.S0_gp`` directly)
  with optional Ferrari-Sigmund (2019) zero-void-stress interpolation for topology optimization.
- Unstructured meshes (``tet4`` 1-GP exact, ``tet10`` 11-point Keast degree-4 exact, and
  distorted ``hex8`` with ``standard`` / ``b_bar`` / ``q1m6``).
- Single SPD sparse factorization ``factorize_sparse(K_ff)`` reused for both pre-buckling static
  solve and ARPACK shift-free reciprocal iteration ``eigsh(-K_G_ff, M=K_ff, Minv=K_ff^{-1})``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.unstructured_mesh import UnstructuredMesh3D
from wht_hto.solvers.direct_solver import factorize_sparse, is_pardiso_available
from wht_hto.solvers.hidenn_fem_solver import (
    _TET10_N_DN_MASS11,
    HiDeNNFEMSolver3D,
    _hex8_b_bar_gp_data,
    _hex8_b_from_dn_dx,
    _hex8_dn_dxi,
    _hex8_q1m6_gp_data,
)

_HEX_XI_N = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_HEX_ET_N = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_HEX_ZT_N = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
_HEX_GP2 = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
_HEX_GP2_PTS: tuple[tuple[float, float, float], ...] = tuple(
    (xi, et, zt) for xi in _HEX_GP2 for et in _HEX_GP2 for zt in _HEX_GP2
)


@dataclass
class LinearBucklingResult:
    """Result container for 3D linear elastic buckling analysis in FP64.

    Attributes:
        buckling_load_factors: Sorted positive critical load multipliers ``lambda_1 <= lambda_2 <= ...``.
        critical_load_factor: Smallest positive ``lambda_1``, or ``None`` if load is purely stabilizing.
        reverse_load_factors: Negative load multipliers (sorted by increasing ``|lambda|``) indicating
            buckling under load reversal.
        mode_shapes_glob: Array ``(n_dof, n_pos)`` of positive buckling mode shapes normalized to
            unit peak nodal Euclidean displacement ``max_i ||phi_{k,i}||_2 = 1``.
        pre_buckling_disp_glob: Pre-buckling linear static displacement vector ``(n_dof,)`` (mm).
        pre_buckling_max_disp_mm: Peak nodal Euclidean displacement magnitude in pre-buckling state (mm).
        pre_buckling_compliance_Nmm: Pre-buckling compliance ``f^T u`` (N·mm).
        pre_buckling_vm_gp_max_mpa: Maximum Gauss-point von Mises stress in pre-buckling state (MPa).
        mode_residuals: Relative eigenpair residuals ``||K phi + lam K_G phi||_2 / ||K phi||_2``.
        mesh_type: Mesh descriptor (e.g., ``"hex8"``, ``"tet4"``, ``"tet10"``).
        hex_formulation: Hex8 formulation used (``"standard"``, ``"b_bar"``, ``"q1m6"``, or ``"n/a"``).
        n_elems: Total element count.
        n_dof: Total DOF count.
        k_mem_mb: Reduced stiffness matrix memory footprint (MiB).
        direct_backend: Direct sparse backend used (``"pypardiso"`` or ``"scipy_splu"``).
        elapsed_s: Total wall-clock elapsed time (s).
    """

    buckling_load_factors: list[float]
    critical_load_factor: float | None
    reverse_load_factors: list[float]
    mode_shapes_glob: np.ndarray
    pre_buckling_disp_glob: np.ndarray
    pre_buckling_max_disp_mm: float
    pre_buckling_compliance_Nmm: float
    pre_buckling_vm_gp_max_mpa: float
    mode_residuals: list[float]
    mesh_type: str
    hex_formulation: str
    n_elems: int
    n_dof: int
    k_mem_mb: float
    direct_backend: str
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary buckling metrics to a JSON-compatible dictionary."""
        return {
            "buckling_load_factors": [round(float(v), 5) for v in self.buckling_load_factors],
            "critical_load_factor": (
                None if self.critical_load_factor is None else round(float(self.critical_load_factor), 5)
            ),
            "reverse_load_factors": [round(float(v), 5) for v in self.reverse_load_factors],
            "pre_buckling_max_disp_mm": round(float(self.pre_buckling_max_disp_mm), 6),
            "pre_buckling_compliance_Nmm": round(float(self.pre_buckling_compliance_Nmm), 4),
            "pre_buckling_vm_gp_max_mpa": round(float(self.pre_buckling_vm_gp_max_mpa), 4),
            "mode_residuals": [float(f"{v:.3e}") for v in self.mode_residuals],
            "mesh_type": self.mesh_type,
            "hex_formulation": self.hex_formulation,
            "n_elems": int(self.n_elems),
            "n_dof": int(self.n_dof),
            "k_mem_mb": round(float(self.k_mem_mb), 3),
            "direct_backend": self.direct_backend,
            "elapsed_s": round(float(self.elapsed_s), 4),
        }


def _voigt_to_sigma3x3_batch(voigt: np.ndarray) -> np.ndarray:
    """Convert ``(n, 6)`` Voigt stresses ``[sxx, syy, szz, sxy, syz, szx]`` to ``(n, 3, 3)`` tensors."""
    n = voigt.shape[0]
    sig = np.empty((n, 3, 3), dtype=np.float64)
    sig[:, 0, 0] = voigt[:, 0]
    sig[:, 1, 1] = voigt[:, 1]
    sig[:, 2, 2] = voigt[:, 2]
    sig[:, 0, 1] = sig[:, 1, 0] = voigt[:, 3]
    sig[:, 1, 2] = sig[:, 2, 1] = voigt[:, 4]
    sig[:, 0, 2] = sig[:, 2, 0] = voigt[:, 5]
    return sig


def _voigt_to_sigma3x3(voigt: np.ndarray) -> np.ndarray:
    """Convert a single 6-component Voigt stress vector to a symmetric ``(3, 3)`` stress tensor."""
    sxx, syy, szz, sxy, syz, szx = (float(voigt[i]) for i in range(6))
    return np.array(
        [[sxx, sxy, szx], [sxy, syy, syz], [szx, syz, szz]],
        dtype=np.float64,
    )


def _expand_scalar_kg_batch(kg_scalar: np.ndarray) -> np.ndarray:
    """Expand ``(n_e, k, k)`` scalar geometric stiffness to ``(n_e, 3k, 3k)`` via ``k_g ⊗ I_3``."""
    n_e, k, _ = kg_scalar.shape
    out = np.zeros((n_e, 3 * k, 3 * k), dtype=np.float64)
    for c in range(3):
        out[:, c::3, c::3] = kg_scalar
    return out


def _von_mises_from_voigt_batch(voigt: np.ndarray) -> np.ndarray:
    """Compute von Mises stress from ``(n, 6)`` Voigt stress array in FP64."""
    sxx, syy, szz = voigt[:, 0], voigt[:, 1], voigt[:, 2]
    sxy, syz, szx = voigt[:, 3], voigt[:, 4], voigt[:, 5]
    return np.sqrt(
        np.maximum(
            0.0,
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + syz**2 + szx**2),
        )
    )


def assemble_geometric_stiffness_hex8(
    mesh: StructuredHexMesh3D,
    u_glob: np.ndarray,
    *,
    rho_field: np.ndarray | None = None,
    penal: float = 3.0,
    elem_vol_frac: np.ndarray | None = None,
    void_mask: np.ndarray | None = None,
    void_cutoff: float = 1e-3,
) -> csc_matrix:
    """Assemble global FP64 geometric stiffness matrix ``K_G`` on a ``StructuredHexMesh3D``.

    Uses the mesh's 8-GP stress operator ``mesh.S0_gp`` so ``standard``, ``b_bar``, and ``q1m6``
    formulations remain fully consistent. When ``rho_field`` is provided, applies
    Ferrari-Sigmund zero-void-stress interpolation (``rho <= void_cutoff -> 0``) to prevent
    spurious void buckling modes.

    Args:
        mesh: Source structured 3D H8 mesh.
        u_glob: Pre-buckling global nodal displacement vector ``(n_dof,)`` (mm).
        rho_field: Optional element density array ``(n_elems,)`` or ``(nx, ny, nz)``.
        penal: SIMP stiffness penalization exponent applied to active stress scaling.
        elem_vol_frac: Optional sub-cell volume fractions for CAD cut-cells.
        void_mask: Optional boolean mask of excluded void elements.
        void_cutoff: Density threshold below which element stress is zeroed.

    Returns:
        Symmetric sparse CSC geometric stiffness matrix ``K_G`` of shape ``(n_dof, n_dof)``.
    """
    u_arr = np.asarray(u_glob, dtype=np.float64).ravel()
    if u_arr.size != mesh.n_dof:
        raise ValueError(f"u_glob must have length {mesh.n_dof}, got {u_arr.size}.")

    if rho_field is not None:
        rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
        if rho_flat.size != mesh.n_elems:
            raise ValueError(f"rho_field must have {mesh.n_elems} elements, got {rho_flat.size}.")
        e_scale = np.where(rho_flat > float(void_cutoff), rho_flat ** float(penal), 0.0)
    else:
        e_scale = np.ones(mesh.n_elems, dtype=np.float64)

    if elem_vol_frac is not None:
        evf = np.clip(np.asarray(elem_vol_frac, dtype=np.float64).ravel(), 0.0, 1.0)
        if evf.size != mesh.n_elems:
            raise ValueError(f"elem_vol_frac must have {mesh.n_elems} elements, got {evf.size}.")
        e_scale = e_scale * evf

    if void_mask is not None:
        vm = np.asarray(void_mask, dtype=bool).ravel()
        if vm.size != mesh.n_elems:
            raise ValueError(f"void_mask must have {mesh.n_elems} elements, got {vm.size}.")
        e_scale = np.where(vm, 0.0, e_scale)

    active = np.flatnonzero(e_scale > 0.0)
    if active.size == 0:
        return csc_matrix((mesh.n_dof, mesh.n_dof), dtype=np.float64)

    conn_act = mesh.conn[active]
    edofs = np.empty((active.size, 24), dtype=np.int64)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * conn_act[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * conn_act[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * conn_act[:, a] + 2

    ue = u_arr[edofs]
    sc = e_scale[active]
    det_j = 0.125 * mesh.dx * mesh.dy * mesh.dz
    kg_scalar = np.zeros((active.size, 8, 8), dtype=np.float64)

    for g, (xi, et, zt) in enumerate(_HEX_GP2_PTS):
        dn_dx = np.vstack(
            [
                0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt) * (2.0 / mesh.dx),
                0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt) * (2.0 / mesh.dy),
                0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N * (2.0 / mesh.dz),
            ]
        )
        sig_voigt = sc[:, None] * (ue @ mesh.S0_gp[g].T)
        sig_3x3 = _voigt_to_sigma3x3_batch(sig_voigt)
        kg_scalar += np.einsum("ia,eij,jb->eab", dn_dx, sig_3x3, dn_dx) * det_j

    kg_elem = _expand_scalar_kg_batch(kg_scalar)
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    kg = coo_matrix((kg_elem.ravel(), (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()
    return (0.5 * (kg + kg.T)).tocsc()


def assemble_geometric_stiffness_unstructured(
    mesh: UnstructuredMesh3D,
    u_glob: np.ndarray,
    *,
    rho_field: np.ndarray | None = None,
    penal: float = 1.0,
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
    void_cutoff: float = 1e-3,
    solver: HiDeNNFEMSolver3D | None = None,
) -> csc_matrix:
    """Assemble global FP64 geometric stiffness matrix ``K_G`` on an ``UnstructuredMesh3D``.

    Uses exact 1-GP quadrature for ``tet4``, exact 11-point Keast degree-4 quadrature for
    ``tet10`` (integrand ``G^T Sigma G`` is degree 3 on straight-sided quadratic tetrahedra),
    and 8-GP quadrature matching ``hex_formulation`` for ``hex8``.

    Args:
        mesh: Source unstructured 3D mesh (``tet4``, ``tet10``, or ``hex8``).
        u_glob: Pre-buckling global nodal displacement vector ``(n_dof,)`` (mm).
        rho_field: Optional element density scaling ``(n_elems,)``.
        penal: SIMP penalization exponent when ``rho_field`` is provided.
        hex_formulation: Hex8 formulation (``"standard"``, ``"b_bar"``, or ``"q1m6"``).
        void_cutoff: Density threshold below which stress is zeroed.
        solver: Optional pre-built :class:`HiDeNNFEMSolver3D` instance to avoid re-assembly.

    Returns:
        Symmetric sparse CSC geometric stiffness matrix ``K_G`` of shape ``(n_dof, n_dof)``.
    """
    if solver is None:
        solver = HiDeNNFEMSolver3D(
            mesh,
            fixed_dofs=np.array([], dtype=np.int64),
            penal=penal,
            hex_formulation=hex_formulation,
        )
    u_arr = np.asarray(u_glob, dtype=np.float64).ravel()
    if u_arr.size != mesh.n_dof:
        raise ValueError(f"u_glob must have length {mesh.n_dof}, got {u_arr.size}.")

    if rho_field is not None:
        rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
        if rho_flat.size != mesh.n_elems:
            raise ValueError(f"rho_field must have {mesh.n_elems} elements, got {rho_flat.size}.")
        e_scale = np.where(rho_flat > float(void_cutoff), mesh.E0 * (rho_flat ** float(penal)), 0.0)
    else:
        e_scale = np.full(mesh.n_elems, mesh.E0, dtype=np.float64)

    k_nodes = solver.k_nodes
    n_edof = solver.n_edof
    d_unit = solver.d_unit
    kg_scalar = np.zeros((mesh.n_elems, k_nodes, k_nodes), dtype=np.float64)
    ones4 = np.ones((4, 1), dtype=np.float64)

    for e in range(mesh.n_elems):
        ee = float(e_scale[e])
        if ee <= 0.0:
            continue
        xe = mesh.coords[mesh.conn[e]]
        ue_flat = u_arr[solver.edofs[e]]
        d_mat = ee * d_unit
        if mesh.cell_type == "tet4":
            mat = np.hstack([ones4, xe])
            vol = abs(float(np.linalg.det(mat))) / 6.0
            inv_m = np.linalg.inv(mat)
            dn_dx = inv_m[1:, :]
            ue_mat = ue_flat.reshape(4, 3)
            grad_u = ue_mat.T @ dn_dx.T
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
            sig3 = _voigt_to_sigma3x3(d_mat @ eps)
            kg_scalar[e] = (dn_dx.T @ sig3 @ dn_dx) * vol
        elif mesh.cell_type == "tet10":
            ue_mat = ue_flat.reshape(10, 3)
            kg_e = np.zeros((10, 10), dtype=np.float64)
            for _, dn_dxi, w in _TET10_N_DN_MASS11:
                jac = dn_dxi @ xe
                det_j = abs(float(np.linalg.det(jac)))
                dn_dx = np.linalg.solve(jac, dn_dxi)
                grad_u = ue_mat.T @ dn_dx.T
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
                sig3 = _voigt_to_sigma3x3(d_mat @ eps)
                kg_e += (dn_dx.T @ sig3 @ dn_dx) * (w * det_j)
            kg_scalar[e] = 0.5 * (kg_e + kg_e.T)
        else:
            if hex_formulation == "b_bar":
                b_eff_list, dn_dx_list, det_list = _hex8_b_bar_gp_data(xe)
            elif hex_formulation == "q1m6":
                _, b_eff_list, dn_dx_list, det_list = _hex8_q1m6_gp_data(xe, d_unit)
            else:
                b_eff_list = []
                dn_dx_list = []
                det_list = []
                for xi, et, zt in _HEX_GP2_PTS:
                    dn_dxi = _hex8_dn_dxi(xi, et, zt)
                    jac = dn_dxi @ xe
                    det_j = abs(float(np.linalg.det(jac)))
                    dn_dx = np.linalg.solve(jac, dn_dxi)
                    b_eff_list.append(_hex8_b_from_dn_dx(dn_dx))
                    dn_dx_list.append(dn_dx)
                    det_list.append(det_j)
            kg_e = np.zeros((8, 8), dtype=np.float64)
            for b_eff, dn_dx, det_j in zip(b_eff_list, dn_dx_list, det_list):
                sig3 = _voigt_to_sigma3x3(d_mat @ (b_eff @ ue_flat))
                kg_e += (dn_dx.T @ sig3 @ dn_dx) * det_j
            kg_scalar[e] = 0.5 * (kg_e + kg_e.T)

    kg_elem = _expand_scalar_kg_batch(kg_scalar)
    rows = np.repeat(solver.edofs, n_edof, axis=1).ravel()
    cols = np.tile(solver.edofs, (1, n_edof)).ravel()
    kg = coo_matrix((kg_elem.ravel(), (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsc()
    return (0.5 * (kg + kg.T)).tocsc()


def _normalize_mode_unit_peak(phi_full: np.ndarray) -> np.ndarray:
    """Normalize a global mode vector ``(n_dof,)`` to unit peak nodal Euclidean displacement."""
    nodal = phi_full.reshape(-1, 3)
    m_peak = float(np.max(np.linalg.norm(nodal, axis=1)))
    if m_peak > 1e-30:
        return phi_full / m_peak
    return phi_full


def _query_eigsh_safe(
    a_mat: csc_matrix,
    m_mat: csc_matrix,
    op_inv: LinearOperator,
    k_eff: int,
    which: Literal["LA", "SA"],
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``eigsh`` with deterministic start vector and graceful ``ArpackNoConvergence`` recovery."""
    n_f = a_mat.shape[0]
    for ncv_mult in (2, 4):
        ncv = min(n_f, max(ncv_mult * k_eff + 4, 28 if ncv_mult == 2 else 56))
        maxiter = max(2000, 12 * n_f) if ncv_mult == 2 else max(5000, 20 * n_f)
        try:
            evals, evecs = eigsh(
                a_mat,
                k=k_eff,
                M=m_mat,
                Minv=op_inv,
                which=which,
                v0=v0,
                ncv=ncv,
                tol=1e-12,
                maxiter=maxiter,
            )
            return np.asarray(evals, dtype=np.float64), np.asarray(evecs, dtype=np.float64)
        except ArpackNoConvergence as exc:
            if ncv_mult == 4:
                return (
                    np.asarray(exc.eigenvalues, dtype=np.float64),
                    np.asarray(exc.eigenvectors, dtype=np.float64),
                )
    return np.empty(0, dtype=np.float64), np.empty((n_f, 0), dtype=np.float64)


def _solve_buckling_eigenproblem(
    k_ff: csc_matrix,
    kg_ff: csc_matrix,
    fac: Any,
    free_dofs: np.ndarray,
    n_dof: int,
    n_modes: int,
) -> tuple[list[float], list[float], np.ndarray, list[float]]:
    """Solve ``(-K_G_ff) phi = mu K_ff phi`` and return positive/reverse load factors & residuals."""
    n_f = int(free_dofs.size)
    k_req = max(1, int(n_modes))
    neg_kg = (-kg_ff).tocsc()

    if n_f <= 48 or k_req >= n_f - 2:
        evals_all, evecs_all = eigh(neg_kg.toarray(), k_ff.toarray())
        mu_pos_raw = evals_all
        vecs_pos_raw = evecs_all
        mu_neg_raw = evals_all
    else:
        k_eff = min(k_req, n_f - 2)
        op_inv = LinearOperator((n_f, n_f), matvec=fac.solve, dtype=np.float64)
        # Deterministic smooth-plus-alternating starting vector to avoid symmetry orthogonality traps
        idx_arr = np.arange(1, n_f + 1, dtype=np.float64)
        v0 = np.sin(0.37 * idx_arr) + 0.5 * np.cos(1.13 * idx_arr)
        v0 /= max(float(np.linalg.norm(v0)), 1e-30)

        mu_pos_raw, vecs_pos_raw = _query_eigsh_safe(neg_kg, k_ff, op_inv, k_eff, "LA", v0)
        mu_neg_raw, _ = _query_eigsh_safe(neg_kg, k_ff, op_inv, min(k_eff, 4), "SA", v0)

    mu_scale = max(
        1e-30,
        float(np.max(np.abs(mu_pos_raw))) if mu_pos_raw.size else 0.0,
        float(np.max(np.abs(mu_neg_raw))) if mu_neg_raw.size else 0.0,
    )
    mu_tol = 1e-11 * mu_scale

    pos_pairs: list[tuple[float, np.ndarray]] = []
    for i in range(mu_pos_raw.size):
        mu = float(np.real(mu_pos_raw[i]))
        if mu > mu_tol:
            lam = 1.0 / mu
            pos_pairs.append((lam, np.real(vecs_pos_raw[:, i])))
    pos_pairs.sort(key=lambda item: item[0])
    pos_pairs = pos_pairs[:k_req]

    rev_factors: list[float] = []
    for i in range(mu_neg_raw.size):
        mu = float(np.real(mu_neg_raw[i]))
        if mu < -mu_tol:
            rev_factors.append(1.0 / mu)
    rev_factors.sort(key=lambda val: abs(val))
    rev_factors = rev_factors[:k_req]

    pos_factors: list[float] = []
    residuals: list[float] = []
    modes_glob = np.zeros((n_dof, len(pos_pairs)), dtype=np.float64)
    for k, (lam, phi_f) in enumerate(pos_pairs):
        k_phi = k_ff @ phi_f
        kg_phi = kg_ff @ phi_f
        denom = max(float(np.linalg.norm(k_phi)), 1e-30)
        rel_res = float(np.linalg.norm(k_phi + lam * kg_phi)) / denom
        pos_factors.append(float(lam))
        residuals.append(rel_res)
        phi_full = np.zeros(n_dof, dtype=np.float64)
        phi_full[free_dofs] = phi_f
        modes_glob[:, k] = _normalize_mode_unit_peak(phi_full)

    return pos_factors, rev_factors, modes_glob, residuals


def solve_linear_buckling_structured(
    mesh: StructuredHexMesh3D,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    rho_field: np.ndarray | None = None,
    penal: float = 3.0,
    elem_vol_frac: np.ndarray | None = None,
    void_mask: np.ndarray | None = None,
    n_modes: int = 6,
) -> LinearBucklingResult:
    """Solve linear elastic buckling on a ``StructuredHexMesh3D`` (``standard``/``b_bar``/``q1m6``).

    Args:
        mesh: Structured 3D hexahedral mesh.
        f_glob: Reference global nodal load vector ``(n_dof,)`` (N).
        fixed_dofs: Constrained global DOF indices.
        rho_field: Optional element density field for topology-optimized designs.
        penal: SIMP penalization exponent.
        elem_vol_frac: Optional sub-cell volume fractions for CAD cut-cells.
        void_mask: Optional boolean mask of excluded void elements.
        n_modes: Maximum number of positive buckling modes to extract.

    Returns:
        :class:`LinearBucklingResult` with load factors, residuals, pre-buckling metrics, and modes.
    """
    t0 = time.perf_counter()
    f_arr = np.asarray(f_glob, dtype=np.float64).ravel()
    if f_arr.size != mesh.n_dof:
        raise ValueError(f"f_glob must have length {mesh.n_dof}, got {f_arr.size}.")
    fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    mask = np.ones(mesh.n_dof, dtype=bool)
    if fd.size > 0:
        mask[fd] = False
    free_dofs = np.flatnonzero(mask)

    rho_use = (
        np.ones(mesh.n_elems, dtype=np.float64)
        if rho_field is None
        else np.asarray(rho_field, dtype=np.float64).ravel()
    )
    if void_mask is not None:
        rho_k = np.where(np.asarray(void_mask, dtype=bool).ravel(), 0.0, rho_use)
    else:
        rho_k = rho_use
    if elem_vol_frac is not None:
        evf = np.clip(np.asarray(elem_vol_frac, dtype=np.float64).ravel(), 0.0, 1.0)
        rho_k = rho_k * np.power(np.maximum(evf, 0.0), 1.0 / max(float(penal), 1e-12))

    k_full = mesh.assemble_K(rho_k, penal=penal)
    k_ff = k_full[free_dofs][:, free_dofs].tocsc()
    k_mem_mb = float(k_ff.data.nbytes + k_ff.indices.nbytes + k_ff.indptr.nbytes) / (1024.0**2)
    direct_backend = "pypardiso" if is_pardiso_available() else "scipy_splu"

    u_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        u_glob[free_dofs] = fac.solve(f_arr[free_dofs])
        kg_full = assemble_geometric_stiffness_hex8(
            mesh,
            u_glob,
            rho_field=rho_field,
            penal=penal,
            elem_vol_frac=elem_vol_frac,
            void_mask=void_mask,
        )
        kg_ff = kg_full[free_dofs][:, free_dofs].tocsc()
        pos_factors, rev_factors, modes_glob, residuals = _solve_buckling_eigenproblem(
            k_ff, kg_ff, fac, free_dofs, mesh.n_dof, n_modes
        )

    # Pre-buckling summary metrics (8-GP von Mises peak on solid active elements)
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int64)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2
    ue = u_glob[edofs]
    if rho_field is not None:
        e_vm_scale = np.where(rho_use > 1e-3, rho_use ** float(penal), 0.0)
    else:
        e_vm_scale = np.ones(mesh.n_elems, dtype=np.float64)
    if void_mask is not None:
        e_vm_scale = np.where(np.asarray(void_mask, dtype=bool).ravel(), 0.0, e_vm_scale)
    vm_gp_max = 0.0
    for g in range(8):
        sig_g = e_vm_scale[:, None] * (ue @ mesh.S0_gp[g].T)
        vm_g = _von_mises_from_voigt_batch(sig_g)
        vm_gp_max = max(vm_gp_max, float(np.max(vm_g)) if vm_g.size else 0.0)

    u_mag_n = np.linalg.norm(u_glob.reshape(mesh.n_nodes, 3), axis=1)
    return LinearBucklingResult(
        buckling_load_factors=pos_factors,
        critical_load_factor=pos_factors[0] if pos_factors else None,
        reverse_load_factors=rev_factors,
        mode_shapes_glob=modes_glob,
        pre_buckling_disp_glob=u_glob,
        pre_buckling_max_disp_mm=float(np.max(u_mag_n)),
        pre_buckling_compliance_Nmm=float(f_arr @ u_glob),
        pre_buckling_vm_gp_max_mpa=vm_gp_max,
        mode_residuals=residuals,
        mesh_type="hex8",
        hex_formulation=mesh.hex_formulation,
        n_elems=mesh.n_elems,
        n_dof=mesh.n_dof,
        k_mem_mb=k_mem_mb,
        direct_backend=direct_backend,
        elapsed_s=float(time.perf_counter() - t0),
    )


def solve_linear_buckling_unstructured(
    mesh: UnstructuredMesh3D,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    rho_field: np.ndarray | None = None,
    penal: float = 1.0,
    hex_formulation: Literal["standard", "b_bar", "q1m6"] = "standard",
    n_modes: int = 6,
) -> LinearBucklingResult:
    """Solve linear elastic buckling on an ``UnstructuredMesh3D`` (``tet4``, ``tet10``, ``hex8``).

    Args:
        mesh: Source unstructured 3D mesh.
        f_glob: Reference global nodal load vector ``(n_dof,)`` (N).
        fixed_dofs: Constrained global DOF indices.
        rho_field: Optional element density scaling ``(n_elems,)``.
        penal: SIMP penalization exponent.
        hex_formulation: Formulation for ``hex8`` elements (ignored for ``tet4``/``tet10``).
        n_modes: Maximum number of positive buckling modes to extract.

    Returns:
        :class:`LinearBucklingResult` with load factors, residuals, pre-buckling metrics, and modes.
    """
    t0 = time.perf_counter()
    f_arr = np.asarray(f_glob, dtype=np.float64).ravel()
    if f_arr.size != mesh.n_dof:
        raise ValueError(f"f_glob must have length {mesh.n_dof}, got {f_arr.size}.")
    fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    solver = HiDeNNFEMSolver3D(
        mesh, fd, e_min_ratio=1e-6, penal=penal, hex_formulation=hex_formulation
    )
    rho_use = (
        np.ones(mesh.n_elems, dtype=np.float64)
        if rho_field is None
        else np.asarray(rho_field, dtype=np.float64).ravel()
    )
    k_full = solver.assemble_K(rho_use)
    k_ff = k_full[solver.free_dofs][:, solver.free_dofs].tocsc()
    k_mem_mb = float(k_ff.data.nbytes + k_ff.indices.nbytes + k_ff.indptr.nbytes) / (1024.0**2)
    direct_backend = "pypardiso" if is_pardiso_available() else "scipy_splu"

    u_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    with factorize_sparse(k_ff, matrix_type="spd") as fac:
        u_glob[solver.free_dofs] = fac.solve(f_arr[solver.free_dofs])
        kg_full = assemble_geometric_stiffness_unstructured(
            mesh,
            u_glob,
            rho_field=rho_field,
            penal=penal,
            hex_formulation=hex_formulation,
            solver=solver,
        )
        kg_ff = kg_full[solver.free_dofs][:, solver.free_dofs].tocsc()
        pos_factors, rev_factors, modes_glob, residuals = _solve_buckling_eigenproblem(
            k_ff, kg_ff, fac, solver.free_dofs, mesh.n_dof, n_modes
        )

    vm_gp_el, _ = solver.compute_element_von_mises_gp(rho_use, u_glob)
    u_mag_n = np.linalg.norm(u_glob.reshape(mesh.n_nodes, 3), axis=1)
    return LinearBucklingResult(
        buckling_load_factors=pos_factors,
        critical_load_factor=pos_factors[0] if pos_factors else None,
        reverse_load_factors=rev_factors,
        mode_shapes_glob=modes_glob,
        pre_buckling_disp_glob=u_glob,
        pre_buckling_max_disp_mm=float(np.max(u_mag_n)),
        pre_buckling_compliance_Nmm=float(f_arr @ u_glob),
        pre_buckling_vm_gp_max_mpa=float(np.max(vm_gp_el)) if vm_gp_el.size else 0.0,
        mode_residuals=residuals,
        mesh_type=mesh.cell_type,
        hex_formulation=(hex_formulation if mesh.cell_type == "hex8" else "n/a"),
        n_elems=mesh.n_elems,
        n_dof=mesh.n_dof,
        k_mem_mb=k_mem_mb,
        direct_backend=direct_backend,
        elapsed_s=float(time.perf_counter() - t0),
    )


def solve_linear_buckling_chidenn(
    td: Any,
    E_3d: np.ndarray,
    f_glob: np.ndarray,
    fixed_dofs: np.ndarray,
    *,
    void_mask: np.ndarray | None = None,
    n_modes: int = 4,
    preconditioner: Literal["gmg", "block_jacobi"] = "gmg",
    pcg_tol: float = 1e-10,
    max_pcg_iter: int = 800,
) -> LinearBucklingResult:
    """Matrix-free linear elastic buckling solver for ``CHiDeNNTDSolver3D`` (``0 B 3D K / K_G``).

    Reuses a single :class:`GeometricMultigridPreconditioner3D` (automatic ``p``-Multigrid
    ``p=2 C-HiDeNN -> p=1 H8 GMG`` when ``use_chidenn=True``) for both pre-buckling static
    solve and reciprocal ARPACK eigenproblem ``(-K_G) phi = mu K phi``.

    Args:
        td: Configured :class:`CHiDeNNTDSolver3D` instance.
        E_3d: Element Young's modulus field ``(nx, ny, nz)`` (MPa).
        f_glob: Reference global nodal load vector ``(n_dof,)`` (N).
        fixed_dofs: Constrained global DOF indices.
        void_mask: Optional boolean mask zeroing prestress in void elements.
        n_modes: Maximum number of positive buckling modes to extract.
        preconditioner: ``"gmg"`` (default, uses ``p``-Multigrid) or ``"block_jacobi"``.
        pcg_tol: Relative residual tolerance for inner PCG solves.
        max_pcg_iter: Maximum iterations per inner PCG solve.

    Returns:
        :class:`LinearBucklingResult` with ``k_mem_mb = 0.0``.
    """
    from wht_hto.solvers.gmg_preconditioner import GeometricMultigridPreconditioner3D, GMGConfig

    t0 = time.perf_counter()
    n_dof = 3 * int(td.n_nodes)
    e_arr = np.asarray(E_3d, dtype=np.float64).reshape(td.nx, td.ny, td.nz)
    f_arr = np.asarray(f_glob, dtype=np.float64).ravel()
    if f_arr.size != n_dof:
        raise ValueError(f"f_glob must have length {n_dof}, got {f_arr.size}.")
    fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    fixed_mask = np.zeros(n_dof, dtype=bool)
    if fd.size > 0:
        fixed_mask[fd] = True
    free_dofs = np.flatnonzero(~fixed_mask)
    n_f = int(free_dofs.size)

    gmg_prec: Any | None = None
    try:
        if preconditioner == "gmg":
            gmg_prec = GeometricMultigridPreconditioner3D(
                td, e_arr, fixed_mask=fixed_mask, config=GMGConfig(device="cpu")
            )
        sol_pre = td.solve_hybrid_pgd_pcg(
            e_arr,
            f_arr,
            fixed_dofs=fd,
            pgd_modes=0,
            pcg_tol=pcg_tol,
            max_pcg_iter=max_pcg_iter,
            preconditioner=preconditioner,
            gmg_preconditioner=gmg_prec,
        )
        u_pre = sol_pre.reconstruct_u_glob()
        u_pre_3d = u_pre.reshape(td.nnx, td.nny, td.nnz, 3)

        def _k_mv(x_f: np.ndarray) -> np.ndarray:
            x_full = np.zeros(n_dof, dtype=np.float64)
            x_full[free_dofs] = x_f
            return td.matvec(e_arr, x_full).ravel()[free_dofs]

        def _neg_kg_mv(x_f: np.ndarray) -> np.ndarray:
            x_full = np.zeros(n_dof, dtype=np.float64)
            x_full[free_dofs] = x_f
            return -td.matvec_KG(e_arr, u_pre_3d, x_full, void_mask=void_mask).ravel()[free_dofs]

        def _k_inv_mv(r_f: np.ndarray) -> np.ndarray:
            r_full = np.zeros(n_dof, dtype=np.float64)
            r_full[free_dofs] = r_f
            s_i = td.solve_hybrid_pgd_pcg(
                e_arr,
                r_full,
                fixed_dofs=fd,
                pgd_modes=0,
                pcg_tol=pcg_tol,
                max_pcg_iter=max_pcg_iter,
                preconditioner=preconditioner,
                gmg_preconditioner=gmg_prec,
            )
            return s_i.reconstruct_u_glob()[free_dofs]

        k_op = LinearOperator((n_f, n_f), matvec=_k_mv, dtype=np.float64)
        neg_kg_op = LinearOperator((n_f, n_f), matvec=_neg_kg_mv, dtype=np.float64)
        k_inv_op = LinearOperator((n_f, n_f), matvec=_k_inv_mv, dtype=np.float64)

        k_req = max(1, int(n_modes))
        k_eff = min(k_req, max(1, n_f - 2))
        idx_arr = np.arange(1, n_f + 1, dtype=np.float64)
        v0 = np.sin(0.37 * idx_arr) + 0.5 * np.cos(1.13 * idx_arr)
        v0 /= max(float(np.linalg.norm(v0)), 1e-30)

        try:
            mu_raw, vecs_raw = eigsh(
                neg_kg_op,
                k=k_eff,
                M=k_op,
                Minv=k_inv_op,
                which="LA",
                v0=v0,
                ncv=min(n_f, max(2 * k_eff + 4, 24)),
                tol=1e-6,
                maxiter=max(300, 3 * n_f),
            )
        except ArpackNoConvergence as exc:
            mu_raw = np.asarray(exc.eigenvalues, dtype=np.float64)
            vecs_raw = np.asarray(exc.eigenvectors, dtype=np.float64)

        mu_scale = max(1e-30, float(np.max(np.abs(mu_raw))) if mu_raw.size else 0.0)
        mu_tol = 1e-10 * mu_scale
        pos_pairs: list[tuple[float, np.ndarray]] = []
        for i in range(mu_raw.size):
            mu = float(np.real(mu_raw[i]))
            if mu > mu_tol:
                pos_pairs.append((1.0 / mu, np.real(vecs_raw[:, i])))
        pos_pairs.sort(key=lambda item: item[0])
        pos_pairs = pos_pairs[:k_req]

        pos_factors: list[float] = []
        residuals: list[float] = []
        modes_glob = np.zeros((n_dof, len(pos_pairs)), dtype=np.float64)
        for k, (lam, phi_f) in enumerate(pos_pairs):
            k_phi = _k_mv(phi_f)
            kg_phi = -_neg_kg_mv(phi_f)
            denom = max(float(np.linalg.norm(k_phi)), 1e-30)
            rel_res = float(np.linalg.norm(k_phi + lam * kg_phi)) / denom
            pos_factors.append(float(lam))
            residuals.append(rel_res)
            phi_full = np.zeros(n_dof, dtype=np.float64)
            phi_full[free_dofs] = phi_f
            modes_glob[:, k] = _normalize_mode_unit_peak(phi_full)
    finally:
        if gmg_prec is not None:
            gmg_prec.close()

    _, vm_gp_3d = td.compute_element_von_mises(u_pre_3d, return_gp_max=True)
    if void_mask is not None:
        vm_gp_3d = np.where(np.asarray(void_mask, dtype=bool).reshape(td.nx, td.ny, td.nz), 0.0, vm_gp_3d)
    u_mag_n = np.linalg.norm(u_pre.reshape(td.n_nodes, 3), axis=1)
    is_ch = bool(any(td.use_chidenn_axes))
    return LinearBucklingResult(
        buckling_load_factors=pos_factors,
        critical_load_factor=pos_factors[0] if pos_factors else None,
        reverse_load_factors=[],
        mode_shapes_glob=modes_glob,
        pre_buckling_disp_glob=u_pre,
        pre_buckling_max_disp_mm=float(np.max(u_mag_n)),
        pre_buckling_compliance_Nmm=float(f_arr @ u_pre),
        pre_buckling_vm_gp_max_mpa=float(np.max(vm_gp_3d)) if vm_gp_3d.size else 0.0,
        mode_residuals=residuals,
        mesh_type=("chidenn_p2" if is_ch else "hex8_mf"),
        hex_formulation=("b_bar" if td.reduced_volumetric else td.hex_formulation),
        n_elems=int(td.n_elems),
        n_dof=n_dof,
        k_mem_mb=0.0,
        direct_backend=f"matrix_free_{preconditioner}",
        elapsed_s=float(time.perf_counter() - t0),
    )
