"""3D D'Alembert inertia body forces, exact design sensitivity, and vectorized modal projection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric cross-product matrix `[v]_x` in FP64."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def compute_dalembert_nodal_forces(
    mesh: StructuredHexMesh3D,
    rho_field: np.ndarray,
    a_G_B: np.ndarray,
    omega_B: np.ndarray,
    alpha_B: np.ndarray,
    gravity_B: np.ndarray,
    com_B: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 3D nodal D'Alembert inertia + gravity load vector `(n_dof,)` in body frame.

    Formula:
        `b(r) = -rho * (a_G + alpha x r + omega x (omega x r) - g)`

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_field: Element density field of shape `(nx, ny, nz)` or flat `n_elems`.
        a_G_B: Center-of-mass linear acceleration in body frame (mm/s²), shape `(3,)`.
        omega_B: Angular velocity in body frame (rad/s), shape `(3,)`.
        alpha_B: Angular acceleration in body frame (rad/s²), shape `(3,)`.
        gravity_B: Gravity vector in body frame (mm/s²), shape `(3,)`.
        com_B: Optional fixed center-of-mass coordinate (mm), shape `(3,)`. When `None`,
            uses the mass-weighted center of mass of `rho_field`.

    Returns:
        Global nodal force vector `(mesh.n_dof,)` in Newtons (FP64).
    """
    rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
    m_elem = mesh.rho_mat * mesh.elem_vol * rho_flat
    r_c = mesh.elem_centers
    if com_B is None:
        m_tot = max(float(np.sum(m_elem)), 1e-18)
        com = np.sum(m_elem[:, None] * r_c, axis=0) / m_tot
    else:
        com = np.asarray(com_B, dtype=np.float64)

    r_rel = r_c - com[None, :]
    a_G = np.asarray(a_G_B, dtype=np.float64)
    om = np.asarray(omega_B, dtype=np.float64)
    al = np.asarray(alpha_B, dtype=np.float64)
    g = np.asarray(gravity_B, dtype=np.float64)

    a_euler = np.cross(al[None, :], r_rel)
    a_cent = np.cross(om[None, :], np.cross(om[None, :], r_rel))
    a_tot = a_G[None, :] + a_euler + a_cent - g[None, :]
    f_elem = -m_elem[:, None] * a_tot

    f_nodal = np.zeros((mesh.n_nodes, 3), dtype=np.float64)
    for d in range(3):
        np.add.at(f_nodal[:, d], mesh.conn.ravel(), np.repeat(f_elem[:, d] / 8.0, 8))
    return f_nodal.ravel()


def compute_dalembert_sensitivity_u_dot_df(
    mesh: StructuredHexMesh3D,
    rho_field: np.ndarray,
    u_glob: np.ndarray,
    a_G_B: np.ndarray,
    omega_B: np.ndarray,
    alpha_B: np.ndarray,
    gravity_B: np.ndarray,
    com_B: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact element-wise directional derivative `u^T (df_inert / drho_e)` in FP64.

    Includes both the direct mass derivative term and, when `com_B is None`, the exact
    adjoint contribution from the density-dependent center-of-mass shift:
        `d(com)/d(rho_e) = (m_unit / m_tot) * (r_e - com)`.

    For self-adjoint compliance `C = f^T u` under design-dependent load `f(rho)`, the full
    gradient with respect to physical element density is:
        `dC / drho_e = -u^T (dK / drho_e) u + 2 u^T (df_inert / drho_e)`.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_field: Element density field of shape `(nx, ny, nz)` or flat `n_elems`.
        u_glob: Global nodal displacement vector `(mesh.n_dof,)` in mm.
        a_G_B: Center-of-mass linear acceleration in body frame (mm/s²), shape `(3,)`.
        omega_B: Angular velocity in body frame (rad/s), shape `(3,)`.
        alpha_B: Angular acceleration in body frame (rad/s²), shape `(3,)`.
        gravity_B: Gravity vector in body frame (mm/s²), shape `(3,)`.
        com_B: Optional fixed center-of-mass coordinate (mm); `None` enables COM-shift derivative.

    Returns:
        1D `np.float64` array of length `mesh.n_elems` containing `u^T (df_inert / drho_e)`.
    """
    rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
    m_unit = float(mesh.rho_mat * mesh.elem_vol)
    m_el = m_unit * rho_flat
    r_c = mesh.elem_centers
    m_sum = float(np.sum(m_el))
    if com_B is None:
        m_tot = max(m_sum, 1e-18)
        com = np.sum(m_el[:, None] * r_c, axis=0) / m_tot
    else:
        m_tot = max(m_sum, 1e-18)
        com = np.asarray(com_B, dtype=np.float64)

    r_rel = r_c - com[None, :]
    a_G = np.asarray(a_G_B, dtype=np.float64)
    om = np.asarray(omega_B, dtype=np.float64)
    al = np.asarray(alpha_B, dtype=np.float64)
    g = np.asarray(gravity_B, dtype=np.float64)

    A = _skew(al) + _skew(om) @ _skew(om)
    a_tot = (a_G - g)[None, :] + (r_rel @ A.T)
    f_unit = -m_unit * a_tot

    u_nodes = np.asarray(u_glob, dtype=np.float64).reshape(mesh.n_nodes, 3)
    u_bar = np.mean(u_nodes[mesh.conn], axis=1)
    res = np.sum(u_bar * f_unit, axis=1)

    if com_B is None and m_sum > 1e-18:
        w_com = np.sum(m_el[:, None] * (u_bar @ A), axis=0) / m_tot
        res = res + m_unit * (r_rel @ w_com)
    return res.astype(np.float64)


def project_dalembert_modal_forces(
    mesh: StructuredHexMesh3D,
    rho_field: np.ndarray,
    phi_full: np.ndarray,
    a_G_B: np.ndarray,
    omega_B: np.ndarray,
    alpha_B: np.ndarray,
    gravity_B: np.ndarray,
    com_B: np.ndarray | None = None,
) -> np.ndarray:
    """Compute vectorized exact modal inertia forces `Phi^T f_inert(rho, t)` across all timesteps.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_field: Element density field of shape `(nx, ny, nz)` or flat `n_elems`.
        phi_full: Mass-orthonormal mode shape matrix of shape `(mesh.n_dof, n_modes)`.
        a_G_B: Linear acceleration history `(n_t, 3)` in mm/s².
        omega_B: Angular velocity history `(n_t, 3)` in rad/s.
        alpha_B: Angular acceleration history `(n_t, 3)` in rad/s².
        gravity_B: Gravity history `(n_t, 3)` in mm/s².
        com_B: Optional fixed center-of-mass coordinate (mm); `None` uses mass-weighted COM.

    Returns:
        Modal inertia force matrix of shape `(n_modes, n_t)` in FP64.
    """
    rho_flat = np.asarray(rho_field, dtype=np.float64).ravel()
    m_el = mesh.rho_mat * mesh.elem_vol * rho_flat
    r_c = mesh.elem_centers
    if com_B is None:
        m_tot = max(float(np.sum(m_el)), 1e-18)
        com = np.sum(m_el[:, None] * r_c, axis=0) / m_tot
    else:
        com = np.asarray(com_B, dtype=np.float64)
    r_rel = r_c - com[None, :]

    phi_arr = np.asarray(phi_full, dtype=np.float64)
    n_modes = phi_arr.shape[1]
    a_t = np.asarray(a_G_B, dtype=np.float64)
    om_t = np.asarray(omega_B, dtype=np.float64)
    al_t = np.asarray(alpha_B, dtype=np.float64)
    g_t = np.asarray(gravity_B, dtype=np.float64)
    n_t = a_t.shape[0]

    phi_nodes = phi_arr.reshape(mesh.n_nodes, 3, n_modes).transpose(2, 0, 1)
    phi_bar = np.mean(phi_nodes[:, mesh.conn, :], axis=2)

    c_trans = -np.einsum("e,mea->ma", m_el, phi_bar)
    c_euler = -np.einsum("e,mea->ma", m_el, np.cross(r_rel[None, :, :], phi_bar))
    c_cent = -np.einsum("e,mea,eb->mab", m_el, phi_bar, r_rel).reshape(n_modes, 9)

    om_sq = np.sum(om_t**2, axis=1)
    w_t = np.einsum("ta,tb->tab", om_t, om_t) - om_sq[:, None, None] * np.eye(3)[None, :, :]
    return c_trans @ (a_t - g_t).T + c_euler @ al_t.T + c_cent @ w_t.reshape(n_t, 9).T


@dataclass
class InertiaReliefResult:
    """Result container for free-free 3D inertia relief static equilibrium analysis.

    Attributes:
        f_balanced: Self-equilibrated nodal load vector `(n_dof,)` in Newtons (FP64).
        a_rigid_body: Equivalent rigid-body COM acceleration `[a_x, a_y, a_z, alpha_x, alpha_y, alpha_z]`
            of shape `(6,)` in `(mm/s², rad/s²)`.
        u_elastic: Mass-orthogonal free-free elastic displacement vector `(n_dof,)` in mm (FP64).
        residual_force_norm: Euclidean norm of net force residual `||(R^T f_balanced)[:3]||_2` (N).
        residual_moment_norm: Euclidean norm of net moment residual `||(R^T f_balanced)[3:]||_2` (N·mm).
        rbm_orthogonality_err: Length-scaled mass-orthogonality residual
            `||R_s^T M u_elastic||_2 / (||M u_elastic||_2 + 1e-30)` (dimensionless).
        compliance_Nmm: Free-free elastic strain-energy compliance `f_balanced^T u_elastic` (N·mm).
        com_mm: Mass-weighted center-of-mass coordinate of shape `(3,)` in mm (FP64).
    """

    f_balanced: np.ndarray
    a_rigid_body: np.ndarray
    u_elastic: np.ndarray
    residual_force_norm: float
    residual_moment_norm: float
    rbm_orthogonality_err: float
    compliance_Nmm: float
    com_mm: np.ndarray


def build_rigid_body_modes_3d(coords: np.ndarray, com: np.ndarray) -> np.ndarray:
    """Build exact 3D nodal rigid-body mode matrix `R` of shape `(3 * n_nodes, 6)` in FP64.

    Columns `0..2` contain unit translational modes (`e_x`, `e_y`, `e_z`). Columns `3..5`
    contain infinitesimal rotational modes about `com`: `[1,0,0] x r_rel`, `[0,1,0] x r_rel`,
    and `[0,0,1] x r_rel`, where `r_rel = coords - com`.

    Args:
        coords: Nodal coordinates of shape `(n_nodes, 3)` in mm.
        com: Reference center-of-mass coordinate of shape `(3,)` in mm.

    Returns:
        Rigid-body mode matrix `R` of shape `(3 * n_nodes, 6)` with dtype `np.float64`.

    Raises:
        ValueError: If `coords` is not 2D with 3 columns or `com` does not have shape `(3,)`.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"coords must have shape (n_nodes, 3), got {pts.shape}.")
    origin = np.asarray(com, dtype=np.float64)
    if origin.shape != (3,):
        raise ValueError(f"com must have shape (3,), got {origin.shape}.")

    n_nodes = pts.shape[0]
    r_rel = pts - origin[None, :]
    R = np.zeros((3 * n_nodes, 6), dtype=np.float64)

    R[0::3, 0] = 1.0
    R[1::3, 1] = 1.0
    R[2::3, 2] = 1.0

    # Infinitesimal rotational modes: e_k x r_rel
    R[1::3, 3] = -r_rel[:, 2]
    R[2::3, 3] = r_rel[:, 1]
    R[0::3, 4] = r_rel[:, 2]
    R[2::3, 4] = -r_rel[:, 0]
    R[0::3, 5] = -r_rel[:, 1]
    R[1::3, 5] = r_rel[:, 0]
    return R


def _select_321_support_dofs(
    mesh: StructuredHexMesh3D,
    R_s: np.ndarray,
    support_triplet: tuple[int, int, int] | None,
) -> np.ndarray:
    """Validate and select 6 isostatic 3-2-1 kinematic support DOFs for a non-collinear triplet.

    Prefers the canonical assignment `(n0: xyz, n1: yz, n2: z)` when well-conditioned, and
    otherwise selects the best-conditioned `(n0: xyz, n1: 2 DOFs, n2: 1 DOF)` combination so
    arbitrary non-collinear triplets in any plane are handled robustly.

    Args:
        mesh: Source 3D structured hexahedral mesh.
        R_s: Length-scaled rigid-body mode matrix of shape `(mesh.n_dof, 6)`.
        support_triplet: Optional 3-node tuple `(n0, n1, n2)`; `None` uses default corners
            `(0, 0, 0)`, `(nx, 0, 0)`, and `(0, ny, 0)`.

    Returns:
        1D `np.int32` array of 6 global DOF indices that suppress all 6 rigid-body modes.

    Raises:
        ValueError: If node indices are invalid, duplicated, collinear, or ill-conditioned.
    """
    if support_triplet is None:
        n0 = 0
        n1 = mesh.nx * mesh.nny * mesh.nnz
        n2 = mesh.ny * mesh.nnz
    else:
        if len(support_triplet) != 3:
            raise ValueError(f"support_triplet must contain exactly 3 node indices, got {support_triplet}.")
        parsed: list[int] = []
        for idx in support_triplet:
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise TypeError(f"support_triplet entries must be integers, got {type(idx).__name__}.")
            val = int(idx)
            if not (0 <= val < mesh.n_nodes):
                raise ValueError(f"Support node index {val} out of range [0, {mesh.n_nodes - 1}].")
            parsed.append(val)
        n0, n1, n2 = parsed
        if len({n0, n1, n2}) != 3:
            raise ValueError(f"support_triplet nodes must be distinct, got {support_triplet}.")

    p0, p1, p2 = mesh.coords[n0], mesh.coords[n1], mesh.coords[n2]
    v1 = p1 - p0
    v2 = p2 - p0
    cross_norm = float(np.linalg.norm(np.cross(v1, v2)))
    scale = max(float(np.linalg.norm(v1)) * float(np.linalg.norm(v2)), 1e-30)
    if cross_norm <= 1e-12 * scale:
        raise ValueError(f"support_triplet nodes {n0, n1, n2} must be non-collinear.")

    canonical = np.array(
        [3 * n0, 3 * n0 + 1, 3 * n0 + 2, 3 * n1 + 1, 3 * n1 + 2, 3 * n2 + 2],
        dtype=np.int32,
    )
    cond_can = float(np.linalg.cond(R_s[canonical, :]))
    if np.isfinite(cond_can) and cond_can < 1e6:
        return canonical

    best_dofs: np.ndarray | None = None
    best_cond = float("inf")
    for d1a, d1b in ((0, 1), (0, 2), (1, 2)):
        for d2 in (0, 1, 2):
            cand = np.array(
                [3 * n0, 3 * n0 + 1, 3 * n0 + 2, 3 * n1 + d1a, 3 * n1 + d1b, 3 * n2 + d2],
                dtype=np.int32,
            )
            cond = float(np.linalg.cond(R_s[cand, :]))
            if np.isfinite(cond) and cond < best_cond:
                best_cond = cond
                best_dofs = cand

    if best_dofs is None or best_cond >= 1e10:
        raise ValueError(
            f"support_triplet {n0, n1, n2} cannot robustly constrain all 6 RBMs (cond={best_cond:.3e})."
        )
    return best_dofs


def compute_inertia_relief_loads(
    mesh: StructuredHexMesh3D,
    rho_field: np.ndarray,
    f_ext: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute self-equilibrated free-free inertia relief nodal loads in FP64.

    Solves the exact 6x6 rigid-body equilibrium equation `M_rb a_rb = R^T f_ext` using the
    lumped nodal mass matrix `M = diag(mesh.lumped_mass_vector(rho_field))`, with internal
    characteristic-length scaling for rotational conditioning, and returns
    `f_balanced = f_ext - M R a_rb`.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_field: Element density field of shape `(nx, ny, nz)` or flat `n_elems`.
        f_ext: Unbalanced external nodal force vector of length `mesh.n_dof` in Newtons.

    Returns:
        Tuple `(f_balanced, a_rb, com, R)` where:
            - `f_balanced`: Self-equilibrated nodal load vector `(mesh.n_dof,)` in N (FP64).
            - `a_rb`: Equivalent COM rigid-body acceleration `(6,)` in `(mm/s², rad/s²)`.
            - `com`: Mass-weighted center-of-mass coordinate `(3,)` in mm (FP64).
            - `R`: Exact 3D rigid-body mode matrix `(mesh.n_dof, 6)` in FP64.

    Raises:
        ValueError: If `f_ext` has wrong size, total mass is non-positive, or `M_rb` is singular.
    """
    f_arr = np.asarray(f_ext, dtype=np.float64).ravel()
    if f_arr.size != mesh.n_dof:
        raise ValueError(f"Expected f_ext of length {mesh.n_dof}, got {f_arr.size}.")

    m_vec = mesh.lumped_mass_vector(rho_field)
    m_node = m_vec[0::3]
    m_tot = float(np.sum(m_node))
    if not np.isfinite(m_tot) or m_tot <= 0.0:
        raise ValueError(f"Total mass must be finite and strictly positive, got {m_tot}.")

    com = np.sum(m_node[:, None] * mesh.coords, axis=0) / m_tot
    R = build_rigid_body_modes_3d(mesh.coords, com)
    l_char = max(float(np.max(np.linalg.norm(mesh.coords - com[None, :], axis=1))), 1e-12)

    R_s = R.copy()
    R_s[:, 3:] /= l_char
    MR_s = m_vec[:, None] * R_s
    M_rb_s = R_s.T @ MR_s
    M_rb_s = 0.5 * (M_rb_s + M_rb_s.T)

    cond_m = float(np.linalg.cond(M_rb_s))
    if not np.isfinite(cond_m) or cond_m > 1e14:
        raise ValueError(f"Rigid-body mass matrix is singular or ill-conditioned (cond={cond_m:.3e}).")

    a_rb_s = np.linalg.solve(M_rb_s, R_s.T @ f_arr)
    a_rb = a_rb_s.copy()
    a_rb[3:] /= l_char
    f_balanced = f_arr - MR_s @ a_rb_s
    return f_balanced, a_rb, com, R


def solve_inertia_relief_static(
    mesh: StructuredHexMesh3D,
    rho_field: np.ndarray,
    f_ext: np.ndarray,
    penal: float = 3.0,
    support_triplet: tuple[int, int, int] | None = None,
) -> InertiaReliefResult:
    """Solve a free-free 3D linear static problem via inertia relief and 3-2-1 temporary supports.

    Computes the self-equilibrated load `f_balanced`, solves `K_ff u_f = f_balanced_f` on an
    isostatic non-collinear 3-2-1 kinematic support using sparse LU (`scipy.sparse.linalg.splu`),
    and projects out rigid-body drift via exact mass-orthogonality (`R^T M u_elastic = 0`) so
    the resulting elastic displacement field is invariant to the choice of support triplet.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_field: Element density field of shape `(nx, ny, nz)` or flat `n_elems`.
        f_ext: Unbalanced external nodal force vector of length `mesh.n_dof` in Newtons.
        penal: SIMP penalization exponent passed to `mesh.assemble_K`.
        support_triplet: Optional 3-node tuple `(n0, n1, n2)` defining a non-collinear 3-2-1
            temporary kinematic support. `None` uses `(0, 0, 0)`, `(nx, 0, 0)`, `(0, ny, 0)`.

    Returns:
        `InertiaReliefResult` containing `f_balanced`, `a_rigid_body`, `u_elastic`, equilibrium
        residuals, length-scaled mass-orthogonality error, compliance, and COM coordinate.
    """
    f_balanced, a_rb, com, R = compute_inertia_relief_loads(mesh, rho_field, f_ext)
    m_vec = mesh.lumped_mass_vector(rho_field)
    l_char = max(float(np.max(np.linalg.norm(mesh.coords - com[None, :], axis=1))), 1e-12)

    R_s = R.copy()
    R_s[:, 3:] /= l_char
    MR_s = m_vec[:, None] * R_s
    M_rb_s = R_s.T @ MR_s
    M_rb_s = 0.5 * (M_rb_s + M_rb_s.T)

    sup_dofs = _select_321_support_dofs(mesh, R_s, support_triplet)
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[sup_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    K = mesh.assemble_K(rho_field, penal=penal)
    K_ff = K[free_dofs, :][:, free_dofs].tocsc()
    u_tmp = np.zeros(mesh.n_dof, dtype=np.float64)
    u_tmp[free_dofs] = splu(K_ff).solve(f_balanced[free_dofs])

    # Project out rigid-body drift: u_elastic = u_tmp - R M_rb^{-1} R^T M u_tmp
    a_drift_s = np.linalg.solve(M_rb_s, R_s.T @ (m_vec * u_tmp))
    u_elastic = u_tmp - R_s @ a_drift_s

    rb_res = R.T @ f_balanced
    residual_force_norm = float(np.linalg.norm(rb_res[:3]))
    residual_moment_norm = float(np.linalg.norm(rb_res[3:]))
    mu = m_vec * u_elastic
    rbm_orthogonality_err = float(np.linalg.norm(R_s.T @ mu) / (np.linalg.norm(mu) + 1e-30))
    compliance_Nmm = float(f_balanced @ u_elastic)

    return InertiaReliefResult(
        f_balanced=f_balanced,
        a_rigid_body=a_rb,
        u_elastic=u_elastic,
        residual_force_norm=residual_force_norm,
        residual_moment_norm=residual_moment_norm,
        rbm_orthogonality_err=rbm_orthogonality_err,
        compliance_Nmm=compliance_Nmm,
        com_mm=com,
    )
