"""Design-dependent modal ESL extraction with mode-acceleration dynamic residual correction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load, verify_nodal_resultant
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import compute_dalembert_nodal_forces, project_dalembert_modal_forces


@dataclass
class ModalESLExtraction:
    """Result container for design-dependent structural modal ESL extraction."""

    esl_indices: list[int]
    esl_times_s: list[float]
    f_ext_list: list[np.ndarray]
    f_modal_dyn_corr_list: list[np.ndarray]
    f_total_esl_list: list[np.ndarray]
    inertia_norms_N: list[float]
    U_dyn_ratios: list[float]
    modal_freqs_hz: list[float]
    daf: float
    rbe_err: float


def select_esl_peak_timesteps(
    U_dyn: np.ndarray,
    force_B: np.ndarray,
    moment_B: np.ndarray,
    max_loadcases: int = 5,
    min_sep: int = 5,
) -> list[int]:
    """Select critical timesteps from dynamic energy extrema and signed 6-DoF load peaks.

    Collects global/local maxima of ``U_dyn`` plus both positive and negative peaks of
    every force/moment channel, then ranks candidates by ``U_dyn`` descending so critical
    ``Fz``/``Mz`` and rebound peaks are never starved by fixed axis ordering.
    """
    n_t = int(U_dyn.shape[0])
    cand_set: set[int] = {int(np.argmax(U_dyn))}
    # Add local maxima of U_dyn for multi-impact / rebound events.
    if n_t >= 3:
        loc_max = np.flatnonzero((U_dyn[1:-1] >= U_dyn[:-2]) & (U_dyn[1:-1] > U_dyn[2:])) + 1
        for idx in loc_max:
            cand_set.add(int(idx))
    for d in range(3):
        if float(np.max(np.abs(force_B[:, d]))) > 1e-12:
            cand_set.add(int(np.argmax(force_B[:, d])))
            cand_set.add(int(np.argmin(force_B[:, d])))
        if float(np.max(np.abs(moment_B[:, d]))) > 1e-12:
            cand_set.add(int(np.argmax(moment_B[:, d])))
            cand_set.add(int(np.argmin(moment_B[:, d])))

    ranked = sorted(cand_set, key=lambda idx: float(U_dyn[idx]), reverse=True)
    selected: list[int] = []
    for idx in ranked:
        if all(abs(idx - s) >= min_sep for s in selected):
            selected.append(idx)
        if len(selected) >= max_loadcases:
            break
    return sorted(selected)


def compute_structural_eigenmodes(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    free_dofs: np.ndarray,
    *,
    n_modes: int = 6,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    K_ff: Any | None = None,
    lu_ff: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve `K_ff phi = omega^2 M_ff phi` using Pedersen (2000) lumped mass in FP64.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_3d: Current physical density field `(nx, ny, nz)`.
        free_dofs: 1D array of unconstrained global DOF indices.
        n_modes: Requested number of lowest vibration modes.
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff threshold.
        K_ff: Optional pre-assembled reduced stiffness matrix `(n_free, n_free)`.
        lu_ff: Optional pre-factorized `splu(K_ff)` handle for fast shift-invert `eigsh`.

    Returns:
        Tuple `(omegas_rad_s, Phi_full, m_vec)` where `Phi_full` has shape `(n_dof, k)`
        and is `M`-orthonormal (`Phi^T M Phi = I`).
    """
    m_vec = mesh.lumped_mass_vector(rho_3d, pedersen_cutoff=pedersen_cutoff)
    free_arr = np.asarray(free_dofs, dtype=np.int64)
    n_f = free_arr.size
    m_f = np.maximum(m_vec[free_arr], 1e-18)

    if K_ff is None:
        K_full = mesh.assemble_K(rho_3d, penal=penal)
        K_ff_csc = K_full[free_arr][:, free_arr].tocsc()
    else:
        K_ff_csc = K_ff.tocsc() if hasattr(K_ff, "tocsc") else K_ff

    k_eff = max(1, min(int(n_modes), n_f - 2)) if n_f > 2 else n_f
    if n_f <= 4 or k_eff >= n_f - 1:
        k_dense = K_ff_csc.toarray()
        inv_sqrt_m = 1.0 / np.sqrt(m_f)
        a_sym = (k_dense * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
        a_sym = 0.5 * (a_sym + a_sym.T)
        evals_all, evecs_all = eigh(a_sym)
        evals = evals_all[:k_eff]
        evecs_f = inv_sqrt_m[:, None] * evecs_all[:, :k_eff]
    else:
        lu_use = splu(K_ff_csc) if lu_ff is None else lu_ff
        op_inv = LinearOperator((n_f, n_f), matvec=lu_use.solve, dtype=np.float64)
        m_mat = diags(m_f, format="csc")
        evals, evecs_f = eigsh(
            K_ff_csc,
            k=k_eff,
            M=m_mat,
            sigma=0.0,
            OPinv=op_inv,
            which="LM",
        )

    order = np.argsort(np.real(evals))
    evals = np.maximum(np.real(evals[order]), 1e-12)
    evecs_f = np.real(evecs_f[:, order])

    # Enforce exact M-orthonormality
    phi_full = np.zeros((mesh.n_dof, evecs_f.shape[1]), dtype=np.float64)
    for m_idx in range(evecs_f.shape[1]):
        v = evecs_f[:, m_idx]
        norm_m = float(np.sqrt(max(float(v @ (m_f * v)), 1e-30)))
        phi_full[free_arr, m_idx] = v / norm_m

    omegas = np.sqrt(evals).astype(np.float64)
    return omegas, phi_full, m_vec


def extract_design_dependent_esl(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    load_nodes: np.ndarray,
    fixed_nodes: np.ndarray,
    timeseries: MBDTimeSeries,
    *,
    load_scale: float = 1.0,
    damping_zeta: float = 0.03,
    include_inertia: bool = True,
    max_esl_cases: int = 4,
    n_modes: int = 6,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    K_ff: Any | None = None,
    lu_ff: Any | None = None,
    fixed_dofs: np.ndarray | None = None,
) -> ModalESLExtraction:
    """Extract Equivalent Static Loads (ESLs) using live structural eigenmodes at `rho_3d`.

    Uses mode-acceleration dynamic residual correction so static truncation error is zero:
        `f_modal_dyn_corr = M * Phi * diag(omega^2) * (q_dyn(t_i) - q_qs(t_i))`
        `f_total_esl(t_i) = f_ext(t_i) + f_inert(rho, t_i) + f_modal_dyn_corr(t_i)`

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_3d: Current physical element density field `(nx, ny, nz)`.
        load_nodes: 0-based node indices where 6-DoF joint loads act.
        fixed_nodes: 0-based constrained node indices.
        timeseries: MBD time series in body frame (`mm-N-s`).
        load_scale: Scale factor applied to forces, moments, and linear accelerations.
        damping_zeta: Modal damping ratio for Newmark-beta integration.
        include_inertia: Include 3D d'Alembert inertia loads in modal excitation and ESLs.
        max_esl_cases: Maximum number of critical ESL timesteps to select.
        n_modes: Number of lowest structural eigenmodes used in modal superposition.
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff.
        K_ff: Optional pre-assembled reduced stiffness matrix `(n_free, n_free)`.
        lu_ff: Optional pre-factorized `splu(K_ff)` handle.

    Returns:
        `ModalESLExtraction` with critical timesteps, separated force terms, modes, and DAF.
    """
    t_arr = np.asarray(timeseries.t, dtype=np.float64)
    dt = float(np.median(np.diff(t_arr)))
    F_s = timeseries.force_B * float(load_scale)
    M_s = timeseries.moment_B * float(load_scale)
    a_s = timeseries.a_G_B * float(load_scale)

    fix_arr = np.asarray(fixed_nodes, dtype=np.int64)
    ld_arr = np.asarray(load_nodes, dtype=np.int64)
    if fixed_dofs is None:
        fixed_dofs_arr = np.concatenate([3 * fix_arr + d for d in range(3)])
    else:
        fixed_dofs_arr = np.unique(np.asarray(fixed_dofs, dtype=np.int64))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs_arr] = False
    free_dofs = np.flatnonzero(free_mask)

    omegas, phi_full, m_vec = compute_structural_eigenmodes(
        mesh,
        rho_3d,
        free_dofs,
        n_modes=n_modes,
        penal=penal,
        pedersen_cutoff=pedersen_cutoff,
        K_ff=K_ff,
        lu_ff=lu_ff,
    )

    # 6-DoF RBE distribution basis matrix (n_dof, 6)
    b_rbe = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    for col in range(6):
        fv = np.zeros(3, dtype=np.float64)
        mv = np.zeros(3, dtype=np.float64)
        if col < 3:
            fv[col] = 1.0
        else:
            mv[col - 3] = 1.0
        fr = distribute_6dof_rbe_load(mesh.coords, ld_arr, fv, mv)
        for idx_n, nd in enumerate(ld_arr):
            b_rbe[3 * int(nd) : 3 * int(nd) + 3, col] += fr[idx_n]

    loads_6 = np.hstack([F_s, M_s])
    p_modal = (phi_full.T @ b_rbe) @ loads_6.T
    if include_inertia:
        p_modal = p_modal + project_dalembert_modal_forces(
            mesh,
            rho_3d,
            phi_full,
            a_s,
            timeseries.omega_B,
            timeseries.alpha_B,
            timeseries.gravity_B,
        )

    q_dyn, q_qs, U_dyn = newmark_modal_integrate(omegas, p_modal, dt=dt, zeta=damping_zeta)
    U_qs = 0.5 * np.sum((omegas[:, None] ** 2) * (q_qs**2), axis=0)
    U_max = max(float(np.max(U_dyn)), 1e-18)
    daf_val = float(np.sqrt(U_max / max(float(np.max(U_qs)), 1e-18)))
    esl_idx = select_esl_peak_timesteps(
        U_dyn,
        F_s,
        M_s,
        max_loadcases=max_esl_cases,
        min_sep=max(1, len(t_arr) // 25),
    )

    f_ext_list: list[np.ndarray] = []
    f_corr_list: list[np.ndarray] = []
    f_tot_list: list[np.ndarray] = []
    inertia_norms: list[float] = []
    u_ratios: list[float] = []
    rbe_err = 0.0

    omega_sq = omegas**2
    for ti in esl_idx:
        Fc, Mc = F_s[ti], M_s[ti]
        f_rbe = distribute_6dof_rbe_load(mesh.coords, ld_arr, Fc, Mc)
        F_chk, M_chk = verify_nodal_resultant(mesh.coords, ld_arr, f_rbe)
        rbe_err = max(rbe_err, float(max(np.linalg.norm(F_chk - Fc), np.linalg.norm(M_chk - Mc))))
        f_ext = b_rbe @ np.concatenate([Fc, Mc])

        dq = q_dyn[:, ti] - q_qs[:, ti]
        f_corr = m_vec * (phi_full @ (omega_sq * dq))
        f_corr[fixed_dofs_arr] = 0.0

        inert_norm = 0.0
        f_inert = np.zeros(mesh.n_dof, dtype=np.float64)
        if include_inertia:
            f_inert = compute_dalembert_nodal_forces(
                mesh,
                rho_3d,
                a_s[ti],
                timeseries.omega_B[ti],
                timeseries.alpha_B[ti],
                timeseries.gravity_B[ti],
            )
            inert_norm = float(np.linalg.norm(f_inert))

        f_ext_list.append(f_ext)
        f_corr_list.append(f_corr)
        f_tot_list.append(f_ext + f_inert + f_corr)
        inertia_norms.append(inert_norm)
        u_ratios.append(float(U_dyn[ti] / U_max))

    return ModalESLExtraction(
        esl_indices=esl_idx,
        esl_times_s=[float(t_arr[i]) for i in esl_idx],
        f_ext_list=f_ext_list,
        f_modal_dyn_corr_list=f_corr_list,
        f_total_esl_list=f_tot_list,
        inertia_norms_N=inertia_norms,
        U_dyn_ratios=u_ratios,
        modal_freqs_hz=[float(w / (2.0 * np.pi)) for w in omegas],
        daf=daf_val,
        rbe_err=rbe_err,
    )
