"""OptiStruct-grade response aggregators and constraint evaluators with exact adjoint sensitivities."""
from __future__ import annotations

from typing import Any

import numpy as np

from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.mbd.inertia_loads import compute_dalembert_sensitivity_u_dot_df

VON_MISES_MATRIX_3D = np.array(
    [
        [1.0, -0.5, -0.5, 0.0, 0.0, 0.0],
        [-0.5, 1.0, -0.5, 0.0, 0.0, 0.0],
        [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
    ],
    dtype=np.float64,
)


def ks_aggregation(values: np.ndarray, kappa: float = 12.0, *, conservative: bool = False) -> float:
    """Smooth Kreisselmeier-Steinhauser aggregation (set ``conservative=True`` for true upper bound)."""
    val, _ = ks_aggregation_with_grad(values, kappa=kappa, conservative=conservative)
    return val


def ks_aggregation_with_grad(
    values: np.ndarray,
    kappa: float = 12.0,
    *,
    conservative: bool = False,
) -> tuple[float, np.ndarray]:
    """Return ``(KS_value, dKS/dv)`` using shift-stabilized log-sum-exp in FP64.

    When ``conservative=True``, omits the ``1/N`` average factor so
    ``KS_upper(v) >= max(v)`` strictly (required for inequality constraints).
    """
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}.")
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("values must be non-empty.")
    vmax = float(np.max(v))
    exp_shifted = np.exp(kappa * (v - vmax))
    sum_exp = float(np.sum(exp_shifted))
    denom_n = 1.0 if conservative else float(v.size)
    val = vmax + (1.0 / kappa) * float(np.log(sum_exp / denom_n))
    grad = exp_shifted / sum_exp
    return val, grad


def ks_smooth_min(values: np.ndarray, kappa: float = 12.0, *, conservative: bool = False) -> float:
    """Smooth KS lower-bound aggregation (set ``conservative=True`` for true lower bound)."""
    val, _ = ks_smooth_min_with_grad(values, kappa=kappa, conservative=conservative)
    return val


def ks_smooth_min_with_grad(
    values: np.ndarray,
    kappa: float = 12.0,
    *,
    conservative: bool = False,
) -> tuple[float, np.ndarray]:
    """Return ``(KS_min_value, dKS_min/dv)`` in FP64."""
    val_neg, grad_neg = ks_aggregation_with_grad(
        -np.asarray(values, dtype=np.float64), kappa=kappa, conservative=conservative
    )
    return -val_neg, grad_neg


def pnorm_stress_qp(vm_stress: np.ndarray, rho: np.ndarray, p_norm: float = 8.0, q_relax: float = 0.5) -> float:
    """Overflow-safe Le et al. (2010) qp-relaxed P-norm stress measure preventing low-density singularity."""
    val, _, _ = pnorm_stress_qp_with_grad(vm_stress, rho, p_norm=p_norm, q_relax=q_relax)
    return val


def pnorm_stress_qp_with_grad(
    vm_stress: np.ndarray,
    rho: np.ndarray,
    p_norm: float = 8.0,
    q_relax: float = 0.5,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Overflow-safe qp-relaxed P-norm stress with exact partial derivatives in FP64.

    Formula:
        `sigma_PN = (mean( (rho^q * sigma_vm)^p ))^(1/p)`

    Returns:
        Tuple `(sigma_pn, d_sigma_pn / d_vm_stress, d_sigma_pn / d_rho)`.
    """
    if p_norm < 1.0:
        raise ValueError(f"p_norm must be >= 1.0, got {p_norm}.")
    s_vm = np.maximum(np.asarray(vm_stress, dtype=np.float64), 0.0)
    r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-12)
    if s_vm.shape != r.shape:
        raise ValueError(f"Shape mismatch: vm_stress {s_vm.shape} vs rho {r.shape}.")

    rq = r**q_relax
    s_eff = rq * s_vm
    s_max = float(np.max(s_eff))
    if s_max <= 1e-30:
        zeros = np.zeros_like(s_eff)
        return 0.0, zeros, zeros

    scaled = s_eff / s_max
    mean_pow = float(np.mean(scaled**p_norm))
    sigma_pn = s_max * (mean_pow ** (1.0 / p_norm))

    d_s_eff = (1.0 / s_eff.size) * (mean_pow ** (1.0 / p_norm - 1.0)) * (scaled ** (p_norm - 1.0))
    d_vm = d_s_eff * rq
    d_rho = d_s_eff * (q_relax * (r ** (q_relax - 1.0)) * s_vm)
    return float(sigma_pn), d_vm, d_rho


def compute_element_von_mises_3d(
    mesh: StructuredHexMesh3D,
    u_glob: np.ndarray,
    edofs: np.ndarray,
    eps_mpa: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centroid solid von Mises stress (MPa) and Voigt stress arrays in FP64.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        u_glob: Global nodal displacement vector `(mesh.n_dof,)` in mm.
        edofs: Element DOF connectivity array `(mesh.n_elems, 24)`.
        eps_mpa: Small smoothing constant (MPa) to ensure differentiability at zero stress.

    Returns:
        Tuple `(vm, sig, vsig)` with shapes `(n_elems,)`, `(n_elems, 6)`, and `(n_elems, 6)`.
    """
    ue = np.asarray(u_glob, dtype=np.float64)[edofs]
    sig = ue @ mesh.S0_centroid.T
    vsig = sig @ VON_MISES_MATRIX_3D
    vm = np.sqrt(np.maximum(np.sum(sig * vsig, axis=1), 0.0) + float(eps_mpa) ** 2)
    return vm, sig, vsig


def compute_element_von_mises_gp_3d(
    mesh: StructuredHexMesh3D,
    u_glob: np.ndarray,
    edofs: np.ndarray,
    eps_mpa: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``2x2x2`` Gauss-point solid von Mises stress (MPa) for every H8 element in FP64.

    Element-centroid sampling systematically under-predicts bending peak stress by 15~35% on
    coarse meshes; evaluating all 8 Gauss points reveals near-surface bending stress peaks.

    Args:
        mesh: Source 3D structured hexahedral mesh (``mm-N-s-MPa-tonne``).
        u_glob: Global nodal displacement vector ``(mesh.n_dof,)`` in mm.
        edofs: Element DOF connectivity array ``(mesh.n_elems, 24)``.
        eps_mpa: Small smoothing constant (MPa) to ensure differentiability at zero stress.

    Returns:
        Tuple ``(vm_gp_max, vm_gp_all)`` with shapes ``(n_elems,)`` and ``(n_elems, 8)``.
    """
    ue = np.asarray(u_glob, dtype=np.float64)[edofs]
    # sig_gp shape: (n_elems, 8, 6)
    sig_gp = np.einsum("ei,gji->egj", ue, mesh.S0_gp)
    vsig_gp = np.einsum("egj,jk->egk", sig_gp, VON_MISES_MATRIX_3D)
    vm_all = np.sqrt(np.maximum(np.sum(sig_gp * vsig_gp, axis=2), 0.0) + float(eps_mpa) ** 2)
    return np.max(vm_all, axis=1), vm_all


def evaluate_eigenfreq_constraint(
    mesh: StructuredHexMesh3D,
    rho_phys_3d: np.ndarray,
    free_dofs: np.ndarray,
    edofs: np.ndarray,
    min_freq_hz: float,
    *,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    n_modes: int = 3,
    ks_kappa: float = 12.0,
    K_ff: Any | None = None,
    lu_ff: Any | None = None,
) -> tuple[float, np.ndarray, float, list[float]]:
    """Evaluate normalized Pedersen (2000) KS smooth-min eigenfrequency constraint `g <= 0`.

    Constraint definition (using constant target scale `lambda_target = (2*pi*min_freq_hz)^2`
    to preserve exact KS differentiation across coalescing/repeated modes):
        `g_freq = 1.0 - KS_min(lambda_k / lambda_target) <= 0`.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_phys_3d: Physical element density field `(nx, ny, nz)`.
        free_dofs: Unconstrained global DOF indices.
        edofs: Element DOF connectivity array `(mesh.n_elems, 24)`.
        min_freq_hz: Required lower bound on the fundamental frequency (Hz).
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff threshold.
        n_modes: Number of lowest modes included in the KS smooth-min aggregation.
        ks_kappa: KS smooth-min aggregation parameter.
        K_ff: Optional pre-assembled reduced stiffness matrix.
        lu_ff: Optional pre-factorized `splu(K_ff)` handle.

    Returns:
        Tuple `(g_freq, dg_freq_3d, f1_hz, freqs_hz)`.
    """
    if min_freq_hz <= 0.0:
        raise ValueError(f"min_freq_hz must be positive, got {min_freq_hz}.")
    omegas, phi_full, _ = compute_structural_eigenmodes(
        mesh,
        rho_phys_3d,
        free_dofs,
        n_modes=n_modes,
        penal=penal,
        pedersen_cutoff=pedersen_cutoff,
        K_ff=K_ff,
        lu_ff=lu_ff,
    )
    evals = omegas**2
    freqs_hz = [float(w / (2.0 * np.pi)) for w in omegas]
    lam_target = (2.0 * np.pi * float(min_freq_hz)) ** 2
    ks_val, ks_w = ks_smooth_min_with_grad(evals / lam_target, kappa=ks_kappa, conservative=True)
    g_freq = float(1.0 - ks_val)

    E_min = float(mesh.e_min_ratio * mesh.E0)
    rf = np.asarray(rho_phys_3d, dtype=np.float64).ravel()
    dE_dr = penal * (rf ** (penal - 1.0)) * (float(mesh.E0) - E_min)
    pc = float(pedersen_cutoff)
    drho_m = np.where(rf >= pc, 1.0, 6.0 * ((rf / pc) ** 5))
    dm_dr = float(mesh.rho_mat * mesh.elem_vol) * drho_m

    dlam_ks = np.zeros(mesh.n_elems, dtype=np.float64)
    for k in range(evals.size):
        pk = phi_full[:, k]
        pke = pk[edofs]
        k_term = dE_dr * np.einsum("ij,jk,ik->i", pke, mesh.Ke_unit, pke)
        pk_sq = np.sum(pk.reshape(mesh.n_nodes, 3) ** 2, axis=1)
        m_term = float(evals[k]) * dm_dr * np.mean(pk_sq[mesh.conn], axis=1)
        dlam_ks += float(ks_w[k]) * (k_term - m_term)

    dg_freq = (-(1.0 / lam_target) * dlam_ks).reshape(mesh.nx, mesh.ny, mesh.nz)
    return g_freq, dg_freq, freqs_hz[0], freqs_hz


def evaluate_pnorm_stress_constraint(
    mesh: StructuredHexMesh3D,
    rho_phys_3d: np.ndarray,
    free_dofs: np.ndarray,
    edofs: np.ndarray,
    lu_ff: Any,
    u_list: list[np.ndarray],
    kin_list: list[dict[str, np.ndarray] | None],
    max_stress_mpa: float,
    *,
    active_mask: np.ndarray | None = None,
    penal: float = 3.0,
    p_norm: float = 8.0,
    q_relax: float = 0.5,
    case_ks_kappa: float = 12.0,
    include_inertia_sensitivity: bool = True,
    stress_scale_factor: float = 1.0,
    spcd_dofs_list: list[np.ndarray | None] | None = None,
    K_full: Any | None = None,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Evaluate normalized qp-relaxed P-norm von Mises stress constraint `g <= 0` with adjoint grad.

    Aggregates across load cases using the constant allowable stress scale `max_stress_mpa`
    and includes the adjoint d'Alembert inertia sensitivity `lambda^T (df_inert / drho_e)`
    when `include_inertia_sensitivity=True`.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_phys_3d: Physical element density field `(nx, ny, nz)`.
        free_dofs: Unconstrained global DOF indices.
        edofs: Element DOF connectivity array `(mesh.n_elems, 24)`.
        lu_ff: Pre-factorized `splu(K_ff)` handle reused for adjoint solves.
        u_list: Global displacement vectors for each evaluated load case.
        kin_list: Optional d'Alembert kinematics dicts corresponding to `u_list`.
        max_stress_mpa: Upper-bound allowable P-norm von Mises stress (MPa).
        active_mask: Optional boolean mask `(nx, ny, nz)` excluding permanent void elements.
        penal: SIMP stiffness penalization exponent `p`.
        p_norm: P-norm stress aggregation exponent.
        q_relax: qp-relaxation exponent (`0.5` per Le et al. 2010).
        case_ks_kappa: KS aggregation parameter across multiple load cases.
        include_inertia_sensitivity: Include `lambda^T (df_inert / drho_e)` for inertia cases.

    Returns:
        Tuple `(g_stress, dg_stress_3d, sigma_pnorm_mpa, vm_env_3d)`.
    """
    if max_stress_mpa <= 0.0:
        raise ValueError(f"max_stress_mpa must be positive, got {max_stress_mpa}.")
    if not u_list:
        raise ValueError("u_list must contain at least one load case displacement vector.")

    rf = np.asarray(rho_phys_3d, dtype=np.float64).ravel()
    if active_mask is None:
        active_idx = np.arange(mesh.n_elems, dtype=np.int64)
    else:
        active_idx = np.flatnonzero(np.asarray(active_mask, dtype=bool).ravel())
        if active_idx.size == 0:
            active_idx = np.arange(mesh.n_elems, dtype=np.int64)

    E_min = float(mesh.e_min_ratio * mesh.E0)
    dE_dr = penal * (rf ** (penal - 1.0)) * (float(mesh.E0) - E_min)
    s_allow = float(max_stress_mpa)

    s_pn_list: list[float] = []
    dg_list: list[np.ndarray] = []
    vm_env = np.zeros(mesh.n_elems, dtype=np.float64)

    for idx_case, (u_k, kin_k) in enumerate(zip(u_list, kin_list)):
        vm, _, vsig = compute_element_von_mises_3d(mesh, u_k, edofs)
        s_pn_k, dpn_dvm_act, dpn_drho_act = pnorm_stress_qp_with_grad(
            vm[active_idx], rf[active_idx], p_norm=p_norm, q_relax=q_relax
        )
        dpn_dvm = np.zeros(mesh.n_elems, dtype=np.float64)
        dpn_drho = np.zeros(mesh.n_elems, dtype=np.float64)
        dpn_dvm[active_idx] = dpn_dvm_act
        dpn_drho[active_idx] = dpn_drho_act

        dvm_due = (vsig / vm[:, None]) @ mesh.S0_centroid
        r_adj_e = dpn_dvm[:, None] * dvm_due
        r_adj = np.zeros(mesh.n_dof, dtype=np.float64)
        np.add.at(r_adj, edofs.ravel(), r_adj_e.ravel())

        lam = np.zeros(mesh.n_dof, dtype=np.float64)
        spcd_k = spcd_dofs_list[idx_case] if spcd_dofs_list is not None else None
        if spcd_k is not None and K_full is not None:
            from scipy.sparse.linalg import splu as _splu

            free_k = np.setdiff1d(free_dofs, np.asarray(spcd_k, dtype=np.int64), assume_unique=False)
            if free_k.size > 0:
                lu_k = _splu(K_full[free_k][:, free_k].tocsc())
                lam[free_k] = lu_k.solve(r_adj[free_k])
        else:
            lam[free_dofs] = lu_ff.solve(r_adj[free_dofs])
        dg_k = dpn_drho - dE_dr * np.einsum("ij,jk,ik->i", lam[edofs], mesh.Ke_unit, u_k[edofs])
        if include_inertia_sensitivity and kin_k is not None:
            dg_k = dg_k + compute_dalembert_sensitivity_u_dot_df(mesh, rho_phys_3d, lam, **kin_k)

        s_pn_list.append(float(s_pn_k) * float(stress_scale_factor))
        dg_list.append(dg_k * float(stress_scale_factor))
        vm_env = np.maximum(vm_env, vm * (rf**q_relax))

    if len(s_pn_list) == 1:
        sigma_pn_env = s_pn_list[0]
        g_stress = sigma_pn_env / s_allow - 1.0
        dg_stress = dg_list[0] / s_allow
    else:
        ks_val, ks_w = ks_aggregation_with_grad(
            np.asarray(s_pn_list, dtype=np.float64) / s_allow, kappa=case_ks_kappa, conservative=True
        )
        sigma_pn_env = float(ks_val * s_allow)
        g_stress = float(ks_val - 1.0)
        dg_stress = sum(float(w_k) * dg_k for w_k, dg_k in zip(ks_w, dg_list)) / s_allow

    return (
        float(g_stress),
        dg_stress.reshape(mesh.nx, mesh.ny, mesh.nz),
        float(sigma_pn_env),
        vm_env.reshape(mesh.nx, mesh.ny, mesh.nz),
    )
