"""Initial vs Optimized full-motion stress, strain, displacement, and modal audit utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from wht_hto.dynamics.modal_cms import solve_full_fem_eigenmodes
from wht_hto.dynamics.transient_newmark import newmark_modal_integrate
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.optimization.responses import compute_element_von_mises_3d


@dataclass
class PerformanceComparison:
    """Summary comparison metrics between initial and optimized 3D designs."""

    init_vm_p99_mpa: float
    opt_vm_p99_mpa: float
    init_max_u_mm: float
    opt_max_u_mm: float
    init_f1_hz: float
    opt_f1_hz: float
    init_vol_frac: float
    opt_vol_frac: float


@dataclass
class FullTransientAuditResult:
    """Full modal + Newmark-beta transient audit comparing initial vs optimized designs."""

    comparison: PerformanceComparison
    init_daf: float
    opt_daf: float
    init_vm_max_mpa: float
    opt_vm_max_mpa: float
    mass_init_g: float
    mass_opt_g: float
    mass_reduction_pct: float
    f1_gain_pct: float
    disp_reduction_pct: float
    vm_p99_reduction_pct: float
    init_peak_step: int
    opt_peak_step: int
    n_steps: int
    dt_s: float


def _pedersen_lumped_mass_vector(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    pedersen_cutoff: float = 0.1,
) -> np.ndarray:
    """Assemble Pedersen (2000) modified lumped nodal mass vector to suppress void artificial modes."""
    rf = np.clip(np.asarray(rho_3d, dtype=np.float64).ravel(), 1e-6, 1.0)
    scale = np.where(rf < pedersen_cutoff, (rf / pedersen_cutoff) ** 5.0 * rf, rf)
    m_el = scale * mesh.elem_vol * mesh.rho_mat
    m_nodal = np.zeros(mesh.n_nodes, dtype=np.float64)
    np.add.at(m_nodal, mesh.conn, (m_el / 8.0)[:, None])
    return np.repeat(np.maximum(m_nodal, 1e-18), 3)


def _eval_single_design_transient(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    f_ts: np.ndarray,
    dt_s: float,
    free_dofs: np.ndarray,
    edofs: np.ndarray,
    *,
    penal: float,
    n_modes: int,
    zeta: float,
    solid_threshold: float,
) -> dict[str, float | int]:
    K_ff = mesh.assemble_K(rho_3d, penal=penal)[free_dofs][:, free_dofs].tocsc()
    m_vec = _pedersen_lumped_mass_vector(mesh, rho_3d)
    m_f = m_vec[free_dofs]
    k_eff = min(int(n_modes), max(1, free_dofs.size - 2))
    freqs_hz, phi_f = solve_full_fem_eigenmodes(K_ff, m_f, n_modes=k_eff)
    omegas = 2.0 * np.pi * freqs_hz

    f_f = f_ts[free_dofs, :]  # (n_free, n_t)
    p_modal = phi_f.T @ f_f
    q_dyn, q_qs, _ = newmark_modal_integrate(omegas, p_modal, dt=dt_s, zeta=zeta)

    # Modal-acceleration residual correction using static direct LU
    lu_f = splu(K_ff)
    u_dyn_f = phi_f @ q_dyn
    u_qs_f = phi_f @ q_qs
    # Compute modal peak step and evaluate static residual at that critical instant
    disp_dyn_approx = np.max(np.abs(u_dyn_f), axis=0)
    disp_qs_approx = np.max(np.abs(u_qs_f), axis=0)
    peak_step = int(np.argmax(disp_dyn_approx))
    peak_qs_step = int(np.argmax(disp_qs_approx))

    u_stat_peak = lu_f.solve(f_f[:, peak_step])
    u_peak_f = u_stat_peak + (u_dyn_f[:, peak_step] - u_qs_f[:, peak_step])
    u_stat_qs_peak = lu_f.solve(f_f[:, peak_qs_step])

    u_peak = np.zeros(mesh.n_dof, dtype=np.float64)
    u_peak[free_dofs] = u_peak_f
    u_qs_peak = np.zeros(mesh.n_dof, dtype=np.float64)
    u_qs_peak[free_dofs] = u_stat_qs_peak

    peak_dyn_u = float(np.max(np.linalg.norm(u_peak.reshape(mesh.n_nodes, 3), axis=1)))
    peak_qs_u = float(np.max(np.linalg.norm(u_qs_peak.reshape(mesh.n_nodes, 3), axis=1)))
    daf = peak_dyn_u / max(peak_qs_u, 1e-18)

    vm_flat, _, _ = compute_element_von_mises_3d(mesh, u_peak, edofs)
    solid = np.asarray(rho_3d, dtype=np.float64).ravel() >= float(solid_threshold)
    vm_vals = vm_flat[solid] if np.any(solid) else vm_flat
    vm_max = float(np.max(vm_vals)) if vm_vals.size else 0.0
    vm_p99 = float(np.percentile(vm_vals, 99.0)) if vm_vals.size else 0.0

    return {
        "f1_hz": float(freqs_hz[0]),
        "peak_u_mm": peak_dyn_u,
        "daf": float(daf),
        "vm_max_mpa": vm_max,
        "vm_p99_mpa": vm_p99,
        "peak_step": peak_step,
    }


def run_full_transient_audit(
    mesh: StructuredHexMesh3D,
    rho_init: np.ndarray,
    rho_opt: np.ndarray,
    f_timeseries: np.ndarray,
    dt_s: float,
    *,
    fixed_dofs: np.ndarray | None = None,
    fixed_nodes: np.ndarray | None = None,
    penal: float = 3.0,
    n_modes: int = 6,
    zeta: float = 0.03,
    solid_threshold: float = 0.45,
    void_mask: np.ndarray | None = None,
) -> FullTransientAuditResult:
    """Run modal + Newmark-beta transient audit comparing initial vs optimized 3D designs.

    Args:
        mesh: Structured 3D H8 mesh (``mm-N-s-MPa-tonne``).
        rho_init: Initial element density field ``(nx, ny, nz)``.
        rho_opt: Optimized element density field ``(nx, ny, nz)``.
        f_timeseries: Nodal force time series of shape ``(n_dof, n_t)`` in Newtons.
        dt_s: Uniform time step size (s).
        fixed_dofs: Optional component-wise constrained global DOF indices.
        fixed_nodes: Optional fully fixed node indices (defaults to ``mesh.axis_A_nodes``).
        penal: SIMP stiffness penalization exponent.
        n_modes: Number of eigenmodes used for modal transient superposition.
        zeta: Uniform modal viscous damping ratio.
        solid_threshold: Threshold defining solid elements for von Mises stress statistics.
        void_mask: Optional boolean void mask excluded from mass/volume fraction calculations.

    Returns:
        ``FullTransientAuditResult`` containing ``PerformanceComparison``, DAFs, masses,
        and relative reduction/gain percentages.
    """
    f_ts = np.asarray(f_timeseries, dtype=np.float64)
    if f_ts.ndim != 2 or f_ts.shape[0] != mesh.n_dof or f_ts.shape[1] < 2:
        raise ValueError(f"Expected f_timeseries shape ({mesh.n_dof}, n_t>=2), got {f_ts.shape}.")
    r_init = np.asarray(rho_init, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
    r_opt = np.asarray(rho_opt, dtype=np.float64).reshape(mesh.nx, mesh.ny, mesh.nz)
    if fixed_dofs is not None:
        fd = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    else:
        fn = mesh.axis_A_nodes if fixed_nodes is None else np.asarray(fixed_nodes, dtype=np.int64)
        fd = np.unique(np.concatenate([3 * fn + d for d in range(3)]))
    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fd] = False
    free_dofs = np.flatnonzero(free_mask)

    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    st_i = _eval_single_design_transient(
        mesh, r_init, f_ts, dt_s, free_dofs, edofs, penal=penal, n_modes=n_modes, zeta=zeta, solid_threshold=solid_threshold
    )
    st_o = _eval_single_design_transient(
        mesh, r_opt, f_ts, dt_s, free_dofs, edofs, penal=penal, n_modes=n_modes, zeta=zeta, solid_threshold=solid_threshold
    )

    nonvoid = np.ones((mesh.nx, mesh.ny, mesh.nz), dtype=bool) if void_mask is None else ~np.asarray(void_mask, dtype=bool)
    vf_init = float(np.mean(r_init[nonvoid]))
    vf_opt = float(np.mean(r_opt[nonvoid]))
    # Convert tonne -> g (1 tonne = 1e6 g)
    mass_init_g = float(np.sum(r_init[nonvoid]) * mesh.elem_vol * (mesh.rho_mat * 1e6))
    mass_opt_g = float(np.sum(r_opt[nonvoid]) * mesh.elem_vol * (mesh.rho_mat * 1e6))

    comp = PerformanceComparison(
        init_vm_p99_mpa=float(st_i["vm_p99_mpa"]),
        opt_vm_p99_mpa=float(st_o["vm_p99_mpa"]),
        init_max_u_mm=float(st_i["peak_u_mm"]),
        opt_max_u_mm=float(st_o["peak_u_mm"]),
        init_f1_hz=float(st_i["f1_hz"]),
        opt_f1_hz=float(st_o["f1_hz"]),
        init_vol_frac=vf_init,
        opt_vol_frac=vf_opt,
    )
    return FullTransientAuditResult(
        comparison=comp,
        init_daf=float(st_i["daf"]),
        opt_daf=float(st_o["daf"]),
        init_vm_max_mpa=float(st_i["vm_max_mpa"]),
        opt_vm_max_mpa=float(st_o["vm_max_mpa"]),
        mass_init_g=mass_init_g,
        mass_opt_g=mass_opt_g,
        mass_reduction_pct=100.0 * (mass_init_g - mass_opt_g) / max(mass_init_g, 1e-18),
        f1_gain_pct=100.0 * (comp.opt_f1_hz - comp.init_f1_hz) / max(comp.init_f1_hz, 1e-18),
        disp_reduction_pct=100.0 * (comp.init_max_u_mm - comp.opt_max_u_mm) / max(comp.init_max_u_mm, 1e-18),
        vm_p99_reduction_pct=100.0 * (comp.init_vm_p99_mpa - comp.opt_vm_p99_mpa) / max(comp.init_vm_p99_mpa, 1e-18),
        init_peak_step=int(st_i["peak_step"]),
        opt_peak_step=int(st_o["peak_step"]),
        n_steps=int(f_ts.shape[1]),
        dt_s=float(dt_s),
    )
