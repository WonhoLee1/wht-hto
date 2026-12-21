"""Direct 3D transient Newmark-beta adjoint solver with Revolve binomial checkpointing.

Implements Phase 5B (`M5B-1`) of WHT-HTO:
- Full 3D linear transient dynamics `M u'' + C u' + K u = f(t, rho)` with Rayleigh damping
  `C = alpha * M + beta * K` and unconditionally stable average-acceleration Newmark-beta
  (`gamma = 0.5, beta = 0.25`) in FP64 (`mm-N-s-MPa-tonne`).
- Single sparse LU factorization of the effective stiffness matrix
  `K_eff = K + a1 * C + a0 * M` reused across all forward and reverse-adjoint steps.
- Exact consistent discrete adjoint sensitivities (Jensen et al. 2014) including Pedersen (2000)
  mass derivatives, Rayleigh damping derivatives, explicit energy derivatives, and design-dependent
  3D d'Alembert inertia force derivatives (with density-dependent COM-shift adjoint terms).
- Griewank & Walther (2000) optimal recursive binomial checkpointing (`revolve_schedule`) to
  reduce trajectory storage from `O(n_t * n_free)` to `O(n_checkpoints * n_free)`.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from wht_hto.dynamics.esl_extractor import compute_structural_eigenmodes
from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.geometry.mpc_coupling import distribute_6dof_rbe_load
from wht_hto.kratos_adapter.modal_dynamic import compute_rayleigh_damping
from wht_hto.mbd.base_adapter import MBDTimeSeries
from wht_hto.mbd.inertia_loads import compute_dalembert_sensitivity_u_dot_df
from wht_hto.optimization.responses import ks_aggregation_with_grad

_VALID_OBJECTIVES = ("time_integrated_energy", "time_integrated_compliance", "ks_peak_energy")


@dataclass(frozen=True)
class DirectTransientAdjointConfig:
    """Configuration for the direct 3D transient Newmark-beta adjoint solver.

    Attributes:
        objective: Time-domain scalar objective to evaluate and differentiate:
            `"time_integrated_energy"`, `"time_integrated_compliance"`, or `"ks_peak_energy"`.
        rayleigh_alpha: Fixed mass-proportional Rayleigh damping coefficient (1/s).
        rayleigh_beta: Fixed stiffness-proportional Rayleigh damping coefficient (s).
        damping_zeta: Target modal damping ratio used only to compute `(alpha, beta)` from the
            first two structural eigenmodes when both `rayleigh_alpha == 0.0` and
            `rayleigh_beta == 0.0` and `damping_zeta > 0.0`. For exact finite-difference
            sensitivity consistency, pass explicit fixed `rayleigh_alpha` and `rayleigh_beta`.
        include_inertia: Include design-dependent 3D d'Alembert inertia and gravity body forces
            (and their exact COM-shift adjoint sensitivity).
        use_checkpointing: Enable Griewank & Walther (2000) Revolve binomial checkpointing.
        n_checkpoints: Number of checkpoint slots retained when `use_checkpointing=True`.
        ks_kappa: Kreisselmeier-Steinhauser aggregation parameter for `"ks_peak_energy"`.
        ks_scale_ref: Constant reference strain energy scale (N*mm) used in `"ks_peak_energy"`
            for exact FD-consistent KS aggregation. Defaults to `1.0` when `None`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff threshold.
    """

    objective: Literal[
        "time_integrated_energy",
        "time_integrated_compliance",
        "ks_peak_energy",
    ] = "time_integrated_energy"
    rayleigh_alpha: float = 0.0
    rayleigh_beta: float = 0.0
    damping_zeta: float = 0.03
    include_inertia: bool = True
    use_checkpointing: bool = True
    n_checkpoints: int = 8
    ks_kappa: float = 12.0
    ks_scale_ref: float | None = None
    pedersen_cutoff: float = 0.1


@dataclass
class DirectTransientAdjointResult:
    """Output container for direct 3D transient objective, gradient, and diagnostics.

    Attributes:
        objective_value: Evaluated scalar objective in FP64 (N*mm).
        grad_rho_3d: Exact discrete gradient `dJ / d(rho_phys)` of shape `(nx, ny, nz)` in FP64.
        U_dyn_timeseries: Elastic strain energy history `0.5 * u_n^T K u_n` of shape `(n_t,)`.
        U_dyn_max: Peak dynamic strain energy `max_n U_n` (N*mm).
        peak_disp_mm: Maximum absolute free-DOF displacement `max_{n,i} |u_{n,i}|` (mm).
        rayleigh_alpha_used: Actual mass-proportional Rayleigh coefficient used (1/s).
        rayleigh_beta_used: Actual stiffness-proportional Rayleigh coefficient used (s).
        n_recomputations: Total forward timesteps executed during the backward/recompute phase
            (`0` when `use_checkpointing=False` or `n_checkpoints >= n_t`).
        memory_saved_ratio: Fraction of trajectory snapshots saved by checkpointing,
            `max(0.0, 1.0 - min(n_checkpoints, n_t) / n_t)` when `use_checkpointing=True`, else `0.0`.
        elapsed_s: Wall-clock runtime of the full forward + adjoint evaluation (s).
    """

    objective_value: float
    grad_rho_3d: np.ndarray
    U_dyn_timeseries: np.ndarray
    U_dyn_max: float
    peak_disp_mm: float
    rayleigh_alpha_used: float
    rayleigh_beta_used: float
    n_recomputations: int
    memory_saved_ratio: float
    elapsed_s: float


def _binomial_capacity(snaps: int, reps: int) -> int:
    """Return Griewank-Walther binomial capacity `C(snaps + reps, snaps)`."""
    if snaps < 0 or reps < 0:
        return 0
    return math.comb(snaps + reps, snaps)


def revolve_schedule(n_steps: int, n_snaps: int) -> list[tuple[str, int, int]]:
    """Generate an optimal Griewank & Walther (2000) binomial checkpointing schedule.

    Produces a sequence of tape actions reversing timesteps `0, 1, ..., n_steps - 1` strictly
    once in decreasing order `n_steps - 1, ..., 0`, starting from the forward state at step `0`
    in working memory and using at most `n_snaps` snapshot slots (`0 .. n_snaps - 1`).

    Action tuples `(op, arg1, arg2)`:
        - `("store", slot, step)`: save current forward state at `step` into `slot`.
        - `("advance", start, end)`: advance working state from `start` to `end` (`end > start`).
        - `("restore", slot, step)`: load saved forward state at `step` from `slot`.
        - `("reverse", step, step)`: run reverse adjoint update at timestep `step`.

    Args:
        n_steps: Total number of discrete states/timesteps (`>= 1`).
        n_snaps: Maximum number of available checkpoint slots (`>= 1`).

    Returns:
        Ordered list of `(action, arg1, arg2)` tuples.

    Raises:
        ValueError: If `n_steps < 1` or `n_snaps < 1`.
    """
    n_s = int(n_steps)
    n_c = int(n_snaps)
    if n_s < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    if n_c < 1:
        raise ValueError(f"n_snaps must be >= 1, got {n_snaps}.")

    actions: list[tuple[str, int, int]] = []

    def _emit(start: int, end: int, slot_base: int, avail: int) -> None:
        """Emit optimal schedule for inclusive interval `[start, end]` with state `start` live."""
        if start == end:
            actions.append(("reverse", start, start))
            return

        span = end - start  # number of forward transitions to reach `end`
        length = span + 1   # number of discrete states in `[start, end]`

        if avail == 1:
            actions.append(("store", slot_base, start))
            actions.append(("advance", start, end))
            actions.append(("reverse", end, end))
            for step in range(end - 1, start, -1):
                actions.append(("restore", slot_base, start))
                actions.append(("advance", start, step))
                actions.append(("reverse", step, step))
            actions.append(("restore", slot_base, start))
            actions.append(("reverse", start, start))
            return

        if avail >= span:
            for step in range(start, end):
                actions.append(("store", slot_base + (step - start), step))
                actions.append(("advance", step, step + 1))
            actions.append(("reverse", end, end))
            for step in range(end - 1, start - 1, -1):
                actions.append(("restore", slot_base + (step - start), step))
                actions.append(("reverse", step, step))
            return

        # Find minimal repetition count t >= 2 such that C(avail + t, avail) >= length.
        reps = 1
        while _binomial_capacity(avail, reps) < length:
            reps += 1

        # Optimal Griewank-Walther split minimizing F(length, avail) = k + F(length-k, avail-1) + F(k, avail).
        left_hi = _binomial_capacity(avail, reps - 1)
        right_lo = _binomial_capacity(avail - 1, reps - 1)
        k = min(left_hi, length - right_lo)
        mid = start + k

        actions.append(("store", slot_base, start))
        actions.append(("advance", start, mid))
        _emit(mid, end, slot_base + 1, avail - 1)
        actions.append(("restore", slot_base, start))
        _emit(start, mid - 1, slot_base, avail)

    _emit(0, n_s - 1, 0, n_c)
    return actions


def _validate_config(cfg: DirectTransientAdjointConfig) -> None:
    """Validate configuration fields and fail loudly on invalid parameters."""
    if cfg.objective not in _VALID_OBJECTIVES:
        raise ValueError(f"Unsupported objective {cfg.objective!r}; expected one of {_VALID_OBJECTIVES}.")
    if cfg.rayleigh_alpha < 0.0 or cfg.rayleigh_beta < 0.0:
        raise ValueError(
            f"Rayleigh coefficients must be non-negative, got alpha={cfg.rayleigh_alpha}, beta={cfg.rayleigh_beta}."
        )
    if cfg.damping_zeta < 0.0:
        raise ValueError(f"damping_zeta must be non-negative, got {cfg.damping_zeta}.")
    if cfg.use_checkpointing and cfg.n_checkpoints < 1:
        raise ValueError(f"n_checkpoints must be >= 1 when use_checkpointing=True, got {cfg.n_checkpoints}.")
    if cfg.ks_kappa <= 0.0:
        raise ValueError(f"ks_kappa must be positive, got {cfg.ks_kappa}.")
    if cfg.ks_scale_ref is not None and cfg.ks_scale_ref <= 0.0:
        raise ValueError(f"ks_scale_ref must be positive when provided, got {cfg.ks_scale_ref}.")
    if cfg.pedersen_cutoff <= 0.0:
        raise ValueError(f"pedersen_cutoff must be positive, got {cfg.pedersen_cutoff}.")


def _build_rbe_basis_free(
    mesh: StructuredHexMesh3D,
    load_nodes: np.ndarray,
    free_dofs: np.ndarray,
) -> np.ndarray:
    """Build reduced 6-DoF RBE load distribution matrix `(n_free, 6)` in FP64."""
    ld_arr = np.asarray(load_nodes, dtype=np.int64).ravel()
    b_rbe = np.zeros((mesh.n_dof, 6), dtype=np.float64)
    if ld_arr.size == 0:
        return b_rbe[free_dofs, :]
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
    return b_rbe[free_dofs, :].copy()


def _build_inertia_nodal_moments(
    mesh: StructuredHexMesh3D,
    rho_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact lumped nodal mass and first mass moment about the COM in FP64.

    Enables O(n_nodes) exact reconstruction of `compute_dalembert_nodal_forces` at any
    timestep without storing an `(n_free, n_t)` force trajectory:
        `f_inert[i](t) = -m_node[i] * (a_G(t) - g(t)) - (skew(alpha) + skew(omega)^2) @ mr_node[i]`.
    """
    m_elem = mesh.rho_mat * mesh.elem_vol * rho_flat
    r_c = mesh.elem_centers
    m_tot = max(float(np.sum(m_elem)), 1e-18)
    com = np.sum(m_elem[:, None] * r_c, axis=0) / m_tot
    r_rel = r_c - com[None, :]

    conn_flat = mesh.conn.ravel()
    m_share = np.repeat(m_elem / 8.0, 8)
    m_node = np.zeros(mesh.n_nodes, dtype=np.float64)
    np.add.at(m_node, conn_flat, m_share)

    mr_node = np.zeros((mesh.n_nodes, 3), dtype=np.float64)
    for d in range(3):
        np.add.at(mr_node[:, d], conn_flat, np.repeat((m_elem / 8.0) * r_rel[:, d], 8))
    return m_node, mr_node


def _make_force_evaluator(
    mesh: StructuredHexMesh3D,
    free_dofs: np.ndarray,
    b_rbe_free: np.ndarray,
    loads_6: np.ndarray,
    include_inertia: bool,
    m_node_inert: np.ndarray | None,
    mr_node_inert: np.ndarray | None,
    a_s: np.ndarray,
    om_t: np.ndarray,
    al_t: np.ndarray,
    g_t: np.ndarray,
) -> Callable[[int], np.ndarray]:
    """Create an O(n_dof) per-step evaluator returning total reduced load `f_free(n)`."""
    if not include_inertia or m_node_inert is None or mr_node_inert is None:
        return lambda n: b_rbe_free @ loads_6[n]

    def _eval(n: int) -> np.ndarray:
        ag_m_g = a_s[n] - g_t[n]
        om = om_t[n]
        al = al_t[n]
        f_nodal = -m_node_inert[:, None] * ag_m_g[None, :]
        # Exact rotational term: -(alpha x mr + omega x (omega x mr))
        a_euler = np.cross(al[None, :], mr_node_inert)
        a_cent = np.cross(om[None, :], np.cross(om[None, :], mr_node_inert))
        f_nodal = f_nodal - (a_euler + a_cent)
        return (b_rbe_free @ loads_6[n]) + f_nodal.ravel()[free_dofs]

    return _eval


def _resolve_rayleigh_coefficients(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray,
    free_dofs: np.ndarray,
    K_ff: sparse.csc_matrix,
    cfg: DirectTransientAdjointConfig,
    penal: float,
) -> tuple[float, float]:
    """Return fixed Rayleigh damping coefficients `(alpha, beta)` in FP64."""
    if cfg.rayleigh_alpha == 0.0 and cfg.rayleigh_beta == 0.0 and cfg.damping_zeta > 0.0:
        omegas_2, _, _ = compute_structural_eigenmodes(
            mesh,
            rho_3d,
            free_dofs,
            n_modes=2,
            penal=penal,
            pedersen_cutoff=cfg.pedersen_cutoff,
            K_ff=K_ff,
        )
        f1_hz = float(omegas_2[0] / (2.0 * np.pi))
        f2_hz = float(omegas_2[1] / (2.0 * np.pi)) if omegas_2.size >= 2 else 1.05 * f1_hz
        return compute_rayleigh_damping(f1_hz, f2_hz, zeta=cfg.damping_zeta)
    return float(cfg.rayleigh_alpha), float(cfg.rayleigh_beta)


def _compute_energy_weights_and_objective(
    objective: str,
    U_n: np.ndarray,
    C_n: np.ndarray,
    w_trap: np.ndarray,
    ks_kappa: float,
    ks_scale_ref: float | None,
) -> tuple[float, np.ndarray | None]:
    """Compute scalar objective value and per-step strain-energy weights `alpha_n`."""
    if objective == "time_integrated_energy":
        return float(np.sum(w_trap * U_n)), w_trap
    if objective == "time_integrated_compliance":
        return float(np.sum(w_trap * C_n)), None
    scale = float(ks_scale_ref) if ks_scale_ref is not None else 1.0
    ks_val, ks_w = ks_aggregation_with_grad(U_n / scale, kappa=ks_kappa)
    return float(scale * ks_val), ks_w


def _accumulate_k_pair(
    bar_k_elem: np.ndarray,
    a_free: np.ndarray,
    b_free: np.ndarray,
    a_full: np.ndarray,
    b_full: np.ndarray,
    free_dofs: np.ndarray,
    edofs: np.ndarray,
    Ke_unit: np.ndarray,
    coeff: float = 1.0,
) -> None:
    """Accumulate `coeff * a^T (dK / dE_e) b` into `bar_k_elem` without dense matrices."""
    if coeff == 0.0:
        return
    a_full[free_dofs] = a_free
    b_full[free_dofs] = b_free
    a_e = a_full[edofs]
    b_e = b_full[edofs]
    bar_k_elem += coeff * np.sum((a_e @ Ke_unit) * b_e, axis=1)


def evaluate_direct_transient_objective_and_grad(
    mesh: StructuredHexMesh3D,
    rho_phys_3d: np.ndarray,
    load_nodes: np.ndarray,
    fixed_nodes: np.ndarray,
    timeseries: MBDTimeSeries,
    config: DirectTransientAdjointConfig | None = None,
    *,
    fixed_dofs: np.ndarray | None = None,
    load_scale: float = 1.0,
    penal: float = 3.0,
) -> DirectTransientAdjointResult:
    """Evaluate a 3D transient dynamic objective and its exact discrete adjoint gradient.

    Integrates `M(rho) u'' + C(rho) u' + K(rho) u = f(t, rho)` using average-acceleration
    Newmark-beta (`gamma=0.5, beta=0.25`) with a single `splu(K_eff)` factorization reused across
    all forward and reverse-adjoint steps. Optionally uses Griewank & Walther (2000) binomial
    checkpointing (`revolve_schedule`) to bound trajectory memory to `O(n_checkpoints * n_free)`.

    Note:
        When `config.rayleigh_alpha == 0.0` and `config.rayleigh_beta == 0.0` and
        `config.damping_zeta > 0.0`, `(alpha, beta)` are computed from the first two eigenmodes
        at `rho_phys_3d` and held fixed during the adjoint pass. For exact finite-difference
        gradient verification, pass explicit fixed `rayleigh_alpha` and `rayleigh_beta`.

    Args:
        mesh: Source 3D structured hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_phys_3d: Physical element density field of shape `(nx, ny, nz)` (or size `n_elems`).
        load_nodes: 0-based node indices where 6-DoF RBE joint loads are applied.
        fixed_nodes: 0-based constrained node indices (used when `fixed_dofs is None`).
        timeseries: MBD time series in body frame (`mm-N-s`). Must contain at least 2 timesteps.
        config: Optional `DirectTransientAdjointConfig`; defaults are used when `None`.
        fixed_dofs: Optional explicit 0-based global DOF indices to constrain.
        load_scale: Scalar multiplier applied to forces, moments, and linear accelerations.
        penal: SIMP stiffness penalization exponent `p`.

    Returns:
        `DirectTransientAdjointResult` with objective value, FP64 gradient `(nx, ny, nz)`,
        energy history, Rayleigh coefficients, recomputation count, memory savings, and timing.

    Raises:
        ValueError: On invalid configuration, shape mismatch, or non-positive timestep.
    """
    t_start = time.perf_counter()
    cfg = DirectTransientAdjointConfig() if config is None else config
    _validate_config(cfg)

    rho_flat = np.asarray(rho_phys_3d, dtype=np.float64).ravel()
    if rho_flat.size != mesh.n_elems:
        raise ValueError(f"Expected {mesh.n_elems} element densities, got {rho_flat.size}.")
    rho_3d = rho_flat.reshape(mesh.nx, mesh.ny, mesh.nz)

    t_arr = np.asarray(timeseries.t, dtype=np.float64).ravel()
    n_t = t_arr.size
    if n_t < 2:
        raise ValueError(f"timeseries must contain at least 2 timesteps, got {n_t}.")
    diffs = np.diff(t_arr)
    if np.any(diffs <= 0.0):
        raise ValueError("timeseries.t must be strictly increasing.")
    dt = float(np.median(diffs))

    F_s = np.asarray(timeseries.force_B, dtype=np.float64) * float(load_scale)
    M_s = np.asarray(timeseries.moment_B, dtype=np.float64) * float(load_scale)
    a_s = np.asarray(timeseries.a_G_B, dtype=np.float64) * float(load_scale)
    om_t = np.asarray(timeseries.omega_B, dtype=np.float64)
    al_t = np.asarray(timeseries.alpha_B, dtype=np.float64)
    g_t = np.asarray(timeseries.gravity_B, dtype=np.float64)
    for name, arr in (
        ("force_B", F_s),
        ("moment_B", M_s),
        ("a_G_B", a_s),
        ("omega_B", om_t),
        ("alpha_B", al_t),
        ("gravity_B", g_t),
    ):
        if arr.shape != (n_t, 3):
            raise ValueError(f"timeseries.{name} must have shape ({n_t}, 3), got {arr.shape}.")

    # Build constrained / free DOF sets.
    if fixed_dofs is not None:
        fixed_dofs_arr = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
        if fixed_dofs_arr.size > 0 and (fixed_dofs_arr[0] < 0 or fixed_dofs_arr[-1] >= mesh.n_dof):
            raise ValueError(f"fixed_dofs entries must lie in [0, {mesh.n_dof - 1}].")
    else:
        fix_nodes_arr = np.asarray(fixed_nodes, dtype=np.int64).ravel()
        fixed_dofs_arr = np.unique(np.concatenate([3 * fix_nodes_arr + d for d in range(3)]))

    free_mask = np.ones(mesh.n_dof, dtype=bool)
    free_mask[fixed_dofs_arr] = False
    free_dofs = np.flatnonzero(free_mask)
    n_free = free_dofs.size
    if n_free == 0:
        raise ValueError("All DOFs are constrained; at least one free DOF is required.")

    # Element DOF connectivity table (n_elems, 24).
    edofs = np.empty((mesh.n_elems, 24), dtype=np.int32)
    for a in range(8):
        edofs[:, 3 * a + 0] = 3 * mesh.conn[:, a] + 0
        edofs[:, 3 * a + 1] = 3 * mesh.conn[:, a] + 1
        edofs[:, 3 * a + 2] = 3 * mesh.conn[:, a] + 2

    # Assemble K_ff, lumped M_ff, Rayleigh C_ff, and factor K_eff ONCE.
    K_ff = mesh.assemble_K(rho_3d, penal=penal)[free_dofs, :][:, free_dofs].tocsc()
    m_vec = mesh.lumped_mass_vector(rho_3d, pedersen_cutoff=cfg.pedersen_cutoff)
    m_f = np.maximum(m_vec[free_dofs], 1e-30)

    alpha_r, beta_r = _resolve_rayleigh_coefficients(mesh, rho_3d, free_dofs, K_ff, cfg, penal)

    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt

    M_ff = sparse.diags(m_f, format="csc")
    K_eff = ((1.0 + a1 * beta_r) * K_ff + (a0 + a1 * alpha_r) * M_ff).tocsc()
    lu_eff = splu(K_eff)

    # Compact O(n_free) load evaluator (avoids allocating O(n_t * n_free) force history).
    b_rbe_free = _build_rbe_basis_free(mesh, load_nodes, free_dofs)
    loads_6 = np.hstack([F_s, M_s])
    if cfg.include_inertia:
        m_node_inert, mr_node_inert = _build_inertia_nodal_moments(mesh, rho_flat)
    else:
        m_node_inert, mr_node_inert = None, None
    get_f_free = _make_force_evaluator(
        mesh, free_dofs, b_rbe_free, loads_6, cfg.include_inertia, m_node_inert, mr_node_inert, a_s, om_t, al_t, g_t
    )

    def _matvec_C(v: np.ndarray) -> np.ndarray:
        return alpha_r * (m_f * v) + beta_r * (K_ff @ v)

    def _init_state() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u0 = np.zeros(n_free, dtype=np.float64)
        ud0 = np.zeros(n_free, dtype=np.float64)
        f0 = get_f_free(0)
        udd0 = (f0 - _matvec_C(ud0) - (K_ff @ u0)) / m_f
        return u0, ud0, udd0

    def _step_forward(
        state: tuple[np.ndarray, np.ndarray, np.ndarray],
        next_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_i, ud_i, udd_i = state
        f_np1 = get_f_free(next_idx)
        v_m = a0 * u_i + a2 * ud_i + udd_i
        v_c = a1 * u_i + ud_i
        rhs = f_np1 + m_f * v_m + _matvec_C(v_c)
        u_new = lu_eff.solve(rhs)
        udd_new = a0 * (u_new - u_i) - a2 * ud_i - udd_i
        ud_new = ud_i + 0.5 * dt * (udd_i + udd_new)
        return u_new, ud_new, udd_new

    use_full_storage = (not cfg.use_checkpointing) or (cfg.n_checkpoints >= n_t)
    memory_saved_ratio = (
        max(0.0, 1.0 - min(cfg.n_checkpoints, n_t) / n_t) if cfg.use_checkpointing else 0.0
    )

    # Initial forward pass: evaluate O(n_t) scalar histories (and store trajectory only if full storage).
    U_n = np.zeros(n_t, dtype=np.float64)
    C_n = np.zeros(n_t, dtype=np.float64)
    peak_disp_mm = 0.0

    u_hist: np.ndarray | None = None
    ud_hist: np.ndarray | None = None
    udd_hist: np.ndarray | None = None
    if use_full_storage:
        u_hist = np.empty((n_t, n_free), dtype=np.float64)
        ud_hist = np.empty((n_t, n_free), dtype=np.float64)
        udd_hist = np.empty((n_t, n_free), dtype=np.float64)

    state0 = _init_state()
    state = state0
    for n in range(n_t):
        if n > 0:
            state = _step_forward(state, n)
        u_cur, ud_cur, udd_cur = state
        if use_full_storage and u_hist is not None and ud_hist is not None and udd_hist is not None:
            u_hist[n] = u_cur
            ud_hist[n] = ud_cur
            udd_hist[n] = udd_cur
        Ku_cur = K_ff @ u_cur
        U_n[n] = 0.5 * float(u_cur @ Ku_cur)
        if cfg.objective == "time_integrated_compliance":
            C_n[n] = float(get_f_free(n) @ u_cur)
        disp_max = float(np.max(np.abs(u_cur)))
        peak_disp_mm = max(peak_disp_mm, disp_max)

    w_trap = np.ones(n_t, dtype=np.float64)
    w_trap[0] = 0.5
    w_trap[-1] = 0.5
    w_trap /= float(np.sum(w_trap))

    objective_value, alpha_energy = _compute_energy_weights_and_objective(
        cfg.objective, U_n, C_n, w_trap, cfg.ks_kappa, cfg.ks_scale_ref
    )

    # Reverse-mode adjoint accumulators (no dense matrices allocated).
    bar_k_elem = np.zeros(mesh.n_elems, dtype=np.float64)
    bar_m_free = np.zeros(n_free, dtype=np.float64)
    bar_inert_elem = np.zeros(mesh.n_elems, dtype=np.float64)

    a_full_buf = np.zeros(mesh.n_dof, dtype=np.float64)
    b_full_buf = np.zeros(mesh.n_dof, dtype=np.float64)
    bar_f_full_buf = np.zeros(mesh.n_dof, dtype=np.float64)

    bar_u = np.zeros(n_free, dtype=np.float64)
    bar_ud = np.zeros(n_free, dtype=np.float64)
    bar_udd = np.zeros(n_free, dtype=np.float64)
    state_next: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _dJ_du_dir(step_idx: int, u_step: np.ndarray, f_step: np.ndarray) -> np.ndarray:
        if alpha_energy is not None:
            return float(alpha_energy[step_idx]) * (K_ff @ u_step)
        return float(w_trap[step_idx]) * f_step

    def _dJ_df_dir(step_idx: int, u_step: np.ndarray) -> np.ndarray:
        if alpha_energy is None:
            return float(w_trap[step_idx]) * u_step
        return np.zeros(n_free, dtype=np.float64)

    def _accumulate_inertia_sens(step_idx: int, bar_f_free: np.ndarray) -> None:
        nonlocal bar_inert_elem
        if not cfg.include_inertia:
            return
        bar_f_full_buf[free_dofs] = bar_f_free
        bar_inert_elem += compute_dalembert_sensitivity_u_dot_df(
            mesh,
            rho_3d,
            bar_f_full_buf,
            a_s[step_idx],
            om_t[step_idx],
            al_t[step_idx],
            g_t[step_idx],
        )

    def _reverse_step(step_idx: int, state_i: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        nonlocal bar_u, bar_ud, bar_udd, bar_m_free, state_next
        u_i, ud_i, udd_i = state_i
        f_i = get_f_free(step_idx)

        if step_idx == n_t - 1:
            if alpha_energy is not None:
                _accumulate_k_pair(
                    bar_k_elem,
                    u_i,
                    u_i,
                    a_full_buf,
                    b_full_buf,
                    free_dofs,
                    edofs,
                    mesh.Ke_unit,
                    coeff=0.5 * float(alpha_energy[step_idx]),
                )
            bar_u = _dJ_du_dir(step_idx, u_i, f_i)
            bar_ud = np.zeros(n_free, dtype=np.float64)
            bar_udd = np.zeros(n_free, dtype=np.float64)
            state_next = (u_i.copy(), ud_i.copy(), udd_i.copy())
            return

        if state_next is None:
            raise RuntimeError("Reverse step invoked out of order.")

        u_np1, _, _ = state_next
        g_ud_prev = bar_ud.copy()
        g_udd_prev = 0.5 * dt * bar_ud
        g_udd_new = bar_udd + 0.5 * dt * bar_ud

        g_u_new = bar_u + a0 * g_udd_new
        g_u_prev = -a0 * g_udd_new
        g_ud_prev = g_ud_prev - a2 * g_udd_new
        g_udd_prev = g_udd_prev - g_udd_new

        g_rhs = lu_eff.solve(g_u_new, trans="T")

        # Parameter sensitivities from step i -> i + 1 (incorporating C = alpha * M + beta * K).
        v_m = a0 * u_i + a2 * ud_i + udd_i
        v_c = a1 * u_i + ud_i

        k_rhs_vec = beta_r * v_c - (1.0 + a1 * beta_r) * u_np1
        _accumulate_k_pair(
            bar_k_elem, g_rhs, k_rhs_vec, a_full_buf, b_full_buf, free_dofs, edofs, mesh.Ke_unit
        )

        m_rhs_vec = v_m + alpha_r * v_c - (a0 + a1 * alpha_r) * u_np1
        bar_m_free += g_rhs * m_rhs_vec

        bar_f_np1 = _dJ_df_dir(step_idx + 1, u_np1) + g_rhs
        _accumulate_inertia_sens(step_idx + 1, bar_f_np1)

        # Backpropagate state adjoints through M and C terms in rhs.
        m_g_rhs = m_f * g_rhs
        c_g_rhs = _matvec_C(g_rhs)
        g_u_prev = g_u_prev + a0 * m_g_rhs + a1 * c_g_rhs
        g_ud_prev = g_ud_prev + a2 * m_g_rhs + c_g_rhs
        g_udd_prev = g_udd_prev + m_g_rhs

        # Explicit strain-energy derivative and direct objective seed at step i.
        if alpha_energy is not None:
            _accumulate_k_pair(
                bar_k_elem,
                u_i,
                u_i,
                a_full_buf,
                b_full_buf,
                free_dofs,
                edofs,
                mesh.Ke_unit,
                coeff=0.5 * float(alpha_energy[step_idx]),
            )
        bar_u = _dJ_du_dir(step_idx, u_i, f_i) + g_u_prev
        bar_ud = g_ud_prev
        bar_udd = g_udd_prev

        state_next = (u_i.copy(), ud_i.copy(), udd_i.copy())

        # Initial acceleration constraint: M udd_0 = f_0 - C ud_0 - K u_0.
        if step_idx == 0:
            g_mres = bar_udd / m_f
            bar_f_0 = _dJ_df_dir(0, u_i) + g_mres
            _accumulate_inertia_sens(0, bar_f_0)
            bar_m_free -= g_mres * (udd_i + alpha_r * ud_i)
            _accumulate_k_pair(
                bar_k_elem,
                -g_mres,
                u_i + beta_r * ud_i,
                a_full_buf,
                b_full_buf,
                free_dofs,
                edofs,
                mesh.Ke_unit,
            )

    n_recomputations = 0
    if use_full_storage and u_hist is not None and ud_hist is not None and udd_hist is not None:
        for step_idx in range(n_t - 1, -1, -1):
            _reverse_step(step_idx, (u_hist[step_idx], ud_hist[step_idx], udd_hist[step_idx]))
    else:
        schedule = revolve_schedule(n_t, cfg.n_checkpoints)
        slots: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        cur_state = (state0[0].copy(), state0[1].copy(), state0[2].copy())
        cur_step = 0
        for op, arg1, arg2 in schedule:
            if op == "store":
                if cur_step != arg2:
                    raise RuntimeError(f"Revolve store mismatch: at step {cur_step}, expected {arg2}.")
                slots[arg1] = (cur_state[0].copy(), cur_state[1].copy(), cur_state[2].copy())
            elif op == "advance":
                if cur_step != arg1 or arg2 <= arg1:
                    raise RuntimeError(f"Revolve advance mismatch: at step {cur_step}, got ({arg1}, {arg2}).")
                for nxt in range(arg1 + 1, arg2 + 1):
                    cur_state = _step_forward(cur_state, nxt)
                    n_recomputations += 1
                cur_step = arg2
            elif op == "restore":
                saved = slots[arg1]
                cur_state = (saved[0].copy(), saved[1].copy(), saved[2].copy())
                cur_step = arg2
            elif op == "reverse":
                if cur_step != arg1:
                    raise RuntimeError(f"Revolve reverse mismatch: at step {cur_step}, expected {arg1}.")
                _reverse_step(arg1, cur_state)
            else:
                raise RuntimeError(f"Unknown Revolve action: {op!r}.")

    # Map reduced stiffness and lumped-mass adjoints to physical element densities.
    E_min = float(mesh.e_min_ratio * mesh.E0)
    dE_dr = penal * (rho_flat ** (penal - 1.0)) * (float(mesh.E0) - E_min)
    pc = float(cfg.pedersen_cutoff)
    drho_m = np.where(rho_flat >= pc, 1.0, 6.0 * ((rho_flat / pc) ** 5))
    dm_dr = float(mesh.rho_mat * mesh.elem_vol) * drho_m

    bar_m_full = np.zeros(mesh.n_dof, dtype=np.float64)
    bar_m_full[free_dofs] = bar_m_free
    bar_m_node = np.sum(bar_m_full.reshape(mesh.n_nodes, 3), axis=1)
    bar_m_elem = np.mean(bar_m_node[mesh.conn], axis=1)

    grad_flat = dE_dr * bar_k_elem + dm_dr * bar_m_elem + bar_inert_elem
    elapsed_s = float(time.perf_counter() - t_start)

    return DirectTransientAdjointResult(
        objective_value=float(objective_value),
        grad_rho_3d=grad_flat.reshape(mesh.nx, mesh.ny, mesh.nz).astype(np.float64),
        U_dyn_timeseries=U_n,
        U_dyn_max=float(np.max(U_n)),
        peak_disp_mm=float(peak_disp_mm),
        rayleigh_alpha_used=float(alpha_r),
        rayleigh_beta_used=float(beta_r),
        n_recomputations=int(n_recomputations),
        memory_saved_ratio=float(memory_saved_ratio),
        elapsed_s=elapsed_s,
    )
