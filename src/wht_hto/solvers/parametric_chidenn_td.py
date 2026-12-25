"""Data-Free 4D A Priori Parametric C-HiDeNN-TD solver (Track C, zero snapshots, 0 B 3D K).

Solves affine parametric 3D linear elasticity and complex frequency-response (FRF) problems
over ``(x, y, z, theta)`` using alternating 1D ALS sweeps:

    u_d(x, y, z, theta) = sum_{m=1}^{M} X_{m,d}(x) * Y_{m,d}(y) * Z_{m,d}(z) * Theta_{m,d}(theta)

All numerical kernels operate in FP64. A ``device`` parameter (``"cpu" | "cuda" | "auto"``)
is preserved across all public entry points for seamless dual-backend dispatch.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import solve as dense_solve

from wht_hto.backends.device_manager import resolve_compute_context
from wht_hto.config import ComputeConfig
from wht_hto.solvers.chidenn_1d_basis import eval_chidenn_1d_weights
from wht_hto.solvers.chidenn_td_solver import (
    CHiDeNNTDSolver3D,
    SeparatedOperator3D,
    SeparatedPenaltyBC,
    _add_penalty_X,
    _add_penalty_Y,
    _add_penalty_Z,
    _apply_1d_dirichlet_comp,
    _assemble_block_X,
    _assemble_block_Y,
    _assemble_block_Z,
    build_separated_bcs_from_fixed_dofs,
    decompose_load_vector_3d,
    elastic_bilinear_3x3,
)
from wht_hto.solvers.rom_inn_surrogate import _linear_1d_weights


@dataclass(frozen=True)
class AffineTerm4D:
    """Single affine stiffness operator term ``g_q(theta) * K_q`` for 4D Parametric C-HiDeNN-TD.

    When ``c11``, ``lam``, or ``mu`` are omitted, values are read from ``op_3d``.
    """

    op_3d: SeparatedOperator3D
    coeff_fn: Callable[[np.ndarray], np.ndarray]
    c11: float | None = None
    lam: float | None = None
    mu: float | None = None


@dataclass(frozen=True)
class AffineLoadTerm4D:
    """Single affine load term ``h_p(theta) * f_p`` for 4D Parametric C-HiDeNN-TD."""

    f_glob: np.ndarray
    coeff_fn: Callable[[np.ndarray], np.ndarray]


@dataclass
class ParametricSolution4D:
    """Separated 4D Data-Free solution ``u(x, y, z, theta)`` returned by Track C."""

    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    Theta_modes: np.ndarray
    theta_knots: np.ndarray
    interp_kind: Literal["chidenn_1d", "linear"]
    p_order: int
    s_patch: int
    a_dilation: float
    energy_history: list[float]
    n_modes: int
    offline_elapsed_s: float
    device: str

    def eval_theta_weights(self, theta_val: float) -> np.ndarray:
        """Evaluate 1D parameter-axis interpolation weights at ``theta_val``."""
        if self.interp_kind == "linear":
            return _linear_1d_weights(float(theta_val), self.theta_knots)
        return eval_chidenn_1d_weights(
            float(theta_val),
            self.theta_knots,
            p_order=self.p_order,
            s_patch=self.s_patch,
            a_dilation=self.a_dilation,
        )

    def eval_modal_amplitudes(self, theta_val: float) -> np.ndarray:
        """Evaluate amplitude matrix ``(M, 3)`` at ``theta_val`` in ``O(M * n_theta)``."""
        w = self.eval_theta_weights(theta_val)
        return np.einsum("mak,k->ma", self.Theta_modes, w)

    def reconstruct_u_3d(self, theta_val: float) -> np.ndarray:
        """Reconstruct 3D nodal displacement tensor ``(nnx, nny, nnz, 3)`` at ``theta_val``."""
        t_val = self.eval_modal_amplitudes(theta_val)
        return np.einsum("ma,mai,maj,mak->ijka", t_val, self.X_modes, self.Y_modes, self.Z_modes, optimize=True)

    def reconstruct_u_glob(self, theta_val: float) -> np.ndarray:
        """Reconstruct flat global displacement vector ``(3 * n_nodes,)`` at ``theta_val``."""
        return self.reconstruct_u_3d(theta_val).ravel()

    def project_load_modes(self, f_glob: np.ndarray) -> np.ndarray:
        """Pre-project a static load vector ``f_glob`` onto spatial modes returning ``(M, 3)``."""
        m_cnt, _, nnx = self.X_modes.shape
        nny = self.Y_modes.shape[2]
        nnz = self.Z_modes.shape[2]
        f_4d = np.asarray(f_glob, dtype=np.float64).reshape(nnx, nny, nnz, 3)
        proj = np.zeros((m_cnt, 3), dtype=np.float64)
        for m in range(m_cnt):
            for a in range(3):
                proj[m, a] = float(
                    np.einsum(
                        "ijk,i,j,k->",
                        f_4d[..., a],
                        self.X_modes[m, a],
                        self.Y_modes[m, a],
                        self.Z_modes[m, a],
                        optimize=True,
                    )
                )
        return proj

    def evaluate_compliance_fast(self, theta_val: float, f_proj_modes: np.ndarray) -> float:
        """Evaluate scalar compliance ``f^T u(theta_val)`` in ``O(M)`` without 3D reconstruction."""
        t_val = self.eval_modal_amplitudes(theta_val)
        return float(np.sum(t_val * np.asarray(f_proj_modes, dtype=np.float64)))


@dataclass
class ParametricFRFSolution4D:
    """Data-Free 4D separated complex FRF solution ``u(x, y, z, omega)`` (0 B 3D K/M)."""

    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    K_red: np.ndarray
    M_red: np.ndarray
    f_red: np.ndarray
    alpha_m: float
    beta_k: float
    omega_knots: np.ndarray
    Q_knots: np.ndarray
    offline_elapsed_s: float
    device: str

    def solve_modal_coords_exact(self, omega: float) -> np.ndarray:
        """Solve compact ``3M x 3M`` complex dynamic stiffness system directly at ``omega``."""
        om = float(omega)
        d_mat = (1.0 + 1j * self.beta_k * om) * self.K_red + (-(om**2) + 1j * self.alpha_m * om) * self.M_red
        return np.asarray(dense_solve(d_mat, self.f_red), dtype=np.complex128)

    def predict_modal_coords(
        self,
        omega: float,
        *,
        interp_kind: Literal["exact_galerkin", "chidenn_1d", "lagrange"] = "exact_galerkin",
        p_order: int = 2,
        s_patch: int = 1,
        a_dilation: float = 2.5,
    ) -> np.ndarray:
        """Evaluate complex modal coordinates via reduced Galerkin or 1D frequency interpolation."""
        if interp_kind == "exact_galerkin":
            return self.solve_modal_coords_exact(omega)
        if interp_kind == "lagrange":
            k_arr = self.omega_knots
            n = int(k_arr.size)
            w = np.ones(n, dtype=np.float64)
            for i in range(n):
                xi = float(k_arr[i])
                for j in range(n):
                    if i != j:
                        w[i] *= (float(omega) - float(k_arr[j])) / (xi - float(k_arr[j]))
        else:
            w = eval_chidenn_1d_weights(
                float(omega),
                self.omega_knots,
                p_order=p_order,
                s_patch=s_patch,
                a_dilation=a_dilation,
            )
        return np.asarray(w @ self.Q_knots, dtype=np.complex128)

    def reconstruct_u_3d(
        self,
        omega: float,
        *,
        interp_kind: Literal["exact_galerkin", "chidenn_1d", "lagrange"] = "exact_galerkin",
    ) -> np.ndarray:
        """Reconstruct complex nodal displacement field ``(nnx, nny, nnz, 3)`` at ``omega``."""
        q = self.predict_modal_coords(omega, interp_kind=interp_kind).reshape(self.X_modes.shape[0], 3)
        return np.einsum("ma,mai,maj,mak->ijka", q, self.X_modes, self.Y_modes, self.Z_modes, optimize=True)

    def reconstruct_u_glob(
        self,
        omega: float,
        *,
        interp_kind: Literal["exact_galerkin", "chidenn_1d", "lagrange"] = "exact_galerkin",
    ) -> np.ndarray:
        """Reconstruct complex global displacement vector ``(3 * n_nodes,)`` at ``omega``."""
        return self.reconstruct_u_3d(omega, interp_kind=interp_kind).ravel()


def _gauss5_1d() -> tuple[np.ndarray, np.ndarray]:
    """5-point Gauss-Legendre rule on ``[-1, 1]`` for accurate parameter-axis integration."""
    pts = np.array(
        [
            -math.sqrt(5.0 + 2.0 * math.sqrt(10.0 / 7.0)) / 3.0,
            -math.sqrt(5.0 - 2.0 * math.sqrt(10.0 / 7.0)) / 3.0,
            0.0,
            math.sqrt(5.0 - 2.0 * math.sqrt(10.0 / 7.0)) / 3.0,
            math.sqrt(5.0 + 2.0 * math.sqrt(10.0 / 7.0)) / 3.0,
        ],
        dtype=np.float64,
    )
    w_outer = (322.0 - 13.0 * math.sqrt(70.0)) / 900.0
    w_inner = (322.0 + 13.0 * math.sqrt(70.0)) / 900.0
    wts = np.array([w_outer, w_inner, 128.0 / 225.0, w_inner, w_outer], dtype=np.float64)
    return pts, wts


def _assemble_param_matrices(
    knots: np.ndarray,
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    *,
    use_chidenn_theta: bool = True,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble weighted parameter mass matrix ``M_theta`` and load vector ``b_theta`` in FP64."""
    k_arr = np.asarray(knots, dtype=np.float64).ravel()
    n = int(k_arr.size)
    if n < 1:
        raise ValueError("theta_knots must contain at least one knot.")
    if n == 1:
        g0 = float(np.asarray(coeff_fn(k_arr), dtype=np.float64).ravel()[0])
        return np.array([[g0]], dtype=np.float64), np.array([g0], dtype=np.float64)

    gpts, gwts = _gauss5_1d()
    m_mat = np.zeros((n, n), dtype=np.float64)
    b_vec = np.zeros(n, dtype=np.float64)
    for e in range(n - 1):
        a = float(k_arr[e])
        b = float(k_arr[e + 1])
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        t_pts = mid + half * gpts
        g_vals = np.asarray(coeff_fn(t_pts), dtype=np.float64).ravel()
        if g_vals.size == 1:
            g_vals = np.full(t_pts.size, float(g_vals[0]), dtype=np.float64)
        for t_q, w_q, g_q in zip(t_pts, gwts, g_vals):
            if use_chidenn_theta:
                psi = eval_chidenn_1d_weights(
                    float(t_q),
                    k_arr,
                    p_order=p_order,
                    s_patch=s_patch,
                    a_dilation=a_dilation,
                )
            else:
                psi = _linear_1d_weights(float(t_q), k_arr)
            jw = half * float(w_q) * float(g_q)
            m_mat += jw * np.outer(psi, psi)
            b_vec += jw * psi
    m_mat = 0.5 * (m_mat + m_mat.T)
    return m_mat, b_vec


def _solve_reg(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    diag_mean = max(float(np.mean(np.abs(np.diag(A)))), 1e-12)
    return np.linalg.solve(A + (1e-13 * diag_mean) * np.eye(A.shape[0], dtype=np.float64), b)


def _assemble_weighted_block_X(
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
    w3x3: np.ndarray,
) -> np.ndarray:
    """Assemble ``(3*nnx, 3*nnx)`` X-sweep stiffness block scaled by ``w3x3[a, b]``."""
    nnx = Mx_s.shape[1]
    blk = _assemble_block_X(c11, lam, mu, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, Y1, Z1, Y2, Z2)
    for a in range(3):
        sa = slice(a * nnx, (a + 1) * nnx)
        for b in range(3):
            sb = slice(b * nnx, (b + 1) * nnx)
            blk[sa, sb] *= float(w3x3[a, b])
    return blk


def _assemble_weighted_block_Y(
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
    w3x3: np.ndarray,
) -> np.ndarray:
    """Assemble ``(3*nny, 3*nny)`` Y-sweep stiffness block scaled by ``w3x3[a, b]``."""
    nny = My_s.shape[1]
    blk = _assemble_block_Y(c11, lam, mu, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X1, Z1, X2, Z2)
    for a in range(3):
        sa = slice(a * nny, (a + 1) * nny)
        for b in range(3):
            sb = slice(b * nny, (b + 1) * nny)
            blk[sa, sb] *= float(w3x3[a, b])
    return blk


def _assemble_weighted_block_Z(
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
    w3x3: np.ndarray,
) -> np.ndarray:
    """Assemble ``(3*nnz, 3*nnz)`` Z-sweep stiffness block scaled by ``w3x3[a, b]``."""
    nnz = Mz_s.shape[1]
    blk = _assemble_block_Z(c11, lam, mu, Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s, X1, Y1, X2, Y2)
    for a in range(3):
        sa = slice(a * nnz, (a + 1) * nnz)
        for b in range(3):
            sb = slice(b * nnz, (b + 1) * nnz)
            blk[sa, sb] *= float(w3x3[a, b])
    return blk


def solve_parametric_chidenn_td_4d(
    terms: Sequence[AffineTerm4D],
    load_terms: Sequence[AffineLoadTerm4D],
    theta_knots: np.ndarray,
    *,
    max_modes: int = 16,
    n_als: int = 5,
    pgd_tol: float = 1e-5,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    fixed_dofs: np.ndarray | None = None,
    penalty_scale: float = 1e3,
    use_chidenn_theta: bool = True,
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
    device: Literal["cpu", "cuda", "auto"] = "auto",
    load_svd_tol: float = 1e-12,
    seed: int = 7,
) -> ParametricSolution4D:
    """Solve affine 4D parametric elasticity ``K(theta) u(theta) = f(theta)`` with zero snapshots.

    Uses alternating 1D ALS sweeps ``X -> Y -> Z -> Theta`` and incremental ``3M x 3M`` global
    Galerkin projection over the full 4D weak form. Zero 3D global stiffness matrices are assembled.
    """
    t0 = time.perf_counter()
    if not terms:
        raise ValueError("terms must contain at least one AffineTerm4D.")
    if not load_terms:
        raise ValueError("load_terms must contain at least one AffineLoadTerm4D.")
    eff_dev = resolve_compute_context(ComputeConfig(device=device)).active_device

    knots = np.asarray(theta_knots, dtype=np.float64).ravel()
    n_th = int(knots.size)
    if n_th > 1 and np.any(np.diff(knots) <= 0.0):
        raise ValueError("theta_knots must be strictly increasing.")

    # Pre-stack 1D spatial operator terms and parameter-axis weighted mass matrices
    term_data: list[dict[str, object]] = []
    max_scale = 0.0
    for term in terms:
        op = term.op_3d
        c11 = float(op.c11 if term.c11 is None else term.c11)
        lam = float(op.lam if term.lam is None else term.lam)
        mu = float(op.mu if term.mu is None else term.mu)
        m_th, _ = _assemble_param_matrices(
            knots,
            term.coeff_fn,
            use_chidenn_theta=use_chidenn_theta,
            p_order=p_order,
            s_patch=s_patch,
            a_dilation=a_dilation,
        )
        g_vals = np.asarray(term.coeff_fn(knots), dtype=np.float64).ravel()
        sx_d = max(float(np.max(np.abs(np.diagonal(op.Sx, axis1=1, axis2=2)))), 1.0)
        my_d = max(float(np.max(np.abs(np.diagonal(op.My, axis1=1, axis2=2)))), 1.0)
        mz_d = max(float(np.max(np.abs(np.diagonal(op.Mz, axis1=1, axis2=2)))), 1.0)
        mx_d = max(float(np.max(np.abs(np.diagonal(op.Mx, axis1=1, axis2=2)))), 1.0)
        sy_d = max(float(np.max(np.abs(np.diagonal(op.Sy, axis1=1, axis2=2)))), 1.0)
        sz_d = max(float(np.max(np.abs(np.diagonal(op.Sz, axis1=1, axis2=2)))), 1.0)
        op_diag_scale = max(sx_d * my_d * mz_d, mx_d * sy_d * mz_d, mx_d * my_d * sz_d, 1.0)
        max_scale = max(max_scale, float(np.max(np.abs(g_vals))) * max(abs(c11), abs(mu), 1.0) * op_diag_scale)
        term_data.append(
            {
                "c11": c11,
                "lam": lam,
                "mu": mu,
                "Mx": np.stack(op.Mx, axis=0),
                "Dx": np.stack(op.Dx, axis=0),
                "Sx": np.stack(op.Sx, axis=0),
                "My": np.stack(op.My, axis=0),
                "Dy": np.stack(op.Dy, axis=0),
                "Sy": np.stack(op.Sy, axis=0),
                "Mz": np.stack(op.Mz, axis=0),
                "Dz": np.stack(op.Dz, axis=0),
                "Sz": np.stack(op.Sz, axis=0),
                "M_th": m_th,
            }
        )

    nnx = int(term_data[0]["Mx"].shape[1])  # type: ignore[attr-defined]
    nny = int(term_data[0]["My"].shape[1])  # type: ignore[attr-defined]
    nnz = int(term_data[0]["Mz"].shape[1])  # type: ignore[attr-defined]

    # Pre-decompose affine load terms via SVD + parameter-axis RHS vectors
    load_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for lt in load_terms:
        f_arr = np.asarray(lt.f_glob, dtype=np.float64).ravel()
        if float(np.linalg.norm(f_arr)) <= 1e-30:
            continue
        fx_l, fy_l, fz_l = decompose_load_vector_3d(f_arr, nnx, nny, nnz, tol=load_svd_tol)
        _, b_th = _assemble_param_matrices(
            knots,
            lt.coeff_fn,
            use_chidenn_theta=use_chidenn_theta,
            p_order=p_order,
            s_patch=s_patch,
            a_dilation=a_dilation,
        )
        load_data.append((fx_l, fy_l, fz_l, b_th))

    if not load_data:
        return ParametricSolution4D(
            X_modes=np.zeros((1, 3, nnx), dtype=np.float64),
            Y_modes=np.zeros((1, 3, nny), dtype=np.float64),
            Z_modes=np.zeros((1, 3, nnz), dtype=np.float64),
            Theta_modes=np.zeros((1, 3, n_th), dtype=np.float64),
            theta_knots=knots,
            interp_kind="chidenn_1d" if use_chidenn_theta else "linear",
            p_order=int(p_order),
            s_patch=int(s_patch),
            a_dilation=float(a_dilation),
            energy_history=[0.0],
            n_modes=0,
            offline_elapsed_s=float(time.perf_counter() - t0),
            device=eff_dev,
        )

    # Penalty BC integration across parameter axis using unit weight matrix
    penalties: list[SeparatedPenaltyBC] = []
    m_th_unit, _ = _assemble_param_matrices(
        knots,
        lambda t: np.ones_like(t, dtype=np.float64),
        use_chidenn_theta=use_chidenn_theta,
        p_order=p_order,
        s_patch=s_patch,
        a_dilation=a_dilation,
    )
    if fixed_dofs is not None:
        gamma = float(penalty_scale) * max(max_scale, 1.0)
        fx_c, fy_c, fz_c, penalties = build_separated_bcs_from_fixed_dofs(fixed_dofs, nnx, nny, nnz, gamma=gamma)
    else:
        fx_c = (fixed_x_nodes, fixed_x_nodes, fixed_x_nodes)
        fy_c = (fixed_y_nodes, fixed_y_nodes, fixed_y_nodes)
        fz_c = (fixed_z_nodes, fixed_z_nodes, fixed_z_nodes)

    def _unit_rows_comp(
        mat: np.ndarray,
        fix_comp: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None,
    ) -> np.ndarray:
        out = mat.copy()
        for a in range(3):
            if fix_comp is not None:
                for ni in fix_comp[a]:
                    out[a, int(ni)] = 0.0
            nrm = float(np.linalg.norm(out[a]))
            if nrm > 1e-15:
                out[a] /= nrm
            else:
                out[a, :] = 1.0
                if fix_comp is not None:
                    for ni in fix_comp[a]:
                        out[a, int(ni)] = 0.0
                nrm2 = float(np.linalg.norm(out[a]))
                if nrm2 > 1e-15:
                    out[a] /= nrm2
        return out

    def _theta_weight_3x3(t1: np.ndarray, t2: np.ndarray, m_th: np.ndarray) -> np.ndarray:
        return np.asarray((t1 @ m_th) @ t2.T, dtype=np.float64)

    def _bilinear_4d_3x3(
        X1: np.ndarray,
        Y1: np.ndarray,
        Z1: np.ndarray,
        T1: np.ndarray,
        X2: np.ndarray,
        Y2: np.ndarray,
        Z2: np.ndarray,
        T2: np.ndarray,
    ) -> np.ndarray:
        blk = np.zeros((3, 3), dtype=np.float64)
        for td in term_data:
            bq = elastic_bilinear_3x3(
                td["c11"],  # type: ignore[arg-type]
                td["lam"],  # type: ignore[arg-type]
                td["mu"],  # type: ignore[arg-type]
                td["Mx"],  # type: ignore[arg-type]
                td["Dx"],  # type: ignore[arg-type]
                td["Sx"],  # type: ignore[arg-type]
                td["My"],  # type: ignore[arg-type]
                td["Dy"],  # type: ignore[arg-type]
                td["Sy"],  # type: ignore[arg-type]
                td["Mz"],  # type: ignore[arg-type]
                td["Dz"],  # type: ignore[arg-type]
                td["Sz"],  # type: ignore[arg-type]
                X1,
                Y1,
                Z1,
                X2,
                Y2,
                Z2,
            )
            wt = _theta_weight_3x3(T1, T2, td["M_th"])  # type: ignore[arg-type]
            blk += bq * wt
        if penalties:
            wt_p = _theta_weight_3x3(T1, T2, m_th_unit)
            for p in penalties:
                c = p.comp
                blk[c, c] += (
                    p.gamma
                    * float((X1[c] * p.wx) @ X2[c])
                    * float((Y1[c] * p.wy) @ Y2[c])
                    * float((Z1[c] * p.wz) @ Z2[c])
                    * float(wt_p[c, c])
                )
        return blk

    def _mode_rhs_4d(Xm: np.ndarray, Ym: np.ndarray, Zm: np.ndarray, Tm: np.ndarray) -> np.ndarray:
        rv = np.zeros(3, dtype=np.float64)
        for fx_l, fy_l, fz_l, b_th in load_data:
            r_f = fx_l.shape[0]
            tb = Tm @ b_th
            for a in range(3):
                val = 0.0
                for q in range(r_f):
                    val += float(Xm[a] @ fx_l[q, a]) * float(Ym[a] @ fy_l[q, a]) * float(Zm[a] @ fz_l[q, a])
                rv[a] += val * float(tb[a])
        return rv

    def _assemble_axis_operator(axis: str, A1: np.ndarray, B1: np.ndarray, T1: np.ndarray, A2: np.ndarray, B2: np.ndarray, T2: np.ndarray) -> np.ndarray:
        n_ax = {"x": nnx, "y": nny, "z": nnz}[axis]
        mat = np.zeros((3 * n_ax, 3 * n_ax), dtype=np.float64)
        for td in term_data:
            wt = _theta_weight_3x3(T1, T2, td["M_th"])  # type: ignore[arg-type]
            if axis == "x":
                mat += _assemble_weighted_block_X(
                    td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                    td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                    td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                    td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                    A1, B1, A2, B2, wt,
                )
            elif axis == "y":
                mat += _assemble_weighted_block_Y(
                    td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                    td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                    td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                    td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                    A1, B1, A2, B2, wt,
                )
            else:
                mat += _assemble_weighted_block_Z(
                    td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                    td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                    td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                    td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                    A1, B1, A2, B2, wt,
                )
        if penalties:
            wt_p = _theta_weight_3x3(T1, T2, m_th_unit)
            scaled_pens = [
                SeparatedPenaltyBC(comp=p.comp, gamma=p.gamma * float(wt_p[p.comp, p.comp]), wx=p.wx, wy=p.wy, wz=p.wz)
                for p in penalties
            ]
            if axis == "x":
                _add_penalty_X(mat, nnx, scaled_pens, A1, B1, A2, B2)
            elif axis == "y":
                _add_penalty_Y(mat, nny, scaled_pens, A1, B1, A2, B2)
            else:
                _add_penalty_Z(mat, nnz, scaled_pens, A1, B1, A2, B2)
        return mat

    rng = np.random.default_rng(seed)
    Xs: list[np.ndarray] = []
    Ys: list[np.ndarray] = []
    Zs: list[np.ndarray] = []
    Ts: list[np.ndarray] = []
    Ts_w: list[np.ndarray] = []

    g_cache = np.zeros((3 * max_modes, 3 * max_modes), dtype=np.float64)
    rhs_blocks = np.zeros((max_modes, 3), dtype=np.float64)
    energy_history: list[float] = []
    prev_e = 0.0
    consec_conv = 0
    s_th = np.linspace(-1.0, 1.0, n_th, dtype=np.float64)
    ys_n = np.linspace(-1.0, 1.0, nny, dtype=np.float64)
    zs_n = np.linspace(-1.0, 1.0, nnz, dtype=np.float64)

    for m in range(max(1, int(max_modes))):
        if m == 0:
            Y = np.vstack([np.ones(nny), ys_n, np.ones(nny)])
            Z = np.vstack([zs_n, np.ones(nnz), np.ones(nnz)])
            T = np.ones((3, n_th), dtype=np.float64)
        elif m == 1:
            Y = np.vstack([ys_n, np.cos(0.5 * np.pi * ys_n), np.ones(nny)])
            Z = np.vstack([np.ones(nnz), zs_n, np.cos(0.5 * np.pi * zs_n)])
            T = np.vstack([s_th, s_th, s_th])
        elif m == 2:
            Y = np.vstack([np.cos(0.5 * np.pi * ys_n), ys_n, np.sin(np.pi * ys_n)])
            Z = np.vstack([np.sin(np.pi * zs_n), np.ones(nnz), zs_n])
            T = np.vstack([s_th**2 - 1.0 / 3.0, s_th**2 - 1.0 / 3.0, s_th**2 - 1.0 / 3.0])
        else:
            Y = rng.standard_normal((3, nny))
            Z = rng.standard_normal((3, nnz))
            T = rng.standard_normal((3, n_th))
        Y = _unit_rows_comp(Y, fy_c)
        Z = _unit_rows_comp(Z, fz_c)
        T = _unit_rows_comp(T, None)
        X = np.zeros((3, nnx), dtype=np.float64)

        for _ in range(max(1, int(n_als))):
            # X-sweep
            ax = _assemble_axis_operator("x", Y, Z, T, Y, Z, T)
            bx = np.zeros(3 * nnx, dtype=np.float64)
            for fx_l, fy_l, fz_l, b_th in load_data:
                tb = T @ b_th
                for q in range(fx_l.shape[0]):
                    for a in range(3):
                        bx[a * nnx : (a + 1) * nnx] += (
                            float(Y[a] @ fy_l[q, a]) * float(Z[a] @ fz_l[q, a]) * float(tb[a]) * fx_l[q, a]
                        )
            for k in range(len(Xs)):
                bk = _assemble_axis_operator("x", Y, Z, T, Ys[k], Zs[k], Ts_w[k])
                bx -= bk @ Xs[k].ravel()
            _apply_1d_dirichlet_comp(ax, bx, nnx, fx_c)
            X = _unit_rows_comp(_solve_reg(ax, bx).reshape(3, nnx), fx_c)

            # Y-sweep
            ay = _assemble_axis_operator("y", X, Z, T, X, Z, T)
            by = np.zeros(3 * nny, dtype=np.float64)
            for fx_l, fy_l, fz_l, b_th in load_data:
                tb = T @ b_th
                for q in range(fx_l.shape[0]):
                    for a in range(3):
                        by[a * nny : (a + 1) * nny] += (
                            float(X[a] @ fx_l[q, a]) * float(Z[a] @ fz_l[q, a]) * float(tb[a]) * fy_l[q, a]
                        )
            for k in range(len(Xs)):
                bk = _assemble_axis_operator("y", X, Z, T, Xs[k], Zs[k], Ts_w[k])
                by -= bk @ Ys[k].ravel()
            _apply_1d_dirichlet_comp(ay, by, nny, fy_c)
            Y = _unit_rows_comp(_solve_reg(ay, by).reshape(3, nny), fy_c)

            # Z-sweep
            az = _assemble_axis_operator("z", X, Y, T, X, Y, T)
            bz = np.zeros(3 * nnz, dtype=np.float64)
            for fx_l, fy_l, fz_l, b_th in load_data:
                tb = T @ b_th
                for q in range(fx_l.shape[0]):
                    for a in range(3):
                        bz[a * nnz : (a + 1) * nnz] += (
                            float(X[a] @ fx_l[q, a]) * float(Y[a] @ fy_l[q, a]) * float(tb[a]) * fz_l[q, a]
                        )
            for k in range(len(Xs)):
                bk = _assemble_axis_operator("z", X, Y, T, Xs[k], Ys[k], Ts_w[k])
                bz -= bk @ Zs[k].ravel()
            _apply_1d_dirichlet_comp(az, bz, nnz, fz_c)
            Z = _unit_rows_comp(_solve_reg(az, bz).reshape(3, nnz), fz_c)

            # Theta-sweep (3 * n_th x 3 * n_th)
            at = np.zeros((3 * n_th, 3 * n_th), dtype=np.float64)
            for td in term_data:
                bq = elastic_bilinear_3x3(
                    td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                    td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                    td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                    td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                    X, Y, Z, X, Y, Z,
                )
                at += np.kron(bq, td["M_th"])  # type: ignore[arg-type]
            if penalties:
                bp = np.zeros((3, 3), dtype=np.float64)
                for p in penalties:
                    c = p.comp
                    bp[c, c] += (
                        p.gamma
                        * float((X[c] * p.wx) @ X[c])
                        * float((Y[c] * p.wy) @ Y[c])
                        * float((Z[c] * p.wz) @ Z[c])
                    )
                at += np.kron(bp, m_th_unit)

            bt = np.zeros(3 * n_th, dtype=np.float64)
            for fx_l, fy_l, fz_l, b_th in load_data:
                for q in range(fx_l.shape[0]):
                    for a in range(3):
                        sw = float(X[a] @ fx_l[q, a]) * float(Y[a] @ fy_l[q, a]) * float(Z[a] @ fz_l[q, a])
                        bt[a * n_th : (a + 1) * n_th] += sw * b_th
            for k in range(len(Xs)):
                for td in term_data:
                    bq_k = elastic_bilinear_3x3(
                        td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                        td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                        td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                        td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                        X, Y, Z, Xs[k], Ys[k], Zs[k],
                    )
                    mt_k = td["M_th"] @ Ts_w[k].T  # (n_th, 3) # type: ignore[operator]
                    bt -= (mt_k @ bq_k.T).T.ravel()
                if penalties:
                    bp_k = np.zeros((3, 3), dtype=np.float64)
                    for p in penalties:
                        c = p.comp
                        bp_k[c, c] += (
                            p.gamma
                            * float((X[c] * p.wx) @ Xs[k][c])
                            * float((Y[c] * p.wy) @ Ys[k][c])
                            * float((Z[c] * p.wz) @ Zs[k][c])
                        )
                    mt_pk = m_th_unit @ Ts_w[k].T
                    bt -= (mt_pk @ bp_k.T).T.ravel()
            T = _unit_rows_comp(_solve_reg(at, bt).reshape(3, n_th), None)

        Xs.append(X)
        Ys.append(Y)
        Zs.append(Z)
        Ts.append(T)
        m_cur = len(Xs)
        i_last = m_cur - 1

        rhs_blocks[i_last] = _mode_rhs_4d(X, Y, Z, T)
        si = slice(3 * i_last, 3 * i_last + 3)
        for j in range(m_cur):
            sj = slice(3 * j, 3 * j + 3)
            blk = _bilinear_4d_3x3(Xs[i_last], Ys[i_last], Zs[i_last], Ts[i_last], Xs[j], Ys[j], Zs[j], Ts[j])
            g_cache[si, sj] = blk
            g_cache[sj, si] = blk.T

        dim = 3 * m_cur
        g_sym = 0.5 * (g_cache[:dim, :dim] + g_cache[:dim, :dim].T)
        r_sub = rhs_blocks[:m_cur].ravel()
        d_sc = np.sqrt(np.maximum(np.diag(g_sym), 1e-30))
        g_n = g_sym / np.outer(d_sc, d_sc)
        g_n[np.diag_indices(dim)] += 1e-11
        alpha_n, *_ = np.linalg.lstsq(g_n, r_sub / d_sc, rcond=1e-10)
        alpha_mat = (alpha_n / d_sc).reshape(m_cur, 3)
        e_4d = float(2.0 * (alpha_mat.ravel() @ r_sub) - alpha_mat.ravel() @ (g_sym @ alpha_mat.ravel()))
        Ts_w = [Ts[i] * alpha_mat[i, :, None] for i in range(m_cur)]

        energy_history.append(e_4d)
        rel_inc = abs(e_4d - prev_e) / max(abs(e_4d), 1e-18)
        if m >= 3 and rel_inc < pgd_tol:
            consec_conv += 1
            if consec_conv >= 2:
                break
        else:
            consec_conv = 0
        prev_e = e_4d

    # Exact Data-Free reduced affine Galerkin re-projection over theta_knots (eliminates greedy m=0 tilt;
    # zero snapshots, 0 B 3D K — solves only compact 3M x 3M matrices per knot).
    m_tot = len(Xs)
    dim_r = 3 * m_tot
    k_red_terms: list[np.ndarray] = []
    for td in term_data:
        kq = np.zeros((dim_r, dim_r), dtype=np.float64)
        for i in range(m_tot):
            si = slice(3 * i, 3 * i + 3)
            for j in range(i, m_tot):
                sj = slice(3 * j, 3 * j + 3)
                blk = elastic_bilinear_3x3(
                    td["c11"], td["lam"], td["mu"],  # type: ignore[arg-type]
                    td["Mx"], td["Dx"], td["Sx"],  # type: ignore[arg-type]
                    td["My"], td["Dy"], td["Sy"],  # type: ignore[arg-type]
                    td["Mz"], td["Dz"], td["Sz"],  # type: ignore[arg-type]
                    Xs[i], Ys[i], Zs[i],
                    Xs[j], Ys[j], Zs[j],
                )
                kq[si, sj] = blk
                kq[sj, si] = blk.T
        k_red_terms.append(0.5 * (kq + kq.T))

    k_red_pen = np.zeros((dim_r, dim_r), dtype=np.float64)
    if penalties:
        for i in range(m_tot):
            si = slice(3 * i, 3 * i + 3)
            for j in range(i, m_tot):
                sj = slice(3 * j, 3 * j + 3)
                bp = np.zeros((3, 3), dtype=np.float64)
                for p in penalties:
                    c = p.comp
                    bp[c, c] += (
                        p.gamma
                        * float((Xs[i][c] * p.wx) @ Xs[j][c])
                        * float((Ys[i][c] * p.wy) @ Ys[j][c])
                        * float((Zs[i][c] * p.wz) @ Zs[j][c])
                    )
                k_red_pen[si, sj] = bp
                k_red_pen[sj, si] = bp.T
        k_red_pen = 0.5 * (k_red_pen + k_red_pen.T)

    f_red_terms: list[np.ndarray] = []
    for fx_l, fy_l, fz_l, _ in load_data:
        fp = np.zeros(dim_r, dtype=np.float64)
        for i in range(m_tot):
            for a in range(3):
                val = 0.0
                for q in range(fx_l.shape[0]):
                    val += float(Xs[i][a] @ fx_l[q, a]) * float(Ys[i][a] @ fy_l[q, a]) * float(Zs[i][a] @ fz_l[q, a])
                fp[3 * i + a] = val
        f_red_terms.append(fp)

    active_load_terms = [lt for lt in load_terms if float(np.linalg.norm(np.asarray(lt.f_glob, dtype=np.float64))) > 1e-30]
    t_proj = np.zeros((m_tot, 3, n_th), dtype=np.float64)
    for idx_k, th_k in enumerate(knots):
        th_arr = np.array([float(th_k)], dtype=np.float64)
        k_loc = k_red_pen.copy()
        for td, kq, term_obj in zip(term_data, k_red_terms, terms):
            _ = td
            gv = float(np.asarray(term_obj.coeff_fn(th_arr), dtype=np.float64).ravel()[0])
            k_loc += gv * kq
        f_loc = np.zeros(dim_r, dtype=np.float64)
        for fp, lt_obj in zip(f_red_terms, active_load_terms):
            hv = float(np.asarray(lt_obj.coeff_fn(th_arr), dtype=np.float64).ravel()[0])
            f_loc += hv * fp
        k_sym = 0.5 * (k_loc + k_loc.T)
        d_sc = np.sqrt(np.maximum(np.diag(k_sym), 1e-30))
        k_n = k_sym / np.outer(d_sc, d_sc)
        k_n[np.diag_indices(dim_r)] += 1e-11
        q_n, *_ = np.linalg.lstsq(k_n, f_loc / d_sc, rcond=1e-10)
        q_vec = (q_n / d_sc).reshape(m_tot, 3)
        t_proj[:, :, idx_k] = q_vec

    return ParametricSolution4D(
        X_modes=np.stack(Xs, axis=0),
        Y_modes=np.stack(Ys, axis=0),
        Z_modes=np.stack(Zs, axis=0),
        Theta_modes=t_proj,
        theta_knots=knots,
        interp_kind="chidenn_1d" if use_chidenn_theta else "linear",
        p_order=int(p_order),
        s_patch=int(s_patch),
        a_dilation=float(a_dilation),
        energy_history=energy_history,
        n_modes=m_tot,
        offline_elapsed_s=float(time.perf_counter() - t0),
        device=eff_dev,
    )



def solve_parametric_frf_4d(
    solver_td: CHiDeNNTDSolver3D,
    E_3d: np.ndarray,
    rho_m_3d: np.ndarray,
    f_glob: np.ndarray,
    omega_knots: np.ndarray,
    *,
    n_basis_modes: int = 12,
    n_als: int = 4,
    alpha_m: float = 0.0,
    beta_k: float = 0.0,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_dofs: np.ndarray | None = None,
    cp_rank: int = 12,
    cp_max_rank: int = 24,
    cp_adaptive_tol: float = 0.05,
    penalty_scale: float = 1e3,
    device: Literal["cpu", "cuda", "auto"] = "auto",
    seed: int = 7,
) -> ParametricFRFSolution4D:
    """Build Data-Free 4D separated complex FRF operator over ``omega_knots`` (0 B 3D K/M).

    Extracts 1D-separated spatial eigenmodes plus a static residual enrichment mode, projects
    ``K``, ``M``, and ``f`` into a compact ``3M x 3M`` reduced system, and solves the exact
    complex dynamic stiffness system across ``omega_knots``.
    """
    t0 = time.perf_counter()
    eff_dev = resolve_compute_context(ComputeConfig(device=device)).active_device
    knots = np.asarray(omega_knots, dtype=np.float64).ravel()
    if knots.size < 1 or (knots.size > 1 and np.any(np.diff(knots) <= 0.0)):
        raise ValueError("omega_knots must be strictly increasing.")

    from wht_hto.dynamics.modal_1d_td import solve_3d_separated_td_eigenmodes
    from wht_hto.dynamics.spacetime_pgd_solver import (
        build_separated_mass_operator,
        mass_bilinear_3x3,
    )

    e_arr = np.asarray(E_3d, dtype=np.float64).reshape(solver_td.nx, solver_td.ny, solver_td.nz)
    modal_res = solve_3d_separated_td_eigenmodes(
        solver_td,
        e_arr,
        rho_m_3d,
        n_modes=min(6, max(1, int(n_basis_modes))),
        n_basis_modes=int(n_basis_modes),
        n_als=int(n_als),
        fixed_x_nodes=fixed_x_nodes,
        fixed_dofs=fixed_dofs,
        cp_rank=cp_rank,
        cp_max_rank=cp_max_rank,
        cp_adaptive_tol=cp_adaptive_tol,
        penalty_scale=penalty_scale,
        seed=seed,
    )
    op_k = solver_td.build_separated_operator(
        e_arr, rank_rho=cp_rank, max_rank=cp_max_rank, adaptive_tol=cp_adaptive_tol
    )
    op_m = build_separated_mass_operator(
        solver_td, rho_m_3d, rank_rho=cp_rank, max_rank=cp_max_rank, adaptive_tol=cp_adaptive_tol
    )

    xs_list = [modal_res.X_modes[m] for m in range(modal_res.n_basis_modes)]
    ys_list = [modal_res.Y_modes[m] for m in range(modal_res.n_basis_modes)]
    zs_list = [modal_res.Z_modes[m] for m in range(modal_res.n_basis_modes)]

    # Enrich with static separated PGD modes for accurate low-frequency static compliance
    st_sol = solver_td.solve_pure_pgd_als(
        op_k,
        f_glob,
        max_modes=4,
        n_als=n_als,
        fixed_x_nodes=fixed_x_nodes,
        fixed_dofs=fixed_dofs,
        penalty_scale=penalty_scale,
        inn_enhanced=True,
        adaptive_mode_cap=False,
        seed=seed + 13,
    )
    for m in range(st_sol.n_modes):
        xm = st_sol.X_modes[m].copy()
        for a in range(3):
            nrm = float(np.linalg.norm(xm[a]))
            if nrm > 1e-15:
                xm[a] /= nrm
        xs_list.append(xm)
        ys_list.append(st_sol.Y_modes[m].copy())
        zs_list.append(st_sol.Z_modes[m].copy())

    m_tot = len(xs_list)
    Mx_k, Dx_k, Sx_k = np.stack(op_k.Mx), np.stack(op_k.Dx), np.stack(op_k.Sx)
    My_k, Dy_k, Sy_k = np.stack(op_k.My), np.stack(op_k.Dy), np.stack(op_k.Sy)
    Mz_k, Dz_k, Sz_k = np.stack(op_k.Mz), np.stack(op_k.Dz), np.stack(op_k.Sz)
    Mx_m, My_m, Mz_m = np.stack(op_m.Mx), np.stack(op_m.My), np.stack(op_m.Mz)

    pen_bcs: list[SeparatedPenaltyBC] = []
    if fixed_dofs is not None:
        h_min = min(solver_td.Lx / solver_td.nx, solver_td.Ly / solver_td.ny, solver_td.Lz / solver_td.nz)
        gamma = float(penalty_scale) * max(float(np.max(e_arr)), 1.0) * h_min
        _, _, _, pen_bcs = build_separated_bcs_from_fixed_dofs(
            fixed_dofs, solver_td.nnx, solver_td.nny, solver_td.nnz, gamma=gamma
        )

    k_red = np.zeros((3 * m_tot, 3 * m_tot), dtype=np.float64)
    m_red = np.zeros((3 * m_tot, 3 * m_tot), dtype=np.float64)
    for i in range(m_tot):
        si = slice(3 * i, 3 * i + 3)
        for j in range(i, m_tot):
            sj = slice(3 * j, 3 * j + 3)
            kb = elastic_bilinear_3x3(
                solver_td.c11_unit, solver_td.lam_unit, solver_td.mu_unit,
                Mx_k, Dx_k, Sx_k, My_k, Dy_k, Sy_k, Mz_k, Dz_k, Sz_k,
                xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j],
                penalty_bcs=pen_bcs,
            )
            mb = mass_bilinear_3x3(
                Mx_m, My_m, Mz_m,
                xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j],
            )
            k_red[si, sj] = kb
            k_red[sj, si] = kb.T
            m_red[si, sj] = mb
            m_red[sj, si] = mb.T
    k_red = 0.5 * (k_red + k_red.T)
    m_red = 0.5 * (m_red + m_red.T)

    # Regularize near-dependent basis modes via symmetric mass ridge if needed
    m_diag_scale = max(float(np.mean(np.abs(np.diag(m_red)))), 1e-30)
    k_diag_scale = max(float(np.mean(np.abs(np.diag(k_red)))), 1e-30)
    m_red[np.diag_indices(3 * m_tot)] += 1e-13 * m_diag_scale
    k_red[np.diag_indices(3 * m_tot)] += 1e-13 * k_diag_scale

    f_4d = np.asarray(f_glob, dtype=np.float64).reshape(solver_td.nnx, solver_td.nny, solver_td.nnz, 3)
    f_red = np.zeros(3 * m_tot, dtype=np.float64)
    for i in range(m_tot):
        for a in range(3):
            f_red[3 * i + a] = float(
                np.einsum(
                    "ijk,i,j,k->",
                    f_4d[..., a],
                    xs_list[i][a],
                    ys_list[i][a],
                    zs_list[i][a],
                    optimize=True,
                )
            )

    q_knots = np.zeros((knots.size, 3 * m_tot), dtype=np.complex128)
    for idx, om in enumerate(knots):
        d_mat = (1.0 + 1j * float(beta_k) * float(om)) * k_red + (
            -(float(om) ** 2) + 1j * float(alpha_m) * float(om)
        ) * m_red
        q_knots[idx] = np.asarray(dense_solve(d_mat, f_red), dtype=np.complex128)

    return ParametricFRFSolution4D(
        X_modes=np.stack(xs_list, axis=0),
        Y_modes=np.stack(ys_list, axis=0),
        Z_modes=np.stack(zs_list, axis=0),
        K_red=k_red,
        M_red=m_red,
        f_red=f_red,
        alpha_m=float(alpha_m),
        beta_k=float(beta_k),
        omega_knots=knots,
        Q_knots=q_knots,
        offline_elapsed_s=float(time.perf_counter() - t0),
        device=eff_dev,
    )


@dataclass(frozen=True)
class AffineTerm5D:
    """Single affine stiffness operator term ``g_q(theta1, theta2) * K_q`` for 5D Parametric C-HiDeNN-TD."""

    op_3d: SeparatedOperator3D
    coeff_fn: Callable[[float, float], float]
    c11: float | None = None
    lam: float | None = None
    mu: float | None = None


@dataclass
class ParametricSolution5D:
    """Data-Free 5D separated solution ``u(x, y, z, theta1, theta2)`` returned by Track C (0 snapshots)."""

    X_modes: np.ndarray
    Y_modes: np.ndarray
    Z_modes: np.ndarray
    K_red_terms: np.ndarray
    f_red: np.ndarray
    coeff_fns: list[Callable[[float, float], float]]
    Theta_grid: np.ndarray
    theta1_knots: np.ndarray
    theta2_knots: np.ndarray
    interp_kind: Literal["chidenn_1d", "linear"]
    p_order: int
    s_patch: int
    a_dilation: float
    n_modes: int
    offline_elapsed_s: float
    device: str
    K_red_pen: np.ndarray | None = None

    def _eval_weights_1d(self, val: float, knots: np.ndarray) -> np.ndarray:
        if self.interp_kind == "linear":
            return _linear_1d_weights(float(val), knots)
        return eval_chidenn_1d_weights(
            float(val),
            knots,
            p_order=self.p_order,
            s_patch=self.s_patch,
            a_dilation=self.a_dilation,
        )

    def solve_reduced_galerkin(self, theta1: float, theta2: float) -> np.ndarray:
        """Solve exact reduced ``3M x 3M`` affine Galerkin system at ``(theta1, theta2)``."""
        t1, t2 = float(theta1), float(theta2)
        k_eff = np.zeros_like(self.K_red_terms[0]) if self.K_red_pen is None else self.K_red_pen.copy()
        for q, fn in enumerate(self.coeff_fns):
            k_eff += float(fn(t1, t2)) * self.K_red_terms[q]
        k_eff = 0.5 * (k_eff + k_eff.T)
        d = np.sqrt(np.maximum(np.abs(np.diag(k_eff)), 1e-30))
        k_n = k_eff / np.outer(d, d)
        f_n = self.f_red / d
        k_n[np.diag_indices_from(k_n)] += 1e-13
        try:
            q_n = np.asarray(dense_solve(k_n, f_n), dtype=np.float64)
            if not np.all(np.isfinite(q_n)):
                raise np.linalg.LinAlgError("Non-finite reduced solve")
        except np.linalg.LinAlgError:
            q_n, *_ = np.linalg.lstsq(k_n, f_n, rcond=1e-10)
        return np.asarray(q_n / d, dtype=np.float64)

    def eval_modal_amplitudes(
        self,
        theta1: float,
        theta2: float,
        *,
        mode: Literal["galerkin", "interp"] = "galerkin",
    ) -> np.ndarray:
        """Evaluate amplitude matrix ``(M, 3)`` at ``(theta1, theta2)`` via Galerkin or 2D interpolation."""
        if mode == "galerkin":
            q = self.solve_reduced_galerkin(theta1, theta2)
            return q.reshape(self.n_modes, 3)
        w1 = self._eval_weights_1d(theta1, self.theta1_knots)
        w2 = self._eval_weights_1d(theta2, self.theta2_knots)
        return np.einsum("maij,i,j->ma", self.Theta_grid, w1, w2)

    def reconstruct_u_3d(
        self,
        theta1: float,
        theta2: float,
        *,
        mode: Literal["galerkin", "interp"] = "galerkin",
    ) -> np.ndarray:
        """Reconstruct 3D nodal displacement tensor ``(nnx, nny, nnz, 3)`` at ``(theta1, theta2)``."""
        t_val = self.eval_modal_amplitudes(theta1, theta2, mode=mode)
        return np.einsum("ma,mai,maj,mak->ijka", t_val, self.X_modes, self.Y_modes, self.Z_modes, optimize=True)

    def reconstruct_u_glob(
        self,
        theta1: float,
        theta2: float,
        *,
        mode: Literal["galerkin", "interp"] = "galerkin",
    ) -> np.ndarray:
        """Reconstruct flat global displacement vector ``(3 * n_nodes,)`` at ``(theta1, theta2)``."""
        return self.reconstruct_u_3d(theta1, theta2, mode=mode).ravel()

    def evaluate_compliance_fast(
        self,
        theta1: float,
        theta2: float,
        *,
        mode: Literal["galerkin", "interp"] = "galerkin",
    ) -> float:
        """Evaluate scalar compliance ``f^T u(theta1, theta2)`` in ``O(M)`` without 3D reconstruction."""
        q = self.eval_modal_amplitudes(theta1, theta2, mode=mode).ravel()
        return float(self.f_red @ q)


def solve_parametric_chidenn_td_5d(
    solver_td: CHiDeNNTDSolver3D,
    affine_terms: Sequence[AffineTerm5D],
    f_glob: np.ndarray,
    theta1_knots: np.ndarray,
    theta2_knots: np.ndarray,
    *,
    sample_solver_fn: Callable[[float, float], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] | None = None,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_dofs: np.ndarray | None = None,
    sample_points: Sequence[tuple[float, float]] | None = None,
    max_modes_per_sample: int = 8,
    n_als: int = 4,
    penalty_scale: float = 1e3,
    interp_kind: Literal["chidenn_1d", "linear"] = "chidenn_1d",
    p_order: int = 2,
    s_patch: int = 1,
    a_dilation: float = 2.5,
    device: Literal["cpu", "cuda", "auto"] = "auto",
    seed: int = 42,
) -> ParametricSolution5D:
    """Solve Data-Free 5D ``(x, y, z, theta1, theta2)`` affine problem (0 snapshots, 0 B 3D K).

    Constructs a compact separated 1D spatial PGD basis purely from separated solves at
    parameter sample points (corners + center by default), projects every affine stiffness term
    into exact ``3M x 3M`` reduced matrices ``K_red_terms[q]``, and fills ``Theta_grid`` over
    ``theta1_knots x theta2_knots`` via exact reduced Galerkin solves.
    """
    t0 = time.perf_counter()
    eff_dev = resolve_compute_context(ComputeConfig(device=device)).active_device
    if not affine_terms:
        raise ValueError("affine_terms must contain at least one AffineTerm5D.")

    k1 = np.asarray(theta1_knots, dtype=np.float64).ravel()
    k2 = np.asarray(theta2_knots, dtype=np.float64).ravel()
    if k1.size < 1 or (k1.size > 1 and np.any(np.diff(k1) <= 0.0)):
        raise ValueError("theta1_knots must be strictly increasing.")
    if k2.size < 1 or (k2.size > 1 and np.any(np.diff(k2) <= 0.0)):
        raise ValueError("theta2_knots must be strictly increasing.")

    if sample_points is None:
        t1_lo, t1_hi = float(k1[0]), float(k1[-1])
        t2_lo, t2_hi = float(k2[0]), float(k2[-1])
        t1_mid, t2_mid = 0.5 * (t1_lo + t1_hi), 0.5 * (t2_lo + t2_hi)
        pts = [
            (t1_mid, t2_mid),
            (t1_lo, t2_lo),
            (t1_hi, t2_lo),
            (t1_lo, t2_hi),
            (t1_hi, t2_hi),
        ]
    else:
        pts = [(float(a), float(b)) for a, b in sample_points]

    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    zs_list: list[np.ndarray] = []

    if sample_solver_fn is not None:
        for t1_s, t2_s in pts:
            for xm, ym, zm in sample_solver_fn(t1_s, t2_s):
                xs_list.append(np.asarray(xm, dtype=np.float64).copy())
                ys_list.append(np.asarray(ym, dtype=np.float64).copy())
                zs_list.append(np.asarray(zm, dtype=np.float64).copy())
    else:
        # Generic fallback: run separated PGD using the weighted leading operator at each sample point
        for s_idx, (t1_s, t2_s) in enumerate(pts):
            op0 = affine_terms[0].op_3d
            w0 = float(affine_terms[0].coeff_fn(t1_s, t2_s))
            pgd_s = solver_td.solve_pure_pgd_als(
                op0,
                f_glob / max(abs(w0), 1e-30),
                max_modes=max_modes_per_sample,
                n_als=n_als,
                fixed_x_nodes=(0,) if fixed_x_nodes is None else fixed_x_nodes,
                fixed_dofs=fixed_dofs,
                penalty_scale=penalty_scale,
                inn_enhanced=True,
                adaptive_mode_cap=False,
                seed=seed + 17 * s_idx,
            )
            for m in range(pgd_s.n_modes):
                xs_list.append(pgd_s.X_modes[m].copy())
                ys_list.append(pgd_s.Y_modes[m].copy())
                zs_list.append(pgd_s.Z_modes[m].copy())

    # Normalize X_modes for well-conditioned 3M x 3M reduced matrices
    for i in range(len(xs_list)):
        for a in range(3):
            nrm = float(np.linalg.norm(xs_list[i][a]))
            if nrm > 1e-15:
                xs_list[i][a] /= nrm

    m_tot = len(xs_list)
    pen_bcs: list[SeparatedPenaltyBC] = []
    if fixed_dofs is not None:
        h_min = min(solver_td.Lx / solver_td.nx, solver_td.Ly / solver_td.ny, solver_td.Lz / solver_td.nz)
        gamma = float(penalty_scale) * max(float(solver_td.E0), 1.0) * h_min
        _, _, _, pen_bcs = build_separated_bcs_from_fixed_dofs(
            fixed_dofs, solver_td.nnx, solver_td.nny, solver_td.nnz, gamma=gamma
        )

    q_cnt = len(affine_terms)
    k_red_terms = np.zeros((q_cnt, 3 * m_tot, 3 * m_tot), dtype=np.float64)
    k_red_pen: np.ndarray | None = None
    if pen_bcs:
        k_red_pen = np.zeros((3 * m_tot, 3 * m_tot), dtype=np.float64)
        op0 = affine_terms[0].op_3d
        Mx_0, Dx_0, Sx_0 = np.stack(op0.Mx), np.stack(op0.Dx), np.stack(op0.Sx)
        My_0, Dy_0, Sy_0 = np.stack(op0.My), np.stack(op0.Dy), np.stack(op0.Sy)
        Mz_0, Dz_0, Sz_0 = np.stack(op0.Mz), np.stack(op0.Dz), np.stack(op0.Sz)
        for i in range(m_tot):
            si = slice(3 * i, 3 * i + 3)
            for j in range(i, m_tot):
                sj = slice(3 * j, 3 * j + 3)
                kp = elastic_bilinear_3x3(
                    0.0, 0.0, 0.0,
                    Mx_0, Dx_0, Sx_0, My_0, Dy_0, Sy_0, Mz_0, Dz_0, Sz_0,
                    xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j],
                    penalty_bcs=pen_bcs,
                )
                k_red_pen[si, sj] = kp
                k_red_pen[sj, si] = kp.T
        k_red_pen = 0.5 * (k_red_pen + k_red_pen.T)
    for q, term in enumerate(affine_terms):
        op = term.op_3d
        c11_q = float(op.c11 if term.c11 is None else term.c11)
        lam_q = float(op.lam if term.lam is None else term.lam)
        mu_q = float(op.mu if term.mu is None else term.mu)
        Mx_s, Dx_s, Sx_s = np.stack(op.Mx), np.stack(op.Dx), np.stack(op.Sx)
        My_s, Dy_s, Sy_s = np.stack(op.My), np.stack(op.Dy), np.stack(op.Sy)
        Mz_s, Dz_s, Sz_s = np.stack(op.Mz), np.stack(op.Dz), np.stack(op.Sz)
        kq = np.zeros((3 * m_tot, 3 * m_tot), dtype=np.float64)
        for i in range(m_tot):
            si = slice(3 * i, 3 * i + 3)
            for j in range(i, m_tot):
                sj = slice(3 * j, 3 * j + 3)
                kb = elastic_bilinear_3x3(
                    c11_q, lam_q, mu_q,
                    Mx_s, Dx_s, Sx_s, My_s, Dy_s, Sy_s, Mz_s, Dz_s, Sz_s,
                    xs_list[i], ys_list[i], zs_list[i], xs_list[j], ys_list[j], zs_list[j],
                    penalty_bcs=[],
                )
                kq[si, sj] = kb
                kq[sj, si] = kb.T
        k_red_terms[q] = 0.5 * (kq + kq.T)

    f_4d = np.asarray(f_glob, dtype=np.float64).reshape(solver_td.nnx, solver_td.nny, solver_td.nnz, 3)
    f_red = np.zeros(3 * m_tot, dtype=np.float64)
    for i in range(m_tot):
        for a in range(3):
            f_red[3 * i + a] = float(
                np.einsum(
                    "ijk,i,j,k->",
                    f_4d[..., a],
                    xs_list[i][a],
                    ys_list[i][a],
                    zs_list[i][a],
                    optimize=True,
                )
            )

    coeff_fns = [t.coeff_fn for t in affine_terms]
    theta_grid = np.zeros((m_tot, 3, k1.size, k2.size), dtype=np.float64)
    for i1, v1 in enumerate(k1):
        for i2, v2 in enumerate(k2):
            k_eff = np.zeros((3 * m_tot, 3 * m_tot), dtype=np.float64) if k_red_pen is None else k_red_pen.copy()
            for q, fn in enumerate(coeff_fns):
                k_eff += float(fn(float(v1), float(v2))) * k_red_terms[q]
            k_eff = 0.5 * (k_eff + k_eff.T)
            d = np.sqrt(np.maximum(np.abs(np.diag(k_eff)), 1e-30))
            k_n = k_eff / np.outer(d, d)
            f_n = f_red / d
            k_n[np.diag_indices_from(k_n)] += 1e-13
            try:
                q_n = np.asarray(dense_solve(k_n, f_n), dtype=np.float64)
                if not np.all(np.isfinite(q_n)):
                    raise np.linalg.LinAlgError("Non-finite reduced solve")
            except np.linalg.LinAlgError:
                q_n, *_ = np.linalg.lstsq(k_n, f_n, rcond=1e-10)
            theta_grid[:, :, i1, i2] = (q_n / d).reshape(m_tot, 3)

    return ParametricSolution5D(
        X_modes=np.stack(xs_list, axis=0),
        Y_modes=np.stack(ys_list, axis=0),
        Z_modes=np.stack(zs_list, axis=0),
        K_red_terms=k_red_terms,
        f_red=f_red,
        coeff_fns=coeff_fns,
        Theta_grid=theta_grid,
        theta1_knots=k1,
        theta2_knots=k2,
        interp_kind=interp_kind,
        p_order=int(p_order),
        s_patch=int(s_patch),
        a_dilation=float(a_dilation),
        n_modes=m_tot,
        offline_elapsed_s=float(time.perf_counter() - t0),
        device=eff_dev,
        K_red_pen=k_red_pen,
    )
