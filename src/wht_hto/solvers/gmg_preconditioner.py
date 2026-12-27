"""Matrix-Free 3D Geometric Multigrid (GMG) V-cycle preconditioner in strict FP64.

Designed as an O(N) drop-in SPD preconditioner for ``solve_hybrid_pgd_pcg`` and
``solve_itd_blended_pcg`` (zero 3D global stiffness matrix on fine levels). Supports:
- Semi-coarsening along even axes ``n >= 2 * min_coarse_elems``
- Exact separable 3D trilinear prolongation ``P`` and algebraic adjoint restriction ``R = P^T``
- Standard Dirichlet ``fixed_mask`` and ``+ITD`` SDF blending ``phi_3d`` hierarchies
- Deterministic power-iteration damping ``omega_eff`` guaranteeing SPD V-cycle symmetry
- Exact sparse direct LU only on the tiny coarsest level (``n_dof_L <= max_coarse_dof``)
- Optional NVIDIA Warp CPU/CUDA kernel dispatch via ``warp_gmg_kernels.py``

See ``docs/GPU_GMG_PORTING_GUIDE.md`` for GPU Phases G1–G4 (atomic-free gather, FP32
V-cycle mixed precision, and CUDA Graph capture).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import SuperLU, splu

from wht_hto.backends.warp_backend import HAS_WARP, ensure_warp_initialized
from wht_hto.backends.warp_gmg_kernels import (
    damped_block_jacobi_step_warp,
    h8_matvec_warp,
    prolong_3d_warp,
    restrict_3d_warp,
)
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D


@dataclass(frozen=True)
class GMGConfig:
    """Configuration for ``GeometricMultigridPreconditioner3D``.

    When to use GMG:
        - Structured H8 grids with ``n_dof >= 16,000`` (CPU) or ``>= 10,000`` (CUDA),
          at least one even axis ``>= 4``, element aspect ratio ``<= 8.0``, and
          ``n_loadcases < 10``. Yields near-constant PCG iterations (``O(N)`` scaling).

    When NOT to use GMG (prefer ``block_jacobi`` or ``factorize_sparse`` PyPARDISO):
        - Unstructured CAD ``Tet4``/``Tet10`` meshes
        - Indefinite / nonsymmetric systems (high-frequency FRF ``K - omega^2 M``, contact, ``u-p``)
        - Extreme aspect ratios (thin plates/shells) or strong anisotropy
        - Tiny grids (``< 10k DoF``) or many right-hand sides (Multi-RHS ``>= 10``)
        - Free-Free / ungrounded BCs

    Examples:
        >>> from wht_hto import GMGConfig, solve_hybrid_pgd_pcg
        >>> cfg = GMGConfig(n_pre_smooth=2, n_post_smooth=2, omega=0.6, device="auto")
        >>> sol = solve_hybrid_pgd_pcg(td, E_3d, f_glob, fixed_dofs=fixed,
        ...                            preconditioner="gmg", gmg_config=cfg)

    Attributes:
        n_pre_smooth: Number of pre-smoothing damped 3x3 Block-Jacobi sweeps per level.
        n_post_smooth: Number of post-smoothing sweeps (must equal ``n_pre_smooth`` for SPD V-cycle).
        omega: Upper cap on the smoother damping factor (auto-clamped by power iteration).
        min_coarse_elems: Minimum element count required along an axis to allow coarsening.
        max_levels: Maximum hierarchy depth including the finest level 0.
        max_coarse_dof: Maximum total DOFs allowed for exact sparse LU on the coarsest level.
        use_warp_kernels: Dispatch smoothing/transfer/H8 matvec via NVIDIA Warp kernels.
            Defaults to ``False`` on CPU (NumPy C-contiguous path is faster for small grids)
            and enables automatically when ``device`` resolves to ``"cuda:0"``.
        device: Target compute device (``"cpu"``, ``"cuda"``, or ``"auto"``).
    """

    n_pre_smooth: int = 2
    n_post_smooth: int = 2
    omega: float = 0.6
    min_coarse_elems: int = 2
    max_levels: int = 5
    max_coarse_dof: int = 1200
    use_warp_kernels: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.n_pre_smooth < 1 or self.n_post_smooth < 1:
            raise ValueError("n_pre_smooth and n_post_smooth must be >= 1.")
        if self.n_pre_smooth != self.n_post_smooth:
            raise ValueError(
                f"Symmetric SPD V-cycle requires n_pre_smooth == n_post_smooth, "
                f"got ({self.n_pre_smooth}, {self.n_post_smooth})."
            )
        if not np.isfinite(self.omega) or not (0.0 < self.omega < 2.0):
            raise ValueError(f"omega must be in (0, 2), got {self.omega!r}.")
        if self.min_coarse_elems < 1:
            raise ValueError(f"min_coarse_elems must be >= 1, got {self.min_coarse_elems}.")
        if self.max_levels < 1:
            raise ValueError(f"max_levels must be >= 1, got {self.max_levels}.")
        if self.max_coarse_dof < 1:
            raise ValueError(f"max_coarse_dof must be >= 1, got {self.max_coarse_dof}.")
        dev = str(self.device).strip().lower()
        valid_cuda_idx = dev.startswith("cuda:") and dev.split(":", 1)[1].isdigit()
        if dev not in ("cpu", "cuda", "auto") and not valid_cuda_idx:
            raise ValueError(
                f"Unsupported GMGConfig device={self.device!r}; expected 'cpu', 'cuda', 'auto', or 'cuda:<idx>'."
            )


@dataclass
class GMGLevel:
    """Single geometric multigrid level container in FP64."""

    level: int
    nx: int
    ny: int
    nz: int
    nnx: int
    nny: int
    nnz: int
    solver: CHiDeNNTDSolver3D
    E_3d: np.ndarray
    active_mask: np.ndarray
    phi_flat: np.ndarray | None
    b_inv: np.ndarray
    omega_eff: float
    coarsen_axes: tuple[bool, bool, bool] | None
    coarse_lu: SuperLU | None = None
    coarse_active_idx: np.ndarray | None = None
    coarse_d_inv: np.ndarray | None = None


def prolong_3d_numpy(u_c: np.ndarray, coarsen_axes: tuple[bool, bool, bool]) -> np.ndarray:
    """Apply exact separable 3D trilinear prolongation ``P`` via 3 sequential 1D sweeps (FP64)."""
    out = np.asarray(u_c, dtype=np.float64)
    cx, cy, cz = bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2])
    if cx:
        nc = out.shape[0]
        nf = 2 * nc - 1
        tmp = np.empty((nf, out.shape[1], out.shape[2], out.shape[3]), dtype=np.float64)
        tmp[0::2] = out
        tmp[1::2] = 0.5 * (out[:-1] + out[1:])
        out = tmp
    if cy:
        nc = out.shape[1]
        nf = 2 * nc - 1
        tmp = np.empty((out.shape[0], nf, out.shape[2], out.shape[3]), dtype=np.float64)
        tmp[:, 0::2] = out
        tmp[:, 1::2] = 0.5 * (out[:, :-1] + out[:, 1:])
        out = tmp
    if cz:
        nc = out.shape[2]
        nf = 2 * nc - 1
        tmp = np.empty((out.shape[0], out.shape[1], nf, out.shape[3]), dtype=np.float64)
        tmp[:, :, 0::2] = out
        tmp[:, :, 1::2] = 0.5 * (out[:, :, :-1] + out[:, :, 1:])
        out = tmp
    return out


def restrict_3d_numpy(r_f: np.ndarray, coarsen_axes: tuple[bool, bool, bool]) -> np.ndarray:
    """Apply exact algebraic adjoint restriction ``R = P^T`` via 3 sequential 1D sweeps (FP64)."""
    out = np.asarray(r_f, dtype=np.float64)
    if out.ndim != 4:
        raise ValueError(f"Expected 4D array (nx, ny, nz, 3), got shape {out.shape}.")
    cx, cy, cz = bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2])
    if cx and out.shape[0] % 2 != 1:
        raise ValueError(f"Coarsened X axis requires odd fine node count, got {out.shape[0]}.")
    if cy and out.shape[1] % 2 != 1:
        raise ValueError(f"Coarsened Y axis requires odd fine node count, got {out.shape[1]}.")
    if cz and out.shape[2] % 2 != 1:
        raise ValueError(f"Coarsened Z axis requires odd fine node count, got {out.shape[2]}.")
    # Exact transpose of (P_z o P_y o P_x) is (P_x^T o P_y^T o P_z^T)
    if cz:
        tmp = out[:, :, 0::2].copy()
        odd = 0.5 * out[:, :, 1::2]
        tmp[:, :, :-1] += odd
        tmp[:, :, 1:] += odd
        out = tmp
    if cy:
        tmp = out[:, 0::2].copy()
        odd = 0.5 * out[:, 1::2]
        tmp[:, :-1] += odd
        tmp[:, 1:] += odd
        out = tmp
    if cx:
        tmp = out[0::2].copy()
        odd = 0.5 * out[1::2]
        tmp[:-1] += odd
        tmp[1:] += odd
        out = tmp
    return out


def _coarsen_element_field(e_fine: np.ndarray, coarsen_axes: tuple[bool, bool, bool]) -> np.ndarray:
    """Arithmetic-average element stiffness ``E_3d`` across child elements along coarsened axes."""
    cx, cy, cz = bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2])
    e_c = np.asarray(e_fine, dtype=np.float64)
    if cx:
        e_c = 0.5 * (e_c[0::2] + e_c[1::2])
    if cy:
        e_c = 0.5 * (e_c[:, 0::2] + e_c[:, 1::2])
    if cz:
        e_c = 0.5 * (e_c[:, :, 0::2] + e_c[:, :, 1::2])
    return np.ascontiguousarray(e_c, dtype=np.float64)


def _sample_coarsen_nodes(arr_4d: np.ndarray, coarsen_axes: tuple[bool, bool, bool]) -> np.ndarray:
    """Sample nodal 4D field at coincident coarse vertices (``::2`` on coarsened axes)."""
    sx = slice(None, None, 2) if coarsen_axes[0] else slice(None)
    sy = slice(None, None, 2) if coarsen_axes[1] else slice(None)
    sz = slice(None, None, 2) if coarsen_axes[2] else slice(None)
    return np.ascontiguousarray(arr_4d[sx, sy, sz, :])


def _build_safe_block_jacobi_inv(
    solver: CHiDeNNTDSolver3D,
    e_3d: np.ndarray,
    active_mask: np.ndarray,
    phi_flat: np.ndarray | None,
) -> np.ndarray:
    """Compute safeguarded 3x3 nodal Block-Jacobi inverse ``B_inv`` for ``A_l``."""
    blocks = solver.block_diag_stiffness(e_3d).copy()
    if phi_flat is not None:
        phi_n = phi_flat.reshape(solver.n_nodes, 3)
        blocks = blocks * (phi_n[:, :, None] * phi_n[:, None, :])
    act_n = active_mask.reshape(solver.n_nodes, 3)
    diag_vals = np.diagonal(blocks, axis1=1, axis2=2)
    max_diag = float(np.max(np.abs(diag_vals))) if diag_vals.size else 1.0
    tol_diag = max(1e-15 * max_diag, 1e-30)
    for c in range(3):
        bad = (~act_n[:, c]) | (np.abs(blocks[:, c, c]) <= tol_diag)
        if np.any(bad):
            blocks[bad, c, :] = 0.0
            blocks[bad, :, c] = 0.0
            blocks[bad, c, c] = 1.0
    try:
        b_inv = np.linalg.inv(blocks)
    except np.linalg.LinAlgError:
        b_inv = np.zeros_like(blocks)
        for c in range(3):
            dc = blocks[:, c, c]
            b_inv[:, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)
    bad_blk = ~np.all(np.isfinite(b_inv), axis=(1, 2))
    if np.any(bad_blk):
        b_inv[bad_blk] = 0.0
        for c in range(3):
            dc = blocks[bad_blk, c, c]
            b_inv[bad_blk, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)
    return np.ascontiguousarray(b_inv, dtype=np.float64)


def _assemble_coarse_active_csc(
    solver: CHiDeNNTDSolver3D,
    e_3d: np.ndarray,
    active_mask: np.ndarray,
    phi_flat: np.ndarray | None,
) -> tuple[csc_matrix, np.ndarray]:
    """Assemble exact tiny sparse CSC operator on active DOFs for the coarsest H8 level."""
    assert solver._ke_h8_24 is not None and solver._edofs_h8 is not None
    edofs = solver._edofs_h8  # (n_elems, 24)
    ke = solver._ke_h8_24  # (24, 24)
    e_flat = np.asarray(e_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (e_flat[:, None, None] * ke[None, :, :]).ravel()
    n_dof = 3 * solver.n_nodes
    k_csc = csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof), dtype=np.float64)
    if phi_flat is not None:
        from scipy.sparse import diags

        p_mat = diags(phi_flat, format="csc", dtype=np.float64)
        k_csc = (p_mat @ k_csc @ p_mat).tocsc()
    act_idx = np.flatnonzero(active_mask)
    a_sub = k_csc[act_idx][:, act_idx].tocsc()
    a_sub = 0.5 * (a_sub + a_sub.T).tocsc()
    return a_sub, act_idx


class GeometricMultigridPreconditioner3D:
    """Symmetric SPD Matrix-Free 3D Geometric Multigrid (GMG) V-cycle preconditioner (FP64).

    Builds a semi-coarsening hierarchy from ``solver`` and ``E_3d`` with zero 3D global
    matrix assembly on fine levels, exact adjoint transfers ``R = P^T``, and safeguarded
    damped 3x3 Block-Jacobi smoothing suitable for high-contrast SIMP (``1e-9``) and ``+ITD``.

    Usage via high-level API (recommended — automatically enforces safety checks):
        >>> res = prob.solve(vol_frac=0.35, n_iter=20, solver_mode="auto", preconditioner="auto")

    Usage via low-level solver:
        >>> prec = GeometricMultigridPreconditioner3D(td, E_3d, fixed_mask=fixed_mask, config=GMGConfig())
        >>> z = prec.apply(residual)
    """

    def __init__(
        self,
        solver: CHiDeNNTDSolver3D,
        E_3d: np.ndarray,
        *,
        fixed_mask: np.ndarray | None = None,
        phi_3d: np.ndarray | None = None,
        config: GMGConfig | None = None,
    ) -> None:
        self.config = config if config is not None else GMGConfig()
        cfg = self.config
        dev_req = str(cfg.device).strip().lower()
        if dev_req in ("cuda", "auto"):
            resolved = ensure_warp_initialized("cuda:0") if HAS_WARP else "cpu"
        elif dev_req.startswith("cuda:"):
            resolved = ensure_warp_initialized(dev_req) if HAS_WARP else "cpu"
        else:
            resolved = "cpu"
        self.active_device: str = resolved
        self.use_warp: bool = bool(HAS_WARP and (cfg.use_warp_kernels or resolved.startswith("cuda")))

        e0 = np.ascontiguousarray(E_3d, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
        if phi_3d is not None:
            phi_4d_cur: np.ndarray | None = np.ascontiguousarray(phi_3d, dtype=np.float64).reshape(
                solver.nnx, solver.nny, solver.nnz, 3
            )
            fixed_4d_cur: np.ndarray | None = None
        else:
            phi_4d_cur = None
            if fixed_mask is None:
                fixed_4d_cur = np.zeros((solver.nnx, solver.nny, solver.nnz, 3), dtype=bool)
            else:
                fixed_4d_cur = np.ascontiguousarray(fixed_mask, dtype=bool).reshape(
                    solver.nnx, solver.nny, solver.nnz, 3
                )

        self.levels: list[GMGLevel] = []
        cur_solver = solver
        cur_e = e0
        for lv in range(cfg.max_levels):
            nx, ny, nz = int(cur_solver.nx), int(cur_solver.ny), int(cur_solver.nz)
            nnx, nny, nnz = int(cur_solver.nnx), int(cur_solver.nny), int(cur_solver.nnz)
            if phi_4d_cur is not None:
                phi_flat_cur: np.ndarray | None = phi_4d_cur.ravel().copy()
                act_mask = phi_flat_cur > 0.0
            else:
                assert fixed_4d_cur is not None
                phi_flat_cur = None
                act_mask = ~fixed_4d_cur.ravel().copy()

            can_cx = (nx >= 2 * cfg.min_coarse_elems) and (nx % 2 == 0)
            can_cy = (ny >= 2 * cfg.min_coarse_elems) and (ny % 2 == 0)
            can_cz = (nz >= 2 * cfg.min_coarse_elems) and (nz % 2 == 0)
            coarsen_axes: tuple[bool, bool, bool] | None = (
                (can_cx, can_cy, can_cz) if (lv < cfg.max_levels - 1 and (can_cx or can_cy or can_cz)) else None
            )

            b_inv = _build_safe_block_jacobi_inv(cur_solver, cur_e, act_mask, phi_flat_cur)
            omega_eff = self._estimate_safe_omega(cur_solver, cur_e, act_mask, phi_flat_cur, b_inv)

            lvl = GMGLevel(
                level=lv,
                nx=nx,
                ny=ny,
                nz=nz,
                nnx=nnx,
                nny=nny,
                nnz=nnz,
                solver=cur_solver,
                E_3d=cur_e,
                active_mask=act_mask,
                phi_flat=phi_flat_cur,
                b_inv=b_inv,
                omega_eff=omega_eff,
                coarsen_axes=coarsen_axes,
            )
            self.levels.append(lvl)

            if coarsen_axes is None:
                break
            cx, cy, cz = coarsen_axes
            nx_c = nx // 2 if cx else nx
            ny_c = ny // 2 if cy else ny
            nz_c = nz // 2 if cz else nz
            cur_solver = CHiDeNNTDSolver3D(
                nx=nx_c,
                ny=ny_c,
                nz=nz_c,
                Lx=cur_solver.Lx,
                Ly=cur_solver.Ly,
                Lz=cur_solver.Lz,
                E0=cur_solver.E0,
                nu=cur_solver.nu,
                use_chidenn=False,
            )
            cur_e = _coarsen_element_field(cur_e, coarsen_axes)
            if phi_4d_cur is not None:
                phi_4d_cur = _sample_coarsen_nodes(phi_4d_cur, coarsen_axes)
            elif fixed_4d_cur is not None:
                fixed_4d_cur = _sample_coarsen_nodes(fixed_4d_cur, coarsen_axes)

        # Factorize the coarsest level directly when small, H8 exact, and numerically SPD.
        last = self.levels[-1]
        n_dof_last = 3 * last.solver.n_nodes
        n_act_last = int(np.sum(last.active_mask))
        if n_act_last > 0 and n_dof_last <= cfg.max_coarse_dof and last.solver._ke_h8_24 is not None:
            a_sub, act_idx = _assemble_coarse_active_csc(last.solver, last.E_3d, last.active_mask, last.phi_flat)
            diag_a = np.asarray(a_sub.diagonal(), dtype=np.float64)
            if np.all(np.isfinite(diag_a)) and np.all(diag_a > 0.0):
                from scipy.sparse import diags

                d_inv = 1.0 / np.sqrt(diag_a)
                d_mat = diags(d_inv, format="csc", dtype=np.float64)
                a_eq = (d_mat @ a_sub @ d_mat).tocsc()
                try:
                    lu_eq = splu(a_eq)
                    u_diag = np.abs(lu_eq.U.diagonal())
                    u_max = float(np.max(u_diag)) if u_diag.size else 0.0
                    if (
                        u_max > 0.0
                        and np.all(np.isfinite(u_diag))
                        and float(np.min(u_diag)) > 1e-10 * u_max
                    ):
                        last.coarse_lu = lu_eq
                        last.coarse_active_idx = act_idx
                        last.coarse_d_inv = d_inv
                except RuntimeError:
                    last.coarse_lu = None
                    last.coarse_active_idx = None
                    last.coarse_d_inv = None

    def _matvec_level(self, lvl: GMGLevel, v: np.ndarray) -> np.ndarray:
        """Apply exact level operator ``A_l v`` (matrix-free)."""
        v_in = v * lvl.phi_flat if lvl.phi_flat is not None else v
        if self.use_warp and lvl.solver._ke_h8_24 is not None and lvl.solver._edofs_h8 is not None:
            out = h8_matvec_warp(
                v_in,
                lvl.E_3d.ravel(),
                lvl.solver._ke_h8_24,
                lvl.solver._edofs_h8,
                3 * lvl.solver.n_nodes,
                device=self.active_device,
            )
        else:
            out = lvl.solver.matvec(lvl.E_3d, v_in).ravel()
        if lvl.phi_flat is not None:
            out = out * lvl.phi_flat
        out[~lvl.active_mask] = 0.0
        return out

    def _smooth_step(self, lvl: GMGLevel, u: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Apply one damped 3x3 Block-Jacobi smoothing step on ``lvl``."""
        if self.use_warp:
            return damped_block_jacobi_step_warp(
                u, r, lvl.b_inv, lvl.active_mask, lvl.omega_eff, device=self.active_device
            )
        z = np.einsum("nij,nj->ni", lvl.b_inv, r.reshape(lvl.solver.n_nodes, 3)).ravel()
        out = u + lvl.omega_eff * z
        out[~lvl.active_mask] = 0.0
        return out

    def _estimate_safe_omega(
        self,
        solver: CHiDeNNTDSolver3D,
        e_3d: np.ndarray,
        active_mask: np.ndarray,
        phi_flat: np.ndarray | None,
        b_inv: np.ndarray,
    ) -> float:
        """Estimate ``omega_eff`` via 12 deterministic power iterations using A-Rayleigh quotient.

        Computes ``rho_A(v) = (A v)^T B^{-1} (A v) / (v^T A v)``, which is strictly positive,
        immune to Euclidean non-normality of ``B^{-1} A`` under extreme SIMP contrast
        (``1e-9``) or ``+ITD`` tiny-``phi`` layers, and monotonically bounds ``lambda_max``.
        """
        n_dof = 3 * solver.n_nodes
        if not np.any(active_mask):
            return float(self.config.omega)
        idx = np.arange(n_dof, dtype=np.float64)
        b_diag_inv = np.maximum(np.diagonal(b_inv, axis1=1, axis2=2).ravel(), 0.0)
        v = np.sqrt(b_diag_inv) * (np.cos(1.0 + idx) + 0.5 * np.sin(2.0 * idx))
        v[~active_mask] = 0.0
        v_norm = float(np.linalg.norm(v))
        if not np.isfinite(v_norm) or v_norm <= 1e-30:
            return float(self.config.omega)
        v /= v_norm

        tmp_lvl = GMGLevel(
            level=-1,
            nx=solver.nx,
            ny=solver.ny,
            nz=solver.nz,
            nnx=solver.nnx,
            nny=solver.nny,
            nnz=solver.nnz,
            solver=solver,
            E_3d=e_3d,
            active_mask=active_mask,
            phi_flat=phi_flat,
            b_inv=b_inv,
            omega_eff=self.config.omega,
            coarsen_axes=None,
        )
        lam_max = 0.0
        for _ in range(12):
            av = self._matvec_level(tmp_lvl, v)
            w = np.einsum("nij,nj->ni", b_inv, av.reshape(solver.n_nodes, 3)).ravel()
            w[~active_mask] = 0.0
            va = float(v @ av)
            aw = float(av @ w)
            if np.isfinite(va) and np.isfinite(aw) and va > 0.0 and aw > 0.0:
                rq = aw / va
                if np.isfinite(rq):
                    lam_max = max(lam_max, rq)
            wn = float(np.linalg.norm(w))
            if not np.isfinite(wn) or wn <= 1e-30:
                break
            v = w / wn
        if not np.isfinite(lam_max) or lam_max <= 0.0:
            return float(self.config.omega)
        return float(min(self.config.omega, 1.35 / lam_max))

    def _restrict(self, r_fine: np.ndarray, lvl: GMGLevel) -> np.ndarray:
        assert lvl.coarsen_axes is not None
        r4 = r_fine.reshape(lvl.nnx, lvl.nny, lvl.nnz, 3)
        if self.use_warp:
            return restrict_3d_warp(r4, lvl.coarsen_axes, device=self.active_device).ravel()
        return restrict_3d_numpy(r4, lvl.coarsen_axes).ravel()

    def _prolong(self, e_coarse: np.ndarray, lvl_c: GMGLevel, coarsen_axes: tuple[bool, bool, bool]) -> np.ndarray:
        e4 = e_coarse.reshape(lvl_c.nnx, lvl_c.nny, lvl_c.nnz, 3)
        if self.use_warp:
            return prolong_3d_warp(e4, coarsen_axes, device=self.active_device).ravel()
        return prolong_3d_numpy(e4, coarsen_axes).ravel()

    def _vcycle(self, level_idx: int, rhs: np.ndarray) -> np.ndarray:
        lvl = self.levels[level_idx]
        b = rhs.copy()
        b[~lvl.active_mask] = 0.0
        if not np.any(lvl.active_mask):
            return np.zeros_like(b)

        # Coarsest level: exact equilibrated direct LU if available, otherwise symmetric smoothing
        if level_idx == len(self.levels) - 1 or lvl.coarsen_axes is None:
            if lvl.coarse_lu is not None and lvl.coarse_active_idx is not None and lvl.coarse_d_inv is not None:
                u = np.zeros_like(b)
                d_inv = lvl.coarse_d_inv
                u[lvl.coarse_active_idx] = d_inv * lvl.coarse_lu.solve(d_inv * b[lvl.coarse_active_idx])
                return u
            u = np.zeros_like(b)
            n_tot = self.config.n_pre_smooth + self.config.n_post_smooth
            for _ in range(n_tot):
                res = b - self._matvec_level(lvl, u)
                u = self._smooth_step(lvl, u, res)
            return u

        # Pre-smoothing (starts from u = 0)
        u = np.zeros_like(b)
        for _ in range(self.config.n_pre_smooth):
            res = b - self._matvec_level(lvl, u)
            u = self._smooth_step(lvl, u, res)

        # Exact adjoint restriction -> recursive coarse solve -> prolongation
        res_f = b - self._matvec_level(lvl, u)
        res_c = self._restrict(res_f, lvl)
        e_c = self._vcycle(level_idx + 1, res_c)
        e_f = self._prolong(e_c, self.levels[level_idx + 1], lvl.coarsen_axes)
        e_f[~lvl.active_mask] = 0.0
        u = u + e_f

        # Post-smoothing
        for _ in range(self.config.n_post_smooth):
            res = b - self._matvec_level(lvl, u)
            u = self._smooth_step(lvl, u, res)
        u[~lvl.active_mask] = 0.0
        return u

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply one symmetric SPD GMG V-cycle to residual vector ``r``."""
        r_arr = np.asarray(r, dtype=np.float64).ravel()
        return self._vcycle(0, r_arr)

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Callable alias for :meth:`apply`."""
        return self.apply(r)

    def level_summary(self) -> list[dict[str, Any]]:
        """Return diagnostic summary for every level in the GMG hierarchy."""
        return [
            {
                "level": lv.level,
                "grid": f"{lv.nx}x{lv.ny}x{lv.nz}",
                "n_dof": int(3 * lv.solver.n_nodes),
                "n_active": int(np.sum(lv.active_mask)),
                "omega_eff": round(float(lv.omega_eff), 4),
                "coarsen_axes": lv.coarsen_axes,
                "direct_coarse": lv.coarse_lu is not None,
            }
            for lv in self.levels
        ]
