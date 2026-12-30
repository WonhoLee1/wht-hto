"""Hybrid Matrix-Free 3D Geometric Multigrid (GMG) V/W-cycle preconditioner in strict FP64.

Absorbs pyFANTOM's ultra-low-memory hierarchy into WHT-HTO's NVIDIA Warp runtime:
- **Level 0 (Finest)**: Zero 3D global stiffness matrix ``K_0``; implicit ``(i,j,k)``
  atomic-free, zero-``edofs`` node-centric H8 gather kernel on Warp CPU/CUDA.
- **Level 1+ (Coarse)**: Choice of ``coarse_operator="galerkin"`` (default, exact
  Level-0-matrix-free macro-element ``P_0^T K_0 P_0`` + sparse ``P_l^T A_l P_l``)
  or ``"arithmetic"`` (legacy element stiffness averaging).
- **Cycle**: Symmetric SPD ``cycle="v"`` (default) or ``cycle="w"`` (Galerkin-only)
  with deterministic A-Rayleigh power-iteration damping ``omega_eff``.
- **Coarsest Level**: Equilibrated ``factorize_sparse`` (**PyPARDISO ``mtype=2``**
  with automatic ``scipy.sparse.linalg.splu`` fallback) guarded against RBM/singularity.
- **Device-Resident Warp Execution**: Persistent device buffers eliminate per-level
  host-device copies inside the V/W-cycle (1 H2D + 1 D2H per ``apply()`` call).

See ``docs/WARP_PYFANTOM_MEMORY_STRATEGY.md`` and ``docs/GPU_GMG_PORTING_GUIDE.md``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags
from scipy.sparse import eye as sp_eye
from scipy.sparse import kron as sp_kron

from wht_hto.backends.warp_backend import HAS_WARP, ensure_warp_initialized
from wht_hto.backends.warp_gmg_kernels import (
    damped_block_jacobi_step_warp,
    h8_matvec_gather_warp,
    prolong_3d_warp,
    restrict_3d_warp,
)
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D
from wht_hto.solvers.direct_solver import DirectSparseFactor, factorize_sparse

if HAS_WARP:
    import warp as wp  # type: ignore

    from wht_hto.backends.warp_gmg_kernels import (
        _gmg_axpy_mask_kernel,
        _gmg_csr_matvec_kernel,
        _gmg_damped_block_jacobi_kernel,
        _gmg_h8_matvec_gather_kernel,
        _gmg_prolong_add_3d_kernel,
        _gmg_residual_mask_kernel,
        _gmg_restrict_3d_kernel,
        _gmg_scale_mask_kernel,
    )


@dataclass(frozen=True)
class GMGConfig:
    """Configuration for ``GeometricMultigridPreconditioner3D``.

    When to use GMG:
        - Structured H8 grids with ``n_dof >= 16,000`` (CPU) or ``>= 10,000`` (CUDA),
          at least one even axis ``>= 4``, element aspect ratio ``<= 8.0``, and
          ``n_loadcases < 10``. Yields near-constant PCG iterations (``O(N)`` scaling).
        - Sharp ``0/1`` converged SIMP topologies benefit strongly from the default
          ``coarse_operator="galerkin"`` (optionally paired with ``cycle="w"``).

    When NOT to use GMG (prefer ``block_jacobi`` or ``factorize_sparse`` PyPARDISO):
        - Unstructured CAD ``Tet4``/``Tet10`` meshes
        - Indefinite / nonsymmetric systems (high-frequency FRF ``K - omega^2 M``, contact, ``u-p``)
        - Extreme aspect ratios (thin plates/shells) or strong anisotropy
        - Tiny grids (``< 10k DoF``) or many right-hand sides (Multi-RHS ``>= 10``)
        - Free-Free / ungrounded BCs

    Examples:
        >>> from wht_hto import GMGConfig, solve_hybrid_pgd_pcg
        >>> cfg = GMGConfig(coarse_operator="galerkin", cycle="w", device="auto")
        >>> sol = solve_hybrid_pgd_pcg(td, E_3d, f_glob, fixed_dofs=fixed,
        ...                            preconditioner="gmg", gmg_config=cfg)

    Attributes:
        n_pre_smooth: Number of pre-smoothing damped 3x3 Block-Jacobi sweeps per level.
        n_post_smooth: Number of post-smoothing sweeps (must equal ``n_pre_smooth`` for SPD cycle).
        omega: Upper cap on the smoother damping factor (auto-clamped by power iteration).
        min_coarse_elems: Minimum element count required along an axis to allow coarsening.
        max_levels: Maximum hierarchy depth including the finest level 0.
        max_coarse_dof: Maximum total DOFs allowed for exact sparse direct solve on coarsest level.
        use_warp_kernels: Dispatch smoothing/transfer/matvec via device-resident Warp kernels.
            Defaults to ``False`` on CPU (NumPy C-contiguous path is faster for small grids)
            and enables automatically when ``device`` resolves to ``"cuda:0"``.
        device: Target compute device (``"cpu"``, ``"cuda"``, or ``"auto"``).
        coarse_operator: Coarse-grid operator rule: ``"galerkin"`` (default, exact Level-0-matrix-free
            ``P^T K P`` on Level 1+) or ``"arithmetic"`` (legacy element stiffness averaging).
        cycle: Multigrid cycle schedule: ``"v"`` (default) or ``"w"`` (requires ``coarse_operator="galerkin"``).
        prefer_pardiso_coarse: Use Intel MKL ``PyPARDISO (mtype=2)`` for the coarsest direct solve
            when installed, falling back automatically to ``scipy.sparse.linalg.splu``.
    """

    n_pre_smooth: int = 2
    n_post_smooth: int = 2
    omega: float = 0.6
    min_coarse_elems: int = 2
    max_levels: int = 5
    max_coarse_dof: int = 1200
    use_warp_kernels: bool = False
    device: str = "cpu"
    coarse_operator: Literal["arithmetic", "galerkin"] = "galerkin"
    cycle: Literal["v", "w"] = "v"
    prefer_pardiso_coarse: bool = True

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
        if self.coarse_operator not in ("arithmetic", "galerkin"):
            raise ValueError(
                f"Unsupported coarse_operator={self.coarse_operator!r}; expected 'arithmetic' or 'galerkin'."
            )
        if self.cycle not in ("v", "w"):
            raise ValueError(f"Unsupported cycle={self.cycle!r}; expected 'v' or 'w'.")
        if self.cycle == "w" and self.coarse_operator != "galerkin":
            raise ValueError(
                "W-cycle requires coarse_operator='galerkin' to guarantee SPD symmetry."
            )
        dev = str(self.device).strip().lower()
        valid_cuda_idx = dev.startswith("cuda:") and dev.split(":", 1)[1].isdigit()
        if dev not in ("cpu", "cuda", "auto") and not valid_cuda_idx:
            raise ValueError(
                f"Unsupported GMGConfig device={self.device!r}; expected 'cpu', 'cuda', 'auto', or 'cuda:<idx>'."
            )


@dataclass
class GMGLevel:
    """Single geometric multigrid level container in FP64 (with optional device-resident buffers)."""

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
    galerkin_csr: csr_matrix | None = None
    coarse_factor: DirectSparseFactor | None = None
    coarse_backend: str | None = None
    coarse_active_idx: np.ndarray | None = None
    coarse_d_inv: np.ndarray | None = None
    # Persistent Warp device buffers (populated only when device-resident mode is active)
    wp_e_elem: Any | None = None
    wp_ke_flat: Any | None = None
    wp_csr_indptr: Any | None = None
    wp_csr_indices: Any | None = None
    wp_csr_data: Any | None = None
    wp_b_inv: Any | None = None
    wp_active_mask: Any | None = None
    wp_phi_flat: Any | None = None
    wp_u: Any | None = None
    wp_b: Any | None = None
    wp_r: Any | None = None
    wp_tmp: Any | None = None
    wp_w_acc: Any | None = None
    wp_phi_scratch: Any | None = None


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


def _invert_block_diag_3x3(blocks: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Invert 3x3 nodal stiffness blocks safely with inactive/zero-diagonal sanitization."""
    n_nodes = blocks.shape[0]
    b_work = blocks.copy()
    act_n = active_mask.reshape(n_nodes, 3)
    diag_vals = np.diagonal(b_work, axis1=1, axis2=2)
    max_diag = float(np.max(np.abs(diag_vals))) if diag_vals.size else 1.0
    tol_diag = max(1e-15 * max_diag, 1e-30)
    for c in range(3):
        bad = (~act_n[:, c]) | (np.abs(b_work[:, c, c]) <= tol_diag)
        if np.any(bad):
            b_work[bad, c, :] = 0.0
            b_work[bad, :, c] = 0.0
            b_work[bad, c, c] = 1.0
    try:
        b_inv = np.linalg.inv(b_work)
    except np.linalg.LinAlgError:
        b_inv = np.zeros_like(b_work)
        for c in range(3):
            dc = b_work[:, c, c]
            b_inv[:, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)
    bad_blk = ~np.all(np.isfinite(b_inv), axis=(1, 2))
    if np.any(bad_blk):
        b_inv[bad_blk] = 0.0
        for c in range(3):
            dc = b_work[bad_blk, c, c]
            b_inv[bad_blk, c, c] = np.where(np.abs(dc) > tol_diag, 1.0 / dc, 1.0)
    return np.ascontiguousarray(b_inv, dtype=np.float64)


def _build_safe_block_jacobi_inv(
    solver: CHiDeNNTDSolver3D,
    e_3d: np.ndarray,
    active_mask: np.ndarray,
    phi_flat: np.ndarray | None,
) -> np.ndarray:
    """Compute safeguarded 3x3 nodal Block-Jacobi inverse ``B_inv`` for matrix-free ``A_l``."""
    blocks = solver.block_diag_stiffness(e_3d).copy()
    if phi_flat is not None:
        phi_n = phi_flat.reshape(solver.n_nodes, 3)
        blocks = blocks * (phi_n[:, :, None] * phi_n[:, None, :])
    return _invert_block_diag_3x3(blocks, active_mask)


def _build_safe_block_jacobi_inv_from_csr(
    a_csr: csr_matrix,
    n_nodes: int,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Extract and invert 3x3 nodal stiffness blocks directly from a Galerkin CSR matrix."""
    coo = a_csr.tocoo()
    same_node = (coo.row // 3) == (coo.col // 3)
    blocks = np.zeros((n_nodes, 3, 3), dtype=np.float64)
    if np.any(same_node):
        r_s = coo.row[same_node]
        c_s = coo.col[same_node]
        v_s = coo.data[same_node]
        np.add.at(blocks, (r_s // 3, r_s % 3, c_s % 3), v_s)
    return _invert_block_diag_3x3(blocks, active_mask)


def _cleanup_and_mask_galerkin_csr(
    a_raw: csr_matrix,
    active_in: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Symmetrize, apply active mask ``M A M``, and prune numerically dead diagonal DOFs."""
    act = np.asarray(active_in, dtype=bool).copy()
    m_mat = diags(act.astype(np.float64), format="csr", dtype=np.float64)
    a_c = (m_mat @ a_raw @ m_mat).tocsr()
    a_c = 0.5 * (a_c + a_c.T)
    a_c.sum_duplicates()
    a_c.eliminate_zeros()
    diag_vals = np.asarray(a_c.diagonal(), dtype=np.float64)
    max_diag = float(np.max(np.abs(diag_vals[act]))) if np.any(act) else 0.0
    tol_diag = max(1e-15 * max_diag, 1e-30)
    dead = act & ((~np.isfinite(diag_vals)) | (diag_vals <= tol_diag))
    if np.any(dead):
        act[dead] = False
        m_mat2 = diags(act.astype(np.float64), format="csr", dtype=np.float64)
        a_c = (m_mat2 @ a_c @ m_mat2).tocsr()
        a_c = 0.5 * (a_c + a_c.T)
        a_c.sum_duplicates()
        a_c.eliminate_zeros()
    a_c.sort_indices()
    return a_c, act


def _build_galerkin_level1_csr(
    solver_f: CHiDeNNTDSolver3D,
    e_f: np.ndarray,
    active_0: np.ndarray,
    phi_0: np.ndarray | None,
    solver_c: CHiDeNNTDSolver3D,
    coarsen_axes: tuple[bool, bool, bool],
    active_1_in: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble exact Level-1 Galerkin operator ``M_1 P_0^T A_0 P_0 M_1`` WITHOUT building ``K_0``."""
    assert solver_f._ke_h8_24 is not None and solver_c._edofs_h8 is not None
    ke_unit = np.asarray(solver_f._ke_h8_24, dtype=np.float64)
    cx, cy, cz = bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2])

    p_1d_sub: dict[bool, list[np.ndarray]] = {
        False: [np.eye(2, dtype=np.float64)],
        True: [
            np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float64),
            np.array([[0.5, 0.5], [0.0, 1.0]], dtype=np.float64),
        ],
    }
    px_list, py_list, pz_list = p_1d_sub[cx], p_1d_sub[cy], p_1d_sub[cz]

    w_0 = (
        np.where(active_0, phi_0, 0.0).astype(np.float64)
        if phi_0 is not None
        else active_0.astype(np.float64)
    )
    e_3d = np.asarray(e_f, dtype=np.float64).reshape(solver_f.nx, solver_f.ny, solver_f.nz)

    nxc, nyc, nzc = solver_c.nx, solver_c.ny, solver_c.nz
    n_coarse_elems = solver_c.n_elems
    ex_grid, ey_grid, ez_grid = np.meshgrid(
        np.arange(nxc, dtype=np.int64),
        np.arange(nyc, dtype=np.int64),
        np.arange(nzc, dtype=np.int64),
        indexing="ij",
    )
    ex_c = ex_grid.ravel()
    ey_c = ey_grid.ravel()
    ez_c = ez_grid.ravel()

    nny_f = solver_f.nny
    nnz_f = solver_f.nnz
    nyz_f = nny_f * nnz_f

    ke_macro = np.zeros((n_coarse_elems, 24, 24), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    fine_dofs = np.empty((n_coarse_elems, 24), dtype=np.int64)

    for sx, px_s in enumerate(px_list):
        ex_f = (2 * ex_c + sx) if cx else ex_c
        for sy, py_s in enumerate(py_list):
            ey_f = (2 * ey_c + sy) if cy else ey_c
            for sz, pz_s in enumerate(pz_list):
                ez_f = (2 * ez_c + sz) if cz else ez_c
                p_scalar = np.kron(np.kron(px_s, py_s), pz_s)
                p_loc = np.kron(p_scalar, eye3)
                k_child = p_loc.T @ ke_unit @ p_loc
                e_child = e_3d[ex_f, ey_f, ez_f]

                for lx in range(2):
                    for ly in range(2):
                        for lz in range(2):
                            loc_n = 4 * lx + 2 * ly + lz
                            fnid = (ex_f + lx) * nyz_f + (ey_f + ly) * nnz_f + (ez_f + lz)
                            fine_dofs[:, 3 * loc_n + 0] = 3 * fnid + 0
                            fine_dofs[:, 3 * loc_n + 1] = 3 * fnid + 1
                            fine_dofs[:, 3 * loc_n + 2] = 3 * fnid + 2

                w_child = w_0[fine_dofs]
                interior = np.all(w_child == 1.0, axis=1)
                if np.any(interior):
                    ke_macro[interior] += e_child[interior, None, None] * k_child[None, :, :]
                bnd = ~interior
                if np.any(bnd):
                    p_eff = w_child[bnd, :, None] * p_loc[None, :, :]
                    k_eff = np.matmul(np.matmul(p_eff.swapaxes(1, 2), ke_unit), p_eff)
                    ke_macro[bnd] += e_child[bnd, None, None] * k_eff

    edofs_c = solver_c._edofs_h8
    rows = np.repeat(edofs_c, 24, axis=1).ravel()
    cols = np.tile(edofs_c, (1, 24)).ravel()
    vals = ke_macro.ravel()
    n_dof_c = 3 * solver_c.n_nodes
    a_raw = csr_matrix((vals, (rows, cols)), shape=(n_dof_c, n_dof_c), dtype=np.float64)
    return _cleanup_and_mask_galerkin_csr(a_raw, active_1_in)


def _build_1d_prolong_csr(nc: int, coarsen: bool) -> csr_matrix:
    """Build 1D linear prolongation CSR matrix of shape ``(nf, nc)``."""
    if not coarsen:
        return sp_eye(nc, format="csr", dtype=np.float64)
    nf = 2 * nc - 1
    even_r = np.arange(0, nf, 2, dtype=np.int64)
    even_c = np.arange(nc, dtype=np.int64)
    odd_r = np.arange(1, nf, 2, dtype=np.int64)
    odd_c0 = np.arange(nc - 1, dtype=np.int64)
    odd_c1 = odd_c0 + 1
    rows = np.concatenate([even_r, odd_r, odd_r])
    cols = np.concatenate([even_c, odd_c0, odd_c1])
    vals = np.concatenate([
        np.ones(nc, dtype=np.float64),
        np.full(nc - 1, 0.5, dtype=np.float64),
        np.full(nc - 1, 0.5, dtype=np.float64),
    ])
    return csr_matrix((vals, (rows, cols)), shape=(nf, nc), dtype=np.float64)


def _build_prolong_sparse_matrix(
    ncx: int,
    ncy: int,
    ncz: int,
    coarsen_axes: tuple[bool, bool, bool],
) -> csr_matrix:
    """Build exact 3D vector prolongation CSR matrix ``P_l`` matching :func:`prolong_3d_numpy`."""
    px = _build_1d_prolong_csr(ncx, bool(coarsen_axes[0]))
    py = _build_1d_prolong_csr(ncy, bool(coarsen_axes[1]))
    pz = _build_1d_prolong_csr(ncz, bool(coarsen_axes[2]))
    return sp_kron(
        sp_kron(sp_kron(px, py, format="csr"), pz, format="csr"),
        sp_eye(3, dtype=np.float64, format="csr"),
        format="csr",
    )


def _assemble_coarse_active_csc(
    solver: CHiDeNNTDSolver3D,
    e_3d: np.ndarray,
    active_mask: np.ndarray,
    phi_flat: np.ndarray | None,
) -> tuple[csc_matrix, np.ndarray]:
    """Assemble exact tiny sparse CSC operator on active DOFs for the coarsest H8 level."""
    assert solver._ke_h8_24 is not None and solver._edofs_h8 is not None
    edofs = solver._edofs_h8
    ke = solver._ke_h8_24
    e_flat = np.asarray(e_3d, dtype=np.float64).ravel()
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = (e_flat[:, None, None] * ke[None, :, :]).ravel()
    n_dof = 3 * solver.n_nodes
    k_csc = csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof), dtype=np.float64)
    if phi_flat is not None:
        p_mat = diags(phi_flat, format="csc", dtype=np.float64)
        k_csc = (p_mat @ k_csc @ p_mat).tocsc()
    act_idx = np.flatnonzero(active_mask)
    a_sub = k_csc[act_idx][:, act_idx].tocsc()
    a_sub = 0.5 * (a_sub + a_sub.T).tocsc()
    return a_sub, act_idx


class GeometricMultigridPreconditioner3D:
    """Symmetric SPD Hybrid Matrix-Free 3D Geometric Multigrid (GMG) preconditioner (FP64).

    Level 0 stays completely matrix-free (zero 3D ``K_0`` assembly) using implicit ``(i,j,k)``
    node-centric gather on Warp CPU/CUDA. Level 1+ supports exact Galerkin ``P^T K P``
    (default, with optional ``cycle="w"``) or legacy arithmetic averaging, with equilibrated
    ``PyPARDISO (mtype=2)`` coarsest-level direct solve (auto fallback to ``scipy.sparse.linalg.splu``).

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

        # p-Multigrid: when Level 0 is p=2 C-HiDeNN, smooth on p=2 and hand residual to p=1 H8 GMG
        self.is_p_multigrid: bool = bool(any(solver.use_chidenn_axes))
        self._p_fine_level: GMGLevel | None = None
        if self.is_p_multigrid:
            self.effective_coarse_operator: Literal["arithmetic", "galerkin"] = cfg.coarse_operator
            e0_p = np.ascontiguousarray(E_3d, dtype=np.float64).reshape(solver.nx, solver.ny, solver.nz)
            if phi_3d is not None:
                phi_p_flat: np.ndarray | None = np.ascontiguousarray(phi_3d, dtype=np.float64).ravel()
                act_p = phi_p_flat > 0.0
            else:
                phi_p_flat = None
                if fixed_mask is None:
                    act_p = np.ones(3 * solver.n_nodes, dtype=bool)
                else:
                    act_p = ~np.ascontiguousarray(fixed_mask, dtype=bool).ravel()
            b_inv_p = _build_safe_block_jacobi_inv(solver, e0_p, act_p, phi_p_flat)
            p_lvl = GMGLevel(
                level=0,
                nx=int(solver.nx),
                ny=int(solver.ny),
                nz=int(solver.nz),
                nnx=int(solver.nnx),
                nny=int(solver.nny),
                nnz=int(solver.nnz),
                solver=solver,
                E_3d=e0_p,
                active_mask=act_p,
                phi_flat=phi_p_flat,
                b_inv=b_inv_p,
                omega_eff=float(cfg.omega),
                coarsen_axes=None,
                galerkin_csr=None,
            )
            p_lvl.omega_eff = self._estimate_safe_omega(p_lvl)
            self._p_fine_level = p_lvl
            h_solver = CHiDeNNTDSolver3D(
                nx=solver.nx,
                ny=solver.ny,
                nz=solver.nz,
                Lx=solver.Lx,
                Ly=solver.Ly,
                Lz=solver.Lz,
                E0=solver.E0,
                nu=solver.nu,
                use_chidenn=False,
                hex_formulation=("b_bar" if getattr(solver, "reduced_volumetric", False) else "standard"),
            )
        elif cfg.coarse_operator == "galerkin" and solver._ke_h8_24 is None:
            if cfg.cycle == "w":
                raise ValueError("W-cycle requires H8 Galerkin coarse operators (use_chidenn=False).")
            self.effective_coarse_operator = "arithmetic"
            h_solver = solver
        else:
            self.effective_coarse_operator = cfg.coarse_operator
            h_solver = solver

        e0 = np.ascontiguousarray(E_3d, dtype=np.float64).reshape(h_solver.nx, h_solver.ny, h_solver.nz)
        if phi_3d is not None:
            phi_4d_cur: np.ndarray | None = np.ascontiguousarray(phi_3d, dtype=np.float64).reshape(
                h_solver.nnx, h_solver.nny, h_solver.nnz, 3
            )
            fixed_4d_cur: np.ndarray | None = None
        else:
            phi_4d_cur = None
            if fixed_mask is None:
                fixed_4d_cur = np.zeros((h_solver.nnx, h_solver.nny, h_solver.nnz, 3), dtype=bool)
            else:
                fixed_4d_cur = np.ascontiguousarray(fixed_mask, dtype=bool).reshape(
                    h_solver.nnx, h_solver.nny, h_solver.nnz, 3
                )

        self.levels: list[GMGLevel] = []
        cur_solver = h_solver
        cur_e = e0
        prev_lvl: GMGLevel | None = None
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

            galerkin_csr: csr_matrix | None = None
            if lv >= 1 and self.effective_coarse_operator == "galerkin":
                assert prev_lvl is not None and prev_lvl.coarsen_axes is not None
                if lv == 1:
                    galerkin_csr, act_mask = _build_galerkin_level1_csr(
                        prev_lvl.solver,
                        prev_lvl.E_3d,
                        prev_lvl.active_mask,
                        prev_lvl.phi_flat,
                        cur_solver,
                        prev_lvl.coarsen_axes,
                        act_mask,
                    )
                else:
                    assert prev_lvl.galerkin_csr is not None
                    p_l = _build_prolong_sparse_matrix(nnx, nny, nnz, prev_lvl.coarsen_axes)
                    a_raw = (p_l.T @ prev_lvl.galerkin_csr @ p_l).tocsr()
                    galerkin_csr, act_mask = _cleanup_and_mask_galerkin_csr(a_raw, act_mask)

            if galerkin_csr is not None:
                b_inv = _build_safe_block_jacobi_inv_from_csr(galerkin_csr, cur_solver.n_nodes, act_mask)
            else:
                b_inv = _build_safe_block_jacobi_inv(cur_solver, cur_e, act_mask, phi_flat_cur)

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
                omega_eff=float(cfg.omega),
                coarsen_axes=coarsen_axes,
                galerkin_csr=galerkin_csr,
            )
            # Estimate safe damping AFTER galerkin_csr is attached so operator matches exact level matrix.
            lvl.omega_eff = self._estimate_safe_omega(lvl)
            self.levels.append(lvl)
            prev_lvl = lvl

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

        # Factorize the coarsest level directly when small, constrained (>= 6 fixed DOFs), and SPD.
        last = self.levels[-1]
        n_dof_last = 3 * last.solver.n_nodes
        n_act_last = int(np.sum(last.active_mask))
        if (
            n_act_last > 0
            and (n_dof_last - n_act_last) >= 6
            and n_dof_last <= cfg.max_coarse_dof
            and (last.galerkin_csr is not None or last.solver._ke_h8_24 is not None)
        ):
            if last.galerkin_csr is not None:
                act_idx = np.flatnonzero(last.active_mask)
                a_sub = last.galerkin_csr[act_idx][:, act_idx].tocsc()
            else:
                a_sub, act_idx = _assemble_coarse_active_csc(
                    last.solver, last.E_3d, last.active_mask, last.phi_flat
                )
            diag_a = np.asarray(a_sub.diagonal(), dtype=np.float64)
            if np.all(np.isfinite(diag_a)) and np.all(diag_a > 0.0):
                d_inv = 1.0 / np.sqrt(diag_a)
                d_mat = diags(d_inv, format="csc", dtype=np.float64)
                a_eq = (d_mat @ a_sub @ d_mat).tocsc()
                try:
                    fac = factorize_sparse(
                        a_eq,
                        matrix_type="spd",
                        prefer_pardiso=cfg.prefer_pardiso_coarse,
                    )
                except RuntimeError:
                    fac = None

                if fac is not None:
                    spd_ok = True
                    if fac.backend == "scipy_splu" and fac._scipy_lu is not None:
                        u_diag = np.abs(fac._scipy_lu.U.diagonal())
                        u_max = float(np.max(u_diag)) if u_diag.size else 0.0
                        if not (
                            u_max > 0.0
                            and np.all(np.isfinite(u_diag))
                            and float(np.min(u_diag)) > 1e-10 * u_max
                        ):
                            spd_ok = False
                    if spd_ok:
                        idx_chk = np.arange(n_act_last, dtype=np.float64)
                        b_chk = np.cos(1.0 + idx_chk) + 0.5 * np.sin(2.0 * idx_chk)
                        b_nrm = float(np.linalg.norm(b_chk))
                        try:
                            x_chk = fac.solve(b_chk)
                            x_nrm = float(np.linalg.norm(x_chk))
                            res_chk = float(np.linalg.norm(a_eq @ x_chk - b_chk)) / max(b_nrm, 1e-30)
                            bx = float(b_chk @ x_chk)
                            if not (
                                np.all(np.isfinite(x_chk))
                                and bx > 0.0
                                and res_chk < 1e-8
                                and (x_nrm / max(b_nrm, 1e-30)) < 1e10
                            ):
                                spd_ok = False
                        except (RuntimeError, ValueError):
                            spd_ok = False

                    if spd_ok:
                        last.coarse_factor = fac
                        last.coarse_backend = fac.backend
                        last.coarse_active_idx = act_idx
                        last.coarse_d_inv = d_inv
                    else:
                        fac.free_memory()

        self._device_resident: bool = False
        if self.use_warp and self.levels[0].solver._ke_h8_24 is not None:
            self._init_warp_buffers()

    def _init_warp_buffers(self) -> None:
        """Allocate persistent Warp device buffers across all levels (zero per-level H2D/D2H)."""
        dev = self.active_device
        for lv in self.levels:
            n_dof = 3 * lv.solver.n_nodes
            lv.wp_b_inv = wp.array(
                np.ascontiguousarray(lv.b_inv.ravel(), dtype=np.float64), dtype=wp.float64, device=dev
            )
            lv.wp_active_mask = wp.array(
                np.ascontiguousarray(lv.active_mask.astype(np.int32)), dtype=wp.int32, device=dev
            )
            lv.wp_u = wp.zeros(n_dof, dtype=wp.float64, device=dev)
            lv.wp_b = wp.zeros(n_dof, dtype=wp.float64, device=dev)
            lv.wp_r = wp.zeros(n_dof, dtype=wp.float64, device=dev)
            lv.wp_tmp = wp.zeros(n_dof, dtype=wp.float64, device=dev)
            if lv.level >= 1 and self.config.cycle == "w":
                lv.wp_w_acc = wp.zeros(n_dof, dtype=wp.float64, device=dev)

            if lv.galerkin_csr is not None:
                csr = lv.galerkin_csr
                if int(csr.indptr[-1]) > np.iinfo(np.int32).max:
                    self._device_resident = False
                    return
                lv.wp_csr_indptr = wp.array(
                    np.ascontiguousarray(csr.indptr, dtype=np.int32), dtype=wp.int32, device=dev
                )
                lv.wp_csr_indices = wp.array(
                    np.ascontiguousarray(csr.indices, dtype=np.int32), dtype=wp.int32, device=dev
                )
                lv.wp_csr_data = wp.array(
                    np.ascontiguousarray(csr.data, dtype=np.float64), dtype=wp.float64, device=dev
                )
            elif lv.solver._ke_h8_24 is not None:
                lv.wp_e_elem = wp.array(
                    np.ascontiguousarray(lv.E_3d.ravel(), dtype=np.float64), dtype=wp.float64, device=dev
                )
                lv.wp_ke_flat = wp.array(
                    np.ascontiguousarray(lv.solver._ke_h8_24.ravel(), dtype=np.float64),
                    dtype=wp.float64,
                    device=dev,
                )
                if lv.phi_flat is not None:
                    lv.wp_phi_flat = wp.array(
                        np.ascontiguousarray(lv.phi_flat, dtype=np.float64), dtype=wp.float64, device=dev
                    )
                    lv.wp_phi_scratch = wp.zeros(n_dof, dtype=wp.float64, device=dev)
                else:
                    lv.wp_phi_flat = wp.zeros(1, dtype=wp.float64, device=dev)
        self._device_resident = True

    def _matvec_level(self, lvl: GMGLevel, v: np.ndarray) -> np.ndarray:
        """Apply exact level operator ``A_l v`` on host (Galerkin CSR or matrix-free H8 gather)."""
        if lvl.galerkin_csr is not None:
            out = np.asarray(lvl.galerkin_csr @ v, dtype=np.float64).ravel()
            out[~lvl.active_mask] = 0.0
            return out
        v_in = v * lvl.phi_flat if lvl.phi_flat is not None else v
        if self.use_warp and lvl.solver._ke_h8_24 is not None:
            out = h8_matvec_gather_warp(
                v_in,
                lvl.E_3d.ravel(),
                lvl.solver._ke_h8_24,
                lvl.nx,
                lvl.ny,
                lvl.nz,
                device=self.active_device,
            )
        else:
            out = lvl.solver.matvec(lvl.E_3d, v_in).ravel()
        if lvl.phi_flat is not None:
            out = out * lvl.phi_flat
        out[~lvl.active_mask] = 0.0
        return out

    def _matvec_level_warp(self, lvl: GMGLevel, wp_x: Any, wp_out: Any) -> None:
        """Apply exact level operator ``wp_out = A_l wp_x`` purely on Warp device."""
        dev = self.active_device
        n_dof = 3 * lvl.solver.n_nodes
        if lvl.wp_csr_indptr is not None:
            wp.launch(
                _gmg_csr_matvec_kernel,
                dim=n_dof,
                inputs=[lvl.wp_csr_indptr, lvl.wp_csr_indices, lvl.wp_csr_data, wp_x, wp_out],
                device=dev,
            )
            wp.launch(
                _gmg_scale_mask_kernel,
                dim=n_dof,
                inputs=[wp_out, lvl.wp_csr_data, lvl.wp_active_mask, wp_out, 0],
                device=dev,
            )
            return

        if lvl.phi_flat is not None and lvl.wp_phi_scratch is not None:
            wp.launch(
                _gmg_scale_mask_kernel,
                dim=n_dof,
                inputs=[wp_x, lvl.wp_phi_flat, lvl.wp_active_mask, lvl.wp_phi_scratch, 1],
                device=dev,
            )
            wp.launch(
                _gmg_h8_matvec_gather_kernel,
                dim=lvl.solver.n_nodes,
                inputs=[
                    lvl.wp_phi_scratch,
                    lvl.wp_e_elem,
                    lvl.wp_ke_flat,
                    wp_out,
                    lvl.nx,
                    lvl.ny,
                    lvl.nz,
                ],
                device=dev,
            )
            wp.launch(
                _gmg_scale_mask_kernel,
                dim=n_dof,
                inputs=[wp_out, lvl.wp_phi_flat, lvl.wp_active_mask, wp_out, 1],
                device=dev,
            )
        else:
            wp.launch(
                _gmg_h8_matvec_gather_kernel,
                dim=lvl.solver.n_nodes,
                inputs=[wp_x, lvl.wp_e_elem, lvl.wp_ke_flat, wp_out, lvl.nx, lvl.ny, lvl.nz],
                device=dev,
            )
            wp.launch(
                _gmg_scale_mask_kernel,
                dim=n_dof,
                inputs=[wp_out, lvl.wp_phi_flat, lvl.wp_active_mask, wp_out, 0],
                device=dev,
            )

    def _smooth_step(self, lvl: GMGLevel, u: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Apply one damped 3x3 Block-Jacobi smoothing step on ``lvl``."""
        if self.use_warp:
            return damped_block_jacobi_step_warp(
                u, r, lvl.b_inv, lvl.active_mask, lvl.omega_eff, device=self.active_device
            )
        z = np.matmul(lvl.b_inv, r.reshape(lvl.solver.n_nodes, 3, 1)).ravel()
        out = u + lvl.omega_eff * z
        out[~lvl.active_mask] = 0.0
        return out

    def _estimate_safe_omega(self, lvl: GMGLevel) -> float:
        """Estimate ``omega_eff`` via 12 deterministic power iterations using A-Rayleigh quotient.

        Computes ``rho_A(v) = (A v)^T B^{-1} (A v) / (v^T A v)`` against the exact level
        operator (Level 0 matrix-free or Level 1+ Galerkin CSR), guaranteeing SPD damping
        even under extreme SIMP contrast (``1e-9``) or ``+ITD`` tiny-``phi`` layers.
        """
        n_dof = 3 * lvl.solver.n_nodes
        if not np.any(lvl.active_mask):
            return float(self.config.omega)
        idx = np.arange(n_dof, dtype=np.float64)
        b_diag_inv = np.maximum(np.diagonal(lvl.b_inv, axis1=1, axis2=2).ravel(), 0.0)
        v = np.sqrt(b_diag_inv) * (np.cos(1.0 + idx) + 0.5 * np.sin(2.0 * idx))
        v[~lvl.active_mask] = 0.0
        v_norm = float(np.linalg.norm(v))
        if not np.isfinite(v_norm) or v_norm <= 1e-30:
            return float(self.config.omega)
        v /= v_norm

        lam_max = 0.0
        for _ in range(12):
            av = self._matvec_level(lvl, v)
            w = np.matmul(lvl.b_inv, av.reshape(lvl.solver.n_nodes, 3, 1)).ravel()
            w[~lvl.active_mask] = 0.0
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

    def _cycle_numpy(self, level_idx: int, rhs: np.ndarray) -> np.ndarray:
        """Apply one symmetric SPD V- or W-cycle on host in strict FP64."""
        lvl = self.levels[level_idx]
        b = rhs.copy()
        b[~lvl.active_mask] = 0.0
        if not np.any(lvl.active_mask):
            return np.zeros_like(b)

        # Coarsest level: exact equilibrated direct solve if available, else symmetric smoothing
        if level_idx == len(self.levels) - 1 or lvl.coarsen_axes is None:
            if lvl.coarse_factor is not None and lvl.coarse_active_idx is not None and lvl.coarse_d_inv is not None:
                u = np.zeros_like(b)
                d_inv = lvl.coarse_d_inv
                u[lvl.coarse_active_idx] = d_inv * lvl.coarse_factor.solve(d_inv * b[lvl.coarse_active_idx])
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

        # Exact adjoint restriction -> recursive coarse solve (V or W) -> prolongation
        res_f = b - self._matvec_level(lvl, u)
        res_c = self._restrict(res_f, lvl)
        next_idx = level_idx + 1
        next_lvl = self.levels[next_idx]
        e_c = self._cycle_numpy(next_idx, res_c)
        if self.config.cycle == "w" and not (
            next_idx == len(self.levels) - 1 and next_lvl.coarse_factor is not None
        ):
            res_c2 = res_c - self._matvec_level(next_lvl, e_c)
            e_c = e_c + self._cycle_numpy(next_idx, res_c2)
        e_f = self._prolong(e_c, next_lvl, lvl.coarsen_axes)
        e_f[~lvl.active_mask] = 0.0
        u = u + e_f

        # Post-smoothing
        for _ in range(self.config.n_post_smooth):
            res = b - self._matvec_level(lvl, u)
            u = self._smooth_step(lvl, u, res)
        u[~lvl.active_mask] = 0.0
        return u

    def _cycle_warp(self, level_idx: int) -> None:
        """Apply one symmetric SPD V- or W-cycle using persistent device-resident Warp buffers."""
        dev = self.active_device
        lvl = self.levels[level_idx]
        n_dof = 3 * lvl.solver.n_nodes

        # Coarsest level: tiny host direct solve (when available), else device-resident smoothing
        if level_idx == len(self.levels) - 1 or lvl.coarsen_axes is None:
            if lvl.coarse_factor is not None and lvl.coarse_active_idx is not None and lvl.coarse_d_inv is not None:
                b_c = lvl.wp_b.numpy()
                u_c = np.zeros_like(b_c)
                d_inv = lvl.coarse_d_inv
                u_c[lvl.coarse_active_idx] = d_inv * lvl.coarse_factor.solve(d_inv * b_c[lvl.coarse_active_idx])
                lvl.wp_u.assign(np.ascontiguousarray(u_c, dtype=np.float64))
                return
            lvl.wp_u.zero_()
            n_tot = self.config.n_pre_smooth + self.config.n_post_smooth
            for _ in range(n_tot):
                self._matvec_level_warp(lvl, lvl.wp_u, lvl.wp_tmp)
                wp.launch(
                    _gmg_residual_mask_kernel,
                    dim=n_dof,
                    inputs=[lvl.wp_b, lvl.wp_tmp, lvl.wp_active_mask, lvl.wp_r],
                    device=dev,
                )
                wp.launch(
                    _gmg_damped_block_jacobi_kernel,
                    dim=lvl.solver.n_nodes,
                    inputs=[lvl.wp_u, lvl.wp_r, lvl.wp_b_inv, lvl.wp_active_mask, lvl.wp_tmp, lvl.omega_eff],
                    device=dev,
                )
                wp.copy(lvl.wp_u, lvl.wp_tmp)
            return

        # Pre-smoothing (starts from u = 0)
        lvl.wp_u.zero_()
        for _ in range(self.config.n_pre_smooth):
            self._matvec_level_warp(lvl, lvl.wp_u, lvl.wp_tmp)
            wp.launch(
                _gmg_residual_mask_kernel,
                dim=n_dof,
                inputs=[lvl.wp_b, lvl.wp_tmp, lvl.wp_active_mask, lvl.wp_r],
                device=dev,
            )
            wp.launch(
                _gmg_damped_block_jacobi_kernel,
                dim=lvl.solver.n_nodes,
                inputs=[lvl.wp_u, lvl.wp_r, lvl.wp_b_inv, lvl.wp_active_mask, lvl.wp_tmp, lvl.omega_eff],
                device=dev,
            )
            wp.copy(lvl.wp_u, lvl.wp_tmp)

        # Residual -> restrict directly into next level's wp_b
        self._matvec_level_warp(lvl, lvl.wp_u, lvl.wp_tmp)
        wp.launch(
            _gmg_residual_mask_kernel,
            dim=n_dof,
            inputs=[lvl.wp_b, lvl.wp_tmp, lvl.wp_active_mask, lvl.wp_r],
            device=dev,
        )
        next_idx = level_idx + 1
        next_lvl = self.levels[next_idx]
        cx_f, cy_f, cz_f = (int(lvl.coarsen_axes[0]), int(lvl.coarsen_axes[1]), int(lvl.coarsen_axes[2]))
        wp.launch(
            _gmg_restrict_3d_kernel,
            dim=next_lvl.solver.n_nodes,
            inputs=[
                lvl.wp_r,
                next_lvl.wp_b,
                next_lvl.nnx,
                next_lvl.nny,
                next_lvl.nnz,
                lvl.nnx,
                lvl.nny,
                lvl.nnz,
                cx_f,
                cy_f,
                cz_f,
            ],
            device=dev,
        )

        # Recursive coarse solve (V or W). Parent owns next_lvl.wp_w_acc exclusively.
        self._cycle_warp(next_idx)
        if self.config.cycle == "w" and not (
            next_idx == len(self.levels) - 1 and next_lvl.coarse_factor is not None
        ):
            n_dof_c = 3 * next_lvl.solver.n_nodes
            wp.copy(next_lvl.wp_w_acc, next_lvl.wp_u)
            self._matvec_level_warp(next_lvl, next_lvl.wp_w_acc, next_lvl.wp_tmp)
            wp.launch(
                _gmg_residual_mask_kernel,
                dim=n_dof_c,
                inputs=[next_lvl.wp_b, next_lvl.wp_tmp, next_lvl.wp_active_mask, next_lvl.wp_b],
                device=dev,
            )
            self._cycle_warp(next_idx)
            wp.launch(
                _gmg_axpy_mask_kernel,
                dim=n_dof_c,
                inputs=[next_lvl.wp_u, next_lvl.wp_w_acc, next_lvl.wp_active_mask, 1.0],
                device=dev,
            )

        # Prolong-add directly into lvl.wp_u
        wp.launch(
            _gmg_prolong_add_3d_kernel,
            dim=lvl.solver.n_nodes,
            inputs=[
                next_lvl.wp_u,
                lvl.wp_u,
                lvl.wp_active_mask,
                next_lvl.nnx,
                next_lvl.nny,
                next_lvl.nnz,
                lvl.nnx,
                lvl.nny,
                lvl.nnz,
                cx_f,
                cy_f,
                cz_f,
            ],
            device=dev,
        )

        # Post-smoothing
        for _ in range(self.config.n_post_smooth):
            self._matvec_level_warp(lvl, lvl.wp_u, lvl.wp_tmp)
            wp.launch(
                _gmg_residual_mask_kernel,
                dim=n_dof,
                inputs=[lvl.wp_b, lvl.wp_tmp, lvl.wp_active_mask, lvl.wp_r],
                device=dev,
            )
            wp.launch(
                _gmg_damped_block_jacobi_kernel,
                dim=lvl.solver.n_nodes,
                inputs=[lvl.wp_u, lvl.wp_r, lvl.wp_b_inv, lvl.wp_active_mask, lvl.wp_tmp, lvl.omega_eff],
                device=dev,
            )
            wp.copy(lvl.wp_u, lvl.wp_tmp)

    def _apply_h_gmg(self, r_arr: np.ndarray) -> np.ndarray:
        """Apply the internal ``h``-GMG V/W-cycle hierarchy on ``self.levels``."""
        if self._device_resident:
            lvl0 = self.levels[0]
            if not np.any(lvl0.active_mask):
                return np.zeros_like(r_arr)
            lvl0.wp_b.assign(r_arr)
            wp.launch(
                _gmg_scale_mask_kernel,
                dim=r_arr.size,
                inputs=[lvl0.wp_b, lvl0.wp_b, lvl0.wp_active_mask, lvl0.wp_b, 0],
                device=self.active_device,
            )
            self._cycle_warp(0)
            return lvl0.wp_u.numpy()
        return self._cycle_numpy(0, r_arr)

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply one symmetric SPD GMG (or ``p``-Multigrid ``p=2 -> p=1 GMG``) cycle to ``r``."""
        r_arr = np.ascontiguousarray(r, dtype=np.float64).ravel()
        if self.is_p_multigrid and self._p_fine_level is not None:
            p_lvl = self._p_fine_level
            b = r_arr.copy()
            b[~p_lvl.active_mask] = 0.0
            if not np.any(p_lvl.active_mask):
                return np.zeros_like(b)
            # Symmetric SPD p-Multigrid: pre-smooth (p=2) -> p=1 H8 GMG -> post-smooth (p=2)
            u = np.zeros_like(b)
            for _ in range(self.config.n_pre_smooth):
                res = b - self._matvec_level(p_lvl, u)
                u = self._smooth_step(p_lvl, u, res)
            res_p = b - self._matvec_level(p_lvl, u)
            e_p1 = self._apply_h_gmg(res_p)
            e_p1[~p_lvl.active_mask] = 0.0
            u = u + e_p1
            for _ in range(self.config.n_post_smooth):
                res = b - self._matvec_level(p_lvl, u)
                u = self._smooth_step(p_lvl, u, res)
            u[~p_lvl.active_mask] = 0.0
            return u
        return self._apply_h_gmg(r_arr)

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Callable alias for :meth:`apply`."""
        return self.apply(r)

    def close(self) -> None:
        """Release any native coarsest-level PyPARDISO memory deterministically."""
        if sys.is_finalizing():
            return
        for lv in getattr(self, "levels", ()):
            if lv.coarse_factor is not None:
                lv.coarse_factor.free_memory()
                lv.coarse_factor = None

    def __del__(self) -> None:
        self.close()

    def level_summary(self) -> list[dict[str, Any]]:
        """Return diagnostic summary for every level in the GMG hierarchy."""
        rows: list[dict[str, Any]] = []
        if self.is_p_multigrid and self._p_fine_level is not None:
            pl = self._p_fine_level
            rows.append(
                {
                    "level": -1,
                    "grid": f"{pl.nx}x{pl.ny}x{pl.nz} (p=2 C-HiDeNN)",
                    "n_dof": int(3 * pl.solver.n_nodes),
                    "n_active": int(np.sum(pl.active_mask)),
                    "omega_eff": round(float(pl.omega_eff), 4),
                    "coarsen_axes": None,
                    "direct_coarse": False,
                    "coarse_operator": "p_multigrid",
                    "coarse_backend": "none",
                    "cycle": self.config.cycle,
                    "is_p_multigrid": True,
                }
            )
        rows.extend(
            {
                "level": lv.level,
                "grid": f"{lv.nx}x{lv.ny}x{lv.nz}",
                "n_dof": int(3 * lv.solver.n_nodes),
                "n_active": int(np.sum(lv.active_mask)),
                "omega_eff": round(float(lv.omega_eff), 4),
                "coarsen_axes": lv.coarsen_axes,
                "direct_coarse": lv.coarse_factor is not None,
                "coarse_operator": "matrix_free" if lv.level == 0 else self.effective_coarse_operator,
                "coarse_backend": lv.coarse_backend,
                "cycle": self.config.cycle,
                "is_p_multigrid": self.is_p_multigrid,
            }
            for lv in self.levels
        )
        return rows
