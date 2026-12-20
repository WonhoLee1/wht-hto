"""1D-Separated Node Morphing (r-Adaptivity) & Matrix-Free PGD/ALS Bridge for C-HiDeNN-TD.

In 1D-separated C-HiDeNN-TD / INN-TD, the 3D domain is a tensor product of 1D nodal
coordinate vectors `(xs, ys, zs)`. Smoothly morphing those 1D coordinates preserves exact
tensor-product separability and updates only `O(nx + ny + nz)` 1D element integrals with
zero 3D global stiffness matrix assembly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wht_hto.solvers.chidenn_td_solver import PGDSolution3D, SeparatedOperator3D, solve_pgd_separated_3d
from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d


@dataclass(frozen=True)
class MorphedSeparatedOperator3D:
    """1D-separated 3D elasticity operator assembled on non-uniform morphed coordinates."""

    M_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    K_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    G_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    c11: float
    lam: float
    mu: float


def _gauss2_1d() -> tuple[np.ndarray, np.ndarray]:
    pt = 1.0 / np.sqrt(3.0)
    return np.array([-pt, pt], dtype=np.float64), np.array([1.0, 1.0], dtype=np.float64)


@dataclass(frozen=True)
class MorphedGrid1D:
    """Validated non-uniform 1D tensor-product grid with strict positive Jacobian."""

    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray

    def __post_init__(self) -> None:
        for name, arr in (("xs", self.xs), ("ys", self.ys), ("zs", self.zs)):
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim != 1 or a.size < 2:
                raise ValueError(f"{name} must be a 1D array with at least 2 nodes.")
            dh = np.diff(a)
            if np.any(dh <= 1e-9):
                raise ValueError(
                    f"{name} must be strictly increasing (min spacing={float(np.min(dh)):.3e}); "
                    "non-positive Jacobian would invert elements."
                )

    @classmethod
    def uniform(cls, nx: int, ny: int, nz: int, Lx: float, Ly: float, Lz: float) -> MorphedGrid1D:
        return cls(
            xs=np.linspace(0.0, float(Lx), int(nx) + 1, dtype=np.float64),
            ys=np.linspace(0.0, float(Ly), int(ny) + 1, dtype=np.float64),
            zs=np.linspace(0.0, float(Lz), int(nz) + 1, dtype=np.float64),
        )

    @property
    def shape_elems(self) -> tuple[int, int, int]:
        return (len(self.xs) - 1, len(self.ys) - 1, len(self.zs) - 1)

    @property
    def lengths(self) -> tuple[float, float, float]:
        return (
            float(self.xs[-1] - self.xs[0]),
            float(self.ys[-1] - self.ys[0]),
            float(self.zs[-1] - self.zs[0]),
        )

    def scale(self, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> MorphedGrid1D:
        """Affine morphing of link dimensions (e.g., instant link-length sweep)."""
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            raise ValueError("Scale factors sx, sy, sz must be strictly positive.")
        x0, y0, z0 = float(self.xs[0]), float(self.ys[0]), float(self.zs[0])
        return MorphedGrid1D(
            xs=x0 + (self.xs - x0) * float(sx),
            ys=y0 + (self.ys - y0) * float(sy),
            zs=z0 + (self.zs - z0) * float(sz),
        )

    def concentrate(
        self,
        axis: str,
        center_frac: float = 0.5,
        strength: float = 0.35,
    ) -> MorphedGrid1D:
        """Smooth, monotonic r-adaptivity node clustering around `center_frac` in `(0, 1)`."""
        if not (0.0 < center_frac < 1.0):
            raise ValueError("center_frac must lie strictly in (0, 1).")
        if abs(strength) >= 0.75:
            raise ValueError("strength must satisfy |strength| < 0.75 to guarantee positive Jacobian.")

        def _warp(coords: np.ndarray) -> np.ndarray:
            a, b = float(coords[0]), float(coords[-1])
            s = (coords - a) / (b - a)
            s_new = s - float(strength) * np.sin(np.pi * (s - center_frac)) * s * (1.0 - s) * 2.0
            if np.any(np.diff(s_new) <= 1e-6):
                raise ValueError("Morphing strength produced non-monotonic coordinates.")
            return a + s_new * (b - a)

        ax = axis.lower()
        if ax == "x":
            return MorphedGrid1D(xs=_warp(self.xs), ys=self.ys.copy(), zs=self.zs.copy())
        if ax == "y":
            return MorphedGrid1D(xs=self.xs.copy(), ys=_warp(self.ys), zs=self.zs.copy())
        if ax == "z":
            return MorphedGrid1D(xs=self.xs.copy(), ys=self.ys.copy(), zs=_warp(self.zs))
        raise ValueError(f"axis must be 'x', 'y', or 'z', got '{axis}'.")


def assemble_1d_nonuniform_matrices(
    coords: np.ndarray,
    elem_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact 1D `(M, K, G)` matrices on arbitrary non-uniform morphed nodes.

    - `M_ij = int w(x) N_i(x) N_j(x) dx`
    - `K_ij = int w(x) dN_i/dx dN_j/dx dx`
    - `G_ij = int w(x) dN_i/dx N_j(x) dx`
    """
    n_nodes = len(coords)
    n_elems = n_nodes - 1
    if len(elem_weights) != n_elems:
        raise ValueError(f"elem_weights length ({len(elem_weights)}) must equal n_elems ({n_elems}).")

    M = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    K = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    G = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    gpts, gwts = _gauss2_1d()
    for e in range(n_elems):
        w_e = float(elem_weights[e])
        h = float(coords[e + 1] - coords[e])
        jac = 0.5 * h
        inv_jac = 2.0 / h
        Me = np.zeros((2, 2), dtype=np.float64)
        Ke = np.zeros((2, 2), dtype=np.float64)
        Ge = np.zeros((2, 2), dtype=np.float64)
        for xi, gw in zip(gpts, gwts):
            N = np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)], dtype=np.float64)
            dN_dx = np.array([-0.5, 0.5], dtype=np.float64) * inv_jac
            Me += gw * jac * np.outer(N, N)
            Ke += gw * jac * np.outer(dN_dx, dN_dx)
            Ge += gw * jac * np.outer(dN_dx, N)
        idx = slice(e, e + 2)
        M[idx, idx] += w_e * Me
        K[idx, idx] += w_e * Ke
        G[idx, idx] += w_e * Ge
    return M, K, G


def build_morphed_separated_operator(
    grid: MorphedGrid1D,
    cp_A: np.ndarray,
    cp_B: np.ndarray,
    cp_C: np.ndarray,
    E0: float,
    nu: float,
    e_min_ratio: float = 1e-6,
) -> MorphedSeparatedOperator3D:
    """Build exact 1D-separated 3D elasticity operator on morphed non-uniform 1D nodes."""
    nx, ny, nz = grid.shape_elems
    if cp_A.shape[0] != nx or cp_B.shape[0] != ny or cp_C.shape[0] != nz:
        raise ValueError("CP factor dimensions must match MorphedGrid1D element counts.")
    lam = E0 * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E0 / (2.0 * (1.0 + nu))
    c11 = lam + 2.0 * mu

    R = cp_A.shape[1]
    M_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    K_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    G_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    Mx0, Kx0, Gx0 = assemble_1d_nonuniform_matrices(grid.xs, np.full(nx, e_min_ratio))
    My0, Ky0, Gy0 = assemble_1d_nonuniform_matrices(grid.ys, np.ones(ny))
    Mz0, Kz0, Gz0 = assemble_1d_nonuniform_matrices(grid.zs, np.ones(nz))
    M_list.append((Mx0, My0, Mz0))
    K_list.append((Kx0, Ky0, Kz0))
    G_list.append((Gx0, Gy0, Gz0))

    scale = 1.0 - e_min_ratio
    for r in range(R):
        Mx, Kx, Gx = assemble_1d_nonuniform_matrices(grid.xs, scale * cp_A[:, r])
        My, Ky, Gy = assemble_1d_nonuniform_matrices(grid.ys, cp_B[:, r])
        Mz, Kz, Gz = assemble_1d_nonuniform_matrices(grid.zs, cp_C[:, r])
        M_list.append((Mx, My, Mz))
        K_list.append((Kx, Ky, Kz))
        G_list.append((Gx, Gy, Gz))

    return MorphedSeparatedOperator3D(
        M_list=M_list,
        K_list=K_list,
        G_list=G_list,
        c11=c11,
        lam=lam,
        mu=mu,
    )


def morphed_operator_to_separated(
    op: MorphedSeparatedOperator3D,
    cp_rel_err: float = 0.0,
    rank_history: list[tuple[int, float]] | None = None,
) -> SeparatedOperator3D:
    """Convert `MorphedSeparatedOperator3D` to `SeparatedOperator3D` (`D = G^T` exact mapping)."""
    return SeparatedOperator3D(
        R=len(op.M_list),
        Mx=[m[0] for m in op.M_list],
        Dx=[g[0].T for g in op.G_list],
        Sx=[k[0] for k in op.K_list],
        My=[m[1] for m in op.M_list],
        Dy=[g[1].T for g in op.G_list],
        Sy=[k[1] for k in op.K_list],
        Mz=[m[2] for m in op.M_list],
        Dz=[g[2].T for g in op.G_list],
        Sz=[k[2] for k in op.K_list],
        cp_rel_err=float(cp_rel_err),
        c11=float(op.c11),
        lam=float(op.lam),
        mu=float(op.mu),
        effective_rank=len(op.M_list),
        rank_history=rank_history,
    )


def build_morphed_operator_from_field(
    grid: MorphedGrid1D,
    E_field: np.ndarray,
    nu: float,
    *,
    rank_rho: int = 12,
    max_rank: int = 24,
    rank_step: int = 4,
    adaptive_tol: float = 0.05,
    n_als_cp: int = 20,
) -> SeparatedOperator3D:
    """Decompose a 3D modulus field via adaptive non-negative CP and assemble on `MorphedGrid1D`."""
    nx, ny, nz = grid.shape_elems
    f0, fx, fy, fz, rel_err, rank_history = adaptive_nonneg_cp_hals_3d(
        E_field,
        init_rank=rank_rho,
        max_rank=max_rank,
        rank_step=rank_step,
        target_rel_err=adaptive_tol,
        n_iter=n_als_cp,
    )
    lam_u = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu_u = 0.5 / (1.0 + nu)
    c11_u = lam_u + 2.0 * mu_u

    Mx_l, Dx_l, Sx_l = [], [], []
    My_l, Dy_l, Sy_l = [], [], []
    Mz_l, Dz_l, Sz_l = [], [], []

    if f0 > 0.0:
        mx, sx, gx = assemble_1d_nonuniform_matrices(grid.xs, np.full(nx, f0))
        my, sy, gy = assemble_1d_nonuniform_matrices(grid.ys, np.ones(ny))
        mz, sz, gz = assemble_1d_nonuniform_matrices(grid.zs, np.ones(nz))
        Mx_l.append(mx); Dx_l.append(gx.T); Sx_l.append(sx)
        My_l.append(my); Dy_l.append(gy.T); Sy_l.append(sy)
        Mz_l.append(mz); Dz_l.append(gz.T); Sz_l.append(sz)

    r_cp = fx.shape[1]
    for r in range(r_cp):
        if np.max(fx[:, r]) * np.max(fy[:, r]) * np.max(fz[:, r]) < 1e-18:
            continue
        mx, sx, gx = assemble_1d_nonuniform_matrices(grid.xs, fx[:, r])
        my, sy, gy = assemble_1d_nonuniform_matrices(grid.ys, fy[:, r])
        mz, sz, gz = assemble_1d_nonuniform_matrices(grid.zs, fz[:, r])
        Mx_l.append(mx); Dx_l.append(gx.T); Sx_l.append(sx)
        My_l.append(my); Dy_l.append(gy.T); Sy_l.append(sy)
        Mz_l.append(mz); Dz_l.append(gz.T); Sz_l.append(sz)

    return SeparatedOperator3D(
        R=len(Mx_l),
        Mx=Mx_l, Dx=Dx_l, Sx=Sx_l,
        My=My_l, Dy=Dy_l, Sy=Sy_l,
        Mz=Mz_l, Dz=Dz_l, Sz=Sz_l,
        cp_rel_err=float(rel_err),
        c11=float(c11_u),
        lam=float(lam_u),
        mu=float(mu_u),
        effective_rank=int(r_cp),
        rank_history=rank_history,
    )


def solve_morphed_pgd_displacement(
    op: MorphedSeparatedOperator3D | SeparatedOperator3D,
    f_glob: np.ndarray,
    *,
    n_modes: int = 12,
    n_als: int = 5,
    pgd_tol: float = 1e-5,
    fixed_x_nodes: tuple[int, ...] = (0,),
    fixed_y_nodes: tuple[int, ...] = (),
    fixed_z_nodes: tuple[int, ...] = (),
    load_svd_tol: float = 1e-12,
    seed: int = 7,
) -> PGDSolution3D:
    """Solve 3D linear elasticity via Matrix-Free PGD/ALS directly on a morphed 1D operator."""
    sep_op = morphed_operator_to_separated(op) if isinstance(op, MorphedSeparatedOperator3D) else op
    return solve_pgd_separated_3d(
        sep_op,
        f_glob,
        n_modes=n_modes,
        n_als=n_als,
        pgd_tol=pgd_tol,
        fixed_x_nodes=fixed_x_nodes,
        fixed_y_nodes=fixed_y_nodes,
        fixed_z_nodes=fixed_z_nodes,
        load_svd_tol=load_svd_tol,
        seed=seed,
    )


def evaluate_separated_strain_energy(
    op: MorphedSeparatedOperator3D,
    ux_3d: np.ndarray,
    uy_3d: np.ndarray,
    uz_3d: np.ndarray,
) -> float:
    """Evaluate exact 3D elastic strain energy `0.5 * u^T K u` purely via 1D mode contractions."""
    def _contract(T: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
        out = np.einsum("ia,ajk->ijk", A, T, optimize=True)
        out = np.einsum("jb,ibk->ijk", B, out, optimize=True)
        out = np.einsum("kc,ijc->ijk", C, out, optimize=True)
        return out

    energy = 0.0
    c11, lam, mu = op.c11, op.lam, op.mu
    for (Mx, My, Mz), (Kx, Ky, Kz), (Gx, Gy, Gz) in zip(op.M_list, op.K_list, op.G_list):
        ku_x = (
            c11 * _contract(ux_3d, Kx, My, Mz)
            + mu * _contract(ux_3d, Mx, Ky, Mz)
            + mu * _contract(ux_3d, Mx, My, Kz)
            + lam * _contract(uy_3d, Gx, Gy.T, Mz)
            + mu * _contract(uy_3d, Gx.T, Gy, Mz)
            + lam * _contract(uz_3d, Gx, My, Gz.T)
            + mu * _contract(uz_3d, Gx.T, My, Gz)
        )
        ku_y = (
            lam * _contract(ux_3d, Gx.T, Gy, Mz)
            + mu * _contract(ux_3d, Gx, Gy.T, Mz)
            + mu * _contract(uy_3d, Kx, My, Mz)
            + c11 * _contract(uy_3d, Mx, Ky, Mz)
            + mu * _contract(uy_3d, Mx, My, Kz)
            + lam * _contract(uz_3d, Mx, Gy, Gz.T)
            + mu * _contract(uz_3d, Mx, Gy.T, Gz)
        )
        ku_z = (
            lam * _contract(ux_3d, Gx.T, My, Gz)
            + mu * _contract(ux_3d, Gx, My, Gz.T)
            + lam * _contract(uy_3d, Mx, Gy.T, Gz)
            + mu * _contract(uy_3d, Mx, Gy, Gz.T)
            + mu * _contract(uz_3d, Kx, My, Mz)
            + mu * _contract(uz_3d, Mx, Ky, Mz)
            + c11 * _contract(uz_3d, Mx, My, Kz)
        )
        energy += 0.5 * float(np.sum(ux_3d * ku_x + uy_3d * ku_y + uz_3d * ku_z))
    return energy
