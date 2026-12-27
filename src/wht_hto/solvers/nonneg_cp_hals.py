"""Non-Negative HALS CP decomposition (fixed & adaptive rank) guaranteeing SPD K(rho) > 0."""
from __future__ import annotations

import numpy as np


def nonneg_cp_hals_3d(
    tensor: np.ndarray,
    rank: int = 12,
    n_iter: int = 20,
    floor_val: float | None = None,
    seed: int = 17,
    tol: float = 1e-5,
    init_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Decompose a non-negative 3D tensor `E(x, y, z) >= floor_val` with fixed CP rank.

    Model:
        `E(x, y, z) ~ floor_val + sum_{r=1}^{R} fx[:, r] (x) fy[:, r] (x) fz[:, r]`, `fx, fy, fz >= 0`.

    Args:
        tensor: 3D non-negative `np.float64` tensor `(nx, ny, nz)`.
        rank: Target CP rank `R`.
        n_iter: Maximum HALS sweeps.
        floor_val: Optional constant floor term; defaults to `np.min(tensor)`.
        seed: Random seed for factor initialization when `init_factors` is `None`.
        tol: Early-stopping tolerance on relative Frobenius error change.
        init_factors: Optional warm-start factors `(A0, B0, C0)`.

    Returns:
        Tuple `(floor_val, fx, fy, fz, relative_frobenius_error)`.
    """
    T = np.asarray(tensor, dtype=np.float64)
    if T.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got shape {T.shape}.")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}.")

    nx, ny, nz = T.shape
    f0 = float(np.min(T)) if floor_val is None else float(floor_val)
    Y = np.maximum(T - f0, 0.0)
    norm_Y = float(np.linalg.norm(Y))
    norm_T = max(float(np.linalg.norm(T)), 1e-18)
    R = min(rank, nx * ny, ny * nz, nx * nz)

    if norm_Y < 1e-14:
        return (
            f0,
            np.zeros((nx, 1), dtype=np.float64),
            np.zeros((ny, 1), dtype=np.float64),
            np.zeros((nz, 1), dtype=np.float64),
            0.0,
        )

    if (
        init_factors is not None
        and init_factors[0].shape == (nx, R)
        and init_factors[1].shape == (ny, R)
        and init_factors[2].shape == (nz, R)
    ):
        A = np.maximum(np.asarray(init_factors[0], dtype=np.float64), 0.0).copy()
        B = np.maximum(np.asarray(init_factors[1], dtype=np.float64), 0.0).copy()
        C = np.maximum(np.asarray(init_factors[2], dtype=np.float64), 0.0).copy()
    else:
        rng = np.random.default_rng(seed)
        A = rng.random((nx, R)) + 0.1
        B = rng.random((ny, R)) + 0.1
        C = rng.random((nz, R)) + 0.1

    Y1 = Y.reshape(nx, ny * nz)
    Y2 = np.transpose(Y, (1, 0, 2)).reshape(ny, nx * nz)
    Y3 = np.transpose(Y, (2, 0, 1)).reshape(nz, nx * ny)

    prev_err = float("inf")
    for it in range(n_iter):
        # Update A
        KR_bc = np.einsum("jr,kr->jkr", B, C).reshape(ny * nz, R)
        V = (B.T @ B) * (C.T @ C)
        W = Y1 @ KR_bc
        for r in range(R):
            denom = max(float(V[r, r]), 1e-18)
            A[:, r] = np.maximum(0.0, A[:, r] + (W[:, r] - A @ V[:, r]) / denom)

        # Update B
        KR_ac = np.einsum("ir,kr->ikr", A, C).reshape(nx * nz, R)
        V = (A.T @ A) * (C.T @ C)
        W = Y2 @ KR_ac
        for r in range(R):
            denom = max(float(V[r, r]), 1e-18)
            B[:, r] = np.maximum(0.0, B[:, r] + (W[:, r] - B @ V[:, r]) / denom)

        # Update C
        KR_ab = np.einsum("ir,jr->ijr", A, B).reshape(nx * ny, R)
        V = (A.T @ A) * (B.T @ B)
        W = Y3 @ KR_ab
        for r in range(R):
            denom = max(float(V[r, r]), 1e-18)
            C[:, r] = np.maximum(0.0, C[:, r] + (W[:, r] - C @ V[:, r]) / denom)

        # Balance norms across factors
        na = np.maximum(np.linalg.norm(A, axis=0), 1e-18)
        nb = np.maximum(np.linalg.norm(B, axis=0), 1e-18)
        nc = np.maximum(np.linalg.norm(C, axis=0), 1e-18)
        s = (na * nb * nc) ** (1.0 / 3.0)
        A *= s / na
        B *= s / nb
        C *= s / nc

        if tol > 0.0 and (it + 1) % 5 == 0 and (it + 1) < n_iter:
            recon_cur = f0 + np.einsum("ir,jr,kr->ijk", A, B, C)
            cur_err = float(np.linalg.norm(T - recon_cur) / norm_T)
            if abs(prev_err - cur_err) < tol:
                return f0, A, B, C, cur_err
            prev_err = cur_err

    recon = f0 + np.einsum("ir,jr,kr->ijk", A, B, C)
    rel_err = float(np.linalg.norm(T - recon) / norm_T)
    return f0, A, B, C, rel_err


def adaptive_nonneg_cp_hals_3d(
    tensor: np.ndarray,
    init_rank: int = 12,
    max_rank: int = 24,
    rank_step: int = 4,
    target_rel_err: float = 0.05,
    n_iter: int = 20,
    floor_val: float | None = None,
    seed: int = 17,
    tol: float = 1e-5,
    init_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, list[tuple[int, float]]]:
    """Adaptive-rank Non-Negative HALS CP decomposition with residual-seeded warm escalation.

    Starts at `init_rank` and escalates by `rank_step` until `rel_err <= target_rel_err` or
    `max_rank` is reached, seeding new columns from positive residual marginal profiles.

    Args:
        tensor: 3D non-negative `np.float64` tensor `(nx, ny, nz)`.
        init_rank: Initial CP rank.
        max_rank: Maximum allowed CP rank.
        rank_step: Rank increment per escalation stage.
        target_rel_err: Target relative Frobenius reconstruction error.
        n_iter: HALS sweeps at the initial rank stage (incremented by +5 on escalations).
        floor_val: Optional constant floor term; defaults to `np.min(tensor)`.
        seed: Deterministic random seed.
        tol: Early-stopping tolerance per stage.
        init_factors: Optional warm-start factors for the initial stage.

    Returns:
        Tuple `(floor_val, fx, fy, fz, rel_err, rank_history)` where `rank_history` lists
        `(rank, rel_err)` pairs across escalation stages.
    """
    T = np.asarray(tensor, dtype=np.float64)
    if T.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got shape {T.shape}.")
    nx, ny, nz = T.shape
    max_valid = max(1, min(nx * ny, ny * nz, nx * nz))
    r_cur = max(1, min(int(init_rank), max_valid))
    max_rank_eff = max(r_cur, min(int(max_rank), max_valid))
    step = max(1, int(rank_step))

    init_use: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if (
        init_factors is not None
        and len(init_factors) == 3
        and init_factors[0].shape[0] == nx
        and init_factors[1].shape[0] == ny
        and init_factors[2].shape[0] == nz
    ):
        r_init = int(init_factors[0].shape[1])
        if init_factors[1].shape[1] == r_init and init_factors[2].shape[1] == r_init and r_init >= 1:
            if r_cur <= r_init <= max_rank_eff:
                r_cur = r_init
                init_use = init_factors
            elif r_init > max_rank_eff:
                A0, B0, C0 = init_factors
                col_norms = (
                    np.linalg.norm(A0, axis=0)
                    * np.linalg.norm(B0, axis=0)
                    * np.linalg.norm(C0, axis=0)
                )
                top_idx = np.argsort(col_norms)[::-1][:max_rank_eff]
                r_cur = max_rank_eff
                init_use = (A0[:, top_idx].copy(), B0[:, top_idx].copy(), C0[:, top_idx].copy())

    f0, A, B, C, rel_err = nonneg_cp_hals_3d(
        T,
        rank=r_cur,
        n_iter=n_iter,
        floor_val=floor_val,
        seed=seed,
        tol=tol,
        init_factors=init_use,
    )
    rank_history: list[tuple[int, float]] = [(int(A.shape[1]), float(rel_err))]

    if float(np.linalg.norm(np.maximum(T - f0, 0.0))) < 1e-14:
        return f0, A, B, C, rel_err, rank_history

    while rel_err > target_rel_err and r_cur < max_rank_eff:
        r_next = min(max_rank_eff, r_cur + step)
        add_r = r_next - A.shape[1]
        if add_r <= 0:
            break

        recon = f0 + np.einsum("ir,jr,kr->ijk", A, B, C)
        res_pos = np.maximum(T - recon, 0.0)
        rng = np.random.default_rng(seed + r_next)

        mx = np.mean(res_pos, axis=(1, 2))
        my = np.mean(res_pos, axis=(0, 2))
        mz = np.mean(res_pos, axis=(0, 1))
        sx = np.maximum(mx, 1e-6 * max(float(np.max(mx)), 1.0))
        sy = np.maximum(my, 1e-6 * max(float(np.max(my)), 1.0))
        sz = np.maximum(mz, 1e-6 * max(float(np.max(mz)), 1.0))
        sx /= max(float(np.linalg.norm(sx)), 1e-18)
        sy /= max(float(np.linalg.norm(sy)), 1e-18)
        sz /= max(float(np.linalg.norm(sz)), 1e-18)

        scale_new = max(float(np.linalg.norm(res_pos)), 1e-12) ** (1.0 / 3.0) * 0.25
        A_new = np.maximum(0.0, scale_new * (sx[:, None] + 0.2 * rng.random((nx, add_r))))
        B_new = np.maximum(0.0, scale_new * (sy[:, None] + 0.2 * rng.random((ny, add_r))))
        C_new = np.maximum(0.0, scale_new * (sz[:, None] + 0.2 * rng.random((nz, add_r))))

        A_pad = np.hstack([A, A_new])
        B_pad = np.hstack([B, B_new])
        C_pad = np.hstack([C, C_new])

        f0, A, B, C, rel_err = nonneg_cp_hals_3d(
            T,
            rank=r_next,
            n_iter=n_iter + 5,
            floor_val=f0,
            seed=seed + r_next,
            tol=tol,
            init_factors=(A_pad, B_pad, C_pad),
        )
        r_cur = r_next
        rank_history.append((int(A.shape[1]), float(rel_err)))

    return f0, A, B, C, rel_err, rank_history
