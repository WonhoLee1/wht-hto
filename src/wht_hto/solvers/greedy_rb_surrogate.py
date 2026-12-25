"""Track E: Residual-Driven Greedy Reduced Basis (RB) surrogate for affine parametric elasticity.

Adaptively selects truth-solve parameter points maximizing the exact Matrix-Free physical
residual ``||f(mu) - K(mu) u_r(mu)||_2 / ||f(mu)||_2`` over a candidate grid ``mu_candidates``.
By caching ``A_q v_j`` (only ``Q`` matrix-vector products per newly added basis vector ``v_r``),
residual certification across hundreds of candidates requires zero additional 3D solves or
3D stiffness matrix assembly (``0 B 3D K``, strict FP64).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class GreedyRBHistoryEntry:
    """Single Greedy Reduced Basis selection iteration record."""

    iter_idx: int
    selected_mu: np.ndarray
    max_rel_residual: float
    n_basis: int
    truth_elapsed_s: float
    sweep_elapsed_s: float


@dataclass
class GreedyRBSurrogate:
    """Orthonormal Greedy Reduced Basis surrogate for affine ``K(mu) u(mu) = f(mu)``.

    Attributes:
        basis: Orthonormal basis matrix of shape ``(r, n_dof)`` in FP64.
        K_red_terms: Projected stiffness matrices of shape ``(Q, r, r)``.
        f_red_terms: Projected RHS vectors of shape ``(P, r)``.
        coeff_k_fns: Affine stiffness coefficient callables ``theta_q(mu) -> float``.
        coeff_f_fns: Affine load coefficient callables ``beta_p(mu) -> float``.
        selected_mus: List of parameter vectors selected for truth solves.
        history: Greedy iteration convergence history.
        offline_elapsed_s: Total wall-clock time (s) for Greedy offline construction.
    """

    basis: np.ndarray
    K_red_terms: np.ndarray
    f_red_terms: np.ndarray
    coeff_k_fns: list[Callable[[np.ndarray], float]]
    coeff_f_fns: list[Callable[[np.ndarray], float]]
    selected_mus: list[np.ndarray]
    history: list[GreedyRBHistoryEntry]
    offline_elapsed_s: float

    @property
    def n_basis(self) -> int:
        """Number of orthonormal reduced basis vectors ``r``."""
        return int(self.basis.shape[0])

    @property
    def orthonormality_err(self) -> float:
        """Frobenius norm deviation ``||V V^T - I||_F`` of the basis."""
        r = self.n_basis
        gram = self.basis @ self.basis.T
        return float(np.linalg.norm(gram - np.eye(r, dtype=np.float64)))

    def _assemble_reduced(self, mu: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        k_eff = np.zeros_like(self.K_red_terms[0])
        for q, fn in enumerate(self.coeff_k_fns):
            k_eff += float(fn(mu_arr)) * self.K_red_terms[q]
        k_eff = 0.5 * (k_eff + k_eff.T)

        f_eff = np.zeros_like(self.f_red_terms[0])
        for p, fn in enumerate(self.coeff_f_fns):
            f_eff += float(fn(mu_arr)) * self.f_red_terms[p]
        return k_eff, f_eff

    def predict_coeffs(self, mu: Sequence[float] | np.ndarray) -> np.ndarray:
        """Solve the exact ``r x r`` Galerkin reduced system at ``mu``."""
        k_eff, f_eff = self._assemble_reduced(mu)
        diag_scale = max(float(np.mean(np.abs(np.diag(k_eff)))), 1e-30)
        k_reg = k_eff.copy()
        k_reg[np.diag_indices_from(k_reg)] += 1e-13 * diag_scale
        return np.asarray(np.linalg.solve(k_reg, f_eff), dtype=np.float64)

    def predict(self, mu: Sequence[float] | np.ndarray) -> np.ndarray:
        """Reconstruct full displacement vector ``(n_dof,)`` at ``mu``."""
        coeffs = self.predict_coeffs(mu)
        return np.asarray(coeffs @ self.basis, dtype=np.float64)

    def predict_compliance(self, mu: Sequence[float] | np.ndarray) -> float:
        """Evaluate scalar compliance ``f(mu)^T u_r(mu)`` in ``O(r)`` without full reconstruction."""
        _, f_eff = self._assemble_reduced(mu)
        coeffs = self.predict_coeffs(mu)
        return float(f_eff @ coeffs)


def _mgs_double_pass(vec: np.ndarray, basis_list: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Double-pass modified Gram-Schmidt orthogonalization in strict FP64."""
    w = np.asarray(vec, dtype=np.float64).copy()
    for _ in range(2):
        for v in basis_list:
            w -= float(np.dot(v, w)) * v
    nrm = float(np.linalg.norm(w))
    if nrm > 1e-30:
        w /= nrm
    return w, nrm


def fit_greedy_rb(
    mu_candidates: np.ndarray,
    matvec_terms: Sequence[Callable[[np.ndarray], np.ndarray]],
    coeff_k_fns: Sequence[Callable[[np.ndarray], float]],
    f_terms: Sequence[np.ndarray],
    coeff_f_fns: Sequence[Callable[[np.ndarray], float]],
    truth_solver: Callable[[np.ndarray], np.ndarray],
    fixed_mask: np.ndarray,
    *,
    max_basis: int = 12,
    residual_tol: float = 1e-4,
    initial_idx: int | None = None,
) -> GreedyRBSurrogate:
    """Construct a Residual-Driven Greedy Reduced Basis surrogate for affine elasticity.

    Args:
        mu_candidates: Candidate parameter grid of shape ``(N_cand, d)`` or ``(N_cand,)``.
        matvec_terms: Sequence of ``Q`` Matrix-Free linear operators ``v -> K_q v`` on ``n_dof``.
        coeff_k_fns: Sequence of ``Q`` scalar affine coefficient functions ``mu -> theta_q(mu)``.
        f_terms: Sequence of ``P`` global load vectors ``(n_dof,)``.
        coeff_f_fns: Sequence of ``P`` scalar affine load coefficient functions ``mu -> beta_p(mu)``.
        truth_solver: Callable ``mu -> u_glob`` providing the exact truth snapshot at selected ``mu``.
        fixed_mask: Boolean mask ``(n_dof,)`` of constrained Dirichlet DOFs (residuals zeroed here).
        max_basis: Maximum number of reduced basis vectors to construct.
        residual_tol: Stopping tolerance on the maximum relative free-DOF residual across candidates.
        initial_idx: Optional candidate index for the first snapshot (defaults to midpoint ``N//2``).

    Returns:
        :class:`GreedyRBSurrogate` with certified residual history and orthonormal basis.
    """
    t_off0 = time.perf_counter()
    cands = np.asarray(mu_candidates, dtype=np.float64)
    if cands.ndim == 1:
        cands = cands[:, None]
    if cands.ndim != 2 or cands.shape[0] < 1:
        raise ValueError(f"mu_candidates must have shape (N_cand >= 1, d), got {cands.shape}.")

    q_cnt = len(matvec_terms)
    p_cnt = len(f_terms)
    if q_cnt < 1 or q_cnt != len(coeff_k_fns):
        raise ValueError("matvec_terms and coeff_k_fns must be non-empty and have equal length.")
    if p_cnt < 1 or p_cnt != len(coeff_f_fns):
        raise ValueError("f_terms and coeff_f_fns must be non-empty and have equal length.")

    f_mask = np.asarray(fixed_mask, dtype=bool).ravel()
    n_dof = f_mask.size
    free_mask = ~f_mask
    f_arr = np.stack([np.asarray(fv, dtype=np.float64).ravel() for fv in f_terms], axis=0)
    if f_arr.shape[1] != n_dof:
        raise ValueError(f"f_terms vector length ({f_arr.shape[1]}) must equal fixed_mask size ({n_dof}).")
    f_free = np.where(free_mask[None, :], f_arr, 0.0)

    n_cand = int(cands.shape[0])
    # Precompute affine coefficient tables for fast residual sweeps.
    ck_table = np.array(
        [[float(fn(cands[i])) for fn in coeff_k_fns] for i in range(n_cand)], dtype=np.float64
    )  # (N_cand, Q)
    cf_table = np.array(
        [[float(fn(cands[i])) for fn in coeff_f_fns] for i in range(n_cand)], dtype=np.float64
    )  # (N_cand, P)

    f_norm_table = np.empty(n_cand, dtype=np.float64)
    for i in range(n_cand):
        fi = cf_table[i] @ f_free
        f_norm_table[i] = max(float(np.linalg.norm(fi)), 1e-30)

    basis_list: list[np.ndarray] = []
    av_list: list[list[np.ndarray]] = [[] for _ in range(q_cnt)]  # av_list[q][j] = (K_q v_j)_free
    selected_mus: list[np.ndarray] = []
    selected_set: set[int] = set()
    history: list[GreedyRBHistoryEntry] = []

    k_red_terms = np.zeros((q_cnt, 0, 0), dtype=np.float64)
    f_red_terms = np.zeros((p_cnt, 0), dtype=np.float64)

    next_idx = (n_cand // 2) if initial_idx is None else int(initial_idx)
    if not (0 <= next_idx < n_cand):
        raise ValueError(f"initial_idx {next_idx} out of range [0, {n_cand}).")

    def _update_projections() -> tuple[np.ndarray, np.ndarray]:
        r = len(basis_list)
        v_mat = np.stack(basis_list, axis=0)  # (r, n_dof)
        k_red = np.empty((q_cnt, r, r), dtype=np.float64)
        for q in range(q_cnt):
            av_mat = np.stack(av_list[q], axis=0)  # (r, n_dof)
            kq = v_mat @ av_mat.T
            k_red[q] = 0.5 * (kq + kq.T)
        f_red = f_free @ v_mat.T  # (P, r)
        return k_red, f_red

    for it in range(max(1, int(max_basis))):
        t_tr0 = time.perf_counter()
        mu_sel = cands[next_idx].copy()
        u_truth = np.asarray(truth_solver(mu_sel), dtype=np.float64).ravel()
        if u_truth.size != n_dof:
            raise ValueError(f"truth_solver returned length {u_truth.size}, expected {n_dof}.")
        u_truth[f_mask] = 0.0
        truth_dt = float(time.perf_counter() - t_tr0)

        v_new, nrm_orth = _mgs_double_pass(u_truth, basis_list)
        u_norm = float(np.linalg.norm(u_truth))
        selected_mus.append(mu_sel)
        selected_set.add(next_idx)

        if nrm_orth <= 1e-12 * max(u_norm, 1e-30):
            history.append(
                GreedyRBHistoryEntry(
                    iter_idx=it,
                    selected_mu=mu_sel,
                    max_rel_residual=0.0,
                    n_basis=len(basis_list),
                    truth_elapsed_s=truth_dt,
                    sweep_elapsed_s=0.0,
                )
            )
            break

        basis_list.append(v_new)
        for q in range(q_cnt):
            aqv = np.asarray(matvec_terms[q](v_new), dtype=np.float64).ravel()
            aqv[f_mask] = 0.0
            av_list[q].append(aqv)

        k_red_terms, f_red_terms = _update_projections()
        r = len(basis_list)

        # Residual certification sweep across all candidates using cached A_q V^T
        t_sw0 = time.perf_counter()
        # Stack operator action cache into (Q, r, n_dof) for fast weighted contraction
        av_tensor = np.stack([np.stack(av_list[q], axis=0) for q in range(q_cnt)], axis=0)
        best_res = -1.0
        best_idx = -1
        for i in range(n_cand):
            if i in selected_set:
                continue
            k_eff = np.tensordot(ck_table[i], k_red_terms, axes=([0], [0]))
            k_eff = 0.5 * (k_eff + k_eff.T)
            f_eff = np.tensordot(cf_table[i], f_red_terms, axes=([0], [0]))
            diag_s = max(float(np.mean(np.abs(np.diag(k_eff)))), 1e-30)
            k_reg = k_eff.copy()
            k_reg[np.diag_indices_from(k_reg)] += 1e-13 * diag_s
            c_i = np.linalg.solve(k_reg, f_eff)
            # K(mu_i) u_r(mu_i) = sum_q theta_q(mu_i) * (c_i^T AV_q)
            ku_i = np.tensordot(ck_table[i], np.tensordot(av_tensor, c_i, axes=([1], [0])), axes=([0], [0]))
            f_i = np.tensordot(cf_table[i], f_free, axes=([0], [0]))
            rel_r = float(np.linalg.norm(f_i - ku_i)) / f_norm_table[i]
            if rel_r > best_res and i not in selected_set:
                best_res = rel_r
                best_idx = i
        sweep_dt = float(time.perf_counter() - t_sw0)

        history.append(
            GreedyRBHistoryEntry(
                iter_idx=it,
                selected_mu=mu_sel,
                max_rel_residual=max(best_res, 0.0),
                n_basis=r,
                truth_elapsed_s=truth_dt,
                sweep_elapsed_s=sweep_dt,
            )
        )
        if best_idx < 0 or best_res <= float(residual_tol):
            break
        next_idx = best_idx

    v_final = np.stack(basis_list, axis=0) if basis_list else np.zeros((0, n_dof), dtype=np.float64)
    return GreedyRBSurrogate(
        basis=v_final,
        K_red_terms=k_red_terms,
        f_red_terms=f_red_terms,
        coeff_k_fns=list(coeff_k_fns),
        coeff_f_fns=list(coeff_f_fns),
        selected_mus=selected_mus,
        history=history,
        offline_elapsed_s=float(time.perf_counter() - t_off0),
    )


class OnTheFlyRBSpace:
    """Data-free rolling orthonormal basis recycled across topology-optimization iterations.

    Combines ``Track E`` (double-pass MGS orthonormal displacement snapshots) with
    ``Track D`` (Matrix-Free Galerkin residual certification gate) for high-dimensional
    SIMP topology optimization where offline 1D ``Track C`` pre-training is infeasible.
    """

    def __init__(self, max_basis: int = 8) -> None:
        """Initialize an empty rolling RB subspace.

        Retains a sliding window of raw converged displacement snapshots so that
        orthonormalization always preserves the span containing the most recent
        solutions (never discarding the dominant bending mode while leaving only
        difference vectors).

        Args:
            max_basis: Maximum number of orthonormal basis vectors retained (``>= 1``).
        """
        if max_basis < 1:
            raise ValueError(f"max_basis must be >= 1, got {max_basis}.")
        self.max_basis = int(max_basis)
        self._raw_snaps: list[np.ndarray] = []
        self._basis: list[np.ndarray] = []

    @property
    def n_basis(self) -> int:
        """Return current number of retained orthonormal basis vectors."""
        return len(self._basis)

    def get_basis_matrix(self) -> np.ndarray | None:
        """Return stacked ``(r, n_dof)`` orthonormal basis matrix, or ``None`` if empty."""
        if not self._basis:
            return None
        return np.stack(self._basis, axis=0)

    @property
    def orthonormality_err(self) -> float:
        """Return ``||V V^T - I||_F`` of the retained basis vectors."""
        if not self._basis:
            return 0.0
        v_mat = np.stack(self._basis, axis=0)
        gram = v_mat @ v_mat.T
        return float(np.linalg.norm(gram - np.eye(gram.shape[0], dtype=np.float64)))

    @staticmethod
    def _reorthonormalize(vecs: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for raw in vecs:
            v = raw.copy()
            v_norm0 = float(np.linalg.norm(v))
            if v_norm0 <= 1e-30:
                continue
            for _ in range(2):
                for b in out:
                    v -= float(np.dot(b, v)) * b
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-10 * v_norm0:
                out.append(v / nrm)
        return out

    def push(self, u_glob: np.ndarray, free_mask: np.ndarray) -> bool:
        """Append a converged displacement field into the rolling RB window.

        Stores the most recent converged solution at the front of the
        re-orthonormalization order (``[u_k, u_{k-1}, ...]``) so that the exact
        latest state is always spanned and ``||V V^T - I|| < 1e-14``.

        Args:
            u_glob: Global displacement vector (FP64).
            free_mask: Boolean mask indicating active (unconstrained) DOFs.

        Returns:
            ``True`` if a new non-zero snapshot was accepted, ``False`` otherwise.
        """
        fm = np.asarray(free_mask, dtype=bool).ravel()
        v_raw = np.where(fm, np.asarray(u_glob, dtype=np.float64).ravel(), 0.0)
        nrm0 = float(np.linalg.norm(v_raw))
        if nrm0 <= 1e-30:
            return False
        self._raw_snaps.append(v_raw)
        if len(self._raw_snaps) > self.max_basis:
            self._raw_snaps.pop(0)
        # Re-orthonormalize newest-first so u_k is always the anchor basis vector
        self._basis = self._reorthonormalize(list(reversed(self._raw_snaps)))
        return True

    def predict_and_residual(
        self,
        matvec_fn: Callable[[np.ndarray], np.ndarray],
        f_glob: np.ndarray,
        free_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, int]:
        """Compute Galerkin RB approximation and exact Matrix-Free relative residual.

        Uses exactly ``r = n_basis`` operator-vector products ``W_i = K v_i`` and checks
        the equilibrium residual with zero extra matvecs via ``K (V^T q) = W^T q``.

        Args:
            matvec_fn: Matrix-free operator callable ``v -> K(rho) v``.
            f_glob: Current global load vector.
            free_mask: Boolean mask of active (unconstrained) DOFs.

        Returns:
            Tuple ``(u_rb, rel_res, n_matvecs)``.
        """
        r = len(self._basis)
        fm = np.asarray(free_mask, dtype=bool).ravel()
        f_free = np.where(fm, np.asarray(f_glob, dtype=np.float64).ravel(), 0.0)
        if r == 0:
            return np.zeros_like(f_free), 1.0, 0

        v_mat = np.stack(self._basis, axis=0)
        w_list = [np.where(fm, np.asarray(matvec_fn(b), dtype=np.float64).ravel(), 0.0) for b in self._basis]
        w_mat = np.stack(w_list, axis=0)

        a_r = 0.5 * (v_mat @ w_mat.T + w_mat @ v_mat.T)
        b_r = v_mat @ f_free
        diag_s = max(float(np.mean(np.abs(np.diag(a_r)))), 1e-30)
        a_reg = a_r.copy()
        a_reg[np.diag_indices_from(a_reg)] += 1e-13 * diag_s
        q = np.linalg.solve(a_reg, b_r)

        u_rb = v_mat.T @ q
        ku_rb = w_mat.T @ q
        f_nrm = max(float(np.linalg.norm(f_free)), 1e-30)
        rel_res = float(np.linalg.norm(f_free - ku_rb) / f_nrm)
        return u_rb, rel_res, r
