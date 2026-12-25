"""Unit & integration tests for Track E (Residual-Driven Greedy Reduced Basis)."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve

from wht_hto import CHiDeNNTDSolver3D, fit_greedy_rb, predict_and_correct_pcg
from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def _beam_setup(nx: int = 8, ny: int = 2, nz: int = 2):
    lx, ly, lz, e0 = 80.0, 20.0, 20.0, 70_000.0
    m0 = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=e0, nu=0.30)
    x0 = np.flatnonzero(np.isclose(m0.coords[:, 0], 0.0))
    fd = np.sort(np.concatenate([3 * x0 + c for c in range(3)]))
    fixed_mask = np.zeros(m0.n_dof, dtype=bool)
    fixed_mask[fd] = True
    tip = np.flatnonzero(np.isclose(m0.coords[:, 0], lx))
    f_tip = np.zeros(m0.n_dof, dtype=np.float64)
    f_tip[3 * tip + 2] = -500.0 / tip.size
    return m0, fd, fixed_mask, f_tip, e0


def test_greedy_rb_2d_affine_orthonormality_and_accuracy() -> None:
    """Greedy RB achieves <1e-5 accuracy on 2D (s_x, nu) with far fewer snapshots than 25."""
    m0, fd, fixed_mask, f_tip, e0 = _beam_setup()
    nx, ny, nz = m0.nx, m0.ny, m0.nz
    lx0, ly0, lz0 = m0.Lx, m0.Ly, m0.Lz
    rho_one = np.ones((nx, ny, nz), dtype=np.float64)

    # Exact 6-term Vandermonde split for K(s_x, nu)
    s_vals = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    v_inv = np.linalg.inv(np.column_stack([1.0 / s_vals, np.ones(3), s_vals]))
    s_lam = [
        CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * float(s), Ly=ly0, Lz=lz0, E0=2.5, nu=0.25, use_chidenn=False)
        for s in s_vals
    ]
    s_mu = [
        CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * float(s), Ly=ly0, Lz=lz0, E0=2.0, nu=0.0, use_chidenn=False)
        for s in s_vals
    ]

    e_20 = np.full((nx, ny, nz), 2.0, dtype=np.float64)
    e_25 = np.full((nx, ny, nz), 2.5, dtype=np.float64)

    def _mk_mv(idx: int, is_lam: bool):
        w = v_inv[idx]

        def _mv(v: np.ndarray) -> np.ndarray:
            out = np.zeros_like(v)
            for k in range(3):
                wk = float(w[k])
                if is_lam:
                    out += wk * (s_lam[k].matvec(e_25, v).ravel() - s_mu[k].matvec(e_20, v).ravel())
                else:
                    out += wk * s_mu[k].matvec(e_20, v).ravel()
            return out

        return _mv

    def _lam(nu_v: float) -> float:
        return e0 * nu_v / ((1.0 + nu_v) * (1.0 - 2.0 * nu_v))

    def _mu(nu_v: float) -> float:
        return e0 / (2.0 * (1.0 + nu_v))

    def _truth(mu: np.ndarray) -> np.ndarray:
        mp = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * float(mu[0]), Ly=ly0, Lz=lz0, E0=e0, nu=float(mu[1]))
        fr = np.flatnonzero(~fixed_mask)
        K_ff = mp.assemble_K(rho_one, penal=1.0)[fr][:, fr].tocsc()
        u = np.zeros(mp.n_dof, dtype=np.float64)
        u[fr] = spsolve(K_ff, f_tip[fr])
        return u

    sx_g, nu_g = np.meshgrid(np.linspace(0.75, 1.25, 7), np.linspace(0.20, 0.40, 7), indexing="ij")
    cands = np.column_stack([sx_g.ravel(), nu_g.ravel()])

    rb = fit_greedy_rb(
        cands,
        matvec_terms=[_mk_mv(0, True), _mk_mv(0, False), _mk_mv(1, True), _mk_mv(1, False), _mk_mv(2, True), _mk_mv(2, False)],
        coeff_k_fns=[
            lambda mu: _lam(float(mu[1])) / float(mu[0]),
            lambda mu: _mu(float(mu[1])) / float(mu[0]),
            lambda mu: _lam(float(mu[1])),
            lambda mu: _mu(float(mu[1])),
            lambda mu: _lam(float(mu[1])) * float(mu[0]),
            lambda mu: _mu(float(mu[1])) * float(mu[0]),
        ],
        f_terms=[f_tip],
        coeff_f_fns=[lambda _mu: 1.0],
        truth_solver=_truth,
        fixed_mask=fixed_mask,
        max_basis=14,
        residual_tol=1e-4,
    )

    assert rb.orthonormality_err < 1e-13
    assert rb.n_basis < 15
    assert rb.history[-1].max_rel_residual < rb.history[0].max_rel_residual * 1e-2
    assert rb.history[-1].max_rel_residual <= 2e-3

    # OOD accuracy check
    mu_ood = np.array([1.35, 0.43], dtype=np.float64)
    u_ref = _truth(mu_ood)
    u_pred = rb.predict(mu_ood)
    rel_err = float(np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref))
    assert rel_err < 1e-4
    c_fast = rb.predict_compliance(mu_ood)
    c_ref = float(f_tip @ u_ref)
    assert abs(c_fast - c_ref) / abs(c_ref) < 1e-4

    # Track D interoperability check on a perturbed heterogeneous field
    td_ood = CHiDeNNTDSolver3D(nx=nx, ny=ny, nz=nz, Lx=lx0 * 1.35, Ly=ly0, Lz=lz0, E0=e0, nu=0.43, use_chidenn=False)
    e_pert = np.full((nx, ny, nz), e0, dtype=np.float64)
    e_pert[2:5, :, :] = 20_000.0
    pc = predict_and_correct_pcg(rb.predict, mu_ood, td_ood, e_pert, f_tip, fixed_dofs=fd, residual_tol=1e-3, pcg_tol=1e-7)
    assert pc.corrected is True
    assert pc.rel_res_after < 1e-6
    assert pc.bc_leakage_after == 0.0


def test_on_the_fly_rb_space_and_to_recycle() -> None:
    """OnTheFlyRBSpace maintains orthonormality and reduces PCG iterations inside 3D TO."""
    from wht_hto import DesignProblem, ForceLoadCase, OnTheFlyRBSpace, compute_topology_iou

    rb = OnTheFlyRBSpace(max_basis=4)
    free_mask = np.ones(12, dtype=bool)
    free_mask[:2] = False
    for k in range(6):
        vec = np.zeros(12, dtype=np.float64)
        vec[2 + (k % 10)] = 1.0
        if k >= 2:
            vec[2 + ((k + 1) % 10)] = 0.5
        rb.push(vec, free_mask)
    assert rb.n_basis == 4
    assert rb.orthonormality_err < 1e-13

    m0 = StructuredHexMesh3D(nx=12, ny=4, nz=4, Lx=120.0, Ly=40.0, Lz=40.0, E0=70_000.0, nu=0.33)

    def _prob() -> DesignProblem:
        return (
            DesignProblem(mesh=m0)
            .set_manufacturing(symmetry="1-pln-y")
            .add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -800.0)))
        )

    res_l1 = _prob().solve(vol_frac=0.40, n_iter=18, optimizer="oc", solver_mode="hidenn_pcg", use_chidenn=False, use_rb_recycle=False)
    res_l12 = _prob().solve(vol_frac=0.40, n_iter=18, optimizer="oc", solver_mode="hidenn_pcg", use_chidenn=False, use_rb_recycle=True, rb_max_basis=8, rb_tol=1e-3)

    assert res_l12.metadata["use_rb_recycle"] is True
    assert res_l12.metadata["total_pcg_iters"] < res_l1.metadata["total_pcg_iters"]
    assert compute_topology_iou(res_l12.rho_3d, res_l1.rho_3d) >= 0.95
    c_l1 = float(res_l1.compliance_history[-1])
    c_l12 = float(res_l12.compliance_history[-1])
    c_rel = abs(c_l12 - c_l1) / max(c_l1, 1e-12)
    assert c_rel < 0.01
