from __future__ import annotations

import numpy as np

from wht_hto.geometry import StructuredHexMesh3D
from wht_hto.solvers import CHiDeNNTDSolver3D, build_1d_element_basis, nonneg_cp_hals_3d


def test_1d_chidenn_boundary_partition_of_unity() -> None:
    b = build_1d_element_basis(n_elem=8, L=100.0, use_chidenn=True, p_order=2, s_patch=1, a_dilation=2.5)
    # Sum of row/col of Me equals element length h = 12.5 for every element (POU check)
    h = 100.0 / 8.0
    for e in range(8):
        m = int(b["elem_n_act"][e])
        assert np.isclose(np.sum(b["Me"][e, :m, :m]), h, rtol=1e-10)


def test_nonneg_cp_hals_spd_floor() -> None:
    # Realistic high-contrast (1000:1) hollow box + diagonal rib topology field
    rho = np.full((8, 4, 4), 1e-3, dtype=np.float64)
    rho[:, 0, :] = 1.0
    rho[:, -1, :] = 1.0
    rho[:, :, 0] = 1.0
    rho[:, :, -1] = 1.0
    rho[0, :, :] = 1.0
    rho[-1, :, :] = 1.0
    T = 70.0 + 70000.0 * (rho ** 3)
    f0, fx, fy, fz, rel_err = nonneg_cp_hals_3d(T, rank=8, n_iter=30)
    assert f0 >= 70.0
    assert np.all(fx >= 0.0) and np.all(fy >= 0.0) and np.all(fz >= 0.0)
    assert rel_err < 0.05


def test_kronecker_3d_fem_energy_equivalence_machine_precision() -> None:
    mesh = StructuredHexMesh3D(nx=8, ny=3, nz=3, Lx=400.0, Ly=90.0, Lz=90.0)
    solver = CHiDeNNTDSolver3D(nx=8, ny=3, nz=3, Lx=400.0, Ly=90.0, Lz=90.0, use_chidenn_x=False)
    rho = np.ones((8, 3, 3), dtype=np.float64)
    op = solver.build_separated_operator(mesh.E0 * rho, rank_rho=2)
    K3d = mesh.assemble_K(rho, penal=3.0)

    rng = np.random.default_rng(42)
    X = rng.standard_normal((3, mesh.nnx)); X[:, 0] = 0.0
    Y = rng.standard_normal((3, mesh.nny))
    Z = rng.standard_normal((3, mesh.nnz))
    u3d = np.einsum("ai,aj,ak->ijka", X, Y, Z).ravel()

    e_td = solver.elastic_bilinear_form(op, X, Y, Z, X, Y, Z)
    e_fem = float(u3d @ (K3d @ u3d))
    rel_err = abs(e_td - e_fem) / abs(e_fem)
    assert rel_err < 1e-12, f"Expected machine precision equivalence, got {rel_err:.3e}"
