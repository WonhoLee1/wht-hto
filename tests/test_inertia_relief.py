"""Unit tests for Free-Free 3D Inertia Relief (Master Plan F-04) in strict FP64."""
from __future__ import annotations

import numpy as np
import pytest

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.mbd import (
    InertiaReliefResult,
    build_rigid_body_modes_3d,
    compute_inertia_relief_loads,
    solve_inertia_relief_static,
)


def _node_id(mesh: StructuredHexMesh3D, ix: int, iy: int, iz: int) -> int:
    """Return global node index matching `StructuredHexMesh3D` ordering."""
    return (ix * mesh.nny + iy) * mesh.nnz + iz


def _make_box_mesh(nx: int = 6, ny: int = 4, nz: int = 4) -> StructuredHexMesh3D:
    """Create a 3D aluminum box mesh in consistent `mm-N-s-MPa-tonne` units."""
    return StructuredHexMesh3D(
        nx=nx,
        ny=ny,
        nz=nz,
        Lx=120.0,
        Ly=80.0,
        Lz=80.0,
        E0=70000.0,
        nu=0.33,
        rho_mat=2.7e-9,
    )


def _nonuniform_density(mesh: StructuredHexMesh3D) -> np.ndarray:
    """Return a smooth deterministic non-uniform density field in `[0.35, 1.0]`."""
    cx = mesh.elem_centers[:, 0] / mesh.Lx
    cy = (mesh.elem_centers[:, 1] + 0.5 * mesh.Ly) / mesh.Ly
    cz = (mesh.elem_centers[:, 2] + 0.5 * mesh.Lz) / mesh.Lz
    return (0.35 + 0.40 * cx + 0.15 * cy + 0.10 * cz).astype(np.float64)


def test_rigid_body_modes_in_stiffness_nullspace() -> None:
    """Verify all 6 columns of `R` lie strictly in the nullspace of `K` on a 3D box."""
    mesh = _make_box_mesh(4, 3, 3)
    rho = _nonuniform_density(mesh)
    m_vec = mesh.lumped_mass_vector(rho)
    m_node = m_vec[0::3]
    com = np.sum(m_node[:, None] * mesh.coords, axis=0) / np.sum(m_node)
    R = build_rigid_body_modes_3d(mesh.coords, com)

    assert R.shape == (mesh.n_dof, 6)
    assert R.dtype == np.float64

    K = mesh.assemble_K(rho, penal=3.0)
    l_char = float(np.max(np.linalg.norm(mesh.coords - com[None, :], axis=1)))
    R_s = R.copy()
    R_s[:, 3:] /= l_char

    k_norm = float(np.max(np.abs(K.diagonal())))
    kr_rel = float(np.linalg.norm(K @ R_s) / (k_norm * np.linalg.norm(R_s)))
    assert kr_rel < 1e-13

    # Verify exact block-diagonality of M_rb about mass-weighted COM
    M_rb_s = R_s.T @ (m_vec[:, None] * R_s)
    coupling_rel = float(np.linalg.norm(M_rb_s[:3, 3:]) / np.linalg.norm(M_rb_s))
    assert coupling_rel < 1e-14


def test_unbalanced_6dof_load_self_equilibrates() -> None:
    """Arbitrary unbalanced 6-DoF load on a 6x4x4 box self-equilibrates to machine precision."""
    mesh = _make_box_mesh(6, 4, 4)
    rho = _nonuniform_density(mesh)

    # Construct deterministic unbalanced force + torque across multiple corner/interior nodes
    f_ext = np.zeros(mesh.n_dof, dtype=np.float64)
    loads = [
        (_node_id(mesh, 0, 0, 0), np.array([150.0, -80.0, 220.0])),
        (_node_id(mesh, 6, 4, 4), np.array([-40.0, 310.0, -95.0])),
        (_node_id(mesh, 3, 1, 4), np.array([75.0, 125.0, -260.0])),
        (_node_id(mesh, 5, 3, 0), np.array([-110.0, -60.0, 140.0])),
    ]
    for nid, vec in loads:
        f_ext[3 * nid : 3 * nid + 3] += vec

    f_bal, a_rb, com, R = compute_inertia_relief_loads(mesh, rho, f_ext)
    assert f_bal.shape == (mesh.n_dof,)
    assert a_rb.shape == (6,)
    assert com.shape == (3,)
    assert R.shape == (mesh.n_dof, 6)
    assert f_bal.dtype == np.float64
    assert a_rb.dtype == np.float64

    # Confirm input load is genuinely unbalanced in both force and moment
    raw_rb = R.T @ f_ext
    l_char = float(np.max(np.linalg.norm(mesh.coords - com[None, :], axis=1)))
    f_ext_norm = float(np.linalg.norm(f_ext))
    assert np.linalg.norm(raw_rb[:3]) > 1e-2 * f_ext_norm
    assert np.linalg.norm(raw_rb[3:]) / l_char > 1e-2 * f_ext_norm

    # Verify self-equilibrated force and moment residuals < 1e-12 * ||f_ext||
    bal_rb = R.T @ f_bal
    force_rel = float(np.linalg.norm(bal_rb[:3]) / f_ext_norm)
    moment_rel = float((np.linalg.norm(bal_rb[3:]) / l_char) / f_ext_norm)
    assert force_rel < 1e-12
    assert moment_rel < 1e-12

    # Confirm balanced load matches D'Alembert subtraction directly
    m_vec = mesh.lumped_mass_vector(rho)
    assert np.allclose(f_bal, f_ext - (m_vec[:, None] * R) @ a_rb, rtol=0.0, atol=1e-12 * f_ext_norm)


def test_pure_mass_proportional_acceleration_recovers_exact_rbm() -> None:
    """Pure `f_ext = M R a_true` recovers `a_rb == a_true` to `< 1e-12` with zero elastic deflection."""
    mesh = _make_box_mesh(6, 4, 4)
    rho = _nonuniform_density(mesh)
    m_vec = mesh.lumped_mass_vector(rho)
    m_node = m_vec[0::3]
    com = np.sum(m_node[:, None] * mesh.coords, axis=0) / np.sum(m_node)
    R = build_rigid_body_modes_3d(mesh.coords, com)

    a_true = np.array([1200.0, -750.0, 9810.0, 3.5, -2.2, 4.8], dtype=np.float64)
    f_ext = (m_vec[:, None] * R) @ a_true

    res = solve_inertia_relief_static(mesh, rho, f_ext, penal=3.0)
    assert isinstance(res, InertiaReliefResult)

    # Compare translation and rotation accelerations in relative terms
    trans_rel = float(np.linalg.norm(res.a_rigid_body[:3] - a_true[:3]) / np.linalg.norm(a_true[:3]))
    rot_rel = float(np.linalg.norm(res.a_rigid_body[3:] - a_true[3:]) / np.linalg.norm(a_true[3:]))
    assert trans_rel < 1e-12
    assert rot_rel < 1e-12
    assert float(np.linalg.norm(res.u_elastic)) < 1e-12
    assert float(np.linalg.norm(res.f_balanced)) < 1e-12 * float(np.linalg.norm(f_ext))
    assert abs(res.compliance_Nmm) < 1e-12


def test_free_free_bending_equilibrium_orthogonality_and_support_invariance() -> None:
    """Free-free bending satisfies equilibrium, mass-orthogonality, and 3-2-1 triplet invariance."""
    mesh = _make_box_mesh(6, 4, 4)
    rho = np.ones(mesh.n_elems, dtype=np.float64)

    # Symmetric tip-down / center-up bending plus lateral asymmetry for full 6-DoF coupling
    f_ext = np.zeros(mesh.n_dof, dtype=np.float64)
    for iy in range(mesh.nny):
        for iz in range(mesh.nnz):
            n_left = _node_id(mesh, 0, iy, iz)
            n_right = _node_id(mesh, mesh.nx, iy, iz)
            n_mid = _node_id(mesh, mesh.nx // 2, iy, iz)
            f_ext[3 * n_left + 2] -= 50.0
            f_ext[3 * n_right + 2] -= 65.0
            f_ext[3 * n_mid + 2] += 80.0
            f_ext[3 * n_right + 1] += 15.0

    # Triplet 1: default corner triplet (0,0,0), (nx,0,0), (0,ny,0)
    res_default = solve_inertia_relief_static(mesh, rho, f_ext, penal=3.0, support_triplet=None)

    # Triplet 2: far opposite-corner non-collinear triplet in a skewed 3D plane
    triplet_alt = (
        _node_id(mesh, mesh.nx, mesh.ny, mesh.nz),
        _node_id(mesh, 0, mesh.ny, 0),
        _node_id(mesh, mesh.nx, 0, 0),
    )
    res_alt = solve_inertia_relief_static(mesh, rho, f_ext, penal=3.0, support_triplet=triplet_alt)

    # Triplet 3: non-collinear triplet purely in the YZ plane (canonical n1:yz, n2:z would be singular)
    triplet_yz = (
        _node_id(mesh, 0, 0, 0),
        _node_id(mesh, 0, mesh.ny, 0),
        _node_id(mesh, 0, 0, mesh.nz),
    )
    res_yz = solve_inertia_relief_static(mesh, rho, f_ext, penal=3.0, support_triplet=triplet_yz)

    K = mesh.assemble_K(rho, penal=3.0)
    m_vec = mesh.lumped_mass_vector(rho)
    l_char = float(np.max(np.linalg.norm(mesh.coords - res_default.com_mm[None, :], axis=1)))
    f_ext_norm = float(np.linalg.norm(f_ext))

    for res in (res_default, res_alt, res_yz):
        f_bal_norm = float(np.linalg.norm(res.f_balanced))
        assert f_bal_norm > 0.0
        eq_rel = float(np.linalg.norm(K @ res.u_elastic - res.f_balanced) / f_bal_norm)
        assert eq_rel < 1e-10
        assert res.rbm_orthogonality_err < 1e-12
        assert res.residual_force_norm / f_ext_norm < 1e-12
        assert (res.residual_moment_norm / l_char) / f_ext_norm < 1e-12
        assert res.compliance_Nmm > 0.0
        strain_energy_2x = float(res.u_elastic @ (K @ res.u_elastic))
        assert abs(res.compliance_Nmm - strain_energy_2x) / res.compliance_Nmm < 1e-10

        # Direct independent check of R_s^T M u_elastic = 0
        R = build_rigid_body_modes_3d(mesh.coords, res.com_mm)
        R_s = R.copy()
        R_s[:, 3:] /= l_char
        mu = m_vec * res.u_elastic
        assert float(np.linalg.norm(R_s.T @ mu) / np.linalg.norm(mu)) < 1e-12

    u_ref_norm = float(np.linalg.norm(res_default.u_elastic))
    rel_diff_alt = float(np.linalg.norm(res_alt.u_elastic - res_default.u_elastic) / u_ref_norm)
    rel_diff_yz = float(np.linalg.norm(res_yz.u_elastic - res_default.u_elastic) / u_ref_norm)
    assert rel_diff_alt < 1e-10
    assert rel_diff_yz < 1e-10
    assert abs(res_alt.compliance_Nmm - res_default.compliance_Nmm) / res_default.compliance_Nmm < 1e-10
    assert abs(res_yz.compliance_Nmm - res_default.compliance_Nmm) / res_default.compliance_Nmm < 1e-10


def test_inertia_relief_input_validation() -> None:
    """Invalid shapes, collinear/duplicate support triplets, and zero mass raise `ValueError`."""
    mesh = _make_box_mesh(4, 2, 2)
    rho = np.ones(mesh.n_elems, dtype=np.float64)
    f_ext = np.ones(mesh.n_dof, dtype=np.float64)

    with pytest.raises(ValueError, match="coords"):
        build_rigid_body_modes_3d(np.zeros((10, 2)), np.zeros(3))
    with pytest.raises(ValueError, match="com"):
        build_rigid_body_modes_3d(mesh.coords, np.zeros(2))
    with pytest.raises(ValueError, match="f_ext"):
        compute_inertia_relief_loads(mesh, rho, np.zeros(mesh.n_dof - 1))
    with pytest.raises(ValueError, match="Total mass"):
        compute_inertia_relief_loads(mesh, np.zeros(mesh.n_elems), f_ext)
    with pytest.raises(ValueError, match="distinct"):
        solve_inertia_relief_static(mesh, rho, f_ext, support_triplet=(0, 0, 1))
    with pytest.raises(ValueError, match="non-collinear"):
        collinear = (_node_id(mesh, 0, 0, 0), _node_id(mesh, 2, 0, 0), _node_id(mesh, 4, 0, 0))
        solve_inertia_relief_static(mesh, rho, f_ext, support_triplet=collinear)
    with pytest.raises(ValueError, match="out of range"):
        solve_inertia_relief_static(mesh, rho, f_ext, support_triplet=(0, 1, mesh.n_nodes))


if __name__ == "__main__":
    mesh_demo = _make_box_mesh(6, 4, 4)
    rho_demo = np.ones(mesh_demo.n_elems, dtype=np.float64)
    f_demo = np.zeros(mesh_demo.n_dof, dtype=np.float64)
    f_demo[3 * _node_id(mesh_demo, 6, 2, 2) + 2] = -1000.0
    result = solve_inertia_relief_static(mesh_demo, rho_demo, f_demo)
    print(f"com_mm={result.com_mm}")
    print(f"a_rigid_body={result.a_rigid_body}")
    print(f"residual_force_norm={result.residual_force_norm:.3e} N")
    print(f"residual_moment_norm={result.residual_moment_norm:.3e} N*mm")
    print(f"rbm_orthogonality_err={result.rbm_orthogonality_err:.3e}")
    print(f"compliance_Nmm={result.compliance_Nmm:.6e} N*mm")
