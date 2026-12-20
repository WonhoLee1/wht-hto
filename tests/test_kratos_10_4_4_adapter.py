from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, spsolve

from wht_hto import DesignProblem, DynamicMBDLoadCase, KratosVerificationReport
from wht_hto.geometry import StructuredHexMesh3D
from wht_hto.kratos_adapter import (
    export_structured_hex_to_mdpa,
    is_kratos_available,
    run_kratos_eigenvalue_verification,
    run_kratos_implicit_dynamic_verification,
    run_kratos_static_verification,
)
from wht_hto.kratos_adapter.modal_dynamic import build_kratos_eigen_project_params
from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv


def test_export_kratos_mdpa_1_based_indexing() -> None:
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2)
    with tempfile.TemporaryDirectory() as td:
        mdpa = export_structured_hex_to_mdpa(mesh, Path(td) / "frame.mdpa")
        txt = mdpa.read_text(encoding="utf-8")
        assert "Begin Nodes" in txt
        assert "Begin Elements SmallDisplacementElement3D8N" in txt
        assert "Begin SubModelPart AxisA_Fixed" in txt
        assert f"  {mesh.n_nodes} " in txt


def test_kratos_eigen_params_schema() -> None:
    params = build_kratos_eigen_project_params("frame", n_modes=6)
    assert params["solver_settings"]["solver_type"] == "eigen_value"
    assert params["solver_settings"]["eigensolver_settings"]["number_of_eigenvalues"] == 6


def test_kratos_live_import_when_installed() -> None:
    if not is_kratos_available():
        return  # Skipped automatically when running outside Windows Kratos 10.4.4 venv
    import KratosMultiphysics as KM  # type: ignore

    assert KM.Model() is not None


@pytest.mark.kratos
def test_kratos_modal_lumped_parity_exact() -> None:
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=60.0, Lz=60.0)
    rho = np.full((mesh.nx, mesh.ny, mesh.nz), 0.7, dtype=np.float64)
    rho[3:, :, :] = 0.4

    K = mesh.assemble_K(rho, penal=3.0)
    m_lump = mesh.lumped_mass_vector(rho)
    fixed_dofs = np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)])
    free = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
    evals_ref, _ = eigsh(K[free][:, free], k=3, M=diags(m_lump[free], format="csc"), sigma=0.0, which="LM")
    f_ref = np.sort(np.sqrt(np.maximum(evals_ref, 0.0)) / (2.0 * np.pi))

    res = run_kratos_eigenvalue_verification(mesh, rho, n_modes=3, penal=3.0, lumped_mass=True)
    f_kr = np.asarray(res.frequencies_hz, dtype=np.float64)
    assert f_kr.size == 3
    rel_err = np.abs(f_kr - f_ref) / f_ref
    assert np.max(rel_err) < 1e-10


@pytest.mark.kratos
def test_kratos_modal_consistent_positive() -> None:
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=60.0, Lz=60.0)
    rho = np.full((mesh.nx, mesh.ny, mesh.nz), 0.7, dtype=np.float64)
    rho[3:, :, :] = 0.4

    res_lump = run_kratos_eigenvalue_verification(mesh, rho, n_modes=3, penal=3.0, lumped_mass=True)
    res_cons = run_kratos_eigenvalue_verification(mesh, rho, n_modes=3, penal=3.0, lumped_mass=False)
    fc = res_cons.frequencies_hz
    assert len(fc) == 3
    assert 0.0 < fc[0] <= fc[1] <= fc[2]
    assert abs(fc[0] - res_lump.frequencies_hz[0]) / res_lump.frequencies_hz[0] < 0.15


@pytest.mark.kratos
def test_kratos_static_parity_exact() -> None:
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=60.0, Lz=60.0)
    rho = np.full((mesh.nx, mesh.ny, mesh.nz), 0.65, dtype=np.float64)
    rho[3:, :, :] = 0.4
    f_glob = np.zeros(mesh.n_dof, dtype=np.float64)
    fz_each = -1000.0 / len(mesh.axis_B_nodes)
    for nid0 in mesh.axis_B_nodes:
        f_glob[3 * int(nid0) + 2] = fz_each

    K = mesh.assemble_K(rho, penal=3.0)
    fixed_dofs = np.concatenate([3 * mesh.axis_A_nodes + d for d in range(3)])
    free = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
    u_ref = np.zeros(mesh.n_dof, dtype=np.float64)
    u_ref[free] = spsolve(K[free][:, free], f_glob[free])

    res = run_kratos_static_verification(mesh, rho, f_glob, penal=3.0)
    rel_err = np.linalg.norm(res.u_glob - u_ref) / np.linalg.norm(u_ref)
    assert rel_err < 1e-10
    assert res.vm_max_mpa >= res.vm_p99_mpa > 0.0
    assert res.elem_vm_3d.shape == (6, 2, 2)


@pytest.mark.kratos
def test_kratos_implicit_dynamic_transient_and_stress() -> None:
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    profile = Path(__file__).resolve().parents[1] / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    ts = load_mbd_csv(profile, frame="body", input_units="mm_N_s")
    mesh = StructuredHexMesh3D(nx=6, ny=2, nz=2, Lx=300.0, Ly=60.0, Lz=60.0)
    rho = np.full((mesh.nx, mesh.ny, mesh.nz), 0.55, dtype=np.float64)

    res = run_kratos_implicit_dynamic_verification(mesh, rho, ts, max_steps=15, include_inertia=True)
    assert res.n_steps >= 10
    assert res.peak_disp_mm > 0.0
    assert res.peak_vm_max_mpa >= res.peak_vm_p99_mpa > 0.0
    assert res.kratos_daf > 0.0
    assert res.peak_elem_vm_3d.shape == (6, 2, 2)
    assert np.all(np.isfinite(res.peak_elem_vm_3d))


@pytest.mark.kratos
def test_optimization_result_verify_with_kratos_api() -> None:
    if not is_kratos_available():
        pytest.skip("KratosMultiphysics 10.4.4 not installed")

    profile = Path(__file__).resolve().parents[1] / "data" / "profiles" / "leg_jump_landing_70kg.csv"
    dyn_case = DynamicMBDLoadCase.from_csv(profile, name="Jump", max_esl_cases=2)
    prob = DesignProblem.from_box(nx=6, ny=2, nz=2, Lx=300.0, Ly=60.0, Lz=60.0).add_loadcase(dyn_case)
    opt = prob.solve(vol_frac=0.50, n_iter=3)
    report = opt.verify_with_kratos(dyn_case, n_modes=3, max_steps=10)
    assert isinstance(report, KratosVerificationReport)
    assert len(report.modal.frequencies_hz) == 3
    assert report.transient is not None
    assert report.transient.peak_vm_p99_mpa > 0.0
    assert report.surrogate_gap.freq_gap_pct >= 0.0
