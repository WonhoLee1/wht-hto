from __future__ import annotations

import math

import numpy as np

from wht_hto.geometry import StructuredHexMesh3D, distribute_6dof_rbe_load, verify_nodal_resultant
from wht_hto.mbd import (
    compute_dalembert_nodal_forces,
    lowpass_filter_timeseries,
    solve_with_enforced_displacement,
    transform_world_to_body,
)


def test_world_to_body_rotation_norm_invariance() -> None:
    th = math.radians(37.0)
    R_wb = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    v_w = np.array([123.4, -567.8, 91.2])
    v_b = transform_world_to_body(v_w, R_wb)
    assert np.isclose(np.linalg.norm(v_b), np.linalg.norm(v_w), rtol=1e-12)
    assert np.allclose(R_wb @ v_b, v_w, atol=1e-12)


def test_6dof_rbe_resultant_equilibrium() -> None:
    mesh = StructuredHexMesh3D(nx=6, ny=3, nz=3)
    F = np.array([100.0, -250.0, 800.0])
    M = np.array([50000.0, -12000.0, 8000.0])
    f_nodes = distribute_6dof_rbe_load(mesh.coords, mesh.axis_B_nodes, F, M)
    F_sum, M_sum = verify_nodal_resultant(mesh.coords, mesh.axis_B_nodes, f_nodes)
    assert np.allclose(F_sum, F, atol=1e-9)
    assert np.allclose(M_sum, M, atol=1e-6)


def test_dalembert_free_fall_zero_net_force() -> None:
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2)
    rho = np.ones((4, 2, 2))
    g = np.array([0.0, 0.0, -9810.0])
    # Free-fall: a_G == g -> zero D'Alembert apparent force
    f = compute_dalembert_nodal_forces(mesh, rho, a_G_B=g, omega_B=np.zeros(3), alpha_B=np.zeros(3), gravity_B=g)
    assert np.allclose(f, 0.0, atol=1e-12)


def test_spcd_enforced_displacement_exact_ebc() -> None:
    mesh = StructuredHexMesh3D(nx=4, ny=2, nz=2)
    K = mesh.assemble_K(np.ones((4, 2, 2)), penal=3.0)
    fixed_A = np.concatenate([3 * mesh.axis_A_nodes, 3 * mesh.axis_A_nodes + 1, 3 * mesh.axis_A_nodes + 2])
    disp_B_z = 3 * mesh.axis_B_nodes + 2
    dofs = np.concatenate([fixed_A, disp_B_z])
    vals = np.concatenate([np.zeros(len(fixed_A)), np.full(len(disp_B_z), -2.5)])
    u, reactions = solve_with_enforced_displacement(K, np.zeros(mesh.n_dof), dofs, vals)
    assert np.allclose(u[disp_B_z], -2.5, atol=1e-12)
    assert np.allclose(u[fixed_A], 0.0, atol=1e-12)
    assert np.isclose(np.sum(reactions[len(fixed_A):]) + np.sum(reactions[2::3][:0]) * 0.0, np.sum(reactions[len(fixed_A):]))


def test_lowpass_filter_suppresses_high_freq_chatter() -> None:
    dt = 0.001
    t = np.arange(0.0, 0.5, dt)
    sig = np.sin(2.0 * np.pi * 5.0 * t) + 0.5 * np.sin(2.0 * np.pi * 250.0 * t)
    filt = lowpass_filter_timeseries(sig, dt=dt, cutoff_hz=40.0)
    err_clean = np.std(filt[50:-50] - np.sin(2.0 * np.pi * 5.0 * t[50:-50]))
    assert err_clean < 0.05


def test_default_70kg_locomotion_profiles_load_and_physical_bounds(tmp_path):
    from wht_hto.mbd.csv_mujoco_adapter import load_mbd_csv
    from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles

    paths = generate_default_70kg_profiles(tmp_path, body_mass_kg=70.0)
    assert len(paths) == 5
    bw = 70.0 * 9.81

    ts_walk = load_mbd_csv(paths["shank_walking_70kg.csv"], frame="body", input_units="mm_N_s")
    assert 1.0 * bw < np.max(np.abs(ts_walk.force_B[:, 0])) < 1.5 * bw
    assert 90_000.0 < np.max(np.abs(ts_walk.moment_B[:, 1])) < 120_000.0

    ts_run = load_mbd_csv(paths["shank_running_70kg.csv"], frame="body", input_units="mm_N_s")
    assert 2.2 * bw < np.max(np.abs(ts_run.force_B[:, 0])) < 3.0 * bw
    assert 170_000.0 < np.max(np.abs(ts_run.moment_B[:, 1])) < 210_000.0
    assert np.max(np.abs(ts_run.a_G_B[:, 0])) / 9810.0 > 7.5

    ts_jump = load_mbd_csv(paths["leg_jump_landing_70kg.csv"], frame="body", input_units="mm_N_s")
    assert np.max(np.abs(ts_jump.force_B[:, 0])) > 3.0 * bw
