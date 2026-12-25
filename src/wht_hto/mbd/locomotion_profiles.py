"""Literature-grounded 70 kgf humanoid lower-limb MBD load & motion profile generator (mm-N-s units).

References:
  - Hamner & Delp (2013), J. Biomechanics: Running vertical GRF (2.1-2.6 BW), A-P GRF (0.13-0.34 BW).
  - Stergiou et al., Joint Kinetics of Ankle & Knee Running: Ankle PF ~2.74 Nm/kg, Knee Ext ~2.52 Nm/kg.
  - Cereatti et al. (2024), J. Biomechanics: Peak tibial acceleration ~3g (walking) to ~11g (running).
  - Normative level walking (1.2-1.4 m/s): Vertical GRF 1.15-1.18 BW M-curve, Ankle PF ~1.5 Nm/kg, Knee Ext ~0.7 Nm/kg.

Coordinate convention (Body frame, mm-N-s-MPa-tonne):
  - X: Longitudinal link axis (proximal -> distal, mm)
  - Y: Medial-Lateral / Sagittal pitch axis (flexion/extension torque My in N*mm)
  - Z: Anterior-Posterior axis (sagittal shear Fz in N)
  - Units: t [s], F [N], M [N*mm], a_G & g [mm/s^2], omega [rad/s], alpha [rad/s^2]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

G_MM_S2 = 9810.0


def _gauss(phase: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((phase - mu) / sigma) ** 2)


def _to_dataframe(
    t: np.ndarray,
    F: np.ndarray,
    M: np.ndarray,
    aG: np.ndarray,
    om: np.ndarray,
    al: np.ndarray,
    g_body: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": t,
            "Fx": F[:, 0], "Fy": F[:, 1], "Fz": F[:, 2],
            "Mx": M[:, 0], "My": M[:, 1], "Mz": M[:, 2],
            "ax_G": aG[:, 0], "ay_G": aG[:, 1], "az_G": aG[:, 2],
            "wx": om[:, 0], "wy": om[:, 1], "wz": om[:, 2],
            "alphax": al[:, 0], "alphay": al[:, 1], "alphaz": al[:, 2],
            "gx": g_body[:, 0], "gy": g_body[:, 1], "gz": g_body[:, 2],
        }
    )


def _gravity_body_from_pitch(pitch_rad: np.ndarray) -> np.ndarray:
    """Project world gravity (0, 0, -g) into link body frame pitched by theta(t) about Y."""
    g_b = np.zeros((len(pitch_rad), 3), dtype=np.float64)
    g_b[:, 0] = -G_MM_S2 * np.cos(pitch_rad)
    g_b[:, 2] = -G_MM_S2 * np.sin(pitch_rad)
    return g_b


def generate_shank_walking_profile(body_mass_kg: float = 70.0, dt: float = 0.001) -> pd.DataFrame:
    """70 kgf level walking (1.3 m/s, T=1.05 s) shank/tibia body-frame 6-DoF load & motion profile."""
    bw = body_mass_kg * 9.81  # N (~686.7 N)
    T = 1.05
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=np.float64)
    ph = t / T  # gait phase [0, 1]

    # Axial compression (M-curve: 1.15 BW heel strike, 1.18 BW push-off)
    F = np.zeros((len(t), 3), dtype=np.float64)
    F[:, 0] = -bw * (1.15 * _gauss(ph, 0.14, 0.075) + 0.35 * _gauss(ph, 0.32, 0.10) + 1.18 * _gauss(ph, 0.48, 0.075))
    F[:, 1] = bw * (0.07 * _gauss(ph, 0.16, 0.08) - 0.05 * _gauss(ph, 0.48, 0.08))
    F[:, 2] = bw * (-0.20 * _gauss(ph, 0.12, 0.055) + 0.22 * _gauss(ph, 0.50, 0.06))

    # Moments [N*mm]: sagittal plantarflexion/knee pitch My (~1.5 Nm/kg = 105,000 N*mm)
    M = np.zeros((len(t), 3), dtype=np.float64)
    M[:, 0] = body_mass_kg * 1000.0 * (0.22 * _gauss(ph, 0.46, 0.08))  # axial torsion
    M[:, 1] = body_mass_kg * 1000.0 * (-0.30 * _gauss(ph, 0.08, 0.04) + 1.50 * _gauss(ph, 0.48, 0.075))
    M[:, 2] = body_mass_kg * 1000.0 * (0.25 * _gauss(ph, 0.16, 0.08) + 0.20 * _gauss(ph, 0.48, 0.08))

    # Shank sagittal pitch angle theta(t), angular velocity wy, angular acceleration alphay
    theta = 0.42 * np.sin(2.0 * np.pi * ph - 0.5) - 0.15 * np.sin(4.0 * np.pi * ph)
    wy = np.gradient(theta, dt)
    ay_ang = np.gradient(wy, dt)
    om = np.column_stack([0.15 * wy, wy, 0.10 * wy])
    al = np.column_stack([0.15 * ay_ang, ay_ang, 0.10 * ay_ang])

    # Tibial linear acceleration: ~3g impact shock at heel strike + swing inertia
    aG = np.zeros((len(t), 3), dtype=np.float64)
    aG[:, 0] = G_MM_S2 * (3.0 * _gauss(ph, 0.03, 0.012) - 0.8 * _gauss(ph, 0.62, 0.06))
    aG[:, 1] = G_MM_S2 * (0.4 * _gauss(ph, 0.03, 0.015))
    aG[:, 2] = G_MM_S2 * (-1.4 * _gauss(ph, 0.03, 0.014) + 1.6 * _gauss(ph, 0.72, 0.08) - 1.2 * _gauss(ph, 0.94, 0.05))

    return _to_dataframe(t, F, M, aG, om, al, _gravity_body_from_pitch(theta))


def generate_shank_running_profile(body_mass_kg: float = 70.0, dt: float = 0.001) -> pd.DataFrame:
    """70 kgf running (3.5 m/s, T=0.72 s, stance 35%) shank/tibia 6-DoF load & motion profile."""
    bw = body_mass_kg * 9.81
    T = 0.72
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=np.float64)
    ph = t / T

    # Running GRF: impact transient (1.6 BW at 5%) + active peak (2.5 BW at 16%)
    F = np.zeros((len(t), 3), dtype=np.float64)
    F[:, 0] = -bw * (1.25 * _gauss(ph, 0.045, 0.014) + 2.45 * _gauss(ph, 0.16, 0.062))
    F[:, 1] = bw * (0.14 * _gauss(ph, 0.14, 0.055) - 0.10 * _gauss(ph, 0.25, 0.05))
    F[:, 2] = bw * (-0.32 * _gauss(ph, 0.09, 0.035) + 0.30 * _gauss(ph, 0.24, 0.045))

    # Ankle PF peak ~2.74 Nm/kg (~192,000 N*mm at 70 kg)
    M = np.zeros((len(t), 3), dtype=np.float64)
    M[:, 0] = body_mass_kg * 1000.0 * (0.45 * _gauss(ph, 0.16, 0.055))
    M[:, 1] = body_mass_kg * 1000.0 * (-0.45 * _gauss(ph, 0.04, 0.018) + 2.74 * _gauss(ph, 0.18, 0.058))
    M[:, 2] = body_mass_kg * 1000.0 * (0.42 * _gauss(ph, 0.15, 0.055))

    theta = 0.78 * np.sin(2.0 * np.pi * ph - 0.4) - 0.25 * np.sin(4.0 * np.pi * ph)
    wy = np.gradient(theta, dt)
    ay_ang = np.gradient(wy, dt)
    om = np.column_stack([0.12 * wy, wy, 0.10 * wy])
    al = np.column_stack([0.12 * ay_ang, ay_ang, 0.10 * ay_ang])

    # Tibial shock ~8.5g at initial contact (literature 3g walk -> ~11g run)
    aG = np.zeros((len(t), 3), dtype=np.float64)
    aG[:, 0] = G_MM_S2 * (8.5 * _gauss(ph, 0.035, 0.010) - 2.2 * _gauss(ph, 0.36, 0.05))
    aG[:, 1] = G_MM_S2 * (1.2 * _gauss(ph, 0.035, 0.012))
    aG[:, 2] = G_MM_S2 * (-3.8 * _gauss(ph, 0.035, 0.012) + 3.2 * _gauss(ph, 0.62, 0.08) - 2.8 * _gauss(ph, 0.90, 0.05))

    return _to_dataframe(t, F, M, aG, om, al, _gravity_body_from_pitch(theta))


def generate_thigh_running_profile(body_mass_kg: float = 70.0, dt: float = 0.001) -> pd.DataFrame:
    """70 kgf running (3.5 m/s, T=0.72 s) thigh/femur link 6-DoF load & motion profile (knee/hip moments)."""
    bw = body_mass_kg * 9.81
    T = 0.72
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=np.float64)
    ph = t / T

    F = np.zeros((len(t), 3), dtype=np.float64)
    F[:, 0] = -bw * (0.90 * _gauss(ph, 0.05, 0.018) + 2.35 * _gauss(ph, 0.16, 0.065))
    F[:, 1] = bw * (0.18 * _gauss(ph, 0.15, 0.06))
    F[:, 2] = bw * (-0.38 * _gauss(ph, 0.10, 0.04) + 0.34 * _gauss(ph, 0.25, 0.05))

    # Knee extension peak ~2.52 Nm/kg (~176,400 N*mm) + late-swing hip/knee flexion braking
    M = np.zeros((len(t), 3), dtype=np.float64)
    M[:, 0] = body_mass_kg * 1000.0 * (0.55 * _gauss(ph, 0.16, 0.06))
    M[:, 1] = body_mass_kg * 1000.0 * (2.52 * _gauss(ph, 0.15, 0.055) - 1.20 * _gauss(ph, 0.86, 0.06))
    M[:, 2] = body_mass_kg * 1000.0 * (0.65 * _gauss(ph, 0.16, 0.06))  # frontal hip abduction

    theta = 0.62 * np.sin(2.0 * np.pi * ph + 0.25) - 0.12 * np.sin(4.0 * np.pi * ph)
    wy = np.gradient(theta, dt)
    ay_ang = np.gradient(wy, dt)
    om = np.column_stack([0.10 * wy, wy, 0.08 * wy])
    al = np.column_stack([0.10 * ay_ang, ay_ang, 0.08 * ay_ang])

    aG = np.zeros((len(t), 3), dtype=np.float64)
    aG[:, 0] = G_MM_S2 * (4.5 * _gauss(ph, 0.045, 0.015) - 1.5 * _gauss(ph, 0.38, 0.06))
    aG[:, 1] = G_MM_S2 * (0.8 * _gauss(ph, 0.05, 0.02))
    aG[:, 2] = G_MM_S2 * (-2.4 * _gauss(ph, 0.05, 0.02) + 2.6 * _gauss(ph, 0.58, 0.09) - 2.1 * _gauss(ph, 0.88, 0.06))

    return _to_dataframe(t, F, M, aG, om, al, _gravity_body_from_pitch(theta))


def generate_ankle_multigait_profile(body_mass_kg: float = 70.0, dt: float = 0.001) -> pd.DataFrame:
    """70 kgf ankle-foot link profile combining walking push-off & running impact/inversion loads (1.0 s)."""
    bw = body_mass_kg * 9.81
    T = 1.00
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=np.float64)
    ph = t / T

    F = np.zeros((len(t), 3), dtype=np.float64)
    # First half: walk stance; second half: running strike + push-off
    F[:, 0] = -bw * (1.15 * _gauss(ph, 0.15, 0.05) + 1.18 * _gauss(ph, 0.35, 0.05) + 2.50 * _gauss(ph, 0.72, 0.045))
    F[:, 1] = bw * (0.10 * _gauss(ph, 0.25, 0.06) - 0.22 * _gauss(ph, 0.70, 0.04))
    F[:, 2] = bw * (-0.20 * _gauss(ph, 0.14, 0.04) + 0.22 * _gauss(ph, 0.36, 0.04) - 0.34 * _gauss(ph, 0.67, 0.025) + 0.32 * _gauss(ph, 0.77, 0.03))

    M = np.zeros((len(t), 3), dtype=np.float64)
    M[:, 0] = body_mass_kg * 1000.0 * (0.25 * _gauss(ph, 0.34, 0.05) + 0.45 * _gauss(ph, 0.72, 0.04))
    M[:, 1] = body_mass_kg * 1000.0 * (1.53 * _gauss(ph, 0.35, 0.05) + 2.74 * _gauss(ph, 0.74, 0.045))
    M[:, 2] = body_mass_kg * 1000.0 * (0.25 * _gauss(ph, 0.35, 0.05) + 0.36 * _gauss(ph, 0.71, 0.04))  # inversion/eversion

    theta = 0.35 * np.sin(2.0 * np.pi * ph) + 0.25 * np.sin(4.0 * np.pi * ph)
    wy = np.gradient(theta, dt)
    ay_ang = np.gradient(wy, dt)
    om = np.column_stack([0.20 * wy, wy, 0.15 * wy])
    al = np.column_stack([0.20 * ay_ang, ay_ang, 0.15 * ay_ang])

    aG = np.zeros((len(t), 3), dtype=np.float64)
    aG[:, 0] = G_MM_S2 * (3.0 * _gauss(ph, 0.11, 0.015) + 9.5 * _gauss(ph, 0.65, 0.008))
    aG[:, 1] = G_MM_S2 * (1.5 * _gauss(ph, 0.65, 0.010))
    aG[:, 2] = G_MM_S2 * (-1.5 * _gauss(ph, 0.11, 0.015) - 4.2 * _gauss(ph, 0.65, 0.010))

    return _to_dataframe(t, F, M, aG, om, al, _gravity_body_from_pitch(theta))


def generate_leg_jump_landing_profile(body_mass_kg: float = 70.0, dt: float = 0.001) -> pd.DataFrame:
    """70 kgf jump-landing impact profile (0.40 s, 3.2 BW sharp shock) ideal for static-vs-dynamic DAF/ESL tests."""
    bw = body_mass_kg * 9.81
    T = 0.40
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=np.float64)

    # Sharp landing impact at t=0.05 s (rise ~15 ms) + rebound oscillation
    F = np.zeros((len(t), 3), dtype=np.float64)
    F[:, 0] = -bw * (3.20 * _gauss(t, 0.055, 0.012) + 1.40 * _gauss(t, 0.13, 0.035))
    F[:, 1] = bw * (0.20 * _gauss(t, 0.055, 0.014))
    F[:, 2] = bw * (-0.48 * _gauss(t, 0.055, 0.012) + 0.25 * _gauss(t, 0.14, 0.03))

    M = np.zeros((len(t), 3), dtype=np.float64)
    M[:, 0] = body_mass_kg * 1000.0 * (0.55 * _gauss(t, 0.06, 0.015))
    M[:, 1] = body_mass_kg * 1000.0 * (3.10 * _gauss(t, 0.06, 0.016) + 1.20 * _gauss(t, 0.15, 0.04))
    M[:, 2] = body_mass_kg * 1000.0 * (0.60 * _gauss(t, 0.06, 0.015))

    theta = 0.55 * np.exp(-((t - 0.12) / 0.08) ** 2)
    wy = np.gradient(theta, dt)
    ay_ang = np.gradient(wy, dt)
    om = np.column_stack([0.10 * wy, wy, 0.10 * wy])
    al = np.column_stack([0.10 * ay_ang, ay_ang, 0.10 * ay_ang])

    aG = np.zeros((len(t), 3), dtype=np.float64)
    aG[:, 0] = G_MM_S2 * (11.0 * _gauss(t, 0.052, 0.008) - 2.0 * _gauss(t, 0.12, 0.025))
    aG[:, 1] = G_MM_S2 * (1.8 * _gauss(t, 0.052, 0.010))
    aG[:, 2] = G_MM_S2 * (-4.5 * _gauss(t, 0.052, 0.009))

    return _to_dataframe(t, F, M, aG, om, al, _gravity_body_from_pitch(theta))


def generate_default_70kg_profiles(output_dir: str | Path, body_mass_kg: float = 70.0) -> dict[str, Path]:
    """Generate all 5 literature-grounded 70 kgf humanoid lower-limb CSV profiles in mm-N-s units."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    builders = {
        "shank_walking_70kg.csv": generate_shank_walking_profile,
        "shank_running_70kg.csv": generate_shank_running_profile,
        "thigh_running_70kg.csv": generate_thigh_running_profile,
        "ankle_multigait_70kg.csv": generate_ankle_multigait_profile,
        "leg_jump_landing_70kg.csv": generate_leg_jump_landing_profile,
    }
    paths: dict[str, Path] = {}
    for fname, fn in builders.items():
        df = fn(body_mass_kg=body_mass_kg)
        fpath = out / fname
        df.to_csv(fpath, index=False, float_format="%.6g", encoding="utf-8")
        paths[fname] = fpath
    return paths


if __name__ == "__main__":
    created = generate_default_70kg_profiles(Path("data/profiles"), body_mass_kg=70.0)
    for v in created.values():
        print(f"Generated {v}")
