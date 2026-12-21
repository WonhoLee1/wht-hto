"""Tests for watertight CAD STL export (binary/ASCII + Taubin) and Kratos 1-step auto-polish."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from wht_hto.api import DesignProblem
from wht_hto.kratos_adapter.mdpa_bridge import is_kratos_available
from wht_hto.loadcases import ForceLoadCase
from wht_hto.verification.surrogate_gap_check import evaluate_surrogate_gap
from wht_hto.visualization.vtk_stl_exporter import (
    export_structured_stl,
    extract_voxel_surface_mesh,
)


def _signed_volume_from_triangles(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Compute exact signed enclosed volume of a closed triangle mesh via divergence theorem."""
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _read_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n_tri = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n_tri
    dt = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    recs = np.frombuffer(raw[84:], dtype=dt)
    normals = recs["normal"].astype(np.float64)
    verts = np.stack([recs["v0"], recs["v1"], recs["v2"]], axis=1).astype(np.float64)
    return normals, verts


def test_export_structured_stl_binary_and_ascii(tmp_path: Path) -> None:
    """Verify outward watertight winding, exact binary byte size, Taubin smoothing, and ASCII STL."""
    nx, ny, nz = 6, 4, 4
    xs = np.linspace(0.0, 60.0, nx + 1, dtype=np.float64)
    ys = np.linspace(-20.0, 20.0, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, 40.0, nz + 1, dtype=np.float64)
    dx, dy, dz = 10.0, 10.0, 10.0

    # Hollow L-shaped voxel block with internal cavity tests all 6 face directions
    rho = np.zeros((nx, ny, nz), dtype=np.float64)
    rho[:, :, :] = 1.0
    rho[2:4, 1:3, 1:3] = 0.0
    rho[4:, 2:, 2:] = 0.0
    exact_vol = float(np.sum(rho >= 0.45) * dx * dy * dz)

    # 1. Exact unsmoothed mesh volume == exact solid voxel volume (< 1e-10)
    verts_0, tris_0 = extract_voxel_surface_mesh(rho, xs, ys, zs, threshold=0.45, smooth_iters=0)
    vol_0 = _signed_volume_from_triangles(verts_0, tris_0)
    assert abs(vol_0 - exact_vol) / exact_vol < 1e-10

    stl_bin0 = export_structured_stl(
        tmp_path / "topo_raw.stl", xs, ys, zs, rho, threshold=0.45, smooth_iters=0, binary=True
    )
    normals_0, tv_0 = _read_binary_stl(stl_bin0)
    assert tv_0.shape[0] == tris_0.shape[0]
    assert np.all(np.isfinite(normals_0))
    assert np.allclose(np.linalg.norm(normals_0, axis=1), 1.0, atol=1e-5)

    # 2. Taubin volume-preserving smoothing (smooth_iters=2) preserves volume within < 10%
    verts_s, tris_s = extract_voxel_surface_mesh(rho, xs, ys, zs, threshold=0.45, smooth_iters=2)
    vol_s = _signed_volume_from_triangles(verts_s, tris_s)
    assert abs(vol_s - exact_vol) / exact_vol < 0.10

    stl_bin2 = export_structured_stl(
        tmp_path / "topo_smooth.stl", xs, ys, zs, rho, threshold=0.45, smooth_iters=2, binary=True
    )
    normals_2, tv_2 = _read_binary_stl(stl_bin2)
    assert tv_2.shape[0] == tris_s.shape[0]
    assert np.all(np.isfinite(normals_2))
    assert np.allclose(np.linalg.norm(normals_2, axis=1), 1.0, atol=1e-5)

    # 3. ASCII STL format and facet count
    stl_ascii = export_structured_stl(
        tmp_path / "topo_smooth_ascii.stl",
        xs,
        ys,
        zs,
        rho,
        threshold=0.45,
        smooth_iters=2,
        binary=False,
        solid_name="unit_test_topo",
    )
    text = stl_ascii.read_text(encoding="utf-8")
    assert text.startswith("solid unit_test_topo")
    assert text.rstrip().endswith("endsolid unit_test_topo")
    assert text.count("facet normal ") == tris_s.shape[0]

    # 4. Empty mesh raises ValueError
    with pytest.raises(ValueError, match="No solid voxels"):
        export_structured_stl(tmp_path / "empty.stl", xs, ys, zs, np.zeros_like(rho), threshold=0.45)

    # 5. OptimizationResult.export_stl() end-to-end
    prob = DesignProblem.from_box(nx=6, ny=3, nz=3, Lx=120.0, Ly=60.0, Lz=60.0)
    prob.add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -500.0)))
    res = prob.solve(vol_frac=0.45, n_iter=3, solver_mode="fem_3d")
    out_stl = res.export_stl(tmp_path / "api_result.stl", smooth_iters=2, binary=True)
    assert out_stl.exists() and out_stl.stat().st_size > 84


@pytest.mark.kratos
def test_kratos_polish_closed_loop() -> None:
    """Verify automatic Kratos 10.4.4 1-step polish skip and live triggered execution."""
    if not is_kratos_available():
        pytest.skip("Kratos 10.4.4 not installed.")

    prob = DesignProblem.from_box(nx=10, ny=4, nz=4, Lx=200.0, Ly=60.0, Lz=60.0)
    prob.add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -800.0)))
    res = prob.solve(vol_frac=0.45, n_iter=20, solver_mode="hidenn_td", pgd_n_modes=8)

    # Case 1: Gap within threshold -> polish skipped
    gap_ok = evaluate_surrogate_gap(res.max_disp_mm, res.max_disp_mm * 1.02, res.f1_hz, res.f1_hz * 1.01, gap_alert_pct=10.0)
    assert not gap_ok.requires_kratos_polish
    res_skip = prob.polish_with_kratos(res, n_polish_iter=2, gap_report=gap_ok)
    assert res_skip.metadata["kratos_polish"]["triggered"] is False
    assert len(res_skip.audit_checks) == 5

    # Case 2: Gap above threshold -> live Kratos polish triggered
    gap_bad = evaluate_surrogate_gap(res.max_disp_mm, res.max_disp_mm * 1.35, res.f1_hz, res.f1_hz * 1.25, gap_alert_pct=10.0)
    assert gap_bad.requires_kratos_polish
    res_pol = prob.polish_with_kratos(res, n_polish_iter=2, gap_report=gap_bad)
    kp = res_pol.metadata["kratos_polish"]
    assert kp["triggered"] is True
    assert kp["n_polish_iter"] == 2
    assert np.isfinite(kp["kratos_vm_p99_mpa"]) and kp["kratos_vm_p99_mpa"] > 0.0
    assert len(res_pol.audit_checks) == 5
    assert res_pol.connectivity.hubs_connected_26 is True
    assert len(res_pol.compliance_history) == len(res.compliance_history) + 2
