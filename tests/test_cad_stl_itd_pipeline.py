"""End-to-end tests for external CAD/STL/OBJ upload -> sub-cell +ITD voxelization -> TO -> STL export."""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    export_structured_stl,
    load_surface_mesh,
    parse_surface_mesh_bytes,
)


def _write_box_obj(path: Path, lx: float = 60.0, ly: float = 20.0, lz: float = 20.0) -> Path:
    """Write a closed quad-based Wavefront OBJ box to test quad fan triangulation & parsing."""
    verts = [
        (0.0, -0.5 * ly, -0.5 * lz),
        (lx, -0.5 * ly, -0.5 * lz),
        (lx, 0.5 * ly, -0.5 * lz),
        (0.0, 0.5 * ly, -0.5 * lz),
        (0.0, -0.5 * ly, 0.5 * lz),
        (lx, -0.5 * ly, 0.5 * lz),
        (lx, 0.5 * ly, 0.5 * lz),
        (0.0, 0.5 * ly, 0.5 * lz),
    ]
    quads = [
        (1, 4, 3, 2),
        (5, 6, 7, 8),
        (1, 2, 6, 5),
        (3, 4, 8, 7),
        (1, 5, 8, 4),
        (2, 3, 7, 6),
    ]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c} {d}" for a, b, c, d in quads)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_l_shape_stl(path: Path, *, binary: bool = True) -> Path:
    """Export an L-shaped voxel domain as a watertight STL file."""
    nx, ny, nz = 6, 3, 5
    xs = np.linspace(0.0, 60.0, nx + 1)
    ys = np.linspace(-15.0, 15.0, ny + 1)
    zs = np.linspace(-25.0, 25.0, nz + 1)
    rho = np.ones((nx, ny, nz), dtype=np.float64)
    rho[3:, :, 2:] = 0.0  # notch cutout
    return export_structured_stl(path, xs, ys, zs, rho, threshold=0.5, smooth_iters=0, binary=binary)


def test_surface_mesh_io_binary_ascii_stl_and_obj_roundtrip(tmp_path: Path) -> None:
    """Binary STL, ASCII STL, and quad OBJ all parse into canonical deduplicated FP64 meshes."""
    stl_bin = _make_l_shape_stl(tmp_path / "l_bin.stl", binary=True)
    stl_asc = _make_l_shape_stl(tmp_path / "l_asc.stl", binary=False)
    obj_box = _write_box_obj(tmp_path / "box.obj", lx=60.0, ly=20.0, lz=20.0)

    vb, fb = load_surface_mesh(stl_bin)
    va, fa = load_surface_mesh(stl_asc)
    vo, fo = load_surface_mesh(obj_box)

    assert vb.shape == va.shape
    assert fb.shape == fa.shape
    assert np.allclose(vb.min(axis=0), [0.0, -15.0, -25.0], atol=1e-5)
    assert np.allclose(vb.max(axis=0), [60.0, 15.0, 25.0], atol=1e-5)
    assert np.allclose(va.min(axis=0), vb.min(axis=0), atol=1e-5)
    assert np.allclose(va.max(axis=0), vb.max(axis=0), atol=1e-5)

    assert vo.shape == (8, 3)
    assert fo.shape == (12, 3)
    assert np.allclose(vo.max(axis=0) - vo.min(axis=0), [60.0, 20.0, 20.0], atol=1e-8)

    # Raw byte parser parity
    vb2, fb2 = parse_surface_mesh_bytes(stl_bin.read_bytes(), "l_bin.stl")
    assert np.array_equal(vb, vb2) and np.array_equal(fb, fb2)


def test_from_surface_mesh_subcell_vol_frac_and_itd_solve(tmp_path: Path) -> None:
    """DesignProblem.from_surface_mesh builds fractional sub-cell weights and solves with 0.0 +ITD leakage."""
    stl_path = _make_l_shape_stl(tmp_path / "bracket_subcell.stl", binary=True)
    # Non-commensurate grid count (7x4x5) creates genuine partial boundary cells along the notch.
    prob = DesignProblem.from_surface_mesh(stl_path, nx=7, ny=4, nz=5, n_sub=2)
    assert prob.elem_vol_frac is not None
    assert prob.elem_vol_frac.shape == (7, 4, 5)
    assert np.any((prob.elem_vol_frac > 1e-4) & (prob.elem_vol_frac < 0.9999))

    prob.add_loadcase(ForceLoadCase(name="TipZ", force_N=(0.0, 0.0, -300.0)))
    res = prob.solve(vol_frac=0.45, n_iter=2, solver_mode="hidenn_pcg", use_itd_bc=True, optimizer="oc")

    assert res.metadata["use_itd_bc"] is True
    assert res.metadata["has_subcell_vol_frac"] is True
    assert res.metadata["itd_bc_leakage"] == 0.0
    assert len(res.audit_checks) == 5

    out_stl = res.export_stl(tmp_path / "bracket_opt.stl", threshold=0.35, smooth_iters=0)
    assert out_stl.exists() and out_stl.stat().st_size > 84


def test_studio_cad_upload_preview_and_run_pipeline(tmp_path: Path) -> None:
    """Studio upload_cad_mesh registers CAD_<id>, preserves 8 base models, previews, and runs with +ITD."""
    from app.server import (
        RunJobRequest,
        UploadCadRequest,
        _execute_request_core,
        get_models,
        upload_cad_mesh,
    )

    stl_path = _make_l_shape_stl(tmp_path / "studio_part.stl", binary=True)
    b64 = base64.b64encode(stl_path.read_bytes()).decode("ascii")

    resp = upload_cad_mesh(
        UploadCadRequest(filename="studio_part.stl", content_b64=b64, nx=8, ny=4, nz=4, n_sub=2)
    )
    cad_id = resp["cad"]["id"]
    assert cad_id.startswith("CAD_")
    assert resp["preview"]["model"]["id"] == cad_id
    assert len(resp["preview"]["voxels"]) > 0

    models_info = get_models()
    assert len(models_info["models"]) == 14
    assert any(c["id"] == cad_id for c in models_info["uploaded_cads"])

    payload, res_obj, _ = _execute_request_core(
        RunJobRequest(
            model_id=cad_id,
            analysis_type="static",
            nx=8,
            ny=4,
            nz=4,
            n_iter=2,
            vol_frac=0.45,
            optimizer="oc",
            solver_mode="hidenn_pcg",
            use_itd_bc=True,
        )
    )
    assert payload["solver_info"]["use_itd_bc"] is True
    assert payload["solver_info"]["itd_bc_leakage"] == 0.0
    assert res_obj.metadata["has_subcell_vol_frac"] is True
    assert len(payload["audit_checks"]) == 5
