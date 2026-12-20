"""Unit tests for F-02: UnstructuredMesh3D, `.mdpa`/`.vtk`/`.msh` I/O, and 3D voxelization/SDF."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wht_hto.geometry import (
    StructuredHexMesh3D,
    UnstructuredMesh3D,
    VoxelizationResult,
    bounding_box_fill_ratio,
    export_unstructured_to_mdpa,
    load_unstructured_mesh,
    should_route_to_unstructured,
    voxelize_sdf_fn,
    voxelize_surface_triangles,
    voxelize_unstructured_mesh,
)

# 6-tet Kuhn decomposition matching H8 corner ordering:
# 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
_HEX_TO_6TETS = np.array(
    [
        [0, 1, 2, 6],
        [0, 1, 5, 6],
        [0, 3, 2, 6],
        [0, 3, 7, 6],
        [0, 4, 5, 6],
        [0, 4, 7, 6],
    ],
    dtype=np.int64,
)


def _make_box_hex8_mesh(
    x0: float = 0.0,
    y0: float = 0.0,
    z0: float = 0.0,
    Lx: float = 10.0,
    Ly: float = 20.0,
    Lz: float = 30.0,
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
) -> UnstructuredMesh3D:
    """Build a structured box represented as an `UnstructuredMesh3D(cell_type='hex8')`."""
    smesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=Lx, Ly=Ly, Lz=Lz)
    shift = np.array([x0, y0 + 0.5 * Ly, z0 + 0.5 * Lz], dtype=np.float64)
    return UnstructuredMesh3D(
        coords=smesh.coords + shift,
        conn=smesh.conn.astype(np.int64),
        cell_type="hex8",
        E0=smesh.E0,
        nu=smesh.nu,
        rho_mat=smesh.rho_mat,
    )


def _hex8_to_tet4(hex_mesh: UnstructuredMesh3D) -> UnstructuredMesh3D:
    """Split every hex8 element in a mesh into 6 Kuhn tetrahedra."""
    tet_conn = np.concatenate([hex_mesh.conn[:, loc] for loc in _HEX_TO_6TETS], axis=0)
    return UnstructuredMesh3D(
        coords=hex_mesh.coords.copy(),
        conn=tet_conn,
        cell_type="tet4",
        E0=hex_mesh.E0,
        nu=hex_mesh.nu,
        rho_mat=hex_mesh.rho_mat,
    )


def _write_legacy_vtk(
    path: Path,
    mesh: UnstructuredMesh3D,
    *,
    include_surface_tri: bool = False,
) -> Path:
    """Write a legacy ASCII VTK `UNSTRUCTURED_GRID` file with full FP64 coordinate precision."""
    vtk_type = 10 if mesh.cell_type == "tet4" else 12
    cells: list[tuple[int, list[int]]] = []
    if include_surface_tri:
        cells.append((5, [0, 1, 2]))  # VTK_TRIANGLE (lower-dim, must be ignored)
    for row in mesh.conn:
        cells.append((vtk_type, [int(v) for v in row]))
    total_size = sum(1 + len(nodes) for _, nodes in cells)

    lines = [
        "# vtk DataFile Version 3.0",
        "WHT-HTO Unstructured Test Mesh",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {mesh.n_nodes} double",
    ]
    for x, y, z in mesh.coords:
        lines.append(f"{float(x):.16e} {float(y):.16e} {float(z):.16e}")
    lines.append(f"CELLS {len(cells)} {total_size}")
    for _, nodes in cells:
        lines.append(f"{len(nodes)} " + " ".join(str(v) for v in nodes))
    lines.append(f"CELL_TYPES {len(cells)}")
    for ctype, _ in cells:
        lines.append(str(ctype))
    lines.append(f"CELL_DATA {len(cells)}")
    lines.append("SCALARS dummy double 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend("1.0" for _ in cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_closed_box_triangles(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return outward-oriented closed triangle surface (8 verts, 12 tris) for `[bmin, bmax]`."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # z = z0
            [4, 5, 6], [4, 6, 7],  # z = z1
            [0, 1, 5], [0, 5, 4],  # y = y0
            [2, 3, 7], [2, 7, 6],  # y = y1
            [0, 4, 7], [0, 7, 3],  # x = x0
            [1, 2, 6], [1, 6, 5],  # x = x1
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_l_shape_tet4_mesh() -> UnstructuredMesh3D:
    """Build an L-shaped tet4 mesh covering [0,2]x[0,1]x[0,1] U [0,1]x[1,2]x[0,1]."""
    hex_base = _make_box_hex8_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 1.0, nx=2, ny=2, nz=1)
    centers = hex_base.elem_centers
    # Drop the missing quadrant: x > 1 and y > 1.
    keep = ~((centers[:, 0] > 1.0) & (centers[:, 1] > 1.0))
    kept_conn = hex_base.conn[keep]
    used_nodes, inverse = np.unique(kept_conn, return_inverse=True)
    l_hex = UnstructuredMesh3D(
        coords=hex_base.coords[used_nodes],
        conn=inverse.reshape(-1, 8),
        cell_type="hex8",
    )
    return _hex8_to_tet4(l_hex)


def test_tet4_and_hex8_exact_volumes_and_properties() -> None:
    """Verify exact FP64 volumes (< 1e-12 relative error) and geometric properties for tet4/hex8."""
    Lx, Ly, Lz = 12.5, 7.25, 4.8
    expected_vol = Lx * Ly * Lz
    hex_mesh = _make_box_hex8_mesh(1.0, -2.0, 3.0, Lx, Ly, Lz, nx=2, ny=3, nz=2)
    tet_mesh = _hex8_to_tet4(hex_mesh)

    assert hex_mesh.n_nodes == 3 * 4 * 3
    assert hex_mesh.n_elems == 12
    assert hex_mesh.n_dof == 3 * hex_mesh.n_nodes
    assert np.allclose(hex_mesh.bbox_min, [1.0, -2.0, 3.0], atol=1e-14)
    assert np.allclose(hex_mesh.bbox_max, [1.0 + Lx, -2.0 + Ly, 3.0 + Lz], atol=1e-14)
    assert hex_mesh.elem_centers.shape == (12, 3)

    hex_vol_err = abs(float(np.sum(hex_mesh.elem_volumes)) - expected_vol) / expected_vol
    tet_vol_err = abs(float(np.sum(tet_mesh.elem_volumes)) - expected_vol) / expected_vol
    assert hex_vol_err < 1e-12
    assert tet_vol_err < 1e-12
    assert tet_mesh.n_elems == 6 * hex_mesh.n_elems
    assert np.allclose(hex_mesh.elem_volumes, expected_vol / 12.0, rtol=1e-12, atol=1e-12)

    # Also verify a single unit-box 5-tet split sums to exact volume.
    unit_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [Lx, 0.0, 0.0],
            [Lx, Ly, 0.0],
            [0.0, Ly, 0.0],
            [0.0, 0.0, Lz],
            [Lx, 0.0, Lz],
            [Lx, Ly, Lz],
            [0.0, Ly, Lz],
        ],
        dtype=np.float64,
    )
    five_tet_conn = np.array(
        [
            [0, 1, 3, 4],
            [1, 2, 3, 6],
            [4, 5, 6, 1],
            [4, 6, 7, 3],
            [1, 3, 4, 6],
        ],
        dtype=np.int64,
    )
    five_tet_mesh = UnstructuredMesh3D(coords=unit_coords, conn=five_tet_conn, cell_type="tet4")
    assert abs(float(np.sum(five_tet_mesh.elem_volumes)) - expected_vol) < 1e-12


def test_hex8_distorted_trilinear_volume() -> None:
    """Verify 8-point Gauss quadrature volume on a sheared non-orthogonal parallelepiped."""
    # Shear x += 0.3 * y + 0.2 * z; determinant of shear matrix is 1.0, preserving volume.
    base = _make_box_hex8_mesh(0.0, 0.0, 0.0, 3.0, 4.0, 5.0, nx=1, ny=1, nz=1)
    c = base.coords.copy()
    c[:, 0] += 0.3 * c[:, 1] + 0.2 * c[:, 2]
    sheared = UnstructuredMesh3D(coords=c, conn=base.conn, cell_type="hex8")
    assert abs(float(sheared.elem_volumes[0]) - 60.0) < 1e-12


@pytest.mark.parametrize("cell_type", ["tet4", "hex8"])
def test_mdpa_and_vtk_roundtrip_fp64(tmp_path: Path, cell_type: str) -> None:
    """Lossless FP64 round-trip for `.mdpa` and legacy ASCII `.vtk` (< 1e-12)."""
    hex_mesh = _make_box_hex8_mesh(-1.25, 2.75, 0.3333333333333333, 5.1, 3.7, 2.9, nx=2, ny=1, nz=2)
    mesh = hex_mesh if cell_type == "hex8" else _hex8_to_tet4(hex_mesh)

    mdpa_path = export_unstructured_to_mdpa(mesh, tmp_path / f"box_{cell_type}.mdpa")
    loaded_mdpa = load_unstructured_mesh(mdpa_path, E0=mesh.E0, nu=mesh.nu, rho_mat=mesh.rho_mat)
    assert loaded_mdpa.cell_type == cell_type
    assert np.array_equal(loaded_mdpa.conn, mesh.conn)
    assert float(np.max(np.abs(loaded_mdpa.coords - mesh.coords))) < 1e-12
    assert float(np.max(np.abs(loaded_mdpa.elem_volumes - mesh.elem_volumes))) < 1e-12

    vtk_path = _write_legacy_vtk(tmp_path / f"box_{cell_type}.vtk", mesh, include_surface_tri=True)
    loaded_vtk = load_unstructured_mesh(vtk_path, E0=mesh.E0, nu=mesh.nu, rho_mat=mesh.rho_mat)
    assert loaded_vtk.cell_type == cell_type
    assert np.array_equal(loaded_vtk.conn, mesh.conn)
    assert float(np.max(np.abs(loaded_vtk.coords - mesh.coords))) < 1e-12
    assert float(np.max(np.abs(loaded_vtk.elem_volumes - mesh.elem_volumes))) < 1e-12


def test_mdpa_noncontiguous_node_ids_and_comments(tmp_path: Path) -> None:
    """`.mdpa` parser handles non-contiguous node IDs and inline `//` comments."""
    mdpa = tmp_path / "sparse_tet.mdpa"
    mdpa.write_text(
        "// Header comment\n"
        "Begin Nodes\n"
        "  10 0.0 0.0 0.0 // origin\n"
        "  25 2.0 0.0 0.0\n"
        "  40 0.0 3.0 0.0\n"
        "  99 0.0 0.0 4.0\n"
        "End Nodes\n"
        "Begin Elements SmallDisplacementElement3D4N\n"
        "  7 1 10 25 40 99\n"
        "End Elements\n",
        encoding="utf-8",
    )
    loaded = load_unstructured_mesh(mdpa)
    assert loaded.cell_type == "tet4"
    assert loaded.n_nodes == 4
    assert loaded.n_elems == 1
    assert np.array_equal(loaded.conn, np.array([[0, 1, 2, 3]], dtype=np.int64))
    assert abs(float(loaded.elem_volumes[0]) - 4.0) < 1e-12


def test_gmsh_v22_ascii_tet4_parser(tmp_path: Path) -> None:
    """Parse Gmsh v2.2 ASCII `.msh` with non-contiguous IDs, physical tags, and surface tri."""
    msh_path = tmp_path / "tet_v22.msh"
    msh_path.write_text(
        "$MeshFormat\n"
        "2.2 0 8\n"
        "$EndMeshFormat\n"
        "$Nodes\n"
        "4\n"
        "101 0.0 0.0 0.0\n"
        "105 3.0 0.0 0.0\n"
        "202 0.0 4.0 0.0\n"
        "309 0.0 0.0 5.0\n"
        "$EndNodes\n"
        "$Elements\n"
        "2\n"
        "1 2 2 10 1 101 105 202\n"
        "2 4 2 20 2 101 105 202 309\n"
        "$EndElements\n",
        encoding="utf-8",
    )
    loaded = load_unstructured_mesh(msh_path)
    assert loaded.cell_type == "tet4"
    assert loaded.n_nodes == 4
    assert loaded.n_elems == 1
    assert np.array_equal(loaded.conn, np.array([[0, 1, 2, 3]], dtype=np.int64))
    # Exact right tetrahedron volume: 3 * 4 * 5 / 6 = 10.0
    assert abs(float(loaded.elem_volumes[0]) - 10.0) < 1e-12


def test_loader_error_cases(tmp_path: Path) -> None:
    """Raise ValueError for unsupported extensions or files without 3D volume elements."""
    bad_ext = tmp_path / "mesh.obj"
    bad_ext.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported mesh extension"):
        load_unstructured_mesh(bad_ext)

    empty_mdpa = tmp_path / "tri_only.mdpa"
    empty_mdpa.write_text(
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements SmallDisplacementElement2D3N\n1 1 1 2 3\nEnd Elements\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No supported 3D volume elements"):
        load_unstructured_mesh(empty_mdpa)


def test_voxelize_sdf_sphere_and_hollow_cylinder() -> None:
    """Verify `voxelize_sdf_fn` sphere volume accuracy and hollow-cylinder routing flag."""
    radius = 0.8
    res = voxelize_sdf_fn(
        lambda pts: np.linalg.norm(pts, axis=1) - radius,
        bbox_min=(-1.0, -1.0, -1.0),
        bbox_max=(1.0, 1.0, 1.0),
        nx=24,
        ny=24,
        nz=24,
    )
    assert isinstance(res, VoxelizationResult)
    assert res.design_mask.shape == (24, 24, 24)
    assert np.array_equal(res.void_mask, ~res.design_mask)
    assert res.sdf_3d.dtype == np.float64

    vox_vol = float(np.sum(res.design_mask)) * res.mesh.elem_vol
    exact_vol = (4.0 / 3.0) * math.pi * (radius**3)
    rel_err = abs(vox_vol - exact_vol) / exact_vol
    assert rel_err < 0.05

    # Thin hollow cylinder inside large bounding box -> fill ratio < 0.45 -> route True.
    def hollow_cyl_sdf(pts: np.ndarray) -> np.ndarray:
        r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        d_outer = r - 0.9
        d_inner = 0.7 - r
        return np.maximum(d_outer, d_inner)

    cyl = voxelize_sdf_fn(
        hollow_cyl_sdf,
        bbox_min=(-1.5, -1.5, 0.0),
        bbox_max=(1.5, 1.5, 2.0),
        nx=20,
        ny=20,
        nz=8,
        threshold=0.45,
    )
    assert cyl.fill_ratio == pytest.approx(bounding_box_fill_ratio(cyl.design_mask))
    assert cyl.fill_ratio < 0.45
    assert cyl.route_to_unstructured is True
    assert should_route_to_unstructured(cyl.design_mask, threshold=0.45) is True


def test_voxelize_unstructured_l_shape_tet4_and_hex8() -> None:
    """L-shaped tet4 mesh voxels are True in solid arms and False in missing quadrant."""
    l_tet = _make_l_shape_tet4_mesh()
    res = voxelize_unstructured_mesh(l_tet, nx=8, ny=8, nz=4, threshold=0.8)
    assert res.design_mask.shape == (8, 8, 4)
    assert res.route_to_unstructured is True  # 0.75 < 0.8

    # World voxel centers in [0, 2] x [0, 2] x [0, 1]
    origin_min = np.array([0.0, -0.5 * res.mesh.Ly, -0.5 * res.mesh.Lz], dtype=np.float64)
    wc = (res.mesh.elem_centers + (l_tet.bbox_min - origin_min)).reshape(8, 8, 4, 3)

    arm_x = (wc[:, :, :, 0] > 1.05) & (wc[:, :, :, 1] < 0.95)
    arm_y = (wc[:, :, :, 0] < 0.95) & (wc[:, :, :, 1] > 1.05)
    corner = (wc[:, :, :, 0] < 0.95) & (wc[:, :, :, 1] < 0.95)
    missing = (wc[:, :, :, 0] > 1.05) & (wc[:, :, :, 1] > 1.05)

    assert np.all(res.design_mask[arm_x])
    assert np.all(res.design_mask[arm_y])
    assert np.all(res.design_mask[corner])
    assert not np.any(res.design_mask[missing])
    assert np.all(res.sdf_3d[res.design_mask] <= 0.0)
    assert np.all(res.sdf_3d[res.void_mask] > 0.0)
    assert np.isclose(res.fill_ratio, 0.75, atol=1e-12)

    # Also exercise the hex8 6-tet decomposition + quad boundary path directly.
    box_hex = _make_box_hex8_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0, nx=2, ny=2, nz=2)
    hex_res = voxelize_unstructured_mesh(box_hex, nx=4, ny=4, nz=4)
    assert np.all(hex_res.design_mask)
    assert np.all(hex_res.sdf_3d < 0.0)


def test_voxelize_surface_triangles_closed_box() -> None:
    """Closed triangle box yields negative SDF inside and positive SDF in padded exterior."""
    bmin = (0.0, 0.0, 0.0)
    bmax = (2.0, 2.0, 2.0)
    verts, faces = _make_closed_box_triangles(bmin, bmax)

    # Padding=1.0 -> world grid [-1, 3]^3 with 8^3 voxels (step=0.5):
    # centers at -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75.
    res = voxelize_surface_triangles(verts, faces, nx=8, ny=8, nz=8, padding=1.0)
    origin_min = np.array([0.0, -0.5 * res.mesh.Ly, -0.5 * res.mesh.Lz], dtype=np.float64)
    world_min = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
    wc = (res.mesh.elem_centers + (world_min - origin_min)).reshape(8, 8, 8, 3)

    expected_inside = np.all((wc > 0.0) & (wc < 2.0), axis=-1)
    assert np.array_equal(res.design_mask, expected_inside)
    assert np.array_equal(res.void_mask, ~expected_inside)
    assert np.all(res.sdf_3d[expected_inside] < 0.0)
    assert np.all(res.sdf_3d[~expected_inside] > 0.0)
    # Exact analytical SDF check for axis-aligned box [0, 2]^3
    q = np.maximum(np.maximum(0.0 - wc, wc - 2.0), 0.0)
    out_dist = np.linalg.norm(q, axis=-1)
    in_dist = np.min(np.minimum(wc, 2.0 - wc), axis=-1)
    expected_sdf = np.where(expected_inside, -in_dist, out_dist)
    assert float(np.max(np.abs(res.sdf_3d - expected_sdf))) < 1e-12

    # Odd grid count forces voxel centers onto box centerlines (y=1.0, z=1.0) that hit face diagonals.
    res_odd = voxelize_surface_triangles(verts, faces, nx=7, ny=7, nz=7, padding=1.0)
    origin_min_odd = np.array([0.0, -0.5 * res_odd.mesh.Ly, -0.5 * res_odd.mesh.Lz], dtype=np.float64)
    wc_odd = (res_odd.mesh.elem_centers + (world_min - origin_min_odd)).reshape(7, 7, 7, 3)
    expected_odd = np.all((wc_odd >= 0.0) & (wc_odd <= 2.0), axis=-1)
    assert np.array_equal(res_odd.design_mask, expected_odd)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
