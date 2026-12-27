"""Generate 5 real curved 3D CAD benchmark geometries (``A01``~``A05``) via Gmsh OCC.

Outputs both watertight Binary STL surface meshes (for ``itd_hex`` sub-cell & ``voxel``
discretization + 3D CAD overlay) and conforming Gmsh v2.2 ASCII Tet4 volume meshes
(for ``tet4`` FEM baseline) into ``data/cad/``.

Every model uses the exact WHT-HTO coordinate convention:
    ``x in [0, Lx]``, ``y in [-Ly/2, Ly/2]``, ``z in [-Lz/2, Lz/2]``.

Run with a Python interpreter that has ``gmsh`` installed (e.g. system ``python``):
    ``python scripts/generate_cad_benchmarks.py``
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import struct
from collections import Counter

import gmsh

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "cad"


def _write_oriented_boundary_stl(stl_path: Path) -> None:
    """Extract strictly outward-oriented watertight boundary triangles from active 3D Gmsh tet mesh."""
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    tag_to_coord = {
        int(t): (float(node_coords[3 * i]), float(node_coords[3 * i + 1]), float(node_coords[3 * i + 2]))
        for i, t in enumerate(node_tags)
    }
    _, tet_nodes = gmsh.model.mesh.getElementsByType(4)
    n_tets = len(tet_nodes) // 4
    face_counts: Counter[tuple[int, int, int]] = Counter()
    face_owner: dict[tuple[int, int, int], tuple[tuple[int, int, int], int]] = {}
    tet_face_defs = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))
    for e in range(n_tets):
        ns = [int(tet_nodes[4 * e + k]) for k in range(4)]
        for a, b, c in tet_face_defs:
            tri = (ns[a], ns[b], ns[c])
            key = tuple(sorted(tri))
            face_counts[key] += 1  # type: ignore[index]
            opp = ns[next(k for k in range(4) if k not in (a, b, c))]
            face_owner[key] = (tri, opp)  # type: ignore[index]

    bnd_tris = []
    for key, cnt in face_counts.items():
        if cnt != 1:
            continue
        (i0, i1, i2), i_opp = face_owner[key]
        p0, p1, p2, po = tag_to_coord[i0], tag_to_coord[i1], tag_to_coord[i2], tag_to_coord[i_opp]
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        cx = (p0[0] + p1[0] + p2[0]) / 3.0 - po[0]
        cy = (p0[1] + p1[1] + p2[1]) / 3.0 - po[1]
        cz = (p0[2] + p1[2] + p2[2]) / 3.0 - po[2]
        if nx * cx + ny * cy + nz * cz < 0.0:
            p1, p2 = p2, p1
            nx, ny, nz = -nx, -ny, -nz
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        bnd_tris.append(((nx / nlen, ny / nlen, nz / nlen), p0, p1, p2))

    buf = bytearray(80 + 4 + 50 * len(bnd_tris))
    header = b"WHT-HTO OCC Outward-Oriented Binary STL"
    buf[: len(header)] = header
    struct.pack_into("<I", buf, 80, len(bnd_tris))
    off = 84
    for n, p0, p1, p2 in bnd_tris:
        struct.pack_into("<12fH", buf, off, n[0], n[1], n[2], p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], 0)
        off += 50
    stl_path.write_bytes(bytes(buf))


def _build_a01_ribbed_lbracket() -> tuple[int, float, float]:
    """A01: 200x80x200 mm ribbed L-bracket with diagonal center gusset + upper mounting bore."""
    occ = gmsh.model.occ
    # Vertical leg: x in [0, 90], z in [-100, 100], y in [-40, 40]
    v_leg = occ.addBox(0.0, -40.0, -100.0, 90.0, 80.0, 200.0)
    # Horizontal leg: x in [0, 200], z in [-100, -10], y in [-40, 40]
    h_leg = occ.addBox(0.0, -40.0, -100.0, 200.0, 80.0, 90.0)
    # Triangular gusset rib in center Y in [-13, 13] spanning (90,-10) -> (172,-10) -> (90,72)
    p1 = occ.addPoint(90.0, -13.0, -10.0)
    p2 = occ.addPoint(172.0, -13.0, -10.0)
    p3 = occ.addPoint(90.0, -13.0, 72.0)
    l1 = occ.addLine(p1, p2)
    l2 = occ.addLine(p2, p3)
    l3 = occ.addLine(p3, p1)
    cl = occ.addCurveLoop([l1, l2, l3])
    sf = occ.addPlaneSurface([cl])
    rib_res = occ.extrude([(2, sf)], 0.0, 26.0, 0.0)
    rib_vol = next(tag for dim, tag in rib_res if dim == 3)

    fused, _ = occ.fuse([(3, v_leg)], [(3, h_leg), (3, rib_vol)])
    body = fused[0][1]
    # Add a smooth curved cylindrical lightening bore through the upper-left arm
    bore = occ.addCylinder(45.0, -50.0, 35.0, 0.0, 100.0, 0.0, 18.0)
    cut, _ = occ.cut([(3, body)], [(3, bore)])
    return cut[0][1], 19.0, 10.0


def _build_a02_holed_clevis() -> tuple[int, float, float]:
    """A02: 240x60x120 mm clevis plate with large central circular bore + sloped right shoulders."""
    occ = gmsh.model.occ
    # 2D outer profile in XZ plane at y = -30, extruded along +Y by 60 mm
    pts = [
        (0.0, -30.0, -60.0),
        (195.0, -30.0, -60.0),
        (240.0, -30.0, -34.0),
        (240.0, -30.0, 34.0),
        (195.0, -30.0, 60.0),
        (0.0, -30.0, 60.0),
    ]
    pt_tags = [occ.addPoint(*p) for p in pts]
    lines = [occ.addLine(pt_tags[i], pt_tags[(i + 1) % len(pt_tags)]) for i in range(len(pt_tags))]
    cl = occ.addCurveLoop(lines)
    sf = occ.addPlaneSurface([cl])
    ext = occ.extrude([(2, sf)], 0.0, 60.0, 0.0)
    body = next(tag for dim, tag in ext if dim == 3)
    hole = occ.addCylinder(116.0, -40.0, 0.0, 0.0, 80.0, 0.0, 33.0)
    cut, _ = occ.cut([(3, body)], [(3, hole)])
    return cut[0][1], 16.0, 7.5


def _build_a03_stepped_ibeam() -> tuple[int, float, float]:
    """A03: 320x80x100 mm stepped 3D I-beam cantilever with end mounting caps + sloped taper."""
    occ = gmsh.model.occ
    # Left full-height outer envelope + sloped step-down on right half
    pts = [
        (0.0, -40.0, -50.0),
        (165.0, -40.0, -50.0),
        (205.0, -40.0, -34.0),
        (320.0, -40.0, -34.0),
        (320.0, -40.0, 34.0),
        (205.0, -40.0, 34.0),
        (165.0, -40.0, 50.0),
        (0.0, -40.0, 50.0),
    ]
    pt_tags = [occ.addPoint(*p) for p in pts]
    lines = [occ.addLine(pt_tags[i], pt_tags[(i + 1) % len(pt_tags)]) for i in range(len(pt_tags))]
    cl = occ.addCurveLoop(lines)
    sf = occ.addPlaneSurface([cl])
    ext = occ.extrude([(2, sf)], 0.0, 80.0, 0.0)
    body = next(tag for dim, tag in ext if dim == 3)

    # Subtract two clean non-overlapping web pockets on +Y and -Y (fuse left+right step pockets)
    cut_p_l = occ.addBox(20.0, 9.0, -32.0, 145.0, 36.0, 64.0)
    cut_p_r = occ.addBox(165.0, 9.0, -18.0, 135.0, 36.0, 36.0)
    cut_m_l = occ.addBox(20.0, -45.0, -32.0, 145.0, 36.0, 64.0)
    cut_m_r = occ.addBox(165.0, -45.0, -18.0, 135.0, 36.0, 36.0)
    f_p, _ = occ.fuse([(3, cut_p_l)], [(3, cut_p_r)])
    f_m, _ = occ.fuse([(3, cut_m_l)], [(3, cut_m_r)])
    cut, _ = occ.cut([(3, body)], [f_p[0], f_m[0]])
    return cut[0][1], 18.0, 10.0


def _build_a04_arch_portal() -> tuple[int, float, float]:
    """A04: 280x80x140 mm arched portal frame with smooth semi-elliptic cylindrical opening."""
    occ = gmsh.model.occ
    # Outer portal profile with chamfered top shoulders
    pts = [
        (0.0, -40.0, -70.0),
        (280.0, -40.0, -70.0),
        (280.0, -40.0, 42.0),
        (246.0, -40.0, 70.0),
        (34.0, -40.0, 70.0),
        (0.0, -40.0, 42.0),
    ]
    pt_tags = [occ.addPoint(*p) for p in pts]
    lines = [occ.addLine(pt_tags[i], pt_tags[(i + 1) % len(pt_tags)]) for i in range(len(pt_tags))]
    cl = occ.addCurveLoop(lines)
    sf = occ.addPlaneSurface([cl])
    ext = occ.extrude([(2, sf)], 0.0, 80.0, 0.0)
    body = next(tag for dim, tag in ext if dim == 3)

    # Smooth semi-elliptic arch opening (rx = 84 mm, rz = 92 mm) extruded along Y
    n_seg = 24
    arch_pts = []
    for k in range(n_seg + 1):
        ang = math.pi * k / n_seg
        x = 140.0 + 84.0 * math.cos(ang)
        z = -70.0 + 92.0 * math.sin(ang)
        arch_pts.append(occ.addPoint(x, -48.0, z))
    # Close slightly below z=-70 for clean boolean cut
    p_bl = occ.addPoint(140.0 - 84.0, -48.0, -82.0)
    p_br = occ.addPoint(140.0 + 84.0, -48.0, -82.0)
    a_lines = [occ.addLine(arch_pts[i], arch_pts[i + 1]) for i in range(n_seg)]
    a_lines.extend([
        occ.addLine(arch_pts[-1], p_bl),
        occ.addLine(p_bl, p_br),
        occ.addLine(p_br, arch_pts[0]),
    ])
    acl = occ.addCurveLoop(a_lines)
    asf = occ.addPlaneSurface([acl])
    aext = occ.extrude([(2, asf)], 0.0, 96.0, 0.0)
    arch_tool = next(tag for dim, tag in aext if dim == 3)

    cut, _ = occ.cut([(3, body)], [(3, arch_tool)])
    return cut[0][1], 19.0, 9.0


def _build_a05_hollow_robot_arm() -> tuple[int, float, float]:
    """A05: 300x80x80 mm hollow box robot arm with 2 smooth cylindrical lightening windows."""
    occ = gmsh.model.occ
    outer = occ.addBox(0.0, -40.0, -40.0, 300.0, 80.0, 80.0)
    inner = occ.addBox(22.0, -24.0, -24.0, 256.0, 48.0, 48.0)
    # Use slightly wider Y span for windows & remove overlapping cut tool seams cleanly
    w1 = occ.addCylinder(98.0, -50.0, 0.0, 0.0, 100.0, 0.0, 21.0)
    w2 = occ.addCylinder(202.0, -50.0, 0.0, 0.0, 100.0, 0.0, 21.0)
    tool, _ = occ.fuse([(3, inner)], [(3, w1), (3, w2)])
    cut, _ = occ.cut([(3, outer)], tool)
    return cut[0][1], 16.5, 8.5


def generate_one(
    stem: str,
    builder: Callable[[], tuple[int, float, float]],
) -> None:
    """Build one CAD solid, export Binary STL and Gmsh v2.2 ASCII Tet4 MSH."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(stem)
        body_tag, lc_tet, lc_stl = builder()
        gmsh.model.occ.synchronize()
        occ_vol = float(gmsh.model.occ.getMass(3, body_tag))

        # 1) High-fidelity watertight Binary STL (for sub-cell +ITD & 3D CAD overlay)
        #    Export oriented outward boundary faces from a fine 3D mesh so triangle normals
        #    are 100% consistent even across hollow internal cavities (e.g. A05).
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_stl * 0.65)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_stl * 1.45)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.mesh.generate(3)
        stl_path = OUT_DIR / f"{stem}.stl"
        # Write outward-oriented watertight STL from the exact 3D tet boundary
        _write_oriented_boundary_stl(stl_path)
        n_tris = int((stl_path.stat().st_size - 84) // 50)

        # 2) Interactive-sized conforming Tet4 volume mesh (Gmsh v2.2 ASCII)
        gmsh.model.mesh.clear()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_tet * 0.65)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_tet * 1.25)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.model.mesh.generate(3)
        msh_path = OUT_DIR / f"{stem}_tet4.msh"
        gmsh.write(str(msh_path))
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        tet_tags, _ = gmsh.model.mesh.getElementsByType(4)
        print(f"[OK] {stem}: OCC={occ_vol:.0f} mm3 | STL={n_tris} tris | Tet4={len(tet_tags)} tets, {len(node_tags)} nodes")
    finally:
        gmsh.finalize()


def main() -> None:
    """Generate all 5 CAD benchmark geometries (A01~A05)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, Callable[[], tuple[int, float, float]]]] = [
        ("a01_ribbed_lbracket", _build_a01_ribbed_lbracket),
        ("a02_holed_clevis", _build_a02_holed_clevis),
        ("a03_stepped_ibeam", _build_a03_stepped_ibeam),
        ("a04_arch_portal", _build_a04_arch_portal),
        ("a05_hollow_robot_arm", _build_a05_hollow_robot_arm),
    ]
    for stem, fn in specs:
        generate_one(stem, fn)


if __name__ == "__main__":
    main()
