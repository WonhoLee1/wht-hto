"""Unstructured 3D volume mesh model (tet4/tet10/hex8) with FP64 parsers and Kratos `.mdpa` writer."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

CellType3D = Literal["tet4", "tet10", "hex8"]

_CELL_NODE_COUNTS: dict[str, int] = {"tet4": 4, "tet10": 10, "hex8": 8}
_KRATOS_ELEMENT_NAMES: dict[str, str] = {
    "tet4": "SmallDisplacementElement3D4N",
    "tet10": "SmallDisplacementElement3D10N",
    "hex8": "SmallDisplacementElement3D8N",
}
_VTK_CELL_TYPE_MAP: dict[int, CellType3D] = {10: "tet4", 24: "tet10", 12: "hex8"}
_GMSH_ELEM_TYPE_MAP: dict[int, CellType3D] = {4: "tet4", 11: "tet10", 5: "hex8"}
_MESHIO_TYPE_MAP: dict[str, CellType3D] = {"tetra": "tet4", "tetra10": "tet10", "hexahedron": "hex8"}

# 4-point Hammer-Stroud quadrature for tetrahedra (exact for degree <= 2; matches Kratos 3D10N)
_TET_GP4_A: float = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
_TET_GP4_B: float = (5.0 - math.sqrt(5.0)) / 20.0
_TET_GP4_PTS: tuple[tuple[float, float, float], ...] = (
    (_TET_GP4_A, _TET_GP4_B, _TET_GP4_B),
    (_TET_GP4_B, _TET_GP4_A, _TET_GP4_B),
    (_TET_GP4_B, _TET_GP4_B, _TET_GP4_A),
    (_TET_GP4_B, _TET_GP4_B, _TET_GP4_B),
)
_TET_GP4_W: float = 1.0 / 24.0


def _tet10_dn_dxi_gp4() -> np.ndarray:
    """Precompute canonical ``tet10`` local shape derivatives ``(4, 3, 10)`` at the 4 Hammer-Stroud points.

    Canonical node ordering (Kratos ``SmallDisplacementElement3D10N`` / VTK ``24``):
        corners ``0..3``; edge midnodes ``4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3)``.
    """
    out = np.empty((4, 3, 10), dtype=np.float64)
    for g, (xi, et, zt) in enumerate(_TET_GP4_PTS):
        l0 = 1.0 - xi - et - zt
        l1, l2, l3 = xi, et, zt
        dn_dl0 = np.array([4.0 * l0 - 1.0, 0.0, 0.0, 0.0, 4.0 * l1, 0.0, 4.0 * l2, 4.0 * l3, 0.0, 0.0])
        dn_dl1 = np.array([0.0, 4.0 * l1 - 1.0, 0.0, 0.0, 4.0 * l0, 4.0 * l2, 0.0, 0.0, 4.0 * l3, 0.0])
        dn_dl2 = np.array([0.0, 0.0, 4.0 * l2 - 1.0, 0.0, 0.0, 4.0 * l1, 4.0 * l0, 0.0, 0.0, 4.0 * l3])
        dn_dl3 = np.array([0.0, 0.0, 0.0, 4.0 * l3 - 1.0, 0.0, 0.0, 0.0, 4.0 * l0, 4.0 * l1, 4.0 * l2])
        # dL0/dxi = -1, dL0/det = -1, dL0/dzt = -1
        out[g, 0, :] = dn_dl1 - dn_dl0
        out[g, 1, :] = dn_dl2 - dn_dl0
        out[g, 2, :] = dn_dl3 - dn_dl0
    return out


_TET10_DN_DXI_GP4: np.ndarray = _tet10_dn_dxi_gp4()

_HEX_XI_N = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_HEX_ET_N = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_HEX_ZT_N = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


@dataclass
class UnstructuredMesh3D:
    """Unstructured 3D volume mesh (`tet4`, `tet10`, or `hex8`) in strict FP64 (`mm-N-s-MPa-tonne`).

    Attributes:
        coords: Nodal coordinates array of shape `(n_nodes, 3)` in `np.float64`.
        conn: Zero-based element connectivity array of shape `(n_elems, k)` in `np.int64`,
            where `k = 4` for `"tet4"`, `k = 10` for `"tet10"` (canonical Kratos/VTK order:
            corners `0..3`, midnodes `4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3)`),
            and `k = 8` for `"hex8"`.
        cell_type: Volume element topology (`"tet4"`, `"tet10"`, or `"hex8"`).
        E0: Base Young's modulus (MPa).
        nu: Poisson's ratio in `[0, 0.5)`.
        rho_mat: Base mass density (`tonne / mm^3`).
    """

    coords: np.ndarray
    conn: np.ndarray
    cell_type: CellType3D
    E0: float = 70_000.0
    nu: float = 0.33
    rho_mat: float = 2.7e-9

    def __post_init__(self) -> None:
        if self.cell_type not in _CELL_NODE_COUNTS:
            raise ValueError(f"Unsupported cell_type {self.cell_type!r}; expected 'tet4', 'tet10', or 'hex8'.")
        expected_k = _CELL_NODE_COUNTS[self.cell_type]

        self.coords = np.asarray(self.coords, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError(f"coords must have shape (n_nodes, 3), got {self.coords.shape}.")
        if self.coords.shape[0] < expected_k:
            raise ValueError(
                f"cell_type={self.cell_type!r} requires at least {expected_k} nodes, "
                f"got {self.coords.shape[0]}."
            )
        if not np.all(np.isfinite(self.coords)):
            raise ValueError("coords must contain only finite FP64 values.")

        self.conn = np.asarray(self.conn, dtype=np.int64)
        if self.conn.ndim != 2 or self.conn.shape[1] != expected_k:
            raise ValueError(
                f"conn for cell_type={self.cell_type!r} must have shape (n_elems, {expected_k}), "
                f"got {self.conn.shape}."
            )
        if self.conn.shape[0] < 1:
            raise ValueError("Mesh must contain at least one volume element.")
        if np.any(self.conn < 0) or np.any(self.conn >= self.coords.shape[0]):
            raise ValueError("conn contains out-of-range node indices.")

        self.E0 = float(self.E0)
        self.nu = float(self.nu)
        self.rho_mat = float(self.rho_mat)
        if self.E0 <= 0.0 or self.rho_mat <= 0.0:
            raise ValueError("Material parameters E0 and rho_mat must be positive.")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(f"Poisson ratio nu must lie in [0, 0.5), got {self.nu}.")

    @property
    def n_nodes(self) -> int:
        """Total number of mesh nodes."""
        return int(self.coords.shape[0])

    @property
    def n_elems(self) -> int:
        """Total number of 3D volume elements."""
        return int(self.conn.shape[0])

    @property
    def n_dof(self) -> int:
        """Total number of translational degrees of freedom (`3 * n_nodes`)."""
        return 3 * self.n_nodes

    @property
    def bbox_min(self) -> np.ndarray:
        """Minimum `(x, y, z)` bounding-box corner in FP64."""
        return np.min(self.coords, axis=0).astype(np.float64, copy=False)

    @property
    def bbox_max(self) -> np.ndarray:
        """Maximum `(x, y, z)` bounding-box corner in FP64."""
        return np.max(self.coords, axis=0).astype(np.float64, copy=False)

    @property
    def elem_centers(self) -> np.ndarray:
        """Element centroids computed as the arithmetic mean of vertex coordinates `(n_elems, 3)`."""
        return np.mean(self.coords[self.conn], axis=1, dtype=np.float64)

    @property
    def elem_volumes(self) -> np.ndarray:
        """Exact element volumes `(n_elems,)` in FP64.

        - `tet4`: `|det([v1 - v0, v2 - v0, v3 - v0])| / 6.0`.
        - `tet10`: 4-point Hammer-Stroud quadrature of `|det(J)|`.
        - `hex8`: 8-point `2x2x2` Gauss quadrature of `|det(J)|`.
        """
        elem_xyz = self.coords[self.conn]
        if self.cell_type == "tet4":
            d1 = elem_xyz[:, 1, :] - elem_xyz[:, 0, :]
            d2 = elem_xyz[:, 2, :] - elem_xyz[:, 0, :]
            d3 = elem_xyz[:, 3, :] - elem_xyz[:, 0, :]
            return np.abs(np.einsum("ij,ij->i", d1, np.cross(d2, d3))) / 6.0

        if self.cell_type == "tet10":
            vols = np.zeros(self.n_elems, dtype=np.float64)
            for g in range(4):
                jac = np.einsum("ia,eab->eib", _TET10_DN_DXI_GP4[g], elem_xyz)
                vols += _TET_GP4_W * np.abs(np.linalg.det(jac))
            return vols

        # Exact 2x2x2 Gauss quadrature (all weights equal to 1.0 in [-1, 1]^3)
        gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        vols = np.zeros(self.n_elems, dtype=np.float64)
        J = np.empty((self.n_elems, 3, 3), dtype=np.float64)
        for xi in gp:
            for et in gp:
                for zt in gp:
                    dN_dxi = 0.125 * _HEX_XI_N * (1.0 + _HEX_ET_N * et) * (1.0 + _HEX_ZT_N * zt)
                    dN_det = 0.125 * (1.0 + _HEX_XI_N * xi) * _HEX_ET_N * (1.0 + _HEX_ZT_N * zt)
                    dN_dzt = 0.125 * (1.0 + _HEX_XI_N * xi) * (1.0 + _HEX_ET_N * et) * _HEX_ZT_N
                    J[:, :, 0] = np.einsum("a,eab->eb", dN_dxi, elem_xyz)
                    J[:, :, 1] = np.einsum("a,eab->eb", dN_det, elem_xyz)
                    J[:, :, 2] = np.einsum("a,eab->eb", dN_dzt, elem_xyz)
                    vols += np.abs(np.linalg.det(J))
        return vols


def export_unstructured_to_mdpa(
    mesh: UnstructuredMesh3D,
    out_path: str | Path,
    *,
    model_part_name: str = "Structure",
) -> Path:
    """Export an `UnstructuredMesh3D` to a lossless 1-based Kratos `.mdpa` file (UTF-8).

    Writes `SmallDisplacementElement3D4N` for `tet4`, `SmallDisplacementElement3D10N` for
    `tet10`, and `SmallDisplacementElement3D8N` for `hex8`, formatting nodal coordinates with
    17 significant digits (`:.16e`) for lossless IEEE-754 FP64 round-trip fidelity.

    Args:
        mesh: Source unstructured 3D volume mesh.
        out_path: Destination `.mdpa` file path.
        model_part_name: Root Kratos ModelPart name (reserved for symmetry with Kratos workflows).

    Returns:
        `Path` of the written `.mdpa` file.
    """
    _ = model_part_name
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    elem_name = _KRATOS_ELEMENT_NAMES[mesh.cell_type]

    lines: list[str] = [
        "Begin ModelPartData",
        "End ModelPartData",
        "",
        "Begin Properties 1",
        "End Properties",
        "",
        "Begin Nodes",
    ]
    for nid, (x, y, z) in enumerate(mesh.coords, start=1):
        lines.append(f"  {nid} {float(x):.16e} {float(y):.16e} {float(z):.16e}")
    lines.append("End Nodes")
    lines.append("")
    lines.append(f"Begin Elements {elem_name}")
    for eid, row in enumerate(mesh.conn, start=1):
        nids = " ".join(str(int(idx) + 1) for idx in row)
        lines.append(f"  {eid} 1 {nids}")
    lines.append("End Elements")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _strip_mdpa_line(raw: str) -> str:
    """Remove Kratos `//` comments and outer whitespace from a line."""
    idx = raw.find("//")
    if idx != -1:
        raw = raw[:idx]
    return raw.strip()


def _parse_mdpa(path: Path) -> tuple[np.ndarray, np.ndarray, CellType3D]:
    """Parse Kratos `.mdpa` nodes and 3D volume elements (`3D4N`, `3D10N`, or `3D8N`) in FP64."""
    text = path.read_text(encoding="utf-8")
    node_ids: list[int] = []
    node_coords: list[tuple[float, float, float]] = []
    raw_elems: list[list[int]] = []
    detected_type: CellType3D | None = None

    section: str | None = None
    active_elem_type: CellType3D | None = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_mdpa_line(raw_line)
        if not line:
            continue

        tokens = line.split()
        if section is None:
            if len(tokens) >= 2 and tokens[0] == "Begin" and tokens[1] == "Nodes":
                section = "nodes"
            elif len(tokens) >= 3 and tokens[0] == "Begin" and tokens[1] == "Elements":
                elem_header = tokens[2]
                if "3D10N" in elem_header:
                    active_elem_type = "tet10"
                elif "3D4N" in elem_header:
                    active_elem_type = "tet4"
                elif "3D8N" in elem_header:
                    active_elem_type = "hex8"
                else:
                    active_elem_type = None
                if active_elem_type is not None:
                    if detected_type is not None and detected_type != active_elem_type:
                        raise ValueError(
                            f"Mixed 3D element types ({detected_type} and {active_elem_type}) "
                            f"in {path}."
                        )
                    detected_type = active_elem_type
                section = "elements"
            continue

        if section == "nodes":
            if len(tokens) >= 2 and tokens[0] == "End" and tokens[1] == "Nodes":
                section = None
                continue
            if len(tokens) < 4:
                raise ValueError(f"Malformed node line {line_no} in {path}: {raw_line!r}")
            node_ids.append(int(tokens[0]))
            node_coords.append((float(tokens[1]), float(tokens[2]), float(tokens[3])))
            continue

        if section == "elements":
            if len(tokens) >= 2 and tokens[0] == "End" and tokens[1] == "Elements":
                section = None
                active_elem_type = None
                continue
            if active_elem_type is None:
                continue
            k = _CELL_NODE_COUNTS[active_elem_type]
            if len(tokens) != 2 + k:
                raise ValueError(
                    f"Expected {2 + k} tokens for {active_elem_type} element on line {line_no} "
                    f"in {path}, got {len(tokens)}."
                )
            raw_elems.append([int(tok) for tok in tokens[2:]])

    if not node_coords:
        raise ValueError(f"No nodes found in .mdpa file: {path}")
    if detected_type is None or not raw_elems:
        raise ValueError(f"No supported 3D volume elements (3D4N, 3D10N, or 3D8N) found in {path}.")

    id_to_idx: dict[int, int] = {}
    for idx, nid in enumerate(node_ids):
        if nid in id_to_idx:
            raise ValueError(f"Duplicate node ID {nid} found in {path}.")
        id_to_idx[nid] = idx

    try:
        conn_list = [[id_to_idx[nid] for nid in row] for row in raw_elems]
    except KeyError as exc:
        raise ValueError(f"Element in {path} references undefined node ID {exc}.") from exc

    return (
        np.asarray(node_coords, dtype=np.float64),
        np.asarray(conn_list, dtype=np.int64),
        detected_type,
    )


def _consume_tokens(lines: list[str], start_idx: int, count: int, context: str) -> tuple[list[str], int]:
    """Read exactly `count` whitespace-separated tokens starting at `lines[start_idx]`."""
    tokens: list[str] = []
    idx = start_idx
    n_lines = len(lines)
    while len(tokens) < count and idx < n_lines:
        stripped = lines[idx].strip()
        idx += 1
        if stripped:
            tokens.extend(stripped.split())
    if len(tokens) < count:
        raise ValueError(f"Unexpected end of file while reading {context}: expected {count} values, got {len(tokens)}.")
    if len(tokens) > count:
        raise ValueError(
            f"Unexpected extra tokens on final line while reading {context}: "
            f"expected {count} values, got {len(tokens)}."
        )
    return tokens, idx


def _parse_legacy_vtk(path: Path) -> tuple[np.ndarray, np.ndarray, CellType3D]:
    """Parse legacy ASCII VTK `UNSTRUCTURED_GRID` (`tet4` = type 10, `hex8` = type 12)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Invalid legacy VTK file (too short): {path}")

    # Header: line 0 = version comment, line 1 = title, line 2 = format (ASCII/BINARY)
    fmt = lines[2].strip().upper()
    if fmt != "ASCII":
        raise ValueError(f"Only legacy ASCII VTK files are supported (got {fmt!r}) in {path}.")

    idx = 3
    dataset_found = False
    while idx < len(lines):
        stripped = lines[idx].strip()
        idx += 1
        if not stripped:
            continue
        parts = stripped.split()
        if parts[0].upper() == "DATASET":
            if len(parts) < 2 or parts[1].upper() != "UNSTRUCTURED_GRID":
                raise ValueError(f"Expected DATASET UNSTRUCTURED_GRID in {path}, got {stripped!r}.")
            dataset_found = True
            break
    if not dataset_found:
        raise ValueError(f"Missing DATASET UNSTRUCTURED_GRID declaration in {path}.")

    coords: np.ndarray | None = None
    cells_raw: list[list[int]] | None = None
    cell_types: list[int] | None = None

    while idx < len(lines):
        stripped = lines[idx].strip()
        idx += 1
        if not stripped:
            continue
        parts = stripped.split()
        keyword = parts[0].upper()

        if keyword == "POINTS":
            if len(parts) < 3:
                raise ValueError(f"Malformed POINTS header in {path}: {stripped!r}")
            n_pts = int(parts[1])
            vals, idx = _consume_tokens(lines, idx, 3 * n_pts, "VTK POINTS")
            coords = np.asarray([float(v) for v in vals], dtype=np.float64).reshape(n_pts, 3)
        elif keyword == "CELLS":
            if len(parts) < 3:
                raise ValueError(f"Malformed CELLS header in {path}: {stripped!r}")
            if parts[1].upper() == "OFFSETS" or (idx < len(lines) and lines[idx].strip().upper().startswith("OFFSETS")):
                raise ValueError(f"VTK 5.1 OFFSETS/CONNECTIVITY format is not supported by pure parser: {path}")
            n_cells = int(parts[1])
            total_size = int(parts[2])
            vals, idx = _consume_tokens(lines, idx, total_size, "VTK CELLS")
            ints = [int(v) for v in vals]
            parsed_cells: list[list[int]] = []
            cursor = 0
            for _ in range(n_cells):
                if cursor >= total_size:
                    raise ValueError(f"Truncated VTK CELLS array in {path}.")
                count = ints[cursor]
                cursor += 1
                if count < 0 or cursor + count > total_size:
                    raise ValueError(f"Corrupt VTK cell connectivity count ({count}) in {path}.")
                parsed_cells.append(ints[cursor : cursor + count])
                cursor += count
            if cursor != total_size:
                raise ValueError(f"VTK CELLS size mismatch in {path}: consumed {cursor}, expected {total_size}.")
            cells_raw = parsed_cells
        elif keyword == "CELL_TYPES":
            if len(parts) < 2:
                raise ValueError(f"Malformed CELL_TYPES header in {path}: {stripped!r}")
            n_types = int(parts[1])
            vals, idx = _consume_tokens(lines, idx, n_types, "VTK CELL_TYPES")
            cell_types = [int(v) for v in vals]
        elif keyword in ("POINT_DATA", "CELL_DATA"):
            break

    if coords is None:
        raise ValueError(f"Missing POINTS section in VTK file: {path}")
    if cells_raw is None or cell_types is None:
        raise ValueError(f"Missing CELLS or CELL_TYPES section in VTK file: {path}")
    if len(cells_raw) != len(cell_types):
        raise ValueError(
            f"VTK cell count mismatch in {path}: {len(cells_raw)} cells vs {len(cell_types)} cell types."
        )

    detected_type: CellType3D | None = None
    volume_cells: list[list[int]] = []
    for cell_idx, (ctype, nodes) in enumerate(zip(cell_types, cells_raw)):
        mapped = _VTK_CELL_TYPE_MAP.get(ctype)
        if mapped is None:
            continue
        expected_k = _CELL_NODE_COUNTS[mapped]
        if len(nodes) != expected_k:
            raise ValueError(
                f"VTK cell {cell_idx} of type {ctype} ({mapped}) has {len(nodes)} nodes, "
                f"expected {expected_k} in {path}."
            )
        if detected_type is not None and detected_type != mapped:
            raise ValueError(f"Mixed 3D cell types ({detected_type} and {mapped}) in {path}.")
        detected_type = mapped
        volume_cells.append(nodes)

    if detected_type is None or not volume_cells:
        raise ValueError(f"No supported 3D volume cells (type 10 tet4, 24 tet10, or 12 hex8) found in {path}.")

    return coords, np.asarray(volume_cells, dtype=np.int64), detected_type


def _parse_gmsh_with_meshio(path: Path) -> tuple[np.ndarray, np.ndarray, CellType3D]:
    """Optional `meshio` fallback for non-v2.2 ASCII Gmsh `.msh` files."""
    try:
        import meshio  # type: ignore
    except ImportError as exc:
        raise ValueError(
            f"Gmsh file {path} is not v2.2 ASCII and optional package 'meshio' is not installed."
        ) from exc

    m = meshio.read(str(path))
    coords = np.asarray(m.points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected 3D point coordinates from meshio for {path}, got {coords.shape}.")

    detected_type: CellType3D | None = None
    conn_blocks: list[np.ndarray] = []
    for block in m.cells:
        mapped = _MESHIO_TYPE_MAP.get(block.type)
        if mapped is None:
            continue
        if detected_type is not None and detected_type != mapped:
            raise ValueError(f"Mixed 3D cell types ({detected_type} and {mapped}) in {path}.")
        detected_type = mapped
        # Note: meshio.read() already converts Gmsh tetra10 node ordering into canonical
        # VTK/Kratos order [0..7, 9, 8]; do NOT swap (8, 9) a second time here.
        conn_blocks.append(np.asarray(block.data, dtype=np.int64))

    if detected_type is None or not conn_blocks:
        raise ValueError(f"No supported 3D volume elements (tetra or hexahedron) found in {path}.")

    return coords, np.vstack(conn_blocks), detected_type


def _parse_gmsh_msh(path: Path) -> tuple[np.ndarray, np.ndarray, CellType3D]:
    """Parse Gmsh v2.2 ASCII `.msh` files (`4`=tet4, `11`=tet10, `5`=hex8) with `meshio` fallback."""
    version = ""
    file_type = -1
    with path.open("rb") as fb:
        head = fb.read(4096).decode("ascii", errors="ignore").splitlines()
    h_idx = 0
    while h_idx < len(head):
        stripped = head[h_idx].strip()
        h_idx += 1
        if stripped == "$MeshFormat" and h_idx < len(head):
            parts = head[h_idx].strip().split()
            if len(parts) >= 2:
                version = parts[0]
                try:
                    file_type = int(parts[1])
                except ValueError:
                    file_type = -1
            break

    is_v2_ascii = version.startswith("2.") and file_type == 0
    if not is_v2_ascii:
        return _parse_gmsh_with_meshio(path)

    lines = path.read_text(encoding="utf-8").splitlines()

    node_ids: list[int] = []
    node_coords: list[tuple[float, float, float]] = []
    raw_elems: list[list[int]] = []
    detected_type: CellType3D | None = None

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        stripped = lines[idx].strip()
        idx += 1

        if stripped == "$Nodes":
            if idx >= n_lines:
                raise ValueError(f"Truncated $Nodes section in {path}.")
            n_nodes = int(lines[idx].strip())
            idx += 1
            for _ in range(n_nodes):
                if idx >= n_lines:
                    raise ValueError(f"Unexpected EOF inside $Nodes section of {path}.")
                parts = lines[idx].strip().split()
                idx += 1
                if len(parts) < 4:
                    raise ValueError(f"Malformed node line in {path}: {parts}")
                node_ids.append(int(parts[0]))
                node_coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
            while idx < n_lines and lines[idx].strip() != "$EndNodes":
                idx += 1
            idx += 1

        elif stripped == "$Elements":
            if idx >= n_lines:
                raise ValueError(f"Truncated $Elements section in {path}.")
            n_elems = int(lines[idx].strip())
            idx += 1
            for _ in range(n_elems):
                if idx >= n_lines:
                    raise ValueError(f"Unexpected EOF inside $Elements section of {path}.")
                parts = lines[idx].strip().split()
                idx += 1
                if len(parts) < 3:
                    raise ValueError(f"Malformed element line in {path}: {parts}")
                etype = int(parts[1])
                num_tags = int(parts[2])
                mapped = _GMSH_ELEM_TYPE_MAP.get(etype)
                if mapped is None:
                    continue
                k = _CELL_NODE_COUNTS[mapped]
                node_start = 3 + num_tags
                if len(parts) != node_start + k:
                    raise ValueError(
                        f"Expected {node_start + k} tokens for Gmsh element type {etype} in {path}, "
                        f"got {len(parts)}."
                    )
                if detected_type is not None and detected_type != mapped:
                    raise ValueError(f"Mixed 3D element types ({detected_type} and {mapped}) in {path}.")
                detected_type = mapped
                raw_elems.append([int(tok) for tok in parts[node_start : node_start + k]])
                if mapped == "tet10":
                    # Gmsh type 11 orders edge midnodes (2,3)=idx 8 and (1,3)=idx 9; swap to canonical Kratos/VTK order.
                    raw_elems[-1][8], raw_elems[-1][9] = raw_elems[-1][9], raw_elems[-1][8]
            while idx < n_lines and lines[idx].strip() != "$EndElements":
                idx += 1
            idx += 1

    if not node_coords:
        raise ValueError(f"No nodes found in Gmsh file: {path}")
    if detected_type is None or not raw_elems:
        raise ValueError(f"No supported 3D volume elements (type 4 tet4, 11 tet10, or 5 hex8) found in {path}.")

    id_to_idx: dict[int, int] = {}
    for i, nid in enumerate(node_ids):
        if nid in id_to_idx:
            raise ValueError(f"Duplicate node ID {nid} in Gmsh file: {path}")
        id_to_idx[nid] = i

    try:
        conn_list = [[id_to_idx[nid] for nid in row] for row in raw_elems]
    except KeyError as exc:
        raise ValueError(f"Gmsh element in {path} references undefined node ID {exc}.") from exc

    return (
        np.asarray(node_coords, dtype=np.float64),
        np.asarray(conn_list, dtype=np.int64),
        detected_type,
    )


def load_unstructured_mesh(
    path: str | Path,
    *,
    E0: float = 70_000.0,
    nu: float = 0.33,
    rho_mat: float = 2.7e-9,
) -> UnstructuredMesh3D:
    """Load an unstructured 3D `tet4`, `tet10`, or `hex8` volume mesh in strict FP64 (UTF-8).

    Supported formats:
    - `.mdpa`: Kratos Multiphysics ASCII (`3D4N` -> `tet4`, `3D10N` -> `tet10`, `3D8N` -> `hex8`).
    - `.vtk`: Legacy ASCII `UNSTRUCTURED_GRID` (cell type `10` -> `tet4`, `24` -> `tet10`, `12` -> `hex8`).
    - `.msh`: Gmsh v2.2 ASCII (`4` -> `tet4`, `5` -> `hex8`), with optional `meshio` fallback
      for v4/other variants.

    Args:
        path: Source mesh file path.
        E0: Base Young's modulus (MPa).
        nu: Poisson's ratio in `[0, 0.5)`.
        rho_mat: Base mass density (`tonne / mm^3`).

    Returns:
        Validated `UnstructuredMesh3D` instance.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: For unsupported extensions, malformed files, mixed volume cell types,
            or files without supported 3D volume elements.
    """
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    ext = mesh_path.suffix.lower()
    if ext == ".mdpa":
        coords, conn, cell_type = _parse_mdpa(mesh_path)
    elif ext == ".vtk":
        coords, conn, cell_type = _parse_legacy_vtk(mesh_path)
    elif ext == ".msh":
        coords, conn, cell_type = _parse_gmsh_msh(mesh_path)
    else:
        raise ValueError(
            f"Unsupported mesh extension {ext!r} for {mesh_path}; expected '.mdpa', '.vtk', or '.msh'."
        )

    return UnstructuredMesh3D(
        coords=coords,
        conn=conn,
        cell_type=cell_type,
        E0=E0,
        nu=nu,
        rho_mat=rho_mat,
    )
