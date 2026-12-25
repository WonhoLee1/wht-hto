"""Bidirectional MeshModel <-> Kratos Multiphysics 10.4.4 .mdpa & SIMP material bridge (1-based indexing)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.geometry.mesh_model import StructuredHexMesh3D


def is_kratos_available() -> bool:
    """Return True if KratosMultiphysics can be imported in the active Python environment."""
    try:
        import KratosMultiphysics  # type: ignore  # noqa: F401
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def export_structured_hex_to_mdpa(
    mesh: StructuredHexMesh3D,
    mdpa_path: str | Path,
    model_part_name: str = "Structure",
    *,
    fixed_nodes: np.ndarray | None = None,
    load_nodes: np.ndarray | None = None,
    include_point_load_conditions: bool = False,
) -> Path:
    """Write a Kratos 10.4.4 compatible `.mdpa` file with 1-based node/element IDs.

    Args:
        mesh: Source structured 3D H8 hexahedral mesh (`mm-N-s-MPa-tonne`).
        mdpa_path: Destination `.mdpa` file path.
        model_part_name: Root ModelPart name (reserved for symmetry with Kratos parameters).
        fixed_nodes: Optional 0-based node indices for `AxisA_Fixed` (defaults to `mesh.axis_A_nodes`).
        load_nodes: Optional 0-based node indices for `AxisB_Load` (defaults to `mesh.axis_B_nodes`).
        include_point_load_conditions: If True, append `PointLoadCondition3D1N` for all nodes
            `1..mesh.n_nodes` so arbitrary nodal RBE and d'Alembert inertia forces can be applied
            via `SMA.POINT_LOAD`.

    Returns:
        Resolved `Path` of the written `.mdpa` file.
    """
    _ = model_part_name
    out = Path(mdpa_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fix_arr = mesh.axis_A_nodes if fixed_nodes is None else np.asarray(fixed_nodes, dtype=np.int64)
    ld_arr = mesh.axis_B_nodes if load_nodes is None else np.asarray(load_nodes, dtype=np.int64)

    lines: list[str] = [
        "Begin ModelPartData\nEnd ModelPartData\n\nBegin Properties 0\nEnd Properties\n",
        "Begin Nodes",
    ]
    for nid, (x, y, z) in enumerate(mesh.coords, start=1):
        lines.append(f"  {nid} {x:.10e} {y:.10e} {z:.10e}")
    lines.append("End Nodes\n")

    lines.append("Begin Elements SmallDisplacementElement3D8N")
    for eid, conn in enumerate(mesh.conn, start=1):
        nids = " ".join(str(int(c) + 1) for c in conn)
        lines.append(f"  {eid} 0 {nids}")
    lines.append("End Elements\n")

    if include_point_load_conditions:
        lines.append("Begin Conditions PointLoadCondition3D1N")
        for nid in range(1, mesh.n_nodes + 1):
            lines.append(f"  {nid} 0 {nid}")
        lines.append("End Conditions\n")

    lines.append("Begin SubModelPart AxisA_Fixed\n  Begin SubModelPartNodes")
    for nid in fix_arr:
        lines.append(f"    {int(nid) + 1}")
    lines.append("  End SubModelPartNodes\nEnd SubModelPart\n")

    lines.append("Begin SubModelPart AxisB_Load\n  Begin SubModelPartNodes")
    for nid in ld_arr:
        lines.append(f"    {int(nid) + 1}")
    lines.append("  End SubModelPartNodes\nEnd SubModelPart\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def write_kratos_materials_json(
    mesh: StructuredHexMesh3D,
    out_path: str | Path,
    model_part_name: str = "Structure",
) -> Path:
    """Write a single-property `StructuralMaterials.json` for Kratos 10.4.4.

    Kratos's `ReadMaterialsUtility` prohibits repeating the same `model_part_name` block
    multiple times; per-element SIMP moduli and densities are therefore assigned inside
    `ModifyInitialProperties()` via `assign_simp_element_properties()`.

    Args:
        mesh: Mesh providing base `E0` (MPa), `nu`, and `rho_mat` (tonne/mm³).
        out_path: Output JSON path (typically `StructuralMaterials.json`).
        model_part_name: Root Kratos ModelPart name.

    Returns:
        `Path` to the created JSON file.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "properties": [
            {
                "model_part_name": model_part_name,
                "properties_id": 1,
                "Material": {
                    "constitutive_law": {"name": "LinearElastic3DLaw"},
                    "Variables": {
                        "YOUNG_MODULUS": float(mesh.E0),
                        "POISSON_RATIO": float(mesh.nu),
                        "DENSITY": float(mesh.rho_mat),
                    },
                    "Tables": {},
                },
            }
        ]
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def compute_simp_element_materials(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray | None,
    *,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    material_mode: Literal["simp", "binary"] = "simp",
    solid_threshold: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-element Young's modulus (MPa) and mass density (tonne/mm³) in FP64.

    Matches `StructuredHexMesh3D.assemble_K` (SIMP stiffness) and
    `StructuredHexMesh3D.lumped_mass_vector` (Pedersen 2000 low-density mass cutoff) exactly.

    Args:
        mesh: Source 3D structured hexahedral mesh.
        rho_3d: Element density field of shape `(nx, ny, nz)` or flat `n_elems`; `None` yields uniform solid.
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Threshold below which mass density is penalized as `(rho/cutoff)^6 * cutoff`.
        material_mode: `"simp"` for continuous SIMP interpolation or `"binary"` for thresholded 0/1 check.
        solid_threshold: Density threshold used when `material_mode="binary"`.

    Returns:
        Tuple `(E_elem, rho_mass_elem)` of 1D `np.float64` arrays of length `mesh.n_elems`.
    """
    E_min = float(mesh.e_min_ratio * mesh.E0)
    if rho_3d is None:
        return (
            np.full(mesh.n_elems, float(mesh.E0), dtype=np.float64),
            np.full(mesh.n_elems, float(mesh.rho_mat), dtype=np.float64),
        )

    rf = np.asarray(rho_3d, dtype=np.float64).ravel()
    if rf.size != mesh.n_elems:
        raise ValueError(f"Expected {mesh.n_elems} element densities, got {rf.size}.")

    pc = float(pedersen_cutoff)
    if material_mode == "binary":
        solid = rf >= float(solid_threshold)
        E_elem = np.where(solid, float(mesh.E0), E_min).astype(np.float64)
        rho_void = 1e-3
        rho_m_void = (rho_void / pc) ** 6 * pc if rho_void < pc else rho_void
        rho_mass_elem = np.where(solid, float(mesh.rho_mat), float(mesh.rho_mat * rho_m_void)).astype(np.float64)
        return E_elem, rho_mass_elem

    if material_mode != "simp":
        raise ValueError(f"Unsupported material_mode {material_mode!r}; choose 'simp' or 'binary'.")

    E_elem = E_min + (rf**float(penal)) * (float(mesh.E0) - E_min)
    rho_m = np.where(rf >= pc, rf, (rf / pc) ** 6 * pc)
    rho_mass_elem = float(mesh.rho_mat) * rho_m
    return E_elem.astype(np.float64), rho_mass_elem.astype(np.float64)


def assign_simp_element_properties(
    mp: Any,
    mesh: StructuredHexMesh3D,
    E_elem: np.ndarray,
    rho_mass_elem: np.ndarray,
) -> None:
    """Assign per-element material properties to a Kratos `ModelPart` inside `ModifyInitialProperties()`.

    Args:
        mp: Kratos `ModelPart` containing base `Properties[1]` with `LinearElastic3DLaw`.
        mesh: Source mesh (provides Poisson's ratio `nu`).
        E_elem: Per-element Young's modulus array (MPa), length `mesh.n_elems`.
        rho_mass_elem: Per-element mass density array (tonne/mm³), length `mesh.n_elems`.
    """
    import KratosMultiphysics as KM  # type: ignore

    base_prop = mp.GetProperties()[1]
    base_law = base_prop.GetValue(KM.CONSTITUTIVE_LAW)
    nu_val = float(mesh.nu)
    for elem in mp.Elements:
        idx = elem.Id - 1
        prop = mp.CreateNewProperties(elem.Id + 10)
        prop.SetValue(KM.YOUNG_MODULUS, float(E_elem[idx]))
        prop.SetValue(KM.POISSON_RATIO, nu_val)
        prop.SetValue(KM.DENSITY, float(rho_mass_elem[idx]))
        prop.SetValue(KM.CONSTITUTIVE_LAW, base_law.Clone())
        elem.Properties = prop
