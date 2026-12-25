"""Kratos Multiphysics 10.4.4 Eigenvalue + Modal dynamic verification runner."""
from __future__ import annotations

import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.kratos_adapter.mdpa_bridge import (
    assign_simp_element_properties,
    compute_simp_element_materials,
    export_structured_hex_to_mdpa,
    write_kratos_materials_json,
)


@dataclass
class KratosModalResult:
    """Result container for Kratos 10.4.4 eigenvalue (modal) analysis."""

    frequencies_hz: list[float]
    eigenvalues: list[float]
    lumped_mass: bool
    material_mode: str
    elapsed_s: float
    n_elems: int
    n_nodes: int


def compute_rayleigh_damping(f1_hz: float, f2_hz: float, zeta: float = 0.03) -> tuple[float, float]:
    """Compute mass- and stiffness-proportional Rayleigh damping coefficients `(alpha, beta)`.

    Args:
        f1_hz: First target natural frequency (Hz).
        f2_hz: Second target natural frequency (Hz). Clamped to at least `1.05 * f1_hz` if close.
        zeta: Target modal damping ratio at `f1_hz` and `f2_hz`.

    Returns:
        Tuple `(rayleigh_alpha, rayleigh_beta)` satisfying `C = alpha * M + beta * K`.
    """
    if f1_hz <= 0.0 or zeta <= 0.0:
        return 0.0, 0.0
    w1 = 2.0 * math.pi * float(f1_hz)
    w2 = 2.0 * math.pi * max(float(f2_hz), 1.05 * float(f1_hz))
    alpha = 2.0 * float(zeta) * w1 * w2 / (w1 + w2)
    beta = 2.0 * float(zeta) / (w1 + w2)
    return float(alpha), float(beta)


def build_kratos_eigen_project_params(
    mdpa_stem: str,
    n_modes: int = 6,
    *,
    materials_filename: str = "StructuralMaterials.json",
    echo_level: int = 0,
    fixed_submodelpart: str = "Structure.AxisA_Fixed",
) -> dict[str, Any]:
    """Generate Kratos 10.4.4 StructuralMechanicsApplication Eigenvalue `ProjectParameters.json` dict.

    Args:
        mdpa_stem: `.mdpa` path stem (without extension) for Kratos model import.
        n_modes: Number of lowest eigenvalues/modes to compute.
        materials_filename: Path to single-property `StructuralMaterials.json`.
        echo_level: Kratos verbosity level (0 = silent).
        fixed_submodelpart: SubModelPart name with fixed displacement BCs.

    Returns:
        JSON-serializable Kratos `ProjectParameters` dictionary.
    """
    return {
        "problem_data": {
            "problem_name": Path(mdpa_stem).name,
            "parallel_type": "OpenMP",
            "echo_level": int(echo_level),
            "start_time": 0.0,
            "end_time": 1.0,
        },
        "solver_settings": {
            "solver_type": "eigen_value",
            "model_part_name": "Structure",
            "domain_size": 3,
            "time_stepping": {"time_step": 1.0},
            "model_import_settings": {"input_type": "mdpa", "input_filename": str(mdpa_stem)},
            "material_import_settings": {"materials_filename": str(materials_filename)},
            "eigensolver_settings": {
                "solver_type": "spectra_sym_g_eigs_shift",
                "number_of_eigenvalues": int(n_modes),
                "max_iteration": 1000,
                "echo_level": int(echo_level),
            },
        },
        "processes": {
            "constraints_process_list": [
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": fixed_submodelpart,
                        "variable_name": "DISPLACEMENT",
                        "constrained": [True, True, True],
                        "value": [0.0, 0.0, 0.0],
                    },
                }
            ]
        },
    }


def run_kratos_modal_analysis(project_params_path: str | Path) -> dict[str, Any]:
    """Execute a Kratos 10.4.4 eigenvalue analysis from a `ProjectParameters.json` file.

    Args:
        project_params_path: Path to a valid Kratos eigenvalue `ProjectParameters.json`.

    Returns:
        Dict with sorted `"eigenvalues"` (rad²/s²) and `"frequencies_hz"` (Hz).
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    with open(project_params_path, "r", encoding="utf-8") as f:
        params = KM.Parameters(json.dumps(json.load(f)))
    model = KM.Model()
    sim = StructuralMechanicsAnalysis(model, params)
    sim.Run()
    mp = model.GetModelPart("Structure")
    eigenvalues = sorted(float(v) for v in mp.ProcessInfo[SMA.EIGENVALUE_VECTOR])
    freqs_hz = [math.sqrt(max(ev, 0.0)) / (2.0 * math.pi) for ev in eigenvalues]
    return {"eigenvalues": eigenvalues, "frequencies_hz": freqs_hz}


def run_kratos_eigenvalue_verification(
    mesh: StructuredHexMesh3D,
    rho_3d: np.ndarray | None = None,
    *,
    n_modes: int = 6,
    penal: float = 3.0,
    pedersen_cutoff: float = 0.1,
    lumped_mass: bool = False,
    material_mode: Literal["simp", "binary"] = "simp",
    solid_threshold: float = 0.45,
    fixed_nodes: np.ndarray | None = None,
    fixed_dofs: np.ndarray | None = None,
    work_dir: str | Path | None = None,
) -> KratosModalResult:
    """Run live Kratos 10.4.4 eigenvalue verification on a 3D SIMP/binary topology.

    Args:
        mesh: Source structured 3D H8 hexahedral mesh (`mm-N-s-MPa-tonne`).
        rho_3d: Element density field `(nx, ny, nz)` or `None` for uniform solid material.
        n_modes: Number of lowest modes to extract.
        penal: SIMP stiffness penalization exponent `p`.
        pedersen_cutoff: Pedersen (2000) low-density mass cutoff.
        lumped_mass: If True, enable Kratos lumped mass matrix (matches `lumped_mass_vector` to ~1e-14).
        material_mode: `"simp"` for continuous SIMP or `"binary"` for thresholded solid/void check.
        solid_threshold: Solid threshold used when `material_mode="binary"`.
        fixed_nodes: Optional 0-based fixed node indices (defaults to `mesh.axis_A_nodes`).
        work_dir: Optional directory for intermediate Kratos files; uses `TemporaryDirectory` if `None`.

    Returns:
        `KratosModalResult` containing sorted eigenvalues, natural frequencies (Hz), and timing.
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    E_elem, rho_mass_elem = compute_simp_element_materials(
        mesh,
        rho_3d,
        penal=penal,
        pedersen_cutoff=pedersen_cutoff,
        material_mode=material_mode,
        solid_threshold=solid_threshold,
    )

    class _SimpModalAnalysis(StructuralMechanicsAnalysis):
        def ModifyAfterSolverInitialize(self) -> None:
            pass

        def ModifyInitialProperties(self) -> None:
            super().ModifyInitialProperties()
            mp_loc = self.model.GetModelPart("Structure")
            if lumped_mass:
                mp_loc.ProcessInfo.SetValue(KM.COMPUTE_LUMPED_MASS_MATRIX, True)
            assign_simp_element_properties(mp_loc, mesh, E_elem, rho_mass_elem)

    def _execute(tdp: Path) -> KratosModalResult:
        t0 = time.perf_counter()
        mdpa_path = export_structured_hex_to_mdpa(
            mesh,
            tdp / "model.mdpa",
            fixed_nodes=fixed_nodes,
            include_point_load_conditions=False,
        )
        mat_path = write_kratos_materials_json(mesh, tdp / "StructuralMaterials.json")
        params_dict = build_kratos_eigen_project_params(
            str(mdpa_path.with_suffix("")),
            n_modes=n_modes,
            materials_filename=str(mat_path),
            echo_level=0,
        )
        if fixed_dofs is not None:
            params_dict["processes"]["constraints_process_list"] = []
        model = KM.Model()
        sim = _SimpModalAnalysis(model, KM.Parameters(json.dumps(params_dict)))
        if fixed_dofs is not None:
            sim.Initialize()
            mp = model.GetModelPart("Structure")
            comp_vars = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z)
            for dof in np.unique(np.asarray(fixed_dofs, dtype=np.int64)):
                nd = mp.GetNode(int(dof // 3) + 1)
                var = comp_vars[int(dof % 3)]
                nd.Fix(var)
                nd.SetSolutionStepValue(var, 0.0)
            sim.RunSolutionLoop()
            sim.Finalize()
        else:
            sim.Run()
        mp = model.GetModelPart("Structure")
        eigenvalues = sorted(float(v) for v in mp.ProcessInfo[SMA.EIGENVALUE_VECTOR])
        freqs_hz = [math.sqrt(max(ev, 0.0)) / (2.0 * math.pi) for ev in eigenvalues]
        elapsed = time.perf_counter() - t0
        return KratosModalResult(
            frequencies_hz=freqs_hz,
            eigenvalues=eigenvalues,
            lumped_mass=bool(lumped_mass),
            material_mode=material_mode,
            elapsed_s=float(elapsed),
            n_elems=mesh.n_elems,
            n_nodes=mesh.n_nodes,
        )

    if work_dir is not None:
        d = Path(work_dir)
        d.mkdir(parents=True, exist_ok=True)
        return _execute(d)

    with tempfile.TemporaryDirectory() as td:
        return _execute(Path(td))
