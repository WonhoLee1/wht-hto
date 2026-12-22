"""Real-Kratos tests for the ESL nodal POINT_LOAD injection process (no mocks)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

KM = pytest.importorskip("KratosMultiphysics")
SMA = pytest.importorskip("KratosMultiphysics.StructuralMechanicsApplication")

from wht_hto.kratos_adapter.apply_esl_nodal_load_process import (
    ApplyESLNodalLoadProcess,
    Factory,
)

pytestmark = pytest.mark.kratos


def _build_model(n_nodes: int = 4) -> KM.Model:
    model = KM.Model()
    mp = model.CreateModelPart("Structure")
    mp.ProcessInfo.SetValue(KM.DOMAIN_SIZE, 3)
    mp.AddNodalSolutionStepVariable(SMA.POINT_LOAD)
    mp.AddNodalSolutionStepVariable(KM.DISPLACEMENT)
    mp.AddNodalSolutionStepVariable(KM.REACTION)
    var_utils = KM.VariableUtils()
    var_utils.AddDof(KM.DISPLACEMENT_X, KM.REACTION_X, mp)
    var_utils.AddDof(KM.DISPLACEMENT_Y, KM.REACTION_Y, mp)
    var_utils.AddDof(KM.DISPLACEMENT_Z, KM.REACTION_Z, mp)
    for i in range(1, n_nodes + 1):
        mp.CreateNewNode(i, float(i), 0.0, 0.0)
    return model


def _write_load_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _settings(json_path: Path, **overrides) -> KM.Parameters:
    params = {"model_part_name": "Structure", "esl_json_file": str(json_path)}
    params.update(overrides)
    return KM.Parameters(json.dumps(params))


def _load(node) -> list[float]:
    v = node.GetSolutionStepValue(SMA.POINT_LOAD, 0)
    return [float(v[0]), float(v[1]), float(v[2])]


def test_point_load_values_and_scale_factor(tmp_path: Path) -> None:
    model = _build_model()
    load_file = _write_load_json(
        tmp_path / "esl_load_lc_1.json",
        {"1": [10.0, 0.0, -5.0], "3": [0.0, 2.0, 0.0], "4": [0.0, 0.0, 0.0]},
    )
    proc = ApplyESLNodalLoadProcess(
        model,
        _settings(load_file, scale_factor=2.0, create_point_load_conditions=False),
    )
    proc.ExecuteBeforeSolutionLoop()

    mp = model.GetModelPart("Structure")
    assert _load(mp.GetNode(1)) == pytest.approx([20.0, 0.0, -10.0])
    assert _load(mp.GetNode(3)) == pytest.approx([0.0, 4.0, 0.0])
    # Zero-magnitude entries are dropped by load_tolerance, node keeps its zero load.
    assert _load(mp.GetNode(4)) == pytest.approx([0.0, 0.0, 0.0])
    assert _load(mp.GetNode(2)) == pytest.approx([0.0, 0.0, 0.0])


def test_fixed_dofs_are_zeroed_when_skip_enabled(tmp_path: Path) -> None:
    model = _build_model()
    mp = model.GetModelPart("Structure")
    mp.GetNode(1).Fix(KM.DISPLACEMENT_X)
    mp.GetNode(1).Fix(KM.DISPLACEMENT_Z)
    load_file = _write_load_json(tmp_path / "l.json", {"1": [7.0, 8.0, 9.0]})

    proc = ApplyESLNodalLoadProcess(
        model, _settings(load_file, create_point_load_conditions=False, skip_fixed_dofs=True)
    )
    proc.ExecuteInitializeSolutionStep()
    assert _load(mp.GetNode(1)) == pytest.approx([0.0, 8.0, 0.0])

    proc_keep = ApplyESLNodalLoadProcess(
        model, _settings(load_file, create_point_load_conditions=False, skip_fixed_dofs=False)
    )
    proc_keep.ExecuteInitializeSolutionStep()
    assert _load(mp.GetNode(1)) == pytest.approx([7.0, 8.0, 9.0])


def test_reset_clears_previous_loads(tmp_path: Path) -> None:
    model = _build_model()
    mp = model.GetModelPart("Structure")
    mp.GetNode(2).SetSolutionStepValue(SMA.POINT_LOAD, 0, KM.Array3([1.0, 1.0, 1.0]))
    load_file = _write_load_json(tmp_path / "l.json", {"1": [3.0, 0.0, 0.0]})

    proc = ApplyESLNodalLoadProcess(model, _settings(load_file, create_point_load_conditions=False))
    proc.ExecuteBeforeSolutionLoop()
    assert _load(mp.GetNode(2)) == pytest.approx([0.0, 0.0, 0.0])
    assert _load(mp.GetNode(1)) == pytest.approx([3.0, 0.0, 0.0])


def test_point_load_conditions_created_once(tmp_path: Path) -> None:
    model = _build_model()
    mp = model.GetModelPart("Structure")
    load_file = _write_load_json(
        tmp_path / "l.json",
        {"1": [1.0, 0.0, 0.0], "2": [0.0, 1.0, 0.0], "4": [0.0, 0.0, 1.0]},
    )
    proc = ApplyESLNodalLoadProcess(model, _settings(load_file))
    proc.ExecuteBeforeSolutionLoop()

    cond_mp = mp.GetSubModelPart("ESL_PointLoad_Conditions")
    assert cond_mp.NumberOfConditions() == 3
    names = {c.GetGeometry()[0].Id for c in cond_mp.Conditions}
    assert names == {1, 2, 4}
    assert all(len(c.GetGeometry()) == 1 for c in cond_mp.Conditions)

    # Second call must not duplicate conditions on nodes that already carry one.
    proc.ExecuteBeforeSolutionLoop()
    assert mp.GetRootModelPart().NumberOfConditions() == 3


def test_missing_json_raises(tmp_path: Path) -> None:
    model = _build_model()
    with pytest.raises(FileNotFoundError):
        ApplyESLNodalLoadProcess(model, _settings(tmp_path / "does_not_exist.json"))


def test_factory_reads_nested_parameters(tmp_path: Path) -> None:
    model = _build_model()
    load_file = _write_load_json(tmp_path / "l.json", {"2": [0.0, 0.0, 5.0]})
    settings = KM.Parameters(
        json.dumps(
            {
                "python_module": "apply_esl_nodal_load_process",
                "process_name": "ApplyESLNodalLoadProcess",
                "Parameters": {
                    "model_part_name": "Structure",
                    "esl_json_file": str(load_file),
                    "create_point_load_conditions": False,
                },
            }
        )
    )
    proc = Factory(settings, model)
    proc.ExecuteBeforeSolutionLoop()
    assert _load(model.GetModelPart("Structure").GetNode(2)) == pytest.approx([0.0, 0.0, 5.0])
