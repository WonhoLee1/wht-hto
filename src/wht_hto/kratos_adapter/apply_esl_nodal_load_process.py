"""Kratos StructuralMechanicsApplication용 ESL 절점하중(POINT_LOAD) 주입 프로세스.

`esl_load_lc_*.json` 파일을 읽어 지정한 ModelPart의 각 노드에 `POINT_LOAD`를 할당하고,
필요 시 `PointLoadCondition3D1N` / `PointLoadCondition2D1N` 조건을 자동 생성합니다.

ProjectParameters.json (`processes.loads_process_list`) 연동 예:
{
    "python_module": "wht_hto.kratos_adapter.apply_esl_nodal_load_process",
    "process_name": "ApplyESLNodalLoadProcess",
    "Parameters": {
        "model_part_name": "Structure",
        "esl_json_file": "eslm_work/outer_01/esl_load_lc_1.json",
        "scale_factor": 1.0,
        "load_tolerance": 1e-12,
        "create_point_load_conditions": true,
        "skip_fixed_dofs": true,
        "reset_existing_loads": true
    }
}

주의: Kratos `10.4.4`의 `process_factory.py`는 `"kratos_module": ""` 빈 문자열이 존재하면
`"KratosMultiphysics.."` import 오류를 일으키므로 `"kratos_module"` 키를 반드시 생략하세요.
"""

from __future__ import annotations

import json
from pathlib import Path

import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA


def Factory(settings: KM.Parameters, model: KM.Model) -> ApplyESLNodalLoadProcess:
    """Kratos Process Factory 엔트리 포인트."""
    if not isinstance(settings, KM.Parameters):
        raise TypeError("settings는 KratosMultiphysics.Parameters 객체여야 합니다.")
    return ApplyESLNodalLoadProcess(model, settings["Parameters"])


class ApplyESLNodalLoadProcess(KM.Process):
    """JSON 파일의 ESL 절점하중 벡터를 Kratos ModelPart에 POINT_LOAD로 주입합니다."""

    @staticmethod
    def GetDefaultParameters() -> KM.Parameters:
        return KM.Parameters(
            """{
                "model_part_name": "Structure",
                "esl_json_file": "",
                "scale_factor": 1.0,
                "load_tolerance": 1e-12,
                "create_point_load_conditions": true,
                "condition_sub_model_part_name": "ESL_PointLoad_Conditions",
                "properties_id": 0,
                "skip_fixed_dofs": true,
                "reset_existing_loads": true
            }"""
        )

    def __init__(self, model: KM.Model, settings: KM.Parameters) -> None:
        super().__init__()
        settings.ValidateAndAssignDefaults(self.GetDefaultParameters())

        self.model = model
        self.model_part_name: str = settings["model_part_name"].GetString()
        self.esl_json_file = Path(settings["esl_json_file"].GetString())
        self.scale_factor: float = settings["scale_factor"].GetDouble()
        self.load_tolerance: float = settings["load_tolerance"].GetDouble()
        self.create_conditions: bool = settings["create_point_load_conditions"].GetBool()
        self.cond_sub_name: str = settings["condition_sub_model_part_name"].GetString()
        self.properties_id: int = settings["properties_id"].GetInt()
        self.skip_fixed_dofs: bool = settings["skip_fixed_dofs"].GetBool()
        self.reset_existing_loads: bool = settings["reset_existing_loads"].GetBool()

        self.model_part: KM.ModelPart = self.model.GetModelPart(self.model_part_name)
        self.esl_loads: dict[int, tuple[float, float, float]] = self._load_esl_json()

    def _load_esl_json(self) -> dict[int, tuple[float, float, float]]:
        """esl_load_lc_*.json을 읽어 {node_id: (fx, fy, fz)} 딕셔너리로 변환합니다."""
        if not self.esl_json_file.is_file():
            raise FileNotFoundError(f"ESL 하중 JSON 파일을 찾을 수 없습니다: {self.esl_json_file}")

        raw = json.loads(self.esl_json_file.read_text(encoding="utf-8"))
        parsed: dict[int, tuple[float, float, float]] = {}

        for nid_str, vec in raw.items():
            nid = int(nid_str)
            fx = float(vec[0]) * self.scale_factor if len(vec) > 0 else 0.0
            fy = float(vec[1]) * self.scale_factor if len(vec) > 1 else 0.0
            fz = float(vec[2]) * self.scale_factor if len(vec) > 2 else 0.0

            if (fx * fx + fy * fy + fz * fz) ** 0.5 > self.load_tolerance:
                parsed[nid] = (fx, fy, fz)

        return parsed

    def _get_condition_name(self) -> str:
        """ModelPart의 DOMAIN_SIZE에 따라 2D/3D PointLoadCondition 이름을 결정합니다."""
        domain_size = self.model_part.ProcessInfo[KM.DOMAIN_SIZE]
        if domain_size == 2:
            return "PointLoadCondition2D1N"
        return "PointLoadCondition3D1N"

    def _ensure_point_load_conditions(self) -> None:
        """Kratos가 POINT_LOAD를 우변(RHS)에 조립할 수 있도록 PointLoadCondition을 생성합니다."""
        if not self.create_conditions or not self.esl_loads:
            return

        cond_name = self._get_condition_name()
        root_mp = self.model_part.GetRootModelPart()

        # 기존 Condition ID와 충돌하지 않도록 최대 ID 이후부터 부여
        next_cond_id = max((c.Id for c in root_mp.Conditions), default=0) + 1

        # 이미 PointLoadCondition이 걸린 노드 ID 수집 (중복 생성 방지)
        existing_point_load_nodes: set[int] = set()
        for cond in root_mp.Conditions:
            geom = cond.GetGeometry()
            if len(geom) == 1:
                existing_point_load_nodes.add(geom[0].Id)

        # 전용 SubModelPart 준비
        if self.model_part.HasSubModelPart(self.cond_sub_name):
            cond_mp = self.model_part.GetSubModelPart(self.cond_sub_name)
        else:
            cond_mp = self.model_part.CreateSubModelPart(self.cond_sub_name)

        # Properties 확보
        if root_mp.HasProperties(self.properties_id):
            props = root_mp.GetProperties()[self.properties_id]
        else:
            props = root_mp.CreateNewProperties(self.properties_id)

        for nid in self.esl_loads:
            if nid in existing_point_load_nodes:
                continue
            if not self.model_part.HasNode(nid):
                continue

            # Kratos requires the condition's nodes to be members of the sub-model part it is created in.
            if not cond_mp.HasNode(nid):
                cond_mp.AddNodes([nid])
            cond_mp.CreateNewCondition(cond_name, next_cond_id, [nid], props)
            next_cond_id += 1

    def _apply_nodal_loads(self) -> None:
        """각 노드의 POINT_LOAD 변수를 ESL 벡터로 설정합니다."""
        if self.reset_existing_loads:
            zero_vec = KM.Array3([0.0, 0.0, 0.0])
            for node in self.model_part.Nodes:
                node.SetSolutionStepValue(SMA.POINT_LOAD, 0, zero_vec)

        for nid, (fx, fy, fz) in self.esl_loads.items():
            if not self.model_part.HasNode(nid):
                continue

            node = self.model_part.GetNode(nid)
            if self.skip_fixed_dofs:
                if node.IsFixed(KM.DISPLACEMENT_X):
                    fx = 0.0
                if node.IsFixed(KM.DISPLACEMENT_Y):
                    fy = 0.0
                if node.IsFixed(KM.DISPLACEMENT_Z):
                    fz = 0.0

            node.SetSolutionStepValue(SMA.POINT_LOAD, 0, KM.Array3([fx, fy, fz]))

    def ExecuteBeforeSolutionLoop(self) -> None:
        """해석 루프 시작 전 PointLoadCondition을 생성하고 초기 하중을 적용합니다."""
        self._ensure_point_load_conditions()
        self._apply_nodal_loads()

    def ExecuteInitializeSolutionStep(self) -> None:
        """각 해석 스텝 시작 시 ESL 하중을 유지/갱신합니다."""
        self._apply_nodal_loads()
