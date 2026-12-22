"""ESLM 외부 루프 (Modal transient -> ESL 추출 -> 다중하중 SIMP 위상최적화), 독립 모듈.

워크플로:
    1. 모달 해석 (Kratos StructuralMechanicsApplication, eigen_value)
    2. 모달 중첩 천이진동해석 (NumPy: 평균가속도 Newmark-beta, 피크 시점 선정)
    3. 등가정하중(ESL) 추출 (요소별 K_e * z_e(t_k) 조립 -> 절점 하중 벡터)
    4. 다중 하중케이스 정적 SIMP 위상최적화 (Kratos OptimizationApplication)
    5. 밀도 갱신 및 Outer Loop 수렴 판정

상태 (검증 등급):
    - [VERIFIED] 모달 Newmark 적분(비감쇠 SDOF 계단하중 해석해와 비교), 요소별 SIMP 속성 할당,
      ESL 조립 경로: `tests/test_eslm_outer_loop.py`.
    - [UNVERIFIED] `build_multi_loadcase_opt_config`의 OptimizationApplication 키 이름과
      `run_inner_static_topopt`: 설치된 10.4.4 스키마와 일치 여부 미확인. 마스터플랜 v3.7.6 기록상
      `simp_control/simp_settings` 키는 설치본 스키마와 다름. 실행 전 스키마 확인 필수.
    - 모달/정적 해석에는 `ProjectParameters_eigen.json`, `ProjectParameters_static.json` 템플릿이 필요.

ESL 하중 주입은 `wht_hto.kratos_adapter.apply_esl_nodal_load_process`(ApplyESLNodalLoadProcess)가 담당합니다.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks


@dataclass
class ESLMConfig:
    """ESLM 모달 천이 위상최적화 전체 파라미터."""

    # 모델 및 파일 경로
    model_part_name: str = "Structure"
    design_sub_model_part: str = "Parts_Solid"
    mdpa_file_name: str = "structure_mesh"
    eigen_params_file: str = "ProjectParameters_eigen.json"
    static_template_params_file: str = "ProjectParameters_static.json"
    work_dir: Path = field(default_factory=lambda: Path("eslm_work"))

    # 자유도 및 물성
    dofs_per_node: int = 3  # 2D: 2 (UX, UY), 3D: 3 (UX, UY, UZ)
    e0: float = 210e9  # 기준 탄성계수 [Pa]
    e_min: float = 1e-3 * 210e9
    poisson_ratio: float = 0.3
    rho0: float = 7850.0  # 기준 밀도 [kg/m^3]
    rho_min: float = 1e-3

    # 모달 천이진동해석 설정
    modal_damping_ratio: float = 0.02
    t_end: float = 0.5
    dt: float = 1e-3
    num_esl_loadcases: int = 5  # 추출할 주요 피크 시점(하중 케이스) 개수

    # SIMP 및 국부 모드 방지 보간 설정
    penalty: float = 3.0
    localized_mode_cutoff: float = 0.1  # rho < cutoff 구간에서 질량 보간 차수 조정
    filter_radius: float = 0.1
    mass_fraction_limit: float = 0.4

    # Outer / Inner 루프 제어
    max_outer_iter: int = 10
    inner_opt_max_iter: int = 5  # ESLM 안정성을 위해 사이클당 Inner 반복 제한
    density_change_tol: float = 1e-2


# Kratos 요소별 Properties 번호 오프셋 (mdpa_bridge.assign_simp_element_properties와 동일 규칙)
_ELEM_PROPS_ID_OFFSET = 10


def simp_modified_moduli(rho: float, cfg: ESLMConfig) -> tuple[float, float]:
    """수정 SIMP 보간: (탄성계수 E_eff, 질량밀도 rho_eff [kg/m^3]).

    강성은 표준 SIMP(p=cfg.penalty). 질량은 cutoff 이상에서 선형, cutoff 이하에서
    (rho/cutoff)^6 * cutoff 로 급감시켜 저밀도 영역의 가짜 국부 모드를 억제합니다.
    cutoff에서 값이 연속입니다: (c/c)^6*c = c.
    """
    rho = float(np.clip(rho, cfg.rho_min, 1.0))
    e_eff = cfg.e_min + (rho**cfg.penalty) * (cfg.e0 - cfg.e_min)
    if rho >= cfg.localized_mode_cutoff:
        m_factor = rho
    else:
        m_factor = (rho / cfg.localized_mode_cutoff) ** 6 * cfg.localized_mode_cutoff
    rho_eff = max(m_factor * cfg.rho0, cfg.rho_min * cfg.rho0)
    return e_eff, rho_eff


def assign_eslm_element_properties(
    model_part: Any,
    elem_densities: dict[int, float],
    cfg: ESLMConfig,
) -> None:
    """요소마다 독립 Properties를 만들어 SIMP 물성을 할당합니다.

    Kratos 요소는 보통 Properties를 공유하므로, 공유 Properties에 요소별 값을 쓰면
    마지막 요소 값이 그룹 전체에 적용됩니다. 따라서 요소별 Properties를 새로 만듭니다
    (`mdpa_bridge.assign_simp_element_properties`와 같은 방식). `ModifyInitialProperties()`
    안에서 호출해야 합니다.
    """
    import KratosMultiphysics as KM  # type: ignore

    base_law = model_part.GetProperties()[1].GetValue(KM.CONSTITUTIVE_LAW)
    for elem in model_part.Elements:
        rho = elem_densities.get(elem.Id, 1.0)
        e_eff, rho_eff = simp_modified_moduli(rho, cfg)
        prop_id = elem.Id + _ELEM_PROPS_ID_OFFSET
        if model_part.HasProperties(prop_id):
            prop = model_part.GetProperties()[prop_id]
        else:
            prop = model_part.CreateNewProperties(prop_id)
        prop.SetValue(KM.YOUNG_MODULUS, float(e_eff))
        prop.SetValue(KM.POISSON_RATIO, float(cfg.poisson_ratio))
        prop.SetValue(KM.DENSITY, float(rho_eff))
        prop.SetValue(KM.CONSTITUTIVE_LAW, base_law.Clone())
        elem.Properties = prop


# ---------------------------------------------------------------------------
# 1. 모달 해석 (Kratos StructuralMechanicsApplication)
# ---------------------------------------------------------------------------
def run_modal_analysis(
    elem_densities: dict[int, float],
    cfg: ESLMConfig,
) -> tuple[Any, Any, np.ndarray, np.ndarray, list[int]]:
    """현재 설계 밀도에 대해 Kratos 고유치 해석을 수행하고 모드 데이터를 추출합니다.

    Returns:
        model: Kratos Model. ModelPart가 모델 수명에 묶여 있으므로 함께 반환해 살려 둡니다.
        model_part: 고유치 해석이 완료된 ModelPart (K_e 추출에 재사용)
        omegas: 고유각진동수 배열, shape (n_modes,) [rad/s]
        phi: 질량정규화 모드형상 행렬, shape (n_dofs, n_modes)
        node_ids: DOF 정렬 기준이 되는 노드 ID 리스트
    """
    import KratosMultiphysics as KM  # type: ignore
    import KratosMultiphysics.StructuralMechanicsApplication as SMA  # type: ignore
    from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (  # type: ignore
        StructuralMechanicsAnalysis,
    )

    with open(cfg.eigen_params_file, encoding="utf-8") as f:
        eigen_params = KM.Parameters(f.read())

    class _ESLMModalAnalysis(StructuralMechanicsAnalysis):
        def ModifyInitialProperties(self) -> None:
            super().ModifyInitialProperties()
            if elem_densities:
                assign_eslm_element_properties(self.model.GetModelPart(cfg.model_part_name), elem_densities, cfg)

    model = KM.Model()
    analysis = _ESLMModalAnalysis(model, eigen_params)
    analysis.Initialize()
    model_part = model.GetModelPart(cfg.model_part_name)
    analysis.RunSolutionLoop()

    # 고유치 (lambda_r = omega_r^2) 추출
    eigenvalues = np.array(list(model_part.ProcessInfo[SMA.EIGENVALUE_VECTOR]), dtype=float)
    omegas = np.sqrt(np.maximum(eigenvalues, 0.0))
    n_modes = len(omegas)

    # 절점별 고유벡터 행렬 조립: shape (n_nodes * dofs_per_node, n_modes)
    nodes = sorted(model_part.Nodes, key=lambda n: n.Id)
    node_ids = [n.Id for n in nodes]
    n_dofs = len(nodes) * cfg.dofs_per_node
    phi = np.zeros((n_dofs, n_modes), dtype=float)

    for idx, node in enumerate(nodes):
        # Kratos EIGENVECTOR_MATRIX는 (n_modes, n_node_dofs) 형태
        ev_mat = np.array(node.GetValue(SMA.EIGENVECTOR_MATRIX), dtype=float)
        base = idx * cfg.dofs_per_node
        phi[base : base + cfg.dofs_per_node, :] = ev_mat[:, : cfg.dofs_per_node].T

    return model, model_part, omegas, phi, node_ids


# ---------------------------------------------------------------------------
# 2. 모달 중첩 천이진동해석 (NumPy) 및 피크 시점 선정
# ---------------------------------------------------------------------------
def solve_modal_transient_scipy(
    omegas: np.ndarray,
    phi: np.ndarray,
    force_func: Callable[[float, int], np.ndarray],
    cfg: ESLMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """모달 좌표계에서 평균가속도 Newmark-beta 적분으로 천이 응답을 계산합니다.

    방정식: q_ddot + 2*zeta*omega*q_dot + omega^2*q = Phi^T * f(t)   (M_mod = I 가정)

    Args:
        omegas: 고유각진동수 (n_modes,)
        phi: 질량정규화 모드형상 행렬 (n_dofs, n_modes)
        force_func: (t, n_dofs) -> 물리 외력 벡터 f(t) (n_dofs,)
        cfg: ESLMConfig

    Returns:
        times: 시간 배열 (n_steps,)
        peak_indices: 선정된 주요 피크 시점 인덱스 (<= num_esl_loadcases)
        peak_displacements: 각 피크 시점의 물리 변위, shape (n_peaks, n_dofs)
    """
    n_dofs, n_modes = phi.shape
    times = np.arange(0.0, cfg.t_end + 0.5 * cfg.dt, cfg.dt)
    n_steps = len(times)

    # Newmark-beta (평균가속도법: 무조건 안정)
    dt = cfg.dt
    gamma, beta = 0.5, 0.25
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = (dt / 2.0) * (gamma / beta - 2.0)

    c_mod = 2.0 * cfg.modal_damping_ratio * omegas
    k_mod = omegas**2
    k_eff = k_mod + a0 + a1 * c_mod

    q = np.zeros((n_steps, n_modes), dtype=float)
    q_dot = np.zeros(n_modes, dtype=float)

    p0 = phi.T @ force_func(times[0], n_dofs)
    q_ddot = p0 - c_mod * q_dot - k_mod * q[0]

    for i in range(1, n_steps):
        p_t = phi.T @ force_func(times[i], n_dofs)
        rhs = (
            p_t
            + (a0 * q[i - 1] + a2 * q_dot + a3 * q_ddot)
            + c_mod * (a1 * q[i - 1] + a4 * q_dot + a5 * q_ddot)
        )
        q_new = rhs / k_eff
        q_ddot_new = a0 * (q_new - q[i - 1]) - a2 * q_dot - a3 * q_ddot
        q_dot_new = q_dot + dt * ((1.0 - gamma) * q_ddot + gamma * q_ddot_new)

        q[i] = q_new
        q_dot = q_dot_new
        q_ddot = q_ddot_new

    # 피크 탐색용 모달 에너지 프록시 ||q_r * omega_r||
    modal_energy_proxy = np.linalg.norm(q * np.maximum(omegas, 1.0), axis=1)
    peaks, _ = find_peaks(modal_energy_proxy)

    if len(peaks) == 0:
        peak_indices = np.array([int(np.argmax(modal_energy_proxy))], dtype=int)
    else:
        top_order = np.argsort(modal_energy_proxy[peaks])[::-1][: cfg.num_esl_loadcases]
        peak_indices = np.sort(peaks[top_order])

    # 선택된 시점에서만 물리 변위 z(t_k) = Phi @ q(t_k) 복원 (메모리 절약)
    peak_displacements = (phi @ q[peak_indices].T).T
    return times, peak_indices, peak_displacements


# ---------------------------------------------------------------------------
# 3. 요소별 강성행렬 기반 ESL 추출: f_eq(t_k) = sum_e K_e * z_e(t_k)
# ---------------------------------------------------------------------------
def extract_esl_vectors(
    model_part: Any,
    node_ids: list[int],
    peak_displacements: np.ndarray,
    cfg: ESLMConfig,
) -> list[dict[int, np.ndarray]]:
    """각 피크 시점의 동적 변위 z(t_k)에 대해 f_eq = sum_e (K_e * z_e)를 계산합니다."""
    import KratosMultiphysics as KM  # type: ignore

    node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    n_peaks = peak_displacements.shape[0]
    esl_list: list[dict[int, np.ndarray]] = [
        {nid: np.zeros(cfg.dofs_per_node, dtype=float) for nid in node_ids} for _ in range(n_peaks)
    ]

    process_info = model_part.ProcessInfo
    lhs = KM.Matrix()

    for elem in model_part.Elements:
        elem.CalculateLeftHandSide(lhs, process_info)
        k_e = np.array(lhs, dtype=float)
        e_node_ids = [node.Id for node in elem.GetGeometry()]
        n_elem_dofs = len(e_node_ids) * cfg.dofs_per_node

        if k_e.shape[0] < n_elem_dofs:
            continue

        for k in range(n_peaks):
            z_e = np.zeros(n_elem_dofs, dtype=float)
            for local_i, nid in enumerate(e_node_ids):
                g_base = node_id_to_idx[nid] * cfg.dofs_per_node
                l_base = local_i * cfg.dofs_per_node
                z_e[l_base : l_base + cfg.dofs_per_node] = peak_displacements[
                    k, g_base : g_base + cfg.dofs_per_node
                ]

            f_e = k_e[:n_elem_dofs, :n_elem_dofs] @ z_e
            for local_i, nid in enumerate(e_node_ids):
                l_base = local_i * cfg.dofs_per_node
                esl_list[k][nid] += f_e[l_base : l_base + cfg.dofs_per_node]

    return esl_list


# ---------------------------------------------------------------------------
# 4. 다중 하중케이스 정적 SIMP 위상최적화 설정 (UNVERIFIED: 10.4.4 키 미확인)
# ---------------------------------------------------------------------------
def write_esl_static_project_files(
    esl_list: list[dict[int, np.ndarray]],
    outer_iter: int,
    cfg: ESLMConfig,
) -> list[Path]:
    """ESL 하중 케이스별 정적 ProjectParameters JSON과 하중 파일(esl_load_lc_*.json)을 생성합니다."""
    cycle_dir = cfg.work_dir / f"outer_{outer_iter:02d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg.static_template_params_file, encoding="utf-8") as f:
        base_static_params = json.load(f)

    param_files: list[Path] = []
    for lc_idx, esl_nodal in enumerate(esl_list, start=1):
        load_file = cycle_dir / f"esl_load_lc_{lc_idx}.json"
        serializable = {str(nid): vec.tolist() for nid, vec in esl_nodal.items()}
        load_file.write_text(json.dumps(serializable), encoding="utf-8")

        lc_params = copy.deepcopy(base_static_params)
        lc_params.setdefault("processes", {}).setdefault("loads_process_list", []).append(
            {
                "python_module": "apply_esl_nodal_load_process",
                "kratos_module": "",
                "process_name": "ApplyESLNodalLoadProcess",
                "Parameters": {
                    "model_part_name": cfg.model_part_name,
                    "esl_json_file": str(load_file.resolve()),
                },
            }
        )

        lc_param_file = cycle_dir / f"ProjectParameters_lc_{lc_idx}.json"
        lc_param_file.write_text(json.dumps(lc_params, indent=4), encoding="utf-8")
        param_files.append(lc_param_file)

    return param_files


def build_multi_loadcase_opt_config(
    static_param_files: list[Path],
    cfg: ESLMConfig,
) -> dict[str, Any]:
    """[UNVERIFIED] L개 ESL 정적 하중케이스를 결합한 OptimizationApplication 설정.

    주의: `simp_control`/`simp_settings`/`<=` 키는 Kratos 10.4.4 설치본 스키마와 일치한다고
    확인되지 않았습니다. 마스터플랜 v3.7.6 기록상 설치본은 `material.simp_control` +
    `list_of_materials` 구조를 사용합니다. 실행 전 스키마 대조 필수.
    """
    design_domain = f"{cfg.model_part_name}.{cfg.design_sub_model_part}"
    n_lc = len(static_param_files)
    weight = 1.0 / max(n_lc, 1)

    analyses_settings = []
    responses_settings = []
    weighted_terms = []

    for idx, param_file in enumerate(static_param_files, start=1):
        analysis_name = f"static_lc_{idx}"
        response_name = f"strain_energy_lc_{idx}"
        analyses_settings.append(
            {
                "name": analysis_name,
                "type": "structural_mechanics_analysis",
                "settings": {"project_parameters_file": str(param_file)},
            }
        )
        responses_settings.append(
            {
                "name": response_name,
                "type": "linear_strain_energy_response_function",
                "settings": {"evaluated_model_part_names": [design_domain], "analysis_name": analysis_name},
            }
        )
        weighted_terms.append({"response_name": response_name, "weight": weight})

    responses_settings.append(
        {
            "name": "combined_compliance",
            "type": "linear_combination_response_function",
            "settings": {"responses": weighted_terms},
        }
    )
    responses_settings.append(
        {
            "name": "mass",
            "type": "mass_response_function",
            "settings": {"evaluated_model_part_names": [design_domain]},
        }
    )

    return {
        "model_parts_controller_settings": {
            "type": "mdpa_model_part_controller",
            "settings": {"model_parts": [{"name": cfg.model_part_name, "mdpa_file_name": cfg.mdpa_file_name}]},
        },
        "analyses_settings": analyses_settings,
        "responses_settings": responses_settings,
        "controls_settings": [
            {
                "name": "topology_simp",
                "type": "simp_control",
                "settings": {
                    "controlled_model_part_names": [design_domain],
                    "filter_settings": {"filter_type": "explicit_filter", "filter_radius": cfg.filter_radius},
                    "simp_settings": {
                        "penalty": cfg.penalty,
                        "youngs_modulus_min": cfg.e_min,
                        "density_min": cfg.rho_min,
                    },
                },
            }
        ],
        "algorithm_settings": {
            "name": "eslm_inner_opt",
            "type": "algorithm_gradient_projection",
            "settings": {
                "max_iter": cfg.inner_opt_max_iter,
                "objective": {"response_name": "combined_compliance", "type": "minimization"},
                "constraints": [
                    {"response_name": "mass", "type": "<=", "scaled_ref_value": cfg.mass_fraction_limit}
                ],
                "controls": ["topology_simp"],
            },
        },
        "processes": {"kratos_processes": [], "optimization_data_processes": []},
    }


def run_inner_static_topopt(opt_config: dict[str, Any], cfg: ESLMConfig) -> dict[int, float]:
    """[UNVERIFIED] Inner 정적 다중하중 SIMP 위상최적화 실행 후 요소 밀도 반환.

    반환 밀도는 Properties의 질량밀도(DENSITY)를 rho0로 나눠 얻는 근사 역변환입니다.
    SIMP 질량 보간(cutoff 이하 구간)은 가역이 아니므로, 설계변수를 직접 반환하는 경로로
    바꾸는 것이 바람직합니다.
    """
    import KratosMultiphysics as KM  # type: ignore
    from KratosMultiphysics.OptimizationApplication.optimization_analysis import (  # type: ignore
        OptimizationAnalysis,
    )

    model = KM.Model()
    parameters = KM.Parameters(json.dumps(opt_config, indent=4))
    analysis = OptimizationAnalysis(model, parameters)
    analysis.Run()

    model_part = model.GetModelPart(cfg.model_part_name)
    updated_densities: dict[int, float] = {}
    for elem in model_part.Elements:
        rho_eff = elem.Properties.GetValue(KM.DENSITY)
        updated_densities[elem.Id] = float(np.clip(rho_eff / cfg.rho0, cfg.rho_min, 1.0))
    return updated_densities


# ---------------------------------------------------------------------------
# 5. ESLM 외부 루프 실행기
# ---------------------------------------------------------------------------
def example_impulse_force(t: float, n_dofs: int) -> np.ndarray:
    """예시 가진 하중: 0~0.02초 구간 반정현파 충격 하중을 마지막 자유도에 인가."""
    f = np.zeros(n_dofs, dtype=float)
    t_pulse = 0.02
    if 0.0 <= t <= t_pulse:
        f[-1] = -1000.0 * np.sin(np.pi * t / t_pulse)
    return f


def run_eslm_outer_loop(
    cfg: ESLMConfig,
    force_func: Callable[[float, int], np.ndarray] = example_impulse_force,
) -> dict[int, float]:
    """ESLM 외부 루프: 모달 천이해석 -> ESL 추출 -> 다중하중 위상최적화 반복."""
    elem_densities: dict[int, float] = {}

    for outer_iter in range(1, cfg.max_outer_iter + 1):
        print(f"\n================ [ESLM Outer Cycle {outer_iter}/{cfg.max_outer_iter}] ================")

        # 1) 모달 해석 (Kratos). model을 살려 둬야 model_part가 유효합니다.
        model, model_part, omegas, phi, node_ids = run_modal_analysis(elem_densities, cfg)
        print(f"  - 추출 모드 수: {len(omegas)}, 1차 고유진동수: {omegas[0] / (2 * np.pi):.2f} Hz")

        # 2) 모달 중첩 천이진동해석 및 피크 시점 선정
        times, peak_idx, peak_disp = solve_modal_transient_scipy(omegas, phi, force_func, cfg)
        print(f"  - 선정된 피크 시점 ({len(peak_idx)}개): {np.round(times[peak_idx], 4)} s")

        # 3) 요소별 K_e * z_e(t_k) 등가정하중 추출
        esl_list = extract_esl_vectors(model_part, node_ids, peak_disp, cfg)

        # 4) 하중케이스별 정적 설정 생성 및 다중하중 SIMP 실행 (UNVERIFIED 경로)
        static_files = write_esl_static_project_files(esl_list, outer_iter, cfg)
        opt_config = build_multi_loadcase_opt_config(static_files, cfg)
        new_densities = run_inner_static_topopt(opt_config, cfg)

        # 5) Outer Loop 수렴 판정
        if elem_densities:
            diffs = [abs(new_densities[eid] - elem_densities.get(eid, 1.0)) for eid in new_densities]
            max_change = max(diffs) if diffs else 0.0
            print(f"  - 최대 밀도 변화량: {max_change:.5f}")
            if max_change < cfg.density_change_tol:
                print(f"  => Outer Loop 수렴 완료 (tolerance={cfg.density_change_tol})")
                return new_densities

        elem_densities = new_densities
        del model  # 사이클 끝: 다음 사이클에서 새 Model 사용

    print("\n최대 Outer Loop 반복 횟수에 도달했습니다.")
    return elem_densities


if __name__ == "__main__":
    run_eslm_outer_loop(ESLMConfig())
