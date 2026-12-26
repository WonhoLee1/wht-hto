# WHT-HTO (`v3.0.0`)

다물체 동역학(MBD: MuJoCo 등) 기반 로봇 프레임의 **초고속 3D 정적·동적 위상최적화(Static & Dynamic Topology Optimization)** 프레임워크 및 경량 3D CAE 웹 워크벤치입니다.
통일된 솔버 인터페이스(`auto`, `fem_3d`, `hidenn_td`, `hidenn_pcg` + 구 별칭 `c_hidenn_td`/`hybrid_pgd_pcg`), **`+ITD` 강제 BC (`use_itd_bc=True`, 누설 `0.0`)**, **`Track D` (`predict_and_correct_pcg`) · `Track E` (`fit_greedy_rb`)**, **외부 CAD/STL/OBJ 업로드 → 서브-셀 자동 복셀화 (`DesignProblem.from_surface_mesh`, Studio `POST /api/cad/upload`)**, **Stage 0 6대 안전 라우터 (`R01~R06`)**, **3축 C-HiDeNN 합성곱 패치 민감도(`use_chidenn=True`, 에너지 항등식 `< 1e-12`)**, **실시간 Kratos Multiphysics `10.4.4` 단독 최적화(`run_kratos_only_case`) 및 과도 감사(`run_full_transient_audit`)**, **Free-Free Inertia Relief**, **확장 제조 공정 제약(`3-pln-xyz`/`cyclic`/`split_draw`/`radial_draw`/`MAXDIM`)**, **비정형 Tet4/Hex8 메시 로더 & SDF/표면 복셀화**, **이중 원통 허브 로봇 링크 빌더(`DesignProblem.from_robot_hub_link`)**, **전역 `pasteljet` 컬러맵 & 3D 실제 물리 축 길이비(`set_box_aspect`)**, 그리고 **33종 예제(`QS` + `H01~H16` + `S01~S09` + `D01~D07`) 오프라인 HTML 해설 포털(총 34개 HTML)**을 통합합니다.

> **내부 단위계 고정**: 모든 내부 솔버는 **`mm - N - s - MPa - tonne`** 단위를 사용합니다. 사용자 입력 밀도(`density_kg_m3`)는 자동 환산(`×1e-12 tonne/mm³`)되며, MuJoCo SI CSV는 `input_units="mujoco_si"` 경계 변환을 지원합니다.

---

## 1. Windows 네이티브 빠른 시작 (`uv` 기준)

> **Python 버전 권장**: **Python 3.12** 권장(`.python-version`에 `3.12` 고정, `>=3.11,<3.14` 지원). `KratosMultiphysics 10.4.4` 공식 Windows 휠(`win_amd64`)이 `3.11~3.13`을 지원하며 `3.14` 휠은 제공되지 않습니다.

```powershell
# 1. 가상환경 생성 및 기본 패키지 + 웹 앱 + 개발 도구 설치
uv venv --python 3.12
uv sync --extra app --extra dev

# (선택) Kratos Multiphysics 10.4.4 교차검증 백엔드 포함 설치
uv sync --extra app --extra kratos --extra dev

# 2. 환경 진단 확인 (Python, CPU/GPU 백엔드, Kratos 가용성, 프리셋 8종 + 외부 CAD 업로드)
uv run wht-hto-info

# 3. CPU 전용 빠른 단위 테스트 실행 (GPU/Kratos 없는 PC에서도 100% 통과)
uv run pytest -m "not kratos and not cuda"

# (선택) Kratos 10.4.4 통합 포함 전체 검증 (현재 233 passed, 3 CUDA deselected / 36개 모듈 · 60 HTML 포털 · 14 프리셋 M01~M14 · +PC/+RB/+ITD · 13-Track · Matrix-Free 3D GMG + Warp 커널 · Studio Track 비교기)
uv run pytest -m "not cuda"

# 4. 고수준 Python 라이브러리 API 퀵스타트 실행
uv run python examples/quickstart_high_level_api.py

# 5. 전 34종 예제 오프라인 HTML 해설 포털 재생성 (outputs/index.html, 총 35개 HTML)
uv run python examples/benchmark_guides.py

# 6. WHT-HTO Studio v4.0 All-in-One 3D CAE 웹 워크벤치 실행 (브라우저에서 http://127.0.0.1:8000 열기)
#    (📊 검증 포털 /portal · direct_adjoint 선택기 · 라이브 Track D/E 파라메트릭 추론 · HyperMesh 마우스 · Light/Dark · Outer×Inner ESL · 6축 CSV · 프레임 슬라이더)
uv run wht-hto-app --reload
```

---

## 2. 고수준 Python 라이브러리 API (`wht_hto`)

내부 모듈을 탐색하지 않고 최상위 `wht_hto` 임포트만으로 **모델 정의 → 멀티로드케이스(정하중·SPCD·동적 MBD/ESL) → 제조 제약 → 최적화 → 정/동하중 비교 → Pareto 스윕 → VTK/Kratos/PNG 내보내기**를 수행할 수 있습니다.

```python
from wht_hto import (
    DesignProblem,
    ForceLoadCase,
    EnforcedMotionLoadCase,
    DynamicMBDLoadCase,
    MaterialConfig,
)

# (A) 사용자 박스 모델 또는 대표 프리셋(M01~M14, M08=허브 로봇 링크, M09~M14=S10~S15 고해상도 3-Way TO)으로 시작
dyn_case = DynamicMBDLoadCase.from_csv(
    "data/profiles/shank_running_70kg.csv",
    name="LC3_Running",
    max_esl_cases=3,
)

problem = (
    DesignProblem.from_box(
        nx=12, ny=4, nz=4, Lx=240.0, Ly=80.0, Lz=80.0,
        material=MaterialConfig(E_mpa=70_000.0, nu=0.33, density_kg_m3=2700.0),
    )
    .add_void_box(x_range=(80.0, 140.0), y_range=(20.0, 60.0), z_range=(20.0, 60.0))
    .set_manufacturing(symmetry="1-pln-y", process_constraint="extrusion_y", mindim_voxels=1)
    .add_loadcase(ForceLoadCase(name="LC1_Bend", force_N=(0.0, 0.0, -1200.0), moment_Nmm=(0.0, 45_000.0, 0.0)))
    .add_loadcase(EnforcedMotionLoadCase(name="LC2_SPCD", disp_mm=(0.0, 0.0, -0.5), weight=0.4))
    .add_loadcase(dyn_case)
)

# (B) 멀티로드케이스 최적화 (solver_mode: auto | fem_3d | hidenn_td | hidenn_pcg)
res = problem.solve(vol_frac=0.35, n_iter=10, aggregation="ks_minmax", solver_mode="hidenn_pcg", use_chidenn=False)
print(res.summary(), res.metadata["effective_solver"])

# (C) 정하중 vs 동하중 비교 & Pareto 체적비 스윕
shank = DesignProblem.from_preset("M05").add_loadcase(dyn_case)
cmp = shank.compare_static_vs_dynamic(dyn_case, vol_frac=0.35, n_iter=8)
pareto = shank.pareto_sweep(vol_fracs=[0.25, 0.35, 0.45], n_iter=6)

# (D) ParaView VTK, Kratos 10.4.4 케이스, JSON 리포트, 3D 솔리드 PNG 내보내기
res.export_vtk("out/design.vtk")
res.export_kratos_case("out/kratos_case")
res.export_report_json("out/report.json")
res.plot_3d(save_path="out/design_3d.png")

# (E) v3.0.0 확장 API (Kratos 단독 최적화 · 과도 감사 · Inertia Relief · 확장 제조 제약 · 비정형 메시/SDF)
from wht_hto import (
    run_kratos_only_case,
    run_full_transient_audit,
    solve_inertia_relief_static,
    apply_split_draw_3d,
    apply_radial_draw_3d,
    compute_maxdim_penalty_with_grad,
    load_unstructured_mesh,
    voxelize_sdf_fn,
    voxelize_surface_triangles,
    ParametricTOSurrogate,
)
# 구 별칭 c_hidenn_td -> hidenn_td, hybrid_pgd_pcg -> hidenn_pcg 자동 매핑 지원
```

---

## 3. 내장 70 kgf 휴머노이드 하체 MBD 프로파일 (`data/profiles/`)

문헌 기반(70 kgf = 1 BW 686.7 N, `1000 Hz`, `mm-N-s`) 5종 동적 프로파일이 기본 탑재되어 있습니다:
- `data/profiles/shank_walking_70kg.csv` — 종아리 보행 (`|Fx|=881 N`, `|My|=105.0 N·m`, `3.0g`)
- `data/profiles/shank_running_70kg.csv` — 종아리 주행 (`|Fx|=1,682 N`, `|My|=191.8 N·m`, `8.5g`)
- `data/profiles/thigh_running_70kg.csv` — 허벅지 주행 (`|Fx|=1,614 N`, `|My|=176.4 N·m`, `4.5g`)
- `data/profiles/ankle_multigait_70kg.csv` — 발목 복합 보행 (`|Fx|=1,717 N`, `|My|=191.8 N·m`, `9.5g`)
- `data/profiles/leg_jump_landing_70kg.csv` — 다리 점프 착지 충격 (`|Fx|=2,294 N`, `|My|=223.7 N·m`, `11.0g`)

```powershell
# Stage 1 정적 1D-TD/PGD vs 3D FEM · Kratos 10.4.4 1:1 비교 (S01, S06~S08)
$env:MPLBACKEND="Agg"
uv run python examples/stage1_static/s01_3d_cantilever_scaling.py
uv run python examples/stage1_static/s06_3d_true_mbb_roller.py
uv run python examples/stage1_static/s07_3d_arch_bridge.py
uv run python examples/stage1_static/s08_3d_torsion_and_michell.py

# Stage 2 70 kgf 5종 프로파일 전체 RBE 평형·관성력·ESL 추출 및 Kratos Bossak 검증
uv run python examples/stage2_dynamic/d03_robot_frame_mbd_proof.py
```

---

## 4. 2-Stage 검증 벤치마크 & 오프라인 HTML 포털 (`v3.5.0`)

`outputs/index.html`에서 **`QS` + Stage 1(`S01~S09`) + Stage 2(`D01~D07`)** 전 **17종 예제**의 3D 솔리드 대시보드 PNG(`pasteljet`, 3D 실제 축 길이비)와 한국어 해설 HTML(총 **18개 HTML**)을 오프라인으로 열람할 수 있습니다.

- **Stage 1 정적 벤치마크 (`examples/stage1_static/`)**:
  - `S01` 3D 외팔보 (`16×8×8` · `48×12×12` · `24×8×8` TO), `S02` MBB(`28×8×10` OC/CCSAQ/MMA `45.0~45.8, 3/3 OK`), `S03` L-브래킷(`20×8×20` 응력 제약·`SPCD eq=2.61e-13`), `S04` 다중 하중 RBE(`24×8×8`), `S05` 제조 공정 제약 통합(`24×8×8`, 위반 `0건`, `5/5 26-conn OK`), **`S09` 이중 원통 허브 로봇 링크(`40×8×12`, `hidenn_pcg IoU=100.0%`, `Kratos Polish C 355.7→303.6`, 수밀 STL `3,600 tris / ΔV 0.56%`)**
  - **6종 솔버 비교 (`fem_3d`, `hidenn_td` OFF/ON, `hidenn_pcg` `C=OFF/ON`, `kratos_only`) vs Kratos `10.4.4`**:
    - `S06` True Half-MBB (`30×6×10`, `pasteljet` 갱신), `S07` 3D 아치교 (`30×6×10`, 케이스별 분리 MPa 컬러바, `v3.0.0` PNG), `S08` 순수 비틀림(`20×8×8`) & Michell(`24×6×12`, 독립 MPa 컬러바, `v3.0.0` PNG)
- **Stage 2 동적 벤치마크 (`examples/stage2_dynamic/`)**:
  - `D01` 고유진동수 제약(`24×8×8`, `f1 320.9→394.3 Hz, +22.85%`) & FRF, `D02` 20 ms 반사인 충격파 Outer ESL(`24×8×8`, `f1 Gap 0.09%`), **`D03` 이중 원통 허브(`32×8×12`) 70 kgf 5종 MBD+관성력 실증(`10/10 Conn=OK`, `f1 Gap 0.04~0.68%`)**, **`D04` 이중 원통 허브(`32×8×12`) 다중 동작 통합 & OOD Warm-Start(`Warm NLopt 2.88×`, `Warm PCG 1.71×`, `4/4 OK`)**, **`D05` 이중 원통 허브(`32×8×12`) Beyond-ESL `Modal Transient Adjoint` 공정 Ablation(`nlopt_ccsaq`, `4/4 OK`)**, **`D06` Phase 5C Space-Time PGD / 4-Slab 충격 · 10,001 스텝 `64.2×` 압축 · Craig-Bampton CMS(`14.79×`) · 1D-TD 고유모드(`0.126%`)**, **`D07` 이중 원통 허브(`36×8×12`) 70 kgf 점프 착지 3-Way + Kratos Bossak + 수밀 STL**.

---

## 5. 핵심 문서
- `docs/MASTER_PLAN_PRD_TDD.md` — 통합 마스터플랜 · PRD · TDD · 문헌 자기검증 · 변경이력 대장 (`v3.7.6`)
- `docs/BEYOND_ESL_THEORY_AND_DEV_PLAN.md` — Beyond-ESL 차세대 동적 수반 최적화 이론적 배경 및 Phase 5A~5C 코드 개발 상세 계획
- `dev_log/plan_kratos_dynamic_option_20261223.md` — Kratos-native 동적 옵션(`solver_mode="kratos_only"`, `dynamic_method="kratos_implicit"`) Phase K 상세 계획
- `docs/ADR/` — 핵심 아키텍처 결정 기록 (`ADR-001` 이중 백엔드/FP64/단위계, `ADR-002` 하이브리드/솔버 표준명, `ADR-003` 2-Stage Beyond-ESL)
- `docs/master_plan_infographic.png` — WHT-HTO 4-Layer 전체 아키텍처 인포그래픽
- `outputs/index.html` — 전 17종 벤치마크 오프라인 HTML 해설 포털 (총 18개 HTML)
- `AGENTS.md` — 로컬 AI 코딩 에이전트(Antigravity) 전용 개발 규칙 (CPU 테스트 / GPU 이중 백엔드 유지 원칙 포함)
- `docs/LITERATURE_AUDIT.md` — 이론별 참고 문헌 및 핵심 수식 정리
- `dev_log/` — 일자별 대화·구현·검증 이력 백업 로그
