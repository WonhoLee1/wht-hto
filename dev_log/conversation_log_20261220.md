# WHT-HTO 개발 대화 로그 (2026-12-20)

- **작업 저장소**: `D:\PythonCodeStudy\wht-hto`
- **프로젝트 버전**: `WHT-HTO v2.0.0`
- **로그 정책**: 매 대화 턴마다 동일 일자 파일(`dev_log/conversation_log_YYYYMMDD.md`)에 순차적으로 누적 기록(append)한다.

---

## Turn 1 (`2026-12-20 17:48 KST`)

### 사용자 요청
- `AGENTS.md`, `README.md`, `docs/MASTER_PLAN_PRD_TDD.md`를 먼저 읽고 프로젝트 규칙과 아키텍처를 숙지.
- **[1단계: Windows 환경 구축 및 기준선 검증 (코드 수정 전 필수)]**
  1. `.python-version`(Python 3.12) 기준 `uv sync --extra app --extra dev` (가능하면 `--extra kratos` 포함).
  2. `wht-hto-info`, `pytest -m "not kratos and not cuda"`(41개 통과), CUDA/Kratos 설치 시 `pytest` 전체, `examples/quickstart_high_level_api.py`, `examples/stage1_static/s01_3d_cantilever_scaling.py`, `examples/stage2_dynamic/d03_robot_frame_mbd_proof.py` 검증 및 표 보고.
- **[필수 준수 제약]**: `mm - N - s - MPa - tonne` 고정(밀도 `density_kg_m3` × `1e-12`, MuJoCo SI CSV 경계 변환), FP64 정밀도 유지 및 CPU 폴백·CUDA 코드 모두 유지, 최상위 `wht_hto` 패키지 API 노출, 정규화 모듈 개별 on/off 토글 유지, 민감도/물리 수정 시 `check_gradients()`(`< 1e-5`) 및 기존 41개 단위 테스트 통과 필수.
- **[2단계: 승인 후 순차 착수할 핵심 고도화 목표]**
  1. Kratos Multiphysics 10.4.4 실연동(모달·Implicit Dynamic 교차검증) 및 `d03_robot_frame_mbd_proof.py` 70 kgf 5종 프로파일 정적 vs 동적 정량 리포트 완성.
  2. `DesignProblem.solve()`에 Outer ESL 재추출 루프 및 설계 의존 d'Alembert 관성력 민감도 항($+2\mathbf{u}^T \frac{\partial \mathbf{f}_{\mathrm{inert}}}{\partial \rho_e}$) 통합.
  3. `NLopt (LD_CCSAQ / LD_MMA)` 다중 제약 백엔드 직결(체적비 + Pedersen 2000 수정 질량 보간 기반 $f_1$ 하한 + P-norm 폰미제스 응력 상한 동시 제약).
  4. `CHiDeNNTDSolver3D` 및 `MorphedGrid1D` 위에서 3D 전역 행렬 조립 없는 Matrix-Free PGD/ALS 변위 솔버 및 적응형 CP 랭크 구현.

### 수행 내용 및 결과 요약

#### 1) 환경 구축 (`uv sync --python 3.12 --extra app --extra dev --extra kratos`)
- **결과**: 성공 (`28s`, 78개 패키지 해석, `wht-hto==2.0.0` 포함 55개 설치; 서로 다른 파일시스템 간 하드링크 경고 후 copy 폴백 정상 완료).

| 항목 | 진단 결과 | 비고 |
| :--- | :--- | :--- |
| **OS / `uv`** | Windows (`win32`) / `uv 0.11.14` | PowerShell 7 + UTF-8 인코딩 적용 |
| **Python (`.venv`)** | `cpython-3.12.13` | `.python-version` (`3.12`) 일치 |
| **WHT-HTO / 프리셋** | `v2.0.0` / 7종 (`M01..M07`) | editable 로컬 설치 완료 |
| **NVIDIA GPU / CUDA** | **미감지** (`nvidia-smi` 없음) | `warp_cuda_available: False`, CPU 폴백 정상 동작 |
| **Warp (`warp-lang`)** | `1.20.1` (`warp=True`) | `warp_devices: ['cpu']`, `Intel64 Family 6 Model 167`, `fp64` |
| **JAX (`jax` / `jaxlib`)** | `0.12.1` (`jax=True`) | `jax_default_backend: cpu`, `CpuDevice(id=0)` |
| **Kratos Multiphysics** | **`10.4.4` 사용 가능** (`--extra kratos` 설치 완료) | `StructuralMechanics`, `Optimization`, `LinearSolvers`, `Mapping` 4종 포함 (Windows/MSVC-1929/OpenMP) |
| **최적화 / 웹 / 개발 도구** | `nlopt 2.11.0`, `fastapi 0.168.3`, `uvicorn 0.58.0`, `pytest 9.2.0`, `mypy 2.5.0`, `ruff 0.17.8` | `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `matplotlib 3.11.2`, `meshio 5.3.5` |

#### 2) 기준선 테스트 및 예제 실행 결과

| 명령어 | 결과 | 소요 시간 | 핵심 정량 지표 |
| :--- | :---: | :---: | :--- |
| `uv run wht-hto-info` | **PASS** | 39s | `warp (device=cpu, precision=fp64, warp=True, jax=True)`, `Kratos 10.4.4: Available`, `7 models (M01..M07)` |
| `uv run pytest -m "not kratos and not cuda"` | **PASS** | 10.64s (전체 15s) | **41 passed** / 0 failed / 0 skipped |
| `uv run pytest` (Kratos 포함 전체) | **PASS** | 7.70s (전체 11s) | **41 passed** / 0 failed / 0 skipped |
| `uv run python examples/quickstart_high_level_api.py` | **PASS** | 7.28s | `Kratos=True`, `C=2368.41 N·mm`, `max|u|=2.2003 mm`, `f1=189.6 Hz`, `DAF=1.007`, `RBE_err=3e-11`, `removed_islands=16`, `grayness=15.81%`; M05 비교(`static_f1=74.7 Hz`, `dynamic_f1=79.4 Hz`, `DAF=1.007`); VTK/JSON/PNG/Kratos(`.mdpa`, eigen, implicit_dynamic) export 성공 |
| `uv run python examples/stage1_static/s01_3d_cantilever_scaling.py` | **PASS** | 3.96s | `1D-TD Energy=1.7617704958e+09` (1.2 ms) vs `3D H8 Energy=1.7617704958e+09` (2.6 ms), **상대오차 `5.413e-16`** (`< 1e-12` 통과) |
| `uv run python examples/stage2_dynamic/d03_robot_frame_mbd_proof.py` | **PASS** | 3.76s | 70 kgf 5종 프로파일 전건 통과 (`RBE_err <= 3.0e-11`) |

#### 3) `d03_robot_frame_mbd_proof.py` 프로파일별 기준선 결과

| 프로파일 | 최대 `\|Fx\|` | 최대 `\|My\|` | 최대 `\|ax\|` | `\|\|f_inert\|\|` | `RBE_err` | 추출 ESL 시점 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `shank_walking_70kg.csv` | 881 N | 105.0 N·m | 3.0 g | 5.5 N | `1.5e-11` | `[168.0, 496.0, 525.0]` |
| `shank_running_70kg.csv` | 1,682 N | 191.8 N·m | 8.5 g | 13.3 N | `3.6e-12` | `[65.0, 96.0, 114.0, 130.0]` |
| `thigh_running_70kg.csv` | 1,614 N | 176.4 N·m | 4.5 g | 7.5 N | `2.9e-11` | `[71.0, 114.0]` |
| `ankle_multigait_70kg.csv` | 1,717 N | 191.8 N·m | 9.5 g | 14.6 N | `3.0e-11` | `[670.0, 700.0, 720.0, 740.0]` |
| `leg_jump_landing_70kg.csv` | 2,294 N | 223.7 N·m | 11.0 g | 16.3 N | `2.9e-11` | `[55.0]` |

#### 4) 관찰 사항
- `tests/test_kratos_10_4_4_adapter.py`의 `test_kratos_live_import_when_installed`에 `@pytest.mark.kratos` 마커가 없어 두 `pytest` 실행 모두에 포함되어 통과(`KM.Model() is not None`)했으며, 현재 `@pytest.mark.kratos` / `@pytest.mark.cuda` 마커 테스트는 0개라 전체 수집 수가 동일하게 41개임.
- `quickstart_high_level_api.py`의 `M05` 짧은 Pareto 스윕(4-iter)에서 `vol=0.30 → mass=1425.9 g, C=2.477e+03` 대비 `vol=0.40 → mass=629.4 g, C=6.231e+03`으로 역전됨(`removed_islands` 후처리 및 미수렴 영향 추정).
- `quickstart_high_level_api.py`에서 `actual_vol_frac=0.1877` (`vol_frac=0.38` 요청), `n_components=2, removed_islands=16` 관찰됨.
- 코드 수정은 전혀 수행하지 않고 2단계 착수 승인을 요청함.

---

## Turn 2 (`2026-12-20 17:53 KST`)

### 사용자 요청
- "매 대화 내용 dev_log 폴더에 md 파일 저장해라."

### 수행 내용 및 응답
- `dev_log/conversation_log_20261220.md`를 신규 생성(UTF-8 without BOM)하고 Turn 1 및 Turn 2 내용을 기록함.
- 이후 진행되는 모든 대화 턴(요청·수행 내용·검증 수치·결정 사항)을 동일 일자 파일에 순차적으로 append하도록 확정함.
- 2단계 핵심 고도화(1번 Kratos 10.4.4 실연동 및 D03 5종 정량 리포트부터 순차 진행) 착수 여부를 다시 확인 요청함.

---

## Turn 3 (`2026-12-20 17:58 KST`)

### 사용자 요청
- "네" (2단계 우선순위 1번: Kratos Multiphysics 10.4.4 실연동 및 `d03_robot_frame_mbd_proof.py` 70 kgf 5종 프로파일 정적 vs 동적 정량 리포트 착수 승인)

### 주요 구현 변경 파일
- `src/wht_hto/kratos_adapter/mdpa_bridge.py`: `export_structured_hex_to_mdpa()` 확장(`fixed_nodes`, `load_nodes`, `include_point_load_conditions=True` 시 `PointLoadCondition3D1N` 추가), `write_kratos_materials_json()`, `compute_simp_element_materials()`(SIMP + Pedersen 2000 수정 질량 보간, `simp`/`binary`), `assign_simp_element_properties()`.
- `src/wht_hto/kratos_adapter/modal_dynamic.py`: `spectra_sym_g_eigs_shift` 및 `SMA.EIGENVALUE_VECTOR` 수정, `compute_rayleigh_damping()`, `KratosModalResult`, `run_kratos_eigenvalue_verification()`.
- `src/wht_hto/kratos_adapter/implicit_dynamic.py`: `build_kratos_implicit_dynamic_params()` 보강(`sparse_lu`, Rayleigh 감쇠, `analysis_type="linear"` 비권장 `line_search` 제거), `KratosStaticResult`, `run_kratos_static_verification()`, `KratosTransientResult`, `run_kratos_implicit_dynamic_verification()`(Bossak/Newmark-beta, 6-DoF RBE + D'Alembert 관성력, 요소별 Gauss 평균 von Mises 응력 MPa, Kratos DAF).
- `src/wht_hto/kratos_adapter/__init__.py`: 신규 Kratos 클래스/함수 전체 export.
- `src/wht_hto/verification/static_vs_dynamic.py`: `StaticVsDynamicProof` 확장 및 `run_static_vs_dynamic_kratos_proof()`.
- `src/wht_hto/api.py`, `src/wht_hto/__init__.py`: `KratosVerificationReport`, `OptimizationResult.verify_with_kratos()`, `export_kratos_case()` 내 `StructuralMaterials.json` 포함, 최상위 `wht_hto` 패키지 노출.
- `examples/stage2_dynamic/d03_robot_frame_mbd_proof.py`: 70 kgf 5종 전체 Kratos 10.4.4 교차검증, `outputs/stage2/<profile>/` 별 `d03_report.json` · `static_vs_dynamic_stress_3d.png`(노출면 솔리드 육면체, 단일 컬러바) · `kratos_dynamic/` export 및 통합 요약 `d03_all_profiles_summary.json` / `d03_all_profiles_report.md` 생성.
- `tests/test_kratos_10_4_4_adapter.py`: `@pytest.mark.kratos` 실연동 테스트 5건 추가.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.1절 `F-09`, `F-11`, `F-12` 상태 갱신 및 8.2절 `v2.1.0` 변경 이력 추가.

### 검증 결과
- `uv run pytest -m "not kratos and not cuda"`: **41 passed, 5 deselected** (7.65s)
- `uv run pytest -m kratos`: **5 passed, 41 deselected** (6.14s) — Kratos lumped 고유치 정합(`< 1e-10`), consistent 고유치 양수, 정적 변위 정합(`< 1e-10`), Bossak Implicit Dynamic + von Mises 응력, `OptimizationResult.verify_with_kratos()` 전건 통과
- `DesignProblem.check_gradients()`: **True, `max_rel_err = 1.330565191181178e-06`** (`< 1e-5`)
- `uv run python examples/stage2_dynamic/d03_robot_frame_mbd_proof.py`: 종료 코드 0 (`1m 51s`, `mesh=12x4x4`, `vol_frac=0.38`, `n_iter=10`, `kratos_max_steps=50`, `symmetry=1-pln-y`, Kratos `10.4.4` 실연동)

### D03 70 kgf 5종 프로파일 Kratos 10.4.4 정량 비교표

| Profile | Static `f1` (Hz) | DynESL `f1` (Hz) | Static Peak `\|u\|` (mm) | DynESL Peak `\|u\|` (mm) | Static `vm P99` (MPa) | DynESL `vm P99` (MPa) | DAF (St/Dy) | Mass (g, St/Dy) | Conn (St/Dy) | `f1` Gap (%, St/Dy) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `shank_walking_70kg.csv` | 80.5 | 72.1 | 0.8819 | 1.0738 | 4.85 | 4.96 | 1.069 / 1.073 | 2317.2 / 2240.2 | OK / OK | 0.26 / 0.25 |
| `shank_running_70kg.csv` | 68.6 | 75.6 | 3.9488 | 3.7321 | 11.62 | 11.74 | 0.996 / 0.997 | 2049.4 / 2024.1 | OK / OK | 0.26 / 0.28 |
| `thigh_running_70kg.csv` | 141.0 | 152.6 | 20.3294 | 21.3255 | 5.95 | 6.10 | 1.239 / 1.226 | 844.9 / 832.8 | **WARN / WARN** | **62.00 / 64.57** |
| `ankle_multigait_70kg.csv` | 99.8 | 104.1 | 1.7353 | 1.7710 | 9.18 | 9.18 | 0.998 / 0.998 | 2365.1 / 2330.4 | OK / OK | 0.29 / 0.30 |
| `leg_jump_landing_70kg.csv` | 185.4 | 190.3 | 11.1861 | 8.7098 | 19.35 | 19.62 | 1.006 / 1.012 | 1285.5 / 1431.7 | **WARN / WARN** | **60.57 / 55.64** |

### 핵심 물리 발견 및 다음 단계
- 연결 정상 3종(`shank_walking`, `shank_running`, `ankle_multigait`)에서 Kratos consistent `f1` vs 내부 Rayleigh-Ritz lumped `f1` 오차가 **0.25%~0.30%**로 고정합 달성.
- `thigh_running_70kg.csv` 및 `leg_jump_landing_70kg.csv`에서 `Conn=WARN`과 `f1` 괴리 **55.6%~64.6%** 포착(`static_vs_dynamic_stress_3d.png` 육안 확인: 우측 하중단 연결부가 `connectivity_threshold=0.45` 제거 후 공극화되어 변위 급증 및 질량 급감).
- 이는 2단계 우선순위 2번(Outer ESL + 설계 의존 관성력 민감도) 및 3번(`NLopt LD_CCSAQ/LD_MMA` 체적비 + `f1` 하한 + P-norm 응력 제약 직결)으로 해결할 핵심 근거임.

---

## Turn 4 & Turn 5 (`2026-12-20 18:09 ~ 18:16 KST`)

### 사용자 요청
- Turn 4: "네, 착수합니다." (2단계 우선순위 2번: `DesignProblem.solve()` Outer ESL 재추출 루프 및 설계 의존 d'Alembert 관성력 민감도 항 $+2\mathbf{u}^T \frac{\partial \mathbf{f}_{\mathrm{inert}}}{\partial \rho_e}$ 통합)
- Turn 5: "마스터 플랜 누적 기록"

### 주요 구현 변경 파일
- `src/wht_hto/mbd/inertia_loads.py`, `src/wht_hto/mbd/__init__.py`: `_skew()`, `compute_dalembert_sensitivity_u_dot_df()`(고정/이동 COM 어드조인트 항 포함), `project_dalembert_modal_forces()`(모드×시계열 벡터화 정확 투영) 구현.
- `src/wht_hto/dynamics/esl_extractor.py`, `src/wht_hto/dynamics/__init__.py`: `ModalESLExtraction`, `compute_structural_eigenmodes()`(Pedersen 2000 질량 + shift-invert `eigsh`), `extract_design_dependent_esl()`(6-DoF RBE + 모달 관성력 + 모드가속 잔차보정) 구현.
- `src/wht_hto/optimization/esl_to_pipeline.py`: `OuterESLCycleRecord` 추가.
- `src/wht_hto/api.py`, `src/wht_hto/__init__.py`: `DesignProblem.solve()` Outer ESL 루프(`outer_esl_iters`, `esl_n_modes`, `esl_damping`, `esl_tol`, `include_inertia_sensitivity`), `check_gradients(include_inertia_sensitivity=...)`, `summary()` 내 `outer_esl_cycles` / `esl_rel_change` 추가, 최상위 API export.
- `tests/test_outer_esl_and_inertia_sens.py`: 신규 검증 테스트 4건 추가.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.1절 `F-04`·`F-06` 갱신 및 8.2절 `v2.2.0` 누적 기록 추가(기존 `v0.1~v2.1.0` 이력 전량 보존).

### 검증 결과
- `uv run pytest -m "not kratos and not cuda"`: **45 passed, 5 deselected** (6.98s)
- `uv run pytest -m kratos`: **5 passed, 45 deselected** (7.40s)
- `uv run pytest` (전체): **50 passed** (7.57s)
- `uv run ruff check` (신규/수정 6개 파일): **All checks passed!**
- `modal_proj_rel_err`: **`2.175e-16`**
- `static_check_gradients`: `passed=True`, **`max_rel_err=1.331e-06`**
- `dyn_inertia_check_gradients ON`: `passed=True`, **`max_rel_err=2.382e-06`** (`< 1e-5`)
- `dyn_inertia_check_gradients OFF`: `passed=False`, **`max_rel_err=1.886e+00`** (누락 시 오차 ~79만 배)
- Outer ESL 3사이클 (`8x3x3`, `shank_running_70kg.csv`):
  - Cycle 0: `f1=391.593 Hz`, `daf=1.0003`, `esl_times_ms=[65.0, 96.0, 124.0]`
  - Cycle 1: `f1=165.403 Hz`, `daf=1.0004`, `esl_times_ms=[65.0, 123.0]`, `rho_rel_change=0.36691`
  - Cycle 2: `f1=56.515 Hz`, `daf=1.0028`, `esl_times_ms=[65.0, 96.0, 124.0]`, `rho_rel_change=0.32983`
- `quickstart_high_level_api.py`: EXIT=0 (`outer_esl_cycles=2`, `esl_rel_change=0.00768`, Kratos export 4종)
- `d03_robot_frame_mbd_proof.py --profile data/profiles/shank_running_70kg.csv --kratos-steps 30`: EXIT=0, `Static(f1=68.6 Hz, u=3.993 mm, vmP99=11.73 MPa, DAF=1.01)` vs `DynESL(f1=75.2 Hz, u=3.738 mm, vmP99=11.62 MPa, DAF=1.01)` → **`dP99=+0.9%, du=+6.4%, df1=+9.6%`** (`v2.1.0`의 `-1.0%` 대비 응력 저감 전환)
- 참고: 위 단일 프로파일 실행으로 `outputs/stage2/d03_all_profiles_report.md`가 1개 프로파일로 덮어써졌으므로, 우선순위 3번 완료 후 5종 전체 재실행 예정.

---

## Turn 6 (`2026-12-20 18:22 ~ 18:34 KST`)

### 사용자 요청
- "네" (2단계 우선순위 3번: `NLopt (LD_CCSAQ / LD_MMA)` 다중 제약 백엔드 직결 — 체적비 + Pedersen 2000 수정 질량 보간 기반 $f_1$ 하한 + P-norm 폰미제스 응력 상한 동시 제약)

### 주요 구현 변경 파일
- `src/wht_hto/geometry/mesh_model.py`: H8 중심 고체 응력 연산자 `unit_h8_centroid_stress_matrix()` 및 `S0_centroid` 캐시 추가.
- `src/wht_hto/optimization/responses.py`: `VON_MISES_MATRIX_3D`, `compute_element_von_mises_3d()`, Pedersen(2000) 고정 스케일 KS smooth-min 고유진동수 제약 `evaluate_eigenfreq_constraint()`, qp-완화 지역 P-norm von Mises 응력+어드조인트 관성력 민감도 제약 `evaluate_pnorm_stress_constraint()` 구현.
- `src/wht_hto/optimization/nlopt_optimizer.py`: `except ImportError` 정비, `(f, c)` 통합 후보 추적 및 `MAXEVAL_REACHED` / `RoundoffLimited` / `ForcedStop` 시 `best_feasible_x` 반환 보강.
- `src/wht_hto/optimization/__init__.py`, `src/wht_hto/__init__.py`: `NLoptMMAOptimizer`, `compute_element_von_mises_3d`, `evaluate_eigenfreq_constraint`, `evaluate_pnorm_stress_constraint` export.
- `src/wht_hto/api.py`: `DesignProblem.solve()` NLopt 분기(`optimizer="oc"|"nlopt_ccsaq"|"nlopt_mma"`, `min_freq_hz`, `max_stress_mpa`, 체적 가능 초기점 `x0` 자동 이분탐색, `hub_a_mask`/`hub_b_mask` 연결성 게이트 전달), `check_gradients(check_constraints=True, min_freq_hz=..., max_stress_mpa=...)` 통합.
- `src/wht_hto/verification/static_vs_dynamic.py`, `examples/stage2_dynamic/d03_robot_frame_mbd_proof.py`: `--optimizer`, `--min-freq-hz`, `--max-stress-mpa` 전달 지원.
- `tests/test_nlopt_multiconstraint.py`: 신규 검증 테스트 4건(`@pytest.mark.kratos` 1건 포함) 추가.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.1절 `F-07` → `Done`, 8.2절 `v2.3.0` 누적 추가.

### 검증 결과
- `uv run pytest -m "not kratos and not cuda"`: **48 passed, 6 deselected** (7.63s)
- `uv run pytest -m kratos`: **6 passed, 48 deselected** (5.72s)
- `uv run pytest` (전체): **54 passed** (9.02s)
- `uv run ruff check` (신규/수정 5개 파일): **All checks passed!**
- 4종 동시 중앙 유한차분(FD) 민감도 검증 (`DynamicMBDLoadCase`, 관성력 ON, Helmholtz + Heaviside ON):
  - Compliance: **`3.724e-07`**
  - Volume: **`1.591e-09`**
  - Pedersen `f1` KS smooth-min: **`2.319e-06`**
  - qp-relaxed P-norm von Mises stress (+ 관성 어드조인트): **`4.231e-07`**
- `d03_robot_frame_mbd_proof.py --optimizer nlopt_ccsaq --n-iter 16 --kratos-steps 40` (70 kgf 5종, `1m 05s`):

| Profile | Static `f1` (Hz) | DynESL `f1` (Hz) | Static Peak `\|u\|` (mm) | DynESL Peak `\|u\|` (mm) | Static `vm P99` (MPa) | DynESL `vm P99` (MPa) | Conn (St/Dy) | `f1` Gap (%, St/Dy) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `shank_walking_70kg.csv` | 135.1 | 96.2 | 2.0352 | 0.6439 | 1.31 | 4.41 | WARN / **OK** | 39.32 / **0.28** |
| `shank_running_70kg.csv` | 185.4 | 106.1 | 3.2321 | 1.7227 | 3.39 | 9.40 | WARN / **OK** | 37.67 / **0.31** |
| `thigh_running_70kg.csv` | 199.6 | 110.0 | 3.8353 | 2.2173 | 5.70 | 12.95 | WARN / **OK** | 39.13 / **0.33** |
| `ankle_multigait_70kg.csv` | 186.7 | 102.8 | 2.9989 | 1.6346 | 2.58 | 9.00 | WARN / **OK** | 40.13 / **0.30** |
| `leg_jump_landing_70kg.csv` | 189.6 | 110.8 | 5.0628 | 2.8611 | 5.48 | 16.77 | WARN / **OK** | 40.50 / **0.32** |

### 정직한 물리 진단 메모
- Dynamic ESL(`nlopt_ccsaq` + Outer ESL 2단계 연속화)은 **5종 프로파일 전원 `Conn=OK` 및 Kratos 10.4.4 `f1` 괴리율 `0.28%~0.33%`** 달성, 최대 변위 `42.2%~68.4%` 감소 확인.
- 반면 Static Peak는 단일 스테이지(`n_iter=16, beta=4.0`)에서 5종 모두 우측 하중단 연결부가 끊겨 `Conn=WARN`(`f1` 괴리 `37.7%~40.5%`, `x=0` 벽면만 잔류)으로 판정됨 → Static의 낮은 `vm P99`(1.31~5.70 MPa) 및 높은 `f1`(135~200 Hz)은 하중 경로 단절 아티팩트임.

---

## Turn 7 (`2026-12-20 18:57 ~ 19:06 KST`)

### 사용자 요청
- "네" (2단계 우선순위 4번: `CHiDeNNTDSolver3D` 및 `MorphedGrid1D` 위 3D 전역 행렬 조립 없는 Matrix-Free PGD/ALS 변위 솔버 및 적응형 CP 랭크 구현)

### 주요 구현 변경 파일
- `src/wht_hto/solvers/nonneg_cp_hals.py`: 잔차 기반 웜 증설 적응형 비음수 HALS CP `adaptive_nonneg_cp_hals_3d()` 추가(`nonneg_cp_hals_3d` 하위 호환 유지).
- `src/wht_hto/solvers/chidenn_td_solver.py`: `SeparatedOperator3D` 확장(`c11, lam, mu, effective_rank, rank_history`), `PGDSolution3D`, SVD 하중 분리기 `decompose_load_vector_3d()`, 벡터화 1D 블록 조립기, `solve_pgd_separated_3d()`(Galerkin 가중 모드 잔차 `Xs_w` + 증분 `3M×3M` Gram 투영), `CHiDeNNTDSolver3D.solve_pgd_displacement()` 구현.
- `src/wht_hto/solvers/node_morphing_td.py`: `morphed_operator_to_separated()`(`D = G^T`), `build_morphed_operator_from_field()`, `solve_morphed_pgd_displacement()` 브릿지 구현.
- `src/wht_hto/api.py`, `src/wht_hto/solvers/__init__.py`, `src/wht_hto/__init__.py`: `DesignProblem.solve(..., solver_mode="c_hidenn_td")`에 실제 Matrix-Free PGD/ALS 직결(`cp_rel_err`, `effective_cp_rank`, `pgd_modes` 메타데이터 기록) 및 최상위 API export.
- `examples/stage1_static/s01_3d_cantilever_scaling.py`: 에너지 정합 + `12×4×4` 비균일 SIMP PGD vs 3D FEM + `48×12×12`(24,843 DoF, 0B 3D K) 스케일링 데모로 확장.
- `tests/test_pgd_matrix_free_solver.py`: 신규 검증 테스트 5건 추가.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.1절 `F-05` → `Done`, 8.2절 `v2.4.0` 누적 기록 추가.

### 검증 결과
- `uv run pytest -m "not kratos and not cuda"`: **53 passed, 6 deselected** (11.83s)
- `uv run pytest -m kratos`: **6 passed, 53 deselected** (4.97s)
- `uv run pytest` (전체): **59 passed** (13.16s)
- `uv run ruff check` (신규/수정 6개 파일): **All checks passed!**
- `s01_3d_cantilever_scaling.py`:
  - `[1] Bilinear Energy`: TD vs FEM 상대오차 **`4.060e-16`** (`< 1e-12`)
  - `[2] 12x4x4 Non-uniform SIMP PGD vs 3D FEM`: `C_pgd=214.6789 vs C_fem=214.7095` (**`c_err=1.425e-04`, `u_err=2.811e-03`**, `modes=12`, `CP_R=12`, `PGD=449.5 ms`)
  - `[3] 48x12x12 (24,843 DoF, 0B 3D K, p=2 C-HiDeNN)`: `C_pgd=190.8868 N*mm`, `max|u|=0.1916 mm`, `CP_R=12`, `CP_err=4.542e-03`, `modes=8`, **`time=2.64 s`**
- 4종 동시 FD 민감도 회귀 확인: `passed=True`, compliance **`3.110e-07`**, volume **`1.591e-09`**, eigenfreq **`2.566e-06`**, pnorm_stress **`4.231e-07`** (전부 `< 1e-5`).
- 2단계 핵심 고도화 목표 1~4번 전체 완료(`v2.0.0` → `v2.4.0`, 테스트 41 → 59 passed).


---

## Turn 8 — 계속 진행 (`v2.5.0`: 정적 NLopt 공정 연속화 · 전 9종 벤치마크 스위트 · 다중 동작 Warm-Start)

**User**: `계속 진행`

### 구현 내용
- `src/wht_hto/api.py`: 정적 `NLopt` 2단계 연속화(`beta: 1.0 → 8.0` 동적과 대칭화), `warm_start_rho` 하향 이동 가능성 이분탐색, `comp_history[-1]` 최종 `best_feasible_x` 정합 기록.
- `src/wht_hto/dynamics/esl_extractor.py`: `select_esl_peak_timesteps()`에서 무하중(`<= 1e-12`) 채널 제외 (`D02`의 `t=0 ms` 허수 ESL 방지).
- `src/wht_hto/dynamics/transient_newmark.py` & `__init__.py`: 정확한 복소 모달 조화 응답 함수 `compute_modal_frf()` 구현 및 최상위 export.
- `src/wht_hto/optimization/warm_start_bank.py` & `__init__.py`: 10차원 모션 물리 특징 벡터 `extract_motion_feature_vector()`, `WarmStartBank.from_solved_cases()`, `predict_seed_for_timeseries()` 구현 및 최상위 export.
- Stage 1 정적 벤치마크 4종 구현(`s02_3d_mbb_symmetry.py`, `s03_lbracket_stress_spcd.py`, `s04_multiload_rbe_box.py`, `s05_mfg_constraints_suite.py`) 및 Stage 2 동적 벤치마크 3종 구현(`d01_eigenfreq_frf_beam.py`, `d02_transient_pulse_esl.py`, `d04_multi_motion_reopt.py`) + `d03_robot_frame_mbd_proof.py` 재실행.
- `tests/test_benchmarks_and_warmstart.py`: 5건(Kratos 1건 포함) 신규 검증 테스트 추가.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.1절 `F-10`·`F-11`·`F-12` → `Done`, 8.2절 `v2.5.0` 누적 기록 추가.

### 검증 결과
- `uv run ruff check` (신규/수정 11개 파일): **All checks passed!**
- `uv run pytest -m "not kratos and not cuda"`: **57 passed, 7 deselected** (`15.70s`)
- `uv run pytest -m kratos`: **7 passed, 57 deselected** (`6.40s`)
- `uv run pytest` (전체): **64 passed** (`17.98s`)
- 4종 동시 FD 민감도 검증 (`check_gradients(check_constraints=True, min_freq_hz=120.0, max_stress_mpa=50.0)`): compliance `1.133e-6`, volume `1.269e-9`, eigenfreq `8.298e-7`, pnorm_stress `3.464e-7` (전부 `< 1e-5`).
- 벤치마크 실측 요약:
  - **`D03` (70 kgf 5종, `nlopt_ccsaq`, `vf=0.38`, `n_iter=20`, `kratos_steps=40`)**: **10/10 전원 `Conn=OK`**, Kratos `f1` 괴리 **`0.28~0.32%`** (`thigh_running` `dP99=+12.29%, du=+8.48%, df1=+4.10%`; `shank_running` `dP99=+0.91%, du=+1.89%, df1=+2.47%`; `shank_walking` `dP99=-0.24%, du=+2.39%, df1=+3.15%`; `ankle_multigait` `dP99=-0.32%, du=-0.52%, df1=-0.18%`; `leg_jump_landing` `dP99=-0.03%, du=+0.01%, df1=+0.06%`).
  - `S02` (MBB `12×4×4`, `vf=0.42`, `n_iter=20`): `sym_err=0.0`, Kratos `u_err=6.98e-13(oc) / 4.94e-14(ccsaq) / 6.35e-14(mma)` (`Conn=False` 투명 기록).
  - `S03` (L-Bracket `10×3×10`): `PN 9.95 -> 8.39 MPa (-15.74%)`, `SPCD eq_err=9.36e-14`, Kratos `u_err=1.71e-12 / 2.57e-12`, 3D PNG 저장.
  - `S04` (Multi-Load `12×4×4`, `vf=0.42`, `n_iter=20`): `weighted_sum worst_C=252.33 (Conn=True)`, `ks_minmax worst_C=507.06 (Conn=False)`, `RBE_err=0.0`.
  - `S05` (제조 공정 제약 `10×4×4`, `vf=0.38`, `n_iter=14`): `1-pln-y sym=0.0`, `single_draw undercuts=0`, `extrusion extr_sp=0.0 (+3.16%)`, `am_overhang overh=0 (+30.50%)`.
  - `D01` (고유진동수/FRF `10×4×4`, `vf=0.45`): `f1 342.49 -> 565.26 Hz (+65.05%)`, `C_dyn ratio@f1_base=0.074`, Kratos lumped err `4.93e-14 / 4.10e-14`, PNG 저장.
  - `D02` (20 ms 반사인 충격 `10×4×4`, `vf=0.45`, `n_iter=20`): `dP99=+0.37%, du=-3.95%, df1=+2.71%`, `outer_cycles=2`, `Conn=False` 투명 기록.
  - `D04` (다중 동작 통합 + OOD `ankle_multigait_70kg.csv` `10×4×4`, `vf=0.45`): 통합 KS Min-Max `f1=121.9 Hz`, OOD 3종 전원 `Conn=True`, `warm_nlopt_8` **`0.141s` (`2.48×` vs Cold `0.350s`, Kratos `f1_gap=0.45%`)**, `warm_pgd_6` `cp_rel_err=0.0002`, `f1_gap=0.397%` (`10.617s` CPU).


---

## Turn 9 — 벤치마크 3D 위상 렌더링 및 핵심 정보 대시보드 PNG 스위트 (`v2.5.1`)

**User**: `벤치마크 결과들이 위상 형성된 결과물들이 있다면 그 렌더링을 보여주는 png 파일을 생성해주면 확인하기 좋겠다. 더불어 각 문제의 중요한 정보들도 기록한 대시보드 png면 좋겠다.`

### 구현 내용
- `src/wht_hto/visualization/benchmark_dashboard.py` 신설: `BenchmarkDashboardBuilder`, `TopologyPanelSpec`, `configure_matplotlib_korean()` (`koreanize_matplotlib` 자동 감지 + Windows `Malgun Gothic` 폴백, 전역 9pt, `set_box_aspect((Lx, Ly, Lz))` 실비율, 노출면 솔리드 육면체 `render_voxel_blocks_3d` 전용, 단일 공유 컬러바, 스타일 요약 테이블, 2D 진단 차트).
- `src/wht_hto/visualization/__init__.py` & `src/wht_hto/__init__.py`: 최상위 API export.
- Stage 1 (`S01`~`S05`) 및 Stage 2 (`D01`~`D04`, `D03` 개별 5종 + 통합 5종) 전 9종 벤치마크 스크립트에 대시보드 PNG 생성 연동.
- `tests/test_visualization_dashboards.py`: 단일/다중(4·5패널) 대시보드 생성 검증 테스트 2건 신설.
- 시각 검수 기반 보정:
  - `s01`·`d04` 로그 눈금 `FuncFormatter` 적용으로 `Malgun Gothic`의 `\u2212` 박스 글리프 제거.
  - `d01` Y축 라벨 `$|f^T u(\omega)|$` 수식화 및 테이블 헤더 폭 조정.
  - `render_dashboard` / `render_multi_topology_dashboard`의 `subplots_adjust` / `rect` / `wspace` / `hspace` 조정으로 하단 범례 클리핑, 컬러바 간섭, 3D 축 라벨 겹침 해소.
  - `d04` `_plot_speedup` `ylim(0.05, 35.0)` 추가로 `9.25s` 막대 라벨 여유 공간 확보.
- `docs/MASTER_PLAN_PRD_TDD.md`: 8.2절 `v2.5.1` 누적 기록 추가.

### 검증 결과
- `uv run pytest`: **66 passed in 19.90s** (CPU 59 + Kratos 7)
- `uv run ruff check` (신규/수정 대시보드 파일 전체): 통과 (마지막 `s01` `RUF046` 수정 재확인).
- 생성 PNG 총 **21개** (`outputs/stage1/*.png` 6개, `outputs/stage2/*.png` 및 하위 프로파일 폴더 15개; `66.5~324.4 KB`).
- `read_file` 직접 시각 검수 완료: `s01_cantilever_dashboard.png`, `s03_lbracket_dashboard.png`, `s05_mfg_dashboard.png`, `d01_eigenfreq_frf_dashboard.png`, `d02_transient_pulse_dashboard.png`, `d03_all_profiles_dashboard.png`, `thigh_running_70kg/d03_dashboard.png`, `d04_multi_motion_dashboard.png`.


---

## Turn 10 — 연결성 미흡 원인 정밀 진단 (구현 결함 2건 + 연결성/격자 요인 2건)

**User**: `상기 예제들을 보면 연결된 위상 생성이 잘 확인이 안되는데, 요소 수가 적은 복셀에서 시작해서 그런 것인지 아니면 구현에 문제가 있어서 인지 잘 못으렜는데, 의견 달라.`

### 8-케이스 통제 실험 (Ablation) 결과
`MaterialConfig(E_mpa=70000, nu=0.33, density_kg_m3=2700)`, `symmetry="1-pln-y"`, `TipZ Fz=-1000 N`, `vol_frac=0.40`:

| # | 조건 | C (N·mm) | vf_pre | vf_post | Mnd | Conn | min_smax |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | Current OC (`10×4×4`, `r=96 mm`, `n=20`) | 17,805.2 | 0.278 | 0.148 | 23.2% | False | 0.00 |
| 2 | OC + `vol_eta=True` (`10×4×4`, `r=96 mm`) | 3,343.7 | 0.445 | 0.345 | 39.4% | False | 0.04 |
| 3 | OC + `vol_eta` + `r=28 mm` (`n=20`) | 367.0 | 0.407 | 0.240 | 16.0% | False | 0.64 |
| 4 | OC + `vol_eta` + `r=28 mm` (`n=40`) | 389.9 | 0.407 | 0.193 | 15.0% | False | 0.68 |
| 5 | Finer `20×4×6` OC + `vol_eta` + `r=26 mm` (`n=35`) | 88.0 | 0.409 | 0.409 | 12.3% | **True** | **0.89** |
| 6 | Current NLopt (`10×4×4`, `r=96 mm`, `n=20`) | 4,259.3 | 0.398 | 0.206 | 54.5% | False | 0.02 |
| 7 | NLopt + `r=28 mm` (`n=40`) | 288.0 | 0.400 | 0.262 | 10.9% | False | 0.76 |
| 8 | Finer `20×4×6` NLopt + `r=26 mm` (`n=40`) | **79.9** | 0.400 | 0.400 | **2.1%** | **True** | **0.98** |

### 진단 결론 (4대 복합 원인 — 코드 수정 미착수, 의견 및 개선안 제시)
1. **구현 결함 ① (`src/wht_hto/api.py` L809–813)**: `r_phys_mm = max(dx, dy, dz) * 2.4`로 이방성 격자(`10×4×4`, `dx=40 mm`)에서 필터 반경이 `96 mm`(단면 높이 `80 mm` 초과)가 되어 단면을 뭉개버림 (`r=28 mm`만으로 NLopt `C: 4,259 → 288 N·mm`, 약 15× 개선).
2. **구현 결함 ② (`src/wht_hto/api.py` L1384)**: `OC` 분기가 투영 후 물리 밀도(`rho_phys`)가 아닌 투영 전 설계 변수(`rho`) 체적만 맞춰 `eta=0.50` 고정 Heaviside 시 재료가 증발(`vf: 0.40 → 0.278 → 0.148`).
3. **연결성 게이트/거친 격자 상호작용 (`src/wht_hto/verification/connectivity_gate.py` L30)**: `Case 3, 4, 7`은 `min_smax=0.64~0.76`으로 전 단면이 강건히 이어졌으나, 4요소 높이의 45° 대각 트러스가 면(6-connected)이 아닌 모서리(18-connected)로 연결되어 부유 섬으로 오삭제됨.
4. **거친 격자·비설계판 비중·짧은 반복수**: `10×4×4`에서 양단 고체 `non_design` 2장이 전체의 `20%`를 점유 + `n_iter=14~20`은 부족함; `20×4×6` + `r=26 mm` + `n_iter=35~40`에서는 `OC`/`NLopt` 모두 완전 연결(`Conn=True`, `Mnd=2.1%`, `min_smax=0.98`) 달성.


---

## Turn 11~13 — 연결성 결함 3건 수정 및 전 9종 벤치마크 축당 ≥6복셀 고해상도 개선 (`v2.6.0`)

**User**:
- Turn 11: `네, 진행하겠습니다. 적정 수준이 될 때까지 개선하자.`
- Turn 12: `벤치 마크는 개선이 되었나요?`
- Turn 13: `저의 생각은 벤치마크이기는 해도 지금보다는 더 복셀수가 많아야 납득이 되지 않을까요? 특히 x3, x4 가 너무 작고, 적어도 x6 이상은 있어야 할 것 같다.`

### 구현 내용
- `src/wht_hto/api.py`: `_default_filter_radius_mm()`(기하평균 `(dx*dy*dz)^(1/3)` × `filter_radius_factor`, `min(nx,ny,nz)>=3` 시 `max(1.4*min_h, 0.38*min(Lx,Ly,Lz))` 상한으로 이방성 과필터링 차단; `min_n<3` FD 테스트 격자는 비제한 유지), `oc_update_projected_step` 연결 및 OC 루프 종료 시 최종 `rho_phys` 재투영/재평가 동기화(`pareto_sweep` 질량 역전 버그 해결), `audit_checks[1]` 26-연결 기준 갱신(`len==5` 유지), 미사용 import/`r_m` 정리.
- `src/wht_hto/optimization/native_oc_mma.py`: Wang, Lazarov & Sigmund (SMO 2011 Eq. 11) 로그 공간 기하 이분탐색 기반 투영 체적 보존 `oc_update_projected_step()` 추가.
- `src/wht_hto/verification/connectivity_gate.py` & `static_vs_dynamic.py`: 26-연결 H8 절점 공유 기준 부유 섬 정리(유효 45° 대각 트러스 오삭제 방지) 및 6-연결/26-연결 지표 동시 보고.
- `src/wht_hto/visualization/benchmark_dashboard.py`: 3-패널 컬러바 여백(`right_rect=0.845`) 및 하단 범례 여백(`0.095`) 보정.
- 전 9종 벤치마크 축당 최소 6복셀 상향(`S01/S04/S05/D01/D02/D03/D04`: `18×6×6`, `S02`: `20×6×8` `480×120×160 mm`, `S03`: `14×6×14`) + `hubs_connected_26` 배지 반영 + `S03`(`stress_iter=60, σ_lim=0.90·PN_base`)·`S05`(`n_iter=48`, 전체 도메인 AM 오버행 계측) 보정.
- `tests/test_benchmarks_and_warmstart.py`: 회귀 테스트 3건 추가.

### 검증 결과
- `uv run ruff check --select E4,E7,E9,F` (수정 대상 파일 전체): **All checks passed!**
- `uv run pytest`: **69 passed in 26.66s** (CPU 62 + Kratos 7; `test_nlopt_multiconstraint.py`, `test_outer_esl_and_inertia_sens.py`, `test_library_api.py` 포함 전원 통과; 6x2x2 FD 프로브 compliance `1.16e-6`, vol `1.24e-9`, eigenfreq `4.50e-6`, stress `1.62e-6`, HighInertia `3.18e-6`).
- 전 9종 벤치마크 Before (`v2.5.1`) → After (`v2.6.0`, 축당 ≥6복셀):
  - `S01` (`PGD TO`): `10×4×4` → **`18×6×6`** (`vf=0.400`, `Mnd=15.61%`, `C=79.5`, `Conn=OK`, `t=16.3s`; `48×12×12` 비조립 `CP_err=4.54e-3`, `15.60s`).
  - `S02` (`MBB`): `12×4×4` → **`20×6×8`** (`oc C=50.08`, `mma C=52.50`, `ccsaq C=92.53`, `vf=0.4000`, `Mnd=7.71~10.26%`, **`3/3 Conn=OK`**, `sym_err=0.0`, `Kratos u_err=1.65e-12~3.28e-12`).
  - `S03` (`L-Bracket`): `10×3×10` → **`14×6×14`** (`Base C=26.69, PN=1.80, vf=0.420`, `Stress C=28.96, PN=1.63 (+9.27%), vmMax=2.58, vf=0.469`, `SPCD eq_err=1.90e-13`, `Kratos u_err=3.76e-11/3.56e-11`, **`3/3 Conn=OK`**).
  - `S04` (`Multi-Load`): `12×4×4` → **`18×6×6`** (`weighted_sum worst_C=70.88`, `ks_minmax worst_C=78.26`, `RBE_err=2.2e-11`, **`2/2 Conn=OK`**).
  - `S05` (`Mfg Suite`): `10×4×4` → **`18×6×6`** (`none/1-pln-y C=37.09, sym=0.0`, `single_draw C=61.47, undercuts=0, overh=0, Conn=OK`, `extrusion C=88.61, extr=0.0, Conn=WARN@0.45`, `am_overhang C=37.74 (+1.74%), overh=0, Conn=OK`).
  - `D01` (`Eigenfreq/FRF`): `10×4×4` → **`18×6×6`** (`f1 258.93→280.32 Hz (+8.26%)`, `C_dyn@f1_base=0.023`, `Kratos err=2.43e-11/2.26e-11`, **`2/2 Conn=OK`**).
  - `D02` (`20ms Pulse ESL`): `10×4×4` → **`18×6×6`** (`f1 261.0→359.8 Hz (+37.87%)`, `u 0.2695→0.1466 mm (+45.62%)`, `vmP99 6.14→3.75 MPa (+38.97%)`, **`2/2 Conn=OK`**).
  - `D03` (`70 kgf 5종`): `10×4×4` → **`18×6×6`** (**`10/10 Conn=OK`**, `f1 Gap=0.08~0.46%`; `walking dP99=+9.57%/du=+32.75%/df1=+19.19%`, `running +1.00%/+4.11%/+1.59%`, `thigh -11.25%/-2.93%/-2.98%`, `ankle -0.19%/+3.37%/+0.89%`, `jump -4.81%/-2.56%/-2.96%`).
  - `D04` (`Multi-Motion OOD`): `10×4×4` → **`18×6×6`** (**`4/4 Conn=OK`**, `Unified f1=257.1 Hz`, `Cold-34 2.89s`, `Warm-NLopt-10 0.87s (3.32×, f1 Gap=0.07%)`, `Warm-PGD-6 15.04s, CP_err=0.01239`).
- `read_file` 시각 검수 완료: `s01`·`s02`·`s03`·`s04`·`s05`·`d01`·`d02`·`d03_all_profiles`·`d04` 및 개별 `shank_walking_70kg`·`leg_jump_landing_70kg` 대시보드 PNG 확인.


---

## Turn 14 — `S01` 3D Cantilever 벤치마크 내용 설명

**User**: `S01의 내용 설명 부탁해.`

### 응답 요약
- [s01_3d_cantilever_scaling.py](file:///D:/PythonCodeStudy/wht-hto/examples/stage1_static/s01_3d_cantilever_scaling.py)의 4단계 검증 구성(`12×4×4` Kronecker 이중선형 에너지 등가, 비균일 SIMP `12×4×4` PGD vs 3D FEM, `48×12×12` 24,843 DoF 비조립 PGD 빔, `18×6×6` Matrix-Free PGD/ALS 외팔보 위상최적화)과 [s01_cantilever_dashboard.png](file:///D:/PythonCodeStudy/wht-hto/outputs/stage1/s01_cantilever_dashboard.png) 해석법, 경미한 코드 표기 불일치 2건(표 `[1]` `"750"` vs 실제 `975` DoF, 주석 `24,339` vs 실제 `24,843` DoF)을 정리해 안내.


---

## Turn 15 — PGD와 HiDeNN(`C-HiDeNN-TD`)의 관계 질문

**User**: `PGD가 hidenn으로 이해하면 되나?`

### 응답 요약
- PGD 자체는 HiDeNN과 동일한 개념이 아니라, **`C-HiDeNN-TD` 파이프라인 안에서 3D 전역 행렬 조립 없이 변위장을 푸는 변수 분리형 솔버**임을 명확히 구분해 설명(`C-HiDeNN`: 1D 컨볼루션 형상함수/기저, `CP`: 재료 계수 분리, `PGD/ALS`: 분리된 변위 모드 $\sum_m X_m(x)Y_m(y)Z_m(z)$ 계산).
- [chidenn_td_solver.py](file:///D:/PythonCodeStudy/wht-hto/src/wht_hto/solvers/chidenn_td_solver.py) 기준 `S01` 각 단계의 `use_chidenn_x` 설정(`False` in `[1][2]`, `True (p=2)` in `[3]`)도 함께 안내.


---

## Turn 16 — `S01` 전 케이스(`12×6×6`·`48×12×12`·`18×6×6` TO) PGD vs Full 3D FEM 1:1 비교 개편 (`v2.6.1`)

**User**: `S01에서 하려는 일이 뭐지? 그래서 PGF와 FEM이 결과가 같다는 건가? case 명칭에 12x4x4인데 12x6x6으로 바뀌어야 하지 앟나? PGD와 FEM이 동일한 위상을 만들어 냈다는 증거가 없는데? [3]은 계산이 된다는 것을 보여준거지? 그런데, 이 역시 fem과 비교를 하는 그림을 각각 만들어줘야 아.. 비슷하구나.. 할 것 아닌가? 중공은 너가 중공으로 임의로 생성한거지? 비조립해석 이라는 말이 이해가 안되어서 그랬어. 비조립이 c-hidenn-td 를 사용한다는 의미인가? case가 5개가 있잖아? 5개 모두 형태를 보여줘야지 믿을 수 있어.`

### 구현 내용
- `src/wht_hto/visualization/benchmark_dashboard.py`: `DEFAULT_FIGSIZE_PAIRED`, `render_paired_comparison_dashboard()`(상단 Matrix-Free PGD 3패널 vs 하단 Full 3D FEM 3패널, 단일 공유 컬러바, 행 배너, 오차 막대, 정량 표) 신설.
- `examples/stage1_static/s01_3d_cantilever_scaling.py`:
  - `[1]`, `[2]`를 `12×4×4` → **`12×6×6` (`1,911 DoF`)**로 상향(기존 표기 오류 `"750"`, `24,339` 수정).
  - `[3]` `48×12×12` (`24,843 DoF`, 임의 중공 보 명시) Full 3D FEM 병행 풀이 및 메모리(`21.5 MB` vs `0 B`)·오차·시간 비교 추가.
  - `[4]` `18×6×6` (`2,793 DoF`, `n_iter=24`, `vf=0.40`, `beta_max=8.0`) `PGD TO` vs `FEM TO` 병행 실행 및 `IoU`·`MAE(ρ)`·동일 FEM 재평가 `C_fem` 산출.
  - `outputs/stage1/s01_cantilever_summary.json` 및 6패널 1:1 비교 대시보드 `s01_cantilever_dashboard.png` 생성(하단 오차 막대 범례 여백 `ylim(1e-17, 5e1)` 보정).
- `tests/test_visualization_dashboards.py`: `test_render_paired_comparison_dashboard` 1건 추가.

### 검증 결과
- `uv run ruff check --select E4,E7,E9,F`: **All checks passed!**
- `uv run pytest`: **70 passed in 27.53s** (CPU 63 + Kratos 7)
- `S01` 실측 결과 (`s01_cantilever_summary.json`):
  - `[1]` `12×6×6` 에너지 등가: `rel_err=1.905e-16`
  - `[2]` `12×6×6` 비균일 보: `C_pgd=201.9535` vs `C_fem=202.0284`, `c_err=3.711e-4`, `u_err=2.630e-3`, `0 B` vs `1.45 MB`, `819 ms` vs `45 ms`
  - `[3]` `48×12×12` 임의 중공 보: `C_pgd=190.8868` vs `C_fem=190.9252`, `c_err=2.013e-4`, `u_err=8.348e-3`, `CP_err=4.542e-3`, **`0 B` vs `21.5 MB`**, **`PGD 4.15 s` vs `FEM 5.33 s`**
  - `[4]` `18×6×6` 외팔보 TO: `PGD_TO(C_fem=121.23, vf=0.400, Mnd=8.16%, Conn=OK, 20.8s)` vs `FEM_TO(C_fem=83.99, vf=0.400, Mnd=13.18%, Conn=OK, 1.4s)`, **`IoU=75.0%, MAE=0.1122`**


---

## Turn 17 — 전 10종 예제 친절한 오프라인 HTML 해설 포털 & 누락 3D 패널 추가 (`v2.7.0`)

**User**: `그래, 이렇게 알기 쉽게 설명하는 내용을 포함하여 모든 example에 대해서 그림 및 설명을 추가하고 친절한 설명 html (png 링크)을 각 벤치마크 예제별로 생성하자.`

### 구현 내용
- `src/wht_hto/visualization/benchmark_report_html.py` 신설: `BenchmarkHtmlReportBuilder`, `BenchmarkReportSpec`, `FigureCard`, `QaItem`(UTF-8 무BOM, `html.escape`, 상대 경로 PNG 존재 검증, 반응형 오프라인 CSS, 상단 네비게이션, KPI 카드, 핵심 용어 설명, 클릭 확대 PNG 카드, 요약 표, 읽는 법, Q&A, 정직한 한계 메모) 및 `visualization/__init__.py`·`wht_hto/__init__.py` 최상위 export.
- `src/wht_hto/visualization/benchmark_dashboard.py`: 3-패널 컬러바/좌하단 축 라벨·범례 여백 보정(`left=0.06, right=0.84, bottom=0.13, top=0.875, hspace=0.38, wspace=0.20`).
- `examples/quickstart_high_level_api.py`: `12×6×6` 상향, 영구 `outputs/quickstart/quickstart_dashboard.png`·`quickstart_summary.json`·`quickstart_guide.html` 저장 연동.
- `examples/stage1_static/s03_lbracket_stress_spcd.py`: `SPCD (-0.5 mm)`를 3번째 3D 패널로 추가(정규화 응력 `σ/σ_max` 공통 컬러바, 물리 `max=139.5 MPa`).
- `examples/benchmark_guides.py`: 실 JSON 지표만 읽어 전 10종 개별 HTML(`QS`, `S01~S05`, `D01~D04`)과 마스터 목차 포털 `outputs/index.html`(총 **11 HTML**)을 생성하고 10개 스크립트 말미에서 자동 갱신하도록 연결.
- `tests/test_visualization_dashboards.py`: `test_render_benchmark_html_report_and_index` 신설.

### 검증 결과
- HTML 링크 전수 검증: **11개 HTML 전체 UTF-8(무BOM), 이미지 `src` 27개 · `href` 링크 95개 전원 유효**.
- `uv run ruff check --select E4,E7,E9,F`: **All checks passed!**
- `uv run pytest`: **71 passed in 25.42s** (CPU 64 + Kratos 7).
- `Quickstart`·`S02`·`S03` 3D PNG 시각 검수 완료(3-패널 컬러바/축 라벨 여백 보정 재실행 포함).


---

## Turn 18 — 대표 위상최적화 벤치마크 누락/단순화 항목 정직 감사

**User**: `대표적인 위상최적화 예제를 이용한 벤치마크를 주문했엇는데, 혹시 빠져있나?`

### 감사 요약
- `docs/MASTER_PLAN_PRD_TDD.md` 4.5절(`S01~S05`, `D01~D04`)과 현재 구현(`QS` + `S01~S05` + `D01~D04`, 프리셋 `M01~M07`)을 대조해 ① **목록 자체는 9종 모두 구현**되어 있으나 ② **진짜 교과서적 BC·대표 문제·비교 항목에서 빠지거나 단순화된 부분**을 정직하게 정리해 보고:
  1. `S02` MBB Beam: 이름과 달리 실제 BC가 `DesignProblem.from_box()`(좌단 완전 고정 외팔보 + 우단 하중)여서 진짜 half-MBB 3점 굽힘 롤러 BC(`x=0` `ux=0` 대칭 롤러, `x=Lx, z=0` `uz=0` 받침, `x=0, z=Lz` 하중)가 아님.
  2. 대표 3D 표준 문제 미포함: 3D Bridge/Arch, 3D Wheel/Torsion Shaft(순수 비틀림 원통), Michell Truss(또는 3D C-Clamp/Hook), 3D Simply-Supported Slab 등.
  3. 마스터플랜 4.5절 세부 항목 일부 미포함: `S01` `96×24×24` 스케일링 및 Kratos 3D FEM 비교, `S03` Kratos 정밀 $\sigma_{\text{vM}}$ 교차 수치 직접 비교표, `S04` RBE2 vs RBE3 국부 응력 비교 & Kratos `OptApp` 대비 가속 배수, `S05` `Split/Radial Draw`·`Cyclic Symmetry`·`MAXDIM`, `D01` 양단지지보(`max f1` 목적함수 직접 최대화), `D02` 공진 근접 사인파 하중, `D04` Cold Kratos `OptApp` 단독 TO 대비 가속 배수.
  4. 다음 진행 후보 제안(진짜 half-MBB BC 수정, 3D Bridge/Torsion 추가 등) 후 사용자 선택 요청.


---

## Turn 19 — 고해상도 교과서 대표 정적 벤치마크 3종(`S06`~`S08`) & Kratos `10.4.4` FEM 비교 추가 (`v2.8.0`)

**User**: `본래의 정적하중 문제에 대해서 해상도를 높힌 것으로 너가 말한 대표 예제를 S05 이후로 추가해서 FEM 과 비교하는 내용으로 준비해줘.`

### 구현 내용
- `src/wht_hto/api.py` & `src/wht_hto/kratos_adapter/implicit_dynamic.py`: 성분별 Dirichlet/롤러 경계조건 `fixed_dofs` 지원 추가(기존 기본 동작 호환, `fixed_dofs` 사용 시 Full 3D FEM 라우팅).
- `examples/stage1_static/s06_3d_true_mbb_roller.py` (`30×6×10`, `1,800` el, `7,161` DoF): 진짜 Half-MBB 대칭 롤러 BC(`x=0: ux=0`, `x=L,z=0: uz=0`), `OC` vs `NLopt MMA`, Kratos `10.4.4` 정적 FEM 교차 검증.
- `examples/stage1_static/s07_3d_arch_bridge.py` (`30×6×10`, `1,800` el, `7,161` DoF): 상판 균일 하중(`Fz=-2000 N`), `Pinned-Pinned` 아치교 vs `Pinned-Roller` 단순지지교, Kratos `10.4.4` 교차 검증.
- `examples/stage1_static/s08_3d_torsion_and_michell.py`: `20×8×8` 순수 비틀림 중공 튜브(`Mx=100 N·m, vf=0.46, n_iter=50`, 우측 캡 1층 시각 숨김으로 내부 중공 단면 가시화) + `24×6×12` Michell 대칭 외팔보(`vf=0.30, n_iter=45`), `$C/C_0$` 수식 라벨, Kratos `10.4.4` 교차 검증.
- `examples/benchmark_guides.py`: `S06~S08` 해설 HTML 및 `outputs/index.html` 포털 통합(**13개 예제, 총 14개 HTML**).
- `tests/test_benchmarks_and_warmstart.py`: `test_design_problem_component_wise_roller_bc_and_fd_gradients` + `@pytest.mark.kratos test_kratos_static_roller_bc_parity` 2건 신설.

### 검증 결과
- `S06` (`30×6×10`): `OC C=63.15, vf=0.350, Mnd=6.75%, max|u|=0.0638/0.0638, vmMax=6.72/6.95, Kratos u_err=4.75e-12, Conn=OK`; `NLopt MMA C=65.51, vf=0.350, Mnd=8.52%, max|u|=0.0672/0.0672, vmMax=6.30/7.05, Kratos u_err=3.76e-12, Conn=OK`.
- `S07` (`30×6×10`): `Pinned-Pinned C=6.60, vf=0.320, Mnd=5.15%, max|u|=0.0069/0.0069, vmMax=1.93/2.02, Kratos u_err=1.55e-13, Conn=OK`; `Pinned-Roller C=18.06, vf=0.320, Mnd=6.90%, max|u|=0.0203/0.0203, vmMax=2.32/2.38, Kratos u_err=1.41e-12, Conn=OK`.
- `S08`: `pure_torsion (20×8×8) C=23.42, vf=0.460, Mnd=10.35%, max|u|=0.0137/0.0137, vmMax=2.31/2.10, Kratos u_err=1.65e-13, Conn=OK`; `michell_beam (24×6×12) C=30.80, vf=0.300, Mnd=9.54%, max|u|=0.0318/0.0318, vmMax=3.54/3.59, Kratos u_err=6.76e-13, Conn=OK`.
- HTML 전수 검증: **14개 HTML 전체 UTF-8(무BOM), 이미지 33개 · 링크 119개 전원 유효**.
- `uv run ruff check --select E4,E7,E9,F`: **All checks passed!**
- `read_file` 고해상도 시각 검수 완료: `s06_true_mbb_dashboard.png`, `s07_arch_bridge_dashboard.png`, `s08_torsion_michell_dashboard.png`.


---

## Turn 20 — 롤러 BC 회귀 테스트 안정화(`73 passed`) & 마스터플랜 전면 동기화 (`v2.8.1`)

**User**: `마스터플랜 업데이트`

### 수정 및 동기화 내용
- `tests/test_benchmarks_and_warmstart.py`: `test_design_problem_component_wise_roller_bc_and_fd_gradients` 격자를 `8×2×4` → `10×3×5`(`100×30×50 mm`, `min_n=3`으로 `_default_filter_radius_mm` 단면 상한 적용), `beta_max=6.0`, `n_iter=18`로 보정하고 실제 속성명 `res.actual_vol_frac` 및 컴플라이언스 감소 검증(`res.compliance_history[-1] < res.compliance_history[0]`) 반영.
- `docs/MASTER_PLAN_PRD_TDD.md` 전면 동기화(기존 §8.2 변경 이력 누적 보존):
  - **문서 헤더**: `v2.8.1 (Current Implemented State; 설계 기준선 v1.5.0)` 갱신.
  - **§4.5 Stage 1 벤치마크 표**: `S01` 현행화 + `S06`(True Half-MBB `30×6×10`), `S07`(3D Arch Bridge `30×6×10`), `S08`(순수 비틀림 중공 튜브 `20×8×8` + Michell 외팔보 `24×6×12`) 추가 및 `Quickstart`/오프라인 HTML 포털(`outputs/index.html`, 총 14개 HTML) 안내 명시.
  - **§5 저장소 구조**: `benchmark_dashboard.py`, `benchmark_report_html.py`, `quickstart_high_level_api.py`, `benchmark_guides.py`, `s06~s08` 스크립트 반영.
  - **§8.1 기능 상태 보드**: `F-01`(Done), `F-02`(In Progress: 비정형 Tet4 후속), `F-03`(Done), `F-05`(Done 수치 현행화), `F-08`(In Progress: Split/Radial Draw·MAXDIM·Cyclic 후속), `F-09`(In Progress: 롤러 `fixed_dofs` `< 5e-12` 반영, `kratos_only` OptApp 후속), `F-10`(Done 수치 현행화), `F-13`(Done) 현실화.
  - **§8.2 변경 이력 로그**: `v2.8.1` 행 누적 추가.

### 검증 결과
- `uv run ruff check --select E4,E7,E9,F tests/test_benchmarks_and_warmstart.py`: **All checks passed!**
- `uv run pytest`: **73 passed in 31.22s** (CPU **65** + Kratos **8**, `--collect-only`로 정확한 분류 확인).


---

## Turn 21 — `C-HiDeNN-TD` 롤러/핀 분리 BC 통합 & `S01`·`S06`~`S08` HiDeNN vs Kratos `10.4.4` 1:1 비교 그림 완성 (`v2.9.0`)

**User**:
1. `hidenn으로 한 결과도 있는거지? 나는 kratos와 hidenn과 비교하는 case 그림을 추가해달라고 했다.`
2. `결과적으로 유사한 결과가 나왔어?`

### 구현 및 보정 내용
- 기존 `S06`~`S08`은 Python 3D FEM vs Kratos `10.4.4` FEM만 비교했고 `C-HiDeNN-TD (HiDeNN)` 결과가 없었음을 정직히 확인한 뒤 전면 확장:
- `src/wht_hto/solvers/chidenn_td_solver.py`: `SeparatedPenaltyBC`, `build_separated_bcs_from_fixed_dofs()`, 성분별 1D Dirichlet + Rank-1 분리 페널티(`penalty_scale=1e3` 튜닝)로 `3D K = 0 B` 유지하며 롤러/핀선 경계조건 지원.
- `src/wht_hto/api.py`: `DesignProblem.solve()`에 `pgd_n_modes`, `pgd_n_als`, `pgd_tol` 추가 및 롤러/임의 `fixed_dofs`에서도 `solver_mode="c_hidenn_td"` 허용.
- `src/wht_hto/visualization/benchmark_dashboard.py`: `render_paired_comparison_dashboard()` 2×2 레이아웃 지원 추가.
- `examples/stage1_static/s01_3d_cantilever_scaling.py` (Kratos `10.4.4` 정합 추가) 및 `s06`·`s07`·`s08` (**C-HiDeNN-TD 0 B vs Full 3D FEM / Kratos `10.4.4`** 1:1 비교 대시보드·JSON·HTML 갱신; `S07`은 `penalty_scale=1e3, pgd_modes=18` 재실행).
- `examples/benchmark_guides.py`: 비교 표 및 고대비 대각 트러스 PGD 괴리 정직 안내 반영(**14개 HTML**).
- `tests/test_pgd_matrix_free_solver.py` (+2) & `tests/test_visualization_dashboards.py` (+1) 회귀 테스트 3건 신설.
- `docs/MASTER_PLAN_PRD_TDD.md`: `v2.9.0` 동기화(Header, §4.5 `S06~S08`, §8.1 `F-05`/`F-12`, §8.2 누적 로그).

### 정량 결과 요약 (HiDeNN `C-HiDeNN-TD` vs Kratos `10.4.4` / Full 3D FEM)
- **`S08 pure_torsion` (`20×8×8`)**: `IoU = 96.7%`, `C_Kr = 23.52 vs 23.45`, `u_err = 6.43e-2`, `32.9s vs 9.3s`, `0 B vs 3.93 MB`, `Conn = OK`.
- **`S06 Half-MBB oc` (`30×6×10`)**: `IoU = 84.9%`, `C_Kr = 64.34 vs 63.64`, `u_err = 6.84e-2`, `88.5s vs 11.1s`, `0 B vs 5.73 MB`, `Conn = OK`.
- **`S07 Arch pinned_pinned` (`30×6×10`, `pen=1e3, M=18`)**: `IoU = 80.5%`, `C_Kr = 6.97 vs 6.61`, `u_err = 4.43e-1`, `111.5s vs 11.2s`, `0 B vs 5.79 MB`, `Conn = OK`.
- **`S01 18×6×6 TO`**: `IoU = 75.0%`, `C_Kr = 121.2 vs 84.0`, `23.4s vs 1.7s`, `0 B vs 2.16 MB`, `Conn = OK` (고정 형상 `[2] 12×6×6 u_err=2.63e-3`, `[3] 48×12×12 c_err=2.01e-4, u_err=8.35e-3, 7.61s vs 5.40s, 0 B vs 21.5 MB`).
- **`S08 michell_beam` (`24×6×12`)**: `IoU = 72.0%`, `C_Kr = 46.38 vs 31.01`, `u_err = 5.47e-1`, `47.1s vs 13.6s`, `0 B vs 5.34 MB`, `Conn = OK`.
- **`S06 Half-MBB nlopt_mma` (`30×6×10`)**: `IoU = 67.6%`, `C_Kr = 77.67 vs 71.29`, `u_err = 7.88e-2`, `71.5s vs 9.0s`, `0 B vs 5.73 MB`, `Conn = OK`.
- **`S07 Arch pinned_roller` (`30×6×10`, `pen=1e3, M=18`)**: `IoU = 51.7%`, `C_Kr = 43.85 vs 18.09`, `u_err = 8.88e-1`, `108.8s vs 14.6s`, `0 B vs 5.80 MB`, `Conn = OK` (고대비 이진 대각 트러스에서 저모드 PGD 과소추정 괴리를 Kratos `10.4.4` 게이트가 정확히 검출).

### 검증 결과
- `14개 HTML`: UTF-8(무BOM), `33 imgs`, `119 hrefs`, `broken=0`.
- `uv run ruff check --select E4,E7,E9,F`: **All checks passed!** (수정·신규 파일 전체 0건).
- `uv run pytest`: **76 passed in 33.70s** (CPU **68** + Kratos **8**).
- `read_file` 고해상도 시각 검수 완료: `s01`, `s06`, `s07`(재실행본), `s08` 대시보드 PNG 4종 전원 이상 없음.


---

## Turn 22 — `README.md` `v2.9.0` 동기화 및 문서 무결성 확인

**User**: `일단 문서 업데이트~`

### 갱신 내용
- `README.md`: `v2.0.0` → **`v2.9.0`** 동기화
  - 현재 구현 핵심 기능 요약(Kratos `10.4.4` 실연동, Outer ESL + 설계 의존 관성력 민감도, `NLopt` 다중 제약, `C-HiDeNN-TD/PGD` `SeparatedPenaltyBC`, 14개 오프라인 HTML 포털).
  - 빠른 시작 명령에 전체 `uv run pytest` (`76 passed`) 및 `examples/benchmark_guides.py` 추가.
  - **4장 2-Stage 검증 벤치마크 & 오프라인 HTML 포털** 신설(`S01`·`S06~S08` HiDeNN vs Kratos `10.4.4` 정량 결과 및 고대비 대각 트러스 괴리 투명 명시, `D01~D04` 요약).
  - **5장 핵심 문서**에 `MASTER_PLAN_PRD_TDD.md` (`v2.9.0`), `outputs/index.html`, `dev_log/` 반영.
- `docs/MASTER_PLAN_PRD_TDD.md`: Turn 21에서 이미 `v2.9.0` 전면 반영 완료 확인.


---

## Turn 23 — BOM(Byte Order Mark) 개념 설명

**User**: `BOM은 뭐지?`

### 답변 요약
- **BOM(Byte Order Mark)**은 텍스트 파일 맨 앞에 붙는 보이지 않는 바이트 표식(UTF-8 기준 `EF BB BF`, 3바이트)으로 원래 UTF-16/UTF-32의 바이트 순서(리틀/빅 엔디안)를 구분하기 위해 생겼습니다.
- UTF-8은 바이트 순서 개념이 없어 BOM이 불필요하며, Windows/PowerShell 일부 도구가 BOM을 붙이면 `json.loads()`, `YAML`, 쉘/파이썬 파서, HTML `<!DOCTYPE html>` 등이 오류를 내거나 문자가 끼어들 수 있어 프로젝트 규칙으로 **UTF-8 without BOM (`bom=False`)**을 유지·검증합니다.

---

## Turn 24 — Handoff 문서 생성 및 전체 진행률 점검

**User**: `handoff 문서 생성해주시고 전체 계획 중 얼마나 진행되었는지 확인해줘.`

- `dev_log/handoff_20261220.md` 신규 작성(검증 상태, 기능 보드 Done 9/13·In Progress 4/13, 단계별 추정 진행률, 알려진 한계, 다음 작업, 재현 명령, 불변 규칙, 파일 지도).
- 블루프린트 모듈 점검 결과 `hidenn_fem_solver.py`·`kratos_opt_runner.py`·`ipopt_optimizer.py`·`full_transient_audit.py`는 scaffold 수준임을 확인해 문서에 정직하게 기록.







## Turn 25 (2026-12-21) — `v3.0.0` 솔버 네이밍 통일 · 3축 C-HiDeNN · `kratos_only` · 과도 감사 · `F-02/F-04/F-08` 병렬 완성 · `S06~S08` 6종 솔버 검증 · GitHub 출고

- **핵심 구현 (솔버·검증)**:
  - `src/wht_hto/api.py`, `src/wht_hto/__init__.py`: `solver_mode` 표준명 통일(`auto`, `fem_3d`, `hidenn_td`, `hidenn_pcg` + 구 별칭 `c_hidenn_td -> hidenn_td`, `hybrid_pgd_pcg -> hidenn_pcg`), `result.metadata["effective_solver"]` 기록, `use_chidenn=True` 수반 민감도(`-dE_dr * ce`) 연결, `split_draw`/`radial_draw` 연결, `__version__ = "3.0.0"`.
  - `src/wht_hto/solvers/chidenn_td_solver.py`: `solve_pure_pgd_als(inn_enhanced=False|True)`, 3축 C-HiDeNN 합성곱 패치(`p=2, s=1, a=2.5`), `compute_element_strain_energies`, BLAS `np.matmul` 기반 `matvec` 5.5× 가속(`129.5 → 23.4 ms`, `rel_diff=1.71e-16`), Rayleigh `u_init` 웜스타트, `adaptive_mode_cap=False` PCG 웜스타트 분리. 에너지 항등식 상대오차 **`2.88e-16 / 3.49e-16 < 1e-12`**.
  - `src/wht_hto/kratos_adapter/kratos_opt_runner.py`: 실시간 Kratos `10.4.4` `sparse_lu` 단독 최적화(`run_kratos_only_case`, `compute_topology_iou`) 구현 및 `HelmholtzFilter3D` 생성자 수정.
  - `src/wht_hto/verification/full_transient_audit.py`: 초기 vs 최적 `f1`, Newmark-beta DAF, 최대 변위, 99백분위 von Mises 응력, 질량 절감률 계산(`run_full_transient_audit`) 구현.
- **병렬 완성 (마스터플랜 §8.1 미완료 3건 전원 `Done`)**:
  - **`F-04` Inertia Relief** (`src/wht_hto/mbd/inertia_loads.py`, `tests/test_inertia_relief.py` `5 passed`): RBM `5.43e-17`, 6-DoF 자가평형 `3.32e-16 / 1.26e-16`, `u_elastic` 3-2-1 불변성 `1.57e-14`.
  - **`F-08` 확장 제조 공정 제약** (`src/wht_hto/optimization/manufacturing_filters.py`, `tests/test_extended_manufacturing.py` `11 passed`): `3-pln-xyz`/`cyclic`(4-fold `0.0`), `split_draw`/`radial_draw`(언더컷 `0`), 미분가능 `MAXDIM`(FD `2.43e-6`).
  - **`F-02` 비정형 메시 & SDF 복셀화** (`src/wht_hto/geometry/unstructured_mesh.py`, `voxel_sdf.py`, `tests/test_unstructured_mesh_and_sdf.py` `10 passed`): Tet4/Hex8 `.mdpa`/`.vtk`/Gmsh v2.2 `.msh` 파서·무손실 `.mdpa` 왕복(`0.0`), SDF/비정형 메시/삼각형 표면 복셀화(Box SDF 오차 `0.0`).
- **시각화·HTML 포털**:
  - `src/wht_hto/visualization/benchmark_dashboard.py`: `per_column_colorbar=True` 열별 독립 MPa 컬러바(`S07`, `S08`) 및 여백(`p_top.x1 + 0.068, wspace=0.52, right=0.845`) 조정 후 고해상도 시각 검수 통과.
  - `examples/benchmark_guides.py`: 14개 오프라인 HTML 포털 재생성 및 무결성 확인(`HTMLs=14, imgs=33, hrefs=119, broken=0, bom=0`).
- **`S06~S08` 6종 솔버 실측 요약 (Kratos `10.4.4` 독립 검증 기준)**:
  - `S06 Half-MBB (30×6×10)`: 6/6 통과 (`fem_3d 11.3s/63.64`, `hidenn_pcg C0 8.6s/63.64/0.00%/100.0%`, `kratos_only 28.4s/63.64/0.00%/100.0%`, `hidenn_td OFF 63.0s/65.55/3.01%/88.5%`, `ON 136.1s/65.12/2.33%/90.7%`, `hidenn_pcg C1 138.2s/63.68/0.07%/91.6%`).
  - `S07 Arch Bridge PP (30×6×10)`: `fem_3d 11.7s/6.61`, `pcg C0 4.4s/0.00%/100.0%`, `kratos_only 41.2s/0.00%/100.0%`, `td ON 136.7s/1.30%/87.6%` (`OFF 23.83%/73.9%`), `pcg C1 143.7s/149.45%/88.2%`.
  - `S07 Arch Bridge PR (30×6×10)`: `fem_3d 16.1s/18.09`, `pcg C0 12.0s/0.00%/100.0%`, `kratos_only 35.9s/0.00%/100.0%`, `td ON 168.5s/91.61%/56.6%` (`OFF 340.31%/51.3%`), `pcg C1 202.6s/57.52%/84.4%`.
  - `S08 Pure Torsion (20×8×8)`: 6/6 통과 (`pcg C0 2.6s/0.00%/100.0%`, `kratos_only 22.8s/0.00%/100.0%`, `pcg C1 90.3s/0.02%/98.6%`, `td ON 68.9s/0.41%/97.7%`, `td OFF 26.2s/0.58%/96.3%`).
  - `S08 Michell (24×6×12)`: `pcg C0 7.3s/0.00%/100.0%`, `kratos_only 35.5s/0.00%/100.0%`, `pcg C1 164.1s/0.12%/85.3%`, `td ON 133.9s/7.81%/79.7%` (`OFF 34.2s/17.83%/76.3%`).
- **GitHub 출고**: `main` 브랜치 초기화 및 `https://github.com/WonhoLee1/wht-hto.git` 커밋·푸시 진행.


## Turn 26 (2026-12-21) — 마스터플랜(`v3.0.1`) 및 전 문서 동기화 · `108 passed` 단일 회귀 · GitHub 푸시

- **문서 동기화**:
  - `docs/MASTER_PLAN_PRD_TDD.md` (`v3.0.1`): 헤더, §2.2 `FR-07` 표준 솔버명(`auto`, `fem_3d`, `hidenn_td`, `hidenn_pcg` + 별칭/`kratos_only`), §4.5 `S06~S08` 6종 솔버 실측·분리 컬러바 수치, §5 저장소 구조(18개 테스트 모듈 및 신규 코어 모듈), §8.1 `13/13 Done` 요약·후속 선택 확장 목록, §8.2 `v3.0.1` 누적 로그.
  - `README.md`: 테스트 수(`108 passed: CPU 99 + Kratos 9`), `v3.0.0` 확장 API 예제 블록, 문서 버전(`v3.0.1`).
  - `AGENTS.md`: 기준 문서 버전(`v3.0.1`), 솔버 표준명/`effective_solver` 규칙, 회귀 기준선(`108`).
  - `dev_log/handoff_20261221.md`: 신규 인계 문서 작성(기존 `handoff_20261220.md` 보존).
- **단일 실행 전체 회귀 검증**: `uv run pytest` → **`108 passed in 60.03s`** (CPU **99** + Kratos **9**, 0 failed).
- **GitHub 푸시**: `origin/main` (`https://github.com/WonhoLee1/wht-hto.git`) 문서 동기화 커밋 푸시 완료.


## Turn 27 (2026-12-21) — 마스터플랜 `v3.1.0` 업데이트 (ESL 초월 Beyond-ESL 동적 수반법 로드맵 반영)

### 사용자 요청
- ESL(등가정하중법)의 이론적 한계($\mathbf{f}_{\text{ESL}}$ 고정으로 인한 $\partial\ddot{\mathbf{u}}/\partial\rho$·감쇠·공진 이동 민감도 누락)를 능가하는 3대 동적 위상최적화 기법(① 모달 과도 수반법 [가장 추천], ② 직접 과도 수반법, ③ 시공간 분리 PGD/INN-TD) 및 2-Stage 실무 운용 전략으로 마스터플랜 업데이트 요청.

### 수행 내용
- `docs/MASTER_PLAN_PRD_TDD.md` (`v3.0.1` → `v3.1.0`):
  - 헤더 버전, §1.2 2-Stage Beyond-ESL 전략, §2.2 `FR-14` 신설.
  - §4.1 `Layer 2` 아키텍처 다이어그램 확장(`Mode 1` Outer ESL / `Mode 2` Modal Transient Adjoint / `Mode 3/4` Direct Transient Adjoint & Space-Time PGD/INN-TD).
  - §4.2 `5.` 신설(3대 대안 비교표, 모달 과도 수반법 + Mode-Acceleration 정적 보정 수식, 2-Stage 실무 운용 전략).
  - §4.5 `D05` 벤치마크 계획 신설, §5 계획 파일 표기(`modal_transient_adjoint.py`, `direct_transient_adjoint.py`, `spacetime_pgd_solver.py`, `d05_beyond_esl_modal_adjoint.py`, `test_modal_transient_adjoint.py`).
  - §6 `Phase 5A/5B/5C` 로드맵 추가, §7 동적 수반법·체크포인팅·PGD 문헌 행 추가.
  - §8.1 `F-14~F-16` (`Planned`) 추가 및 §8.2 `v3.1.0` 누적 로그 추가(기존 `v0.1-proto`~`v3.0.1` 무변경 보존).
- `AGENTS.md`·`README.md`: 마스터플랜 버전 참조(`v3.1.0`) 동기화.
- 코드 수정 및 git commit/push 미수행(문서 업데이트 전용).
- 참고: 저장소 내 별도 "Layer 2 포스터" 파일이 없으므로 마스터플랜 내 Layer 2 아키텍처 다이어그램에 반영함.


## Turn 28 (2026-12-21) — Gemini 공유 링크(`rETHzfm4T3er`) 참조 시도

### 사용자 요청
- 수정된 최초 마스터 플랜 참고 요청: `https://share.gemini.google/rETHzfm4T3er`

### 수행 내용 및 결과
- `urllib`로 `https://share.gemini.google/rETHzfm4T3er` 조회 시 HTTP 200으로 `https://gemini.google.com/share/291c9389ff4ffebf65160057c74b9ac0?skid=4aea92d8-ee7b-4dcd-ab4e-50714abd4849`에 리다이렉트되나, 응답 HTML(873,465 bytes)은 클라이언트 렌더링 SPA 셸(`Gemini - direct access to Google AI`)만 포함하고 있어 정적 HTTP 요청으로는 본문(`WHT-HTO`/`HiDeNN`/`Kratos`/`ESL`/`Modal`/`Adjoint` 0건, 한글 스니펫 0건, `AF_initDataCallback` 0건)을 읽을 수 없음.
- 사용자에게 본문 직접 붙여넣기, `.md`/파일 경로 제공, 또는 `/browser` 명령 사용을 안내함.


## Turn 29 (2026-12-21) — 다운로드 수정본 대조 정합 및 아키텍처 인포그래픽 복사·임베딩

### 사용자 요청
- `C:\Users\GOODMAN\Downloads\hidenn_dynto_masterplan_prd_tdd.md` 참고 대조.
- `C:\Users\GOODMAN\Downloads\Code_Generated_Image (4).png`를 `docs/master_plan_infographic.png`로 복사.

### 대조 결과 및 수행 내용
- **다운로드 수정본 대조**: `hidenn_dynto_masterplan_prd_tdd.md`는 `v1.5.0`/`v2.0.0` 초안을 기반으로 §4.1 Layer 2(`Dynamic Load Extraction (ESL) & Transient Adjoint`)와 §4.2 3항(`ESL 대안 및 2단계 동적 민감도 고도화 전략`) 2곳을 수정한 문서이며, 현재 `docs/MASTER_PLAN_PRD_TDD.md` (`v3.1.0`)가 해당 내용을 100% 초집합으로 포함하고 있음을 확인함.
- **인포그래픽 복사 & Git 예외 설정**: `Code_Generated_Image (4).png` → `docs/master_plan_infographic.png` 복사 완료(바이트 크기 일치) 및 `.gitignore`에 `!docs/master_plan_infographic.png` 예외 1줄 추가.
- **`docs/MASTER_PLAN_PRD_TDD.md` 정합 업데이트**:
  - §4.1: `![WHT-HTO 마스터플랜 전체 아키텍처](master_plan_infographic.png)` 임베딩, `Layer 2` 헤더명 통일(`Dynamic Load Extraction (ESL) & Transient Adjoint`), `Layer 3` `solver_mode` 5대 솔버 모드(`hidenn_td`/`hidenn_pcg`/`hidenn_fem`/`fem_3d`/`kratos_only`/`hidenn_kratos_hybrid`) 최신 표준명 정합.
  - §5 `docs/` 트리에 `master_plan_infographic.png` 추가.
  - §8.2 `v3.1.0` 행에 ④ 대조·인포그래픽 임베딩 내역 추가(기존 `v0.1-proto`~`v3.0.1` 무변경 보존).
- **`README.md` §5**: `docs/master_plan_infographic.png` 안내 링크 1줄 추가.


## Turn 30 (2026-12-21) — 미진 내용 총정리 점검 보고

### 사용자 요청
- "자, 그럼 미진 내용은?"

### 점검 요약 (5대 카테고리)
1. **Phase 5 Beyond-ESL 동적 수반 최적화 (`Planned` 3건, 핵심 미구현)**: `F-14` `Modal Transient Adjoint`(+Mode-Acceleration 정적 보정, `D05`), `F-15` `Direct Transient Adjoint`(+Binomial Checkpointing), `F-16` `Space-Time PGD / INN-TD`.
2. **Phase 3~4 선택 확장 / 스캐폴드 잔여 (6건)**: `hidenn_fem_solver.py`(`NotImplementedError`), `ipopt_optimizer.py`(`HAS_IPOPT` 플래그만), `modal_cms.py`(전체 3D `eigsh` 래퍼만), `modal_1d_td.py`(1D 외팔보 상한 `eigh`만), `rom_inn_surrogate.py`(`LinearSuperpositionEvaluator`만), `vtk_stl_exporter.py`(VTK만, STL 미구현) + Kratos 1-step 자동 Polish 미연결.
3. **벤치마크 정확도 미진 항목**: `hidenn_td (INN=ON)`의 `S07 PR`(`91.61% / IoU 56.6%`)·`S08 Michell`(`IoU 79.7%`), `hidenn_pcg (use_chidenn=True)`의 `S07 PP/PR`(`149.45%` / `57.52%`). (`hidenn_pcg C=OFF`는 전 케이스 `0.00% / 100.0%`.)
4. **하드웨어·실측 미진 항목**: NVIDIA CUDA GPU `@pytest.mark.cuda` 및 CPU↔CUDA `< 1e-5` 패리티 실측, 실제 MuJoCo XML 런타임 직접 연동 스크립트.
5. **저장소 위생·문서 잔여**: `v3.1.0` 문서 5건 + `docs/master_plan_infographic.png` 미커밋/미푸시, 미수정 기존 파일 Ruff 경고 79건, `docs/ADR/`(`ADR-001~003`) 미생성.


## Turn 31 (2026-12-21) — Beyond-ESL 상세 이론·코드 개발 계획서 신설 및 마스터플랜 `v3.1.1` 반영

### 사용자 요청
- "beyond ESL 관련 이론적 배경 및 코드 개발 계획 md 수립 후 마스터 플랜 반영."

### 수행 내용
- **`docs/BEYOND_ESL_THEORY_AND_DEV_PLAN.md` (`v1.0.0`) 신규 작성 (8개 장)**:
  1. ESLM의 수학적 한계(Stolpe 2014/2018 KKT 비일치 증명 요약) 및 기존 `v3.0.0` 재사용 자산 정리.
  2. Beyond-ESL 3대 기법 정량 비교 및 2-Stage 실무 운용 전략(`Outer ESL` → `Modal Transient Adjoint` Warm-Start → Kratos `10.4.4` Implicit Dynamic).
  3. Phase 5A(`Modal Transient Adjoint`) 완전 수학 정식화: Pedersen(2000) 고유치 & Newmark-$\beta$, 15기저 Mode-Acceleration 고속화, 3종 동적 목적/제약, 일관 이산 수반(`analytic`/`jax`/`warp` 3종 시간 역전파 + 절단 고유공간 라그랑주 수반 + COM 이동 관성 민감도 합산).
  4. Phase 5B(`Direct Transient Adjoint` + Revolve Binomial Checkpointing).
  5. Phase 5C(`Space-Time PGD / INN-TD` + `Time-Slab PGD`).
  6. 코드 아키텍처, 데이터클래스(`ModalTransientAdjointConfig`, `ModalTransientAdjointResult`), 마일스톤(`M5A-1~M5C-1`), 정량 Exit Gate 및 연산량/메모리 예산 추정.
  7. 수치적 함정(중복/교차 고유치, Pedersen 접합점, 모드 절단, 감쇠 일관성, Windows CPU/CUDA FP64 계약) 방어 체크리스트.
  8. 검증된 참고 문헌 11편(추측 DOI 없음).
- **`docs/MASTER_PLAN_PRD_TDD.md` (`v3.1.0` → `v3.1.1`)**: 헤더, §4.2 5항 링크, §5 `docs/` 트리, §6 `Phase 5A/5B/5C` 세부 마일스톤(`M5A-1~M5C-1`), §8.1 `F-14~F-16` 및 상태 요약, §8.2 `v3.1.1` 누적 로그 추가.
- **`AGENTS.md`·`README.md`**: 마스터플랜 버전(`v3.1.1`) 및 신규 문서 링크 동기화.
- 코드 수정 및 git commit/push 미수행.


## Turn 32 (2026-12-21) — Transformer 도입 필요성 질의 응답

### 사용자 요청
- "transformer 같은게 사용될 필요는 없는거지?"

### 답변 요약
- **결론**: WHT-HTO의 핵심 정적·동적 위상최적화 및 Beyond-ESL 수반 엔진에는 **Transformer가 필요 없음**.
- 코어 물리·수반 솔버(`hidenn_pcg`, `C-HiDeNN-TD`, `Modal Transient Adjoint` Warp/JAX AD)는 **Data-Free**로 지배방정식·강한 경계조건·정확한 수반 민감도(`< 1e-5`)·연결성/안전율을 직접 만족.
- Transformer는 대량 학습 데이터가 필요하고 OOD 하중/경계조건에서 평형 위반·단절·응력 과소추정 위험이 커서 단독 엔진으로 부적합(마스터플랜 §3 Level 3 금지 원칙과 동일).
- 선택적 보조 용도로만 **대규모 모션 뱅크(수백~수천 건) 기반 Warm-Start 초기해($\rho_0$) 인코더** 또는 **비선형/접촉 파라메트릭 사전 스크리닝(FNO/Transolver)**에 한정해 활용 가능(단, 물리 최적화 + Kratos 검증 필수).


## Turn 33 (2026-12-21) — Beyond-ESL Phase 5A(`Modal`) & 5B(`Direct`) 병렬 구현·전수 검수·`D05` Kratos 검증·`v3.2.0` 자동 커밋/푸시

### 수행 내용
- **선행 커밋/푸시**: `7ac22b7` (`v3.1.1` 문서 7종 + `docs/master_plan_infographic.png` → `origin/main`).
- **병렬 서브에이전트 구현 + 전수 인스펙션 (`read_file` 라인 단위 검증, 난수/더미 0건)**:
  - `src/wht_hto/dynamics/modal_transient_adjoint.py` + `tests/test_modal_transient_adjoint.py` (`F-14`, `12 passed, 1 CUDA skipped`): 3종 FP64 백엔드(`analytic`/`jax.lax.scan`/`warp wp.Tape()`) 패리티 `< 2.2e-14`, 18기저 RBE+D'Alembert 분리 오차 `2.84e-16`, Mode-Acceleration 준정적 오차 `5.96e-13`, 중복 고유치 Daleckii-Krein 극한 수반항(`6.68e-8`), 4종 목적·COM 이동 관성 FD `< 2.2e-6`, `DesignProblem.check_gradients(dynamic_method="modal_adjoint")` `< 1e-5`.
  - `src/wht_hto/dynamics/direct_transient_adjoint.py` + `tests/test_direct_transient_adjoint.py` (`F-15`, `12 passed`): Griewank-Walther `revolve_schedule` DP 최적, 단일 `splu(K_eff)` 공용, 체크포인팅(`4/30`) 상대오차 `0.000e+00`, `memory_saved_ratio=86.7%`, 6종 전수 FD `<= 4.79e-6`, `Modal(106/108)` vs `Direct` 교차검증 `9.51e-9 ~ 4.69e-7`.
- **공개 API & `DesignProblem` 통합**:
  - `src/wht_hto/dynamics/__init__.py`, `src/wht_hto/__init__.py`, `src/wht_hto/api.py` (`dynamic_method="esl"|"modal_adjoint"|"direct_adjoint"`, `two_stage_esl_warmstart`, Stage 1 비율 `0.55` 및 Stage 2 `beta_stage=8.0` 유지, `optimizer="oc"` 자동 `nlopt_ccsaq` 승격, `check_gradients` 확장).
- **`D05` 공정 Ablation & Kratos `10.4.4` Bossak 검증 (`d05_beyond_esl_modal_adjoint.py`)**:
  - Case 1 (공진 근접 235 Hz · `f1>=283 Hz`, 공통 S1 ESL-20 → `+18회 nlopt_mma, beta=8.0`): `Outer ESL` (`t=4.19s, U_mean=24.70, U_peak=123.29, Kr f1=327.75 Hz, Kr u=0.0852 mm, Kr P99=4.300 MPa, DAF=1.0603, Conn=OK`) vs `Modal Adjoint` (`t=8.22s, U_mean=24.33 [+1.51%], U_peak=120.79 [+2.03%], Kr f1=330.29 Hz, Kr u=0.0858 mm [-0.70%], Kr P99=4.280 MPa [+0.47%], DAF=1.0549, Conn=OK`).
  - Case 2 (`leg_jump_landing_70kg.csv`, 15 ms·11g 급충격): `Outer ESL` (`t=2.09s, U_mean=2.52, U_peak=31.21, Kr f1=266.77 Hz, Kr u=0.0773 mm, Kr P99=2.838 MPa, DAF=1.0292, Conn=OK`) vs `Modal Adjoint` (`t=7.67s, U_mean=2.52 [+0.04%], U_peak=31.21 [0.00%], Kr f1=267.59 Hz, Kr u=0.0772 mm [+0.13%], Kr P99=2.835 MPa [+0.11%], DAF=1.0290, Conn=OK`).
  - 1차 무제약 실행에서 발견된 `Dynamic Isolation`(공진 회피 제약 없이 강성을 끊어 `f1→64 Hz`로 떨어뜨리는 현상)은 `D05` HTML 주의사항으로 정직하게 기록.
- **HTML 포털·문서**: `examples/benchmark_guides.py` `D05` 추가(총 **15 HTML**, `imgs=35, hrefs=127, broken=0, bom=0`), `docs/MASTER_PLAN_PRD_TDD.md` `v3.2.0` (`15/16 Done`, `F-16 Planned`), `AGENTS.md`, `README.md` 갱신.


## Turn 34 (2026-12-21) — Phase 5C(`F-16` `Space-Time PGD`), 수밀 CAD STL 내보내기, Kratos 1-Step 자동 Polish 폐루프 구현·검증 (`v3.3.0`)

### 사용자 요청
- "네 진행합니다." (이전 턴 잔여 1순위 `F-16` + 2순위 `STL`·Kratos 1-step Polish 착수 승인)

### 수행 내용
- **1순위 `F-16` Phase 5C (`src/wht_hto/dynamics/spacetime_pgd_solver.py`)**:
  - `SeparatedMassOperator3D`, `build_separated_mass_operator()`(비음수 `rho_max` 정규화 CP-HALS로 `tonne/mm^3` `~1e-9` 스케일 문제 해결), `mass_bilinear_3x3()`, `decompose_spacetime_load()`, `decompose_dense_spacetime_load()`, `SpaceTimePGDConfig`, `SpaceTimeSlabResult`, `SpaceTimePGDSolution`, `solve_spacetime_pgd_slab()`, `solve_spacetime_pgd_3d()`.
  - 3D 전역 `K`/`M` 조립 없이 `CHiDeNNTDSolver3D`(`use_chidenn=False/True`)·`MorphedGrid1D` 연계, SPD `K + sigma_m M` 1D ALS + 1-DOF 시간 모드 갱신 + 결합 Newmark-$\beta$ + `Time-Slab PGD` 무손실 초기조건 전달.
  - 실측: `6×2×2` 단일 슬랩 `M=1` `20.75%`→`M=10` **`1.290e-04`** (팁 변위 `8.705e-03`, `0.567 s`), 4-슬랩 급충격 **`1.153e-04`** (팁 변위 `1.475e-03`, 경계 점프 `0.0`, `0.645 s`), `12×4×4` `10,001` 스텝 **`3,773.4 KB (3.68 MB) vs 74.4 MB` (`20.2×` 압축, `1.230 s`)**.
- **2순위 A 수밀 CAD STL 내보내기 (`src/wht_hto/visualization/vtk_stl_exporter.py`, `api.py`)**:
  - `extract_voxel_surface_mesh()`(6방향 외향 와인딩 + 희소 인접행렬 기반 Taubin 1995 체적보존 평활화), `export_structured_stl()`(IEEE Binary / UTF-8 ASCII), `OptimizationResult.export_stl()`.
  - 실측: `smooth_iters=0` 부호체적 상대오차 **`0.000e+00`**(100% 수밀·외향 법선), Taubin `smooth_iters=2` **`3.745e-03` (`0.375%`)**.
- **2순위 B Kratos 1-Step 자동 Polish 폐루프 (`src/wht_hto/kratos_adapter/kratos_opt_runner.py`, `api.py`)**:
  - `run_kratos_only_case(..., init_rho_3d, beta_init)` 하위호환 확장, `run_kratos_polish_step()`, `DesignProblem.polish_with_kratos()`(`SurrogateGapReport.requires_kratos_polish` 자동 분기, `len(audit_checks)==5` 보존).
- **검증 및 문서 갱신**:
  - 신규 테스트 `tests/test_spacetime_pgd.py`(5건) + `tests/test_stl_and_kratos_polish.py`(2건) 작성 및 수정(초기 테스트 버그: `rho_mass`→`rho_mat`, `mesh.assemble_K(np.ones(...), penal=1.0)`, `n_iter=20` 수렴 시작점).
  - 단일 실행 `uv run pytest -v`: **`139 passed, 1 skipped in 74.58s`** (22개 테스트 모듈, 실패 0건).
  - `uv run ruff check` 신규/수정 파일 및 `api.py` (`E4,E7,E9,F`): **`All checks passed!`**.
  - 문서 갱신: `docs/MASTER_PLAN_PRD_TDD.md` **`v3.3.0`** (**16/16 `Done`**), `docs/BEYOND_ESL_THEORY_AND_DEV_PLAN.md` (`M5C-1` 실측 반영), `AGENTS.md`, `README.md`.
  - Git commit/push 미수행(사용자 확인 대기).


## Turn 35 (2026-12-22) — `v3.3.0` 변경사항 `git commit` 및 `git push` 완료

### 사용자 요청
- "네" (`v3.3.0` 커밋·푸시 승인)

### 수행 내용
- 13개 변경·신규 파일(`F-16` Phase 5C `Space-Time PGD`, 수밀 CAD STL 내보내기, Kratos 1-Step 자동 Polish 폐루프, 테스트 2모듈, 마스터플랜 `v3.3.0`·문서 5종) 스테이징 후 `main` 브랜치 커밋 및 `origin/main` 푸시 실행.


## Turn 36 (2026-12-22) — Track A(`S07/S08` 정확도 보강) · Track B(선택 스캐폴드 5종) · Track C(`docs/ADR/` + 전 저장소 Ruff `0`) 일괄 완료 (`v3.4.0`)

### 사용자 요청
- "모두 진행" (Track A · B · C 전량 착수)

### 수행 내용
- **Track A (`S07/S08` 솔버 정확도 보강)**:
  - `src/wht_hto/solvers/chidenn_td_solver.py`: `block_diag_stiffness()`(`3×3` Nodal Block-Jacobi PCG 전처리기), `solve_pure_pgd_als(..., inn_enhanced=True)` 결정론적 직교 시드(`m=1..3`) + 2-pass Top-6 Back-Fitting(변분 단조 가드 유지).
  - `src/wht_hto/api.py`: `chidenn_p1_finish: bool = False` (`p=2→1` 전환), `use_chidenn=True` PCG 예산 상향(`300/500`, `tol=1e-5`).
  - `18×3×6` 브릿지 실측: `PP` `pcg_c1` `2192.28%→86.00%`(`IoU 75.4%→83.9%`), `td_inn_on` `10.26% / IoU=94.9%`; `PR` `td_inn_on` `17.62% / IoU=78.7%`, `pcg_c1` `965.41%→863.01%`(얇은 롤러 지점에서는 `pcg C=OFF` `0.00%/100.0%` 권장).
- **Track B (선택 확장 스캐폴드 5/5 실구현)**:
  - `hidenn_fem_solver.py`: 비정형 Tet4/Hex8 `HiDeNNFEMSolver3D` + JAX FP64 r-adaptivity `dC/dX` (Hex8 FD `1.24e-9~6.14e-8`).
  - `ipopt_optimizer.py`: `IPOPTOptimizer` (`cyipopt` + SciPy `SLSQP` 폴백, 2제약 정확해 `< 1e-4`).
  - `modal_cms.py`: 진성 Craig-Bampton CMS (`build_craig_bampton_cms`, `ratio=4.15×, max_freq_err=1.28e-4`).
  - `modal_1d_td.py`: 3D 분리형 PGD-LOBPCG 고유치 해석 (`solve_3d_separated_td_eigenmodes`, `f1=547.33 vs 547.05 Hz, err=5.23e-4, 0.510s`).
  - `rom_inn_surrogate.py`: `PODReducedOrderModel` + `INNTDParametricSurrogate` (2D 매듭 Kronecker-delta `< 1e-12`, 민감도 `< 1e-5`).
- **Track C (`docs/ADR/` + 전 저장소 Ruff `73 → 0`)**:
  - `docs/ADR/ADR-001~003.md` 신설.
  - `uv run ruff check --fix` 및 `api.py` `B023`/`PLC0206`/`RUF046`, 4개 백엔드 `BLE001`, `config.py` `SIM102`/`TRY004`, `locomotion_profiles.py` `PERF102`, `pgd_accuracy_limit_demo.py` `RUF046`, `test_code_review_hardening.py` `RUF059` 수정 → **`All checks passed!`** (`0` errors).
- **검증 및 문서**:
  - `tests/test_phase3_extensions.py` 6건 신설 → 단일 실행 `uv run pytest -v`: **`145 passed, 1 skipped in 117.83s`** (23개 테스트 모듈).
  - `docs/MASTER_PLAN_PRD_TDD.md` **`v3.4.0`**, `AGENTS.md`, `README.md` 갱신.


## Turn 37 (2026-12-22) — `pasteljet` · 3D 실제 축 길이비 · 이중 원통 허브 로봇 링크 · 신규 `S09`/`D06`/`D07` 및 Option 2 고해상도 업그레이드 완료 (`v3.5.0`)

### 사용자 요청
- 예제 포털 3D 형상을 단순 빔 대신 양끝 원통 실린더 허브 연결 구조(로봇 프레임 형상)로 구성, 요소 밀도 상향, `pasteljet` 컬러맵 및 3D 실제 물리 축 길이비 적용, 신규 예제 추가, Option 2("2번") 선택으로 기존 예제 고해상도 재실행 및 `D03~D05` 이중 원통 허브 전환.

### 수행 내용
- **시각화·형상 공통 업그레이드**:
  - `solid_voxel_plot.py` · `benchmark_dashboard.py`: 7스톱 `pasteljet` 기본 컬러맵 등록 및 `ax.set_box_aspect((Lx, Ly, Lz))` 전역 강제.
  - `voxel_sdf.py` · `api.py`: `RobotHubLinkGeometry` 및 `DesignProblem.from_robot_hub_link()`(Y축 원통 액추에이터 허브·관통 보어·비설계 베어링 슬리브) 추가.
- **신규 실증 3종**:
  - `S09` (`40×8×12` 허브, `14,391 DoF`): `hidenn_pcg IoU=100.0%`, `Kratos Polish C 355.7→303.6`, 수밀 STL `3,600 tris / ΔV 0.56%`, Track B `dC/dX FD=2.27e-10`.
  - `D06` (`16×6×6` + `20×6×6`): Smooth ST-PGD `6.13e-04`, 4-Slab 충격 `jump=4.17e-15`, `10,001` 스텝 `64.2×` 압축, CB CMS `14.79×`, 1D-TD `f1 err=0.126%`.
  - `D07` (`36×8×12` 허브, 70 kgf 점프 착지 3-Way): `DAF=1.0005`, ESL `u=0.1979 mm / f1=436.5 Hz`, `3/3 Conn=OK`, Beyond-ESL `min_freq_hz` 가드레일 필요성 재확인.
- **Option 2 고해상도 재실행 + `D03~D05` `32×8×12` 이중 원통 허브 전환**:
  - 배치 1(`QS 18×8×8`, `S01 16×8×8·48×12×12·24×8×8 TO`, `S02 28×8×10`, `S03 20×8×20`, `S04/S05/D01/D02 24×8×8`): 종료 코드 `0` (11m 02s). `S02` `oc=45.80/ccsaq=45.16/mma=44.96, 3/3 OK`, `S03` `SPCD eq=2.61e-13` (48회 예산 `PN 1.57→2.24 MPa`), `S05` `5/5 26-conn OK`·위반 `0`, `D01` `f1 +22.85%`, `D02` `f1 Gap 0.09%`.
  - `D04` (`32×8×12` 허브): `4/4 Conn=OK`, `Warm NLopt-8 2.88×`, `Warm PCG-6 1.71×`, Kratos `f1 Gap 0.44~1.10%` (표기 라벨 cosmetic 수정 반영).
  - `D05` (`32×8×12` 허브): Case 1 Hub B 단절 원인 수정(`f_exc=1.50×f1_init`, `dt=0.5 ms`, Hub B 모멘트 `120 N·m`, `f1>=1.15×f_exc`, 양 브랜치 `nlopt_ccsaq`, `kratos_steps=24`) 후 재실행(10m 29s) → **`4/4 Conn=OK`**, C1 `U_mean +0.10%, P99 +0.60%, f1 444.29→454.07 Hz`, C2 `U_mean +0.28%, P99 +0.59%, u +0.29%`.
  - `D03` (`32×8×12` 허브, 5종 CSV, `kratos_steps=20`, 16m 37s): **`10/10 Conn=OK`**, Kratos `f1 Gap 0.04~0.68%` (`walking dP99 -1.8%/du +1.9%/df1 +1.9%`, `running +0.1%/+0.2%/+0.0%`, `thigh -3.8%/-1.5%/-3.2%`, `ankle +0.4%/+0.1%/+2.2%`, `jump +0.1%/-0.3%/-0.9%`).
  - `S06` `pasteljet` 갱신 완료 (`S07/S08` 검증된 `v3.0.0` PNG 유지).
- **포털 · 테스트 · 정합성 검증**:
  - `examples/benchmark_guides.py` 동적 JSON 연동 및 18개 HTML 포털 재생성(미사용 변수/불필요 `int()` `ruff` 3건 정리).
  - `uv run ruff check src tests examples`: **`All checks passed!`** (`0` errors).
  - `uv run pytest -v`: **`148 passed, 1 skipped in 97.24s`** (18 HTML 자산/BOM 테스트 포함).
  - 전 저장소 `.py`/`.md`/`.json`/`.html` **`BOM_FILES: 0 []`**.
  - 문서 동기화: `docs/MASTER_PLAN_PRD_TDD.md` **`v3.5.0`**, `AGENTS.md`, `README.md` (`symmetry="1-pln-y"` 수정 포함).


## Turn 38 (2026-12-22) — `v3.4.0` + `v3.5.0` 변경사항 `git commit` 및 `git push` 완료

### 사용자 요청
- "네" (`v3.4.0` + `v3.5.0` 커밋·푸시 승인)

### 수행 내용
- 46개 수정 파일 및 7개 신규 파일(`docs/ADR/ADR-001~003.md`, `s09`, `d06`, `d07`, `tests/test_phase3_extensions.py`) 스테이징 후 `main` 브랜치 커밋 및 `origin/main` 푸시 실행.


## Turn 39 (2026-12-22) — `WHT-HTO Studio v4.0` 전면 개편 + Neon TO 알고리즘 감사(P0/P1) 수정 완료

### 사용자 요청
- `WHT-HTO Studio v4.0` 12대 요구사항 + P0/P1 전체 일괄 구현, HyperMesh 기본 마우스 프리셋, 분리형 파일 구조(No-Build ES Modules), TO 알고리즘 맹점 감사 및 수정 우선.

### 수행 내용
- **Neon TO 알고리즘 감사(`f0af634f-c105-4c9a-8e25-6300989e1415`) 및 P0/P1 수정**:
  - `manufacturing_filters.py`: Langelaar `(P, Q)` (`Q = P - log2(9)`) 무오버슈트 `am_overhang_forward_and_vjp`, smooth-min `single/split/radial_draw`·`symmetry`·`extrusion` 역전파 VJP.
  - `regularization.py`: `heaviside_project_with_eta_deriv` (`dρ̄/dη` 음함수 미분).
  - `responses.py`: `conservative=True` 보수 KS 상/하한, SPCD 자유도 분리 응력 수반, Le et al. `stress_scale_factor`.
  - `nlopt_optimizer.py`: `feas_tol` 편향 해소, `initial_step=0.18`, `inner_maxeval=3`, Bounded LRU 캐시, 단계적 `beta_hi` 연속화(`1→4` / `1→2.8→8` / `1→2.5→6.3→16`).
  - `native_oc_mma.py`: `oc_update_step(..., void_mask=...)`, `oc_update_projected_step` 브래킷 보강.
  - `esl_extractor.py`: `fixed_dofs` 전달, 양방향 부호 피크 `U_dyn` 내림차순 선정.
  - `api.py`·`kratos_opt_runner.py`: 공통 `H^T o S^T o P^T` 역순 pullback, `$C^\infty$` 아핀 바닥, 비설계 가능성 검증·초기 `x_init`, `Outer×Inner` ESL, `MAXDIM` NLopt 제약, `on_step`, `cancel_event`, `axis_scales` 연동, 최종 `f1_hz` `compute_structural_eigenmodes` 정합, `kratos_only` 동일 필터/바닥 정합.
- **`Studio v4.0` 백엔드 & 분리형 프론트엔드**:
  - `config.py`(`symmetry` 확장), `loadcases.py`(`axis_scales`), `examples_catalog.py`(`M08`·`fixed_points`·전 파라미터 연동), `app/server.py`(비동기 `/api/jobs`, SSE `/events`, `/cancel`, `/frame/{k}`, `/export/{stl,vtk,kratos}`, `/verify/kratos`, `load_mbd_csv` 업로드, 피크 보존 다운샘플링, `uint8 Base64` 프레임 압축).
  - `app/static/`(`index.html`, `style.css`, `js/{api,charts,viewer3d,main}.js`): HyperMesh 기본 마우스·코너 Triad·Light/Dark·정하중 기본·`n_iter=20` 제한 해제·3-그룹 제약 체크박스·프레임 슬라이더 재생·6축 힘/모멘트 상대 크기 그래프(행 편집 테이블 제외).
- **검증**:
  - `node --input-type=module --check` (4개 JS 모듈): `ALL JS OK`.
  - `uv run ruff check src tests examples app`: `All checks passed!`.
  - `uv run pytest -m "not cuda" -v`: **`161 passed, 1 deselected in 137.21s`**.
  - `BOM_FILES: 0 []`.
  - 라이브 `http://127.0.0.1:8000` 9개 엔드포인트 HTTP `200` 스모크 통과.
