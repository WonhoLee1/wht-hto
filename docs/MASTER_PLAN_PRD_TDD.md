# WHT-HTO 프레임워크 개발 마스터플랜 (PRD · TDD · 변경이력 통합 문서)

> **문서 성격**: 본 문서는 다물체 동역학(MBD) 기반 로봇 프레임의 초고속 동적 위상최적화(Dynamic Topology Optimization) 프레임워크 `WHT-HTO`의 마스터플랜(Master Plan), 제품 요구사항 정의서(PRD), 기술 설계서(TDD), 문헌 자기검증표, 그리고 기능 구현·변경·개선 이력 관리 대장(Living Document)을 통합한 단일 기준 문서(Single Source of Truth)입니다.
>
> **문서 버전**: ~~`v3.37.1 (v3.36.0–v3.37.0 독립 코드 리뷰 8건 전수 수정: CRITICAL 1 · MAJOR 3 · MINOR 3 · NIT 1)`~~ → ~~`v3.38.0 (로드맵 #5 Hex8 Q1M6 비적합 모드 & B-bar 잠김 해소 · 로드맵 #6 3D 선형 좌굴 해석 K+λK_G=0 및 Euler 좌굴 검증)`~~ → **`v3.39.0 (HiDeNN 5대 핵심 업그레이드: p-Multigrid · 1D 분리형 B-bar · n≥2 & 재료 인식 패치 클리핑 · Tet10/Q1M6/B-bar r-Adaptivity · 행렬-프리 일관질량/좌굴 + 해석적 1D MLS 도함수; 설계 기준선 v1.5.0)`** | **기준일**: **`2026-12-31`** | **대상 범위**: Windows/Linux 코드 기반(Python API / CLI / Studio v4.7) 프레임워크 구현 및 검증 통합 기준 문서

## 1. 배경, 개발 필요성 및 개발 원칙

### 1.1 프로젝트 배경 (Background)

로봇 매니퓰레이터, 휴머노이드 링크, 고속 이송 암(arm)과 같은 경량 로봇 프레임은 정적 자중보다 **고속 가감속·회전 시 발생하는 동적 관성력(병진 가속도, 원심력, 오일러 각가속도)과 모터 축 결합부의 시변 6자유도(6-DoF) 반력·토크**에 지배됩니다. 현재 개발 주체는 MuJoCo 등 다물체 동역학(MBD) 소프트웨어로부터 다음 두 가지 물리 데이터를 직접 추출·제공할 수 있는 환경에 있습니다.

1. 로봇 프레임의 모터 축 결합부(Actuator Joint Interface)에 작용하는 **시변 6-DoF 하중 프로파일** $(F_x, F_y, F_z, M_x, M_y, M_z)(t)$ 또는 **구속 변위 프로파일** $\mathbf{u}_b(t), \boldsymbol{\theta}_b(t)$ (로컬 또는 글로벌 좌표계)

2. 로봇 프레임의 **시변 강체 운동(Rigid-Body Motion) 프로파일** $(\mathbf{r}_G, \mathbf{v}_G, \mathbf{a}_G, \mathbf{R}, \boldsymbol{\omega}, \boldsymbol{\alpha})(t)$

그러나 기존 상용 CAE(Altair OptiStruct 등)나 범용 오픈소스 FEM(Kratos Multiphysics 등)만으로 동적 위상최적화를 수행하면 (1) MBD와 FEM 간 반복적 수동 데이터 변환, (2) 매 최적화 반복(iteration)마다 3D 대규모 선형시스템 $\mathbf{K}(\rho)\mathbf{u}=\mathbf{f}$ 및 고유치·과도 동해석을 재풀이하는 막대한 연산 시간, (3) 로봇의 작업 모션이 바뀔 때마다 처음부터 재최적화해야 하는 병목 때문에 실시간·반복 설계 탐색이 어렵습니다.

### 1.2 개발 필요성 및 핵심 전략 (Motivation & Hybrid Vision)

* **핵심 비전 — "Kratos / OptiStruct 급 기능을 HiDeNN으로 초고속 달성"**: 본 프레임워크의 궁극적 목표는 **Altair OptiStruct 수준의 목적함수·경계조건·제조 공정 제약조건과 Kratos Multiphysics 수준의 동적 구조해석 신뢰도를 유지하면서도, 최신 HiDeNN(`C-HiDeNN-TD`, `HiDeNN-FEM`, `INN-TD`) 기술로 연산 속도를 수십 배 이상 가속**하는 것입니다.

* **HiDeNN + Kratos 상호 보완 하이브리드 전략**: HiDeNN 계열 초고속 솔버가 단독으로 다루기 어려운 영역(비정형 복잡 형상, 정밀 3D 국부 응력·접촉·비선형 동역학, 최종 인증, 1-step 정밀 보정)은 **Kratos Multiphysics `10.4.4`(FEM)의 도움을 받는 하이브리드 구조**로 설계하며, 사용자가 원하면 Kratos 단독 모드(`kratos_only`)로 전체 해석·최적화를 수행해 1:1 비교 검증할 수 있도록 어댑터를 제공합니다.

* **동적 거동의 정합적 반영 — 2-Stage Beyond-ESL 전략 (Outer ESL + Modal Transient Adjoint)**: 단일 정적 피크 하중(Static Peak) 기반 위상최적화는 시간대별 하중 방향 전환, 관성력 분포, 동적 증폭(DAF) 및 공진 회피($f_1 \ge f_{\min}$)를 놓쳐 실제 모션에서 파손 위험이 큽니다. **1단계(다중 동작 고속 탐색)**에서는 설계 변경마다 고유모드와 $\mathbf{f}_{\text{ESL}}(\rho^{(k)})$을 재추출하는 **Outer ESL**을 기본 모드로 유지하되, ESL의 이론적 한계($\mathbf{f}_{\text{ESL}}$을 고정한 정적 민감도 계산으로 인한 $\partial\ddot{\mathbf{u}}/\partial\rho$·감쇠·공진 주파수 이동 민감도 누락)를 돌파하기 위해 **2단계(공진·급충격 지배 고속 로봇 프레임 정밀 최적화)** 모드로 **Warp/JAX 자동미분(AD) 기반 모달 과도 수반법(`Modal Transient Adjoint` + Mode-Acceleration 정적 보정 모드)**을 탑재하는 **2-Stage Beyond-ESL 전략**을 채택합니다.

### 1.3 개발 및 실행 환경 (Environment Specification — Windows Native 우선)

| 구분 | 표준 사양 / 스택 | 세부 구성 및 선택 옵션 | 
| ----- | ----- | ----- | 
| **운영체제 (OS)** | **Windows 10 / 11 (x86-64) 네이티브 필수** (Linux 호환) | 경로 처리(`pathlib`), DLL/휠 호환성, CLI 모두 Windows 기본 동작 보장 | 
| **Python 환경 관리** | **`uv`** (`uv venv`, `uv sync`, `pyproject.toml`, `uv.lock`) | Python `3.11+` 표준 가상환경 (NVIDIA Warp 1.20+ 및 Kratos 10.4.4 호환) | 
| **연산 디바이스 전환** | **Windows CPU / GPU 런타임 옵션 전환** (`device: "cpu" \| "cuda" \| "auto"`) | NVIDIA GPU 미탑재 시 `cpu` 자동 폴백 + Warp `@pytest.mark.cuda` 테스트 분리 유지 | 
| **희소 직접해 솔버** | **`Intel MKL PyPARDISO` (`mtype=2/-2/11`)** *(선택 그룹 `--extra pardiso`)* + **`SciPy SuperLU`** 자동 폴백 | `factorize_sparse(A, matrix_type=...)` 통합 래퍼: SPD(`mtype=2` `triu`), 대칭 부정치(`mtype=-2`), 비대칭(`mtype=11`); `mkl_rt` DLL 1회 캐싱(초기화 `126.5→0.05 ms`), `32×12×12` warm `17.5× vs SuperLU` | 
| **핵심 가속·AD 백엔드** | **NVIDIA Warp (`warp-lang`)** + **JAX (`jax`, `jaxlib`)** | • **Warp**: Windows 네이티브 CPU 및 CUDA GPU 커널·자동미분 주력 엔진  • **JAX**: 자동미분(AD)·벡터화(`vmap`/`jit`)·`C-HiDeNN-TD`/`INN-TD` 연산 및 Warp 상호운용(`wp.from_jax`/`wp.to_jax`) | 
| **공식 FEM 검증·기준 솔버** | **Kratos Multiphysics `10.4.4`** (PyPI 공식 휠) | `KratosMultiphysics==10.4.4`, `KratosStructuralMechanicsApplication==10.4.4`, `KratosOptimizationApplication==10.4.4`, `KratosLinearSolversApplication==10.4.4`, `KratosMappingApplication==10.4.4` | 
| **최적화 솔버** | **`NLopt` (`nlopt`: `LD_MMA`, `LD_CCSAQ`) 1차 표준** + `CyIPOPT` (`IPOPT`, 선택) + Warp/JAX 네이티브 `OC`/`MMA` + **Kratos `OptimizationApplication`** | Windows PyPI 공식 휠(`uv add nlopt`)로 검증된 C++ MMA/CCSAQ 우선 사용; 다중 비선형 제약 확장 시 IPOPT 선택 | 
| **메시·기하 I/O** | `meshio`, `gmsh`, `trimesh`, `pyvista` / `VTK`, Kratos `.mdpa` | 정형 H8 격자, 비정형 CAD/Mesh, Kratos MDPA 양방향 변환 | 
| **MBD 입력 어댑터** | `pandas`, `CSV` / `Parquet` / `HDF5` / `MuJoCo` 로더 | 로컬/글로벌 좌표계 변환 및 단위계 일관성 자동 검증 | 
| **시각화·리포트** | `matplotlib` (솔리드 3D 육면체 `Poly3DCollection`), `PyVista` (VTK) | 점(scatter) 방식 금지, 솔리드 요소 블럭 렌더링 기본 | 
| **테스트·품질관리** | `pytest`, `mypy`, `ruff`, `pydantic` | 단위 테스트(에너지/평형) + Kratos 모달/Implicit Dynamic 회귀 테스트 | 

### 1.4 개발 시 주의 사항 (Engineering Precautions)

1. **Windows 네이티브 GPU 백엔드 라우팅 (`Warp` vs `JAX`)**:

   * NVIDIA Warp (`warp-lang`)은 Windows 네이티브 PyPI 휠에서 CPU와 CUDA GPU 가속을 모두 공식 지원합니다(Turing `sm_75` 이상 GPU, 최신 드라이버/CUDA 12·13 휠 일치 확인 필요).

   * **JAX**는 Windows 네이티브에서 CPU가 기본이며 CUDA GPU 지원은 버전·플러그인 제약이 있을 수 있으므로, **`device="cuda"` 선택 시 Windows 네이티브 환경에서는 NVIDIA Warp CUDA 커널을 1차 GPU 가속기로 라우팅하고, JAX와는 메모리/배열 인터롭(`wp.from_jax`/`wp.to_jax`) 또는 CPU/GPU 자동 폴백으로 연동**하는 이중 백엔드 추상화 계층(`ComputeBackend`)을 반드시 둡니다.

2. **Kratos `10.4.4` 데이터 동기화 및 단위계 일관성**:

   * `mm - N - MPa - tonne(10^3 kg) - s` 또는 `m - N - Pa - kg - s` 중 하나를 전역 표준으로 고정하고, HiDeNN 내부 모델과 Kratos `.mdpa` / `ProjectParameters.json` 변환 시 단위·절점 번호(Kratos는 1-based indexing)·요소 연결 순서를 자동 검증해야 합니다.

3. **1D C-HiDeNN 경계 선형 완전성(Linear Completeness) 보존**:

   * 본 세션 검증에서 확인했듯, 경계 절점($x=0, L$)에서 컨볼루션 가중치를 단순 Kronecker-delta($W_{0,j}=\delta_{0,j}$)로 자르면 $\sum \phi_j x_j \neq x$가 되어 보가 인위적으로 과강성해집니다. 반드시 경계 3-절점 MLS 패치($\{0,1,2\}$, $\{n-3,n-2,n-1\}$)를 사용해 $p=2$ 다항식 완전성과 Kronecker-delta를 동시에 만족시켜야 합니다.

4. **비음수(Non-Negative) CP 밀도 분해 필수**:

   * `10,000:1` 고대비 밀도장에 비제약 CP-ALS를 적용하면 공극에 음강성이 누설되어 $\mathbf{K}(\rho)$의 양정치성(SPD)이 깨집니다. 반드시 비음수 HALS-CP($f_x, f_y, f_z \ge 0$) + 상수 $E_{\min}$ 바닥 항을 적용해야 합니다.

5. **OptiStruct 급 제조 공정 제약조건의 상호 배타 규칙 준수**:

   * Altair OptiStruct(`DTPL`)와 동일하게, Single Draw / Split Draw / Extrusion / AM Overhang 제약은 동일 설계 영역에 상호 배타적(1개만 선택)으로 검증해야 하며, **대칭(1/2/3-Plane, Cyclic Symmetry) 및 최소·최대 부재 치수(`MINDIM`/`MAXDIM`) 제약과는 자유롭게 조합 가능**하도록 설정 스키마(`pydantic`)에서 사전 검증합니다.

6. **저랭크 `-TD` 과소 반복 및 힌지 누락 경계**:

   * 본 세션의 Fine `48×12×12` 검증에서 `rank_rho=7, n_modes=6, n_iter=6, beta=3.5→6.0` 세팅은 하부 플랜지 1\~2요소 단절을 저랭크 CP가 '가짜 강성 브리지'로 덮어 `C01` 처짐 괴리(TD `8.56 mm` vs FEM `379.30 mm`)를 유발했습니다. 충분한 랭크(`rank_rho >= 12`, `n_modes >= 12`), 점진적 연속화, 그리고 **Kratos `10.4.4` 독립 검증 게이트**를 강제해야 합니다.

### 1.5 해서는 안 될 내용 (Prohibited Practices & Anti-Patterns)

| 금지 항목 (Do NOT) | 금지 사유 및 검증 근거 | 필수 대안 | 
| ----- | ----- | ----- | 
| **1. 모킹(Mocking) / 가짜 수치 생성 금지** | 솔버 미실행 추정 공식이나 하드코딩 수치로 응력/처짐/안전율을 출력하면 엔지니어링 검증 신뢰성이 완전히 무너짐. | 모든 지표는 실제 HiDeNN/Warp/JAX 또는 Kratos `10.4.4` 실행 결과에서만 산출하고, 미수렴/에러를 그대로 노출. | 
| **2. 저랭크 `-TD` 단독 최종 구조 인증 금지** | 저랭크 CP 분해와 1D Rayleigh-Ritz 고유치는 3D 국부 힌지·단절 모드를 과대평가함(`C01`: TD `326 Hz` vs FEM `23.3 Hz`). | `-TD`는 초고속 탐색 엔진으로 쓰고, 최종 인증은 Kratos `10.4.4` (Modal / Implicit Dynamic)으로 독립 검증. | 
| **3. Zero-Shot NN 출력의 무검증 채택 금지** | 위상최적화 매핑 $(\text{Load},\text{Motion}) \mapsto \rho^*$는 비볼록·불연속이므로 OOD 하중에서 단절·항복 초과 위험이 큼. | NN/INN 출력은 Warm-Start 초기해 $\rho_0$로만 사용하고, 반드시 물리 최적화 보정 및 Kratos 검증 수행. | 
| **4. ESL 1회 고정(Frozen ESL) 후 끝까지 최적화 금지** | 설계 $\rho$가 변하면 $\mathbf{K}(\rho), \mathbf{M}(\rho), \omega_k$가 변하므로 초기 ESL은 후반부에 부정확해짐. | Outer ESL 루프에서 주기적으로 현재 설계 $\rho^{(k)}$ 기준 고유모드 및 $\mathbf{f}_{\text{ESL}}(\rho^{(k)})$ 재추출. | 
| **5. 점(Scatter) 기반 3D 형상 시각화 금지** | 고해상도 격자에서 점군은 단절·내부 공동·응력 집중 경로 판독이 어려움(사용자 직접 지적). | 노출 외곽면 솔리드 3D 육면체 블럭(`Poly3DCollection` + 방향성 음영) 및 VTK/PyVista 렌더링 강제. | 
| **6. OS 하드코딩(Linux 전용 쉘/경로) 금지** | Windows 네이티브 실행이 필수 요구사항이므로 `fork`, `/tmp` 하드코딩, POSIX 전용 명령어 사용 불가. | `pathlib`, `tempfile`, `uv` 기반 크로스플랫폼 Python API와 Windows 네이티브 Warp/Kratos 휠만 사용. | 

## 2. 제품 요구사항 정의서 (PRD: Product Requirements Document)

### 2.1 목표 사용자 및 사용 방식

* **타겟 사용자**: 로봇 기구/구조 설계 엔지니어, CAE/위상최적화 연구자 (Windows 워크스테이션 및 Linux 서버 환경).

* **1차 제공 형태**: **코드 기반 Python 프레임워크 (`uv` 관리 패키지 + Python API + YAML/JSON Config + CLI)**.

### 2.2 핵심 기능 요구사항 (Functional Requirements)

| ID | 모듈 영역 | 요구사항 상세 | 우선순위 | 검증 기준 (Acceptance Criteria) | 
| ----- | ----- | ----- | ----- | ----- | 
| **FR-01** | **요소 모델 입력** | 코드 기반으로 3D 정형 격자(H8) 또는 비정형 메시(`.msh`, `.vtk`, `.mdpa`, `.inp`)와 설계/비설계 영역(모터 허브 등), 물성치($E, \nu, \rho, \sigma_y$)를 정의. | P0 | 정형/비정형 메시 로딩 및 Kratos `.mdpa` 양방향 변환 무손실 통과. | 
| **FR-02** | **MBD 6-DoF 하중·모션 입력** | 모터 축 결합부 시변 6-DoF 하중 $(F_x, F_y, F_z, M_x, M_y, M_z)(t)$과 강체 운동 $(\mathbf{a}_G, \boldsymbol{\omega}, \boldsymbol{\alpha}, \mathbf{R})(t)$을 입력받고 **로컬↔글로벌 좌표계 변환** 자동 수행. | P0 | 좌표 변환 전후 벡터 노름 및 모멘트 평형 오차 `< 1e-12`. | 
| **FR-03** | **변위 프로파일(SPCD) 입력** | 하중 대신(또는 병행하여) 모터 축 결합부의 **시변 변위/회전 프로파일** $\mathbf{u}_b(t), \boldsymbol{\theta}_b(t)$ 입력 시 강한 EBC(Kronecker-delta) 및 동적 유효하중으로 처리. | P0 | 구속 절점 변위 오차 `= 0`, Kratos SPCD 해석과 반력 일치 (`< 1e-6`). | 
| **FR-04** | **동적 관성력 & Inertia Relief** | 강체 모션으로부터 요소별 D'Alembert 관성력(병진·원심·오일러·중력)을 체적력으로 인가하고, Free-Free 프레임에는 **관성 완화(Inertia Relief)** 지원. | P0 | 자유낙하/순수회전 해석해 및 Kratos 기준해 대비 평형 오차 `< 1e-10`. | 
| **FR-05** | **시변 하중 추출 & 멀티로드 TO** | 시계열 동적 응답에서 동적 변형에너지 피크·방향 엔벨로프·클러스터링으로 핵심 시점 $\{t_1^*, \dots, t_S^*\}$의 ESL을 추출해 **멀티로드 컨디션 TO** 수행. | P0 | 다중 ESL 가중/KS Min-Max 목적함수 단조 수렴 확인. | 
| **FR-06** | **다중 동작(Multi-Motion) 통합 TO** | 여러 로봇 동작 시나리오 $\{ \mathcal{M}_1, \dots, \mathcal{M}_K \}$ 동시 입력 시 전 동작을 만족하는 **단일 통합 최적 구조** 도출. | P1 | 단일 동작 특화 형상 대비 전 동작 Worst-case 응력/처짐 개선 입증. | 
| **FR-07** | **선택형 솔버 & 하이브리드 모드** | `solver_mode` 표준명 **`auto`** (`resolve_smart_solver_plan` **이원 Smart Auto-Router (`v3.30.0`)**: CPU `PyPARDISO` 활성 시 **`< 50,000 DoF`**, `SuperLU`/CUDA 시 **`< 6,000 DoF`**에서 `fem_3d`, 이상에서 **`hidenn_pcg` + `use_pc_rb=True`** [진성 `0 B 3D K`, `assemble_K` 0회]; Multi-RHS/Free-Free/Beyond-ESL/NLopt은 `fem_3d` + `PyPARDISO mtype=2`), **`preconditioner="auto"\|"block_jacobi"\|"gmg"`** (`16k` CPU / `10k` CUDA 짝수 격자·종횡비 `≤8`·하중 `<10` 시 `GMG` 자동 활성화, 멀티로드 공유), **`use_itd_bc: bool \| None = None`** (CAD 서브셀·비평면 롤러·SPCD 자동 감지), `fem_3d`, `hidenn_td` (`pgd_preset` 3단 · `v3.29.0` 캐시/Warm-Start · `S05 ≥42k` 안내), `hidenn_pcg` (`use_chidenn`, `use_pc_rb`, 진성 행렬-프리 `f1_hz` 역반복), 구 별칭 자동 매핑, **`kratos_only`**, **`hidenn_kratos_hybrid`** 지원. | P0 | 동일 벤치마크에서 모드별 `C_final`, `C_Kratos` 오차, `IoU`, 소요 시간, `direct_backend`, `auto_crossover_dof` 자동 비교 리포트 출력. | 
| **FR-08** | **동적 ESL 재추출 루프** | 설계 $\rho^{(k)}$ 변동에 따라 고유모드($f_1 \dots f_m$) 및 과도 동적 응답을 재계산해 $\mathbf{f}_{\text{ESL}}(\rho^{(k)})$를 주기적으로 갱신. | P0 | Outer ESL 루프 2회 이상 갱신 시 ESL 수렴 오차 `< 5%` 및 Kratos 검증 $f_1 \ge f_{\min}$. | 
| **FR-09** | **모션·하중 변경 시 초고속 재최적화** | 고정 모델에서 새 모션·하중 입력 시 Warm-Start + Warp/JAX `C-HiDeNN-TD`/`INN-TD`로 Cold Kratos FEM 대비 수십 배 빠르게 새 위상 도출(타당성 범위 내). | P1 | Cold Kratos 대비 `>= 10×` 가속 + Kratos 독립 검증 오차 `< 10%`. | 
| **FR-10** | **성능 재검토 & 정적 vs 동적 실증** | 초기 vs 최적 형상의 전 모션 구간 응력($\sigma_{\text{vM}}$ P99/Max), 변형률($\varepsilon_{\text{eq}}$), 변위, $f_1$, 체적 변화를 리포트하고, **단일 정적 피크 TO vs 동적 ESL TO**의 실 모션 성능 비교 실증 제공. | P0 | Kratos Implicit Dynamic 기준 동적 ESL TO의 피크 동적 응력·에너지 우월성 정량 입증. | 
| **FR-11** | **OptiStruct 급 목적함수·제약·BC** | Compliance(단일/다중/KS), Mass/Volume, Eigenfrequency(Max-Min), FRF, Stress(P-norm/KS), Displacement 목적·제약 및 SPC, SPCD, RBE2/RBE3, Pressure, Symmetry BC 지원. | P0 | 각 목적함수·제약조건의 유한차분(FD) 대비 해석적/AD 민감도 오차 `< 1e-5`. | 
| **FR-12** | **OptiStruct 급 제조 공정 제약조건** | 최소/최대 부재 치수(`MINDIM`/`MAXDIM`), 주조 이형 방향(`Single`/`Split`/`Radial Draw`), 압출(`Extrusion`), 적층제조 오버행(`Overhang Angle`), 대칭/패턴 반복(`1/2/3-Plane`, `Cyclic Symmetry`), 비설계 영역(`Frozen`) 지원. | P0 | 각 공정 제약 적용 후 단면 검사·언더컷 검사·오버행 각도 검사·대칭성 오차 `< 1e-4` 통과. | 
| **FR-13** | **Kratos 10.4.4 동해석 검증·어댑팅** | Kratos `10.4.4`의 **모달 기반 동해석(Eigenvalue + Modal Superposition)**, **Implicit Dynamic(Bossak / Newmark-**$\beta$**)**, 내장 **`OptimizationApplication`** 어댑터 제공. | P0 | Windows `uv` 환경에서 Kratos `10.4.4` 모달·Implicit Dynamic·단독 TO 파이프라인 무오류 실행. | 
| **FR-14** | **ESL 초월 정밀 동적 수반 최적화 (Beyond-ESL)** | Outer ESL(1단계 고속 탐색)에 더해 `dynamic_method="modal_adjoint"`(Warp/JAX AD 기반 모달 Newmark-$\beta$ 전 구간 역전파 + Mode-Acceleration 정적 보정 모드)을 2단계 정밀 모드로 제공하고, 후속 확장으로 `direct_adjoint`(체크포인팅) 및 `spacetime_pgd`(시공간 분리 PGD/INN-TD) 지원. | P1 | 공진·급충격 문제에서 동적 수반 민감도 FD 상대오차 `< 1e-5` 달성 및 Kratos `10.4.4` Implicit Dynamic 기준 Outer ESL 대비 피크 동적 변형에너지·응력 개선 입증. |
| **FR-15** | **Kratos-native 동적 해석·최적화 옵션 (Phase K, `Planned`)** | HiDeNN을 경유하지 않고 Kratos `10.4.4`가 직접 수행하는 옵션을 Studio·API에 추가: ① `solver_mode="kratos_only"` (Kratos 단독 정적 SIMP TO, `run_kratos_only_case`), ② `dynamic_method="kratos_implicit"` (Kratos Eigenvalue + Implicit Dynamic Bossak/Newmark-$\beta$로 MBD 과도응답→ESL 추출→멀티 ESL Kratos-only TO Outer 루프). 상세 계획: [`dev_log/plan_kratos_dynamic_option_20261223.md`](../dev_log/plan_kratos_dynamic_option_20261223.md). | P1 | K1: Studio `kratos_only` 실행 + S06~S08 등가성(`IoU=100%`)·서버 계약 테스트; K2: Kratos 변위 스냅샷 피크 정합 `< 1e-10`, ESL 평형 `< 1e-10`, D02/D03 1케이스 실측 재현 + `@pytest.mark.kratos` 통과. |
| **FR-16** | **HiDeNN/INN-TD 사전학습·FE 추론 검증 스위트 & 확장 트랙 (Stage 0, `Done`)** | TO 진입 전 ~~16대(`H01~H16`)~~ → **17대(`H01~H17`)** 대표 FE·TO 벤치마크로 `Track FEM`(기준 정답선) 대비 **`Track A`/`Track A+ITD`**(Direct HiDeNN), **`Track B`/`Track B+ITD`**(Data-Driven 1D/2D `INN-TD`), **`Track C`/`Track C+ITD`**(Data-Free `4D/5D A Priori`), ~~`Track D` / `Track E`~~ → **`+PC`**(`predict_and_correct_pcg`) / **`+RB`**(`fit_greedy_rb`, `OnTheFlyRBSpace`)를 검증하고 Dual-Gate 스코어카드(`주력 Go 14 · Cond 3 · No-Go 0` / `극한·대조 Go 4 · Cond 7 · No-Go 6`, ~~`34 HTML`~~ → **`60 HTML` 통합 포털**)를 자동 산출. 상세 계획: [`dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md`](../dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md). | P0 | Go 기준: 변위 $L_2\le 1\%$, $C\le 1\%$, $\sigma_{\text{vM}}$ P99 $\le 3\%$, $\cos(\nabla_\rho C)\ge 0.995$, $f_1\le 1\%$, ID $\le 1\%$ / $N_{\text{be}}\le 15$, TO `IoU>=90%` 및 Kratos 최종 검증 게이트 통과. |
| **FR-17** | **파라메트릭 하중·고정부 변화 TO 추론 및 고속 재최적화 검증 (`Stage T: T01~T06`, `Done`)** | 동일 설계 영역에서 **하중(각도·크기[응력제약]·굽힘/비틀림 비율·작용점 위치)·고정부(위치·구속 전환 `Pinned→Roller`)·2D 복합**이 바뀔 때 `Cold fem_3d` vs `Zero-Shot INN-TD (0회)` vs `Warm+PC+RB+ITD (K=8~18회)` vs `Cold PC+RB+ITD` 4-Way 비교로 위상 일치도(`IoU`)·강성(`C_Kratos`)·연결성(`Conn`)·가속비·손익분기 $N_{\text{be}}$를 **Kratos `10.4.4`**까지 검증. 상세 계획: [`dev_log/plan_stage_t_parametric_to_transfer_20261226.md`](../dev_log/plan_stage_t_parametric_to_transfer_20261226.md). | P0 | Dual Gate: `Zero-Shot`(**`Go 0 · Cond 0 · No-Go 6`**) / `Warm+PC+RB+ITD`(**`Go 2 · Cond 3 · No-Go 1`**), 전 6종 `Kratos 10.4.4`·26-연결 `OK` 검증, ~~`59 HTML`~~ → **`60 HTML`** 포털 통합(`cold_rb_to_vs_fem_guide.html` 포함). |

### 2.3 비기능 요구사항 (Non-Functional Requirements)

* **Windows CPU/GPU 무중단 전환**: `uv sync` 한 번으로 Windows 환경이 구성되며, GPU 미탑재 PC에서도 `device="cpu"`로 동일 스크립트가 동작해야 함.

* **재현성 및 감사 추적**: 모든 실행 결과 폴더에 `config_resolved.yaml`, `uv.lock` 해시, Kratos/Warp/JAX 버전, TD-vs-Kratos 괴리율 리포트 자동 저장.

## 3. 핵심 기술 타당성 검토: 하중·모션 변경 시 즉각 초고속 위상최적화

"한 번 정의된 모델 상태에서 하중·모션이 변경된 데이터를 제시하면 HiDeNN 기술로 즉각 초고속 위상최적화가 가능한가?"에 대한 물리적·이론적 타당성 판정은 다음과 같습니다.

| 시나리오 | 물리적·이론적 타당성 | 수학적 근거 및 한계 | 프레임워크 구현 전략 | 
| ----- | ----- | ----- | ----- | 
| **Level 1: 고정 형상에서 새 모션·하중의 순방향 동적 응답(변위·응력·에너지) 즉각 계산** | **완전 타당 (Exact / `ms` 급)** | 선형 탄성 PDE는 하중에 대해 선형 중첩(Linear Superposition)이 성립함. 6-DoF 단위 하중(6개) + 단위 강체 관성 기저(9개) 총 15개 기저해(또는 INN-TD 파라메트릭 연산자)로 임의의 시변 모션·하중 응답을 `1 ms` 이내 정확히 계산. | **필수 구현**: 초기/최종 형상 전 모션 시간 이력 응력·변형률 평가 및 ESL 추출 가속. | 
| **Level 2: 새 모션·하중 입력 시 Warm-Start + 고랭크 C-HiDeNN-TD (Warp/JAX GPU) 초고속 재최적화 (`수 초~수십 초`)** | **타당 (조건부 고신뢰)** | 기저 형상 뱅크에서 모션 특징 벡터로 초기해 $\rho_0$를 Zero-Shot 보간(`0.05 ms`)한 뒤, 3D 행렬 조립 없는 1D 분리 `C-HiDeNN-TD` (Warp GPU/CPU 가속, `R>=12, M>=12`)로 15\~25회 물리 최적화를 수행하면 Cold Kratos FEM 대비 `10~50×` 빠르면서 물리 평형 직접 만족. | **주력 구현 모드**: 빠른 설계 탐색의 표준 경로 + 종료 직후 **Kratos `10.4.4` 검증 게이트**(괴리율 초과 시 1-step Kratos 보정 자동 트리거). | 
| **Level 3: 반복 0회(Pure Zero-Shot) NN 추론만으로 최종 위상 형상 직접 출력** | **이론적 한계 존재 (단독 불가)** | 역매핑 $\mathcal{F}: (\mathbf{f}(t), \mathbf{a}(t)) \mapsto \rho^*$는 강한 비선형·비볼록·다중 국소해 문제로, OOD 하중에서 순수 NN 출력만으로 부재 연결성·공정 제약·항복 안전율을 보장할 수 없음. | **직접 출력 금지**: NN/INN은 오직 Level 2의 **Warm-Start 시드** 또는 **응답/민감도 가속기**로만 사용. | 

> **확정 아키텍처 방침 (Physics-Driven Iterative Acceleration)**: 본 프레임워크는 반복 없는 블랙박스 추론(Level 3)을 목표하지 않습니다. 물리 기반 최적화 반복 루프(전방 해석 · 민감도 계산 · ESL 재추출)는 생략하지 않고 정직하게 수행하되, 매 반복(iteration)의 연산 자체를 `C-HiDeNN-TD` / `HiDeNN-FEM` / `INN-TD` (Warp/JAX GPU·CPU 가속)로 초고속화하여 1회 반복 비용을 Full 3D FEM 대비 수십\~수백 배 절감하는 것(Level 1 + Level 2)을 공식 주력 전략으로 확정합니다.

## 4. 기술 설계서 (TDD: Technical Design Document)

### 4.1 전체 시스템 아키텍처 (Windows CPU/GPU · HiDeNN + Kratos Hybrid)

![WHT-HTO 마스터플랜 전체 아키텍처](master_plan_infographic.png)

```
[User Python Script / YAML Config (managed via `uv` on Windows / Linux)]
   ├── (1) Mesh & Design Space (H8 / Gmsh / VTK / Kratos .mdpa / Non-Design Hubs / Material)
   ├── (2) MBD Motion & Load/Disp (MuJoCo CSV/Parquet: 6-DoF F/M or SPCD u/θ + Rigid Motion)
   └── (3) OptiStruct-Grade Problem Spec (Objectives, Constraints, Manufacturing Controls, Device)
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Compute Abstraction Layer (`wht_hto.backends`)                        │
│   • `device="cpu" | "cuda" | "auto"` (Windows Native CPU/GPU 자동 라우팅)   │
│   • NVIDIA Warp (`warp-lang`): Windows Native CUDA/CPU 커널 & AD 주력 엔진  │
│   • JAX (`jax`): 1D C-HiDeNN-TD / INN-TD / MMA AD 및 Warp 배열 상호운용     │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Layer 1: MBD, BC & Physics Pre-Processor (`mbd`, `geometry`)               │
│   • Local ↔ Global SO(3) 변환 / D'Alembert 3D 관성력 / Inertia Relief       │
│   • SPC, SPCD(시변 변위), RBE2/RBE3 6-DoF 결합, 압력·대칭 경계조건          │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Layer 2: Dynamic Load Extraction (ESL) & Transient Adjoint (`dynamics`)    │
│   • [Mode 1 - 기본 고속 탐색] Outer ESL Loop:                               │
│       고유모드(1D-TD/CMS/Kratos) + 과도 응답 → 핵심 시점 f_ESL(ρ^(k)) 재추출│
│   • [Mode 2 - 2단계 정밀 동적 최적화 (권장)] Modal Transient Adjoint:       │
│       상위 20~50개 고유모드 q_k(t) + Mode-Acceleration 정적 보정 모드        │
│       + Newmark-β 전 구간 Warp/JAX AD 역전파(∂ü/∂ρ·감쇠·공진 이동 정확 반영)│
│   • [Mode 3/4 - 고도화 확장] Direct Transient Adjoint (Binomial 체크포인팅) │
│       & Space-Time PGD / INN-TD (시간 모드 T_m(t) 분리, 시간 루프 제거)     │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Layer 3: Smart Auto-Router & Optimization Engine (`solvers`, `optimization`)│
│   • `smart_router.py`: `solver_mode="auto"` / `preconditioner="auto"` / `use_itd_bc=None` │
│   • `direct_solver.py`: Intel MKL `PyPARDISO (mtype=2/-2/11)` → `SciPy splu` 자동 폴백     │
│   • `solver_mode` (표준 솔버 모드 & 하이브리드):                                             │
│       [A] `hidenn_td`            : Data-Free 순수 1D PGD-ALS (`pgd_preset` 3단 / 구 `INN 개선`) │
│       [B] `hidenn_pcg`           : 1D 분리 + 행렬-프리 PCG (`Block-Jacobi` / `3D GMG+Warp`) │
│                                    + `+PC+RB` (Deflated RB) + `+ITD` (SDF 강제 BC, 누설 0.0)│
│       [C] `hidenn_fem`           : 비정형 `Tet4`/`Hex8` + JAX `r`-adapt (`Done`, `PyPARDISO`)│
│       [D] `fem_3d` / `kratos_only`: 3D H8 FEM (`PyPARDISO mtype=2`) / Kratos `10.4.4` 단독  │
│       [E] `hidenn_kratos_hybrid` : HiDeNN 초고속 탐색 + Kratos 독립 검증/보정               │
│   • OptiStruct 급 목적함수·제약 (Compliance, Mass, f1, FRF, Stress, Disp)   │
│   • 제조 공정 제약 필터 (MINDIM/MAXDIM, Draw, Extrusion, Overhang, Symm)    │
│   • 옵티마이저: NLopt(LD_MMA/LD_CCSAQ) / CyIPOPT / Native OC·MMA / Kratos   │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Layer 4: Kratos 10.4.4 Independent Verification & Ablation (`verification`)│
│   • Kratos Modal Superposition + Implicit Dynamic 전 모션 구간 정밀 재해석  │
│   • 초기 vs 최적 형상 비교 (σ_vM P99/Max, ε_eq, max|u|, f1~f3, V_f, SF)     │
│   • [실증] 단일 정적 피크 TO vs 동적 ESL TO 동일 실 모션 공정 비교          │
│   • 솔리드 3D 육면체 블럭(`Poly3DCollection`) 대시보드 + VTK/STL 내보내기   │
└─────────────────────────────────────────────────────────────────────────────┘




```

### 4.2 핵심 수학적 정식화 (MBD 관성력 · 변위 프로파일 · ESL · C-HiDeNN-TD)

1. **로컬↔글로벌 변환 및 D'Alembert 관성 체적력**:

   $$
   \mathbf{b}_{\text{inertia}}^B(\mathbf{x}^B, t) = -\rho_e \Big( \mathbf{a}_G^B(t) + \boldsymbol{\alpha}^B(t) \times \mathbf{r}^B + \boldsymbol{\omega}^B(t) \times (\boldsymbol{\omega}^B(t) \times \mathbf{r}^B) - \mathbf{g}^B(t) \Big)
   $$

   자유 지지(Free-Free) 프레임에서는 강체 모드 투영으로 관성 완화(Inertia Relief)를 자동 적용합니다.

2. **변위 프로파일(SPCD, Enforced Motion)**:
   C-HiDeNN/FEM의 Kronecker-delta 성질로 경계 자유도 $\mathcal{D}$에 강한 필수 경계조건을 부여($\mathbf{K}_{\mathcal{F}\mathcal{F}}\mathbf{u}_{\mathcal{F}} = \mathbf{f}_{\mathcal{F}} - \mathbf{K}_{\mathcal{F}\mathcal{D}}\mathbf{u}_{\mathcal{D}}$)하며, 과도 동해석에서는 경계 가속도 $\ddot{\mathbf{u}}_{\mathcal{D}}(t)$에 의한 유효 관성하중으로 변환해 ESL과 통합합니다.

3. **동적 ESL 및 다중 동작(Multi-Motion) 통합**:

   $$
   \mathbf{f}_{\text{ESL}}^{(s)}(\rho^{(k)}) = \mathbf{K}(\rho^{(k)})\,\mathbf{u}_{\text{dyn}}(t_s) = \mathbf{f}(t_s) - \mathbf{M}(\rho^{(k)})\ddot{\mathbf{u}}_{\text{dyn}}(t_s) - \mathbf{C}(\rho^{(k)})\dot{\mathbf{u}}_{\text{dyn}}(t_s)
   $$

   $K$개 동작에서 추출한 핵심 시점 합집합 $\mathcal{T}_{\text{all}}^*$에 대해 가중합 또는 KS Min-Max 목적함수를 최소화합니다.

4. **Data-Free C-HiDeNN-TD + 비음수 HALS CP**:

   $$
   E(\rho) = E_{\min} + \rho_{\text{phys}}^p(E_0 - E_{\min}) \approx E_{\min} + \sum_{r=1}^{R_\rho} f_r(x)\,g_r(y)\,h_r(z), \quad f_r,g_r,h_r \ge 0
   $$

   3D 행렬 조립 없이 1D C-HiDeNN 적분 행렬의 Kronecker 합으로 풀이하며(본 세션에서 3D H8 FEM 대비 에너지 오차 `2.225e-16` 검증), Warp/JAX로 1D 모드 스윕을 GPU/CPU 가속합니다.

5. **ESL 초월 차세대 동적 위상최적화 기법 (Beyond-ESL Dynamic Adjoint Roadmap)**:

   고전적 ESL(등가정하중법)은 기존 정적 위상최적화 엔진을 안정적으로 재사용할 수 있으나, 내곽 최적화 중 $\mathbf{f}_{\text{ESL}}$을 고정한 채 정적 민감도만 계산하므로 설계 변경에 따른 관성력·감쇠·공진 주파수 이동($\partial\ddot{\mathbf{u}}/\partial\rho$, $\partial\mathbf{C}/\partial\rho$, $\partial\omega_k/\partial\rho$)이 민감도에 정확히 반영되지 않는 이론적 한계가 있습니다. WHT-HTO가 보유한 미분가능 엔진(NVIDIA Warp / JAX)과 텐서 분해(TD)를 활용한 3대 대안 기법은 다음과 같습니다.

   | 대안 기법 | 핵심 원리 | ESL 대비 장점 | 단점 · 도입 난이도 및 포지션 |
   | :--- | :--- | :--- | :--- |
   | **1. 모달 과도 수반법 (`Modal Transient Adjoint`) — 가장 추천** | 상위 $m=20\sim 50$개 고유모드 좌표계 $q_k(t)$에서 Newmark-$\beta$ 적분 전체를 Warp/JAX AD로 역전파 | 정확한 동적 민감도 확보(관성·감쇠·공진 이동 반영) + 풀 3D 직접 수반 대비 수백 배 빠름 | 모드 절단(truncation)에 따른 고주파 국부 충격 오차는 **Mode-Acceleration 정적 보정 모드** 추가로 해소 (**Phase 5A 최우선 권장**) |
   | **2. 직접 과도 수반법 (`Direct Transient Adjoint`)** | 3D 과도 방정식 $\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{K}\mathbf{u}=\mathbf{f}$를 전 시간구간 역방향(Binomial Checkpointing / Revolve) 적분 | 이론상 가장 정확한 과도 민감도, 비선형·접촉·강충격 문제까지 확장 가능 | 메모리·연산 시간이 매우 커 대규모 3D 격자 단독 적용 부담 (**Phase 5B 소·중규모 고정밀 기준선**) |
   | **3. 시공간 분리 `Space-Time PGD / INN-TD`** | 공간 $(x,y,z)$뿐 아니라 시간 $t$까지 1D 모드 $T_m(t)$로 분리해 시간 루프 없이 풀이 | C-HiDeNN-TD 철학과 완벽히 일치, 전 시간구간 초저메모리 압축 | 비분리 충격파·고주파 진동에서 시간 모드 수 증가, 구현 난이도 높음 (**Phase 5C 연구 확장**) |

   * **모달 과도 수반법 (`Modal Transient Adjoint`) 핵심 정식화**:
     Pedersen(2000) 수정 질량 보간 하의 일반화 고유치 문제 $\mathbf{K}(\rho)\boldsymbol{\phi}_k = \lambda_k \mathbf{M}(\rho)\boldsymbol{\phi}_k$ ($k=1,\dots,m$, $m=20\sim 50$)를 푼 뒤, 축소 모달 방정식과 Mode-Acceleration 정적 보정을 결합합니다.

     $$
     \ddot{\mathbf{q}} + \mathbf{C}_r(\rho)\dot{\mathbf{q}} + \boldsymbol{\Lambda}(\rho)\mathbf{q} = \boldsymbol{\Phi}^T \mathbf{f}(t, \rho)
     $$

     $$
     \mathbf{u}(t) = \boldsymbol{\Phi}\mathbf{q}(t) + \mathbf{K}(\rho)^{-1}\mathbf{f}(t, \rho) - \boldsymbol{\Phi}\boldsymbol{\Lambda}(\rho)^{-1}\boldsymbol{\Phi}^T \mathbf{f}(t, \rho)
     $$

     전 시간구간 동적 목적함수(시간적분 동적 컴플라이언스 또는 시간-공간 KS/P-norm 응력·변위 집계)에 대해 Newmark-$\beta$ 시간 루프 전체를 **Warp/JAX AD로 역전파**하여 $\frac{dJ}{d\rho_e}$를 산출하며, 근접·중복 고유치 구간($(\lambda_{k+1}-\lambda_k)/\lambda_k < 5\%$)에서는 부공간(subspace) 기반 안전 수반 미분을 적용해 비미분 진동을 방지합니다.

   * **2-Stage 실무 추천 운용 전략**:
     - **1단계 (다중 동작 고속 탐색, 기본 모드)**: 기존 **Outer ESL** (`dynamic_method="esl"`)을 유지해 복수 로봇 모션의 넓은 설계 공간을 빠르게 탐색하고 초기 최적 위상 $\rho_{\text{ESL}}^*$를 확보.
     - **2단계 (공진·충격 지배 정밀 최적화, 권장 신규 모드)**: 공진 근접·급충격이 지배적인 고속 로봇 프레임에는 1단계 해 $\rho_{\text{ESL}}^*$로 Warm-Start한 뒤 **`Modal Transient Adjoint`** (`dynamic_method="modal_adjoint"`, 상위 20\~50 모드 + Mode-Acceleration 정적 보정)을 적용하고, 종료 후 **Kratos `10.4.4` Implicit Dynamic**으로 독립 최종 검증.

   * **상세 이론 및 코드 개발 계획서**: [BEYOND_ESL_THEORY_AND_DEV_PLAN.md](BEYOND_ESL_THEORY_AND_DEV_PLAN.md) (절단 고유공간 라그랑주 수반 정식화, 15기저 Mode-Acceleration 고속화, `analytic`/`jax`/`warp` 3종 시간 역전파 교차검증, `M5A-1~M5C-1` 마일스톤 및 수치 함정 방어 체크리스트 수록).

### 4.3 OptiStruct 급 목적함수 · 경계조건 · 제조 공정 제약조건 설계

#### (1) 지원 목적함수 및 응답 제약 (Response Library — OptiStruct `DRESP1` / `DCONSTR` 대응)

| 응답 유형 | 수식 / 집계 방식 | 목적함수 가능 | 제약조건 가능 | 민감도 계산 | 
| ----- | ----- | ----- | ----- | ----- | 
| **Compliance (컴플라이언스)** | $C_s = \mathbf{u}_s^T \mathbf{K} \mathbf{u}_s$ (단일 / 가중합 / KS Min-Max) | O | O | 해석적 Adjoint (Self-adjoint) | 
| **Volume / Mass (체적·질량)** | $V = \sum_e v_e \rho_{\text{phys},e}$, $M = \sum_e \rho_0 v_e \rho_{\text{phys},e}$ | O | O | 해석적 상수 | 
| **Eigenfrequency (고유진동수)** | $f_k = \frac{1}{2\pi}\sqrt{\lambda_k}$ (Max-Min KS 집계 포함) | O | O | $\frac{\partial \lambda_k}{\partial \rho_e} = \boldsymbol{\phi}_k^T (\frac{\partial \mathbf{K}}{\partial \rho_e} - \lambda_k \frac{\partial \mathbf{M}}{\partial \rho_e})\boldsymbol{\phi}_k$ | 
| **Stress (폰 미제스 응력)** | P-norm / KS 집계 $\sigma_{\text{PN}} = \left(\sum_e (\sigma_{\text{vM},e}^{\text{qp}})^P\right)^{1/P}$ (qp-relaxation) | O | O | Adjoint (Warp/JAX AD 자동 유도) | 
| **Displacement (국부 변위)** | 지정 절점/축면 성분 $u_d = \mathbf{l}^T \mathbf{u}$ 또는 노름 | O | O | Adjoint $\mathbf{K}\boldsymbol{\lambda} = \mathbf{l}$ | 
| **FRF (주파수 응답)** | 특정 주파수 대역 $\omega \in [\omega_1, \omega_2]$ 동적 컴플라이언스 | O | O | 복소 Adjoint (모드 중첩 가속) | 

#### (2) 제조 공정 제약조건 구현 설계 (Manufacturing Constraints — OptiStruct `DTPL` 대응)

모든 공정 제약은 미분가능한 투영/필터 체인 $\rho \xrightarrow{\text{Helmholtz }H} \rho_{H} \xrightarrow{\text{Symm }S} \rho_{S} \xrightarrow{\text{Process }P\text{ (Draw/Ext/AM)}} \rho_{P} \xrightarrow{\text{MINDIM }M\text{ (opening)}} \tilde{\rho} \xrightarrow{\text{Heaviside}} \rho_{\text{phys}}$으로 구성하며, 역전파는 정확한 pullback $M^T \circ P^T \circ S^T \circ H^T$로 전파합니다.

| 공정 제약 항목 | 구현 방식 (수학적/알고리즘 정의) | OptiStruct 대응 | 조합 규칙 | 
| ----- | ----- | ----- | ----- | 
| **최소 부재 치수 (`MINDIM`)** | 미분가능 soft morphological opening (erode→dilate log-sum-exp box filter, exact transpose VJP); UI 입력 `mindim_voxels` ≥2 → 구조요소 반경 $\max(1,\lfloor m/2\rfloor)$ 복셀 (`mindim_voxels=1`이면 비활성). Helmholtz 필터 반경과 분리 운용 | `MINDIM` | 모든 제약과 조합 가능 | 
| **최대 부재 치수 (`MAXDIM`)** | Guest/Lazarov 국부 체적률 P-norm penalty(임계 `threshold=0.85`, `p_norm=8`)를 NLopt 부등식 $\text{penalty}(\rho_{\text{phys}}; r_{\text{vox}}) \le 0.02$로 전달, $r_{\text{vox}}=\max(1,\text{round}(\text{MAXDIM}/(2\min(h))))$; projection/filter pullback 포함 (`_MAXDIM_PENALTY_TOL=0.02`) | `MAXDIM` | `MINDIM`과 동시 사용 가능 | 
| **주조 이형 방향 (`Draw Direction`)** | 이형 벡터 $\mathbf{d}$를 따라 단조 감소 필터 적용 (`Single Draw`: 바닥→상단 누적 `smooth_min`; `Split Draw`: 파팅면 기준 양방향 대칭 누적 `smooth_min`; `Radial`: 원통 좌표계 방사 방향) | `DRAW` (`SINGLE`, `SPLIT`, `RADIAL`) | Extrusion, Overhang과 **상호 배타** | 
| **압출 제약 (`Extrusion`)** | 압출 축 $\mathbf{d}_{\text{ext}}$을 따라 설계 변수를 2D 단면으로 매핑(축 방향 밀도 평균/공유 투영) | `EXTR` | Draw, Overhang과 **상호 배타** | 
| **적층제조 오버행 (`AM Overhang`)** | 빌드 방향 $\mathbf{b}$ 기준 하부 지지 콘(예: $45^\circ$ 인접 3\~9셀)에 대한 미분가능 `smooth_max` 지지 필터(Langelaar 2016/2017 AM Filter; Strict / Lenient Penalty 모드 선택) | `OVERHANG` | Draw, Extrusion과 **상호 배타** | 
| **대칭 / 패턴 반복 (`Pattern Grouping`)** | 1/2/3-평면 반사 대칭(`1-PLN`, `2-PLN`, `3-PLN`) 및 원주 주기 대칭(`CYCLIC`) — 대칭 궤도 내 요소 밀도 강제 동기화 | `PATRN` | Draw/Extrusion/Overhang과 **조합 가능** | 
| **비설계·장애물 영역 (`Frozen / Obstacle`)** | 모터 체결 플랜지·볼트홀은 $\rho_e = 1.0$ 고정(Non-design), 간섭 회피 공간은 $\rho_e = \rho_{\min}$ 고정 | Non-Design / Obstacle | 항상 최우선 적용 | 

#### (3) 최적화기(Optimizer) 백엔드 계층화 설계 (`BaseOptimizer` 어댑터)

직접 구현의 수치 불안정성을 피하고 실무 검증된 C++ 최적화 엔진을 활용하기 위해 **`NLopt`를 1차 표준 백엔드**로 채택하고, 문제 규모·제약 수에 따라 다음 4종을 교체 가능하게 설계합니다.

| 최적화기 백엔드 | 핵심 알고리즘 | 강점 및 적합 시나리오 | Windows `uv` 배포성 | 
| ----- | ----- | ----- | ----- | 
| **`NLopt` (1차 기본)** | `LD_MMA` (Svanberg 2002), `LD_CCSAQ` (전역 수렴 CCSA) | C++ 네이티브 속도, 수만\~수십만 설계변수 + 소수 제약(체적·고유진동수·P-norm 응력·`MAXDIM`)에 최적. 특히 `LD_CCSAQ`는 비선형 응력·고유치 제약에서 진동 없이 안정 수렴. | **최상** (`uv add nlopt`, 공식 Windows 프리빌드 휠) | 
| **`CyIPOPT` (선택 확장)** | `IPOPT` (Interior-Point Method, Wächter & Biegler 2006) | 수십\~수백 개의 다중 제약(다중 국부 응력 클러스터, 다중 절점 변위 제약 등)이 동시에 걸리는 고복잡도 비선형 문제에 강건. | **선택** (`optional-dependencies = ["ipopt"]`, Windows 바이너리/conda-forge 연동) | 
| **Native `OC` / `MMA` (Warp/JAX)** | Optimality Criteria / GPU 상주 Svanberg MMA | 단순 체적 제약 초고속 탐색(`OC`), 또는 NLopt에서 노출되지 않는 세밀한 점근선(`L, U`)·이동제한(`move`) 커스텀 제어 및 GPU 메모리 상주 반복용. | **최상** (순수 Python/Warp/JAX, 외부 의존성 0) | 
| **`Kratos OptApp`** | Kratos `10.4.4` `OptimizationApplication` | `solver_mode="kratos_only"` 단독 실행 및 Kratos 내부 민감도·필터와 1:1 벤치마크 비교용. | **최상** (`KratosOptimizationApplication==10.4.4`) | 

### 4.4 Kratos Multiphysics `10.4.4` 통합 및 하이브리드 보완 전략

Kratos Multiphysics `10.4.4`는 단순 사후 검증기를 넘어 **3가지 역할**을 수행하는 1급 시민(First-class) 엔진으로 어댑팅합니다.

1. **독립 고정밀 동적 검증 엔진 (`KratosVerificationRunner`)**:

   * **모달 기반 동해석 (`EigenvalueAnalysisStage` + Modal Superposition)**: `StructuralMechanicsApplication`의 고유치 솔버로 3D 정밀 고유진동수($f_1 \dots f_m$) 및 모드를 추출하고, MBD 전 모션 구간의 모드 중첩 과도 응답을 계산.

   * **Implicit Dynamic 정밀 시간적분 (`StructuralMechanicsAnalysis` — Bossak / Newmark-**$\beta$**)**: 비선형 효과, 감쇠, 고주파 충격, 변위 프로파일(SPCD)까지 포함한 직접 시간적분으로 HiDeNN 및 모달 해석 결과를 최종 교차 검증.

2. **Kratos 단독 최적화 모드 (`solver_mode="kratos_only"`)**:

   * 사용자가 HiDeNN 없이 Kratos만으로 최적화하길 원할 때, 동일한 사용자 입력(모델·MBD·제약)을 `KratosOptimizationApplication` (`10.4.4`)의 `OptimizationProblem` / `ProjectParameters.json`으로 자동 변환·실행해 1:1 속도·성능 기준선(Baseline)을 생성.

3. **HiDeNN + Kratos 하이브리드 보완 (`solver_mode="hidenn_kratos_hybrid"`)**:

   * **Stage 1 (초고속 탐색)**: NVIDIA Warp/JAX 기반 `C-HiDeNN-TD`로 전체 설계 공간의 90\~95%를 초고속 수렴.

   * **Stage 2 (Kratos 정밀 검증 및 자동 보정)**: Kratos `10.4.4`로 3D 정밀 응력·모달을 검증하고, 괴리율이 임계치(예: 처짐/고유진동수 `> 10%` 또는 $\sigma_{\text{vM}, P99} > \sigma_{\text{allow}}$)를 넘거나 HiDeNN이 지원하지 않는 비선형/접촉 조건이 포함된 경우 **Kratos 민감도 기반 1\~5회 정밀 Polish 스텝**을 자동 실행해 최종 인증을 완료.

4. **Kratos-native 동적 옵션 (`Phase K`, `Planned` — FR-15)**:

   * **배경**: 현재 Studio v4.0의 물리 솔버(`fem_3d`/`hidenn_pcg`/`hidenn_td`)와 동적 기법(`esl`/`modal_adjoint`)은 모두 HiDeNN·내부 Newmark 경로이며, Kratos는 `/verify/kratos` 사후 검증에만 노출됨. 사용자가 HiDeNN 대신 Kratos `10.4.4`만으로 해석·최적화를 진행할 옵션을 요청.

   * **옵션 1 — `solver_mode="kratos_only"` (Phase K1)**: 기존 `run_kratos_only_case()`(정적 `ForceLoadCase` 전용, Kratos `sparse_lu` 반복 SIMP TO, S06~S08 `IoU=100.0%`)를 Studio job 파이프라인·프레임·SSE·취소·내보내기와 연결. ETA/취소 UI 필수(대형 격자에서 수 분 소요 가능).

   * **옵션 2 — `dynamic_method="kratos_implicit"` (Phase K2, UI명 `Kratos 10.4.4 Implicit Dynamic (Native)`)**: Kratos `EigenvalueAnalysisStage` + `Implicit Dynamic`(Bossak/Newmark-$\beta$)로 MBD 과도응답 `u_Kratos(t)` 계산 → 변형에너지 피크 시점 ESL `f_ESL=K(ρ)u_Kratos(t*)` 추출 → 멀티 ESL `run_kratos_only_case()` 내곽 TO → `esl_tol`까지 Outer ESL 반복 → 최종 형상 Kratos 모달·과도 재검증. `KratosTransientResult`에 피크 시점 절점 변위 스냅샷/에너지 이력 반환을 추가하고 신규 `kratos_adapter/kratos_dynamic_esl.py`로 캡슐화.

   * **초기 지원 범위/한계**: 정형 H8, 정적 `ForceLoadCase` 및 멀티 ESL만 지원. SPCD·응력 제약·비정형 body-fitted Kratos 메시·Kratos 내부 완전 동적 수반(Phase K3 R&D)은 후속. 모든 수치는 실제 Kratos 실행 결과만 사용(모킹 금지).

### 4.5 C-HiDeNN-TD-TO 검증 벤치마크 스위트 (Stage 0 · Stage P · Stage 1 · Stage 2 · Stage T)

프레임워크의 수치적 신뢰성과 가속 효과를 단계적으로 입증하기 위해, **0단계(TO 진입 전 HiDeNN/C-HiDeNN-TD/INN-TD FE 추론 및 1D 매개변수 사전학습 능력 검증)** → **Stage P(기구설계 파라메트릭 DOE·최적화)** → 1단계(정적 표준 TO 벤치마크) → 2단계(동적 하중·MBD·ESL 벤치마크) → **Stage T(하중·고정부 변화 파라메트릭 TO 전이 검증)**로 이어지는 검증 스위트를 운용합니다. 모든 예제는 **Kratos `10.4.4` / Full 3D FEM 대비 정확도(변위·컴플라이언스·응력·민감도 $\nabla_\rho C$·고유진동수)와 소요 시간(Speedup · $N_{\text{be}}$)** 비교표를 자동 생성합니다.

#### Stage 및 약어(Prefix) 정의표

| 구분 / Stage | 약어(ID) | 영문 풀네임 (Full Name) | 의미 및 검증 목적 | 예제 경로 / 수량 |
| :--- | :---: | :--- | :--- | :--- |
| **Quickstart** | **`QS`** | Quickstart | 최상위 Python API (`DesignProblem`) 빠른 시작 실증 예제 | `examples/quickstart_high_level_api.py` (1종) |
| **Stage 0** | **`H`** (`H01~H17`) | **H**iDeNN Inference *(FE & TO Acceleration)* | TO 진입 전 HiDeNN · C-HiDeNN-TD · INN-TD · ~~`Track D/E`~~ **`+PC/+RB`**의 FE 추론 능력·1D/2D 사전학습·3계층 TO 가속(`H17`) 검증 | `examples/stage0_hidenn_inference/` (17종) |
| **Stage P** | **`P`** (`P01~P12`) | **P**arametric Mechanical DOE & Optimization | 치수·모핑·하중·재료 4대 축의 대표 기구설계 12종 파라메트릭 DOE 및 최적화 실증 | `examples/stage_p_mechanical_doe_opt/` (12종) |
| **Stage 1** | **`S`** (`S01~S15`) | **S**tatic Topology Optimization | 정적 하중 표준 3D TO 벤치마크 (`S01~S09` 기본/6종 솔버 + `S10~S15` 고해상도 3-Way TO) | `examples/stage1_static/` (15종) |
| **Stage 2** | **`D`** (`D01~D07`) | **D**ynamic Topology Optimization *(MBD / ESL)* | 동적 하중·고유진동수·FRF·MBD 70 kgf 관성력·Outer ESL·Beyond-ESL·Space-Time PGD 검증 | `examples/stage2_dynamic/` (7종) |
| **Stage T** | **`T`** (`T01~T06`) | **T**ransfer *(Parametric Load/BC TO Transfer)* | 동일 설계 영역에서 하중(각도·크기[응력제약]·비율·위치) 및 고정부(위치·구속 전환) 변화 시 TO 전이·고속 재최적화 검증 | `examples/stage_t_parametric_to_transfer/` (6종) |

> **연관 식별자(Prefix) 참고**:
>
> | 식별자 | 영문 풀네임 / 의미 | 비고 |
> | :---: | :--- | :--- |
> | **`M`** (`M01~M14`) | **M**odel Preset | Studio v4.0 및 `DesignProblem.from_preset()` 대표 모델 14종 (`M08`=허브 링크, `M09~M14`=`S10~S15`) |
> | **`Phase K`** (`K1~K3`) | **K**ratos-native Phase | Kratos `10.4.4` 단독 정적·동적 옵션 로드맵 (`On Hold`) |
> | **`Phase H`** (`H0~H4`) | **H**iDeNN Inference Phase | Stage 0(`H01~H17`)·`Track D/E`·`+ITD`·CAD 업로드 구현 로드맵 (`Done`) |
> | **`Phase P`** | **P**arametric DOE & Opt Phase | Stage P(`P01~P12`) 대표 기구설계 실증 로드맵 (`Done`) |
> | **`Phase T`** | **T**ransfer Phase | Stage T(`T01~T06`) 하중·고정부 변화 TO 전이 로드맵 (`Done`) |
> | **`R`** (`R01~R06`) | **R**outer Advisory Rule | Stage 0 경험적 6대 안전 라우터 경고 규칙 (`metadata["router_advisories"]`) |
> | **`FR`** (`FR-01~17`) / **`F`** ~~(`F-01~20`)~~ **(`F-01~23`)** | **F**unctional **R**equirement / **F**eature ID | §2.2 제품 기능 요구사항 ID / §8.1 구현 상태 보드 ID |

#### Stage 0: HiDeNN · C-HiDeNN-TD · INN-TD 유한요소(FE)·TO 가속 ~~16대~~ **17대** 벤치마크 (`examples/stage0_hidenn_inference/`, `Done` — FR-16, ~~`17 PNG / 17 MD / 17 JSON / 34 HTML`~~ → **`18 PNG / 18 MD / 18 JSON / 35 HTML` [전체 포털 `60 HTML`]**, Dual-Gate 주력 ~~`Go 13 · Cond 3 · No-Go 0`~~ → **`Go 14 · Cond 3 · No-Go 0`** | 극한·대조 ~~`Go 4 · Cond 5 · No-Go 7`~~ → **`Go 4 · Cond 7 · No-Go 6`**)

> 상세 Gap Analysis · `Track FEM` / `Track A`(`+ITD`) / `Track B`(`+ITD`) / `Track C`(`+ITD`) 공정 비교 프로토콜 · 의사결정 트리: [`dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md`](../dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md)

| 예제 ID | 문제명 & 검증 기준 | 격자 / DoF 스케일 | 대상 트랙 / 솔버 | 1D 사전학습 변수($\theta$) / 분할 | 핵심 지표 & TO 연계 의미 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`H01`** | **3D 패치 테스트 & Timoshenko 외팔보 스케일링** | `12×4×4` → `64×16×16` (975~56,355 DoF) | `Track FEM` (`fem_3d`, `kratos`) · `Track A` (`hidenn_td` OFF/ON, `hidenn_pcg` C=OFF/ON) | 없음 (Data-Free 기준선) | $u$/$C$, 전단잠김($p=2$), `0 B` 메모리·속도 크로스오버 DoF 확정 |
| **`H02`** | **고대비 비균일장 & SIMP 위상 민감도 검증** | `20×6×8` / `30×6×10` (3,969~7,161 DoF) | `Track FEM` (`fem_3d`, `kratos`) · `Track A` (`hidenn_td` $R,M$ 스윕, `hidenn_pcg`) | 없음 (비분리 고대비) | **$\cos(\nabla_\rho C)$ · Top-10% $\rho_s$** — TO 수렴 핵심 게이트 |
| **`H03`** | **비평면 BC(롤러·핀선·SPCD) & L-Bracket 응력집중** | `20×8×20` / `30×6×10` (7,161~12,393 DoF) | `Track FEM` · `Track A` (`hidenn_td`, `hidenn_pcg`) · **`Track A+ITD`** | 없음 | $\sigma_{\text{vM}}$ P99/Max, $\nabla_\rho \sigma_{\text{PN}}$, SPCD 반력 오차 |
| **`H04`** | **비정형 원형 홀 인장판 & 절점 모핑 $r$-Adaptivity** | Tet4/Hex8 (1.5k~6k) + `MorphedGrid1D` (6k DoF) | `Track FEM` (`kratos`) · `Track A` (`hidenn_fem`, `MorphedGrid1D`) · **`Track A+ITD`** | 선택적 $\xi_{\text{morph}}$ | Kirsch $K_t$, `dC/dX` FD `<1e-7`, $\min\det J > 0$ |
| **`H05`** | **3D 고유치·모달 추론 (균일 보 + 허브 링크)** | `24×6×6` → `32×8×12` (3,675~11,583 DoF) | `Track FEM` (`eigsh`, `kratos`) · `Track A` (`modal_1d_td`) · 대조: `modal_cms` | 없음 | $f_1\sim f_6$ 오차, MAC, $\partial\lambda_1/\partial\rho$ 코사인 유사도 |
| **`H06`** | **3D 과도 동역학 (충격파 · 공진근접 · 70 kgf 착지)** | `16×6×6` / `24×6×6` ($N_t=401\sim 10,001$) | `Track FEM` (Newmark, `kratos` Bossak) · `Track A` (`spacetime_pgd` 1/4-Slab) | 시간 $t$ 분리 (4D Data-Free) | 에너지·피크 변위·$t^*$ 오차, 경계 점프, 4D 압축률 |
| **`H07`** | **[1D 사전학습 #1] 재료/물성 ($\nu$, $\log_{10}(E_2/E_1)$)** | `20×6×6` → `32×8×8` (3,087~8,019 DoF) | `Track FEM` · `Track A` · **`Track B`** (`INN-TD`) · **`Track C`** (`4D A Priori`) | Train 7매듭 / ID 10 / OOD 4 | ID/OOD $u$/$C$/$\sigma_{\text{vM}}$, 잔차 $r_{\text{rel}}$, $T_{\text{offline/online}}$, $N_{\text{be}}$ |
| **`H08`** | **[1D 사전학습 #2] 형상/모핑 ($s_x$, $\xi_m$)** | `24×6×6` (3,675 DoF, `MorphedGrid1D`) | `Track FEM` · `Track A` · **`Track B`/`B+ITD`** · **`Track C`/`C+ITD`** (아핀 $s_x$; $\xi_m$ `N/A`) | Train 7매듭 / ID 8~9 / OOD 2~4 | ID/OOD 오차, $\partial C/\partial\theta$, $r_{\text{rel}}$, $N_{\text{be}}$ |
| **`H09`** | **[1D 사전학습 #3] 하중 각도/위치 & FRF 주파수 ($\theta_x$, $\omega/\omega_1$)** | `24×6×6` (3,675 DoF) | `Track FEM` · `Track A` · **`Track B`** (`INN-TD`) · **`Track C`** (`4D FRF`) · 대조: `LinearSuperposition` | $\theta_x$ 7/8/2점 · $\theta_\omega$ 11/25/2점 | 공진 피크 진폭·위상, Runge 진동 억제, $N_{\text{be}}$ |
| **`H10`** | **[1D 사전학습 #4 + TO 게이트] TO 궤적 누적 & Warm-Start** | `24×8×8` / `30×6×10` (6,075~7,161 DoF) | `Track FEM` · `Track A` · **`Track B`** (`INN-TD` Warm-Start + `hidenn_pcg` vs Zero-Shot) | $v_f$ 또는 $F_y/F_z$: 5/2/2점 | 매 반복 $\cos(\nabla_\rho C)$, `IoU`, `C_Kr`, `26-conn`, Speedup, $N_{\text{be}}$ |
| **`H11`** | **Cook's Membrane & 90° Twisted Beam** (고전 전단·굽힘-비틀림) | `24×1×24` / `48×4×2` | Body-Fitted Hex8(`Kratos`) vs **`Track A+ITD`** | 없음 | Cook `+ITD 0.41% (Go)`, Twisted BF Kratos `9.21e-12` (`+ITD 47.94% No-Go`) |
| **`H12`** | **Lamé 3D 두꺼운 원통 압력용기 해석해** | BF `16×24×2` vs `+ITD 24×24×2` | 엄밀 해석해($\sigma_r,\sigma_\theta,u_r$) vs Body-Fitted vs **`Track A+ITD`** | 없음 | BF `u_r 0.051% / σ_vM 0.11% / O(h^1.99)` (`Kratos 6.47e-14~1.44e-13`), `+ITD 4.86%` |
| **`H13`** | **박판(`L/t=20`) 전단 잠김 & 근비압축성(`ν→0.495`) 체적 잠김** | `32×4×4` | P1 H8 FEM vs C-HiDeNN `p=2` vs `Track C 4D` | $\nu$ 스윕 | 박판 `p=2 98.1%`(vs P1 `83.2%`), `ν=0.495` `p=2 88.6%`(vs P1 `62.1%`) |
| **`H14`** | **[2D 사전학습] $(s_x \times \nu)$ 공간 비교** | `16×4×4` (1,275 DoF) | **`Track B`** (25 snaps) vs **`Track C 5D`** (0 snaps, 6항 아핀) | Train 5×5 / ID 9 / OOD 4 | `Track C 5D` ID `0.008%` / OOD `0.03%` (vs `Track B` `0.538% / 3.10%`) |
| **`H15`** | **`+PC` (구 `Track D`)** *(Predict-and-Correct +ITD)* 12쿼리 실전 스윕 | `16×4×6` (1,785 DoF, `0 B 3D K`) | **`+PC`** (`Track B/C` + 잔차 게이트 + `+ITD` PCG) vs Raw | ID 4 / OOD 4 / 섭동 4 | 통과 `1/12`(`116.5×`), 보정 `11/12`(`36.7%→0.000%`), Kratos `7.32e-11/1.19e-10` |
| **`H16`** | **`+RB` (구 `Track E`)** *(Residual-Driven Greedy RB)* vs 균일 `Track B` | `16×4×4` (1,275 DoF, `0 B 3D K`) | **`Track B`** (Uniform) vs **`+RB`** (`A_q V^T` 캐시) | 1D $\nu$ · 2D $(s_x\times\nu)$ | 2D `RB(14)` ID `0.0002%`/OOD `0.0067%`/`110.4×` (vs `Track B(25)` `2.77%`) |
| **`H17`** | **3계층 TO 고속화 (`Track A+PC+RB` Deflated RB-TO)** | `24×6×8` (4,725 DoF, 30회) | `L1` PCG vs **`L1+2` Deflated RB-TO** vs `L1+2+3` Warm | 외부 $v_f$/하중각 | PCG **`-48.0%`**(`8,187→4,261`), **`1.46×`** vs LU, `IoU=100%`, Kratos `1.19e-12` |

* **Stage 0 정량 Go / Conditional-Go / No-Go Exit Gate (요약)**:
  * **Go**: $u_{L2}\le 1\%$, $C\le 1\%$, $\sigma_{\text{vM},P99}\le 3\%$, **$\cos(\nabla_\rho C)\ge 0.995$** (상대 $L_2\le 5\%$), $f_1\le 1\%$/MAC $\ge 0.98$, 과도 에너지 $\le 1\%$, 1D 매개변수 ID $\le 1\%$/OOD(보정) $\le 1\%$/가속 $\ge 20\times$/$N_{\text{be}}\le 15$, TO `IoU >= 90%`·`C_Kr <= 2%`·`26-conn OK`.
  * **Conditional-Go**: $u_{L2}\le 5\%$, $C\le 5\%$, $\cos(\nabla_\rho C)\ge 0.97$, `IoU 80~90%` (`hidenn_pcg (C=OFF, u_init)` 주력 + `hidenn_td` 초기 시드 + `Kratos` 최종 게이트).
  * **No-Go**: $\cos(\nabla_\rho C) < 0.97$, `IoU < 80%`, `Conn=WARN`, 또는 ID $> 3\%$ / $N_{\text{be}} > 50$.

* **Stage 0 트랙 이름 및 기능 통합 기준표 (`v3.8.3` 확정)**: *(`+ITD` = Zhang et al. 2026 Immersed Tensor Decomposition SDF 블렌딩 강제 BC, $\mathbf{u}=\mathbf{g}+\phi_{\text{SDF}}\mathbf{u}_{\text{TD}}$, $\phi|_{\Gamma_D}=0$)*

| 트랙명 | 분류 (사전학습) | 핵심 기능 및 포함 솔버 | `+ITD` 역할 / 제약 | 주요 검증 구간 |
| :--- | :--- | :--- | :--- | :--- |
| **`Track FEM`** | 정답 기준선 *(Reference)* | 전통 Full 3D FEM (`fem_3d` / `kratos_only`, `Kratos 10.4.4` Eigenvalue·Bossak) | `N/A` (정답지) | `H01~H16` 전수 |
| **`Track A`** | Direct HiDeNN *(0회, 기본)* | 비정형 Body-fitted `hidenn_fem` (`Tet4`/`Hex8`+JAX `r`-adapt) · `hidenn_td` / `hidenn_pcg` · `modal_1d_td` / `spacetime_pgd` | 기본 미사용 (`hidenn_fem`은 Body-fitted) | `H01~H06`, `H10` (`H07~H09` 대조선) |
| **`Track A+ITD`** | Direct HiDeNN + ITD *(0회)* | `Track A` 직교 격자(`hidenn_td` / `hidenn_pcg`) + SDF 블렌딩 강제 BC | 페널티·리메싱 없이 비평면·곡면·홀 BC 강제 (`hidenn_fem` 불필요) | `H03`, `H04` |
| **`Track B`** | Data-Driven 1D *(`INN-TD`, 기본)* | 스냅샷 → POD → **국부 1D C-HiDeNN ($p=2, s=1$)** 보간 (전역 Lagrange 대조), `< 1 ms` 추론 | 기본 미사용 (비아핀 $\theta_x, \xi_m, \rho_0$ 강점) | `H07~H10` |
| **`Track B+ITD`** | Data-Driven 1D + ITD | 형상·홀 변화 문제에서 `Track B` + SDF 블렌딩 | 고정 배경 격자 POD 스냅샷·보간 + OOD 경계 강제 | `H04`(선택), `H08` |
| **`Track C`** | Data-Free 1D *(`4D A Priori`, 기본)* | 스냅샷 0회, 아핀 4D $(x,y,z,\theta)$ 약형식 1D 교대 ALS ($X\to Y\to Z\to \Theta$), `3D K` `0 B` | 기본 미사용 (**아핀 $\nu, E_2/E_1, s_x, \omega/\omega_1$ 전용**; 비아핀 `N/A`) | `H07~H09` |
| **`Track C+ITD`** | Data-Free 1D + ITD | 스냅샷 0회 `Track C` + SDF 블렌딩 | 리메싱·스냅샷 없이 곡면·홀·아핀 형상 4D 사전학습·추론 | `H04`, `H08`($s_x$) |

  - **확장 트랙 현황 (`Track D~E Done` / `Track F~H Deferred`)** — 상세 평가: [`dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md`](../dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md) §3.3:

| Track | 성격 | 가치 | 타당성 | 논리성 | 가능성 | 착수 우선순위 / 조건 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Track D`** Predict-and-Correct (`Track B/C` + `hidenn_pcg` 보정) | WHT-HTO 독자 결합 | 5/5 | 5/5 | 4/5 | 5/5 | **`Done (v3.10.0)`** (`src/wht_hto/solvers/predict_and_correct.py`) |
| **`Track E`** Residual-Driven Greedy RB | 타 분야 결합(RBM) | 4/5 | 4/5 | 5/5 | 4/5 | **`Done (v3.13.0)`** (`src/wht_hto/solvers/greedy_rb_surrogate.py`) |
| **`Track F`** Hermite/Sobolev (`u+∂u/∂θ`) | 타 분야 결합 | 3.5/5 | 3/5 | 4/5 | 4/5 | `H07/H08` 매듭 증가 대비 수렴 저조 시 |
| **`Track G`** Multi-Fidelity (Coarse→Fine) | 타 분야 결합 | 4/5 | 3/5 | 4/5 | 3.5/5 | 대격자 $T_{\text{offline}}$ 병목 시 |
| **`Track H`** Craig-Bampton CMS 파라메트릭 | 고전 CAE 대조군 | 3/5 | 5/5 | 5/5 | 3/5 | `H05/H06/H09b` 기준선 비교 필요 시 |

> *(원 논문 정합성 참고: 고정 매듭 수로 좌표를 이동시키는 **1D 파라미터 매듭 $r$-adaptivity** 및 **Tucker 코어 텐서**는 원 논문 자체 핵심 기법으로 순수 축 후속 비교에 포함 가능.)*

#### Stage 1: 정적 하중 표준 TO 벤치마크 스위트 (`examples/stage1_static/`)

| 예제 ID | 표준 벤치마크 문제 | 테스트 하중 · 경계조건(BC) · 공정 제약 | 검증 지표 및 시간 비교 대상 | 
| ----- | ----- | ----- | ----- | 
| **`S01`** | **3D Cantilever Beam** (Li et al. 2023 기준) | 끝단 전단하중, 고정단 SPC, 해상도 비교 (`12×6×6` 비균일 · `48×12×12` 임의 중공 보 · `18×6×6` TO) | Matrix-Free PGD (`0 B 3D K`) vs Full 3D FEM 1:1 시각·에너지(`1.9e-16`)·`IoU=75.0%`·소요 시간 비교 | 
| **`S02`** | **3D MBB Beam** (대칭 3점 굽힘) | 상단 중앙 하중, 대칭면 롤러 BC(`Symmetry BC`), `MINDIM` + `1-PLN Symmetry` | 대칭 BC 정합성, `OC` vs `NLopt LD_MMA/LD_CCSAQ` 수렴 반복수 및 시간 비교 | 
| **`S03`** | **3D L-Bracket** (응력 집중 + 변위 제어) | 비설계 영역(Void cutout + 체결부), **P-norm 응력 제약**, **변위 프로파일(`SPCD`)** 동시 테스트 | 재진입 코너 응력 완화율(Kratos 정밀 $\sigma_{\text{vM}}$ 검증), `SPCD` 반력 일치성 | 
| **`S04`** | **3D Multi-Load Box/Bridge** (복합 하중) | 굽힘 + 비틀림 + 축력 6-DoF 다중 하중, **RBE2/RBE3** 결합, 가중합 vs KS Min-Max | 다중 하중 균형 강성, RBE2 vs RBE3 국부 응력 비교, Kratos OptApp 대비 가속 배수 | 
| **`S05`** | **제조 공정 제약 통합 검증 블록** | 동일 하중 조건에 `Single/Split Draw`, `Extrusion`, `AM 45° Overhang`, `Cyclic Symmetry` 개별·조합 적용 | 언더컷/오버행 위반율 `= 0%`, 공정 제약 유무에 따른 컴플라이언스 트레이드오프 및 시간 비교 | 
| **`S06`** | **3D True Half-MBB Beam** (6종 솔버 vs Kratos) | `30×6×10` (`10 mm`, `1,800` el, `7,161` DoF), `x=0` `ux=0` + 우하단 `uz=0` 분리 롤러 BC, OC 35회 | **6/6 통과** (`hidenn_pcg C0 8.6s err=0.00% IoU=100.0%`, `kratos_only 28.4s 0.00%/100.0%`, `hidenn_td ON 2.33%/90.7%` vs `OFF 3.01%/88.5%`, `pcg C1 0.07%/91.6%`) | 
| **`S07`** | **3D Arch Bridge** (6종 솔버 · 분리 컬러바) | `30×6×10` (`10 mm`, `1,800` el), 상판 `Fz=-2000 N`, `Pinned-Pinned` vs `Pinned-Roller` 분리 핀선 BC, 독립 MPa 컬러바 | `pcg C0`·`kratos_only` **`0.00%/100.0%`**, `PP td ON 1.30%/87.6%` (`OFF 23.83%/73.9%`), `PR td ON 91.61%/56.6%` (`OFF 340.31%/51.3%`), `pcg C1 PP 149.45%/88.2%`·`PR 57.52%/84.4%` | 
| **`S08`** | **3D Pure Torsion & Michell** (6종 솔버 · 독립 컬러바) | 순수 비틀림 `20×8×8` (`Mx=100 N·m, vf=0.46`) + Michell 외팔보 `24×6×12` (`Fz=-1000 N, vf=0.30`), 독립 MPa 컬러바 | 비틀림 **6/6 통과** (`pcg C0 2.6s 0.00%/100.0%`, `pcg C1 0.02%/98.6%`, `td ON 0.41%/97.7%`); Michell `pcg C0 7.3s 0.00%/100.0%`, `pcg C1 0.12%/85.3%`, `td ON 7.81%/79.7%` (`OFF 17.83%/76.3%`) | 
| **`S09`** | **이중 원통 허브 로봇 링크** (`CAD STL + Kratos Polish`) | `40×8×12` (`14,391 DoF`, `from_robot_hub_link`), `hidenn_pcg` + `Kratos Polish` + 수밀 STL + Track B | `hidenn_pcg IoU=100.0%`, `Kratos Polish C 355.7→303.6`, 수밀 STL `3,600 tris / ΔV 0.56%`, Track B `dC/dX 2.27e-10` |
| **`S10~S15`** | **고해상도 3-Way TO 6종** (`M09~M14`, `v3.18.0`) | `3,584~4,608` el (`13,311~16,731 DoF`, 28회): 테이블·GE 브래킷·중공 비틀림·C-프레임·벨크랭크·포털 | **`Track A+PC+RB+ITD` 6/6 오차 `0.00%` · IoU `100.0%` · `1.33~4.30×` 고속** (`c_opt == c_py == c_kratos`) |

* **빠른 시작 및 오프라인 HTML 해설 포털**: `examples/quickstart_high_level_api.py` (`18×8×8`, `outputs/quickstart/`)와 ~~전 33종 예제(`QS` + `H01~H16` + `S01~S09` + `D01~D07`, 총 34개 HTML)~~ → **전 59종 예제(`QS` + `H01~H17` + `P01~P12` + `S01~S15` + `D01~D07` + `T01~T06` + `RB_TO`)**의 PNG 대시보드·친절한 해설을 묶은 오프라인 포털(`examples/benchmark_guides.py` → `outputs/index.html`, **총 60개 HTML**)이 자동 생성됩니다.

#### Stage 2: 동적 하중 · MBD · ESL 벤치마크 스위트 (`examples/stage2_dynamic/`)

| 예제 ID | 동적 벤치마크 문제 | 테스트 동적 조건 · 제약 | 검증 지표 및 시간 비교 대상 | 
| ----- | ----- | ----- | ----- | 
| **`D01`** | **고유진동수 최대화 & FRF 빔** | 외팔보/양단지지보 1차 고유진동수 최대화($\max f_1$) + 조화 가진 주파수 응답(FRF) 최소화 | 1D-TD / CMS vs Kratos Eigenvalue $f_1 \dots f_3$ 오차 및 해석 시간 비교 | 
| **`D02`** | **과도 충격·사인파 하중 ESL TO** | 반사인(Half-sine) 충격파 및 공진 근접 사인파 시변 하중 + Outer ESL 재추출 루프 | **Kratos Implicit Dynamic(Bossak/Newmark-**$\beta$**)** 전 구간 최대 동적 변위·응력 교차검증 | 
| **`D03`** | **로봇 프레임 MBD 6-DoF + 관성력 실증** | `data/profiles/*.csv` 5종(70 kgf 보행·주행·착지) 개별 로드 + D'Alembert 관성력 + $f_1 \ge f_{\min}$ | **5종 프로파일별** 단일 정적 피크 TO vs 동적 ESL TO의 Kratos Implicit Dynamic 실 응력·변위·DAF 교차검증 | 
| **`D04`** | **다중 동작 통합 & 모션 변경 초고속 재최적화** | `data/profiles/` 5종 중 복수 동작 통합 TO(보행+주행+착지) + 미학습(OOD) 신규 프로파일 입력 시 Warm-Start 재최적화 | 프로파일 전환 시 Cold Kratos 단독 TO 대비 가속 배수(`>= 10×`) 및 전 프로파일 Kratos 검증 게이트 통과율 | 
| **`D05`** | **ESL 초월 모달 과도 수반법 공정 Ablation (`Done`)** | `32×8×12` 이중 원통 허브, `1-pln-y` 대칭, 공통 S1 ESL → `nlopt_ccsaq` 비교: Case 1 공진 근접 & Case 2 `leg_jump_landing_70kg.csv` | **4/4 `Conn=OK`** · Kratos `10.4.4` Bossak 검증: C1 `f1 444.3→454.1 Hz / P99 +0.60%`, C2 `U_mean +0.28% / P99 +0.59% / u +0.29%` |
| **`D06`** | **4D Space-Time PGD / CMS / 1D-TD 고유모드 실증 (`Done`)** | `16×6×6` + `20×6×6` Phase 5C ST-PGD · 4-Slab 충격 · `10,001` 스텝 압축 · CB CMS | ST-PGD `6.13e-04`, 4-Slab 경계 점프 `4.17e-15`, `10,001` 스텝 `64.2×` 압축, CB CMS `14.79×`, 1D-TD `f1 err=0.126%` |
| **`D07`** | **이중 원통 허브 70 kgf 점프 착지 3-Way 실증 (`Done`)** | `36×8×12` 허브, `leg_jump_landing_70kg.csv`(15 ms, 3.2 BW), 정적 피크 vs ESL vs Beyond-ESL + Kratos Bossak + STL | **`3/3 Conn=OK`**, `DAF=1.0005`, ESL `u=0.1979 mm / f1=436.5 Hz`, Beyond-ESL `min_freq_hz` 가드레일 필요성 실증 |

#### Stage 2 기본 제공 70 kgf 휴머노이드 하체 링크 MBD 프로파일 (`data/profiles/`)

초기 실측 MBD 데이터가 없는 환경에서도 `D03`·`D04` 동적 위상최적화 및 정적 피크 vs 동적 ESL 비교를 즉시 실행할 수 있도록, 생체역학·휴머노이드 보행/주행 문헌(Hamner & Delp 2013, Stergiou et al., Cereatti et al. 2024, Winter 보행 기준)을 토대로 **체중 70 kgf (**$1\,\text{BW} = 686.7\,\text{N}$**)** 기준 하체 링크 5종 프로파일(`1000 Hz`, `dt=1 ms`)을 내부 표준 단위계(`mm-N-s-MPa-tonne`)로 기본 탑재합니다 (`src/wht_hto/mbd/locomotion_profiles.py`로 임의 체중 재생성 가능).

| 프로파일 (`data/profiles/`) | 길이 (`dt=1 ms`) | 최대 축력 $|F_x|$ | 최대 피치 모멘트 $|M_y|$ | 최대 축가속도 $|a_x|$ | 문헌 근거 (70 kg, $1\,\text{BW}=686.7\,\text{N}$) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `shank_walking_70kg.csv` | 1.05 s (1051 step) | 881 N | 105.0 N·m | 3.0 g | 보행 발목 PF \~1.5 N·m/kg, 경골 충격 \~3 g |
| `shank_running_70kg.csv` | 0.72 s (721 step) | 1,682 N | 191.8 N·m | 8.5 g | 주행 수직 GRF 2.1–2.6 BW, 발목 PF 2.74 N·m/kg, 충격 3–11 g |
| `thigh_running_70kg.csv` | 0.72 s (721 step) | 1,614 N | 176.4 N·m | 4.5 g | 주행 무릎 신전 2.52 N·m/kg, 스윙 말기 제동 모멘트 반영 |
| `ankle_multigait_70kg.csv` | 1.00 s (1001 step) | 1,717 N | 191.8 N·m | 9.5 g | 보행→주행 전환 발목 족저굴곡 + 내반/외반 모멘트 |
| `leg_jump_landing_70kg.csv` | 0.40 s (401 step) | 2,294 N | 223.7 N·m | 11.0 g | 점프 착지 급충격(3.2 BW, 상승 15 ms) — 정적 vs 동적 ESL 비교용 |

* **프로파일 경로 및 예제별 개별 실행·검증 절차**:

  * 저장 경로(저장소 루트 기준): `data/profiles/shank_walking_70kg.csv`, `data/profiles/shank_running_70kg.csv`, `data/profiles/thigh_running_70kg.csv`, `data/profiles/ankle_multigait_70kg.csv`, `data/profiles/leg_jump_landing_70kg.csv` (재생성 모듈: `src/wht_hto/mbd/locomotion_profiles.py`).

  * **개별 프로파일 실증 (`examples/stage2_dynamic/d03_robot_frame_mbd_proof.py`)**: 위 5종 프로파일을 순회(또는 `--profile <경로>` 지정)하여 각 프로파일별로 ① `load_mbd_csv(..., input_units="mm_N_s")` 로드 및 6-DoF RBE 합력 정합(`dF=0, dM=0`), ② D'Alembert 관성하중 + Newmark-$\beta$ 과도해석 및 ESL 임계 시점 추출, ③ **단일 정적 피크 TO vs 동적 ESL TO** 결과 형상 도출, ④ **Kratos `10.4.4` Implicit Dynamic** 전 시계열 독립 검증(최대 von Mises 응력, 최대 변위, 동적 증폭계수 DAF, 1차 고유진동수 $f_1$, 3D 연결성 게이트)을 각각 산출해 `outputs/stage2/<profile_stem>/`에 요약 JSON 및 솔리드 3D 복셀 응력 플롯으로 저장합니다.

  * **다중 동작 통합 및 전환 실증 (`examples/stage2_dynamic/d04_multi_motion_reopt.py`)**: `shank_walking_70kg.csv` + `shank_running_70kg.csv` + `leg_jump_landing_70kg.csv` 3종을 통합 최적화한 뒤, 미학습 동작(`ankle_multigait_70kg.csv` 또는 체중/속도 변경 신규 프로파일) 입력 시 Warm-Start + `C-HiDeNN-TD` 초고속 재최적화 시간과 Kratos 검증 통과율을 정량 비교합니다.

* **단위계 정책 (`mm-N-s-MPa-tonne` 단일 고정 + 입력 경계 자동 변환)**: 솔버 코어 내부는 `mm`, `N`, `s`, `MPa`, `tonne` (`tonne/mm³`) 단일 일관 단위계로 고정해 단위 혼선 버그를 원천 차단합니다. 단, 사용자 편의를 위해 물성 밀도는 `density_kg_m3`(`2700 kg/m³` → `2.7e-9 tonne/mm³`)로 입력받고, MuJoCo SI CSV 입력은 `load_mbd_csv(..., input_units="mujoco_si")` 경계에서 모멘트(`N·m → N·mm`, ×1000)와 선가속도(`m/s² → mm/s²`, ×1000)를 자동 변환합니다.

#### 4.5.1 위상최적화(TO) 고속화 3-계층 아키텍처 & SIMP $N_e$차원 한계 정리 (`v3.16.0`)

요소마다 개별 밀도 $\rho_e$를 갖는 자유 형상 **SIMP 위상최적화($N_e$차원 설계변수)**에서는 `Track C` 같은 **저차원 1D 아핀 사전학습으로 임의의 밀도장 $\boldsymbol{\rho} \in [0,1]^{N_e}$ 전체를 직접 추론하는 것은 수학적으로 불가능**합니다. 따라서 **자유 형상 TO**와 **기구 설계 파라메트릭 DOE/최적화**의 고속화 전략을 다음과 같이 명확히 분리·통합합니다.

| 적용 계층 / 방식 | 대상 문제 (설계변수 차원) | 구현 모듈 / API | 핵심 원리 & **`H17` 실측 결과 (`24×6×8`, `4,725 DoF`, 30회 TO)** |
| :--- | :--- | :--- | :--- |
| **Layer 1: 공간 1D 분리 (`Track A`)** | SIMP 내부 매 반복 $k$ ($N_e$차원) | `hidenn_pcg` (`0 B 3D K`) | 학습 데이터 없이 3D 공간 $(x,y,z)$만 1D 분리. `C_FEM=129.8827` (`5.03e-8%`), `IoU=100%`, PCG `8,187`회 (`3.42s`) |
| **Layer 2: On-the-Fly Deflated/Recycled PCG (~~`Track D+E`~~ → `+PC+RB`)** | SIMP 반복 축 $k=1\dots K$ (Data-Free) | `OnTheFlyRBSpace` + `use_pc_rb=True` *(구 `use_rb_recycle` 하위 호환)* | 이전 반복 변위 스냅샷을 슬라이딩 FIFO·2-pass MGS 정직교 기저 $V$로 축적하고 **Saad(2000) / Tang et al.(2009) Deflated PCG**로 모든 탐색 방향을 $K$-직교 유지. **PCG `4,261`회 (`-48.0%`)**, 총 matvec `4,516` (`-44.8%`), **`2.71s`** (`Sparse LU 3.95s` 대비 **`1.46×`**), `C_FEM` 오차 `8.64e-9%`, `IoU=100%`, **Kratos `u_L2=1.19e-12`** |
| **Layer 3: 외부 조건 Warm-Start (`Track B`)** | 외부 전역 변수 $\theta$ ($v_f$, 하중각, 모션) | `INNTDParametricSurrogate` + `warm_start_rho` | 소수 외부 조건에서 최종 위상 $\rho^*(\theta)$ 학습 → `0.37 ms` 초기해 제안 후 **반드시 물리 TO로 마감**(Zero-Shot 금지). **12회 마감**: `C_FEM=130.3631` (`0.370%`), `IoU=88.5%`, PCG `2,370`회 (`-71.1%` vs L1), 온라인 **`1.44s`** (오프라인 `6.62s` 별도) |
| **특징 기반 파라메트릭 DOE/최적화 (`Stage P`)** | 기구 설계변수 2~3D (`치수·모핑·하중·재료`) | `Track B/C/D/E` (`P01~P12`) | 요소 $N_e$개 대신 소수 기구 설계변수(`s_x, β_taper, θ_x, M_x/F_z, ξ_m, E_c/E_s, ν, E/ρ(E), α_F/θ_F`)로 정의하여 DOE 및 `SLSQP`를 수십~수백 배 가속 (`dev_log/plan_mechanical_doe_opt_12benchmarks_20261225.md`) |

> **실측 수치 발견 기록 (`u_init` 단독 vs 진성 `Deflated PCG`)**: 고대비 SIMP(`E_min/E0=1e-9`)에서는 갤러킨 투영 `u_rb`를 초기해 `u_init`으로만 넘기면 공극 경계 오차 때문에 Block-Jacobi PCG 반복수가 오히려 증가(`-5.1% ~ -0.9%`)했습니다. 이를 **매 PCG 반복마다 `V`를 $K$-직교 소거하는 진성 `Deflated PCG`**로 전환하자 단숨에 **`-48.0%` PCG 반복 / `-44.8%` 총 matvec / `1.46×` 벽시계 가속**이 달성되었습니다.

#### 4.5.2 Stage T: 하중·고정부 변화 TO 추론 및 고속 재최적화 6대 벤치마크 (`T01~T06`, `Done`)

`examples/stage_t_parametric_to_transfer/` · 코어 `optimization/parametric_to_surrogate.py` (`ParametricTOSurrogate`) — 동일 설계 영역에서 하중(각도·크기[응력제약]·비틀림/굽힘 비율·위치) 및 고정부(지지 위치·구속 전환) 변화 시 `Cold fem_3d` vs `Zero-Shot INN-TD (0회)` vs `Warm+RB-TO+ITD (K=8~18회)` vs `Cold RB-TO+ITD` 4-Way 비교를 **Kratos `10.4.4`**로 독립 검증합니다. 상세 계획: [`dev_log/plan_stage_t_parametric_to_transfer_20261226.md`](../dev_log/plan_stage_t_parametric_to_transfer_20261226.md) · 통합 스코어카드: [`outputs/stage_t/stage_t_scorecard.md`](../outputs/stage_t/stage_t_scorecard.md).

| ID | 변화 축 | 모델 / 격자 | 학습 스냅샷 (오프라인) | ZS Gate | Warm Gate | ID 평균 ZS (IoU / Err) | ID 평균 Warm (IoU / Err / 가속비) | OOD / `BC_TYPE` Warm | $N_{\text{be}}$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T01`** | 끝단 하중 각도 $\theta$ | 3D 외팔보 (`24×6×10`, `5,775 DoF`) | 5점 `[-60..60]°` (`25.28s`) | `No-Go` | **`No-Go`** | 80.3% / 13.0% | **81.3% / 3.32% / 1.9×** | `+75°`: 43.6% / 37.56% | 10 |
| **`T02`** | 하중 크기 $s$ (응력 제약) | 3D L-브래킷 (`16×4×16`, `4,335 DoF`) | 4점 `[0.80..1.40]` (`33.24s`) | `No-Go` | **`Conditional-Go`** | 86.2% / 66.3% | **86.5% / 3.88% / 2.5×** | `1.55×`: 86.1% / 8.35% | 8 |
| **`T03`** | 굽힘/비틀림 비율 $\alpha$ | 3D 관통 홀 프레임 (`28×8×8`, `7,047 DoF`) | 5점 `[0.0..1.0]` (`28.06s`) | `No-Go` | **`Conditional-Go`** | 82.0% / 19.2% | **83.8% / 6.27% / 2.3×** | `1.15`: 82.4% / 19.24% | 8 |
| **`T04`** | 상판 하중 위치 $\xi_L$ | 3D 포털 거더 (`30×6×10`, `7,161 DoF`) | 5점 `[0.20..0.80]` (`24.66s`) | `No-Go` | **`Go`** | 78.4% / 52.1% | **92.2% / 1.54% / 2.2×** | `0.12`: 71.2% / 21.60% | 8 |
| **`T05`** | 고정부 위치 $\xi_{BC}$ + 전환 | 3D 브래킷/아치 (`28×6×10`, `6,699 DoF`) | 4점 `[0.15..0.45]` (`18.98s`) | `No-Go` | **`Go`** | 78.5% / 85.9% | **96.0% / 0.35% / 2.5×** | `0.55`: 66.9%/6.70% · `Roller`: 65.2%/244.46% | 7 |
| **`T06`** | 2D 복합 $(\theta, \xi_{BC})$ | 3D GE 브래킷 (`24×8×10`, `7,425 DoF`) | `3×3` `9점` (`28.43s`) | `No-Go` | **`Conditional-Go`** | 62.7% / 135.0% | **86.3% / 5.57% / 4.6×** | `(+60°,0.40)`: 69.8% / 51.22% | 5 |

> **핵심 공학적 결론 (`T01~T06`, 전 쿼리 `Kratos 10.4.4` · `Conn=OK`)**: ① **무제약 하중 크기 불변성**: `T02` 사전 검증 `0.5× vs 2.0×` **`IoU=100.0%`**(응력·좌굴 등 크기 의존 제약이 활성일 때만 위상이 변함). ② **Zero-Shot 단독 인증 불가**: `1.3~3.0 ms`로 빠르지만 `Go 0/6`(`No-Go 6/6`)이므로 **오직 Warm-Start 시드로만 사용**. ③ **`Warm+RB-TO+ITD` 실효성**: 연속 내삽(`ID`) 구간에서 `Go 2 · Cond 3 · No-Go 1` (`T04` `92.2% / 1.54% / 2.2×`, `T05` `96.0% / 0.35% / 2.5×`, `T06` `86.3% / 5.57% / 4.6×`, `T02` `86.5% / 3.88% / 2.5×`, `0 B 3D K`). ④ **이산 구속 전환·강한 OOD 한계**: `T05 Pinned→Roller`(`65.2% / 244.46%`) 및 큰 각도 외삽(`T01 +75°`, `T06 +60°`)은 단기 Warm 보정이 불충분하므로 반복 상향 또는 `Cold RB-TO`(`IoU=100.0%`, `0 B 3D K`) 폴백을 권장.
>
> **IoU 차이 원인 & 2-트랙 실무 추천**: 상세 부호 포함 `ΔC%` 대조표는 [`dev_log/analysis_stage_t_fem_vs_surrogate_20261226.md`](../dev_log/analysis_stage_t_fem_vs_surrogate_20261226.md) 참조 — **1순위 범용 기본 `Cold RB-TO`**(`hidenn_pcg`+`use_rb_recycle`+`use_itd_bc`, **`IoU 100.0% / ΔC 0.00%`**, `T06 2.3~2.4×`·`S10~S15 1.3~4.3×`), **2순위 ID 반복 탐색 `Warm+RB-TO+ITD`**(온라인 **`1.8~4.6×`**, `N_be=5~10회`; OOD·구속 전환은 `Cold RB-TO` 폴백).

#### 4.5.3 통일 Track 체계 정의 · 원 논문 매핑 · 13-Track 동일 조건 실측 비교 (`v3.24.0`)

> 전용 통합 HTML 리포트(6-Track 3D 위상 비교 PNG 포함): [`outputs/stage_t/cold_rb_to_vs_fem_guide.html`](../outputs/stage_t/cold_rb_to_vs_fem_guide.html) · 매트릭스 원본: [`outputs/stage_t/track_matrix_comparison.md`](../outputs/stage_t/track_matrix_comparison.md)

**① 전 Track 조합(16종) 기술적 설명 테이블**

| Track 공식명 (구 별칭) | 사전학습 | `+ITD` | `3D K` | 핵심 알고리즘 | 적용 범위 / 장·단점 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Track FEM`** *(Cold fem_3d)* | 0회 | 미사용 | Sparse LU | 3D 전역 행렬 조립 직접해 | 기준 정답선 / 대격자 $O(N^2)$ 병목 |
| **`Track A (TD-Base)`** *(구 `INN=OFF`)* | 0회 | 미사용 | `0 B` | `pgd_preset="base"` ($M\le 12$, $M\times M$, BF 0, `tol=1e-3`) | 원 논문 기본 / CPU 고대비 오차 큼 |
| **`Track A (TD-Balanced)`** *(신규 권장)* | 0회 | 미사용 | `0 B` | `pgd_preset="balanced"` ($M\le 16$, $3M\times 3M$, `1×Top-3`, `tol=2e-3`, `v3.29.0` 1D 캐시·Warm-Start) | **`Refined` 대비 `2.4~2.9×` 단축 · `≥42k DoF` 단일 탄성 최속(`121k: 0.40s/1.5 MB`)** (`0/1` TO는 Kratos 필수) |
| **`Track A (TD-Refined)`** *(구 `INN=ON`)* | 0회 | 미사용 | `0 B` | `pgd_preset="refined"` ($M\le 24$, $3M\times 3M$, `2×Top-6`, `tol=1e-4`, `v3.29.0` 1D 캐시·Warm-Start) | TD 최고 정밀 (`24×8×10` 15it TO `IoU 81.0%`) · `0/1` TO는 Kratos 필수 |
| **`Track A (TD-Bal)+ITD`** *(`v3.24.0`)* | 0회 | 사용 | `0 B` | 정확 그래프 컬러링 `+ITD` 순수 PGD-ALS ($M\le 16$, CP 오차 `0`, `0.0` 누설, `v3.29.0` `init_modes` Warm-Start) | `TD-Bal` 대비 오차↓ (`T06 97.1%`, `24×8×10` TO **`90.1%`**) / `0/1` TO는 `A+PC+RB`가 우위 |
| **`Track A (TD-High48)+ITD`** *(`v3.24.0`)* | 0회 | 사용 | `0 B` | 정확 그래프 컬러링 `+ITD` 순수 PGD-ALS ($M\le 48$, `2×Top-6`, `tol=1e-4`) | `T06 99.6%/+0.00%` 실증 / CPU `0.08~0.10×` |
| **`Track A (PCG)`** | 0회 | 미사용 | `0 B` | 1D 비조립 `matvec` + 3×3 Jacobi PCG | `IoU 100%` / 단일 초기해 |
| **`Track A (PCG)+ITD`** | 0회 | 사용 | `0 B` | `Track A (PCG)` + SDF 블렌딩 강제 BC | 곡면/비평면 BC 누설 `0.0` |
| **`Track A+PC+RB`** *(구 `A+D+E`)* | 0회 | 미사용 | `0 B` | `A(PCG)` + `+PC`(잔차게이트) + `+RB`(Deflated RB) | **직교 H8 최고 속도 (`1.25~3.09×`)** |
| **`Track A+PC+RB+ITD`** *(구 Cold RB-TO)* | 0회 | 사용 | `0 B` | `Track A+PC+RB` + SDF 블렌딩 강제 BC | **범용 1순위 (`IoU 100%, 1.38~4.30×`)** |
| **`Track B (Zero-Shot)`** | 스냅샷 | 미사용 | `0 B` | POD + 국부 1D C-HiDeNN 보간 | `1.6~2.7 ms` 시드 전용 (`Go 0/6` 금지) |
| **`Track B+ITD`** | 스냅샷 | 사용 | `0 B` | 고정 배경 격자 POD + SDF 강제 BC | FE 형상·홀 변화 (`H08`) 전용 |
| **`Track B+PC+RB`** *(구 `B+A+D+E`)* | 스냅샷 | 미사용 | `0 B` | `Track B` 시드 + `A+PC+RB` 보정 (8회) | ID 연속 반복 탐색 (`1.7~4.3×`) |
| **`Track B+PC+RB+ITD`** *(구 Warm+RB-TO)* | 스냅샷 | 사용 | `0 B` | `Track B` 시드 + `A+PC+RB+ITD` 보정 (8회) | **ID 반복 2순위 (`1.7~4.7×`)** |
| **`Track C`** *(4D/5D A Priori)* | 0회(아핀) | 미사용 | `0 B` | 공간+파라미터 아핀 1D 분리 ALS | FE 소수 변수 전용 (`SIMP N_e` 불가) |
| **`Track C+ITD`** | 0회(아핀) | 사용 | `0 B` | `Track C` + SDF 블렌딩 강제 BC | FE 아핀+곡면/홀 (`H04/H08`) 전용 |

**② 원 논문 방식 vs 타 분야 결합 vs WHT-HTO 독자 확장 정의 테이블**

| Track / 레이어 | 구분 | 원 논문 / 문헌 근거 | WHT-HTO 구현 모듈 / API |
| :--- | :---: | :--- | :--- |
| **`Track A (TD-Base)`** | **원 논문 (순수)** | *Li et al. (2023)*, Comput. Mech. 72:363 — `C-HiDeNN-TD-TO` | `hidenn_td, pgd_preset="base"` *(구 `inn_enhanced=False`)* |
| **`Track A (TD-Balanced)`** | **3단 프리셋 (권장)** | PGD 분해 모드($M\le 16$) · $3M\times 3M$ · `1×Top-3` Back-Fit | `hidenn_td, pgd_preset="balanced"` |
| **`Track A (TD-Refined)`** | **원 논문 보강** | *Park et al. (2023)* / *Guo et al. (2025)* — $3M\times 3M$·`2×Top-6` | `hidenn_td, pgd_preset="refined"` *(구 `inn_enhanced=True`)* |
| **`+ITD` 직교 레이어** | **원 논문 (침지 BC)** | *Zhang et al. (2026)* — Immersed Tensor Decomposition | `use_itd_bc=True` (`itd_sdf_blending.py`) |
| **`Track B (INN-TD)`** | **원 논문 (데이터)** | *Park et al. (2025)* Nat. Commun. / *Guo et al. (2025)* ICML | `ParametricTOSurrogate` (`rom_inn_surrogate.py`) |
| **`Track C (4D/5D)`** | **원 논문 (A Priori)** | *Guo et al. (2024)* arXiv:2409.00329 — S-T-P 분리 | `parametric_chidenn_td.py` |
| **`+PC` 옵션 레이어** *(구 Track D)* | **WHT-HTO 독자 결합** | Predict-Correct: 예측 + Matrix-Free 잔차 게이트 + PCG 보정 | `use_pc_rb=True` / `predict_and_correct.py` (`H15`) |
| **`+RB` 옵션 레이어** *(구 Track E)* | **타 분야 결합 (RBM)** | *Saad (2000)* / *Tang et al. (2009)* Deflated/Recycled PCG | `use_pc_rb=True` / `OnTheFlyRBSpace` (`H16`) |

**③ 동일 조건 13-Track × 4쿼리 실측 비교표 (`Kratos 10.4.4`, `v3.24.0` `TD-Bal/High48+ITD` 추가 실측, 전 쿼리 `Conn=OK`, `T01=21.18s / T06=24.43s` 오프라인)**

| Track (`반복`) | `T01 θ=+15° (ID)` (`t / × / ΔC / IoU`) | `T01 θ=+75° (OOD)` (`t / × / ΔC / IoU`) | `T06 (+20°,0.22) (ID)` (`t / × / ΔC / IoU`) | `T06 (+60°,0.40) (OOD)` (`t / × / ΔC / IoU`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Track FEM`** (`24`) | `4.91s / 1.00× / 0.00% / 100.0%` | `5.09s / 1.00× / 0.00% / 100.0%` | `7.46s / 1.00× / 0.00% / 100.0%` | `7.97s / 1.00× / 0.00% / 100.0%` |
| **`Track A (TD-Base)`** (`24`) | `13.57s / 0.36× / +63.70% / 69.9%` | `17.64s / 0.29× / +54.00% / 75.5%` | `13.82s / 0.54× / +6.95% / 92.0%` | `15.96s / 0.50× / -0.33% / 85.0%` |
| **`Track A (TD-Balanced)`** (`24`) | **`25.90s / 0.19× / +20.86% / 80.4%`** | **`23.67s / 0.22× / +29.08% / 82.9%`** | **`26.82s / 0.28× / +3.24% / 92.8%`** | **`26.55s / 0.30× / -0.86% / 93.9%`** |
| **`Track A (TD-Refined)`** (`24`) | `64.55s / 0.08× / +4.01% / 83.0%` | `69.58s / 0.07× / +28.09% / 84.6%` | `77.63s / 0.10× / +0.70% / 97.5%` | `64.26s / 0.12× / -0.13% / 97.9%` |
| **`Track A (TD-Bal)+ITD`** (`24`) | `23.58s / 0.21× / +6.64% / 86.7%` | `21.80s / 0.23× / +32.08% / 80.0%` | `27.34s / 0.27× / +2.20% / 97.1%` | `32.29s / 0.25× / -0.71% / 96.7%` |
| **`Track A (TD-High48)+ITD`** (`24`) | **`62.86s / 0.08× / +2.64% / 90.2%`** | **`62.19s / 0.08× / +6.51% / 89.8%`** | **`76.79s / 0.10× / +0.00% / 99.6%`** | **`78.87s / 0.10× / +0.08% / 99.6%`** |
| **`Track A (PCG)`** (`24`) | `4.65s / 1.06× / 0.00% / 100.0%` | `4.08s / 1.25× / 0.00% / 100.0%` | `3.25s / 2.30× / 0.00% / 100.0%` | `2.81s / 2.84× / 0.00% / 100.0%` |
| **`Track A (PCG)+ITD`** (`24`) | `4.04s / 1.22× / 0.00% / 100.0%` | `3.52s / 1.45× / 0.00% / 100.0%` | `2.99s / 2.50× / 0.00% / 100.0%` | `3.19s / 2.50× / 0.00% / 100.0%` |
| **`Track A+PC+RB`** (`24`) | **`3.94s / 1.25× / 0.00% / 100.0%`** | **`2.58s / 1.97× / 0.00% / 100.0%`** | **`2.73s / 2.73× / 0.00% / 100.0%`** | **`2.58s / 3.09× / 0.00% / 100.0%`** |
| **`Track A+PC+RB+ITD`** (`24`) | **`3.57s / 1.38× / 0.00% / 100.0%`** | **`2.31s / 2.21× / 0.00% / 100.0%`** | **`2.49s / 2.99× / 0.00% / 100.0%`** | **`2.89s / 2.76× / 0.00% / 100.0%`** |
| **`Track B (Zero-Shot)`** (`0`) | `1.68ms / 2929× / +5.95% / 91.2%` | `1.56ms / 3272× / +165.51% / 36.8%` | `2.69ms / 2768× / +93.28% / 72.0%` | `1.62ms / 4918× / +302.75% / 44.2%` |
| **`Track B+PC+RB`** (`8`) | `2.83s / 1.74× / -1.87% / 93.2%` | `2.31s / 2.21× / +37.56% / 43.6%` | `2.06s / 3.61× / +2.20% / 93.2%` | `1.86s / 4.27× / +51.22% / 69.8%` |
| **`Track B+PC+RB+ITD`** (`8`) | `1.97s / 2.49× / -1.87% / 93.2%` | `1.90s / 2.68× / +37.56% / 43.6%` | `1.59s / 4.68× / +2.20% / 93.2%` | `1.77s / 4.51× / +51.22% / 69.8%` |

> **핵심 실측 인사이트 (`v3.24.0` 갱신)**: ① **`+ITD` 진성 A-직교 Deflated PCG 연결 완료 (표준 5노트 `T01` 무누수 재측정)**: `Track A+PC+RB+ITD`가 기존 대비 **`5.0~46.2%` 단축**되어 `T01 ID 1.38× / OOD 2.21×`, `T06 ID 2.99× / OOD 2.76×` (`IoU 100.0% / ΔC 0.00%`, `0.0` BC 누설)를 달성하며 직교 `Track A+PC+RB`와 동등 이상의 성능을 기록. ② **정확 그래프 컬러링 순수 `-TD` + `+ITD` (`v3.24.0`, CP 오차 `0.0`)**: `Track A (TD-High48)+ITD`($M\le 48$)는 **`T06 ID/OOD IoU 99.6% / ΔC +0.00%·+0.08%`**, `T01 ID 90.2% / +2.64%`, `T01 OOD 89.8% / +6.51%`(`leak=0.0`)로 순수 `-TD` 정확도 격차를 크게 해소했으나, ~~CPU 실행 시간이 **`62.19~78.87s (0.08~0.10×)`**로 `Track A+PC+RB+ITD`(`2.31~3.57s`) 대비 **`17.6~30.8×` 느림**~~ *(※ 소·중형 `5.7k~7.4k DoF` · 캐시/Warm-Start 도입 전 `v3.24.0` 수치)*. ③ **`solver_mode="auto"` 실측 크로스오버(`6,000 DoF`)**: `T06 (7,425 DoF)` 기본값 호출만으로 `fem_3d 11.48s → auto(hidenn_pcg, use_pc_rb=True) 3.86s (2.97×)`, `ΔC=-0.0000%`, `IoU=100.00%` 자동 달성(`use_beyond_esl`·응력/고유진동수 NLopt·비-ITD SPCD는 직접 LU 보호 가드로 `fem_3d` 유지). ④ **원 논문 `Track A (TD-Base→Balanced→Refined)`** 3단 파레토 및 `Track B` OOD 주의(`T01 OOD +37.56% / 43.6%`, `T06 OOD +51.22% / 69.8%`) 유지. ⑤ **고해상도 `S10~S15` (`13k~17k DoF`)** `Track A+PC+RB+ITD` `1.33~4.30×` (`IoU 100% / 0.00%`).
>
> **v3.29.0 개정 주석 (공정 보강 및 대형 스케일 재측정 → `§4.5.3 ⑨` 참조)**: 위 `v3.24.0`의 `17.6~30.8×` 열세 결론은 **1D 모드 캐시·BLAS·CP/PGD Warm-Start 도입 이전의 소·중형(`5.7k~7.4k DoF`) 급경계 `0/1` 위상 측정치**였습니다. `v3.29.0` 최적화 후 단일 `PGD-ALS`는 **`4.86×` cold / `12.8×` warm** 가속되었고, **`≥42k DoF` 대형 정형 3D(균일/공동) 단일 탄성 해석에서는 CPU에서도 `TD-Bal`이 `PyPARDISO`·`GMG-Gal-V`·`BJ-PCG`를 모두 역전**합니다(`121,875 DoF` 균일 **`0.403s / 1.5 MB`**, `GMG` 대비 `4.54×` 빠르고 메모리 `75×` 절감). 다만 소·중형 급경계 `0/1` TO(`24×8×10`, 15it)에서는 CP 오차(`0.132`)로 인해 여전히 `FEM (PyPARDISO)` `3.04s (100%)` · `A+PC+RB` `3.97s (100%)`가 우위이며, `TD-Bal+ITD`는 `cp_err=0.0`으로 `IoU 90.1%` (`11.47s`)까지 회복합니다.

**④ 실무 운영 가이드: ID 학습 범위 설계(OOD 방지) vs 비아핀 경계조건(`+ITD`) 처리 기준 (`v3.22.1`)**

| 구분 | 핵심 원리 · API 경로 | 실무 운영 규칙 & 한계 |
| :--- | :--- | :--- |
| **아핀 1D 텐서 분리** *(하중각 $\theta$, 재료 $E,\nu$)* | $\mathbf{f}(\theta)=\cos\theta\,\mathbf{f}_x+\sin\theta\,\mathbf{f}_z$ (`AffineLoadTerm4D`, `solve_parametric_chidenn_td_4d` / `solve_parametric_itd_4d`) | 공간 텐서와 1D 변수 함수가 곱셈으로 완전 분리되어 스냅샷 0장 순수 4D 텐서 연산(`Track C / C+ITD`)이 성립. |
| **임의 형상 · 고정 임의 BC** *(STL/CAD, 롤러·핀)* | `DesignProblem.from_surface_mesh()`(배경 격자 + 서브셀 $\alpha$ + 비음수 HALS CP 분해) · `build_separated_bcs_from_fixed_dofs()`(평면 1D 소거 + Rank-1 페널티 합) | 비정형 메쉬를 직교 H8 배경 격자에 침지(Immersed)하여 `0 B 3D K` 분리 연산자 구조 유지. |
| **비아핀 움직이는 BC · SPCD** *($\xi_{\text{BC}}$ 이동, 곡면, 강제변위)* | **`+ITD` SDF 블렌딩** $u=g(\theta)+\phi_{\text{SDF}}(\theta)\,\tilde{u}(\theta)$ (`ITDParametricSurrogate`, `solve_itd_blended_pcg`) | 구속면 자체가 $\theta$에 따라 이동해 단순 1D 곱($X Y Z \Theta$)으로 분할 불가 → 거리함수 $\phi$를 바깥에 곱해 **BC 누설 `0.0`**을 강제하고 내부장 $\tilde{u}$만 1D 보간/PCG 풀이. |
| **ID 범위 확장 (OOD 원천 차단)** *(`Track B+PC+RB+ITD`)* | 설계 변수 범위를 사전에 넉넉히 잡아 전 쿼리를 ID(내삽) 영역에 포함 | **1D 변수(`T01`)**에서는 범위 확장이 매우 효과적(`-60°~+60°` 5점 → `-90°~+90°` 7점). 단, 3대 대가 존재: ① **2D+ 차원의 저주**($n^d$ 폭증), ② **TO 비선형 부재 점프**(성긴 간격 시 ID 내 `Zero-Shot` 저하), ③ **이산적 조건 변경**(`Pinned→Roller`, 신규 볼트홀/하중 추가)은 연속 범위 확장으로 커버 불가. |
| **실전 트랙 선택 기준** | **1~2변수 · 범위 명확 · 10회+ 반복 탐색** → 넓은 ID 범위 **`Track B+PC+RB+ITD`** (`2.5~4.7×`) | **3변수+ · 신규 모델 · 구속 타입 전환 · 소수 회차 탐색** → 사전학습 `0초` **`Track A+PC+RB(+ITD)`** (`2~4.3×`, 전 구간 `IoU 100.0% / ΔC 0.00%`). |

**⑤ 학술 계보 · 핵심 용어 기준 정리 (두 학파 통합 배경 · `INN` · `ID` vs `OOD` · GPU 확장성, `v3.25.0`)**

| 주제 | 핵심 내용 · 문헌 근거 | `WHT-HTO` 설계 반영 & 실무 원칙 |
| :--- | :--- | :--- |
| **두 학파 통합 배경**<br>*(왜 C-HiDeNN 논문에 `A+PC+RB+ITD + GMG`가 함께 안 나오나?)* | • **전통 대형 TopOpt 수치해석 학파**: *Aage, Andreassen, Lazarov, Sigmund (2017, Nature)* Matrix-Free 3D GMG-PCG (11억 복셀 보잉 777 주익), *Wu et al. (2016, IEEE TVCG)* 단일 GPU GMG-TO, *Wang, de Sturler, Paulino (2007, IJNME)* Recycled/Deflated Krylov PCG (`+RB`, *Saad 2000* / *Tang 2009*).<br>• **C-HiDeNN / INN 학파**: *Li et al. (2023)* 순수 1D `-TD` (3D 벡터조차 메모리에 올리지 않는 억~조 DoF·고차원 타깃), *Zhang et al. (2026)* `+ITD` SDF 침지 경계 (`0.0` 누설), *Park et al. (2025, Nature Commun.)* / *Guo et al. (2025, ICML)* `INN-TD`.<br>• **분리된 이유**: C-HiDeNN-TD 논문은 *"순수 1D 텐서곱만으로 3D 벡터 없이 풀이"*라는 기여(Novelty)를 지키려 하므로 3D Matrix-Free PCG·GMG·RB와 결합하지 않음. | **실무 로봇·기계 부품 TO (`5천~수백만 DoF`, 급경계 `0/1` 위상, Kratos 인증 필수)**에서는 두 학파의 최강 기술을 통합한 **`Matrix-Free PCG + GMG + +PC + +RB + +ITD`**가 정확도(`IoU 100% / ΔC 0.00%`)와 속도 모두에서 주력 기본값. ~~*(GPU로 가도 `~수백만 DoF`까지 동일 순위 유지, 억 DoF급 초대형 직교 격자에서만 CP 순수 `Track A (TD)`가 3D 벡터 VRAM 한계를 넘어 역전.)*~~ → **(`v3.29.0` 실측 개정)** **CPU에서도 `≥42k DoF` 대형 정형 3D의 단일 탄성 해석(균일/공동 구조)에서는 개선된 `hidenn_td`가 이미 `PyPARDISO`·`GMG-Gal-V`·`BJ-PCG`를 역전**합니다(`121,875 DoF`: `0.403s / 1.5 MB`, `GMG` 대비 `4.54×` 빠르고 메모리 `75×` 절감). 즉 **단일 대형 부드러운/공동 탄성 = `hidenn_td`**, **급경계 `0/1` TO·최종 인증 = `Matrix-Free PCG + GMG + +PC + +RB + +ITD` + `Kratos 10.4.4`**의 2-Regime 분업이 실측 사실입니다. |
| **`INN`**<br>*(`Interpolating Neural Network`)* | *Park, Saha, Guo, Liu et al. (2025, Nature Communications)* — FEM/C-HiDeNN 국부 형상함수(보간 기저)를 신경망 구조로 정식화. 일반 MLP/PINN과 달리 **학습 샘플 노드를 정확히 통과(Kronecker-delta)**하며 패치 차수($p$)·확장 반경($a$)으로 매끄럽게 보간. | `WHT-HTO`에서는 오직 **`Track B (INN-TD)`** ([`rom_inn_surrogate.py`](../src/wht_hto/solvers/rom_inn_surrogate.py), [`parametric_to_surrogate.py`](../src/wht_hto/optimization/parametric_to_surrogate.py))에만 사용 (`1~3 ms` 시드 생성 전용). `Track A (TD)`의 모드 정밀도는 `pgd_preset="base"\|"balanced"\|"refined"`로 명확히 분리. |
| **`ID` vs `OOD`**<br>*(`ODD` → `OOD`)* | • **`ID` (In-Distribution)**: 학습 범위 **안쪽**(내삽). 예: `T01` `[-60°..+60°]` 학습 후 **`+15°`**, `T06` `[-45°..+45°], [0.15..0.35]` 학습 후 **`(+20°, 0.22)`**.<br>• **`OOD` (Out-of-Distribution)**: 학습 범위 **바깥**(외삽) 또는 미경험 구속 전환. 예: `T01` **`+75°`**, `T06` **`(+60°, 0.40)`**, **`Fixed→Roller`**. | **`Track B`**: `ID`에서 매우 빠름(`2.5~4.7×, IoU 93.2%`), **`OOD`에서 급락**(`T01 OOD IoU 43.6% / +37.56%`, `T06 OOD 69.8% / +51.22%`).<br>**`Track A+PC+RB(+ITD)`**: 사전학습 `0초` 물리 솔버라 **`ID`/`OOD` 전 구간 `IoU 100.0% / ΔC 0.00%`** (`1.25~3.09×`). |
| **전 Track 기록 원칙** | 벤치마크·마스터플랜·요약 리포트 작성 시 주요 항목만 임의로 추리거나 생략하지 않음. | `Track A+PC+RB` (no-ITD) 등 포함 **전체 `13-Track`**(`Track FEM` · `TD 5종` · `PCG 2종` · `A+PC+RB 2종` · `B 3종`)을 항상 누락 없이 전체 기록. |
| **`GMG` 적용·비적용 기준 & 실측 한계**<br>*(`v3.25.1~v3.26.0`, [`GPU_GMG_PORTING_GUIDE.md`](GPU_GMG_PORTING_GUIDE.md))* | • **루프 역할 구분**: 바깥 루프(`n_iter`, TO 형상 반복 → `Track B` 단축) vs 안쪽 루프(`pcg_iters`, 매 스텝 정적 $K\mathbf{u}=\mathbf{f}$ 선형 풀이 → **`GMG`·`+RB`** 단축). V-사이클은 미세 격자 잔주름 2회 다림질 + 거친 격자 큰 굽힘 1회 직접해 + 확대 보간·2회 마무리로 저주파 오차를 제거.<br>• **CPU 실측(`tol=1e-7`, `LU` 대비 `4.9e-11~5.4e-10`)**: 균일 `16×8×8` `102→12it (0.033→0.036s, 4.95× vs LU)` · `24×8×10` `132→14it (0.071→0.060s, 6.30×)` · `32×12×12` `185→14it (0.230→0.134s, 1.72× vs BJ / 15.66× vs LU)`; 실제 `0/1 TO` `24×8×10` `303→41it (std 0.135s / +ITD 0.147s, 0.90~0.97× vs BJ)`. | • ~~기본값 `preconditioner="block_jacobi"` 유지, 대형에서만 수동 `"gmg"`~~ → **저수준 솔버 기본 `"block_jacobi"` / 고수준 `DesignProblem.solve()` 기본 `preconditioner="auto"` (`Smart Auto-Router`, 대형 `≥16k` CPU · `≥10k` CUDA 짝수 격자 자동 `"gmg"` 전환)**.<br>• **비적용/불리 6대 조건**: ① 비정형 CAD Tet4/Tet10 메쉬(→ AMG/PyPARDISO), ② 고주파 FRF($K-\omega^2 M$)·접촉·u-p 안장점 등 비-SPD(→ PyPARDISO `mtype=-2/11`), ③ 극단적 종횡비·강한 이방성(→ 방향성 코서닝/BJ 폴백), ④ 1복셀 초고대비 미로형 `0/1` 위상(→ Galerkin $P^T K P$/AMG), ⑤ 소형 격자(`< 1만 DoF`) & 다중 하중(`Multi-RHS`, 수십 개 동시 해석 → PyPARDISO), ⑥ Free-Free/점 구속 누락 경계(→ PyPARDISO 직접해 가드). |

**⑥ 문제 종류·상태별 이원 Smart Auto-Router 자동 세팅 매트릭스 & 누적 교훈 개정 기록 (`v3.30.0`)**

`DesignProblem.solve()`의 무설정 기본값(`solver_mode="auto"`, `preconditioner="auto"`, `use_itd_bc=None`, `use_pc_rb=None`)이 [`resolve_smart_solver_plan()`](../src/wht_hto/solvers/smart_router.py)을 통해 선택하는 **전 케이스 자동 결정표**입니다. *(원칙: `auto`는 오차 없는 엄밀 물리 솔버 **`Track FEM`** 또는 **`Track A+PC+RB(+ITD)`**만 선택하며 저랭크 `TD-Base`/`Zero-Shot`은 절대 자동 선택하지 않습니다. `v3.30.0`에서 **`PyPARDISO` 활성 시 `50,000 DoF` / `SuperLU`·CUDA 시 `6,000 DoF` 이원 크로스오버**로 재보정했습니다.)*

| # | 문제 종류 / 상태 조건 | `effective_solver` | `preconditioner` | `+PC+RB` | `+ITD` | `direct_backend` (`mtype`) | 자동 팁 / 보호 근거 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1a** | 소·중·준대형 격자 (CPU `PyPARDISO` ON, **`< 50,000 DoF`**) | **`fem_3d`** | `none` | OFF | OFF | **`pypardiso (2)`** | 실측 실제 TO 최속 (`24×8×10 2.82s`, `32×12×12 3.17s`, `48×16×16 6.50s`) |
| **1b** | 소형 격자 (`SuperLU` / CUDA, **`< 6,000 DoF`**) | **`fem_3d`** | `none` | OFF | OFF | `scipy_splu` | 작은 행렬은 직접해가 최속 (`S03` `PyPARDISO` 설치 안내) |
| **2** | 다중 하중 Multi-RHS (`≥ 6`개 & `< 20,000 DoF`) | **`fem_3d`** | `none` | OFF | OFF | `pypardiso (2)` → `splu` | 분해 1회로 다수 RHS 일괄 풀이 (`3LC 24×8×10`: `1.19s vs 6.80s`) |
| **3** | 중형 직교 격자 (`SuperLU` / CUDA, `6,000 ~ 15,999 DoF`) | **`hidenn_pcg`** | `block_jacobi` | **ON** | OFF | `—` (**진성 `0 B 3D K`**) | `assemble_K` `0회`, `IoU 100.0% / ΔC 0.00%`, `S04` 팁 |
| **4** | 대형 짝수 격자 (`PyPARDISO` **`≥ 50k`** / `SuperLU` `≥ 16k` / CUDA `≥ 10k`, 종횡비 `≤ 8`, 하중 `< 10`) | **`hidenn_pcg`** | **`gmg`** *(멀티로드 공유)* | **ON** | OFF | `—` (**진성 `0 B Fine K`**) | $O(N)$ V-cycle + `6~18×` 메모리 절감 |
| **5** | 대형이지만 GMG 불리 (홀수 축만 존재 / 종횡비 `> 8` / 하중 `≥ 10`) | **`hidenn_pcg`** | `block_jacobi` | **ON** | OFF | `—` (**진성 `0 B 3D K`**) | 안전 폴백 + 홀수 격자 시 `S01_ODD_GRID_GMG` 팁 |
| **6** | 비평면 · 롤러 혼합 구속 (`fixed_dofs` 일부 성분 구속 / 비평면 노드셋) | `hidenn_pcg` *(auto 임계 이상)* | `auto` (`BJ/GMG`) | **ON** | **ON** | `—` (`leak=0.0`) | `itd_auto_reason`: 비평면/롤러 자동 감지 |
| **7** | 외부 CAD / STL / OBJ 서브-셀 (`elem_vol_frac` 보유) | **`hidenn_pcg`** | `auto` (`BJ/GMG`) | **ON** | **ON** | `—` (`leak=0.0`) | `fill < 45%` 시 `S02_LOW_FILL_UNSTRUCTURED` 경고 |
| **8** | `SPCD` 강제 변위 (`EnforcedMotionLoadCase`, `auto` 임계 이상 또는 명시적 `hidenn_*`) | **`hidenn_pcg`** | `auto` (`BJ/GMG`) | **ON** | **ON** | `—` (`leak=0.0`) | `use_itd_bc=False` 명시 시 직접 3D K 폴백 표시 |
| **9** | 응력(`max_stress_mpa`) / 고유진동수(`min_freq_hz`) NLopt 제약 | **`fem_3d`** | `none` | OFF | OFF | `pypardiso (2)` → `splu` | 전방·수반 강성 일치 보호 가드 (`auto` 시 `+ITD` 덮어쓰기 차단) |
| **10** | Beyond-ESL (`modal_adjoint` / `direct_adjoint`) | **`fem_3d`** | `none` | OFF | OFF | `pypardiso (2)` → `splu` | 정확 과도 수반 직접해 보호 가드 |
| **11** | Free-Free / 관성 완화 (`fixed_dofs.size == 0`) | **`fem_3d`** | `none` | OFF | OFF | `pypardiso (2)` → `splu` | 강체 모드 보호 (`use_itd_bc=True` 승격 차단) |
| **12** | 비정형 `Tet4` / `Hex8` 메쉬 (`HiDeNNFEMSolver3D`) | `hidenn_fem` | `none` | — | 불필요 | `pypardiso (2)` → `splu` | 체적적합 메쉬는 침지 `+ITD` 불필요 |
| **13** | 고주파 FRF(`K-ω²M`) · Shift-Invert · 안장점(`u-p`) · 비대칭 접촉 | `factorize_sparse` | — | — | — | `pypardiso (-2→11)` | 영대각 빈 행 감지 시 `mtype=11` 자동 무중단 승격 |
| **14** | 동일 형상 1~2변수 `10회+` 반복 탐색 | `ParametricTOSurrogate` | `auto` | **ON** | 선택 | — | **`S04` 추천 팁** (`Track B+PC+RB+ITD`, `2.5~4.7×`) |
| **15** | 대형 정형 3D(`≥ 42k DoF`) **단일 부드러운/공동 탄성** | `hidenn_td` *(수동 추천)* | `none` | OFF | 선택 | `—` (`0 B 3D 벡터`) | **`S05_LARGE_SMOOTH_TD` 팁** (`121k: 0.40s / 1.5 MB`, `0/1` TO는 Kratos 필수) |

**실측 `PyPARDISO` (mkl_rt 1회 캐싱 적용 후 warm, Windows 11, MKL `2026.3.0`) vs `SuperLU` vs `GMG` (`tol=1e-7`)**

| 격자 (DoF) | `SciPy SuperLU` | `PyPARDISO (mtype=2)` | `PyPARDISO (mtype=11)` | `GMG V-cycle` (`pgd_modes=0`) | `err vs LU` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `16×8×8` (`4,131`) | `0.121s` | **`0.025s` (`4.9×`)** | `0.037s` (`3.2×`) | `0.036s` (`12it`, `3.4×`) | `4.7e-14 ~ 2.7e-10` |
| `24×8×10` (`7,425`) | `0.273s` | **`0.047s` (`5.8×`)** | `0.061s` (`4.5×`) | `0.062s` (`14it`, `4.4×`) | `2.3e-13 ~ 4.9e-11` |
| `32×12×12` (`16,731`) | `2.039s` | **`0.117s` (`17.5×`)** | `0.165s` (`12.4×`) | `0.145s` (`14it`, `14.1×`) | `3.0e-13 ~ 9.0e-11` |

> **과거 실수 · 방향 전환 누적 지식화 (Strikethrough Revision Ledger)**:
>
> | 항목 | ~~폐기 / 수정 전 내용 (과거 오류·혼선)~~ | 현재 확정 기준 (`v3.26.0`) | 교훈 |
> | :--- | :--- | :--- | :--- |
> | **RB 재활용 방식** | ~~갤러킨 `u_init` 초기해만 전달~~ (`-5.1~-0.9%` 악화) | **진성 $K$-직교 Deflated PCG** (`-48.0%`, `1.46×`) | 고대비 SIMP에서는 매 스텝 직교 소거 필수 |
> | **INN & TD 용어** | ~~`Track A`에 `INN=ON/OFF` 혼용~~ | **`INN`은 `Track B` 전용**, `Track A (TD)`는 `pgd_preset` 3단 | PGD 분해 모드($M$) ≠ 고유진동수 모드($f_k$) |
> | **옵션 레이어 명명** | ~~`Track D` / `Track E` / `use_rb_recycle`~~ | **`+PC` / `+RB` / `+ITD`**, 표준 인자 **`use_pc_rb`** (구 별칭 유지) | 직교 옵션은 `+` 접미사로 통일 |
> | **저랭크 TD 인증** | ~~저랭크(`R=7, M=6`) 단독 결과 수용~~ (`C01` 힌지 누락) | **고랭크 기본 + `Kratos 10.4.4` 독립 검증 게이트 의무화** | 가짜 강성 브리지 차단 |
> | **`PyPARDISO` 통합** | ~~매 호출 `PyPardisoSolver()` 재-glob (`126.5 ms/회`) & `PyPardisoError` 미포착 & `free_memory(everything=False)` 누수~~ | **`mkl_rt` 1회 캐싱 (`0.05 ms/회`, `2,500×`↑) · `PyPardisoError` 동적 포착 · `free_memory(everything=True)` · 실패 시 내부 해제** | `PyPARDISO` `17.5× vs SuperLU` 실효성 회복 |
> | **`mma_obj_scale` 안내** | ~~`10~100` 일괄 권장 문구~~ | **`C/C₀`로 이미 정규화됨 (`v3.7.9` 실측)** | 멀티하중 10배+ 차이 시 `normalize_loadcases=True` 권장 |
| **`hidenn_td` 포지션 평가** | ~~`CPU에서 항상 느린 억 DoF 연구 전용` (`17.6~30.8×` 느림, `v3.24.0` 캐시 미적용·소형 격자)~~ | **2-Regime 정직 평가 (`v3.29.0`)**: `≥42k DoF` 정형 3D 탄성 **`0.40s / 1.5 MB` (`4.54× vs GMG`)**, 급경계 `0/1` TO는 `FEM/PCG` 주력 (`Kratos` 게이트 유지) | 구현 최적화 누락(Warm-Start·1D 캐시·BLAS)과 소형 격자 편향을 제거해야 공정한 비교가 성립 |
| **`Smart Auto-Router` 임계치** | ~~`PyPARDISO` 도입 후에도 단일 `6,000 DoF` 고정 (`v3.26.0`)~~ | **이원 임계치 (`v3.30.0`)**: CPU `PyPARDISO` ON **`50,000 DoF`** / `SuperLU`·CUDA **`6,000 DoF`** (`S05 ≥42k` 추가) | 직접해 백엔드가 `17.5×` 빨라지면 반복 솔버 전환점도 반드시 재보정해야 함 |
| **`hidenn_pcg` 진성 `0 B 3D K`** | ~~최종 `f1_hz` 계산 때 `api.py`가 몰래 3D `K`를 2회 조립·`PyPARDISO` 분해 (`48×16×16` **`377.6 MB`**) & 미사용 `pgd_modes=6` 실행~~ | **`_estimate_f1_hz_matrix_free` (`assemble_K` `0회`, `48×16×16` `20.2~58.4 MB`, `6~18×`↓)** + `pgd_modes_eff=0` + 멀티로드 공유 `GMG` | "메모리 0 B" 주장은 반드시 `mock/spy` + `tracemalloc`으로 검증해야 함 |
| **`GMG + +RB` / `Track B beta_init` 가설 검증** | *(`v3.30.0` 재점검 의심 항목)* | **비버그 확정**: `+PC+RB`는 `GMG`에서도 전 격자 `3~5%` 단축; `Track B` `beta_init` `3.0/1.5/1.0`은 `ID 85% / OOD 45%` 동일 | 구현 버그와 수학적 한계를 실측으로 엄격히 분리 |

**⑦ 사용자용 솔버 선택 빠른 치트시트 (`auto` 기본 + 수동 3축, `v3.28.1`)**

평소에는 내부 원리를 몰라도 **무설정 `auto` 1줄**(`prob.solve(vol_frac=0.35, n_iter=20)`)만 쓰면 되며, 추천 근거가 필요할 때는 `prob.recommend_solvers().format_table()`을 확인하면 됩니다. 수동 지정이 필요할 때만 **3개 축**(**① `solver_mode`**, **② `preconditioner`**, **③ `use_pc_rb` / `use_itd_bc`**)을 순서대로 선택하세요.

| 원하는 상황 | 그대로 붙여넣는 호출 예시 |
| :--- | :--- |
| **일반 기본 (고민 없음)** | `prob.solve(vol_frac=0.35, n_iter=20)` |
| **정답 기준선 / 소형·다중하중 직접해** | `prob.solve(..., solver_mode="fem_3d")` |
| **중형·홀수축·초저메모리 PCG** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="block_jacobi", use_pc_rb=True)` |
| **대형·급경계 `0/1` Hybrid-GMG (CPU 권장)** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", use_pc_rb=True)` *(기본 `galerkin + v + PyPARDISO`)* |
| **극고대비·GPU용 `W-Cycle` + Warp Gather** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", use_pc_rb=True, gmg_config=GMGConfig(coarse_operator="galerkin", cycle="w", use_warp_kernels=True, device="auto"))` |
| **극저메모리 GMG (Level 1+ CSR 제거)** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", gmg_config=GMGConfig(coarse_operator="arithmetic", cycle="v"))` |
| **외부 CAD/롤러 `+ITD` (`0.0` 누설) 강제** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="auto", use_itd_bc=True, use_pc_rb=True)` |
| **대형 정형 3D(`≥42k DoF`) 고속·초저메모리 탄성 / 순수 1D 분리 연구** | `prob.solve(..., solver_mode="hidenn_td", pgd_preset="balanced")` *(급경계 `0/1` TO는 최종 `verify_with_kratos()` 필수)* |

> **Studio UI 단순화 원칙**: UI에는 `솔버 모드` · `전처리기` · `+ITD` · `+PC/+RB` 4개만 노출하며, `gmg` 선택 시 기본 `galerkin + v + PyPARDISO`로 자동 동작합니다. (`cycle="w"` / `arithmetic` 세부 전환은 Python `GMGConfig` 전용.)

**⑧ 전체 솔버 옵션 5계층 구조도 · 직교 결합 플로우차트 · 주요 용어 주석 (`v3.28.2`)**

연구 축(`C-HiDeNN-TD` 기반 DOE/파라메트릭 추론 vs 단일 대규모 FE/TO 가속)을 놓치지 않으면서 각 옵션의 위치와 결합 관계를 한눈에 파악하기 위한 기준 지도입니다. *(모든 `Track` 노드의 2~3번째 줄에 의미와 풀네임을 병기했습니다.)*

```mermaid
flowchart TD
    L0["Level 0: 진단 · 이원 자동 라우팅 (v3.30.0)\nrecommend_solvers (Advisor 8종, PyPARDISO/SuperLU 분리)\nresolve_smart_solver_plan (PyPARDISO <50k | SuperLU/CUDA <6k | S05 ≥42k TD)"]

    subgraph L1["Level 1: 연구 · 해석 워크플로우 (무엇을 푸는가?)"]
        W1["W1. 단일 정적 FE / TO\nDesignProblem.solve()"]
        W2["W2. 파라메트릭 FE DOE · 설계최적화\nStage 0 (H01~H17) · Stage P (P01~P12)"]
        W3["W3. 파라메트릭 TO 전이\nStage T (T01~T06): 하중각·BC 변화"]
        W4["W4. 동적 MBD / 과도 TO\nStage 2 (D01~D07)"]
        W5["W5. 최종 공학 인증 게이트\nKratos Multiphysics 10.4.4"]
    end

    subgraph L2["Level 2: 메인 솔버 트랙 (Core Solver Engines)"]
        TF["Track FEM (fem_3d / HiDeNNFEMSolver3D)\n의미: PyPARDISO 직접해 (<50k CPU 실측 최속)\n(정형 H8 · 비정형 Tet4/Hex8 · Multi-RHS)"]
        TATD["Track A (TD: hidenn_td)\n의미: Data-Free 순수 1D 텐서 분리 솔버\n(≥42k 정형 3D 탄성 0.40s/1.5 MB · 0/1 TO는 Kratos 필수)"]
        TAPCG["Track A (PCG: hidenn_pcg)\n의미: 진성 0 B 3D K 행렬-프리 반복 솔버\n(≥50k CPU / RAM 제약 / CUDA · IoU 100% 정확해)"]
        TB["Track B (INN-TD / Greedy RB)\n의미: 소수 스냅샷 기반 보간 추론 서로게이트\n(POD + 1D C-HiDeNN / Greedy RB / ParamTO)"]
        TC["Track C (4D/5D A Priori C-HiDeNN-TD)\n의미: 스냅샷 0회 Data-Free 파라메트릭 추론\n(공간 x,y,z + 설계변수를 1D 텐서로 사전 분해)"]
        DYN["Dynamic Engines (dynamic_method)\n의미: 동적·과도 응답 및 민감도 엔진\n(esl / modal_adjoint / direct_adjoint / SpaceTimePGD)"]
    end

    subgraph L3["Level 3: 직교 옵션 레이어 (엔진에 결합하는 스위치)"]
        OPT_ITD["+ITD (use_itd_bc)\n의미: 침지 경계 SDF 블렌딩 강제 BC\n(누설 0.0 · CAD/STL 서브셀)"]
        OPT_PCRB["+PC / +RB (use_pc_rb)\n의미: 잔차 게이트 자동 보정 + 기저 재활용\n(Predict-Correct + Deflated RB)"]
        OPT_PREC["전처리기 (preconditioner + GMGConfig)\n의미: PCG 수렴 가속기\n(block_jacobi | gmg: galerkin/arithmetic, v/w)"]
        OPT_PGD["1D PGD / C-HiDeNN 설정\n의미: 텐서 분리 정밀도 프리셋\n(pgd_preset: base/balanced/refined · use_chidenn)"]
        OPT_OPT["최적화기 (optimizer)\n의미: 설계변수(밀도) 갱신 알고리즘\n(oc | nlopt_ccsaq / nlopt_mma | ipopt)"]
    end

    subgraph L4["Level 4: 하위 수치 백엔드 · 하드웨어"]
        B_DIR["직접해: factorize_sparse\nPyPARDISO (mtype=2/-2/11) -> SciPy SuperLU"]
        B_KRN["커널 / AD: NVIDIA Warp (CPU/CUDA Gather · Device-Resident)\nJAX (FP64 자동미분) · NumPy/SciPy"]
    end

    L0 --> L1
    W1 --> TF
    W1 --> TATD
    W1 --> TAPCG
    W2 --> TB
    W2 --> TC
    W2 --> TATD
    W3 --> TB
    W3 --> TAPCG
    W4 --> DYN
    W4 --> TF

    TATD --> OPT_ITD
    TATD --> OPT_PGD
    TAPCG --> OPT_ITD
    TAPCG --> OPT_PCRB
    TAPCG --> OPT_PREC
    TB --> OPT_ITD
    TB --> OPT_PCRB
    TC --> OPT_ITD
    TC --> OPT_PCRB

    W1 --> OPT_OPT
    W3 --> OPT_OPT
    W4 --> OPT_OPT

    TF --> B_DIR
    DYN --> B_DIR
    DYN --> B_KRN
    OPT_PREC --> B_KRN
    OPT_PREC --> B_DIR
    TATD --> B_KRN
    TC --> B_KRN

    W1 -.-> W5
    W2 -.-> W5
    W3 -.-> W5
    W4 -.-> W5
```

```mermaid
flowchart LR
    subgraph ENGINES["메인 솔버 트랙 (트랙별 의미 병기)"]
        E_FEM["Track FEM (fem_3d)\n전통 3D 유한요소 직접해 기준선"]
        E_TD["Track A (TD: hidenn_td)\nData-Free 순수 1D 텐서 분리 솔버"]
        E_PCG["Track A (PCG: hidenn_pcg)\nData-Free 3D 행렬-프리 반복 솔버"]
        E_B["Track B (INN-TD / Greedy RB)\n소수 스냅샷 기반 파라메트릭 추론"]
        E_C["Track C (4D/5D A Priori TD)\n스냅샷 0회 Data-Free 파라메트릭 추론"]
    end

    subgraph LAYERS["적용 가능한 직교 옵션"]
        L_DIR["matrix_type\nspd(2) / sym_indef(-2) / nonsym(11)"]
        L_PGD["pgd_preset (base/balanced/refined)\nuse_chidenn (p=2 합성곱 패치)"]
        L_ITD["+ITD (use_itd_bc)\nSDF 강제 BC (누설 0.0) · CAD 서브셀"]
        L_PC["+PC (predict_and_correct_pcg)\n잔차 게이트 -> 실패 시 PCG 보정"]
        L_RB["+RB (OnTheFlyRBSpace / fit_greedy_rb)\nDeflated PCG 기저 재활용 / Greedy 샘플링"]
        L_GMG["preconditioner (block_jacobi | gmg)\nGMGConfig: galerkin/arithmetic · v/w · Warp Gather"]
    end

    E_FEM --> L_DIR
    E_TD --> L_PGD
    E_TD --> L_ITD
    E_PCG --> L_ITD
    E_PCG --> L_RB
    E_PCG --> L_GMG
    E_B --> L_ITD
    E_B --> L_PC
    E_B --> L_RB
    E_C --> L_ITD
    E_C --> L_PC
    L_PC -.->|"보정 호출"| E_PCG
```

| 메인 트랙 | `matrix_type` (`PyPARDISO`) | `pgd_preset` / `use_chidenn` | `+ITD` (`use_itd_bc`) | `+PC` (잔차 보정) | `+RB` (기저 재활용/Greedy) | `preconditioner` (`BJ`/`GMG`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Track FEM` (`fem_3d`)** | **O** (`2/-2/11`) | - | - *(직접 소거)* | - | - | - |
| **`Track A (TD)` (`hidenn_td`)** | - | **O** | **O** *(그래프 컬러링)* | - | - | - |
| **`Track A (PCG)` (`hidenn_pcg`)** | 최하위 GMG만 | `use_chidenn` 선택 | **O** | **O** *(`+PC+RB`)* | **O** *(`+PC+RB`)* | **O** (`BJ` / `GMG V·W`) |
| **`Track B` (스냅샷 DOE / ParamTO)** | - | 1D C-HiDeNN 보간 | **O** | **O** *(추론 보정)* | **O** *(`fit_greedy_rb`)* | 보정 시 PCG 경유 |
| **`Track C` (스냅샷 0회 4D/5D DOE)** | - | `p=2` 1D 기저 | **O** *(`4D ITD`)* | **O** *(추론 보정)* | - | 보정 시 PCG 경유 |

**사용 편의 프로파일(제안 개념) ↔ 옵션 결합 매트릭스 매핑표** *(설계 정리용 — 현재 `solver_profile` 인자는 아직 코드 미추가 상태)*

앞서 제안한 사용 편의 프로파일은 위 매트릭스의 셀들을 **“사용자 목적”** 단위로 묶은 프리셋입니다. *(실제 구현 전에는 `§4.5.3 ⑦`의 `solver_mode` / `preconditioner` / `use_itd_bc` / `use_pc_rb` / `gmg_config`로 동일 조합을 직접 호출합니다.)*

| 편의 프로파일 (제안) | 선택되는 메인 트랙 | `matrix_type` | `pgd_preset` / `use_chidenn` | `+ITD` (`use_itd_bc`) | `+PC` / `+RB` (`use_pc_rb`) | `preconditioner` (`GMGConfig`) | 폴백 / 비고 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`auto`** *(현재 기본 동작, `v3.30.0`)* | CPU `PyPARDISO` `<50k` / `SuperLU`·CUDA `<6k` → **`Track FEM`**, 이상 → **`Track A (PCG)`** (진성 `0 B 3D K`) | `spd(2)` *(필요 시 `-2/11`)* | `OFF` | `auto` *(CAD/롤러/SPCD 시 ON)* | `PCG` 시 **ON** | `auto` *(≥16k CPU / ≥10k CUDA 짝수 격자 → `gmg`, 멀티로드 공유)* | 저정밀(`TD-Base`, `Zero-Shot`) 절대 자동 선택 안 함; `≥42k` 시 `S05` 팁 안내 |
| **`exact_direct`** | **`Track FEM`** (`fem_3d`) | `spd(2)` *(FRF/비대칭은 `-2/11`)* | `-` | `-` *(직접 소거)* | `-` | `-` | 기준선 · 소형 · Multi-RHS · Beyond-ESL · Free-Free · NLopt 응력/고유치 |
| **`fast_large`** | **`Track A (PCG)`** (`hidenn_pcg`) | 최하위 `spd(2)` | `OFF` | `auto` | **ON** | **`gmg`** (`galerkin`, `v`, CUDA 시 Warp Gather ON) | 홀수 축/고종횡비/다중하중 시 `block_jacobi`, 보호 가드 시 `fem_3d` 안전 폴백 |
| **`low_memory`** | **`Track A (PCG)`** (`hidenn_pcg`) | `-` | `OFF` | `auto` | **ON** | **`block_jacobi`** *(또는 `gmg(arithmetic, v)`)* | Level 0 `K_0 = 0 B`, Level 1+ CSR도 제거해 RAM/VRAM 최우선 절약 |
| **`research_1d`** *(고급/대형 3D 1D 분리)* | **`Track A (TD)`** (`hidenn_td`) | `-` | **`balanced`** *(또는 `base`/`refined`)* | 선택 *(OFF=페널티 / ON=컬러링)* | `-` | `-` | 대형 정형 3D(`≥42k DoF`) 초저메모리·고속 탄성 (`121k: 0.40s/1.5 MB`) / 연구 — **급경계 `0/1` TO는 최종 `Kratos 10.4.4` 검증 필수** |
| *(별도 워크플로우)* **DOE / 파라메트릭 추론** | **`Track B`** *(소수 스냅샷)* 또는 **`Track C`** *(0 스냅샷)* | `-` | `1D C-HiDeNN` (`p=2`) | 선택 *(`4D ITD` 등)* | **`+PC` 필수** *(+`Track B`는 `fit_greedy_rb`)* | 보정 시 `PCG` 경유 | 단일 `solve()`가 아닌 `INNTDParametricSurrogate` / `solve_parametric_*` / `ParametricTOSurrogate` 전용 (`10회+` 탐색 시 Advisor 추천) |

**⑨ `hidenn_td` 공정 보강 및 대형 스케일 재벤치마크 (`v3.29.0`, 정직 실측)**

구 `hidenn_td` 열세의 원인(Warm-Start 누락 · `O(M²·R·n²)` 밀집 `Bk` 재조립 · `np.einsum` 병목 · 소형 격자만 비교)을 제거한 결과, **`24×8×10` 16모드 `PGD-ALS`가 `0.875s → 0.180s (4.86× cold) / 0.068s (12.8× warm)`**으로 단축되었으며(`C=11.1219` 완전 일치), **`42k~121k DoF` 대형 정형 3D에서는 `TD-Bal`이 속도와 메모리 모두에서 `PyPARDISO`/`GMG`/`BJ-PCG`를 역전**했습니다.

| 격자 (`DoF`) | 조건 | `PyPARDISO (m2)` | `GMG-Gal-V` | `BJ-PCG` | **`TD-Bal (v3.29.0)`** | `TD` 비고 (`ΔC` / `M` / `cp_err`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `16×8×8` (`4,131`) | uniform | `0.131s` (`29.4 MB`) | `0.150s` (`3.9 MB`) | **`0.062s`** (`1.0 MB`) | `0.696s`* (`0.2 MB`) | `-0.05%` / `M=7` / `0.000` |
| `16×8×8` (`4,131`) | cavity (`1e-6`) | **`0.046s`** (`13.9 MB`) | `0.160s` (`3.9 MB`) | `0.130s` (`1.0 MB`) | `0.616s` (`1.2 MB`) | `-0.63%` / `M=9` / `0.012` |
| `32×12×12` (`16,731`) | uniform | `0.424s` (`131.8 MB`) | `0.290s` (`14.7 MB`) | **`0.285s`** (`4.1 MB`) | `0.398s` (**`0.5 MB`**) | `-0.06%` / `M=7` / `0.000` (`264×` 메모리 절감) |
| `32×12×12` (`16,731`) | cavity (`1e-6`) | **`0.165s`** (`61.6 MB`) | `0.301s` (`14.8 MB`) | `0.297s` (`4.1 MB`) | `0.468s` (**`2.4 MB`**) | `-0.38%` / `M=7` / `0.008` |
| `48×16×16` (`42,483`) | uniform | `1.277s` (`350.8 MB`) | `0.698s` (`38.5 MB`) | `1.479s` (`10.7 MB`) | **`0.420s` (`0.9 MB`)** | `-0.07%` / `M=7` / `0.000` (**`3.04× vs PARDISO`, `1.66× vs GMG`**) |
| `48×16×16` (`42,483`) | cavity (`1e-6`) | `0.608s` (`162.9 MB`) | `0.934s` (`38.5 MB`) | `3.371s` (`10.7 MB`) | **`0.479s` (`4.3 MB`)** | `-0.40%` / `M=7` / `0.016` (**`1.27× vs PARDISO`, `1.95× vs GMG`**) |
| `64×24×24` (`121,875`) | uniform | *(생략)* | `1.830s` (`113.1 MB`) | `5.190s` (`31.7 MB`) | **`0.403s` (`1.5 MB`)** | `-0.10%` / `M=7` / `0.000` (**`4.54× vs GMG`, `12.9× vs BJ`, `75×` 메모리↓**) |
| `64×24×24` (`121,875`) | cavity (`1e-6`) | *(생략)* | `1.699s` (`113.1 MB`) | `5.051s` (`31.7 MB`) | **`0.555s` (`8.0 MB`)** | `-0.44%` / `M=7` / `0.008` (**`3.06× vs GMG`, `9.10× vs BJ`, `14×` 메모리↓**) |

| `24×8×10` 15회 TO (`vf=0.38`) | 시간 (`s`) | `C_fem` (`ΔC%`) | `IoU vs FEM` | `peak (MB)` | `cp_err` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FEM (PyPARDISO)`** | **`3.04s`** | `29.762` (`+0.00%`) | **`100.0%`** | `55.6 MB` | `—` |
| **`A+PC+RB (BJ)`** | **`3.97s`** | `29.762` (`-0.00%`) | **`100.0%`** | `39.6 MB` | `0.0004` |
| **`TD-Balanced (warm)`** | `7.93s` | `42.681` (`+43.41%`) | `72.5%` | `38.4 MB` | `0.132` |
| **`TD-Refined (warm)`** | `14.28s` | `31.939` (`+7.31%`) | `81.0%` | `38.4 MB` | `0.131` |
| **`TD-Bal+ITD (warm)`** | `11.47s` | `27.850` (`-6.43%`) | **`90.1%`** | `38.5 MB` | **`0.0`** |

> **정직한 결론 (`v3.29.0`)**: ① **`≥ 42k DoF` 대형 정형 3D의 단일 탄성 해석(부드러운/공동 구조)**에서는 개선된 `hidenn_td`가 `O(N^{1/3})` 상수 시간·초저메모리(`1.5~8.0 MB`)로 **실제로 `PyPARDISO`·`GMG`·`BJ`를 압도**합니다. ② 반면 **소·중형 급경계 `0/1` 위상최적화(`24×8×10`)**에서는 CP 압축 오차(`cp_err≈0.13`) 때문에 여전히 `FEM (PyPARDISO)`와 `A+PC+RB`가 정확도·속도 우위이며, `TD-Bal+ITD`는 CP 오차 없이 `IoU 90.1%`까지 회복합니다. *(따라서 `hidenn_td` 단독 최종 인증 금지는 그대로 유지하며, `Kratos 10.4.4` 검증 게이트를 병행합니다.)*

**⑩ 전 알고리즘 재감사 · 진성 `0 B 3D K` 복원 · 사후 실측 (`v3.30.0`, 정직 실측)**

`v3.29.0` 교훈을 바탕으로 전 솔버와 `Smart Auto-Router`를 재감사해 **4대 실제 결함**(① `api.py` `hidenn_pcg` 종료부 숨은 3D `K` 이중 조립, ② `PyPARDISO` 도입 후에도 `6,000 DoF` 고정 임계치, ③ `hidenn_pcg` 미사용 `pgd_modes=6` 및 멀티로드 `GMG` 재조립, ④ `_qft`·`np.einsum` 핫루프 및 `f1_hz` `u_hint` 편향)을 수정하고 동일 조건에서 다시 계측했습니다.

| 실제 3D TO (`vf=0.38`, 전수 `IoU 100.0% / ΔC 0.000%`) | `FEM (SuperLU)` | `FEM (PyPARDISO)` | `BJ (noRB)` *(수정 후)* | `BJ (+PC+RB)` *(수정 후)* | `GMG (+PC+RB)` *(수정 후)* | `f1_hz` 오차 (`vs FEM`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`24×8×10`** (`7,425 DoF`, 12it 1LC) | `6.23s` (`58.2 MB`) | **`2.82s`** (`58.4 MB`) | `5.20s` (**`3.4 MB`**) | `4.57s` (**`6.0 MB`**) | `5.84s` (**`12.0 MB`**) | **`+0.00%`** (`581.21 Hz`) |
| **`24×8×10`** (`7,425 DoF`, 6it 3LC Multi-RHS) | — | **`1.19s`** (`58.4 MB`) | `13.65s` (**`3.8 MB`**) | `11.23s` (**`7.2 MB`**) | `6.80s` (**`11.7 MB`**, 공유 GMG) | **`+0.25~+0.59%`** (`429.9 Hz`) |
| **`48×16×16`** (`42,483 DoF`, 6it 1LC) | — | **`6.50s`** (`370.8 MB`) | `31.88s` (**`20.2 MB`**, **`18.4×`↓**) | `26.47s` (**`28.4 MB`**, **`13.1×`↓**) | `17.23s` (**`58.4 MB`**, **`6.35×`↓**) | **`+0.98~+1.06%`** (`404.7 Hz`) |

* **대형 단일 해석 (`PyPARDISO` vs `GMG-Gal-V` vs `TD-Bal`)**: `42k` (`1.471s` / `0.698~1.150s` / **`0.420s`**) → `75k` (`2.852s`) → **`121,875 DoF`** (`5.279s` / **`1.830s uniform · 3.065s sharp01`** / **`0.403s uniform · 0.555s cavity`**).
* **수정 전후 메모리 개선 (`48×16×16` `hidenn_pcg`)**: `251.5~377.6 MB` → **`20.2~58.4 MB`** (`assemble_K` 호출 **`0회`** 회귀 테스트 잠금).
* **비버그 확정**: `Track B beta_init` (`3.0 / 1.5 / 1.0` → `ID 85.6/84.9/84.9%`, `OOD 45.0/46.5/46.2%`), `GMG (+PC+RB)` (`3~5%` 단축 유지), `Space-Time PGD` (`24×8×10` `0.626s→0.591s`), `TD-Bal+ITD` (`6it 6.66s / 20.8 MB`, `f1=476.47 Hz`).

#### 주요 용어 주석 (Glossary)

* **Data-Free (무데이터)**: 사전 학습용 FE 스냅샷(해석 결과 DB) 없이 지배방정식($K\mathbf{u}=\mathbf{f}$)에서 직접 해를 구하는 방식 (`Track A`, `Track C`).
* **`C-HiDeNN-TD`**: Convolution Hierarchical Deep-learning Neural Network – Tensor Decomposition. 국부 1D 합성곱 패치 기저(`p=2`)와 비음수 CP 텐서 분해를 결합해 3D 전역 행렬 없이 해석하는 방식.
* **`PGD-ALS` (`M` 모드)**: Proper Generalized Decomposition – Alternating Least Squares. 3D 변위를 X/Y/Z 1D 벡터들의 합($\sum_{m=1}^{M} X_m \otimes Y_m \otimes Z_m$)으로 교대 근사하는 기법. 여기서 `M`은 **텐서 분해 모드 수**로, 고유진동수 모드($f_k$)와는 다른 개념.
* **`Matrix-Free` (`0 B 3D K`)**: 3D 전역 강성행렬 $K$를 메모리에 저장하지 않고, 필요할 때마다 요소 단위로 $K\mathbf{v}$ 곱만 즉시 계산해 메모리를 극도로 줄이는 방식.
* **`PCG`**: Preconditioned Conjugate Gradient. 대칭 양정치(SPD) 연립방정식 $K\mathbf{u}=\mathbf{f}$를 반복해서 푸는 표준 반복 솔버.
* **`INN-TD` (`Track B`)**: 소수의 사전 FE 스냅샷에서 추출한 POD 기저 위를 1D C-HiDeNN 보간으로 연결해 새 설계변수의 결과를 밀리초(ms) 단위로 추론하는 서로게이트 방식 (`ID` 내부 신뢰 / `OOD` 외삽 주의).
* **`A Priori 4D/5D` (`Track C`)**: 스냅샷을 **0번** 생성하고, 공간 좌표 $(x,y,z)$에 설계변수($\nu, s_x$ 등)까지 1D 축으로 붙여 4D/5D 텐서로 한 번에 사전 분해하는 Data-Free 파라메트릭 해법.
* **`+ITD` (`use_itd_bc`)**: Implicit Topology / SDF Blending 경계 처리 기법. 비평면·롤러·SPCD·외부 CAD/STL 서브셀에서도 구속 경계 변위 **누설(leakage) `0.0`**을 엄밀히 강제.
* **`+PC` (Predict-and-Correct)**: `Track B`/`C` 추론 결과를 그대로 믿지 않고 평형 잔차·BC 누설을 자동 검사해, 기준 미달이면 `PCG`로 정확해까지 자동 보정하는 안전 게이트.
* **`+RB` (Reduced Basis / Deflated PCG)**: 이전 반복/샘플의 해 기저를 재활용해 PCG 반복수를 줄이는 가속 기법(`OnTheFlyRBSpace`: TO 내부 실시간 재활용, `fit_greedy_rb`: DOE 잔차 기반 최적 스냅샷 추가).
* **`Block-Jacobi` (`BJ`)**: 각 절점의 `3×3` 대각 블록만 역행렬로 쓰는 초경량 전처리기 (셋업 0초, 메모리 최소, 단 대격자에서 반복수 증가).
* **`GMG` (`V/W-Cycle`)**: Geometric Multigrid. 큰 격자(Level 0)의 오차를 작은 격자(Level 1+)로 내려 빠르게 제거하는 $O(N)$ 전처리기. `V-Cycle`은 조대 격자를 1회, `W-Cycle`은 2회 방문해 고대비 반복수를 더 줄임.
* **`Galerkin` ($P^T K P$) vs `Arithmetic`**: Level 1+ 조대 격자 행렬을 만드는 두 방식. `Galerkin`은 대수적으로 정확해 `0/1` 급경계 위상에 유리(약간의 CSR 메모리 추가), `Arithmetic`은 요소 강성을 단순 산술평균(최소 메모리).
* **`Warp Gather` · `Device-Resident`**: NVIDIA Warp 커널에서 `edofs` 배열과 `atomic_add` 충돌 없이 절점이 인접 8요소 값을 직접 모으는(Gather) 방식 + V/W-Cycle 중 호스트-디바이스 복사를 없앤 상주 버퍼 구조.
* **`PyPARDISO` (`mtype=2/-2/11`)**: Intel MKL 병렬 희소 직접해 솔버. `2`=대칭 양정치(SPD 정적), `-2`=대칭 부정치(FRF/안장점), `11`=비대칭(접촉/연성). 미설치 시 `SciPy SuperLU`로 자동 폴백.
* **`ESL` / `Modal Adjoint` / `Direct Adjoint`**: 동적 하중 위상최적화 엔진 3종. `ESL`=시변 동적 응답을 핵심 시점 등가정하중으로 치환(고속), `Modal Adjoint`=고유모드 과도 응답의 정확 AD 미분(공진·감쇠 반영), `Direct Adjoint`=3D 전체 과도 응답의 체크포인팅 정확 미분.
* **`OC` / `NLopt` / `IPOPT`**: 설계변수(요소 밀도) 갱신 최적화기. `OC`=단순 체적 제약용 고속 기법, `NLopt(CCSAQ/MMA)`=응력·고유진동수 등 다중 제약 표준, `IPOPT`=대규모 비선형 제약 선택 백엔드.
* **`Kratos 10.4.4`**: 모든 최종 형상·응력·고유진동수·과도 응답을 독립 교차 검증하는 공식 오픈소스 FEM 인증 기준선.

### 4.6 설계 타당성 정밀 감사 및 보완·안전 대책 (Design Audit & Mitigation Plan)

본 프레임워크 설계가 이론적·물리적으로 구현할 가치가 있는지(타당성)를 냉정하게 감사한 결과, **핵심 파이프라인(Data-Free C-HiDeNN-TD + Outer ESL + Kratos 10.4.4 검증 게이트)은 학술적·공학적으로 충분히 타당하고 실무 가치가 높으나, 다음 5가지 구조적 취약점에 대한 사전 보완 대책이 반드시 수반되어야 합니다.**

| 감사 영역 | 이론적 · 물리적 취약점 (Risk Diagnosis) | 구현 시 필수 보완 대책 (Concrete Mitigation) | 
| ----- | ----- | ----- | 
| **1. 비정형 기하 형상과 1D `-TD`의 괴리** | `C-HiDeNN-TD`는 직교 텐서곱 격자를 전제함. 복잡 곡면·경사 보스 등에 Void Padding을 쓰면 계단형 경계 응력 오차가 커지고 CP 랭크가 폭증해 속도 이점이 사라짐. | • **자동 솔버 라우터**: Bounding-Box 채움률(`< 0.45`) 또는 비정형 곡면 응력 집중부 감지 시 `hidenn_fem`(Warp/JAX 비정형 3D 요소) 또는 `kratos_only`로 자동 전환.  • 복셀 기반 도출 후 최종 **Kratos 체적적합(Body-fitted) 메시 재검증** 의무화. | 
| **2. 저랭크 CP의 '가짜 강성 브리지' 및 1D 고유치 상한 편향** | 본 세션에서 실증했듯 저랭크(`R=7`) CP는 1\~2요소 단절(hinge)을 메워 버리고, 1D Rayleigh-Ritz 고유치는 3D 국부 판재 모드를 놓쳐 $f_1$을 과대평가함. | • **적응형 CP 랭크(Adaptive Rank)**: 상대 CP 복원 오차 `> 5%` 시 랭크 자동 증설(`12 → 16 → 24`).  • 모달 해석은 **Craig-Bampton CMS** 또는 주기적 **Kratos Eigenvalue**로 보강.  • **Kratos 검증 게이트**: 괴리율 `> 10%` 시 Kratos 민감도 기반 1\~5회 자동 Polish. | 
| **3. ESLM의 동적 민감도 근사 오차 (**$\partial \mathbf{f}_{\text{ESL}}/\partial \rho \approx 0$**)** | 고전적 ESLM은 내곽 루프에서 ESL을 상수 취급하므로 공진 근접이나 강한 비선형 동적 문제에서 진동하거나 정밀 KKT 최적점과 편차가 발생할 수 있음(Stolpe 2014 지적). | • **공진 회피 마진 강제**: $f_1 \ge 1.3 f_{\text{exc}}$ 제약을 병행해 공진 민감도 발산 차단.  • **Outer ESL 감쇠·수렴 검사**: $\Delta\rho$와 동적 변형에너지 변화율 동시 감시 + 필요 시 1차 동적 민감도 보정(F-ESL) 적용.  • 최종 Kratos Implicit Dynamic 기준 실응답 개선 여부 자동 확인. | 
| **4. 공정 제약 필터 + 응력 제약의 비볼록 국소해 고착** | Draw/Overhang `smooth_min/max` 필터와 P-norm 응력 제약을 초기부터 강하게 걸면 설계가 조기에 굳어(premature locking) 실행가능해를 놓침. | • **3단계 연속화 스케줄 강제**: `penal: 1.5 → 3.0`, `beta: 1 → 2 → 4 → 8 → 16`, Overhang Lenient→Strict 점진 전환.  • **`NLopt LD_CCSAQ`** 전역 수렴 루프 기본 채택 + 모든 필터의 유한차분(FD) 민감도 단위 테스트 의무화. | 
| **5. Windows 다중 런타임(Warp·JAX·Kratos) 안정성 및 보안** | Windows에서 CUDA 드라이버/휠 버전 불일치, Kratos C++ OpenMP와 Warp/JAX 스레드 경합, 또는 비신뢰 설정 파일 파싱 시 런타임 충돌·보안 위험 존재. | • **디바이스 자동 진단·폴백**: 시작 시 Warp CUDA 드라이버 호환성 검사 후 불가 시 경고와 함께 `cpu` 안전 폴백.  • **Kratos 프로세스/스레드 격리**: `OMP_NUM_THREADS` 명시 제어 또는 서브프로세스 어댑터로 C++ ABI/메모리 충돌 방지.  • **입력 안전성**: YAML/JSON은 `safe_load` + `pydantic` 엄격 검증만 허용(`eval`/`pickle` 직렬화 로드 전면 금지). | 

### 4.7 심층 이론·물리적 결점 리뷰 및 고도화 보강 대책 (Deep Theoretical Red-Team Review)

문헌 기반의 심층 이론 감사를 통해, 위상최적화·ESLM·고유치·응력 제약·공정 필터·PGD-TD 결합 시 학계에서 수학적으로 입증된 5대 핵심 결점(Theoretical Pitfalls)을 식별하고 구현 단계에서 이를 원천 차단할 보강 설계를 확정합니다.

| 심층 결점 항목 | 문헌 기반 이론적·수학적 원인 | 본 프레임워크의 고도화 보강 대책 | 
| ----- | ----- | ----- | 
| **1. 고유진동수 TO의 '저밀도 인공 모드' 및 '중복 고유치 비미분성'** | • 표준 SIMP($E\propto\rho^3, M\propto\rho$)에서 $\rho\to 0$일 때 $E/M\propto\rho^2\to 0$이 되어 공극 영역이 진동하는 **가짜 국부 모드** 발생 (Pedersen 2000).  • 정사각 대칭 로봇 프레임에서 $\lambda_1=\lambda_2$ 중복 시 단순 미분 $\boldsymbol{\phi}_1^T(\mathbf{K}'-\lambda_1\mathbf{M}')\boldsymbol{\phi}_1$이 **수학적으로 미분 불가능**해져 진동. | • **Pedersen (2000) 수정 질량 보간**: 저밀도 구간($\rho < 0.1$)에서 질량을 고차 페널티($\rho^q, q\ge 6$)로 급감시켜 공극 인공 모드 차단.  • **KS Smooth-Min / 부공간 민감도**: 근접·중복 고유치($(\lambda_2-\lambda_1)/\lambda_1 < 5\%$) 감지 시 하위 $m$개 모드의 KS Smooth-Min 집계 또는 부공간 일반화 민감도 자동 적용. | 
| **2. ESLM의 KKT 비최적성 및 설계 의존 관성력 민감도 누락** | • Stolpe (2014) 및 Stolpe et al. (2018)은 정적 서브문제와 동적 문제의 변위 민감도가 일치하려면 관성·감쇠 미분항이 0이어야 하므로 **고전적 ESLM은 일반 동적 문제의 진정한 KKT 최적점으로 수렴하지 않음**을 수학적으로 증명.  • 로봇 프레임처럼 강체 관성력(설계 의존 하중, $\partial\mathbf{f}_{\text{inertia}}/\partial\rho \neq 0$)이 지배적일 때 하중 미분항을 누락하면 외곽 루프가 진동함. | • **설계 의존 관성력 정확 민감도 반영**: 내곽 어드조인트 민감도에 $2\mathbf{u}^T\frac{\partial \mathbf{f}_{\text{inertia}}}{\partial \rho_e}$ 항을 명시적으로 포함.  • **직접 동적 Adjoint / F-ESL 보강 옵션**: Warp/JAX 자동미분으로 모드 중첩 과도 해석 전체를 미분하는 직접 동적 민감도 보정(F-ESL)과 Kratos `Implicit Dynamic` 기준 백트래킹 수렴 검사 도입. | 
| **3. 응력 제약 TO의 '응력 특이점' 및 저랭크 `-TD` 응력 구배 오차** | • $\rho_e\to 0$에서도 변형률이 0이 아니면 유한 응력이 남아 공극 제거를 방해하는 **응력 특이점** 발생 (Le et al. 2010).  • `-TD`는 변위 $\mathbf{u}$를 저랭크 근사하므로 1차 미분인 응력($\boldsymbol{\sigma}=\mathbf{D}\mathbf{B}\mathbf{u}$)의 국부 피크 오차가 변위 대비 3\~10배 증폭됨. | • **qp-완화 + 적응형 정규화 지역 P-norm (Le et al. 2010)**: $\hat{\sigma}_e=\rho_e^{0.5}\sigma_e$와 다중 지역 클러스터 P-norm($p=8\sim 12$)을 `NLopt LD_CCSAQ` / `CyIPOPT`에 제약으로 전달.  • **응력 제약 시 하이브리드 라우팅**: 응력 제약 활성 시 저랭크 `-TD` 단독 응력 계산을 금지하고 고차 C-HiDeNN($p\ge 2$) 또는 `hidenn_fem` / `Kratos` 3D 응력장 사용. | 
| **4. 제조 공정 필터(AM Overhang/Draw)의 비정형 메시 한계** | • Langelaar (2017) 표준 AM 오버행 필터는 정형 격자의 층별 인덱싱에 의존해 비정형 사면체(Tet4) 메시에 직접 적용 불가.  • `smooth_min/max` 평활화 계수 부적절 시 경계 번짐 또는 기울기 폭발 발생. | • **정형 격자**: Langelaar (2017) 3D 층별 필터를 **NVIDIA Warp CUDA 커널**로 층 내 병렬화 + Warp Tape 자동 역전파.  • **비정형 메시**: 배경 직교 격자 투영 또는 **Front Propagation (van de Ven et al. 2020)** 기반 오버행 필터로 일반화. | 
| **5. PGD-ALS 모드 정체 및 비분리(Non-Separable) RBE 하중 오차** | • 직교화 없는 순차 PGD-ALS는 고차 모드가 이전 모드와 선형 종속에 가까워져 잔차가 정체됨.  • 원형 볼트홀 RBE2/RBE3 하중·경계조건은 Rank-1 분리가 불가능. | • **QR 재직교화 & Galerkin 압축**: 매 $k$개 모드 추가마다 1D 인자 행렬 QR 직교화 및 잔차 기반 Galerkin 투영 수행.  • **SVD 분리 하중 어댑터**: RBE2/RBE3 분포 하중을 2D/3D SVD로 자동 분리해 다중 랭크 항으로 정확히 주입. | 

### 4.8 실전 구현 가드레일 (Precision · MBD 전처리 · 연결성 게이트 · 멀티모션)

구현 도중 발생하기 쉬운 수치 발산, 입력 오염, Kratos 특이행렬, 하중 스케일 독점을 원천 방지하기 위해 다음 4가지 실전 계약을 아키텍처에 강제합니다.

1. **수치 정밀도 계약 (`FP64` 기본 / 선택적 `FP32` Mixed Precision)**:

   * 1D C-HiDeNN 조립, 비음수 HALS CP 분해, 고유치 해석, 선형 풀이, `NLopt` 민감도 전달은 조건수 안정성을 위해 **`float64` (FP64)를 기본 강제**합니다.

   * 소비자용 Windows RTX GPU의 FP64 처리량 제약을 고려해, 대규모 3D 요소 에너지 평가·밀도/공정 필터·시각화 등 데이터 병렬 커널에만 선택적 `float32` 혼합 정밀도 옵션을 허용합니다.

2. **MBD(MuJoCo) 시계열 전처리 및 합력 정합 계약 (`mbd/signal_conditioning.py`)**:

   * 물리 엔진 접촉 시 발생하는 고주파 수치 스파이크(contact chatter)를 억제하기 위해 선택적 저역통과(Zero-phase Butterworth) 안티앨리어싱 필터링과 관심 최대 주파수($f_{\max}$) 기반 리샘플링 정책을 제공합니다.

   * 모터 축 Joint Frame에서 추출된 6-DoF 하중이 FEM 노드셋에 분산된 뒤, 원본 대비 합력·합모멘트 잔차(`< 1e-10`)를 자동 검증합니다.

3. **3D 연결성 및 부유 부재 자동 검사 게이트 (`verification/connectivity_gate.py`)**:

   * 최적화 종료 직후 및 Kratos `10.4.4` 전달 직전에 3D 연결 성분 분석(Connected Component Labeling)과 최소 단면 두께 검사를 자동 실행해, 비설계 영역(허브)과 분리된 부유 부재(floating island)를 제거하고 1요소 단절/힌지 위험을 즉시 경고합니다.

4. **제약 기반(Constraint-Driven) 멀티모션 정식화 (Phase 3 확장)**:

   * 급제동 충격과 정밀 저속 동작 간 하중 스케일 차이로 인한 형상 독점을 방지하기 위해, 단순 가중합 외에 각 동작의 단독 최적해(Utopia Point $C_s^*$) 기준 정규화 및 **"모든 동작에서 허용 변위·허용 응력 이내"를 직접 제약으로 부과하는 Constraint-Driven 멀티모션 옵션**을 `responses.py`에 제공합니다.

## 5. 프레임워크 프로젝트 폴더 및 파일 구조 (Repository Blueprint)

```
wht-hto/
├── pyproject.toml                       # uv 프로젝트 설정 (warp-lang, jax, KratosMultiphysics==10.4.4 등)
├── uv.lock                              # Windows/Linux 재현성 잠금 파일 (`uv sync` 1회 설치)
├── README.md                            # Windows/Linux uv 설치 및 빠른 시작 가이드
├── docs/
│   ├── MASTER_PLAN_PRD_TDD.md           # 본 통합 문서 (`v3.26.0`, 마스터플랜·PRD·TDD·변경이력)
│   ├── BEYOND_ESL_THEORY_AND_DEV_PLAN.md # Beyond-ESL 이론적 배경 & Phase 5A~5C 코드 개발 상세 계획
│   ├── GPU_GMG_PORTING_GUIDE.md         # [v3.25.0~v3.26.1] Matrix-Free 3D GMG + Warp + PyPARDISO 가이드
│   ├── WARP_PYFANTOM_MEMORY_STRATEGY.md # [v3.27.0] Warp + pyFANTOM 초저메모리 통합 전략 & Phase W1~W4
│   ├── master_plan_infographic.png      # WHT-HTO 마스터플랜 전체 아키텍처 4-Layer 인포그래픽
│   ├── LITERATURE_AUDIT.md              # 이론별 참고문헌·수식·자기검증 기록
│   └── ADR/                             # Architecture Decision Records
│       ├── ADR-001-windows-warp-jax-backend.md
│       ├── ADR-002-kratos-10-4-4-hybrid-gate.md
│       └── ADR-003-optistruct-manufacturing-filters.md
├── app/                                 # WHT-HTO Studio v4.0 (FastAPI + No-Build Three.js ES 모듈, 비동기 SSE + CAD 업로드)
│   ├── server.py                        # REST/SSE API (/api/models, /api/cad/upload, /api/profile/upload, /api/jobs, /api/run, /verify/kratos)
│   └── static/                          # 분리형 ES 모듈 UI (index.html, style.css, js/{api,charts,viewer3d,main}.js: +ITD, 6대 안전 배너, CAD 업로드)
├── data/
│   └── profiles/                        # 70 kgf 하체 링크 MBD 기본 프로파일 5종 (mm-N-s, 1000 Hz)
│       ├── README.md
│       ├── shank_walking_70kg.csv
│       ├── shank_running_70kg.csv
│       ├── thigh_running_70kg.csv
│       ├── ankle_multigait_70kg.csv
│       └── leg_jump_landing_70kg.csv
├── configs/                             # 실행 설정 YAML 템플릿
│   ├── windows_gpu_warp_td.yaml         # Windows GPU(NVIDIA Warp) + C-HiDeNN-TD + ESL 설정
│   ├── windows_cpu_fallback.yaml        # Windows CPU 전용 실행 설정
│   ├── kratos_only_baseline.yaml        # Kratos 10.4.4 단독 해석·최적화 어댑터 설정
│   ├── optistruct_mfg_casting_am.yaml   # 주조 이형 / 압출 / AM 오버행 공정 제약 템플릿
│   └── benchmark_static_vs_dynamic.yaml # 단일 정적 피크 vs 동적 ESL 실증 벤치마크 설정
├── src/
│   └── wht_hto/
│       ├── __init__.py                  # 최상위 통합 공개 API (`__version__ = "3.0.0"`)
│       ├── api.py                       # DesignProblem / OptimizationResult (solver_mode 통일, NLopt, Outer ESL)
│       ├── cli.py                       # wht-hto-info / wht-hto-app CLI 진입점
│       ├── config.py                    # Pydantic 스키마 (단위계, device, 공정제약 상호배타 검증)
│       ├── examples_catalog.py          # 대표 모델 ~~8종 (M01~M08)~~ **14종 (M01~M14)** + Bounded `_UPLOADED_CADS` 레지스트리
│       ├── studio_track_compare.py      # [v3.22.0 Done] Studio 인터랙티브 하중각/BC 위치 Track vs FEM 비교기
│       ├── loadcases.py                 # ForceLoadCase / EnforcedMotionLoadCase / DynamicMBDLoadCase / LoadCaseSet
│       ├── backends/                    # Windows CPU / GPU 이중 가속 추상화 계층
│       │   ├── device_manager.py        # `cpu` / `cuda` / `auto` 감지 및 백엔드 라우터
│       │   ├── warp_backend.py          # NVIDIA Warp (`warp-lang`) Windows CUDA/CPU 커널 & AD
│       │   ├── warp_gmg_kernels.py      # [v3.25.0 Done] FP64 `@wp.kernel` 4종 (Block-Jacobi/Prolong/Restrict/H8)
│       │   └── jax_backend.py           # JAX AD / 1D-TD / INN-TD 연산 및 Warp 인터롭
│       ├── geometry/
│       │   ├── mesh_model.py            # StructuredHexMesh3D (정형 H8, S0_centroid, 집중 질량)
│       │   ├── unstructured_mesh.py     # UnstructuredMesh3D (Tet4/Hex8 `.mdpa`/`.vtk`/Gmsh v2.2 `.msh` 파서·무손실 `.mdpa` 라이터)
│       │   ├── mpc_coupling.py          # RBE2 / RBE3 다점 구속 및 6-DoF 축면 분산기
│       │   ├── surface_mesh_io.py       # [v3.11.0] 순수 NumPy Binary/ASCII STL · OBJ · meshio 폴백 & 경계 대역 서브-셀 분율
│       │   └── voxel_sdf.py             # SDF / 비정형 메시 / 닫힌 삼각형 표면 복셀화 & Void Padding 라우터
│       ├── mbd/
│       │   ├── base_adapter.py          # BaseMBDAdapter (하중/변위/모션 통합 인터페이스)
│       │   ├── csv_mujoco_adapter.py    # MuJoCo / CSV 시계열 로더 + 로컬↔글로벌 SO(3) 변환
│       │   ├── signal_conditioning.py   # MBD 저역통과 필터링·리샘플링·합력 정합 자동 검증
│       │   ├── inertia_loads.py         # D'Alembert 3D 관성력(병진·원심·오일러·중력) & Inertia Relief
│       │   └── enforced_motion.py       # 변위 프로파일(SPCD: u_b(t), θ_b(t)) EBC/동적하중 변환
│       ├── dynamics/
│       │   ├── modal_1d_td.py           # 1D 분리 텐서 고유치 (고속 근사)
│       │   ├── modal_cms.py             # Craig-Bampton CMS 축소 동적 모델
│       │   ├── transient_newmark.py     # 모드 중첩 / 직접 Newmark-β 시간 적분기
│       │   ├── esl_extractor.py         # 동적 변형에너지 피크·엔벨로프·멀티모션 시점 추출 및 ESL 조립
│       │   ├── modal_transient_adjoint.py  # [Phase 5A Done] Warp/JAX/Analytic FP64 모달 과도 수반법 + 18기저 Mode-Accel + Daleckii-Krein
│       │   ├── direct_transient_adjoint.py # [Phase 5B Done] Revolve Binomial Checkpointing 직접 3D 과도 수반법
│       │   └── spacetime_pgd_solver.py     # [Phase 5C Done] 시공간(x,y,z,t) 1D 분리 PGD / Time-Slab / INN-TD 솔버
│       ├── solvers/
│       │   ├── base_solver.py           # BasePhysicsSolver 공통 인터페이스
│       │   ├── chidenn_1d_basis.py      # 1D C-HiDeNN (p, s, a) 형상함수 (경계 MLS 완전성 보장)
│       │   ├── nonneg_cp_hals.py        # 비음수 HALS CP 분해기 (SPD 보장, Warp/JAX 가속)
│       │   ├── chidenn_td_solver.py     # Data-Free 1D 분리 PGD-ALS (`hidenn_td`) / 행렬-프리 PCG (`hidenn_pcg`) / 3축 C-HiDeNN
│       │   ├── node_morphing_td.py      # 비균일 1D 노드 모핑 격자(`MorphedGrid1D`) 분리 PGD 연산자
│       │   ├── parametric_chidenn_td.py # [Phase H0+ Done] Track C: 4D/5D A Priori Parametric C-HiDeNN-TD (아핀 ALS + 3M×3M 갤러킨 재투영)
│       │   ├── itd_sdf_blending.py      # [Phase H0 Done] +ITD 직교 레이어 (SDF 블렌딩 강제 BC & 서브-셀)
│       │   ├── predict_and_correct.py   # [v3.10.0 Done] Track D: Track B/C 예측 + Matrix-Free 잔차 게이트 + PCG/+ITD 자동 보정
│       │   ├── greedy_rb_surrogate.py   # [v3.13.0 Done] Track E: A_q V^T 캐시 기반 Residual-Driven Greedy RB 대리모델
│       │   ├── direct_solver.py         # [v3.26.0 Done] Intel MKL PyPARDISO (mtype=2/-2/11) → SciPy splu 통합 직접해 래퍼
│       │   ├── gmg_preconditioner.py    # [v3.25.0 Done] Matrix-Free 3D GMG V-cycle 전처리기 (FP64, +ITD 호환)
│       │   ├── smart_router.py          # [v3.26.0 Done] Smart Auto-Router (solver/precond/+ITD/+PC+RB 자동 결정)
│       │   ├── solver_advisor.py        # [v3.27.0 Done] Adaptive Solver Advisor (메모리·속도·정확도 벤치마크 추천 순위표)
│       │   ├── hidenn_fem_solver.py     # [Done] 비정형 Tet4/Hex8 + JAX FP64 dC/dX r-adaptivity HiDeNN-FEM 솔버
│       │   └── rom_inn_surrogate.py     # Track B: 선형중첩 기저 / INN-TD / POD 파라메트릭 가속기
│       ├── kratos_adapter/              # Kratos Multiphysics 10.4.4 공식 통합 어댑터
│       │   ├── mdpa_bridge.py           # MeshModel ↔ Kratos .mdpa / ModelPart 양방향 변환기
│       │   ├── modal_dynamic.py         # Kratos Eigenvalue + Modal Superposition 동해석 실행기
│       │   ├── implicit_dynamic.py      # Kratos Implicit Dynamic (Bossak / Newmark-β) 시간적분 실행기
│       │   ├── kratos_opt_runner.py     # Kratos OptimizationApplication 단독 최적화 및 1-step Polish
│       │   ├── apply_esl_nodal_load_process.py # [v3.7.7 Done] ESL 절점하중 주입 Kratos 프로세스
│       │   └── kratos_dynamic_esl.py    # [Phase K2 On Hold] Kratos Implicit Dynamic 기반 네이티브 Outer ESL
│       ├── optimization/
│       │   ├── responses.py             # OptiStruct 급 응답·목적함수 (Compliance, Mass, f1, FRF, Stress, Disp)
│       │   ├── manufacturing_filters.py # MINDIM/MAXDIM, Draw(Single/Split/Radial), Extrusion, AM Overhang, Symmetry
│       │   ├── nlopt_optimizer.py       # NLopt (LD_MMA / LD_CCSAQ) 1차 표준 다중 제약 옵티마이저
│       │   ├── ipopt_optimizer.py       # CyIPOPT (IPOPT) 대규모 다중 비선형 제약 선택 백엔드
│       │   ├── native_oc_mma.py         # Warp/JAX GPU 상주 OC 및 커스텀 Svanberg MMA
│       │   ├── warm_start_bank.py       # 모션 특징 벡터 기반 기저 형상 뱅크 & Warm-Start 시드
│       │   ├── parametric_to_surrogate.py # [v3.19.0 Done] Stage T ParametricTOSurrogate (INN-TD Zero-Shot + Warm+RB-TO 재최적화)
│       │   ├── eslm_outer_loop.py       # [v3.7.8 Done] 독립 ESLM 외부 루프 모듈
│       │   └── esl_to_pipeline.py       # Outer ESL + Inner TO + Kratos Hybrid Gate 오케스트레이터
│       ├── verification/
│       │   ├── full_transient_audit.py  # Kratos Modal/Implicit Dynamic 기반 초기 vs 최적 전 구간 재검토
│       │   ├── static_vs_dynamic.py     # 단일 정적 피크 TO vs 동적 ESL TO 공정 비교 실증 엔진
│       │   ├── surrogate_gap_check.py   # HiDeNN vs Kratos 괴리율 자동 경보 및 Polish 트리거
│       │   └── connectivity_gate.py     # 3D 연결 성분 분석(부유 부재 제거·1요소 단절 사전 진단)
│       └── visualization/
│           ├── solid_voxel_plot.py      # 노출면 솔리드 3D 육면체 블럭(Poly3DCollection) 렌더러
│           ├── benchmark_dashboard.py   # 정량 대시보드·PGD vs FEM 1:1 비교 PNG 빌더
│           ├── benchmark_report_html.py # 오프라인 친절한 HTML 해설·포털(index.html) 생성기
│           ├── motion_esl_dashboard.py  # 모션·6-DoF 하중·동적 에너지·ESL 시점·변형 대시보드
│           └── vtk_stl_exporter.py      # ParaView VTK(밀도·변위·σ_vM·ε_eq) 및 CAD STL 내보내기
├── examples/
│   ├── quickstart_high_level_api.py     # 최상위 API 빠른 시작 (`18×8×8` 영구 대시보드 PNG/JSON)
│   ├── benchmark_guides.py              # ~~전 33종 / 34 HTML~~ **전 59종 예제 / 60 HTML** 오프라인 포털 생성기
│   ├── pgd_accuracy_limit_demo.py       # 저모드 분리 PGD 정확도 한계 진단 데모 스크립트
│   ├── stage0_hidenn_inference/         # [0단계 Done] H01~H17 (`+H17` 3계층 TO 가속) 18 PNG/MD/JSON
│   ├── stage_p_mechanical_doe_opt/      # [Stage P Done] P01~P12 대표 기구설계 12종 파라메트릭 DOE·최적화
│   ├── stage1_static/                   # [1단계] C-HiDeNN-TD-TO 정적 표준 벤치마크 & Kratos 시간/정확도 비교
│   │   ├── s01_3d_cantilever_scaling.py # 3D Cantilever (`16×8×8`·`48×12×12`·`24×8×8` TO PGD vs FEM)
│   │   ├── s02_3d_mbb_symmetry.py       # 3D MBB Beam (`28×8×10` 대칭 BC, MINDIM, NLopt LD_CCSAQ/MMA vs OC)
│   │   ├── s03_lbracket_stress_spcd.py  # 3D L-Bracket (`20×8×20` P-norm 응력 제약 + 변위 프로파일 SPCD)
│   │   ├── s04_multiload_rbe_box.py     # 3D Multi-Load (`24×8×8` 굽힘+비틀림, RBE2/RBE3, KS Min-Max)
│   │   ├── s05_mfg_constraints_suite.py # 주조 Draw / Extrusion / AM Overhang / Symmetry (`24×8×8`)
│   │   ├── s06_3d_true_mbb_roller.py    # 3D True Half-MBB (`30×6×10` 롤러 BC, 6종 솔버 비교, `pasteljet`)
│   │   ├── s07_3d_arch_bridge.py        # 3D Arch Bridge (`30×6×10` PP vs PR, 분리 컬러바 · 6종 솔버)
│   │   ├── s08_3d_torsion_and_michell.py # 3D 순수 비틀림(`20×8×8`) + Michell(`24×6×12`), 독립 컬러바 · 6종 솔버
│   │   ├── s09_robot_hub_cad_stl_and_polish.py # 이중 원통 허브 로봇 링크(`40×8×12`) PCG · Kratos Polish · 수밀 STL · Track B
│   │   └── s10~s15_*.py                        # [v3.18.0 Done] 고해상도 3-Way TO 6종 (`M09~M14`, `13k~17k DoF`)
│   ├── stage_t_parametric_to_transfer/ # [Stage T Done] T01~T06 하중·고정부 변화 파라메트릭 TO 전이 4-Way 검증 (`common_param_to.py`, `run_stage_t_suite.py`, 7 PNG/MD/JSON)
│   └── stage2_dynamic/                  # [2단계] 동적 하중 · MBD · ESL · Kratos Implicit Dynamic 검증
│       ├── d01_eigenfreq_frf_beam.py    # 고유진동수 제약(Pedersen 2000) 및 조화 가진 FRF (`24×8×8`)
│       ├── d02_transient_pulse_esl.py   # 과도 충격·사인파 ESL TO vs Kratos Implicit Dynamic (`24×8×8`)
│       ├── d03_robot_frame_mbd_proof.py # 이중 원통 허브(`32×8×12`) 70 kgf 5종 MBD+관성력 vs 정적 피크 실증
│       ├── d04_multi_motion_reopt.py    # 이중 원통 허브(`32×8×12`) 다중 동작 통합 & OOD Warm-Start 재최적화
│       ├── d05_beyond_esl_modal_adjoint.py # [Phase 5A Done] 이중 원통 허브(`32×8×12`) Outer ESL vs Modal Adjoint (`nlopt_ccsaq`)
│       ├── d06_spacetime_pgd_and_cms_proof.py # [Phase 5C Done] 4D Space-Time PGD/4-Slab 충격 · 10k 압축 · CB CMS · 1D-TD 고유모드
│       └── d07_robot_hub_frame_mbd_proof.py # 이중 원통 허브(`36×8×12`) 70 kgf 점프 착지 3-Way + Kratos Bossak + STL
└── tests/                               # ~~35개 모듈 (227 passed, 2 CUDA)~~ **전체 38개 테스트 모듈 (240 passed, 4 CUDA deselected)**
    ├── test_gmg_preconditioner.py       # [v3.25.0 Done] Matrix-Free 3D GMG + Warp 커널 (5 CPU + 1 CUDA)
    ├── test_smart_router_and_direct_solver.py # [v3.26.0 Done] PyPARDISO(mtype=2/-2/11) & Smart Auto-Router (4건)
    ├── test_solver_advisor.py           # [v3.27.0 Done] Adaptive Solver Advisor · OOM 가드 · Studio 추천 API (3건)
    ├── test_studio_all_in_one.py        # [v3.14.0 Done] Studio /portal · direct_adjoint · Track D/E 스윕 (3건)
    ├── test_studio_track_compare.py     # [v3.22.0 Done] Studio Track vs FEM 비교기 (5건)
    ├── test_stage_p_harness.py          # [v3.17.0 Done] Stage P 하니스·스코어카드 검증
    ├── conftest.py
    ├── test_advanced_theory.py
    ├── test_app_and_7models.py
    ├── test_benchmarks_and_warmstart.py
    ├── test_cad_stl_itd_pipeline.py     # [v3.11.0 Done] STL/OBJ 파싱·서브-셀 +ITD·Studio CAD 업로드 (3건)
    ├── test_chidenn_kronecker_equiv.py  # 1D 분리 연산자 vs 3D FEM 에너지 오차 < 1e-12 검증
    ├── test_code_review_hardening.py
    ├── test_config_and_backends.py      # CPU/GPU 백엔드 전환 및 스키마 검증
    ├── test_direct_transient_adjoint.py # [Phase 5B Done] Revolve DP·체크포인팅·FD·Modal 교차검증 (12건)
    ├── test_esl_nodal_load_process.py   # [v3.7.7 Done] Kratos ESL 절점하중 주입 프로세스 (6건)
    ├── test_eslm_outer_loop.py          # [v3.7.8 Done] 독립 ESLM 외부 루프·요소별 Properties (4건)
    ├── test_extended_manufacturing.py   # 3-pln-xyz / cyclic(전차수·비정사각 adjoint FD) / MINDIM opening FD / split·radial draw / MAXDIM FD 검증 (13건)
    ├── test_greedy_rb_surrogate.py      # [v3.13.0 Done] Track E Greedy RB 2D 아핀 정직교·OOD·Track D 연계 (1건)
    ├── test_inertia_relief.py           # Free-Free Inertia Relief 자가평형·3-2-1 불변성 검증 (5건)
    ├── test_kratos_10_4_4_adapter.py    # Kratos 10.4.4 모달·Implicit Dynamic 연동 테스트
    ├── test_library_api.py              # 패키지 메타데이터(3.0.0)·API·설정 검증
    ├── test_manufacturing_filters.py    # 기본 공정 필터·민감도(FD) 검증
    ├── test_mbd_inertia_spcd.py         # 로컬↔글로벌 변환, D'Alembert 관성력, SPCD 반력 검증
    ├── test_modal_transient_adjoint.py  # [Phase 5A Done] 3백엔드 패리티·Daleckii-Krein·API 통합 (12+1 CUDA)
    ├── test_nlopt_multiconstraint.py    # NLopt LD_CCSAQ/LD_MMA 다중 제약 4종 FD 검증
    ├── test_outer_esl_and_inertia_sens.py # Outer ESL 재추출 및 관성 민감도 FD 검증
    ├── test_parametric_chidenn_td.py    # [Phase H0+ Done] 1D/2D C-HiDeNN·4D/5D A Priori·FRF·+ITD·r-adapt·비정형 Kratos 검증 (9+1 CUDA)
    ├── test_parametric_to_transfer.py   # [v3.19.0 Done] Stage T ParametricTOSurrogate 체적 보존·ID/OOD·Warm+RB-TO 검증 (3건)
    ├── test_pgd_and_verification.py     # 솔버 네이밍/별칭, 3축 C-HiDeNN, INN ON/OFF, kratos_only, 과도감사
    ├── test_pgd_matrix_free_solver.py   # Matrix-Free PGD/ALS, MorphedGrid1D, SeparatedPenaltyBC
    ├── test_phase3_extensions.py        # [Track A/B Done] Block-Jacobi/p1-finish & 확장 5모듈 검증 (6건)
    ├── test_spacetime_pgd.py            # [Phase 5C Done] 4D Space-Time PGD / Time-Slab / 10,001 step (5건)
    ├── test_stage0_fe_benchmarks.py     # [Phase H3+ Done] Stage 0 공통 지표·Exit Gate·17 PNG/MD/JSON·H01 Kratos 정합 (3건)
    ├── test_stl_and_kratos_polish.py    # CAD STL(binary/ASCII/Taubin) & Kratos 1-step Polish 폐루프 (2건)
    ├── test_studio_v4_and_to_fixes.py   # [v3.6.0+ Done] Studio v4.0 API·TO P0/P1 VJP·프레임 압축 (11건)
    ├── test_track_d_and_itd_integration.py # [v3.10.0 Done] Track D ID/OOD·+ITD roller/SPCD·R01~R06·Studio API (5건)
    ├── test_unstructured_mesh_and_sdf.py # Tet4/Hex8 파서·.mdpa/.vtk 왕복·SDF/표면 복셀화 검증 (10건)
    └── test_visualization_dashboards.py # 대시보드 PNG(공유/분리 컬러바)·34 HTML 오프라인 포털 검증 (9건)




```

## 6. 단계별 개발 마스터플랜 (Phased Roadmap — MVP-1 수직 슬라이스 우선)

> **수직 슬라이스(Vertical Slice) 전략**: 초기 스코프 과대(Scope Creep)를 막기 위해, 전체 기능 구현에 앞서 `MVP-1`에서 `Windows uv + Warp(CPU/GPU) + C-HiDeNN-TD + NLopt(LD_CCSAQ) + Kratos 10.4.4 검증` 조합으로 `S01(정적 외팔보)` → `D03(로봇 프레임 1개 모션 MBD + 정적 vs 동적 실증)`을 먼저 끝까지 관통시킨 뒤, Phase 2\~4에서 OptiStruct 공정 제약·IPOPT·비정형 메시·멀티모션·INN-TD를 플러그인으로 확장합니다.

| 단계 | 마일스톤 명칭 | 핵심 구현 모듈 | 완료 기준 (Exit Gate) | 예상 기간 | 
| ----- | ----- | ----- | ----- | ----- | 
| **MVP-1 (`Done`)** | **수직 슬라이스 End-to-End 관통 (최우선)** | `backends/`(FP64 계약), `mbd/`(전처리·6-DoF·관성력), `chidenn_td_solver.py`, `nlopt_optimizer.py`, `kratos_adapter/`(검증), `connectivity_gate.py` | Windows `uv sync` 후 `S01`(정적 외팔보) 및 `D03`(로봇 프레임 1모션 MBD 정적 vs 동적 실증)을 Kratos `10.4.4` 교차검증까지 무오류 완주. | 2주 | 
| **Phase 0 (`Done`)** | **공통 인프라 고도화 & 비정형 메시 기반** | `pyproject.toml`, `backends/` (Warp CPU/GPU + JAX), `geometry/`, `kratos_adapter/mdpa_bridge.py`, `solid_voxel_plot.py` | Windows `uv sync` 완료, `device="cpu" \| "cuda"` 전환 테스트 통과, Kratos `10.4.4` 정적/모달/Implicit Dynamic 기본 실행 및 솔리드 육면체 렌더링 확인. | 1주 |
| **Phase 1 (`Done`)** | **MBD 어댑터 & OptiStruct 급 BC/하중** | `mbd/` (로컬↔글로벌, 6-DoF RBE2/3, SPCD 변위 프로파일, D'Alembert 관성력, Inertia Relief) | 강체 자유낙하/회전 평형 오차 `< 1e-10`, SPCD 반력 및 관성력이 Kratos `10.4.4` 기준해와 일치. | 1.5주 | 
| **Phase 2 (`Done`)** | **C-HiDeNN-TD + 동적 ESL + OptiStruct 급 목적/공정 제약** | `solvers/chidenn_td_solver.py`, `dynamics/`, `optimization/responses.py`, `manufacturing_filters.py`, `mma_optimizer.py` | 1D 분리 vs 3D FEM 오차 `< 1e-12`, 공정 제약(Draw/Extrusion/Overhang/Symmetry/MINDIM) 민감도 FD 검증 통과, Kratos `10.4.4` 독립 검증에서 $f_1 \ge f_{\min}$ 및 안전율 충족. | 3주 | 
| **Phase 3 (`Done`)** | **Kratos 단독·하이브리드 어댑터 & 초고속 재최적화** | `kratos_adapter/kratos_opt_runner.py`, `warm_start_bank.py`, `rom_inn_surrogate.py`, `hidenn_fem_solver.py` | `kratos_only` vs `hidenn_kratos_hybrid` 1:1 벤치마크 완료, 다중 동작 통합 구조 도출, 신규 모션 변경 시 Kratos 단독 대비 `>= 10×` 가속 + 괴리율 `< 10%`. | 2.5주 | 
| **Phase 4 (`Done`)** | **정적 vs 동적 Kratos Implicit Dynamic 실증 & 패키징** | `verification/static_vs_dynamic.py`, `full_transient_audit.py`, `vtk_stl_exporter.py`, `examples/` | 단일 정적 피크 TO 대비 동적 ESL TO의 Kratos Implicit Dynamic 전 구간 응력·변형률 우월성 자동 리포트 완성. | 1.5주 | 
| **Phase 5A (`Done`)** | **Beyond-ESL 모달 과도 수반법 (`M5A-1~M5A-4`, 최우선 권장)** | `dynamics/modal_transient_adjoint.py`, `api.py` (`dynamic_method="modal_adjoint"`), `d05_beyond_esl_modal_adjoint.py` ([상세 계획](BEYOND_ESL_THEORY_AND_DEV_PLAN.md)) | 3종 백엔드(`analytic`/`jax`/`warp`) `< 1e-12`, 절단 고유공간·중복 고유치 FD `< 1e-5`, 기존 `108 passed` 무손상, `D05` Kratos `10.4.4` Implicit Dynamic 기준 Outer ESL 대비 개선 입증. | 2주 | 
| **Phase 5B (`Done`)** | **직접 3D 과도 수반법 (`M5B-1`, 고정밀 기준선·비선형 확장)** | `dynamics/direct_transient_adjoint.py` (Binomial Checkpointing / Revolve, [상세 계획](BEYOND_ESL_THEORY_AND_DEV_PLAN.md)) | 소·중규모 3D 과도 방정식 FD `< 1e-5`, `Revolve` vs 전체 저장 `< 1e-12` 및 `M5A` 모드 절단 오차 교차검증. | 2주 | 
| **Phase 5C (`Done`)** | **시공간 분리 Space-Time PGD / INN-TD (`M5C-1`)** | `dynamics/spacetime_pgd_solver.py`, `solvers/rom_inn_surrogate.py` (`Time-Slab PGD`, [상세 계획](BEYOND_ESL_THEORY_AND_DEV_PLAN.md)) | 공간 $(x,y,z)$ + 시간 $t$ 1D 모드 $T_m(t)$ 분리 및 `Time-Slab PGD`로 장시간(`>= 10,000` step) 초저메모리 과도 해석·최적화 검증. | 3주 |
| **Phase K1 (`On Hold`)** | **Studio Kratos 단독 정적 최적화 옵션** | `app/server.py`, `app/static/index.html`, `examples_catalog.py`, `kratos_adapter/kratos_opt_runner.py` ([계획](../dev_log/plan_kratos_dynamic_option_20261223.md)) | Studio에서 `solver_mode="kratos_only"` 실행, S06~S08 `IoU=100%` 등가, SSE 진행·취소·프레임·내보내기 동작, 서버 계약 테스트 + 전체 회귀 무손상. | 1주 |
| **Phase K2 (`On Hold`)** | **Kratos-native 동적 옵션 (`dynamic_method="kratos_implicit"`)** | `kratos_adapter/implicit_dynamic.py`, `kratos_adapter/kratos_dynamic_esl.py`(신규), `api.py`, `examples_catalog.py`, `app/` | Kratos 변위 스냅샷 피크 정합 `< 1e-10`, ESL 합력 평형 `< 1e-10`, D02/D03 1케이스 실측 재현, Studio 동적 옵션 실행, `@pytest.mark.kratos` 통과. | 2.5주 |
| **Phase K3 (`On Hold`)** | **Kratos OptApp 완전 동적 최적화 (장기 R&D)** | `kratos_adapter/kratos_opt_runner.py` 확장 | Kratos `10.4.4` 내부 동적 민감도/유한차분 정합 확보 후 착수(현재 단독 동적 TO 미지원 전제). | TBD |
| **Phase H0 (`Done`)** | **Stage 0 공통 기반 & 4D/5D A Priori / 1D C-HiDeNN / `+ITD` 코어** | `chidenn_1d_basis.py`, `rom_inn_surrogate.py`, `parametric_chidenn_td.py`, `itd_sdf_blending.py`, `hidenn_fem_solver.py`, `common_fe_bench.py` ([계획](../dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md)) | `eval_chidenn_1d_weights`, 1D C-HiDeNN 보간+잔차 PCG 보정, 4D/5D A Priori PGD, `+ITD` SDF 블렌딩, $r$-adaptivity 루프, `test_parametric_chidenn_td.py` 통과 + `ruff` 0. | 1주 |
| **Phase H1 (`Done`)** | **Stage 0 Data-Free FE 추론 6대 검증 (`H01~H06`)** | `examples/stage0_hidenn_inference/h01~h06_*.py` | **`Track FEM` vs `Track A` / `Track A+ITD`**: 6개 JSON·PNG(`pasteljet`, 3D 실비율), `H01` 56k DoF `0 B` 실측, `H02` $\nabla_\rho C$ $\cos\theta_g$, `H05/H06` Kratos 교차검증 (CPU 2~4 min). | 1주 |
| **Phase H2 (`Done`)** | **Stage 0 1D/2D 매개변수 사전학습 & 고전 FEM 검증 (`H07~H14`)** | `examples/stage0_hidenn_inference/h07~h14_*.py`, `run_stage0_suite.py` | **`Track FEM` vs `Track A` vs `Track B`/`B+ITD` vs `Track C`/`C+ITD`**, ID/OOD 누수 방지, $N_{\text{be}}$ 산출, `H10` TO 루프 게이트, `H11~H14` 고전 FEM 및 Dual-Gate 스코어카드. | 1.5주 |
| **Phase H3 (`Done`)** | **Stage 0 HTML 포털 연동 · 회귀 통합 · GPU 준비** | `benchmark_guides.py` (`18→34 HTML`), `tests/test_stage0_fe_benchmarks.py` | `pytest -m "not cuda"` 전수 통과, `ruff` 0, HTML 링크/BOM 0, `@pytest.mark.cuda` 패리티 템플릿 완비. | 0.5주 |
| **Phase H4 (`Done — v3.10.0~v3.13.0`)** | **`Track D` · `Track E` · `+ITD` · 외부 CAD/STL 업로드 · 6대 안전 라우터 통합** | `predict_and_correct.py`, `greedy_rb_surrogate.py`, `surface_mesh_io.py`, `api.py`, `examples_catalog.py`, `app/`, `h15~h16_*.py` | `from_surface_mesh()`, `POST /api/cad/upload`, `use_itd_bc=True`(`0.0` 누설), `R01~R06`, `H15/H16`, Studio v4.0 라이브 HTTP 스모크, **`201 passed, 2 CUDA deselected`**. | 완료 |
| **Phase T (`Done — v3.19.0`)** | **Stage T (`T01~T06`): 하중·고정부 변화 파라메트릭 TO 추론 및 고속 재최적화 검증** | `optimization/parametric_to_surrogate.py`, `examples/stage_t_parametric_to_transfer/`, `tests/test_parametric_to_transfer.py` | 6종×3쿼리 4-Way `Kratos 10.4.4` 검증 완료(`ZS Go 0 · Cond 0 · No-Go 6` / `Warm+PC+RB+ITD Go 2 · Cond 3 · No-Go 1`), **`60 HTML`** 포털 통합(`cold_rb_to_vs_fem_guide.html` 포함). | 완료 |
| **Phase G/R (`Done — v3.25.0~v3.26.1`)** | **Matrix-Free 3D GMG + Warp · Intel MKL `PyPARDISO` · Smart Auto-Router · GPU 리뷰 패치** | `warp_gmg_kernels.py`, `gmg_preconditioner.py`, `direct_solver.py`, `smart_router.py`, `GPU_GMG_PORTING_GUIDE.md` | GMG 반복수 `-93.2~-93.7%`, `PyPARDISO mtype=2` `17.5× vs SuperLU`, 무설정 `auto` 라우터 + Studio UI, CUDA 리뷰 7건 패치. | 완료 |
| **Phase W0 (`Done — v3.27.0`)** | **Adaptive Solver Advisor + Warp/`pyFANTOM` 초저메모리 전략** | `solver_advisor.py`, `WARP_PYFANTOM_MEMORY_STRATEGY.md`, `api.py`, `app/` | 8종 후보 벤치마크(메모리·속도·정확도) 순위표 + OOM 가드 + Studio `[추천 솔버 순위]` 탭 원클릭 `[적용]`. | 완료 |
| **Phase W1~W4 (`Planned`)** | **Hybrid-GMG (`pyFANTOM` 흡수) · `warp.fem` 비정형 솔버 · `AdaptiveNanogrid` · GPU 실측** | `warp_gmg_kernels.py`, `gmg_preconditioner.py`, `warp_fem_solver.py`(계획) ([전략서](WARP_PYFANTOM_MEMORY_STRATEGY.md)) | W1 L0 Gather + L1+ Galerkin/W-Cycle, W2 `Tetmesh/Hexmesh` BSR+FSAI, W3 AM Warp/`AdaptiveNanogrid`, W4 GPU FP32 전처리기·CUDA Graph. | 로드맵 |

## 7. 이론·기술별 참고 문헌 및 자기 검증 매트릭스 (Anti-Hallucination Audit)

본 계획서의 모든 이론·소프트웨어 스펙은 실제 출판 논문, 공식 배포 문서(PyPI/GitHub), 및 본 세션 프로토타입 실행 결과에 의해 교차 검증되었습니다.

| 프레임워크 구성 기술 | 검증된 참고 문헌 및 공식 문서 | 핵심 이론 및 구현 포인트 | 검증 근거 | 
| ----- | ----- | ----- | ----- | 
| **HiDeNN / HiDeNN-FEM** | • Zhang, L. et al. (2021). *Hierarchical deep-learning neural networks: finite elements and beyond.* Computational Mechanics, 67, 207–230.  • Saha, S. et al. (2021). *HiDeNN: An AI framework for computational science and engineering.* CMAME, 373, 113452.  • Zhang, L., Cheng, L., et al. (2023). *HiDeNN-FEM: a seamless machine learning approach to nonlinear FEA.* Computational Mechanics. | FEM 형상함수의 신경망 등가 표현, 절점 $r$-adaptivity, Kronecker-delta 강한 EBC. | `hidenn/03_jax_core_reference.py`, `hidenn/hidenn_general_framework.py` | 
| **C-HiDeNN & C-HiDeNN-TD-TO** | • Lu, Y., Li, H., ..., & Liu, W. K. (2023). *C-HiDeNN: finite elements, IGA, tensor decomposition, and beyond.* Computational Mechanics, 72(2), 333–362.  • Li, H., Knapik, S., ..., Park, C., ..., & Liu, W. K. (2023). *C-HiDeNN-TD for high-resolution topology optimization.* Computational Mechanics, 72(2), 363–382. DOI: `10.1007/s00466-023-02292-0`  • Park, C. et al. (2023). *C-HiDeNN with GPU acceleration.* Computational Mechanics, 72(2), 383–409. DOI: `10.1007/s00466-023-02329-4`  • Guo, J. et al. (2024). *C-HiDeNN-TD: a scalable surrogate modeling approach.* arXiv:2409.00329.  • Kolda, T. G., & Bader, B. W. (2009). *Tensor decompositions and applications.* SIAM Review, 51(3), 455–500. | Data-Free 1D 변수 분리 텐서분해(CP/PGD) + 컨볼루션 고차 형상함수 $(s, a, p)$로 3D 행렬 조립 없는 대규모 TO 수행. | `hidenn/robot_frame_liu_chidenn_td.py` (에너지 오차 `2.225e-16`, `96×24×24` 184k DoF 0바이트 조립 실증) | 
| **INN / INN-TD / Ex-HiDeNN** | • Park, C., Saha, S., ..., & Liu, W. K. (2025). *Unifying machine learning and interpolation theory via interpolating neural networks.* Nature Communications, 16(1). arXiv:2404.10296.  • Guo, J. et al. (2025). *INN-TD.* ICML / PMLR v267.  • Batley, R. T., Park, C., Liu, W. K., & Saha, S. (2025). *Ex-HiDeNN.* Computational Mechanics, arXiv:2507.05498, DOI: `10.1007/s00466-025-02719-w`. | 공간-시간-파라미터(S-T-P) 통합 보간 연산자 기반 파라메트릭 가속. | `hidenn/papers/` 로컬 원문 7편 및 `hidenn/01_literature_and_equations.md` | 
| **ITD (Immersed Tensor Decomposition)** | • Zhang et al. (2026). *Geometry-Preserving Reduced-Order Modeling via Immersed Tensor Decomposition.* | 직교 배경 격자 위 SDF 블렌딩 함수($\mathbf{u}=\mathbf{g}+\phi_{\text{SDF}}\mathbf{u}_{\text{TD}}$, $\phi|_{\Gamma_D}=0$)로 페널티·리메싱 없이 곡면·홀 Dirichlet BC를 강제하는 `+ITD` 직교 레이어. | Stage 0 계획서(`v3.8.3`) `+ITD` 직교 설계 반영 |
| **JAX-FEM & NVIDIA Warp** | • Xue, T., Liao, S., ..., Liu, W. K., & Cao, J. (2023). *JAX-FEM.* Computer Physics Communications, 291, 108802.  • NVIDIA Warp Official Docs (`warp-lang`, `nvidia.github.io/warp/`): Windows x86-64 CPU/CUDA 네이티브 휠 및 JAX 인터롭 공식 지원. | JAX 자동미분 + NVIDIA Warp Windows 네이티브 GPU/CPU 미분가능 물리 커널 결합. | PyPI/공식 문서 확인 및 `hidenn/refs/jax-fem/` | 
| **Kratos Multiphysics `10.4.4`** | • Kratos Multiphysics PyPI (`KratosMultiphysics`, `KratosStructuralMechanicsApplication`, `KratosOptimizationApplication`, `KratosMappingApplication` `10.4.4`).  • OptimizationApplication (OptApp) 기반 연속체 위상·형상최적화 문헌 (DOI: `10.3934/acse.2025001`, 2025). | 모달 기반 동해석, Implicit Dynamic(Bossak/Newmark), 내장 `OptimizationApplication` 단독 최적화 및 검증. | PyPI `10.4.4` 배포 및 OptApp 아키텍처 확인 | 
| **ESLM (동적 등가정하중법)** | • Park, G.-J. & Xu, S. (2026). *Overview of the Equivalent Static Load Method for Nonlinear Response Topology Optimization.* Acta Mechanica Solida Sinica. DOI: `10.1007/s10338-026-00838-2`  • Kang, B.-S., Choi, W.-S., & Park, G.-J. (Hanyang Univ. ESLM 유연다물체/동적응답 TO 시리즈). | 동적 응답 변위장과 동일한 정적 변위를 유발하는 $\mathbf{f}_{\text{ESL}}=\mathbf{K}\mathbf{u}_{\text{dyn}}$ 추출 및 외곽/내곽 분리 반복. | `hidenn/robot_frame_esl_ir_topopt.py`, `hidenn/robot_frame_10case_fine_pure_td_esl.py` | 
| **SIMP / NLopt(MMA·CCSAQ) / IPOPT & OptiStruct 급 공정 제약** | • Bendsøe, M. P., & Sigmund, O. (2003). *Topology Optimization: Theory, Methods, and Applications.* Springer-Verlag, ISBN 3-540-42992-1.  • Svanberg, K. (1987). *The method of moving asymptotes.* IJNME, 24(2), 359–373; Svanberg, K. (2002). *A class of globally convergent optimization methods based on conservative convex separable approximations.* SIAM J. Optim., 12(2), 555–573.  • Johnson, S. G., *The NLopt nonlinear-optimization package* (`LD_MMA`, `LD_CCSAQ`); Wächter, A., & Biegler, L. T. (2006). *On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming (IPOPT).* Math. Program., 106, 25–57.  • Altair OptiStruct / Inspire Manufacturing Controls 공식 가이드. | 검증된 C++ `NLopt (LD_MMA/LD_CCSAQ)` 및 `IPOPT` 다중 제약 최적화 + 주조·압출·적층제조 오버행·대칭 필터 체인. | `nlopt` Windows 휠 / `cyipopt` 생태계 및 `hidenn/topopt_chidenn_td_3d_jax_mma.py` 확인 | 

| **고유치 TO · 응력 제약 · AM 필터 · ESLM 이론 감사** | • Pedersen, N. L. (2000). *Maximization of eigenvalues using topology optimization.* SMO, 20(1), 2–11. DOI: `10.1007/s001580050130`. • Stolpe, M. (2014). *On the equivalent static loads approach for dynamic response structural optimization.* SMO, 50(6); Stolpe, M., Verbart, A., & Rojas Labanda, S. (2018). SMO, 58(1), 139–154. • Le, C., Norato, J., Bruns, T., Ha, C., & Tortorelli, D. (2010). *Stress-based topology optimization for continua.* SMO, DOI: `10.1007/s00158-009-0440-y`. • Langelaar, M. (2017). *An additive manufacturing filter for topology optimization of print-ready designs.* SMO, 55(3), 871–883. DOI: `10.1007/s00158-016-1522-2`; van de Ven, E. et al. (2020). *Overhang control based on front propagation in 3D TO.* | 저밀도 인공 모드 차단(수정 질량 보간), ESLM 설계 의존 관성 민감도·F-ESL 보정, qp-완화 지역 P-norm 응력 제약, 정형/비정형 AM 오버행 필터. | 동료심사 원문 DOI 확인 및 4.7절 보강 설계 반영 완료 |
| **대규모 Matrix-Free 3D GMG · Deflated/Recycled PCG · Intel MKL PARDISO** | • Aage, N., Andreassen, E., Lazarov, B. S., & Sigmund, O. (2017). *Giga-voxel computational morphogenesis for structural design.* Nature, 550, 84–86. • Wu, J., Dick, C., & Westermann, R. (2016). *A system for high-resolution topology optimization.* IEEE TVCG, 22(3), 1195–1208. • Wang, S., de Sturler, E., & Paulino, G. H. (2007). *Large-scale topology optimization using preconditioned Krylov subspace methods with recycling.* IJNME, 69(12), 2441–2468. • Saad, Y. (2000) / Tang, J. M. et al. (2009) Deflated PCG. • Schenk, O., & Gärtner, K. (2004). *Solving unsymmetric sparse systems of linear equations with PARDISO.* FGCS, 20(3), 475–487. | $O(N)$ Matrix-Free 3D GMG V-cycle + NVIDIA Warp 커널, 매 스텝 $K$-직교 Deflated RB (`+RB`), SPD/부정치/비대칭 `PyPARDISO (mtype=2/-2/11)` 직접해 통합. | `gmg_preconditioner.py`, `warp_gmg_kernels.py`, `direct_solver.py`, `smart_router.py`, `tests/test_gmg_preconditioner.py`, `tests/test_smart_router_and_direct_solver.py` |
| **Beyond-ESL 동적 수반법 (Modal / Direct Transient Adjoint & Space-Time PGD)** | • Kang, B.-S., Park, G.-J., & Arora, J. S. (2006). *A review of optimization of structures subjected to transient loads.* SMO, 31(2), 81–95. • Jensen, J. S., Nakshatrala, P. B., & Tortorelli, D. A. (2014). *On the consistency of adjoint sensitivity analysis for structural optimization of linear dynamic problems.* SMO, 49(5), 831–837. • Zhao, J., & Wang, C. (2016). *Dynamic response topology optimization in the time domain using functionally graded material / adjoint sensitivity.* SMO, 53(1), 101–114. • Griewank, A., & Walther, A. (2000). *Algorithm 799: Revolve: an implementation of checkpointing for the reverse or adjoint mode of computational differentiation.* ACM TOMS, 26(1), 19–45. • Chinesta, F., Leygue, A., Bordeu, F., Aguado, J. V., Cueto, E., González, D., Alfaro, I., Ammar, A., & Huerta, A. (2013). *PGD-based computational vademecum for efficient design, optimization and control.* ACME, 20(1), 31–59. | 모달 좌표계 Newmark-$\beta$ AD 수반 미분 + Mode-Acceleration 정적 보정, Binomial Checkpointing(Revolve) 직접 과도 수반, 시공간 분리 PGD(`T_m(t)`). | Phase 5A~5C 로드맵 및 4.2절 5항 정식화 근거 반영(세부 수치 검증은 구현 단계에서 FD `< 1e-5` 및 Kratos 대조 예정) |

### 자기 검증 체크리스트 (Self-Audit Verification Gate)

* **No-Mock Audit**: 모든 물리 수치가 실제 Warp/JAX HiDeNN 또는 Kratos `10.4.4` 솔버 출력에서 계산되었는가?

* **Windows CPU/GPU Parity**: Windows `uv` 환경에서 `device="cpu"`와 `device="cuda"` 간 물리 해 상대오차가 `< 1e-5` 이내인가?

* **Energy & Equilibrium Check**: 1D `-TD` vs 3D FEM 에너지 오차 `< 1e-12`, 로컬↔글로벌 변환 및 D'Alembert 관성력 평형 오차 `< 1e-10`인가?

* **Manufacturing Constraint & Sensitivity Check**: 각 공정 제약(Draw/Extrusion/Overhang/Symmetry/MINDIM)이 기하 규칙을 만족하고 유한차분(FD) 민감도와 일치하는가?

* **Kratos 10.4.4 Independent Gate**: 최종 최적 형상을 Kratos 모달·Implicit Dynamic으로 독립 검증해 HiDeNN 대비 괴리율과 안전율(SF)을 투명하게 보고했는가?

## 8. 기능 구현 · 변경 · 개선 이력 관리 대장 (Living Document Tracker)

### 8.1 기능 구현 상태 보드 (Feature Status Tracker)

| Feature ID | 기능 명칭 | 목표 단계 | 현재 상태 | 담당 모듈 | 검증 결과 / 비고 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **F-01** | Windows `uv` 환경 + Warp/JAX CPU·GPU 이중 백엔드 | Phase 0 | `Done` | `backends/` | Windows `uv` + Python `3.12.13` + Warp `1.20.1` `cpu`/`cuda`/`auto` 이중 백엔드 CPU 실검증 완료(`@pytest.mark.cuda` 유지) | 
| **F-02** | 정형 H8 / 비정형 메시 로더 · 외부 CAD/STL 업로드 · Kratos `.mdpa` 브릿지 | Phase 0 / H4 | `Done` | `geometry/unstructured_mesh.py`, `surface_mesh_io.py`, `voxel_sdf.py`, `kratos_adapter/mdpa_bridge.py`, `app/server.py` | 정형 H8·비정형 Tet4/Hex8 `.mdpa`/`.vtk`/Gmsh v2.2 `.msh` 파서·무손실 `.mdpa` 왕복(`0.0`), SDF/표면 복셀화, 순수 NumPy Binary/ASCII STL·OBJ 파서, `DesignProblem.from_surface_mesh()` + 서브-셀 `+ITD` 및 Studio `POST /api/cad/upload` 완료 (`10 + 3 passed`) | 
| **F-03** | MuJoCo/CSV 6-DoF 하중·모션 & 로컬↔글로벌 변환 | Phase 1 | `Done` | `mbd/csv_mujoco_adapter.py` | 70 kgf 5종 CSV·경계 단위 변환(`mujoco_si`↔`mm_N_s`)·SO(3) 회전·RBE 합력/모멘트 평형 `< 1e-10` 완료 | 
| **F-04** | 변위 프로파일(SPCD) & D'Alembert 관성력 / Inertia Relief | Phase 1 | `Done` | `mbd/enforced_motion.py`, `inertia_loads.py` | SPCD·관성력·설계 의존 정확 민감도(FD `2.38e-6`)·Free-Free Inertia Relief(6-DoF 자가평형 `3.32e-16/1.26e-16`, 3-2-1 불변성 `1.57e-14`, `5 passed`) 완료 |
| **F-05** | Data-Free C-HiDeNN-TD (비음수 HALS CP + PGD 캐시·Warm-Start · `+ITD` 순수 PGD-ALS) | Phase 2 / v3.29 | `Done` | `solvers/chidenn_td_solver.py`, `solvers/itd_sdf_blending.py`, `node_morphing_td.py`, `nonneg_cp_hals.py` | `v3.29.0`: 1D 모드 캐시(`O(M²Rn²)→O(MRn)`) + BLAS + CP/PGD Warm-Start로 단일 `24×8×10` **`4.86×` cold / `12.8×` warm** 가속(`C=11.1219` 일치), `121,875 DoF` **`0.40s / 1.5 MB` (`4.54× vs GMG`, `ΔC -0.10%`)**. 급경계 `0/1` TO(`24×8×10`)는 `TD-Bal+ITD IoU 90.1%` vs `FEM/PCG 100%`. |
| **F-06** | Outer ESL 동적 루프 + 모달/과도 해석 | Phase 2 | `Done` | `dynamics/esl_extractor.py`, `optimization/esl_to_pipeline.py`, `api.py` | 실 고유모드(`eigsh`/Pedersen 2000) 재추출·모드가속 잔차보정·감쇠/수렴 이력(`OuterESLCycleRecord`) 통합 완료 |
| **F-07** | OptiStruct 급 목적함수·제약 & NLopt(MMA/CCSAQ)·IPOPT | Phase 2 | `Done` | `optimization/responses.py`, `nlopt_optimizer.py`, `ipopt_optimizer.py`, `api.py`, `examples_catalog.py` | `NLopt LD_CCSAQ/LD_MMA` 직결 완료(4종 FD `< 2.4e-6`), `IPOPTOptimizer`(`cyipopt` & SciPy `SLSQP` 폴백), `mma_obj_scale` 기본 `10.0`(권장 10~100), `normalize_loadcases`/`ks_minmax` 완료 |
| **F-08** | OptiStruct 급 제조 공정 제약 필터 (Draw/Extr/AM/Symm/MINDIM/MAXDIM) | Phase 2 | `Done` | `optimization/manufacturing_filters.py`, `api.py`, `kratos_opt_runner.py` | `1/2/3-pln`·`cyclic`(4-fold `0.0`, 일반 order/비정사각 exact gather·scatter adjoint FD `<1e-12`)·`single/split/radial_draw`(언더컷 `0`, VJP FD `<1e-5`)·`extrusion`·`am_overhang`·**`MINDIM` differentiable morphological opening**(FD `<1e-8`, H→S→P→M 체인 연결)·**`MAXDIM` Guest/Lazarov penalty ≤0.02 end-to-end 만족**(비제약 `0.119→0.0134`)·`set_manufacturing` Pydantic 검증 완료 (`164 passed`) | 
| **F-09** | Kratos `10.4.4` 모달·Implicit Dynamic·단독 OptApp 어댑터 | Phase 3 | `Done` | `kratos_adapter/kratos_opt_runner.py`, `verification/full_transient_audit.py` | 모달(`lumped` 오차 `< 1e-13`)·정적 롤러(`fixed_dofs`)·Bossak Implicit Dynamic·실시간 `run_kratos_only_case`(S06~S08 `IoU=100.0%, err=0.00%`)·`run_full_transient_audit` 구현 완료 |
| **F-10** | 다중 동작 통합 TO & 모션 변경 초고속 재최적화 | Phase 3 | `Done` | `optimization/warm_start_bank.py`, `solvers/rom_inn_surrogate.py`, `hidenn_fem_solver.py` | `WarmStartBank`(`D04` `3.32×`), `PODReducedOrderModel` + `INNTDParametricSurrogate`(2D 매듭 오차 `< 1e-12`), `HiDeNNFEMSolver3D`(Tet4/Hex8 + JAX FP64 `dC/dX` `1.2e-9~6.1e-8`), `Craig-Bampton CMS`(`4.15×, 1.28e-4`), 3D 분리 고유치(`5.23e-4`) 완료 |
| **F-11** | 정적 단일 하중 vs 동적 ESL 실증 & 솔리드 블럭 리포트 | Phase 4 | `Done` | `verification/static_vs_dynamic.py`, `visualization/`, `geometry/voxel_sdf.py` | 전역 `pasteljet` 기본 컬러맵 + 3D 실제 물리 축 길이비(`set_box_aspect`), `DesignProblem.from_robot_hub_link` 이중 원통 허브 형상 탑재; `D03`(`32×8×12` 허브) 70 kgf 5종 **10/10 전원 `Conn=OK`**, Kratos `f1` 괴리 **`0.04~0.68%`** |
| **F-12** | 전 계층 검증 벤치마크 스위트 (`QS` · `H01~H17` · `P01~P12` · `S01~S15` · `D01~D07` · `T01~T06` · `RB_TO`) | Phase 2\~T | `Done` | `examples/` | ~~전 23종 예제 / 53 HTML~~ → **전 59종 예제 / `60 HTML` 포털 통합**(무BOM·링크 깨짐 0건); `S10~S15` 고해상도 6종(`13,311~16,731 DoF`, `M09~M14`): `Track A+PC+RB+ITD` **6/6 오차 `0.00%` · IoU `100.0%` · `1.33~4.30×` 고속 · `OK/OK/OK`** |
| **F-13** | 실전 가드레일 (FP64/FP32 정밀도 계약 · MBD 전처리 · 3D 연결성 게이트) | MVP-1 | `Done` | `backends/`, `mbd/signal_conditioning.py`, `verification/connectivity_gate.py` | `FP64` 기본 계약·MBD 저역통과 필터/리샘플링/합력 검증·26-연결 H8 연결성 게이트 및 부유 섬 정리 완료 |
| **F-14** | Beyond-ESL 모달 과도 수반법 (`Modal Transient Adjoint` + Mode-Acceleration 정적 보정) | Phase 5A | `Done` | `dynamics/modal_transient_adjoint.py`, `api.py`, `d05_beyond_esl_modal_adjoint.py` | 3백엔드(`analytic`/`jax`/`warp_cpu`) `< 2.2e-14`, 18기저 RBE+관성 `2.84e-16`, Mode-Accel `5.96e-13`, 중복 고유치 Daleckii-Krein(`6.68e-8`)·FD `< 2.2e-6`, `D05` Kratos 검증(C1 `U_mean +1.51%, U_peak +2.03%, P99 +0.47%, f1 +2.54 Hz, DAF 1.060→1.055`; C2 `U_mean +0.04%, P99 +0.11%, f1 +0.82 Hz`), `12 passed, 1 CUDA skipped` |
| **F-15** | 직접 3D 과도 수반법 (`Direct Transient Adjoint` + Binomial Checkpointing) | Phase 5B | `Done` | `dynamics/direct_transient_adjoint.py` | `revolve_schedule` DP 최적, 체크포인팅(`4/30`) 상대오차 `0.000e+00`, `mem_saved=86.7%`, 6종 전수 FD `<= 4.79e-6`, `Modal(106/108)` 교차검증 `9.5e-9~4.7e-7`, `12 passed` |
| **F-16** | 시공간 분리 `Space-Time PGD / INN-TD` 동적 솔버 | Phase 5C | `Done` | `dynamics/spacetime_pgd_solver.py` | 4D $(x,y,z,t)$ 분리 교대 ALS + `Time-Slab PGD`(3D 행렬 0바이트, `CHiDeNNTDSolver3D`/`MorphedGrid1D` 연계); 단일 슬랩 에너지 오차 `1.29e-4`(변위 `8.71e-3`), 4-슬랩 충격 `1.15e-4`(변위 `1.48e-3`, 경계 점프 `0.0`), `10,001` 스텝 `3.68 MB vs 74.4 MB`(`20.2×` 압축, `1.23s`), `5 passed` |
| **F-17** | Kratos-native 동적 해석·최적화 옵션 (`solver_mode="kratos_only"` · `dynamic_method="kratos_implicit"`) | Phase K | `Planned (구현 보류)` | `kratos_adapter/kratos_dynamic_esl.py`(계획), `kratos_opt_runner.py`, `app/`, `examples_catalog.py` | 계획 확정(`v3.7.0`): K1 Studio `kratos_only` 정적 최적화 노출, K2 Kratos Implicit Dynamic 기반 Outer ESL 동적 옵션, K3 Kratos OptApp 동적 TO R&D. **2026-12-23 사용자 지시로 구현 보류(On Hold), 마스터플랜 계획만 유지**. 상세: `dev_log/plan_kratos_dynamic_option_20261223.md` |
| **F-18** | 1D/2D 매개변수 사전학습(`4D/5D A Priori C-HiDeNN-TD` / `INN-TD`), Stage 0 17대 FE·TO 추론 검증 스위트 (`H01~H17`), **`Track D`·`Track E`·`On-the-Fly Deflated RB-TO`·`+ITD`·6대 안전 라우터·원시 물리량 1:1 대조표** | Phase H0\~H3+ | `Done` | `solvers/predict_and_correct.py`, `solvers/greedy_rb_surrogate.py`, `solvers/chidenn_td_solver.py`, `solvers/parametric_chidenn_td.py`, `solvers/itd_sdf_blending.py`, `api.py`, `examples/stage0_hidenn_inference/` | Dual-Gate(`H01~H17`): 주력 **`Go 14 · Cond 3 · No-Go 0`** / 극한·대조 **`Go 4 · Cond 7 · No-Go 6`** (`18 PNG / 18 MD / 18 JSON / 35 HTML`). `H17` `On-the-Fly Deflated RB-TO`: PCG **`-48.0%`**, matvec **`-44.8%`**, **`1.46×`** vs Sparse LU, `IoU=100%`, Kratos `1.19e-12`. 확장 `Track F~H` `Deferred` 유지. |
| **F-19** | Stage P 대표 기구설계 12종 파라메트릭 DOE · 최적화 실증 스위트 (`P01~P12`, 4대 축: 치수·모핑·하중·재료) | Phase P | `Done` | `examples/stage_p_mechanical_doe_opt/p01~p12_*.py`, `run_stage_p_suite.py`, `common_mech_doe.py`, `tests/test_stage_p_harness.py` | 12종 전원 `75.4s` 실측 완료(Zero-Mocking FP64, **12/12 최종 FEM 제약 `PASS`**, 최적해 편차 `0.00~3.19%`), 정확/최적 Gate **`Go 4 · Cond 7 · No-Go 1`** / 종합 Gate **`Go 1 · Cond 9 · No-Go 2`**, Kratos `10.4.4` 5종(`P01/02/03/09/12`) **`u_L2 = 7.83e-14 ~ 3.75e-11`**, 포털 **`47 HTML`** 및 Studio `use_rb_recycle` / `H17` 바로가기 연동. |
| **F-20** | Stage T 하중·고정부 변화 파라메트릭 TO 추론 및 고속 재최적화 실증 (`T01~T06`) | Phase T | `Done` | `optimization/parametric_to_surrogate.py`, `examples/stage_t_parametric_to_transfer/`, `tests/test_parametric_to_transfer.py` | 6종 4-Way Kratos `10.4.4` 검증 완료: `ZS`(`Go 0 · Cond 0 · No-Go 6`) / `Warm+PC+RB+ITD`(`Go 2 · Cond 3 · No-Go 1`, `T04` `92.2%/1.54%/2.2×`, `T05` `96.0%/0.35%/2.5×`, `T06` `86.3%/5.57%/4.6×`, `T02` `86.5%/3.88%/2.5×`, 무제약 불변성 `100.0%`), ~~`59 HTML`~~ → **`60 HTML`** 포털 통합, `test_parametric_to_transfer.py` `3 passed`. |
| **F-21** | Studio 인터랙티브 하중 방향 · 경계조건 위치 Track vs FEM 비교기 | v3.22.0 | `Done` | `src/wht_hto/studio_track_compare.py`, `app/server.py`, `app/static/` | `cantilever_3d`/`ge_bracket_3d`/`mbb_beam_3d`, 하중각·지지위치·fixed/roller 실시간 3D 프리뷰 + 전 Track 실측 비교(`tests/test_studio_track_compare.py` `5 passed`). |
| **F-22** | Hybrid Matrix-Free 3D GMG (V/W-Cycle · Level 1+ Galerkin · Gather Warp · `PyPARDISO` 최하위) | v3.25.0~v3.28.0 | `Done` | `solvers/gmg_preconditioner.py`, `backends/warp_gmg_kernels.py`, `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` | Level 0 `0 B` Gather Warp(`1.88e-16`), Level 1+ Galerkin $P^T K P$(`< 1e-13`), V/W-Cycle SPD(`< 1e-12`), 최하위 `PyPARDISO mtype=2`, Device-Resident 버퍼 완료. `32×12×12 sharp01` `1,928→Gal-V 252it(4.92s, 1.28×)/Gal-W 239it` (`8 CPU + 1 CUDA`). |
| **F-23** | Intel MKL `PyPARDISO (mtype=2/-2/11)` 통합 직접해 & Smart Auto-Router | v3.26.0~1 | `Done` | `solvers/direct_solver.py`, `solvers/smart_router.py`, `api.py`, `app/` | `mkl_rt` 1회 캐싱(`126.5→0.05 ms`), `PyPardisoError` 안전 폴백, `free_memory(everything=True)`, `32×12×12` warm `17.5× vs SuperLU`, 무설정 `auto` 라우터 + Studio `#preconditioner`/`#itdBcMode` + `[AUTO ROUTER]` 배너 (`4 passed`). |
| **F-24** | Adaptive Solver Advisor (속도·정확도·메모리 벤치마크 기반 추천 순위표) | v3.27.0 | `Done` | `solvers/solver_advisor.py`, `api.py`, `app/`, `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` | 8종 후보(`PyPARDISO`, `Track A+PC+RB BJ/GMG`, `Track B`, `Track A TD`, `warp.fem`, `pyFANTOM`, `Kratos`) 점수화·OOM 가드·`format_table()`·`DesignProblem.recommend_solvers()`·`POST /api/solver/recommend` & Studio `[추천 솔버 순위]` 탭 원클릭 `[적용]`. |

> **상태 요약 (`v3.33.0`)**: ~~`v3.32.0`, `249 passed`~~ → 핵심 기능 **23/24 `Done`**(`F-17` Phase K 구현 보류), **`v3.33.0` Studio v4.6 (`importmap` OrbitControls 경로 불일치로 백엔드 실행 후 오프라인으로 떨어지던 버그 수정 + `CORS`/`/api/health` 자동 감지 + 연결 상태 배지, 단독 정해석/동해석 실행 버튼 `#btnAnalyze` & `studio_analysis.py`, 해석 전용 3D 모델 5종 `A01~A05` + `vs_fem`/`pair_ab` 1:1 `|B-A|` 차이장 비교 + 동적 `U(t)` 응답 차트, 60 HTML 검색·필터 리포트 브라우저 `/api/portal/reports`, 오프라인 HTML5 3D 표면 복셀 프리뷰) + `39`개 테스트 모듈 `255 passed (4 CUDA deselected)`** 완료. 잔여 하드웨어 항목은 NVIDIA CUDA GPU 장비 확보 시 `@pytest.mark.cuda` (4건) 및 CPU↔CUDA `< 1e-5` 패리티 실측입니다.

### 8.2 변경 및 개선 이력 로그 (Change & Improvement Log)

| 버전 | 일자 | 구분 | 변경 / 개선 내용 | 근거 및 정량 효과 | 
| ----- | ----- | ----- | ----- | ----- | 
| `v0.1-proto` | 2026-12-19 | 프로토타입 검증 | Data-Free `C-HiDeNN-TD` (`p=2, s=1, a=2.5`) + 비음수 HALS CP 구현 (`robot_frame_liu_chidenn_td.py`). | 1D 분리 vs 3D FEM 에너지 오차 `2.225e-16`; `48×12×12` `7.4×` 가속, `96×24×24`(184k DoF) 3D 행렬 0바이트 실행. | 
| `v0.2-proto` | 2026-12-19 | 프로토타입 검증 | Fine `48×12×12` 순수 `-TD` + ESL (`0.90 s/case`) 및 독립 Full 3D FEM 응력·모달 검증(`robot_frame_fine_td_fem_stress_verify.py`). | 저랭크(`R=7, M=6`) + 급격한 `beta=6.0`에서 `C01`/`C06` 국부 힌지 과대평가 발견 → 고랭크 기본값 + 독립 FEM 검증 게이트 의무화. | 
| `v0.3-proto` | 2026-12-20 | 시각화 개선 | 3D 응력/형상 대시보드를 점군(scatter)에서 노출면 솔리드 3D 육면체 블럭(`Poly3DCollection` + 방향성 음영)으로 교체. | 하부 플랜지 단절 및 국부 응력 집중 경로 판독성 대폭 개선 → 프레임워크 기본 렌더러 표준 채택. | 
| `v1.0.0-draft` | 2026-12-20 | 마스터플랜 수립 | `WHT-HTO` 통합 개발 계획서(마스터플랜·PRD·TDD·문헌검증·이력관리 대장) 초안 작성. | 코드 구현 착수 기준선(Baseline) 수립. | 
| `v1.1.0-draft` | 2026-12-20 | 아키텍처 개정 | ① **Windows 네이티브 + `uv` + CPU/GPU 전환**(`NVIDIA Warp` + `JAX` 이중 백엔드) 반영.  ② **Kratos Multiphysics `10.4.4`**(모달·Implicit Dynamic·`OptimizationApplication` 단독 실행 및 HiDeNN 하이브리드 보완) 공식 채택.  ③ **Altair OptiStruct 급 목적함수·경계조건·제조 공정 제약조건**(MINDIM/MAXDIM, Draw, Extrusion, AM Overhang, Symmetry) 상세 설계 추가. | 실무 Windows 워크스테이션 배포성 확보, 상용 OptiStruct 급 설계 제약 커버리지 달성, Kratos `10.4.4` 기반 고신뢰 동적 검증·폴백 체계 완성. | 
| `v1.2.0-draft` | 2026-12-20 | 최적화기 고도화 | `NLopt` (`LD_MMA`, `LD_CCSAQ`)를 1차 표준 MMA/GCMMA 엔진으로 채택하고, 대규모 다중 비선형 제약용 `CyIPOPT (IPOPT)` 선택 백엔드 및 GPU 상주 `Native OC/MMA` 계층화 설계 반영. | Windows `uv` 즉시 설치, C++ 네이티브 수렴 안정성(`LD_CCSAQ`) 및 다중 응력·고유치 제약 확장성 확보. | 
| `v1.3.0-draft` | 2026-12-20 | 검증 스위트 및 타당성 감사 | ① `C-HiDeNN-TD-TO` **2단계 기술 검증 벤치마크**(Stage 1 정적 표준 TO `S01~S05` + Stage 2 동적/MBD/ESL `D01~D04`, Kratos 시간·정확도 비교 포함) 추가.  ② **설계 타당성 정밀 감사 및 5대 보완·안전 대책**(비정형 자동 라우팅, 적응형 CP 랭크, ESLM 공진 회피/감쇠, 3단계 연속화, Windows 런타임 격리·안전 파싱) 수립. | 정적→동적 단계별 정량 검증 체계 확립 및 이론적·물리적 취약점의 사전 아키텍처 방어선 구축. | 
| `v1.3.1-draft` | 2026-12-20 | 전략 확정 | Level 3(0-반복 블랙박스 NN) 배제를 공식 확정하고, 물리 반복 루프 자체를 HiDeNN(`C-HiDeNN-TD`/`HiDeNN-FEM`/`INN-TD`)으로 초고속화하는 Physics-Driven Iterative Acceleration(Level 1+2)을 프레임워크 공식 주력 전략으로 명문화. | 물리 정합성과 초고속 설계 탐색의 균형점 명확화. | 
| `v1.4.0-draft` | 2026-12-20 | 심층 이론 결점 리뷰 및 보강 | 4.7절 신설 및 7장 문헌 보강: ① Pedersen(2000) 수정 질량 보간·중복 고유치 KS 민감도, ② Stolpe(2014/2018) ESLM KKT 비최적성 대응(설계 의존 관성력 민감도·F-ESL/직접 동적 Adjoint), ③ Le et al.(2010) qp-완화 지역 P-norm 응력 제약·하이브리드 라우팅, ④ Langelaar(2017)/van de Ven(2020) 정형·비정형 AM 필터, ⑤ PGD QR 재직교화 및 RBE SVD 분리 하중 반영. | 학계에서 입증된 동적/응력/고유치/AM 위상최적화의 핵심 수학적 결점을 구현 전 아키텍처 수준에서 원천 차단. | 
| `v1.5.0` | 2026-12-20 | 최종 기준선 확정 (Baseline) | ① **`MVP-1` 수직 슬라이스**(`S01`→`D03` End-to-End 우선 관통) 로드맵 최상단 배치.  ② **4.8절 실전 구현 가드레일** 추가: `FP64/FP32` 정밀도 계약, MBD 저역통과 필터·리샘플링·합력 정합 검증, 3D 연결성/부유 부재 자동 검사 게이트, Phase 3 제약 기반(Constraint-Driven)/Utopia 멀티모션 정식화. | 초기 스코프 과대 위험 해소 및 실전 Windows GPU·MBD·Kratos 연동 안정성 확보 — **구현 착수 공식 기준선(v1.5.0 Baseline) 확정**. | 
| `v1.6.0` | 2026-12-20 | 스타터 저장소 및 70 kgf 프로파일 구축 | ① 프로젝트명 `WHT-HTO` 확정 및 CPU 우선 테스트/GPU 코드 유지 원칙(`AGENTS.md`) 반영.  ② 전문 코드 리뷰 10건 보강(OC 동적 브래킷, P-norm 오버플로 방지, KS/P-norm 해석적 그래디언트, Newmark 벡터화, CP-HALS Warm-Start, SO(3)/SPCD 검증).  ③ 내부 `mm-N-s-MPa-tonne` 단위 고정 + 밀도 `kg/m³` 및 MuJoCo SI 경계 변환 적용.  ④ 문헌 기반 70 kgf 하체 링크(종아리·허벅지·발목·다리) 보행·주행·착지 MBD 프로파일 5종(`data/profiles/`) 기본 탑재. | 87개 파일, 27개 단위 테스트 및 `S01`·`D03` 검증 예제 100% 통과 — Antigravity 즉시 착수용 스타터 패키징 완료. | 
| `v1.6.1` | 2026-12-20 | 프로파일 연동 검증 명시 | 4.5절·5장·`AGENTS.md` 및 `d03_robot_frame_mbd_proof.py`에 `data/profiles/*.csv` 5종 경로와 프로파일별 개별 결과 산출·Kratos `10.4.4` 교차검증 절차를 공식 반영. | 5종 70 kgf 프로파일 전체가 `D03` 스위트에서 자동 순회·검증되도록 통합 완료. | 
| `v1.7.0` | 2026-12-20 | 경량 3D CAE 웹 앱 및 7종 대표 모델 탑재 | `FastAPI + No-Build Three.js` 웹 앱(`app/server.py`, `app/static/index.html`) 및 7종 대표 위상최적화 모델(`src/wht_hto/examples_catalog.py`: 정하중 `M01~M04` + 70 kgf 동하중 `M05~M07`) 구현, 하중 크기/방향/파형/테이블 직접 편집 및 실시간 3D 복셀 렌더링 연동. | Node.js 빌드 없이 `uv sync --extra app` 한 줄로 실행, 7종 모델 + 사용자 테이블 End-to-End 30개 단위 테스트 통과. | 
| `v1.7.1` | 2026-12-20 | 웹 앱 UI 고도화 (멀티하중 · SPCD · ESL 뷰어) | `app/static/index.html`·`app/server.py`·`examples_catalog.py`에 ① 6-DoF 하중/강제변위(SPCD) 전환, ② 정하중 멀티 로드 케이스 동적 추가·삭제, ③ 70 kgf CSV 프리셋 실행 후 추출된 ESL 등가정하중 테이블(`t_ms`, `Fx~Mz`, 관성력) 및 클릭 시 3D 하중 화살표 하이라이트 기능 추가. | 32개 전체 단위 테스트 통과 (멀티하중 Force+SPCD 및 CSV ESL 추출 검증 완료). | 
| `v1.8.0` | 2026-12-20 | 엔지니어링 검증 워크벤치 고도화 및 코드 리뷰 | ① 3D 실시간 밀도 임계값(`ρ`)·X 단면 절단 슬라이더·설계영역 와이어프레임·전체 로드 화살표 토글 추가.  ② 자동 엔지니어링 감사 배지(RBE 평형·3D 연결성·체적비 수렴·Rayleigh $f_1$ 및 동적 증폭계수 DAF) + 컴플라이언스 수렴 곡선 탭 + JSON/ESL CSV 다운로드 구현.  ③ 코드 리뷰 보안/안정성 보강(CSV 경로 탐색 차단, 비단조 시간 테이블 거부, Three.js GPU 메모리 해제). | 33개 전체 단위 테스트 통과 — 실무 검증 가능한 경량 3D CAE 워크벤치 완성. | 
| `v1.9.0` | 2026-12-20 | 코어 라이브러리 API 및 내장 멀티로드케이스 아키텍처 | `src/wht_hto/loadcases.py`(`ForceLoadCase`, `EnforcedMotionLoadCase`, `DynamicMBDLoadCase`, `LoadCaseSet`)와 `src/wht_hto/api.py`(`DesignProblem`, `OptimizationResult`)를 코어 라이브러리 API로 승격하고, 정하중·강제변위(SPCD)·동적 MBD/ESL 혼합 멀티로드케이스 및 `weighted_sum` / `ks_minmax` 집계를 내장 구현. `examples_catalog.py`와 웹 앱이 동일 코어 API를 호출하도록 단일 진실 공급원(DRY) 리팩토링 완료. | `from wht_hto import DesignProblem, ForceLoadCase, DynamicMBDLoadCase`로 라이브러리 직접 활용 가능, 35개 단위 테스트 100% 통과. | 
| `v2.0.0` | 2026-12-20 | 전 기능 통합 고수준 Python 라이브러리 API 완성 | `DesignProblem`(`from_preset`/`from_box`/`from_config`/`add_void_box`/`add_non_design_box`/`set_manufacturing`/`add_loadcase`/`solve`/`compare_static_vs_dynamic`/`pareto_sweep`) 및 `OptimizationResult`(`summary`/`evaluate_surrogate_gap`/`export_kratos_case`/`export_vtk`/`export_report_json`/`plot_3d`/`to_web_payload`)로 프레임워크 전 기능을 최상위 `wht_hto` 패키지 API로 노출. | 내부 모듈 탐색 없이 단일 `wht_hto` 임포트로 설계·최적화·비교·Pareto·Kratos 내보내기·3D 플롯까지 일괄 실행, 36개 단위 테스트 100% 통과. |
| `v2.1.0` | 2026-12-20 | Kratos `10.4.4` 실연동 및 `D03` 5종 정량 리포트 | ① `kratos_adapter` 실연동 완성(`mdpa_bridge.py` `PointLoadCondition3D1N`·`StructuralMaterials.json`·SIMP/Pedersen 물성 주입, `modal_dynamic.py` `spectra_sym_g_eigs_shift`·`SMA.EIGENVALUE_VECTOR`·Rayleigh 감쇠, `implicit_dynamic.py` Linear Static 및 Bossak/Newmark Implicit Dynamic von Mises/DAF 검증). ② `OptimizationResult.verify_with_kratos()` 및 `run_static_vs_dynamic_kratos_proof()` 최상위 `wht_hto` API 노출. ③ `d03_robot_frame_mbd_proof.py` 70 kgf 5종 프로파일 전체 Kratos 교차검증(JSON/MD/3D 솔리드 응력 PNG) 생성. | `@pytest.mark.kratos` 5건 신설(총 46 passed: CPU 41 + Kratos 5), `lumped` 고유치·정적 변위 오차 `< 1e-10`, `check_gradients()` `1.33e-6`; 5종 프로파일 중 연결 정상 3종(`walking`/`running`/`ankle`)에서 `f1` 괴리율 `0.25~0.30%`, `thigh_running`·`leg_jump_landing`에서 `Conn=WARN` 및 `f1` 괴리 `55.6~64.6%` 실증 포착(2단계 우선순위 2·3 개선 근거 확보). |
| `v2.2.0` | 2026-12-20 | Outer ESL 재추출 루프 및 설계 의존 관성력 민감도 통합 | ① `inertia_loads.py`: 설계 의존 D'Alembert 관성력 정확 민감도 `compute_dalembert_sensitivity_u_dot_df()`(COM 이동 어드조인트 항 포함) 및 벡터화 모달 관성력 투영 `project_dalembert_modal_forces()` 구현. ② `esl_extractor.py`: 고정 95 Hz 스텁 제거, Pedersen(2000) 질량 기반 실 고유모드(`compute_structural_eigenmodes`) + 모드가속 잔차보정(`extract_design_dependent_esl`) 구현. ③ `esl_to_pipeline.py`·`api.py`·`__init__.py`: `OuterESLCycleRecord`, `DesignProblem.solve()` Outer ESL 루프(감쇠·수렴 검사·`+2u^T df_inert/drho_e`) 및 `check_gradients(include_inertia_sensitivity=...)` 통합. ④ `test_outer_esl_and_inertia_sens.py` 4건 추가. | 총 **50 passed** (CPU 45 + Kratos 5, 7.57s), `ruff` 신규/수정 6개 파일 0건; 모달 투영 상대오차 `2.175e-16`; `check_gradients()` 정적 `1.331e-06`, 동적 관성력 ON **`2.382e-06`** vs OFF `1.886e+00`(누락 시 약 79만 배 오차 실증); `D03` `shank_running_70kg.csv`(`kratos_steps=30`) `dP99: -1.0% → +0.9%`, `du=+6.4%`, `df1=+9.6%` 개선. |
| `v2.3.0` | 2026-12-20 | `NLopt (LD_CCSAQ/LD_MMA)` 다중 제약 백엔드 직결 | ① `mesh_model.py`: H8 중심 고체 응력 연산자 `S0_centroid` 추가. ② `responses.py`: `compute_element_von_mises_3d()`, Pedersen(2000) 고정 스케일 KS smooth-min 고유진동수 제약 `evaluate_eigenfreq_constraint()`, qp-완화 지역 P-norm 응력+관성 어드조인트 제약 `evaluate_pnorm_stress_constraint()` 구현. ③ `nlopt_optimizer.py`: `MAXEVAL_REACHED`/반올림 한계 시 `best_feasible_x` 반환 보강. ④ `api.py`·`__init__.py`·`static_vs_dynamic.py`·`d03_robot_frame_mbd_proof.py`: `optimizer="nlopt_ccsaq"|"nlopt_mma"`, `min_freq_hz`, `max_stress_mpa`, 체적 가능 초기점 `x0` 이분탐색, `hub_a_mask`/`hub_b_mask` 연결성 게이트 전달, `check_gradients(check_constraints=True)` 통합. ⑤ `test_nlopt_multiconstraint.py` 4건(Kratos 1건 포함) 추가. | 총 **54 passed** (CPU 48 + Kratos 6, 9.02s), `ruff` 5개 파일 0건; 4종 동시 FD 검증 통과(컴플라이언스 **`3.72e-7`**, 체적 **`1.59e-9`**, Pedersen `f1` **`2.32e-6`**, P-norm 응력 **`4.23e-7`**); `D03` 5종(`nlopt_ccsaq`, `n_iter=16`, `kratos_steps=40`): **Dynamic ESL 5종 전원 `Conn=OK` 및 Kratos `f1` 괴리율 `0.28~0.33%`** 달성(Static Peak 단일 스테이지는 5종 모두 `Conn=WARN` 및 `f1` 괴리 `37.7~40.5%`로 단절되어 `dP99` 역전은 단절 스텁 아티팩트임 확인). |
| `v2.4.0` | 2026-12-20 | Matrix-Free PGD/ALS 3D 변위 솔버 및 적응형 CP 랭크 통합 | ① `nonneg_cp_hals.py`: 잔차 기반 웜 증설 적응형 비음수 HALS CP `adaptive_nonneg_cp_hals_3d()` 구현. ② `chidenn_td_solver.py`: `PGDSolution3D`, SVD 하중 분리기 `decompose_load_vector_3d()`, 벡터화 1D 블록 조립, `solve_pgd_separated_3d()`(Galerkin 가중 모드 잔차 `Xs_w` + 증분 `3M×3M` Gram 투영) 및 `CHiDeNNTDSolver3D.solve_pgd_displacement()` 구현. ③ `node_morphing_td.py`: `morphed_operator_to_separated()`(`D=G^T`), `build_morphed_operator_from_field()`, `solve_morphed_pgd_displacement()` 직결. ④ `api.py`·`solvers/__init__.py`·`__init__.py`: `solver_mode="c_hidenn_td"` 실제 PGD 풀이 통합(메타데이터 `cp_rel_err`, `effective_cp_rank`, `pgd_modes`) 및 최상위 API export. ⑤ `s01_3d_cantilever_scaling.py` 확장 및 `test_pgd_matrix_free_solver.py` 5건 추가. | 총 **59 passed** (CPU 53 + Kratos 6, 13.16s), `ruff` 6개 파일 0건; `S01` 이중선형 에너지 상대오차 **`4.060e-16`**, 비균일 SIMP `12×4×4` PGD vs 3D FEM **`c_err=1.425e-04`, `u_err=2.811e-03`**, **`48×12×12`(24,843 DoF, 3D K 0바이트) `2.64 s`** (`CP_err=4.542e-03`); 4종 동시 FD `< 2.6e-6` 유지. |
| `v2.5.0` | 2026-12-20 | 정적 NLopt 공정 연속화·2단계 전 9종 벤치마크 스위트·다중 동작 Warm-Start 완성 | ① `api.py`: 정적 NLopt 2단계 연속화(`beta 1.0→8.0` 동적과 대칭화), `warm_start_rho` 하향 이동 가능성 이분탐색, `comp_history[-1]` 정합 보강. ② `esl_extractor.py`: `select_esl_peak_timesteps` 무하중 채널(`<=1e-12`) 제외. ③ `transient_newmark.py`: 복소 모달 FRF 해석기 `compute_modal_frf()` 추가 및 최상위 export. ④ `warm_start_bank.py`: 10차원 모션 특징 벡터 `extract_motion_feature_vector()`·`WarmStartBank.from_solved_cases()`·`predict_seed_for_timeseries()` 구현. ⑤ Stage 1(`S02~S05`) 및 Stage 2(`D01`, `D02`, `D04`) 실물리 벤치마크 7종 전면 구현·실행 및 `D03` 5종 재실행. ⑥ `test_benchmarks_and_warmstart.py` 5건(Kratos 1건 포함) 신설. | 총 **64 passed** (CPU 57 + Kratos 7, 17.98s), `ruff` 11개 파일 0건, 4종 동시 FD `< 1.2e-6` (`compliance=1.13e-6`, `vol=1.27e-9`, `f1=8.30e-7`, `stress=3.46e-7`); **`D03` 5종 전원 `Conn=OK` (10/10)**, Kratos `f1` 괴리 **`0.28~0.32%`**, `thigh_running` `vmP99 -12.29%`·`u -8.48%`·`f1 +4.10%`; `S03` L-Bracket `PN -15.74%`·`SPCD eq_err=9.36e-14`·Kratos `u_err=1.71e-12/2.57e-12`; `S05` 공정 위반 `0` 달성; `D01` `f1 +65.05%`·`C_dyn@f1_base=0.074`·Kratos `lumped 4.10e-14`; `D04` OOD Warm-Start `2.48×` 가속(`0.141s` vs `0.350s`, Kratos `f1_gap=0.45%`); `S02`/`S04`/`D02` 순수 끝단 전단 `Conn=False` 및 `D04` `warm_pgd_6` CPU 시간(`10.62s`, `CP_err=2e-4`) 투명 기록. |
| `v2.5.1` | 2026-12-20 | 전 9종 벤치마크 3D 솔리드 위상 & 정량 대시보드 PNG 스위트 구축 | ① `visualization/benchmark_dashboard.py` 신설(`BenchmarkDashboardBuilder`, `TopologyPanelSpec`, `configure_matplotlib_korean` — `Malgun Gothic` 한글 폴백·전역 9pt·`set_box_aspect` 실비율·노출면 솔리드 육면체 `render_voxel_blocks_3d`·단일 컬러바·요약 테이블·2D 진단 차트) 및 최상위 `wht_hto` export. ② Stage 1(`S01~S05`) 및 Stage 2(`D01~D04` + `D03` 개별 5종 및 통합 5종) 전 9종 벤치마크 대시보드 PNG 총 **14종 대시보드(보조 PNG 포함 21개)** 자동 생성 연동. ③ `tests/test_visualization_dashboards.py` 2건 추가. ④ 시각 검수 기반 보정(로그 눈금 `FuncFormatter`로 `\u2212` 박스 글리프 제거, `D01` `$|f^T u(\omega)|$`, `render_multi_topology_dashboard` `subplots_adjust` 컬러바 여백·`D04` `ylim` 확보). | 총 **66 passed** (CPU 59 + Kratos 7, 19.90s), `ruff` 0건; `S01`~`S05`, `D01`~`D04` 대시보드 PNG 21개 생성(`66.5~324.4 KB`) 및 `s01`·`s03`·`s05`·`d01`·`d02`·`d03`·`d04`·`thigh_running` 시각 검수 완료(단절/위첨자/라벨 겹침 없음). |
| `v2.6.0` | 2026-12-20 | 핵심 연결성 결함 3건 수정 및 전 9종 벤치마크 축당 ≥6복셀 고해상도화 | ① `api.py`: `_default_filter_radius_mm()`(기하평균 `(dx·dy·dz)^(1/3)` × `filter_radius_factor`, `min(nx,ny,nz)>=3` 시 `max(1.4*min_h, 0.38*min(L))` 상한으로 이방성 과필터링 차단; `min_n<3` 소형 FD 테스트 격자는 비제한 유지), `audit_checks[1]` 26-연결 기준 갱신(`len==5` 유지). ② `native_oc_mma.py`·`api.py`: Wang et al.(SMO 2011 Eq. 11) 투영 후 물리 체적 보존 OC `oc_update_projected_step()` 추가 및 OC 루프 종료 시 최종 `rho_phys` 재투영·재평가 동기화. ③ `connectivity_gate.py`·`static_vs_dynamic.py`: H8 절점 공유 26-연결 기반 부유 섬 정리(유효 45° 대각 트러스 오삭제 방지, 6-conn/26-conn 지표 동시 보고). ④ 전 9종 벤치마크 축당 최소 6복셀 상향(`S01/S04/S05/D01~D04: 18×6×6`, `S02: 20×6×8`, `S03: 14×6×14`) 및 `benchmark_dashboard.py` 3-패널 컬러바/하단 범례 여백 조정. ⑤ `S03` 응력 제약 `stress_iter=60, σ_lim=0.90·PN_base` 및 `S05` `n_iter=48`, 전체 도메인 AM 오버행 계측 보정. ⑥ `tests/test_benchmarks_and_warmstart.py` 회귀 테스트 3건 추가. | 총 **69 passed** (CPU 62 + Kratos 7, 26.66s), scoped `ruff (E4,E7,E9,F)` 0건, 4종 동시 FD `< 4.5e-6`; **`S01`**(`18×6×6` PGD TO `vf=0.400, Mnd=15.61%, C=79.5, Conn=OK`), **`S02`**(`20×6×8` `oc=50.08/mma=52.50/ccsaq=92.53, vf=0.400, Mnd=7.71~10.26%, Conn=OK, Kratos u_err=1.65e-12~3.28e-12`), **`S03`**(`14×6×14` `PN 1.80→1.63 MPa (+9.27%), SPCD eq_err=1.90e-13, Kratos u_err=3.56e-11, Conn=OK`), **`S04`**(`18×6×6` `RBE_err=2.2e-11, 2/2 Conn=OK`), **`S05`**(`18×6×6` `sym=0, undercuts=0, extr=0, am_overh=0`, `4/5 Conn=OK`), **`D01`**(`f1 258.9→280.3 Hz (+8.26%), C_dyn=0.023, Kratos err=2.26e-11, Conn=OK`), **`D02`**(`dP99=+38.97%, du=+45.62%, df1=+37.87%, 2/2 Conn=OK`), **`D03`**(`10/10 Conn=OK, f1 Gap=0.08~0.46%`), **`D04`**(`4/4 Conn=OK, Warm NLopt 3.32×, f1 Gap=0.07%`). |
| `v2.6.1` | 2026-12-20 | `S01` 전 케이스(`12×6×6`·`48×12×12`·`18×6×6` TO) PGD vs Full 3D FEM 1:1 시각 비교 대시보드 개편 | ① `benchmark_dashboard.py`: `render_paired_comparison_dashboard()`(상단 PGD vs 하단 Full 3D FEM 3×2 페어 + 단일 컬러바 + 오차 막대 + 요약 표) 추가 및 `test_render_paired_comparison_dashboard` 신설. ② `s01_3d_cantilever_scaling.py`: `[1]`·`[2]`를 `12×4×4` → `12×6×6`(`1,911 DoF`, 표기 오류 `"750"`/`24,339` 수정)로 상향, `[3]` `48×12×12`(`24,843 DoF`, 임의 중공 보 명시) Full 3D FEM 병행 풀이, `[4]` `18×6×6` PGD TO vs FEM TO(`n_iter=24`) 1:1 비교 및 `IoU`/`MAE`/동일 FEM 기준 `C_fem`·`s01_cantilever_summary.json` 산출. | 총 **70 passed** (CPU 63 + Kratos 7, 27.53s), scoped `ruff` 0건; **`[1]`** `12×6×6` 에너지 오차 **`1.905e-16`**, **`[2]`** `12×6×6` 비균일 `c_err=3.711e-4`·`u_err=2.630e-3`(`0 B` vs `1.45 MB`), **`[3]`** `48×12×12` **`PGD 4.15 s` < `FEM 5.33 s`** (`0 B` vs `21.5 MB`, `c_err=2.013e-4`, `u_err=8.348e-3`, `CP_err=4.542e-3`), **`[4]`** `18×6×6` TO **`IoU=75.0%, MAE=0.1122`**(`PGD_TO C_fem=121.23` vs `FEM_TO C_fem=83.99`, 둘 다 `vf=0.400, Conn=OK`; `adaptive_tol=0.05`·`n_modes=12` 차이 투명 기록). |
| `v2.7.0` | 2026-12-20 | 전 10종 예제 친절한 오프라인 HTML 해설 포털(PNG 링크) & 누락 3D 패널(`Quickstart`, `S03` SPCD) 구축 | ① `visualization/benchmark_report_html.py` 신설(`BenchmarkHtmlReportBuilder`, `BenchmarkReportSpec`, `FigureCard`, `QaItem`, UTF-8 무BOM·HTML 이스케이프·상대경로 PNG 존재 검증) 및 최상위 `wht_hto` export. ② `quickstart_high_level_api.py`: `12×6×6` 상향, 영구 `outputs/quickstart/quickstart_dashboard.png`·`quickstart_summary.json` 추가. ③ `s03_lbracket_stress_spcd.py`: `SPCD (-0.5 mm)` 3D 패널 추가(3-패널 정규화 응력 `σ/σ_max` 공통 컬러바, 물리 `max=139.5 MPa`). ④ `benchmark_dashboard.py`: 3-패널 컬러바/좌하단 여백 보정(`left=0.06, right=0.84, bottom=0.13`). ⑤ `examples/benchmark_guides.py`: 실 JSON 연동 전 10종 개별 해설 HTML(`QS`, `S01~S05`, `D01~D04`) + 마스터 목차 포털 `outputs/index.html`(총 **11 HTML**) 생성 및 전 10개 스크립트 자동 갱신 연동. ⑥ `test_render_benchmark_html_report_and_index` 추가. | 총 **71 passed** (CPU 64 + Kratos 7, 25.42s), scoped `ruff (E4,E7,E9,F)` 0건; **11개 HTML 전체 UTF-8(무BOM) · 이미지 27개 · 링크 95개 전수 유효 확인**; `Quickstart`·`S02`·`S03` 3D PNG 시각 검수 완료. |
| `v2.8.0` | 2026-12-20 | 고해상도 교과서 대표 정적 벤치마크 3종(`S06`~`S08`) & 성분별 롤러 BC(`fixed_dofs`) 추가 | ① `api.py`·`implicit_dynamic.py`: `DesignProblem(..., fixed_dofs=...)` 및 `run_kratos_static_verification(..., fixed_dofs=...)` 성분별 Dirichlet/롤러 경계조건 지원 추가(롤러 BC 시 Full 3D FEM 자동 라우팅). ② `s06_3d_true_mbb_roller.py` (`30×6×10`, `1,800` el, `7,161` DoF, 진짜 Half-MBB 대칭/롤러 BC, `OC` vs `NLopt MMA`). ③ `s07_3d_arch_bridge.py` (`30×6×10`, `1,800` el, 상판 균일 `Fz=-2000 N`, `Pinned-Pinned` 아치교 vs `Pinned-Roller` 단순지지교). ④ `s08_3d_torsion_and_michell.py` (`20×8×8` 순수 비틀림 중공 튜브 `Mx=100 N·m, vf=0.46` + `24×6×12` Michell 대칭 외팔보 `vf=0.30`). ⑤ `benchmark_guides.py`: `S06~S08` 해설 HTML 및 `outputs/index.html` 포털 통합(**13 예제, 총 14 HTML**). ⑥ `test_benchmarks_and_warmstart.py`: 롤러 BC FD 민감도·Kratos 정합 테스트 2건 신설. | 총 **73 passed** (CPU 65 + Kratos 8), scoped `ruff (E4,E7,E9,F)` 0건, **14개 HTML(이미지 33·링크 119) 전원 유효**; **`S06`** `OC C=63.15/MMA 65.51, Mnd=6.75~8.52%, Kratos u_err=3.76~4.75e-12, 2/2 OK`, **`S07`** `Arch C=6.60/Roller 18.06, Mnd=5.15~6.90%, Kratos u_err=1.55e-13~1.41e-12, 2/2 OK`, **`S08`** `Torsion C=23.42, Mnd=10.35%, Kratos u_err=1.65e-13`·`Michell C=30.80, Mnd=9.54%, Kratos u_err=6.76e-13, 2/2 OK`. |
| `v2.8.1` | 2026-12-20 | 롤러 BC 회귀 테스트 안정화 & 마스터플랜 전면 동기화 | ① `tests/test_benchmarks_and_warmstart.py`: `test_design_problem_component_wise_roller_bc_and_fd_gradients` 격자를 `8×2×4` → `10×3×5`(`10 mm` 정육면체, `min_n=3`으로 필터 반경 상한 적용), `beta_max=6.0, n_iter=18` 및 `res.actual_vol_frac` 검증으로 안정화. ② `docs/MASTER_PLAN_PRD_TDD.md`: 문서 헤더(`v2.8.1`), §4.5 Stage 1 표(`S01` 갱신 + `S06~S08` 및 HTML 포털 안내 추가), §5 저장소 구조(`benchmark_dashboard.py`·`benchmark_report_html.py`·`quickstart`·`benchmark_guides`·`S06~S08`), §8.1 기능 상태 보드(`F-01`/`F-02`/`F-03`/`F-05`/`F-08`/`F-09`/`F-10`/`F-13` 현행화) 일괄 동기화. | `uv run ruff check --select E4,E7,E9,F tests/test_benchmarks_and_warmstart.py`: **All checks passed!**; `uv run pytest`: **73 passed in 31.22s** (CPU **65** + Kratos **8**). |
| `v2.9.0` | 2026-12-20 | `C-HiDeNN-TD` 롤러/핀 분리 BC 통합 및 `S01`·`S06`~`S08` **HiDeNN vs Kratos `10.4.4`** 1:1 비교 대시보드 구축 | ① `chidenn_td_solver.py`: `SeparatedPenaltyBC`, `build_separated_bcs_from_fixed_dofs()`(평면 1D 강제 경계 + 최소 Rank-1 분리 페널티, `penalty_scale=1e3`), 성분별 `solve_pgd_separated_3d()` 확장. ② `api.py`: `DesignProblem.solve()`에 `pgd_n_modes`/`pgd_n_als`/`pgd_tol` 추가 및 롤러/임의 `fixed_dofs`에서도 `solver_mode="c_hidenn_td"` (`0 B 3D K`) 실행 허용. ③ `benchmark_dashboard.py`: `render_paired_comparison_dashboard()` 2×2 레이아웃 확장. ④ `S01` Kratos `10.4.4` 정합 추가 및 `S06`~`S08` 전 케이스를 **C-HiDeNN-TD(`0 B`) vs Full 3D FEM / Kratos `10.4.4`** 1:1 비교 대시보드로 개편(`S07` `penalty_scale=1e3, M=18` 재실행). ⑤ `benchmark_guides.py`: 비교 표·고대비 대각 PGD 주의사항 갱신(14개 HTML 무결성 확인). ⑥ 회귀 테스트 3건 신설(`test_pgd_matrix_free_solver.py` +2, `test_visualization_dashboards.py` +1). | **`76 passed in 33.70s`** (CPU **68** + Kratos **8**), scoped `ruff` **0건**, **14 HTML(33 imgs, 119 hrefs, broken=0)**; **`S08 Torsion`** `IoU=96.7%, C_Kr=23.52 vs 23.45, u_err=6.43e-2`, **`S06 OC`** `IoU=84.9%, C_Kr=64.34 vs 63.64, u_err=6.84e-2`, **`S07 Arch PP`** `IoU=80.5%, C_Kr=6.97 vs 6.61, u_err=4.43e-1`, **`S01 TO`** `IoU=75.0%, C_Kr=121.2 vs 84.0`, **`S08 Michell`** `IoU=72.0%, C_Kr=46.38 vs 31.01`, **`S06 MMA`** `IoU=67.6%, C_Kr=77.67 vs 71.29`, **`S07 Roller PR`** `IoU=51.7%, C_Kr=43.85 vs 18.09`(이전 `1e5/M=16` `93.79` 대비 대폭 개선; 고대비 대각 트러스 저모드 PGD 과소추정 괴리를 Kratos `10.4.4` 게이트가 정확히 포착함을 실증). |
| `v3.0.0` | 2026-12-21 | 솔버 네이밍 통일·3축 C-HiDeNN·`kratos_only`·과도감사·`F-02/F-04/F-08` 병렬 완성 및 `S06~S08` 6종 솔버 검증 | ① `api.py`·`chidenn_td_solver.py`: 표준 솔버명(`auto`, `fem_3d`, `hidenn_td`, `hidenn_pcg` + 구 별칭 `c_hidenn_td`/`hybrid_pgd_pcg` 매핑, `metadata["effective_solver"]`), 순수 1D PGD-ALS `inn_enhanced` ON/OFF(`3M×3M` Galerkin + 적응형 모드 상한 + Top-4 Back-Fitting), 3축 `use_chidenn` 합성곱 패치 민감도, BLAS `np.matmul` 기반 `matvec` **5.5× 가속**(`129.5→23.4 ms`, `rel_diff=1.71e-16`), Rayleigh `u_init` 웜스타트. ② `kratos_opt_runner.py`·`full_transient_audit.py`: 실시간 Kratos `10.4.4` 단독 최적화(`run_kratos_only_case`, `compute_topology_iou`) 및 초기 vs 최적 과도 감사(`run_full_transient_audit`). ③ 병렬 완성: **`F-04`** Inertia Relief(`inertia_loads.py`), **`F-08`** 확장 제조 제약(`3-pln-xyz`/`cyclic`/`split_draw`/`radial_draw`/미분가능 `MAXDIM`), **`F-02`** 비정형 Tet4/Hex8 `.mdpa`/`.vtk`/Gmsh v2.2 `.msh` 로더 및 SDF/표면 복셀화(`unstructured_mesh.py`, `voxel_sdf.py`), 최상위 `__init__.py`·`api.py` 통합. ④ `benchmark_dashboard.py`: `per_column_colorbar=True` 열별 독립 MPa 컬러바(`S07`, `S08`) 및 `S06~S08` 6종 솔버 비교·14개 HTML 해설 갱신. | 3축 C-HiDeNN 에너지 항등식 **`2.88e-16 / 3.49e-16 < 1e-12`**; **`S06` (`30×6×10`)** 6/6 통과(`pcg C0 8.6s err=0.00% IoU=100.0%`, `kratos 28.4s err=0.00% IoU=100.0%`, `td ON 2.33%/90.7%` vs `OFF 3.01%/88.5%`, `pcg C1 0.07%/91.6%`); **`S07 PP/PR` (`30×6×10`)** `pcg C0 err=0.00% IoU=100.0%`, `kratos err=0.00% IoU=100.0%`, `PP td ON 1.30%/87.6%` vs `OFF 23.83%/73.9%`, `PR td ON 91.61%/56.6%` vs `OFF 340.31%/51.3%`, `pcg C1 PP 149.45%/88.2%`·`PR 57.52%/84.4%`; **`S08 Torsion/Michell`** `Tor` 6/6 통과(`pcg C0 2.6s 0.00%/100.0%`, `pcg C1 0.02%/98.6%`, `td ON 0.41%/97.7%`), `Mic` `pcg C0 7.3s 0.00%/100.0%`, `pcg C1 0.12%/85.3%`, `td ON 7.81%/79.7%` vs `OFF 17.83%/76.3%`; **`F-04/F-08/F-02`** `5+11+10=26` 신규 테스트 통과(전체 **`108 passed`**); **14 HTML(`imgs=33, hrefs=119, broken=0, bom=0`)**. |
| `v3.0.1` | 2026-12-21 | 마스터플랜 및 전 문서 전면 동기화 & `108`건 단일 회귀 확인 | ① `MASTER_PLAN_PRD_TDD.md`: 헤더(`v3.0.1`), §2.2 `FR-07` 표준 솔버명(`hidenn_td`/`hidenn_pcg` + 별칭/`kratos_only`), §4.5 Stage 1(`S06~S08` 6종 솔버 실측·분리 컬러바), §5 저장소 구조(18개 테스트 모듈·신규 코어 모듈), §8.1 핵심 `13/13 Done` 및 후속 선택 확장 명시. ② `README.md`: 테스트 수(`108 passed: CPU 99 + Kratos 9`)·`v3.0.0` 확장 API 스니펫·문서 버전 동기화. ③ `AGENTS.md`: 기준 문서 버전(`v3.0.1`)·솔버 표준명 규칙·회귀 기준선(`108`) 반영. ④ `dev_log/handoff_20261221.md` 신설(기존 `handoff_20261220.md` 보존) 및 `conversation_log_20261220.md` Turn 26 기록. | 단일 실행 `uv run pytest`: **`108 passed in 60.03s`** (CPU **99** + Kratos **9**), GitHub `origin/main` (`5f039e0` + 문서 동기화 커밋) 푸시 완료. |
| `v3.1.0` | 2026-12-21 | Beyond-ESL 차세대 동적 위상최적화 로드맵(`Phase 5A~5C`) 반영 | ① §1.2·§2.2(`FR-14`)·§4.1(`Layer 2` 확장)·§4.2(`5.` 신설): ESL의 이론적 한계($\partial\ddot{\mathbf{u}}/\partial\rho$·감쇠·공진 이동 민감도 누락)를 돌파하는 3대 대안 기법 비교표 및 2-Stage 실무 전략(**1단계 Outer ESL 고속 탐색 → 2단계 Warp/JAX AD 기반 `Modal Transient Adjoint` + Mode-Acceleration 정적 보정 모드**) 반영. ② §4.5(`D05` 신설)·§5(계획 파일 표기)·§6(`Phase 5A/5B/5C` 로드맵)·§7(동적 수반법·체크포인팅·PGD 문헌 추가)·§8.1(`F-14~F-16` `Planned`) 동기화. ③ `AGENTS.md`·`README.md` 마스터플랜 버전 참조(`v3.1.0`) 동기화. ④ 다운로드 수정본(`hidenn_dynto_masterplan_prd_tdd.md`) 대조 정합 및 `docs/master_plan_infographic.png` 아키텍처 인포그래픽 임베딩·Layer 3 표준 솔버명 정합. | 코드 수정 없는 마스터플랜 설계 업데이트(기존 `Phase 0~4` `13/13 Done` 및 `108 passed` 회귀 기준선 무변경 보존). |
| `v3.1.1` | 2026-12-21 | Beyond-ESL 상세 이론·코드 개발 계획서 신설 및 마스터플랜 반영 | ① [`docs/BEYOND_ESL_THEORY_AND_DEV_PLAN.md`](BEYOND_ESL_THEORY_AND_DEV_PLAN.md) (`v1.0.0`) 신규 작성: Stolpe(2014/2018) KKT 비일치 증명, 3대 기법 복잡도 비교, Phase 5A(`Modal Transient Adjoint`) 완전 수학 정식화(Pedersen 2000 + 15기저 Mode-Acceleration + `analytic`/`jax`/`warp` 3종 시간 역전파 + 절단 고유공간 라그랑주 수반 + COM 이동 관성 민감도 합산), Phase 5B(`Revolve` 체크포인팅), Phase 5C(`Time-Slab PGD`), 공개 API 데이터클래스·마일스톤(`M5A-1~M5C-1`)·정량 Exit Gate 및 리스크 방어 체크리스트 명세. ② `MASTER_PLAN_PRD_TDD.md` §4.2·§5·§6·§8.1 상호 참조 반영 및 `AGENTS.md`·`README.md` 버전 동기화(`v3.1.1`). | 코드 수정 없는 문서·설계 명세 수립(기존 `13/13 Done` 및 `108 passed` 회귀 기준선 무변경 보존). |
| `v3.2.0` | 2026-12-21 | Beyond-ESL Phase 5A(`Modal`) & 5B(`Direct`) 구현·검수·`D05` Kratos 검증·`15 HTML` 포털 완성 | ① 병렬 서브에이전트 구현 + 전수 인스펙션: `modal_transient_adjoint.py`(3종 FP64 백엔드 `analytic`/`jax.lax.scan`/`warp wp.Tape()`, 18기저 RBE+D'Alembert Mode-Acceleration, COM 이동 관성 민감도, 투영 PCG/GMRES 절단 고유공간 수반 + 중복 고유치 Daleckii-Krein 쌍별 극한 수반항), `direct_transient_adjoint.py`(Griewank-Walther `revolve_schedule` 최적 이항 체크포인팅, 단일 `splu(K_eff)` 공용, 일관 이산 역방향 수반). ② `api.py`·`dynamics/__init__.py`·`__init__.py` 통합(`dynamic_method="esl"\|"modal_adjoint"\|"direct_adjoint"`, `two_stage_esl_warmstart`, Stage 1 비율 `0.55` 및 Stage 2 `beta_stage=8.0` 유지, `optimizer="oc"` 자동 `nlopt_ccsaq` 승격, `check_gradients` 확장). ③ `d05_beyond_esl_modal_adjoint.py` 공정 Ablation(공통 S1 ESL-20 → `+18회 nlopt_mma, beta=8.0`) 및 Kratos `10.4.4` Bossak 검증·대시보드 PNG 육안 검수·`benchmark_guides.py` `D05` 추가(총 **15 HTML**, `imgs=35, hrefs=127, broken=0, bom=0`). ④ `F-14`·`F-15` `Done` 전환(**15/16 Done**). | 3백엔드 패리티 `< 2.2e-14`(`warp_cpu` `2.4 ms`), 18기저 오차 `2.84e-16`, Mode-Accel `5.96e-13`, 중복 고유치 FD `6.68e-8`, Revolve 오차 `0.0`/`mem_saved=86.7%`, `Modal(106/108)` vs `Direct` `9.5e-9~4.7e-7`; `D05` 4/4 `Conn=OK`(C1 `U_mean +1.51%, U_peak +2.03%, f1 +2.54 Hz, Kr P99 +0.47%, DAF 1.060→1.055`, C2 `U_mean +0.04%, f1 +0.82 Hz, Kr P99 +0.11%, DAF 1.0292→1.0290`); **`132 passed, 1 CUDA skipped`**, 신규 7파일 `ruff` 0건. |
| `v3.3.0` | 2026-12-21 | Beyond-ESL Phase 5C(`F-16` `Space-Time PGD`) & CAD STL 수밀 내보내기 · Kratos 1-Step 자동 Polish 폐루프 완성 (**16/16 Done**) | ① `dynamics/spacetime_pgd_solver.py` 신설: `SeparatedMassOperator3D`(비음수 `rho_max` 정규화 CP-HALS로 `tonne/mm^3` `~1e-9` 스케일 불변성 확보), `SpaceTimePGDConfig`, `SpaceTimeSlabResult`, `SpaceTimePGDSolution`, 4D $(x,y,z,t)$ 분리 교대 ALS(SPD `K + sigma_m M` + 1-DOF 시간 모드 보정 + 결합 Newmark-$\beta$) 및 `Time-Slab PGD`(무손실 초기조건 전달), `CHiDeNNTDSolver3D`/`MorphedGrid1D` 연계. ② `visualization/vtk_stl_exporter.py`·`api.py`: `extract_voxel_surface_mesh()`(6방향 외향 와인딩 + Taubin 1995 체적보존 평활화), `export_structured_stl()`(IEEE Binary/UTF-8 ASCII), `OptimizationResult.export_stl()`. ③ `kratos_adapter/kratos_opt_runner.py`·`api.py`: `run_kratos_only_case(..., init_rho_3d, beta_init)` 확장, `run_kratos_polish_step()`, `DesignProblem.polish_with_kratos()`(`SurrogateGapReport.requires_kratos_polish` 자동 분기, `len(audit_checks)==5` 유지). ④ `dynamics/__init__.py`·`__init__.py` export 및 `tests/test_spacetime_pgd.py`(5건)·`tests/test_stl_and_kratos_polish.py`(2건) 신설. | **`139 passed, 1 CUDA skipped in 74.58s`** (22개 테스트 모듈, 신규 6파일+`api.py` 핵심 린트+신규 테스트 `ruff` **0건**); `Space-Time PGD` 6×2×2 단일 슬랩 `M=1` `20.75%`→`M=10` **`0.0129%`**(변위 `0.871%`, `0.567s`), 4-슬랩 급충격 **`0.0115%`**(변위 `0.148%`, 경계 점프 `0.0`, `0.645s`), `10,001` 스텝 `12×4×4` **`3.68 MB vs 74.4 MB` (`20.2×` 압축, `1.230s`)**; STL `smooth=0` 부호체적 오차 **`0.000e+00`**, Taubin `smooth=2` **`0.375%`**; Kratos 1-step Polish 스킵/실행 폐루프 검증 통과. |
| `v3.4.0` | 2026-12-22 | Track A(`S07/S08` 정확도 보강) · Track B(선택 스캐폴드 5종 실구현) · Track C(`docs/ADR/ADR-001~003` + 전 저장소 Ruff `73→0`) 완료 | ① **Track A**: `chidenn_td_solver.py` `block_diag_stiffness()`(`3×3` Nodal Block-Jacobi PCG), `inn_enhanced=True` 결정론적 직교 시드 + 2-pass Top-6 Back-Fitting, `api.py` `chidenn_p1_finish: bool = False`(`p=2→1` 마무리) 및 `pcg` 예산 상향(`300/500, tol=1e-5`). ② **Track B (5/5 `Done`)**: `hidenn_fem_solver.py`(비정형 Tet4/Hex8 + JAX FP64 `dC/dX` r-adaptivity), `ipopt_optimizer.py`(`cyipopt` + SciPy `SLSQP` 폴백), `modal_cms.py`(진성 Craig-Bampton CMS `build_craig_bampton_cms`), `modal_1d_td.py`(3D 분리형 PGD-LOBPCG 고유치 `solve_3d_separated_td_eigenmodes`), `rom_inn_surrogate.py`(`PODReducedOrderModel` + `INNTDParametricSurrogate`), 공개 API export. ③ **Track C**: `docs/ADR/ADR-001~003.md` 신설, 전 저장소 Ruff `73 → 0` (`All checks passed!`, `B023`·`BLE001`·`I001`·`UP035/037`·`RUF100/046/059`·`SIM102`·`PERF102`·`PLC0206`·`F401`). ④ `tests/test_phase3_extensions.py` 6건 신설. | **`145 passed, 1 skipped in 117.83s`** (23개 테스트 모듈), 전 저장소 `ruff check src tests examples`: **`All checks passed!`**; Hex8 `dC/dX` FD **`1.24e-9~6.14e-8`**, CMS **`4.15× / 1.28e-4`**, 3D 분리 `f1` **`547.33 vs 547.05 Hz (5.23e-4, 0.510s)`**; 18×3×6 브릿지 `PP`: `pcg_c1` `2192%→86.0%`(`IoU 75.4%→83.9%`), `td_inn_on` **`err=10.26%, IoU=94.9%`**; `PR`: `td_inn_on` **`err=17.62%, IoU=78.7%`**, `pcg_c1` `965%→863%`(얇은 롤러 지점은 `pcg C=OFF` `0.00%/100.0%` 권장). |
| `v3.5.0` | 2026-12-22 | 전역 `pasteljet` · 3D 실제 축 길이비 · 이중 원통 허브 로봇 링크 · 신규 `S09`/`D06`/`D07` 및 옵션 2 전 예제 고해상도 업그레이드(`18 HTML`) | ① **시각화·형상 표준**: `solid_voxel_plot.py`·`benchmark_dashboard.py`에 7스톱 커스텀 `pasteljet` 기본 등록 및 `ax.set_box_aspect((Lx, Ly, Lz))` 전역 강제; `voxel_sdf.py`·`api.py`에 `RobotHubLinkGeometry` 및 `DesignProblem.from_robot_hub_link()`(양단 Y축 원통 액추에이터 허브·관통 보어·비설계 베어링 슬리브) 추가. ② **신규 실증 3종**: `S09`(`40×8×12` 허브 `14,391 DoF`, `hidenn_pcg IoU=100.0%`, `Kratos Polish C 355.7→303.6`, 수밀 STL `3,600 tris / ΔV 0.56%`, Track B `dC/dX 2.27e-10`), `D06`(`16×6×6`+`20×6×6` Phase 5C ST-PGD `6.13e-04`, 4-Slab 충격 `jump=4.17e-15`, `10,001` 스텝 `64.2×` 압축, CB CMS `14.79×`, 1D-TD `f1 err=0.126%`), `D07`(`36×8×12` 허브 70 kgf 점프 착지 3-Way, `DAF=1.0005`, ESL `u=0.1979 mm / f1=436.5 Hz`, `3/3 Conn=OK`, Beyond-ESL `min_freq_hz` 가드레일 필요성 재실증). ③ **Option 2 고해상도 상향 + `D03~D05` 이중 원통 허브 전환**: `QS`(`18×8×8`), `S01`(`16×8×8`/`48×12×12`/`24×8×8` TO), `S02`(`28×8×10`), `S03`(`20×8×20`), `S04`/`S05`/`D01`/`D02`(`24×8×8`), `D03`/`D04`/`D05`(`32×8×12, 384×80×120 mm, r_sleeve=42.0 mm`, `S06` `pasteljet` 갱신; `S07/S08` 검증된 `v3.0.0` PNG 유지). ④ **포털 & 회귀 테스트**: `benchmark_guides.py` 전 17종 동적 JSON 연동(총 **18 HTML**), `test_visualization_dashboards.py` 3건 추가(`pasteljet`·`from_robot_hub_link`·18 HTML 자산/BOM 검증). | **`148 passed, 1 skipped in 97.24s`**, `ruff check src tests examples`: **`All checks passed!`**, **`BOM_FILES: 0`**, 18 HTML 링크/이미지 깨짐 0건; **`S02`**(`28×8×10`) `oc=45.80/ccsaq=45.16/mma=44.96, Mnd=7.64~8.24%, 3/3 OK`, **`S03`**(`20×8×20`) `SPCD eq=2.61e-13, Kratos u_err=1.45~1.99e-12`(48회 예산 `PN 1.57→2.24 MPa`), **`S05`**(`24×8×8`) `5/5 26-conn OK`·공정 위반 `0`, **`D01`**(`24×8×8`) `f1 320.9→394.3 Hz (+22.85%)`, **`D02`**(`24×8×8`) `f1 Gap 0.09%`, **`D03`**(`32×8×12` 허브 5종) **`10/10 OK, Gap 0.04~0.68%`**, **`D04`**(`32×8×12` 허브) **`4/4 OK, Warm NLopt 2.88×, Warm PCG 1.71×`**, **`D05`**(`32×8×12` 허브 `nlopt_ccsaq`) **`4/4 OK`**, C1 `f1 444.3→454.1 Hz / P99 +0.60%`, C2 `U_mean +0.28% / P99 +0.59% / u +0.29%`. |
| `v3.6.0` | 2026-12-22 | `WHT-HTO Studio v4.0` 전면 개편 + Neon TO 알고리즘 감사 P0/P1 전수 수정 + `M08` 허브 프리셋 · 정규화 노출 | ① **Neon TO 알고리즘 P0/P1 수정**: `manufacturing_filters.py` Langelaar `(P, Q)` (`Q=P-log2(9)`) 무오버슈트 `am_overhang` 및 smooth-min `single/split/radial_draw`·`symmetry`·`extrusion` 역전파 VJP 구현, `api.py`·`kratos_opt_runner.py` 공통 `H^T o S^T o P^T` 역순 pullback 및 $C^\infty$ 아핀 바닥(데드 그래디언트 제거), `regularization.py` `heaviside_project_with_eta_deriv` 음함수 미분, `responses.py` `conservative=True` 보수 KS·SPCD 자유도 분리·Le et al. 적응형 응력 보정, `nlopt_optimizer.py` `feas_tol` 편향 제거·`initial_step`·단계적 `beta_hi` 연속화·Bounded LRU 캐시, `native_oc_mma.py` `oc_update_step(..., void_mask=...)`, `esl_extractor.py` `fixed_dofs`·양방향 부호 피크 `U_dyn` 내림차순 선정. ② **`api.py`·`config.py`·`loadcases.py`·`examples_catalog.py`**: `M08` 이중 원통 허브 프리셋, `assemble_K` CSC 토폴로지 캐시, `fast_iter`, `normalize_loadcases`, `mma_obj_scale`, `axis_scales` 6축 스케일, `Outer×Inner` ESL 루프(`inner_esl_iters`), `MAXDIM` NLopt 제약, `on_step`·`cancel_event`, `symmetry` 확장(`1-pln-x`/`2-pln-xy`/`2-pln-xz`/`3-pln-xyz`). ③ **`Studio v4.0` 비동기 서버 & 분리형 프론트엔드**: `app/server.py`(`/api/jobs`, SSE `/events`, `/cancel`, `/frame/{k}`, `/export/{stl,vtk,kratos}`, `/verify/kratos`, `load_mbd_csv` 기반 `/api/profile/upload`, 피크 보존 min-max 6축 다운샘플링, `active_flat_idx + uint8 Base64` 프레임 압축), `app/static/`(`index.html`, `style.css`, `js/{api,charts,viewer3d,main}.js`: HyperMesh 기본 마우스·코너 Triad·Light/Dark·정하중 기본·`n_iter=20` 상한 해제·OptiStruct 3-그룹 제약 체크박스·프레임 슬라이더 재생·6축 상대 크기 그래프, 행 편집 테이블 제거). ④ `tests/test_studio_v4_and_to_fixes.py` 6건 신설 및 `test_app_and_7models.py` 갱신. | **`161 passed, 1 deselected in 137.21s`**, `ruff check src tests examples app`: **`All checks passed!`**, **`BOM_FILES: 0 []`**, JS ES 모듈 4종 `node --check` 통과, 라이브 `http://127.0.0.1:8000` 9개 엔드포인트 HTTP `200` 스모크 통과; P0-1 전 공정 VJP FD `< 1e-5`, 보수 KS·`d/d(eta)` FD·`OC void_mask`·`fixed_dofs` ESL·`axis_scales`·`Outer×Inner`·`MAXDIM`·`cancel_event`·피크 보존·`uint8` 압축 검증 완료. |
| `v3.7.0` | 2026-12-23 | Kratos-native 동적 옵션 Phase K 계획 수립(문서) | ① §2.2 `FR-15` 신설: `solver_mode="kratos_only"`(Kratos 단독 정적 SIMP TO) + `dynamic_method="kratos_implicit"`(Kratos Eigenvalue + Implicit Dynamic Bossak/Newmark-$\beta$ → ESL 추출 → 멀티 ESL Kratos-only Outer ESL) 옵션 요구사항·Exit Gate 정의. ② §4.4 항목 4 추가(Kratos-native 옵션 아키텍처·초기 지원 범위·모킹 금지·ETA/취소 가드레일). ③ §5 `kratos_adapter/kratos_dynamic_esl.py`(계획), §6 `Phase K1/K2/K3` 로드맵, §8.1 `F-17 Planned` 반영. ④ [`dev_log/plan_kratos_dynamic_option_20261223.md`](../dev_log/plan_kratos_dynamic_option_20261223.md) 상세 계획서 신설. | 코드 수정 없는 설계·계획 업데이트(기존 `161 passed, 1 skipped` 회귀 기준선 및 구현 코드 무변경 보존). |
| `v3.7.1` | 2026-12-23 | 기본 예제 복셀 2배 상향 · `mma_obj_scale` 기본값 10.0 | ① `examples_catalog.py` `MODEL_CATALOG` M01~M08 기본 복셀 수 `x,y,z` 각 2배 상향(`M01 28×8×10`, `M02 32×8×10`, `M03 20×6×20`, `M04 28×10×10`, `M05 28×8×8`, `M06 28×8×10`, `M07 24×10×10`, `M08 48×12×24` = 13,824). ② 인터랙티브 복셀 한도 `12,000 → 20,000` (`examples_catalog.py`, `app/static/js/main.js`), UI 기본 메시 입력 `28×8×8` (`index.html`, `main.js`). ③ `mma_obj_scale` 기본값 `1.0 → 10.0` (`api.py`, `examples_catalog.py`, `app/server.py`, `index.html`, `main.js`) 및 UI 권장 표기 `권장 10~100 · 기본 10.0`. | `test_app_and_7models.py` 12 passed, `test_nlopt_multiconstraint.py` 5 passed, `test_studio_v4_and_to_fixes.py` + `test_library_api.py` + `test_benchmarks_and_warmstart.py` 20 passed, `ruff` 0 errors, JS syntax OK, BOM 0. |
| `v3.7.7` | 2026-12-23 | ESL 절점하중 주입 Kratos 프로세스 통합 | ① `kratos_adapter/apply_esl_nodal_load_process.py` 신설: `esl_load_lc_*.json`을 읽어 ModelPart 노드 `SMA.POINT_LOAD`에 주입(`scale_factor`, `load_tolerance`, 고정 DOF 0 처리, `reset_existing_loads`), `PointLoadCondition2D1N/3D1N` 자동 생성 옵션(전용 SubModelPart, 노드 멤버십 보장, 중복 생성 방지). ② `tests/test_esl_nodal_load_process.py` 6건 신설(실제 Kratos `Model`/`ModelPart`, 모킹 없음, `kratos` 마커). ③ 기존 `esl_extractor.py`·`kratos_opt_runner.py`와 중복되는 ESLM 외부 루프 골격은 미이식 (기존 경로 존재). | `tests/test_esl_nodal_load_process.py` **6 passed**, `ruff check` 0 errors on 신규 파일. 전체 `pytest -m "not kratos and not cuda"` 결과는 별도 기록. |
| `v3.7.8` | 2026-12-23 | ESLM 외부 루프 독립 모듈 (`optimization/eslm_outer_loop.py`) | ① 모달 Newmark 천이·피크 선정·ESL 조립·정적 케이스 생성을 독립 모듈로 이식. ② 공유 `Properties` 문제 수정: `assign_eslm_element_properties`가 요소별 Properties를 만들어 `ModifyInitialProperties()`에서 할당(`mdpa_bridge` 방식). ③ `run_modal_analysis`가 `model`을 함께 반환해 ModelPart 수명 보장. ④ 수정 SIMP 보간을 `simp_modified_moduli`로 분리(cutoff 연속, 단조 검증). ⑤ **미검증 표기**: `build_multi_loadcase_opt_config`·`run_inner_static_topopt`(OptimizationApplication 키/반환 밀도 역변환)는 10.4.4 스키마 대조 전. | `tests/test_eslm_outer_loop.py` **4 passed**: 비감쇠 SDOF 계단하중 해석해 대비 peak `2F/K` (rel `1e-3`) 및 반주기 위상, 감쇠 응답 감소, SIMP 연속/단조, 실제 Kratos 2요소 모델의 요소별 Properties 독립성. `ruff` clean. |
| `v3.7.6` | 2026-12-23 | 딥 코드리뷰(Standards/Spec 2축) 지적사항 수정 | ① `check_gradients`가 실제 최적화 체인 **H→S→P→MINDIM→Heaviside** 전체를 검증하도록 확장 (`symmetry/process_constraint/process_axis/draw_reverse/split_index/cyclic_*` 인자 추가, pullback `M^T∘P^T∘S^T∘H^T`), cyclic 3-fold FD 포함 테스트 추가. ② `kratos_opt_runner` 필터 체인 parity: `process_axis/draw_reverse/split_index/cyclic_order/cyclic_axis` 인자화 + solve 기본 축 규칙 미러링, `maxdim_mm` penalty 항(기본 `None`, compliance 스케일 적응 가중) 추가 + 결과 `maxdim_penalty/maxdim_constraint_val` 보고 (frequency/stress 응답제약은 NLopt 전용 유지). 후속: `optimizer="oc"|"nlopt_mma"|"nlopt_ccsaq"` 추가 — Kratos live solve 목적함수/민감도를 NLopt에 연결해 volume+MAXDIM 부등식 제약 직접 처리 (기본 `oc` 불변). ③ warm-start/initial_density 의미 정리: warm-start 적용 시 infeasible `initial_density` 검증 skip, `initial_density_effective`=warm 체적비, server `initial_density le=1.0`로 api와 일치, warm-start job 가드(status done/cancelled 명시 + model/mesh dims 조기 검사 + lock 내 참조 복사). ④ `mesh.elements_touching_nodes` 범위 밖 ID silent clip → `ValueError`. ⑤ MINDIM opening dense→sparse CSR box (O(n·window)), `exp` 입력 clip으로 overflow 방지. ⑥ MAXDIM radius 명시적 `round()` (문서 일치). ⑦ sync `POST /api/run`에 단일 job 가드 적용. ⑧ 프론트: fallback preview load points 요청 dims 사용, edges cap 3500→20000, selection overlay를 clip 전 전체 voxel 맵으로 유지. ⑨ `ADR-003` 체인 순서를 코드와 일치하게 정정. ⑩ (후속) `load_arrows`에 moment 벡터 포함 (정하중/ESL/SPCD, `_compile_solver_cases`에 `arrow_moment` 전파) — 동적 결과에서도 토크 링 표시 가능. (리뷰 오탐 정정: polish는 `replace(result,...)`라 `non_design_mask` 보존됨을 직접 확인.) | 전체 `pytest -m "not cuda"`: **166 passed, 1 deselected, 1 failed(flaky)** — 실패는 본 변경과 무관한 `test_direct_transient_adjoint_fd_with_inertia_com_shift` (`ks_peak_energy` relerr `1.24e-05` vs tol `1e-5`, 단독 재실행 통과), `ruff` 0 errors, JS syntax OK, BOM 0. 후속 검증: arrows moment + runner MAXDIM 신규 테스트 2 passed. OptApp 내부 최적화기 직접 사용 조사(2026-12-23): `OptimizationAnalysis`+`NLOPT_algorithms(mma)` 경로는 Kratos 10.4.4에서 ① `StandardizedNLOPTConstraint`가 제거한 `response_name`을 다시 읽는 업스트림 버그, ② `DoubleCombinedTensorAdaptor.Evaluate`/`GetItemShape` 등 master 전용 API 부재, ③ 작은 gradient 스케일에서 MMA `xtol` 조기종료(물리장 무변화) — 3종 모두 실측 확인하여 구현을 제거하고 NLopt-MMA가 Kratos FEA를 구동하는 경로를 정식 MMA 경로로 확정 (OptApp 내부는 upstream 수정 후 재검토). 추가 확인: `CreateOptimizer` 경로(`optimizer.py`)는 10.4.4 휠에서 `controls.shape.explicit_vertex_morphing` 등 누락 모듈 import 실패로 로드 자체가 불가 (휠 불완전) — 안내 템플릿의 `simp_control/simp_settings` 키도 설치본 스키마(`material.simp_control` + `list_of_materials`/projection/filter 설정)와 불일치. |
| `v3.7.5` | 2026-12-23 | Studio 요소 선택 하중 영역 편집 · 영역 구분 색상 (`fieldMode=regions`) | ① 하중 부여 영역을 요소 클릭(선택/취소)으로 조정: `viewer3d.js` InstancedMesh raycast pick + 선택 오버레이, `main.js` 선택 집합 → unique corner nodes → RBE2 spider/origin 실시간 갱신, 실행 시 `load_element_indices` 전송 → `examples_catalog.run_interactive_to_job`가 범위/void 검증 후 `prob.load_nodes=unique(conn[selected])`, `arrow_origin=centroid`. 기본값은 기존 프리셋 끝단면(`null`). ② 영역 구분 필드: payload 요소마다 `elem_idx/i/j/k/region/is_load/is_bc` 추가(`mesh.elements_touching_nodes` 헬퍼, `preview_model_geometry`/`to_web_payload`), 우선순위 Load>BC>비설계>설계. `fieldMode=regions`에서 Load=빨강/BC=청록/비설계=주황/설계=파랑으로 표시 + 컬러바 4색 구간·범례(`#regionLegend`), 프레임 디코딩 시 `active_flat_idx`+`regionByElem`으로 동일 분류 유지. ③ `OptimizationResult.non_design_mask` 필드 추가. | `test_studio_v4_and_to_fixes.py` + preview 계약 + `test_library_api.py` 14 passed, JS syntax OK, `ruff` 0 errors, BOM 0; 라이브 preview M01 실측: voxels 2240, `load_points=99`, region load 80 / bc 80 요소. |
| `v3.7.4` | 2026-12-23 | Studio `+1 반복 진행`·초기화 버튼·초기 밀도 입력 | ① 실행 버튼 아래 `run-subbar`에 `+1 반복 진행` (`btnContinue`)·`↺ 초기화` (`btnReset`) 추가 (`index.html`, `style.css`, `main.js`). +1은 현재 완료 job의 `rho_3d`를 서버 `warm_start_job_id`로 전달해 `n_iter=1`(정하중) / `outer=1·inner=1`(동하중)만 추가 실행; 결과 없으면 비활성. 초기화는 결과·프레임·내보내기 상태를 비우고 현재 모델 preview로 복원. ② `initial_density`(초기 밀도 ρ₀, 0~1) 추가: `DesignProblem.solve`, `examples_catalog.run_interactive_to_job`, `RunJobRequest`, UI `rhoInit`(기본=목표 체적비 vf 자동 동기, 수정 시 수동). 기본 권장값은 알고리즘 표준인 목표 체적비(vf)와 동일한 균일 초기 밀도이며 non-design fraction을 반영해 `des_init_val=(ρ₀-φ_nd)/(1-φ_nd)`로 변환, feasibility 검증·metadata `initial_density`/`initial_density_effective`/`warm_start_applied` 기록. NLopt +1(warm start, total_iters=1)는 이전 수렴 sharpness 유지 위해 `beta_stage=beta_max` 사용. | `test_studio_v4_and_to_fixes.py` 8 passed (SSE warm-start +1 job, initial_density metadata/validation, HTML 계약 포함), JS syntax OK, `ruff` 0 errors, BOM 0. |
| `v3.7.3` | 2026-12-23 | Studio UI 하중 벡터·RBE2 spider·엣지 기본·초기 모델 M01 | ① 정하중 로드케이스 입력(Fx~Mz, weight, BC type, `staticLoadScale`) 및 동하중 `loadScale`/6축 `axis_scales` 수정 시 `refreshLoadVectorDisplay()`로 하중/모멘트 벡터·토크 링 실시간 갱신, 벡터 길이·링 반경을 기준 하중 대비 magnitude-proportional로 표시 (`viewer3d.js:renderLoadArrows(..., opts)`). ② RBE2 spider 표시: preview/result payload에 `rbe_origin`·`load_points` 추가(`examples_catalog.py`, `api.py`, `app/server.py`) 및 `viewer3d.renderRbeSpider()` (independent ref node → 종속 절점 LineSegments + Points). ③ 요소 엣지 체크박스 기본 ON (`index.html chkEdges checked`, `viewer3d.renderVoxels showEdges=true`). ④ 초기 시작 대표 모델 `M05 → M01` (`main.js state.activeModelId`/init, `RunJobRequest.model_id`). | `test_studio_v4_and_to_fixes.py` + `test_app_and_7models.py` preview/default 계약 9 passed, JS syntax OK, `ruff` 0 errors, BOM 0; M01 하중은 `load_nodes = mesh.axis_B_nodes`(+x 끝단 면 전체) RBE2 분배(6-DoF 모멘트 전달 위해 면 절점 필요). |
| `v3.7.2` | 2026-12-23 | 제조 제약 리뷰 지적사항 수정 (cyclic adjoint · MINDIM · MAXDIM · 검증/테스트) | ① `manufacturing_filters.py`: cyclic 대칭을 nearest-neighbor gather + exact scatter-add adjoint로 교체(비4배/비정사각 `S^T` FD 일치, 기존 `rotate` 전치 오류 `3.09 / 0.073` 해결), 4-fold 정사각은 `rot90` 고속 경로 유지. ② MINDIM: dead code였던 평균 필터를 **미분가능 morphological opening(erode→dilate soft log-sum-exp + exact box transpose VJP)** 으로 구현·`api.py`/`kratos_opt_runner.py` 필터 체인(H→S→P→M)에 연결, Helmholtz 반경 배율 제거, metadata `mindim_voxels`/`mindim_filter_radius_voxels` 기록, `check_gradients` 체인 반영. ③ MAXDIM: `_MAXDIM_PENALTY_TOL=0.02` 상수화·radius/constraint 규칙 주석 명시, `maxdim_penalty_tol` metadata, end-to-end 만족 테스트(제약 ρ penalty `<=0.02` 및 비제약 대비 감소) 추가, `maxdim_mm/min_freq_hz/max_stress_mpa` 입력 검증. ④ `DesignProblem.set_manufacturing()`을 `ManufacturingConfig` Pydantic 스키마로 검증(허용 Literal 외 조용한 무시 차단, `mindim_voxels` 타입/범위 검증). ⑤ 신규 테스트: cyclic order/rect FD, MINDIM geometry/FD, split·radial·2/3-plane·MINDIM end-to-end (`test_extended_manufacturing.py`, `test_studio_v4_and_to_fixes.py`). | `test_extended_manufacturing.py` 13 passed, `test_manufacturing_filters.py` 4 passed, `test_studio_v4_and_to_fixes.py` 7 passed, 전체 `pytest -m "not cuda"`: **164 passed, 1 deselected in 363.76s**, `ruff` 0 errors, `BOM_FILES: 0`; 참고: `mma_obj_scale=10.0` 기본값이 CCSAQ modal_adjoint 경로에서 체적 수렴을 악화시켜 해당 회귀 테스트는 `mma_obj_scale=1.0`을 명시 고정함. |
| `v3.7.9` | 2026-12-25 | `normalize_loadcases` · `mma_obj_scale` 실측 검증 및 UI/독스트링 가이드 정정 | ① `mma_obj_scale` (`1.0` vs `10.0` vs `100.0`) 실측 벤치마크(`8×3×3` / `20×5×8`, `nlopt_mma`·`nlopt_ccsaq`, 25 evals): 이미 $C/C_0 \sim O(1)$로 정규화된 상태에서 `10~100`이 일관된 이득이 없음을 확인(`8×3×3` MMA `376.09/390.35/417.73`, CCSAQ `433.02/485.77/521.64`; `20×5×8` MMA `46.02/49.81/54.62`, CCSAQ `56.04/37.17/60.82`). ② `app/static/index.html`·`src/wht_hto/api.py`: 오해 소지가 있던 `"10~100 권장"` 문구를 **`기본 1.0 (C/C₀로 이미 정규화됨)`**으로 정정하고, `normalize_loadcases` 안내에 **정·동하중 모두 멀티 로드케이스(`len >= 2`, 하중 크기 10배 이상 차이·힘+SPCD 혼합)일 때 권장**됨을 명시. ③ `dev_log/conversation_log_20261225.md`에 누적 지식 기록. | `mma_obj_scale=1.0` 기본값 유지 근거 실측 확보(코드 수치 로직 무변경, 문구·독스트링·문서 동기화 완료). |
| `v3.8.0` | 2026-12-25 | Stage 0 HiDeNN · C-HiDeNN-TD · INN-TD 유한요소(FE) 추론 능력 10대 벤치마크(`H01~H10`) 및 1D 매개변수 사전학습 계획 수립 | ① Neon(`HiDeNN Inference Plan Architect`)으로 현행 솔버 코드(`chidenn_1d_basis`, `nonneg_cp_hals`, `chidenn_td_solver`, `rom_inn_surrogate`, `node_morphing_td`, `hidenn_fem_solver`, `modal_1d_td`, `spacetime_pgd_solver`) 기반 Gap Analysis 수행: `eval_chidenn_1d_weights` 부재, `rom_inn_surrogate` Data-Driven/전역 Lagrange 한계·잔차 게이트 부재, 4D A Priori Parametric C-HiDeNN-TD 부재 등 식별. ② `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md` 신설: Data-Free 6종(`H01~H06`) + 1D 매개변수 사전학습→온라인 추론 4종(`H07~H10`: Track A vs Track B, ID/OOD, $N_{\text{be}}$), Go/Conditional-Go/No-Go 정량 Exit Gate, 의사결정 트리, `Phase H0~H3` 로드맵 명세. ③ 마스터플랜 §2.2(`FR-16`), §4.5(`Stage 0`), §5(구조), §6(`Phase H0~H3`), §8.1(`F-18 Planned`) 반영. | 코드 수정 없는 정밀 설계·계획 업데이트(문서·누적 로그 반영 완료). |
| `v3.8.1` | 2026-12-25 | Stage 0 원 논문 순수 축 vs 확장 `Track C~G` 구분 및 향후 고려 대상(Deferred) 4대 기준 평가 기록 | ① 원 논문(`HiDeNN`/`C-HiDeNN-TD`/`INN-TD`) 정합성 점검 결과에 따라 1차 `Stage 0` 구현을 순수 축(`Track A`: 국부 1D C-HiDeNN `INN-TD`, `Track B`: 4D A Priori `Parametric C-HiDeNN-TD`)으로 한정. ② 외부·독자 결합 5종(`Track C` Predict-and-Correct `+hidenn_pcg`, `Track D` Residual-Driven Greedy RB, `Track E` Hermite/Sobolev, `Track F` Multi-Fidelity, `Track G` Craig-Bampton CMS)을 **가치·타당성·논리성·가능성** 4대 기준으로 평가해 `Deferred` 향후 고려 대상으로 마스터플랜 §4.5·§8.1 및 계획서 §3.3에 기록. ③ 원 논문 자체 핵심이나 미포함된 **1D 파라미터 매듭 $r$-adaptivity** 및 **Tucker 코어 텐서**도 참고 항목으로 명시. | 코드 수정 없는 문서 정리(추후 순수 축 실측 후 우선순위별 구현 결정). |
| `v3.8.2` | 2026-12-25 | Stage 0 최종 직교 체계 확정: **`Track FEM` / `Track A` / `Track A+ITD` / `Track B` / `Track B+ITD` / `Track C` / `Track C+ITD`** & 향후 `Track D~H` 재정렬 | ① `HIDENN-AI` 상용 플랫폼 방향 및 *Zhang et al. (2026)* `ITD`(SDF 블렌딩 강제 BC) 조사 결과를 반영해, `ITD` 사용 여부를 트랙명에 직접 붙이는 표기(**`Track A` / `Track A+ITD`**(`hidenn_td`·`hidenn_pcg` 대상; `hidenn_fem`은 이미 Body-fitted라 불필요), **`Track B` / `Track B+ITD`**(고정 배경 격자 POD+OOD 경계 강제), **`Track C` / `Track C+ITD`**(Data-Free 4D 파라메트릭 ITD))로 통일 확정. ② 기존 확장 5종 번호를 `Track D~H`(`Deferred`)로 재정렬. | 코드 수정 없는 아키텍처·네이밍 최종 확정(`plan_hidenn_fem_inference_10benchmarks_20261225.md`, `MASTER_PLAN_PRD_TDD.md`, 누적 로그 동기화). |
| `v3.8.3` | 2026-12-25 | Stage 0 트랙 이름·기능 통합 기준표 신설 및 전 문서 구 명칭 잔재 일괄 정합화 | ① 1차 7개 트랙(`Track FEM`, `Track A`, `Track A+ITD`, `Track B`, `Track B+ITD`, `Track C`, `Track C+ITD`)의 이름·사전학습 방식·핵심 기능·`+ITD` 역할·적용 벤치마크 통합 기준표를 마스터플랜 §4.5, 계획서 §3.0, 누적 로그 Turn 44에 단일 기준으로 정리. ② `FR-16`·§4.5 `H01~H10` 표·§5 `itd_sdf_blending.py`·§6 `Phase H0~H2`·§7 *Zhang et al. (2026)* ITD 문헌·§8.1 `F-18` 및 계획서 §2/§4/§5에 남아 있던 구 명칭(`Track A`=`INN-TD`, `Track B`=`4D A Priori`, `Track A vs Track B`)을 일괄 교정. | 코드 수정 없는 문서 정합화(구 명칭 잔재 0건, UTF-8 무BOM 검증 완료). |
| `v3.9.0` | 2026-12-25 | Stage 0 (`Phase H0~H3`, `F-18`) 10대 FE 추론·1D 매개변수 사전학습 구현·실측 완료 및 `28 HTML` 포털 확장 | ① 코어 엔진 구현: `chidenn_1d_basis.py`(`eval_chidenn_1d_weights`), `rom_inn_surrogate.py`(1D C-HiDeNN 보간+잔차 게이트+$N_{\text{be}}$), `parametric_chidenn_td.py`(`Track C` Data-Free 4D 아핀 ALS + `3M×3M` 갤러킨 재투영, `solve_parametric_frf_4d`), `itd_sdf_blending.py`(`+ITD` SDF 블렌딩 강제 BC·서브-셀), `hidenn_fem_solver.py`(JAX FP64 `r`-adaptivity `+dC/dX`), `common_fe_bench.py`. ② 벤치마크 스위트 `H01~H10` + `run_stage0_suite.py` 전수 실행(**Zero-Mocking**, 실제 솔버·Kratos 10.4.4·실측 타이밍): **`11 PNG / 11 MD / 11 JSON`** 생성. ③ `benchmark_guides.py` 확장(**`18 → 28 HTML`**), `tests/test_parametric_chidenn_td.py`(7+1 CUDA)·`tests/test_stage0_fe_benchmarks.py`(3) 신설. ④ `F-18` `Done` 전환 및 확장 `Track D~H` `Deferred` 유지. | **`190 passed, 2 CUDA deselected in 241.44s`** (28개 테스트 모듈), **`ruff check src tests examples app`: All checks passed!**, **`BOM_FILES: 0`**. 스코어카드: **`Go=4` (`H01,H02,H03,H10`) · `Conditional-Go=3` (`H04,H08,H09`) · `No-Go=3` (`H05,H06,H07`)** — 핵심 실증: `H01` 56k DoF `47.94 MB vs 0 B`, `H02 pcg_c0 cos=1.000000`, `H03 Track A+ITD` BC 누설 `0.0e+00`, `H07 Track C ν` 갤러킨 재투영 `22.78%→0.466%`(OOD `2.36%`, `49.2×`), `H08 Track C s_x` OOD `1.38%`, `H09 Track C 4D FRF` `0.84%`(vs Lagrange `342.75%`), `H10 pcg` `100.0% / 0.000% / 0.91s`·`Warm+PCG` `94.1% / 0.75% / 0.66s` vs `Zero-Shot` `21.44%`(단독 인증 금지). |
| `v3.9.1` | 2026-12-25 | Stage 0 시험 의도 카탈로그(`stage0_intent_catalog.py`) + **`H11~H14` 고전 FEM & 2D 5D A Priori 확장** (`14종 / 32 HTML`) | ① `stage0_intent_catalog.py` 신설로 `H01~H14` 상세 시험 의도·검증 조건·통과 기준·Q&A를 모든 MD/HTML에 단일 진실 공급원으로 반영(`benchmark_guides.py` 실측 비교표 파싱 연동). ② 신규 코어: `run_kratos_unstructured_static_verification()`(비정형 Tet4/Hex8 `.mdpa` Kratos `10.4.4` 정적 교차검증) 및 `AffineTerm5D`/`ParametricSolution5D`/`solve_parametric_chidenn_td_5d()`(스냅샷 0회 6항 아핀 2D `(s_x×ν)` 분해 `<1e-12`). ③ `H11~H14` 신설·실측: `H11`(Cook's Membrane + MacNeal-Harder 90° Twisted Beam), `H12`(Lamé 3D 원통 해석해), `H13`(박판 `L/t=20` 전단 잠김 & `ν→0.495` 체적 잠김), `H14`(2D `s_x×ν` `Track B 25스냅샷` vs `Track C 5D 0스냅샷`). ④ `test_parametric_chidenn_td.py`(+2), `test_stage0_fe_benchmarks.py`(15종), `test_visualization_dashboards.py`(32 HTML) 확장. | **`191 passed + 1 flaky FD 단독 통과(5.30s), 2 CUDA deselected`**, **`ruff check src tests examples app`: All checks passed!**, **`CHECKED: 149 BOM_FILES: 0`**, **`15 PNG / 15 MD / 15 JSON / 32 HTML`**. **`H11`** Cook BF `23.578`(`0.984×`, Kratos `1.46e-12`)·`+ITD 0.41% (Go)` / Twisted BF `48×4×2` In `0.786×`·Out `0.830×`(Kratos `9.21e-12`)·`+ITD 47.94% (No-Go)`. **`H12`** Lamé BF `16×24×2` `u_r 0.051% / σ_r 0.23% / σ_θ 0.06% / σ_vM 0.11% / O(h^1.99)`(Kratos `6.47e-14~1.44e-13`), `+ITD 4.86% (Cond-Go)`. **`H13`** 박판 `L/t=20` `32×4×4` P1 `83.2%`(기울기 `1.05`) vs `p=2` **`98.1%`**(`1.33`), `ν=0.495` P1 `62.1%` vs `p=2` **`88.6%`**. **`H14`** `Track B(25)` ID `0.538% / OOD 3.10% / N_be=27` vs **`Track C 5D(0)`** ID **`0.008%` / OOD `0.03%`** / `29.5×` / `N_be=130`. |
| `v3.9.2` | 2026-12-25 | Stage 0 스코어카드·HTML 포털 **이중 판정(Dual-Gate: 주력 권장 경로 vs 극한·대조 최악 기준)** 개편 | ① `stage0_intent_catalog.py`: 실측 JSON 직독 기반 `extract_stage0_dual_gates()` 신설(`H06` `n_slabs` 키 정합 검증 완료). ② `run_stage0_suite.py`: `stage0_scorecard.{json,png,md}`를 **상단 실선(주력 권장 경로) / 하단 빗금(극한·대조 최악 기준)** 이중 막대 차트·분리 열 표·오해 방지 가이드로 개편(하위 호환 `counts`/`overall_gate` 유지). ③ `benchmark_guides.py`: 14개 Stage 0 HTML 가이드 KPI 카드 및 `outputs/index.html` 카드에 이중 Gate 표시 연동. ④ `analysis_stage0_hidenn_inference_20261225.md` 동기화. | **주력 권장 경로**: **`Go 12 · Cond 2 · No-Go 0`** / **극한·대조 최악 기준**: **`Go 4 · Cond 4 · No-Go 6`** (`No-Go` = 기술 폐기가 아닌 극한 조건 단독 사용 금지 경계임을 명확히 가시화). `ruff` 0, `pytest` 회귀 통과, `BOM_FILES: 0`. |
| `v3.10.0` | 2026-12-25 | Option A 프로덕션 통합: **`Track D` Predict-and-Correct · `DesignProblem` `+ITD` BC · Stage 0 6대 안전 라우터 · Studio v4.0 연동** | ① `solvers/predict_and_correct.py` 신설(`PredictCorrectResult`, `predict_and_correct_pcg`): `Track B`(`INNTDParametricSurrogate`)·`Track C`(`ParametricSolution4D`/`5D`) 예측 + Matrix-Free 평형 잔차·BC 누설 게이트(`0 B 3D K`) + 실패 시 `hidenn_pcg` / `itd_blended_pcg` 자동 보정(`solvers/__init__.py`·`__init__.py` export). ② `api.py`: `DesignProblem.solve(use_itd_bc=False)` 추가(캐싱된 `ITDBlendingField` + `solve_itd_blended_pcg`로 `fixed_dofs`/SPCD 모두 `0 B 3D K`·누설 `0.0`), Stage 0 경험적 6대 안전 규칙(`R01~R06`) `_build_stage0_router_advisories()` 신설(`metadata["router_advisories"]`, `len(audit_checks)==5` 불변). ③ `examples_catalog.py`·`app/server.py`·`app/static/index.html`·`app/static/js/main.js`: `+ITD 강제 BC (누설 0, PCG)` 체크박스 및 `advisoryList` 배너 연동. ④ `tests/test_track_d_and_itd_integration.py` 5건 신설(Track B ID/OOD, Track C 4D+ITD, roller/SPCD parity, 6대 규칙, Studio API). | **`197 passed, 2 CUDA deselected in 270.93s`**, `ruff check src tests examples app`: **`All checks passed!`**, `node --check app/static/js/main.js` 통과, `CHECKED: 157 BOM_FILES: 0`. Stage 0 체크포인트(`005eac3`) 및 `v3.10.0` 커밋·푸시 완료. |
| `v3.11.0` | 2026-12-25 | **외부 CAD/STL/OBJ 업로드 → `+ITD` 서브-셀 자동 복셀화 원스톱 파이프라인** 및 Studio v4.0 통합 | ① `geometry/surface_mesh_io.py` 신설: 순수 NumPy Binary/ASCII STL · Wavefront OBJ(사각형 팬 삼각분할, `i/t/n`/음수 인덱스) · `meshio` 폴백(`.ply`/`.off`/`.msh`), 정점 중복 제거, 경계 대역 고속 서브-셀 분율 `compute_surface_subcell_volume_fractions()`. ② `api.py`: `DesignProblem(..., elem_vol_frac=...)`, `DesignProblem.from_surface_mesh()`, `+ITD` `build_itd_blending_from_fixed_dofs(..., elem_vol_frac=...)` 연동(`metadata["has_subcell_vol_frac"]`). ③ `examples_catalog.py`·`app/server.py`·`app/static/{index.html,js/api.js,js/main.js}`: `POST /api/cad/upload`(Base64 JSON, 10 MB 제한), Bounded `_UPLOADED_CADS` 레지스트리(기본 8종 `MODEL_CATALOG` 불변), 업로드 후 `+ITD` 자동 체크 및 즉시 3D 프리뷰. ④ `tests/test_cad_stl_itd_pipeline.py` 3건 신설. | `test_cad_stl_itd_pipeline.py` + `test_app_and_7models.py` + `test_studio_v4_and_to_fixes.py` **`26 passed in 156.09s`**, `ruff`: **`All checks passed!`**, `node --check` (`api.js`, `main.js`) OK, **`CHECKED: 159 BOM_FILES: 0`**. |
| `v3.12.0` | 2026-12-25 | **`H15` `Track D` 실전 파라메트릭 스윕 데모(`33 HTML`) + Studio v4.0 라이브 HTTP 스모크 검증** | ① `h15_track_d_hub_parametric_sweep.py` 신설: `16×4×6` (`1,785 DoF`, `3D K = 0 B`) `Track C 5D`/`Track B` + `+ITD` `predict_and_correct_pcg` 12쿼리(ID 4, OOD 4, 비균일 SIMP 섭동 4) 및 Kratos `10.4.4` 교차검증. ② `stage0_intent_catalog.py`·`run_stage0_suite.py`·`benchmark_guides.py` 확장(`32 → 33 HTML`). ③ `uvicorn` 라이브 서버(`127.0.0.1:8011`) HTTP 스모크(`/`, `/api/models`, `/api/preview/M01`, `/api/cad/upload`, `/api/run` `use_itd_bc=True` + `nu=0.49`). | **`H15`**: 주력 **`Go`**(통과 `1`건 `116.5×` 가속, 보정 `11`건, 최종 최대 `u_L2 = 0.0001%`, 최대 BC 누설 `5.8e-18 mm`, Kratos `7.32e-11 / 1.19e-10`) vs 대조 Raw 단독 `No-Go` (`36.71%`). Dual-Gate: 주력 **`Go 13 · Cond 2 · No-Go 0`**. Studio 라이브 스모크 **`LIVE SMOKE OK`**(`CAD_1c37c730, leak=0.0, ['R01_NEAR_INCOMPRESSIBLE']`). `12 passed in 8.28s`, `ruff` 0. |
| `v3.13.0` | 2026-12-25 | **`Track E` Residual-Driven Greedy RB(`greedy_rb_surrogate.py`) 구현 및 `H16` 실증 (`34 HTML`)** | ① `solvers/greedy_rb_surrogate.py` 신설(`GreedyRBHistoryEntry`, `GreedyRBSurrogate`, `fit_greedy_rb`): Matrix-Free 아핀 연산자 캐시(`A_q V^T`) 기반 고속 잔차 인증 + 이중 Modified Gram-Schmidt 정직교화(`||VV^T-I|| < 1e-14`), `solvers/__init__.py`·`__init__.py` export. ② `h16_track_e_greedy_rb_vs_uniform.py` 신설: `1D ν` 및 `2D (s_x×ν)` 균일 `Track B` vs `Track E` 1:1 비교(Vandermonde 6항 정확 아핀 분리 `E=2.5/2.0` 스케일 보정 포함). ③ `stage0_intent_catalog.py`·`run_stage0_suite.py`·`benchmark_guides.py` 확장(`33 → 34 HTML`). ④ `tests/test_greedy_rb_surrogate.py` 신설. | **1D `ν`**: `Track B(5)` OOD `2.645%` vs **`Track E(7)`** OOD **`0.0008%`** (`110.4×`, `N_be=7`, 정직교 `1.48e-15`). **2D `(s_x×ν)`**: `Track B(25)` ID `0.203%`/OOD `2.767%`/`33.0×` vs **`Track E(14)`** ID **`0.0002%`**/OOD **`0.0067%`**/**`110.4×`**(`44%` 적은 스냅샷, `N_be=22`, 정직교 `1.64e-15`). 전체 회귀: **`201 passed, 2 CUDA deselected in 285.53s`**, `ruff` 0, **`CHECKED: 163 BOM_FILES: 0`**. |
| `v3.13.1` | 2026-12-25 | **마스터플랜 전 절(`FR-16`, §4.5, §5, §6, §8.1) + `AGENTS.md` + `README.md` 정합화** | ① `FR-16`: `Planned → Done` (`H01~H16`, `Track D/E`, Dual-Gate `34 HTML`). ② §4.5: `H11~H16`, `S09`, `D06~D07` 표 행 보강 및 포털 `33종 예제 / 34 HTML` 동기화. ③ §5: `surface_mesh_io.py`, `predict_and_correct.py`, `greedy_rb_surrogate.py`, `apply_esl_nodal_load_process.py`, `eslm_outer_loop.py`, Studio v4.0 분리형 UI, 전체 `31개` 테스트 모듈(`201 passed, 2 CUDA deselected`) 최신화. ④ §6: `MVP-1`·`Phase 0~5C`·`H0~H3` `Done`, `K1~K3` `On Hold`, `Phase H4` 추가. ⑤ `F-02` CAD/STL/`from_surface_mesh` 반영 및 `AGENTS.md`·`README.md` 동기화. | 문서-코드 불일치(구 `10종`/`14종`/`18 HTML`/`28 모듈`/`161 passed`) 전수 해소. `ruff` 0, `BOM_FILES: 0`. |
| `v3.14.0` | 2026-12-25 | **Studio v4.0 All-in-One 통합 워크벤치 (`/portal` 34 HTML · Direct Adjoint · 라이브 Track D/E 스윕)** | ① `app/server.py`: `OUTPUTS_DIR` 정적 마운트(`/portal`), `GET /api/portal/summary`, `POST /api/parametric/sweep`(실시간 `Track E` Greedy RB & `Track D` Predict-and-Correct `+ITD`, 정확한 `e_20`/`e_25` 2항 Lamé 연산자), `RunJobRequest.dynamic_method`에 `direct_adjoint` 추가. ② `examples_catalog.py`: `dynamic_method`에 `direct_adjoint` 확장 및 `two_stage_esl_warmstart` 연동. ③ `app/static/{index.html,js/api.js,js/main.js}`: 상단 `📊 검증 포털` 버튼(`/portal/index.html`), `#dynamicMethod` `direct_adjoint` 옵션, 탭 4 `⚡ 파라메트릭 추론 (Track D / Track E)` 패널 추가. ④ `tests/test_studio_all_in_one.py` 3건 신설. | **`204 passed, 2 CUDA deselected in 262.42s`** (`32개` 모듈), `ruff check src tests examples app`: **`All checks passed!`**, `node --check` (`api.js`, `main.js`) OK, **`BOM_FILES: 0`**, 라이브 `uvicorn` HTTP 스모크 **`ALL-IN-ONE SMOKE OK`**(`n_html=34, track_e_basis=6, track_e_err=1.38e-07, track_d_pcg=70, leak=0.0`). |
| `v3.15.0` | 2026-12-25 | **Stage 0 (`H01~H16`) 전 보고서 원시 물리량 1:1 대조표(`Ref vs Test vs Δ`) 전면 반영** | ① `common_fe_bench.py`: `make_raw_comparison_row()` 신설 + `mathtext.fontset="dejavusans"`. ② `stage0_intent_catalog.py`·`run_stage0_suite.py`: `## 3-0. 원시 물리량 1:1 대조표` 자동 주입(`H01~H16` 전 MD). ③ `benchmark_report_html.py`·`benchmark_guides.py`: `BenchmarkReportSpec.extra_tables` 신설로 16개 Stage 0 HTML 가이드(`/portal/index.html`)에 원시 물리량 1:1 대조표 삽입. ④ `h01~h16_*.py` 전수 실측 재실행(Zero-Mocking, FP64 `u_max`/`C`/`σ_vM`/`R_z`/`f1~f3`/`σ_r`/`σ_θ` 직독). ⑤ `test_stage0_fe_benchmarks.py`: 16개 JSON `raw_comparisons` 유한성·MD/HTML 표 존재 검증 추가. | `BOM_FILES: 0`, `ruff check src tests examples app` **0 errors**, `H01~H16` 전원 `raw_comparisons` 5~21행 유한 실측 완료(`H07`은 `Track C` `N_be=50.0` 경계값으로 `Conditional-Go`), Dual-Gate 주력 **`Go 13 · Cond 3 · No-Go 0`**, 극한·대조 **`Go 4 · Cond 6 · No-Go 6`**. |
| `v3.15.0-prep` | 2026-12-25 | **Stage P (`P01~P12`, `F-19 Planned`) 대표 기구설계 12종 파라메트릭 DOE · 최적화 실증 스위트 준비** | ① [`dev_log/plan_mechanical_doe_opt_12benchmarks_20261225.md`](../dev_log/plan_mechanical_doe_opt_12benchmarks_20261225.md) 수립(1예제=2종 보고서 `Report A: DOE` + `Report B: 최적화`, 4패널 `pasteljet` 대시보드, `34→46 HTML` 확장 로드맵). ② `examples/stage_p_mechanical_doe_opt/common_mech_doe.py` 공용 하니스(`generate_doe_points` Halton 층화+OOD, `evaluate_doe_metrics`, `run_parametric_opt_comparison` SLSQP+필수 FEM 검증, 이중 MD/PNG 생성기) 신설. ③ `tests/test_stage_p_harness.py` 신설. | `ruff` 0 errors, `test_stage_p_harness.py` **`1 passed in 3.47s`**, `BOM_FILES: 0`. Batch 1(`P01~P06`) → Batch 2(`P07~P12`) 실행 대기. |
| `v3.16.0` | 2026-12-26 | **3계층 TO 고속화 (`On-the-Fly Deflated/Recycled PCG` = `Track D+E`) · `H17` 실증(`35 HTML`) · Stage P 4대 축 확정** | ① `solvers/greedy_rb_surrogate.py`: `OnTheFlyRBSpace`(슬라이딩 FIFO 원시 스냅샷 + 최신-우선 2-pass MGS 정직교 기저). ② `solvers/chidenn_td_solver.py`: `solve_hybrid_pgd_pcg(..., deflation_basis, deflation_accept_tol)` **진성 Deflated/Recycled PCG (Saad 2000 / Tang et al. 2009)** 구현(80회마다 잔차·조대격자 재투영). ③ `api.py`: `DesignProblem.solve(use_rb_recycle=False, rb_max_basis=10, rb_tol=1e-3)` 및 `total_pcg_iters`/`total_rb_matvecs`/`rb_fast_accepts`/`pcg_iters_history` 메타데이터 추가. ④ `h17_to_acceleration_3layer.py` 신설 + `stage0_intent_catalog.py`/`run_stage0_suite.py`/`benchmark_guides.py` (`34→35 HTML`). ⑤ §4.5.1 SIMP $N_e$차원 한계 및 3계층 고속화 전략·`plan_mechanical_doe_opt_12benchmarks_20261225.md` 4대 축(`치수·모핑·하중·재료`) 동기화. ⑥ `tests/test_greedy_rb_surrogate.py` 회귀 추가. | **`H17` (`24×6×8`, `4,725 DoF`, 30회 TO)**: `L1` PCG `8,187`(`3.42s`) vs **`L1+2 Deflated RB-TO`** PCG **`4,261` (`-48.0%`)**, 총 matvec **`4,516` (`-44.8%`)**, **`2.71s`** (`Sparse LU 3.95s` 대비 **`1.46×`**), `C_FEM` 오차 `8.64e-9%`, **`IoU=100%`**, **Kratos `u_L2=1.19e-12`**, **`L1+2+3 Warm+RB-TO`**(12회) PCG **`2,370`**(`-71.1%`), `1.44s`(`C 0.370%`). `ruff` 0, `test_greedy_rb_surrogate.py` `2 passed`, Dual-Gate 주력 **`Go 14 · Cond 3 · No-Go 0`**. |
| `v3.17.0` | 2026-12-26 | **Stage P (`P01~P12`, `F-19 Done`) 대표 기구설계 12종 실증 · Studio `H17`/`use_rb_recycle` 연동 · 포털 `47 HTML`** | ① `examples/stage_p_mechanical_doe_opt/`: 공용 하니스 확장(`classify_stage_p_gate`, `smooth_sdf_density`, `active_solid_max_disp`, `von_mises_from_voigt`, `solve_unstructured_track_d`, `draw_structured_solid_panel`/`draw_unstructured_hex8_panel`) + `p01~p12_*.py` 12종 + `run_stage_p_suite.py`(`stage_p_scorecard.{json,png,md}`). ② 실행 중 실측 버그 5종 수정(`StructuredHexMesh3D` Y/Z 중심 대칭, `sdf<=0` 고체 규약, `solve_full_fem_eigenmodes` Hz 단위 반환, 다중 스칼라 POD 절단 방지 `energy_tol=0.0`, I-형강 `free` DOF 고유치). ③ `benchmark_guides.py`: `35→47 HTML` 확장(각 페이지에 Report A DOE + Report B Opt 1:1 원시 물리량 표 수록). ④ Studio 연동: `examples_catalog.py`/`app/server.py`/`app/static/{index.html,js/main.js}`에 `use_rb_recycle` 실시간 체크박스 + `H17` 바로가기 + `get_portal_summary()` Stage P 메타 추가. ⑤ `test_stage_p_harness.py`/`test_visualization_dashboards.py`/`test_studio_all_in_one.py` 확장. | `Stage P` **`75.4s`** 실측 완료: **12/12 제약 `PASS`**, 최적해 편차 **`0.00~3.19%`**, 정확/최적 Gate **`Go 4 · Cond 7 · No-Go 1`**(`P07` 비아핀 모핑 `R²=0.965` 정직 보고) / 종합 **`Go 1 · Cond 9 · No-Go 2`**, Kratos `10.4.4` 5종(`P01/02/03/09/12`) **`u_L2 = 7.83e-14 ~ 3.75e-11`**, `47 HTML`, `ruff` **0 errors**, `BOM_FILES: 0`, **`208 passed, 2 deselected`**(`33`개 모듈). |
| `v3.18.0` | 2026-12-26 | **`S10~S15` 고해상도 3-Way TO 6종(`M09~M14`) · `53 HTML` 포털 · 전 저장소 코드 리뷰 `P0 11건` 전수 수정** | ① `examples_catalog.py`: Studio 프리셋 `M09~M14` 6종 추가(총 14종, `geometry_kind`/`has_void`, `3,584~4,608 el`). ② `examples/stage1_static/`: `common_to_highres.py` + `s10~s15_*.py` + `run_s10_s15_highres_suite.py` (`fem_3d` vs `hidenn_td INN=ON` vs `hidenn_pcg RB-TO + ITD`, Kratos `10.4.4` 독립 검증, 4패널 `pasteljet` MPa 대시보드). ③ `examples/benchmark_guides.py`: `47→53 HTML` 확장(`_nav_for` 존재 페이지 안전 링크, `--no-kratos` 조건부 표기). ④ **4개 독립 병렬 코드 리뷰(`dev_log/code_review_20261226.md`: `P0=11, P1=37, P2=28, P3=18`)**: **`P0` 11건 전수 수정**(Beyond-ESL `is_esl` 이중합산 차단, SPCD 응력 수반 `K_full`/`spcd_dofs_list`, `+ITD` 서브-셀 `elem_vol_frac`, 5D `fixed_x_nodes`/`K_red_pen`, `surrogate_gap_check` `NaN` 차단, `static_vs_dynamic` `fixed_dofs`/`penal`/`axis_scales`, `kratos_opt_runner` `volume_preserving_eta` 음함수 미분, `common_to_highres` `ref_point=None`, `server.py` `mujoco_si` CSV 저장 전 `mm_N_s` 정규화) + 핵심 `P1`(DOM XSS `escapeHtml`, `/api/run` 동시성 가드, Three.js `.dispose()`, CAD `Lx/Ly/Lz`, `axis_scales`, `volume_preserving_eta` `(1-rho_min)`, `signal_conditioning`, `utf-8`, `Deflated PCG` `eigh`, `fit_greedy_rb` 상대 MGS, 바이너리 `.msh` 헤더, `SpaceTimePGD` 안정성/경계점프, `connectivity_gate`, `_safe_url`, `plt.close` 누수 방지) + Kratos 경고 2종(`Properties 0`, `ModifyAfterSolverInitialize`) 해소. ⑤ `S11,S13` 재실행 및 `tests/test_code_review_hardening.py` +7건 추가. | **`S10~S15` 6종(`13,311~16,731 DoF`, 28회, `OK/OK/OK`)**: `hidenn_pcg (RB-TO)` 전 6종 **오차 `0.00%` · IoU `100.0%` · `0 B 3D K` · `1.3~4.3×` 고속**(`S10` 10.0 vs 42.9s, `S11` 13.6 vs 43.6s, `S12` 33.0 vs 44.0s, `S13` 16.0 vs 37.5s, `S14` 19.2 vs 49.3s, `S15` 10.8 vs 22.4s); `hidenn_td (INN=ON)`: `S10` 25.01%/80.3%/79.4s, `S11` 4.57%/87.8%/96.6s, `S12` 36.79%/73.4%/162.9s, `S13` 822.13%/54.8%/87.9s, `S14` 9.01%/89.1%/101.8s, `S15` 1.04%/95.2%/361.8s; 전 6종 `c_opt == c_py == c_kratos` 소수점 3자리 일치; **`53 HTML`**, `ruff` **`0 errors`**, `node --check` OK, `BOM_FILES: 0` (`228`파일), **`215 passed, 2 deselected`**(`33`개 모듈). |
| `v3.19.0` | 2026-12-26 | **Stage T (`T01~T06`, `F-20 Done`) 하중·고정부 변화 파라메트릭 TO 전이 실증 · `ParametricTOSurrogate` · `59 HTML` 포털** | ① `src/wht_hto/optimization/parametric_to_surrogate.py` 신설(`ParametricTOSurrogate`: `fit`, 체적 보존 `predict_zero_shot`, `solve_warm_reopt`) 및 최상위 `wht_hto` export. ② `examples/stage_t_parametric_to_transfer/`: `common_param_to.py`(4-Way `Cold fem_3d` vs `Zero-Shot INN-TD` vs `Warm+RB-TO+ITD` vs `Cold RB-TO+ITD`, `ref_point=None`, `Kratos 10.4.4`, Dual Gate, 4패널 `pasteljet` MPa, 원시 1:1 대조표) + `t01~t06_*.py` + `run_stage_t_suite.py`. ③ `T02` Option A 튜닝 재실행(`vol_frac=0.42`, `σ_lim=1.12×pn_ref=3.07 MPa`, 학습 `[0.80..1.40]`, `n_iter=44/18`, `warm_beta_init=1.5`, `mma_obj_scale=1.0`). ④ `examples/benchmark_guides.py` (`53→59 HTML`) 및 `app/static/index.html` `#btnPortal` `59 HTML` 갱신. ⑤ `tests/test_parametric_to_transfer.py`(+3), `test_visualization_dashboards.py`(59 HTML), `test_studio_all_in_one.py`(`>=59`). | **`Zero-Shot`**: **`Go 0 · Cond 0 · No-Go 6`**(`1.3~3.0 ms`, 단독 인증 불가). **`Warm+RB-TO+ITD`**: **`Go 2 · Cond 3 · No-Go 1`**(`T01` `81.3%/3.32%/1.9× No-Go`, `T02` `86.5%/3.88%/2.5× Cond-Go` + 무제약 불변성 **`100.0%`**, `T03` `83.8%/6.27%/2.3× Cond-Go`, `T04` **`92.2%/1.54%/2.2× Go`**, `T05` **`96.0%/0.35%/2.5× Go`** [`Roller` `65.2%/244.46%`], `T06` `86.3%/5.57%/4.6× Cond-Go`, 전 쿼리 `Kratos 10.4.4`·`Conn=OK`); **`59 HTML`**, `ruff` **`0 errors`**, `BOM_FILES: 0`, **`218 passed, 2 deselected`**(`34`개 모듈, `424.29s`). |
| `v3.19.1` | 2026-12-26 | **Stage 및 식별자 약어 기준표 신설 (`§4.5`)** | `docs/MASTER_PLAN_PRD_TDD.md` `§4.5` 제목을 전 5개 Stage(`Stage 0 · Stage P · Stage 1 · Stage 2 · Stage T`) 기준으로 갱신하고, `QS`/`H`/`P`/`S`/`D`/`T` 및 연관 식별자(`M`/`Phase K·H·P·T`/`R`/`FR`/`F`)의 영문 풀네임·의미·경로·수량 기준표를 추가. | 코드 수정 없는 문서 가독성 보강(UTF-8 무BOM 검증 완료, 기존 `218 passed, 2 CUDA deselected` 기준선 유지). |
| `v3.19.2` | 2026-12-26 | **`Cold RB-TO` vs `Cold fem_3d` 해법·비교 리포트 신설 (`§4.5.3` · 하중각 추적 · `60 HTML`)** | ① `examples/stage_t_parametric_to_transfer/build_cold_rb_vs_fem_visual.py`: `T01(+15°)`/`T06(+20°,0.22)` 1:1 상하 페어 + 8종(`H17, T06, S10~S15`) 가속비 PNG(`cold_rb_to_vs_fem_comparison.png`) 및 `T01` 3각도(`+15°/-45°/+75° OOD`) 3×2 하중각 추적 PNG(`cold_rb_to_load_angle_tracking.png`). ② `examples/benchmark_guides.py`: 전용 HTML 리포트 `outputs/stage_t/cold_rb_to_vs_fem_guide.html`(Table 1 8종 + Table 2 하중각 6케이스 + Table 3 Stage T 18쿼리 + `S10~S15`/`H17`/`T01·T06` 3D 위상 + 무사전학습 4단계 원리·하중각 추적 Q&A) 추가(`59→60 HTML`). ③ `MASTER_PLAN_PRD_TDD.md` `§4.5.3`, `analysis_stage_t_fem_vs_surrogate_20261226.md`, `app/static/index.html`, `AGENTS.md`, `README.md`, 테스트 2종(`60 HTML`) 동기화. | 사전학습 `0초` · `3D K 0 B` · 동일 반복수 전수(하중각 OOD `+75°/+60°` 포함) `IoU 100.0% / ΔC 0.00%` · CPU 가속비 **`1.33~4.30×`** (`T06` `2.29~2.37×`). |
| `v3.20.0` | 2026-12-26 | **통일 Track 체계 13종 정의 · 원 논문 매핑 · 10-Track × 4쿼리 동일 조건 실측 비교 완료 (`60 HTML`)** | ① `examples/stage_t_parametric_to_transfer/run_track_matrix_benchmark.py` 신설: `Track FEM`, `Track A (TD, OFF/ON)`, `Track A (PCG)(+ITD)`, `Track A+D+E(+ITD)`, `Track B (Zero-Shot)`, `Track B+A+D+E(+ITD)` 10종 × 4쿼리(`T01 θ=+15°/+75°`, `T06 (+20°,0.22)/(+60°,0.40)`) `Kratos 10.4.4` 실측 + `track_matrix_comparison.{json,png,md}` 생성. ② `examples/benchmark_guides.py` (`cold_rb_to_vs_fem_guide.html`): 전 13-Track 기술 설명 테이블 + 원 논문/결합/독자 확장 정의 테이블 + 10-Track 실측 테이블 + `S10~S15` 3-Way 테이블 재정리. ③ `MASTER_PLAN_PRD_TDD.md` `§4.5.3`, `AGENTS.md`, `README.md` `v3.20.0` 동기화. | **직교 최속 `Track A+D+E`** (`T01 1.25~1.97×`, `T06 2.73~3.09×`, 전수 `IoU 100%/ΔC 0.00%`), **범용 `Track A+D+E+ITD`** (`S10~S15 1.33~4.30×`), **원 논문 `TD OFF→ON`** (`T01 ID +63.7%→+4.01%`, `T06 ID IoU 92.0%→97.5%`). |
| `v3.20.1` | 2026-12-26 | **`pgd_preset` 3단 프리셋 (`base` / `balanced` / `refined`) · `INN` 용어 분리 · `11-Track` 파레토 실측** | ① `chidenn_td_solver.py`·`api.py`: `PGD_PRESETS`·`resolve_pgd_preset()`·`backfit_passes`·`backfit_top_k` 신설, `pgd_preset`·`pgd_refined` 추가(`inn_enhanced` 하위 호환 유지). ② `examples_catalog.py`·`app/server.py`·`app/static/{index.html,js/main.js}`: Studio 단일 프리셋 드롭다운(`#pgdPresetRow`, `hidenn_td` 선택 시 노출) 및 통일 Track 라벨 반영. ③ `run_track_matrix_benchmark.py --add-balanced`: **`Track A (TD-Balanced)`** 4쿼리(`Kratos 10.4.4`) 추가 실측 및 6-패널 PNG(`FEM / Base / Balanced / Refined / A+D+E+ITD / B+A+D+E+ITD`) 갱신. ④ `INN` 약어를 `Track B (INN-TD)` 전용으로 분리하고 PGD 분해 모드($M$) vs 고유진동수 모드($f_k$) 명시(`60 HTML`). ⑤ 단위 테스트 +2건(`test_pgd_and_verification.py`, `test_studio_all_in_one.py`). | **`TD-Balanced`**: `TD-Refined` 대비 **`2.4~2.9×` 빠름** (`T01 ID 25.90s/+20.86%/80.4%`, `T01 OOD 23.67s/+29.08%/82.9%`, `T06 ID 26.82s/+3.24%/92.8%`, `T06 OOD 26.55s/-0.86%/93.9%`, 전수 `Conn=OK`); `ruff` **`0 errors`**, `node --check` `0`, `BOM_FILES: 0`, **`220 passed, 2 deselected`** (`34`개 모듈, `278.11s`). |
| `v3.21.0` | 2026-12-26 | **`+ITD` 진성 Deflated PCG · `solver_mode="auto"` `6,000 DoF` 크로스오버 · Neon 고지능 코드 리뷰 전수 수정** | ① `itd_sdf_blending.py`: `solve_itd_blended_pcg`에 `deflation_basis`·`deflation_accept_tol` 신설(`phi > 1e-12` + `isfinite` 가드, 동차 기저 `v = u - g = phi * u_tilde` 계약, `eigh` 안정 역행렬, `it % 80` 리프레시 `rel_res` 재계산·`p` 재직교화, `accept_tol = max(pcg_tol, deflation_accept_tol)`). ② `chidenn_td_solver.py`: `it % 80` 리프레시 `rel_res` 재계산·`p` 재직교화. ③ `api.py`·`__init__.py`: `AUTO_HIDENN_PCG_MIN_DOF = 6_000`, `use_rb_recycle: bool | None = None`, `needs_direct_lu`·`not use_beyond_esl` 보호 가드, `NLopt st_final`용 명시적 `in_final_polish` 플래그. ④ `examples_catalog.py`·`app/server.py`·`app/static/{index.html,js/main.js}`: `null`/`true`/`false` 3상태 전달 및 UI 안내(`11종`). ⑤ **Neon 코드 리뷰 (`Gemini Neon High`: `P0=3, P1=3, P2=5`) 전수 수정**(`surr_t01` 5노트 무누수 복원, `phi` 오버플로우 방어, `g` 계약, `it % 80` 드리프트, `use_beyond_esl` 허위 메타 차단, `NLopt` 폴리시). ⑥ `run_track_matrix_benchmark.py --refresh-itd` + `benchmark_guides.py` `60 HTML` + `tests/test_track_d_and_itd_integration.py`(+2건). | **`Track A+D+E+ITD` (무누수 5노트)**: `T01 ID 5.13→3.57s (1.38×)`, `T01 OOD 4.29→2.31s (2.21×)`, `T06 ID 3.35→2.49s (2.99×)`, `T06 OOD 3.04→2.89s (2.76×)` (`5.0~46.2%` 단축, 전수 `IoU 100.0%/ΔC 0.00%`); **`Track B+A+D+E+ITD` (`T01 ID`)**: `93.2% / -1.87%` (`Track B+A+D+E`와 정확히 일치); **`auto` 기본값 `T06 (7,425 DoF)`**: `11.48→3.86s (2.97×, IoU 100.00%, ΔC -0.0000%)`; `ruff` **`0 errors`**, `node --check` `0`, `BOM_FILES: 0`, **`222 passed, 2 deselected`** (`34`개 모듈, `315.74s`). |
| `v3.22.0` | 2026-12-26 | **Studio 인터랙티브 하중 방향 · 경계조건 위치 Track vs FEM 비교기 · Neon 고지능 코드 리뷰 전수 수정** | ① `src/wht_hto/studio_track_compare.py` 신설(`build_parametric_studio_problem`, `build_track_compare_preview`, `run_studio_track_comparison`: `cantilever_3d`/`ge_bracket_3d`/`mbb_beam_3d`, 하중각 `θ`, 지지 위치 `ξ_BC`, `fixed`/`roller`, 선형 FE 해석 & 3D 위상최적화 Track별 `Track FEM` 대비 시간·가속비·`ΔC%`·`IoU`/`u_L2`·`σ_P99`·BC누설·`3D K` 실측 비교). ② `app/server.py`: `TrackCompareRequest`, `POST /api/track-compare/preview`, `POST /api/track-compare/run`(`_ACTIVE_JOB_ID` 409 가드). ③ `app/static/{index.html,style.css,js/api.js,js/main.js}`: 5번째 `[Track 비교]` 탭, 실시간 슬라이더 3D 화살표/SPC 콘 미리보기, 4번째 `[Track 비교표]` 탭(행 클릭 → 3D 뷰포트 전환 + 듀얼 SVG 막대차트). ④ **Neon 코드 리뷰 (`Gemini Neon High`: `P0=2, P1=6, P2=6`) 전수 수정**: `state.compareMode`로 단색 파랑 버그·Tab 3 `LC-1` 화살표 덮어쓰기 해소, SIMP 응력 스케일(`e_ratio`), `track_a_pcg` `pgd_modes=0` 공정 비교, `bc_leakage` 허위 `0.0` 제거, `cantilever_3d` 단일 비설계 층 & `min_feasible_vol_frac`, `tracks=None` 기본값, `_cmpPreviewSeq`·`state.running` 락·탭 복귀 복원, 프리뷰 `v.role`, 슬라이더 `min/max` 동기화. ⑤ `tests/test_studio_track_compare.py`(+5건). | `ruff` **`0 errors`**, `node --check` `0`, `BOM_FILES: 0`, **`227 passed, 2 deselected`** (`35`개 모듈, `281.28s`). |
| `v3.22.1` | 2026-12-26 | **누적 지식 반영: ID 학습 범위 설계(OOD 방지) · 비아핀 경계조건 `+ITD` 1D 텐서화 원칙 · 용어 해설 기록** | ① `docs/MASTER_PLAN_PRD_TDD.md` `§4.5.3 ④`: 아핀 1D 텐서 분리 vs 임의 형상·고정/이동 BC(`+ITD` SDF 블렌딩) 처리 구조, ID 범위 확장(OOD 차단) 전략과 3대 트레이드오프(2D+ 차원의 저주 · TO 비선형 위상 점프 · 이산적 BC 전환), 실전 트랙 선택 기준 명문화. ② `dev_log/conversation_log_20261225.md` Turn 63: 3건의 설계·용어 Q&A(BC 1D 텐서화 API 코드 예시, `v3.21.0~v3.22.0` 핵심 용어표, ID 범위 설계 기준) 누적 저장. | 코드 수정 없는 문서·지식 갱신(UTF-8 무BOM 검증 완료, 기존 `227 passed, 2 CUDA deselected` 기준선 유지). |
| `v3.23.0` | 2026-12-26 | **옵션 레이어 명칭 통일 (`+PC` · `+RB` · `+ITD`) 및 표준 파라미터 `use_pc_rb` 승격 (구 `use_rb_recycle` 하위 호환)** | ① `api.py`·`parametric_to_surrogate.py`·`examples_catalog.py`·`app/server.py`: 표준 파라미터 `use_pc_rb: bool | None = None` 신설(`+PC` Predict-Correct + `+RB` Deflated RB 결합 의미 명시, `use_rb_recycle` 하위 호환 별칭 유지, 충돌 값 `ValueError`, 메타/응답 양쪽 기록). ② `studio_track_compare.py`: 표준 키 `track_a_pc_rb` / `track_a_pc_rb_itd` (`Track A+PC+RB` / `Track A+PC+RB+ITD`) + 구 키 별칭(`track_a_de`/`track_a_de_itd`) 자동 매핑. ③ `app/static/{index.html,js/main.js}`: `#chkPcRb`, `+PC / +RB` 라벨 반영. ④ `run_track_matrix_benchmark.py --render-from-json` + `benchmark_guides.py` `60 HTML` + `MASTER_PLAN_PRD_TDD.md` `§4.5.3` + `AGENTS.md` + `README.md`. ⑤ 테스트 3개 파일 갱신·보강(`use_pc_rb` 충돌·별칭·`track_a_de` 매핑). | `60 HTML`, `ruff` **`0 errors`**, `node --check` `0`, `BOM_FILES: 0`, **`227 passed, 2 deselected`** (`35`개 모듈). |
| `v3.24.0` | 2026-12-26 | **정확 그래프 컬러링 `+ITD` 순수 PGD-ALS (`solve_itd_pure_pgd_als`) 신설 · `13-Track` 실측 비교 (`M≤16/48`)** | ① `itd_sdf_blending.py`: `solve_itd_pure_pgd_als` 신설(0 B 3D K, CP 근사 오차 0, exact graph-colored banded 1D assembly `stride=min(2*bw+1, n_axis)`, `scipy.linalg.solve(..., assume_a='sym')`, `3M×3M` `eigh` Galerkin, 단조 back-fit, 엄밀 `0.0` 누설, FP64). ② `api.py`·`solvers/__init__.py`·`__init__.py`: `solver_mode="hidenn_td", use_itd_bc=True` 경로 연동. ③ `studio_track_compare.py`·`app/static/index.html`: `track_a_td_bal_itd` / `track_a_td_high_itd` 추가. ④ `run_track_matrix_benchmark.py --add-td-itd` (`Kratos 10.4.4`, 6-패널 PNG + MD) + `benchmark_guides.py` (`60 HTML`). ⑤ **Neon 코드 리뷰 (`0 P0, 0 P1, 6 P2`) 전수 반영**: `active_4d` dead branch 제거, `backfit` 0-accept 조기 종료 + 모드 정체 가드, `X/Y/Z_modes` docstring, `api.py` 취소 시 CP 폴백 가드, `13-Track` 메타 일관성, C-HiDeNN `bw=3` 축 1·2 및 SPCD 정합 테스트 보강. | **`TD-Bal+ITD` (`M=16`)**: `T01 ID 23.58s (+6.64%, 86.7%)`, `T01 OOD 21.80s (+32.08%, 80.0%)`, `T06 ID 27.34s (+2.20%, 97.1%)`, `T06 OOD 32.29s (-0.71%, 96.7%)`; **`TD-High48+ITD` (`M=48`)**: `T01 ID 62.86s (+2.64%, 90.2%)`, `T01 OOD 62.19s (+6.51%, 89.8%)`, `T06 ID 76.79s (+0.00%, 99.6%)`, `T06 OOD 78.87s (+0.08%, 99.6%)` (`leak=0.0`, `Conn=OK` — 단 `Track A+PC+RB+ITD` 대비 CPU `17.6~30.8×` 느림). `60 HTML`, `ruff` **`0 errors`**, `node --check` `0`, `BOM_FILES: 0`, **`228 passed, 2 deselected`** (`35`개 모듈). |
| `v3.25.0` | 2026-12-26 | **Matrix-Free 3D GMG 전처리기 · NVIDIA Warp CPU/CUDA 커널 · GPU 포팅 가이드 (`docs/GPU_GMG_PORTING_GUIDE.md`)** | ① `src/wht_hto/backends/warp_gmg_kernels.py` 신설(FP64 `@wp.kernel` 4종: damped 3×3 Block-Jacobi, 3D trilinear prolong, exact adjoint restrict $R=P^T$, H8 element matvec + NumPy fallback, `backends/__init__.py` export). ② `src/wht_hto/solvers/gmg_preconditioner.py` 신설(`GMGConfig`, `GMGLevel`, `prolong_3d_numpy`, `restrict_3d_numpy`, `GeometricMultigridPreconditioner3D`: 세미 코서닝, 표준/`+ITD` 계층, A-Rayleigh power-iteration $\omega_{\text{eff}}$ SPD 보장, 평형화 `splu` 및 RBM 안전 폴백, `solvers/__init__.py`·`__init__.py` export). ③ `chidenn_td_solver.py`·`itd_sdf_blending.py`: `preconditioner="block_jacobi"|"gmg"` + `gmg_config` 지연 생성 연동(기본 `"block_jacobi"` 유지). ④ `tests/test_gmg_preconditioner.py`(+5 CPU, +1 `@pytest.mark.cuda`). ⑤ `docs/GPU_GMG_PORTING_GUIDE.md` 신설(Phase G1~G4 보강 로드맵 및 Pass/Fail 게이트) + **`§4.5.3 ⑤` 누적 지식 반영**(두 학파 통합 문헌 배경 · `INN` 정의 · `ID` vs `OOD` 기준 · 전 `13-Track` 누락 금지 원칙). ⑥ **Neon 코드 리뷰 (`1 P0, 2 P1, 3 P2`) 전수 반영**: `cuda:0` 디바이스 라우팅·CUDA 가용성 스킵 가드, A-내적 Rayleigh 몫 `1.35/λ_max`, 최하위 대각 평형화+특이치 가드, `+RB` 0회 지연 생성, 홀수 격자/형상 검증, `1e-9`/`ν=0.49`/RBM 회귀 테스트. | **`16×8×8` (`4,131 DoF`, `1e-6` 대비, `tol=1e-7`)**: 표준 고정단 **`237→16회 (-93.2%, 0.073→0.047s)`**, `+ITD` 롤러 **`285→18회 (-93.7%, 0.083→0.049s, leak=0.0)`**; Warp CPU 커널 4종 `< 1e-12` 일치; `ruff` **`0 errors`**, `BOM_FILES: 0`, **`233 passed, 3 deselected`** (`36`개 모듈). |
| `v3.25.1` | 2026-12-27 | **GMG 스케일링/`0/1 TO` 실측 · 루프 역할 · 비적용 6대 조건 문서화 (Docs-Only)** | ① `docs/GPU_GMG_PORTING_GUIDE.md` (`§1`·`§5`): 균일 `4k→17k DoF` & 실제 수렴 `0/1 TO` `24×8×10` (`std`/`+ITD`) 실측표, 바깥 루프(`n_iter`) vs 안쪽 루프(`pcg_iters`) 및 V-사이클 역할, GMG 비적용/불리 6대 조건 & 대안 선택표 추가. ② `docs/MASTER_PLAN_PRD_TDD.md` (`§4.5.3 ⑤`·`§8.2`) 및 `dev_log/conversation_log_20261225.md` (`Turn 67`) 동기화. | 코드 변경 없는 문서 갱신(`BOM_FILES: 0`, 기존 `233 passed, 3 CUDA deselected` 기준선 유지). |
| `v3.26.0` | 2026-12-27 | **`PyPARDISO` (`mtype=2/-2/11`) 통합 직접해 래퍼 · Smart Auto-Router · Neon 감사 전수 수정 · 마스터플랜 전수 개정 · API 가이드 확충** | ① `src/wht_hto/solvers/direct_solver.py` 신설(`factorize_sparse`, `mtype=2/-2/11 → scipy_splu`, `mkl_rt` 1회 캐싱 `126.5→0.05 ms`, `PyPardisoError` 동적 포착, `free_memory(everything=True)` + 컨텍스트 매니저, 영대각 `mtype=-2` 빈 행 `mtype=11` 승격) + `pyproject.toml` `--extra pardiso`. ② `hidenn_fem_solver.py`·`api.py` 직접해 `factorize_sparse(..., matrix_type="spd")` 통일. ③ `src/wht_hto/solvers/smart_router.py` 신설(`resolve_smart_solver_plan`, `preconditioner="auto"`, `use_itd_bc=None`, 3축 평면성 감지, `S01~S04` 팁) + Studio `#preconditioner`/`#itdBcMode` + `[AUTO ROUTER]`/`[SOLVER PLAN]` 배너. ④ **Neon 감사(`2 P0, 3 P1, 4 P2`) 전수 수정**: `PYI034/036` 타입 수정, `factorize()` 실패 시 MKL 누수 방지, CAD 업로드 `itdBcMode="auto"`, `auto` NLopt 응력/고유치 보호 가드, Free-Free 승격 차단, SPCD 비-ITD 안내, `S01` 가드, `asfortranarray`. ⑤ 마스터플랜 전수 취소선 개정 감사(`§1.3, §2.2, §4.1, §4.5, §4.5.3 ⑥, §5, §6, §7, §8`), `README.md`/`AGENTS.md`/`GPU_GMG_PORTING_GUIDE.md`/`60 HTML`/API 독스트링 일괄 현행화. | **실측 `PyPARDISO` (mkl_rt 캐싱 후 warm) vs `SuperLU` vs `GMG`**: `16×8×8 (4,131)` `0.121s / 0.025s (4.9×) / 0.036s (12it, 3.4×)`, `24×8×10 (7,425)` `0.273s / 0.047s (5.8×) / 0.062s (14it, 4.4×)`, `32×12×12 (16,731)` `2.039s / 0.117s (17.5×, m11 12.4×) / 0.145s (14it, 14.1×)`, `err 4.7e-14~3.0e-13`; `237 passed, 3 CUDA deselected`, `60 HTML`, `ruff 0`, `BOM_FILES: 0`. |
| `v3.26.1` | 2026-12-27 | **GPU/CUDA 코드 리뷰 지적 7건 선제 패치 (`P0-1/2`, `P1-2/4`, `P2-1~3`)** | ① `api.py`: `is_cuda_active` + `eff_precond_pcg=="gmg"` & `gmg_config=None` 시 `GMGConfig(device=active_device, use_warp_kernels=True)` 자동 생성(`P0-1` 조용한 CPU 우회 차단). ② `warp_backend.py`: `ensure_warp_initialized()` 다중 GPU 인덱스 범위 검증(`cuda:99` → `cuda:0`/`cpu`, `P2-1`) 및 `_simp_modulus_kernel` 음수 노이즈 클램프(`NaN` 차단, `P1-2`). ③ `modal_transient_adjoint.py`: `tape.reset()` 추가(`P1-4`), `_resolve_warp_device("auto")→"cuda:0"` & `backend_tag="warp_cuda"|"warp_cpu"` 정합(`P2-2`). ④ `test_parametric_chidenn_td.py`(`wp.init()` + 라우팅 계약 docstring 정정, `P0-2`), `test_config_and_backends.py`(음수 클램프/범위 초과 + `@pytest.mark.cuda` `eval_simp_modulus_warp`, `P2-3`), `test_smart_router_and_direct_solver.py`(모의 CUDA `GMGConfig` 자동 주입 검증). | `237 passed, 4 CUDA deselected` (`37`개 모듈), `ruff 0`, `BOM_FILES: 0`. *(GPU PC 미보유로 CPU/정적 코드 리뷰 기반 패치 완료; Phase G2/G3 PCIe 상주 버퍼는 GPU 이식 시 수행)* |
| `v3.27.0` | 2026-12-27 | **Adaptive Solver Advisor (`F-24`) 신설 · Warp+`pyFANTOM` 초저메모리 전략서 수립** | ① `src/wht_hto/solvers/solver_advisor.py` 신설(`HardwareProfile`, `probe_hardware_profile`, `estimate_solver_memory_mb`, `SolverCandidate`, `SolverRecommendationReport`, `recommend_solvers`: 8종 후보를 **속도 40% · 메모리 25% · 정확도 25% · 즉시 실행 10%** + OOM 가드 + 실측 벤치마크 근거 표로 순위화, `ROADMAP`/`INSTALLABLE` 정직 표기). ② `api.py`: `DesignProblem._inspect_problem_routing_features()` DRY 추출, `DesignProblem.recommend_solvers()`, `result.metadata["solver_rankings"]` 저장. ③ `examples_catalog.py`·`app/server.py`·`app/static/{index.html,js/api.js,js/main.js}`: `POST /api/solver/recommend`, `[추천 솔버 순위 보기]` 버튼, `[추천 솔버 순위]` 탭 + 원클릭 `[적용]`(XSS `escapeHtml`). ④ `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` 신설(`Phase W1~W4`). ⑤ `tests/test_solver_advisor.py` 신설(+3건). | `240 passed, 4 CUDA deselected` (`38`개 모듈), `SmartSolverPlan` #1 `READY` 100% 정합, OOM 강등·비정형 `Tet4`·Multi-RHS·반복 탐색(`≥10회`) 검증 통과(`ruff 0`, `node --check 0`, `BOM_FILES: 0`). |
| `v3.28.0` | 2026-12-27 | **Phase W1 Hybrid-GMG (`pyFANTOM` 흡수): Warp Node-Centric Gather · Level 1+ Galerkin $P^T K P$ · V/W-Cycle · `PyPARDISO` 최하위 · Device-Resident** | ① `src/wht_hto/backends/warp_gmg_kernels.py` & `backends/__init__.py`: 무-`edofs`·무-`atomic_add` `_gmg_h8_matvec_gather_kernel`/`h8_matvec_gather_warp` + device-resident 5종 커널(`_gmg_csr_matvec_kernel`, `_gmg_scale_mask_kernel`, `_gmg_residual_mask_kernel`, `_gmg_axpy_mask_kernel`, `_gmg_prolong_add_3d_kernel`). ② `src/wht_hto/solvers/gmg_preconditioner.py`: `GMGConfig(coarse_operator="galerkin"\|"arithmetic", cycle="v"\|"w", prefer_pardiso_coarse=True)`, Level-0-matrix-free 매크로 요소 Galerkin 조립(`_build_galerkin_level1_csr`), `l>=1` 희소 $P^T A P$, CSR 블록-야코비 역행렬, 최하위 `factorize_sparse` (`PyPARDISO mtype=2` → `splu`, RBM 가드), `close()`/`__del__()`, Device-Resident `_cycle_warp()`. ③ `tests/test_gmg_preconditioner.py`: +3건(Gather 전형상, Galerkin 대수 항등식 `< 1e-13` & V/W SPD & Warp 정합, 급경계 `0/1` 개선 + `PyPARDISO`). ④ `solver_advisor.py` 실측 근거 갱신 및 `WARP_PYFANTOM_MEMORY_STRATEGY.md`·`GPU_GMG_PORTING_GUIDE.md` 동기화. | **`Warp Gather` `err=1.88e-16~1.93e-16`**; **`32×12×12 sharp01` (`16,731 DoF`, `1e-6`)**: `BJ 1,928it(6.314s)` → `GMG-Arith-V 263it(6.101s)` → **`GMG-Gal-V 252it(4.918s, 1.28×, 15.18 MB)`** / `GMG-Gal-W 239it(8.473s)`; `16×8×8 uniform` `102→10it(W)`; `coarse_backend=pypardiso`; `243 passed, 4 CUDA deselected` (`38`개 모듈), `ruff 0`, `BOM_FILES: 0`. |
| `v3.28.1` | 2026-12-27 | **사용자용 솔버 선택 빠른 치트시트 (`auto` 기본 + 수동 3축) 반영 (Docs-Only)** | `README.md` (`§2.1`) 및 `docs/MASTER_PLAN_PRD_TDD.md` (`§4.5.3 ⑦`)에 무설정 `auto` 1줄 사용법, 수동 선택 3축, 상황별 복붙 예시 8종, Studio UI 단순화 원칙 추가 및 `README.md` `§5` 문서 버전 동기화. | 코드 변경 없는 문서 가독성 보강 (`BOM_FILES: 0`, 기존 `243 passed, 4 CUDA deselected` 기준선 유지). |
| `v3.28.2` | 2026-12-27 | **전체 솔버 옵션 5계층 구조도 · 직교 결합 플로우차트 · Track 명칭/용어 주석 추가 (Docs-Only)** | `docs/MASTER_PLAN_PRD_TDD.md` (`§4.5.3 ⑧`)에 5계층 Mermaid `flowchart TD`, 직교 옵션 결합 `flowchart LR`(모든 `Track FEM/A(TD)/A(PCG)/B/C` 노드 하단에 의미·풀네임 병기), 호환 매트릭스, 하단 18항목 주요 용어 주석(Glossary) 반영. | 코드 변경 없는 아키텍처 가시화 (`BOM_FILES: 0`, HTML 태그 없는 Mermaid 문법 준수, 기존 `243 passed, 4 CUDA deselected` 기준선 유지). |
| `v3.29.0` | 2026-12-27 | **`hidenn_td` 공정 보강 (1D 모드 캐시 `12.8×↑` · BLAS · CP/PGD Warm-Start) 및 `4k~121k DoF` 스케일 크로스오버 재벤치마크** | ① `src/wht_hto/solvers/nonneg_cp_hals.py`: `adaptive_nonneg_cp_hals_3d` warm-start 시 승격 랭크 보존. ② `src/wht_hto/solvers/chidenn_td_solver.py`: `_assemble_1d` 벡터화, `_assemble_block_X/Y/Z` BLAS 전환(핫루프 `np.einsum` 제거), 1D 모드 캐시(`O(M²Rn²)→O(MRn)`), `scipy_solve(assume_a='sym')`, `cp_factors`/`init_modes` warm-start. ③ `src/wht_hto/solvers/itd_sdf_blending.py`: `solve_itd_pure_pgd_als(..., init_modes=...)`. ④ `src/wht_hto/api.py`: TO 루프 CP+PGD warm-start & `adaptive_tol=0.02, max_rank=32`, `p1_switched` 초기화. ⑤ `solver_advisor.py` 실측 근거·`≥42k` 점수 갱신. ⑥ 테스트 +3건(`test_pgd_matrix_free_solver.py` +2, `test_track_d_and_itd_integration.py` +1). | **`24×8×10` 16모드 `PGD-ALS`**: `0.875s → 0.180s(4.86×) / warm 0.068s(12.8×)`, `C=11.1219` 일치; **`64×24×24` (`121,875 DoF`)**: `TD-Bal` **`0.403s / 1.5 MB` (`4.54× vs GMG`, `12.9× vs BJ`, `ΔC -0.10%`)** / cavity **`0.555s / 8.0 MB` (`3.06× vs GMG`, `ΔC -0.44%`)**; `24×8×10` 15it TO: `TD-Bal 7.93s(72.5%)` / `TD-Bal+ITD 11.47s(90.1%, cp_err=0)` vs `FEM 3.04s(100%)`; `246 passed, 4 CUDA deselected` (`38`개 모듈), `ruff 0`, `BOM_FILES: 0`. |
| `v3.30.0` | 2026-12-27 | **전 알고리즘 재감사 · 진성 `0 B 3D K` 복원 · 이원 Smart Auto-Router (`PyPARDISO 50k` / `SuperLU 6k`) · 플로우차트/전 문서/`60 HTML` 전면 개정** | ① **`api.py` 핵심 수정**: `_estimate_f1_hz_matrix_free`(전방향 결정적 시드 역반복, `assemble_K` `0회` 진성 `0 B 3D K`), `lu_tmp_c`/`lu_final` 명시 해제(`free_memory`), `hidenn_pcg` 불필요 CP+`pgd_modes=6` 제거, 멀티로드 공유 `GMG` 캐싱. ② **솔버 BLAS & 수명주기**: `gmg_preconditioner.py` / `chidenn_td_solver.py` (`_qf`/`_qft` BLAS, `gmg_preconditioner` 주입+`close`) / `itd_sdf_blending.py` (BLAS `axis==1`, 증분 Gram `G_inc`, `gmg_preconditioner`) / `spacetime_pgd_solver.py` (BLAS `tensordot`). ③ **이원 라우터 & Advisor**: `smart_router.py`(`AUTO_HIDENN_PCG_MIN_DOF_PARDISO = 50_000`, `AUTO_TD_SMOOTH_SUGGEST_MIN_DOF = 42_000`, `auto_crossover_dof`, `S05_LARGE_SMOOTH_TD`), `solver_advisor.py`(`PyPARDISO` vs `SuperLU` 실측 분리 근거). ④ 플로우차트(`§4.5.3 ⑧`), 매트릭스(`§4.5.3 ⑥`), 재감사 실측표(`§4.5.3 ⑩`), `ADR-002`, `WARP_PYFANTOM_MEMORY_STRATEGY`, `GPU_GMG_PORTING_GUIDE`, `README`, `AGENTS`, `60 HTML` 전면 개정. | `48×16×16` `hidenn_pcg` 피크 **`377.6 MB → 20.2~58.4 MB` (`6.3~18.4×`↓, `assemble_K 0회`, `f1_hz +0.98~+1.06%`)**; `24×8×10` 1LC **`3.4~12.0 MB` (`f1 +0.00%`)**, 3LC 공유 GMG **`6.80s` (`2.0×` vs BJ)**; `PyPARDISO` vs `GMG-Gal-V` `121k`: `5.28s vs 1.83~3.07s`; `Track B beta_init`·`GMG +RB` 비버그 확정; `Space-Time PGD` `0.591s`; `TD-Bal+ITD 6it 6.66s/20.8 MB`. |
| `v3.31.0` | 2026-12-27 | **심층 코드리뷰 P0/P1/P2 전수 수정 · Studio v4.0 백엔드/UI 정비 · 오프라인 `60 HTML` 포털 전면 현행화** | ① **코어 솔버 & API (`mesh_model.py`, `api.py`, `chidenn_td_solver.py`, `itd_sdf_blending.py`, `nonneg_cp_hals.py`)**: `lumped_mass_vector(..., elem_vol_frac=...)` 컷셀 $E/M$ 일치, `_estimate_f1_hz_matrix_free` Free-Free(`<6` 고정) `0.0`·C-HiDeNN(`_ke_h8_24 is None`) BJ 안전 폴백·BJ `max_pcg_iter=800`·`u_hint` 제거, `robust_projection` `intermediate`의 `K_full`/`spcd_dofs_list` 캡처, `_free_lu` 결정론적 Intel MKL 해제(OC/NLopt/robust/cancel/fallback/`check_gradients`), SPCD 전용 시 `K_ff`/`lu_loc` 생략, 지연 공유 `GMG`(`gmg_factory`), `R==0` 빈 연산자 가드, `solve_hybrid_pgd_pcg` 상대 대각 임계+`LinAlgError`/`isfinite` 폴백 및 `max(pcg_tol, deflation_accept_tol)`, `u_init` `phi>1e-12` 가드, `nonneg_cp_hals` `it+1<n_iter`·상위 norm 절단. ② **라우터 & Advisor (`smart_router.py`, `solver_advisor.py`)**: `AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO=60_000`, `S05` 조건부 억제, 정적 하드웨어 프로브 캐싱, GMG Level 1+ Galerkin CSR 메모리 항, `has_subcell_vol_frac` GMG 점수 정합, `auto_crossover_dof` 노출. ③ **Studio v4.0 (`studio_track_compare.py`, `examples_catalog.py`, `app/server.py`, `index.html`, `main.js`, `style.css`)**: `splu`/`spsolve`→`factorize_sparse`, `#cmpPreconditioner`, `direct_backend`/`effective_preconditioner`, 중복 `#btnRecommendSolvers` 2건 제거(1개), `#lcContainer .lc-item`/`.lc-type`/`"displacement"` 셀렉터 수정, `auto_crossover_dof`·근거 서브텍스트·`.advisory-list` CSS, `M01~M14` 독스트링. ④ **`60 HTML` 포털 (`benchmark_report_html.py`, `benchmark_guides.py`, `stage0_intent_catalog.py`)**: `WHT-HTO v3.31.0`, 동적 `len(entries)`·6-Stage 네비, `vs SciPy SuperLU` 출처 명시, `pgd_preset` 명칭 통일, `use_pc_rb=True`, `L2062` 이원 임계 정합 및 `60 HTML` 재생성. ⑤ 회귀 테스트 보강(`test_smart_router_and_direct_solver.py`, `test_solver_advisor.py`, `test_studio_track_compare.py`, `test_visualization_dashboards.py`). | **`248 passed, 4 CUDA deselected`** (`38`개 모듈, 기존 `247` 회귀 `0` + 신규 `1` 통과), **`HTML_COUNT: 60` (`STALE_INDEX_HITS: 0`)**, `ruff check src tests examples app` **`0 errors`**, `node --check` `0`, `BTN_REC_COUNT: 1`. |
| `v3.32.0` | 2026-12-27 | **Studio v4.5 Precision CAE UI 리디자인 · 솔버 설정 위저드 · 쉬운 API/플로우차트/벤치마크 허브 · 독립 HTML(`file://`) 오프라인 모드** | ① **백엔드 (`app/server.py`)**: `WizardRecommendRequest` + `POST /api/wizard/recommend`(실제 `probe_hardware_profile`·`resolve_smart_solver_plan`·`recommend_solvers` 연동), 루트 상대 정적 마운트(`/style.css`, `/js`, `/vendor`) 추가로 HTTP·`file://` 이중 경로 지원(`app.version="4.0.0"` 유지). ② **오프라인 3D (`app/static/vendor/three/`)**: `three@0.169.0` (`three.module.js`, `OrbitControls.js`) 로컬 벤더링. ③ **공용 Classic+ESM 모듈 (`guide_wizard_data.js`, `guide_wizard.js`, `offline_studio_boot.js`)**: 14종 프리셋 오프라인 메타, 4문항 **솔버 설정 위저드**(원클릭 Studio 적용 & Python 코드 생성), **5계층 인터랙티브 SVG 플로우차트 + 검색형 초보자 용어사전**, **아주 쉬운 Python API 6종 레시피 + 라이브 코드 생성기**, **실측 핵심 벤치마크 요약 + 60 HTML 직결**, 백엔드 미연결 시 **HTML5 2D 투영 3D 캔버스 프리뷰** 및 `/portal/`→`../../outputs/` 자동 변환. ④ **Precision CAE UI (`index.html`, `style.css`, `viewer3d.js`, `charts.js`, `api.js`, `main.js`)**: 드래그 스플리터(`[`/`]` 접기, `localStorage`), `Auto/Expert` 스위치 + 라이브 `Auto-Router` 요약 카드, 플로팅 KPI 칩 바, 3점 조명/바닥 그리드/PNG 캡처, 차트 호버 크로스헤어·툴팁, 단축키 모달(`?`). ⑤ `tests/test_studio_all_in_one.py`(+1건). | Studio 4개 테스트 모듈 **`34 passed`**, JS 7파일 `node --check` **`ALL_JS_OK`**, `ruff 0`, `BOM_FILES: 0`, `ROUTES_AND_WIZARD_OK` (전체 `249 passed, 4 CUDA deselected` 기준선). |
| `v3.33.0` | 2026-12-28 | **Studio v4.6 백엔드 연결 버그 수정 · 단독 정·동해석 · 해석 전용 5종(`A01~A05`) · FEM vs 다중/1:1 `|B-A|` 비교 · 60 HTML 리포트 브라우저 · 오프라인 복셀 프리뷰** | ① **백엔드 감지 & `importmap` 수정 (`index.html`, `main.js`, `app/server.py`, `offline_studio_boot.js`)**: `"three/addons/controls/": "./vendor/three/"` 추가로 `OrbitControls.js` 404 → ESM 전체 실패 → 오프라인 폴백 버그 근본 해결(`__WHT_ESM_BOOTED__` 즉시 설정, 대기 `2500ms`), `CORSMiddleware` + `GET /api/health` + `#backendStatusBadge` + `file://` 시 실행 중 백엔드 자동 감지 및 1클릭 전환 배너. ② **해석 전용 3D 모델 5종 (`examples_catalog.py`)**: `ANALYSIS_MODEL_CATALOG` (`A01` 리브 L-브래킷, `A02` 원형 홀 클레비스 판, `A03` 계단형 3D I-형강, `A04` 아치 포털 프레임, `A05` 중공 윈도우 로봇 암; 기존 `M01~M14` 14종 불변). ③ **단독 정·동해석 & 비교 엔진 (`src/wht_hto/studio_analysis.py`)**: `run_standalone_analysis`(정해석 7키+`auto`/SPCD/멀티LC, 동해석 5키: `dyn_fem_modal`/`dyn_cms`/`dyn_td_modal`/`dyn_spacetime_pgd`/`dyn_esl_peak`, `audit_checks` 5항목) + `run_analysis_comparison`(`vs_fem` / `pair_ab` 1:1 `|B-A|` 차이장 `diff_viewer_payload`), `GET /api/analysis/models`, `POST /api/analysis/run`, `POST /api/analysis/compare`(409 가드). ④ **프론트엔드 & 리포트 브라우저**: `#btnAnalyze`(단독 정/동해석), `#fieldMode`에 `von_mises`/`disp_mag`+실제 `MPa`/`mm` 컬러바, `[단독 해석 비교 (A01~A05)]` 서브탭 + `[A]/[B]/[|B-A|]` 버튼 + 동적 `U(t)` 차트, `GET /api/portal/reports` + `#btnOpenReports` 검색·필터 60 HTML 브라우저, `offline_studio_boot.js` 실제 depth-sorted 3D 표면 복셀 렌더러 업그레이드. ⑤ `tests/test_studio_standalone_analysis.py` 신설(+6건, `importmap` 실파일 검증 포함). | **`255 passed, 4 CUDA deselected`** (`39`개 모듈, `161.24s`), Studio 4모듈 **`28 passed` (`22.78s`)**, JS 7파일 **`EXIT=0`**, `ruff 0`, `BOM_FILES: 0`, `60 HTML`. |
| `v3.34.0` | 2026-12-28 | **실제 곡면 CAD(`A01~A05`) · 오픈소스 `Gmsh` Tet4 적합 / ITD 서브셀 헥사 / 0-1 복셀 3-메쉬 선택 & 교차 비교 (`Studio v4.7`)** | ① **곡면 CAD 자산 (`scripts/generate_cad_benchmarks.py`, `data/cad/`)**: `A01~A05` 수밀 Binary STL + 사전 생성 Gmsh v2.2 ASCII Tet4 `.msh` **10개 파일** 구축(OCC 정확 체적 대비 `0.00~0.39%`). ② **오픈소스 `Gmsh` 런타임 Tet4 메셔 (`pyproject.toml`, `src/wht_hto/geometry/cad_tet_mesher.py`)**: `"gmsh>=4.13"`(`gmsh 5.0.0`) 추가 및 임시 SciPy Delaunay를 **thread-safe `gmsh`**(`_GMSH_LOCK`, `interruptible=False`, `stl_path` 직독/임시 STL 폴백)로 전면 교체, `solve_tet4_static`/`solve_tet4_modal_transient`·`build_tet4_surface_payload` 통합. ③ **3-메쉬 엔진 & 교차 비교 (`examples_catalog.py`, `studio_analysis.py`, `app/server.py`)**: `mesh_mode="auto"\|"itd_hex"\|"tet4"\|"voxel"`, `compare_mode="cross_mesh"` 및 이종 `pair_ab`(`"<mesh>::<algo>"`), ITD `elem_vol_frac` 단일 스케일링 보장(`rho_k=cbrt(evf)`, ITD 블렌딩 이중 곱셈 차단), `cad_overlay`/`vol_err_pct`/`n_cut_cells` 연동. ④ **Studio v4.7 UI (`viewer3d.js`, `api.js`, `index.html`, `main.js`, `guide_wizard_data.js`)**: `renderSurfaceMesh`(Tet4 삼각형+단면+엣지)·`renderCadOverlay`(반투명 고스트+모서리선)·ITD 컷셀 하이라이트, `#meshMode`/`#chkCadOverlay`/`#acMeshMode`/`cross_mesh` 체크박스·이종 A/B 드롭다운·행 클릭 3-메쉬 전환. ⑤ CLI 벤치마크(`examples/stage0_fe_validation/cad_itd_vs_tet4_comparison.py`) + 회귀 테스트 5건(`tests/test_studio_standalone_analysis.py`: `6→11`). | **`260 passed, 4 CUDA deselected`** (`39`개 모듈, `199.11s`), `ruff 0`, JS 7파일 `EXIT=0`, `BOM_FILES: 0`, `gmsh 5.0.0` 전 5종 STL `ΔVol 0.0%`; **`A01` 정해석**: `Tet4 C=4.86(ΔVol 0.14%, 16.9ms)` vs `ITD+ITD C=5.31(ΔVol 1.00%, 0 B K)` vs `복셀 C=5.88(ΔVol 0.51%)`, 동해석 `f1`: `923.2 / 833.0 / 796.4 Hz`; **`A02` 정해석**: `Tet4 C=5.02(ΔVol 0.39%, 12.5ms)` vs `ITD+ITD C=5.70(ΔVol 0.00%, 131.3ms, 0 B K)` vs `복셀 C=5.95(ΔVol 1.03%)`, 동해석 `f1`: `958.6 / 840.5(TD 894.9) / 836.8 Hz`. |
| `v3.34.1` | 2026-12-28 | **Studio `v4.7` 3D 변형량 스케일링 & 원형 고스트 비교 (Tet4 / ITD 헥사 / 0-1 복셀 / 위상최적화 통합)** | ① **백엔드 실변위 벡터 노출(추가 해석 0회, 유효숫자 5자리)**: `cad_tet_mesher.py::build_tet4_surface_payload(..., node_disp=...)`, `studio_analysis.py`(`_element_disp_vectors`, `ux/uy/uz`, `has_displacement`, 다중 LC 지배 변위 `u_dom` 및 동해석 피크 변위), `api.py`(`OptimizationResult.u_glob`, `to_web_payload`에 `ux/uy/uz` & `has_displacement`). ② **Three.js 변형 렌더링 (`viewer3d.js`)**: `undeformedGroup` 추가, `renderVoxels`/`renderSurfaceMesh`에 `deformScale`·`showUndeformed` 지원(단면 클리핑 원형 좌표 기준 고정, 요소 엣지·법선 동시 갱신, 반투명 원형 고스트 표시). ③ **Studio UI (`index.html`, `main.js`)**: `#viewTools`에 `#slDeformPct`(0~25% 슬라이더)·`#deformFactor`(직접 배율 입력 양방향 연동)·`0×`/`1×`/`자동 10%` 프리셋 버튼·`#chkUndeformed`(원형 고스트 토글) 추가. ④ 회귀 테스트 `test_deformation_displacement_vectors_hex_tet4_and_to` 추가(`tests/test_studio_standalone_analysis.py`: `11→12`). | Studio 4개 모듈 **`41 passed` (`78.42s`)**, 전체 CPU 회귀 **`261 passed, 4 CUDA deselected`** (`39`개 모듈), `ruff 0`, JS 7파일 `EXIT=0`, `BOM_FILES: 0`. |
| `v3.34.2` | 2026-12-29 | **Studio `v4.7` 진성 8절점 H8 연속 요소 변형 렌더링 & 완전 불투명 컨투어·불투명도 제어** | ① **백엔드 전체 절점 변위장 직렬화 (`studio_analysis.py`, `api.py`)**: `grid_shape` + IEEE 754 little-endian `float32` Base64 `grid_node_disp_b64` 추가(기존 요소 중심 `ux/uy/uz` 하위 호환 유지). ② **Three.js 연속 노출면 H8 변형 렌더러 (`viewer3d.js`)**: `decodeFloat32Base64`(엔디안 안전 `DataView`), `deformedHexGroup` 신설, `deformScale > 0`일 때 강체 `InstancedMesh` 대신 공유 코너 절점을 직접 변위시킨 외향 CCW 6면 노출면 스킨(`BufferGeometry`) + 변형 사각 엣지(`LineSegments`) + `disp_mag` 정점별 부드러운 `pasteljet` 컨투어 렌더링(요소 간 틈새 0). ③ **완전 불투명 솔리드 컨투어 & 불투명도 제어 (`viewer3d.js`, `index.html`, `main.js`)**: 복셀 박스 `0.965→1.000×` 밀착(3.5% 틈새 제거), `polygonOffset` 적용, CAD/원형 오버레이를 반투명 채움에서 **날카로운 외곽선 전용**으로 전환해 물빠진 투명감 제거, `#slOpacity`(20~100%, 기본 100%) + `불투명`/`투명(55%)` 버튼 추가. ④ `main.js` `res._decodedGridDisp` 지연 캐싱. ⑤ `test_deformation_displacement_vectors_hex_tet4_and_to` 확장(`grid_node_disp_b64` 길이·유한성·고정단 `0.0` + 불투명도 UI 토큰). | Studio 4모듈 **`41 passed` (`90.59s`)** + `test_studio_standalone_analysis.py` **`12 passed`**, `node --check 0`, `ruff 0`, `BOM_FILES: 0`, 라이브 백엔드 `POST /api/analysis/run` 확인. |
| `v3.35.0` | 2026-12-29 | **`+1 반복` 연속 정합성 복구 · UI→Backend 설정 연결 전수 수정 · 추천 솔버 우클릭 컨텍스트 메뉴 수동 적용 & 상시 활성 솔버 요약 바** | ① **`+1 반복` 연속 실행 정합성 (`api.py`, `examples_catalog.py`, `app/server.py`)**: `OptimizationResult.rho_design_3d` 원본 설계변수 보존으로 이중 필터링/투영 제거, `DesignProblem.solve(..., warm_start_is_design, continue_state)` 추가(`completed_iters`, `total_iters_ref`, `last_beta`, `last_c_scale`, `last_stress_c_k` 인계), NLopt `maxeval = n_inner + 1`(0스텝 조기 종료 해소) + 이미 feasible한 연속 설계변수의 강제 축소 억제, `A01~A05` `warm_start_job_id` `KeyError` 수정(`_preset_dims`에 `list_analysis_models()` 포함). ② **UI→Backend 누락 연결 복구 (`app/server.py`, `examples_catalog.py`, `studio_analysis.py`, `main.js`)**: `#meshMode`→`RunJobRequest`/`run_interactive_to_job`(`tet4`는 SIMP TO에서 `itd_hex` 안전 매핑), `#pgdPreset`·`#chkChidenn`→`StandaloneAnalysisRequest`/`run_standalone_analysis`, `_getStudioFormStateForGuide()` `getSelectedSymmetry()` 통합. ③ **솔버 적용 상태 명확화 & 컨텍스트 메뉴 (`index.html`, `style.css`, `main.js`)**: `#solverAdviceBody` 행 우클릭 컨텍스트 메뉴(`#solverContextMenu`: 수동 적용/Auto 복원/근거 보기), 적용 시 좌측 패널 `[솔버·고급]` + `전문가(수동 제어)` 자동 전환 + 컨트롤 플래시(`.ctrl-applied-flash`) + 행 하이라이트(`.solver-row-applied`), 하단 상시 활성 솔버 요약 바(`#activeSolverBadgeBar`), `AUTO SAFE ↔ MANUAL · 수동` 배지(`#solverModeBadge`), `#btnResetSolverAuto`, 실행 결과 `kpiStrip` 조합 태그 표시(`_formatAppliedSolverTag`). ④ **테스트 +5건**: `test_oc_continue_step_by_step_exact_parity`(OC `k + +1 + +1 == k+2`, `< 1e-10`), `test_nlopt_plus_one_continuation_takes_real_step_and_a01_supported`, `test_ui_mesh_mode_wiring_in_to_request`, `test_studio_solver_context_menu_and_active_bar_contract`, `test_standalone_static_pgd_preset_and_chidenn_wiring`. | 전체 CPU 회귀 **`265 passed, 4 deselected`**(`193.65s`, `39`개 모듈) + Studio UI 계약 추가 후 4개 모듈 **`39 passed`**(`41.56s`, 총 **`266 passed, 4 CUDA deselected`**), `ruff 0`, `JS_OK`, `BOM_FILES: 0`, 라이브 스모크(`track_a_td_base base True`, `LIVE_HAS_CTX: True`, `LIVE_HAS_BAR: True`). |
| `v3.35.1` | 2026-12-29 | **`v3.35.0` 독립 코드 리뷰 지적 16건 (`P1 5 · P2 7 · P3 4`) 전수 수정 및 엣지케이스 테스트 보강** | ① **`api.py` (P1-1, P1-2, P2-1, P2-2)**: OC 최종 반복 post-update `on_step(..., replace_last=True)`·`best_state_track` 동기화(`server.py` `replace_last` 지원), OC/NLopt `_project_rho_preview` 및 OC 루프에 `prev_beta_cont` 하한 적용(`beta` 역행 차단), 2-Stage Beyond-ESL `stage1_res` `continue_state` 승계(`last_c_scale=0.0` 리셋), NLopt 취소 시 `opt_nl.last_eval_count` 반영. ② **`examples_catalog.py`·`studio_analysis.py`·`server.py` (P1-3, P2-3, P2-4, P2-7, P3-1)**: TO `solver_info["mesh_mode"]` 실제 적용 메쉬(`itd_hex`/`voxel`) 정직 보고, `use_chidenn`을 `resolve_smart_solver_plan`에 전달하고 비-TD/FEM 실행 시 `pgd_preset=None`/`use_chidenn=False` 보고, `track_a_td_bal_itd`·`dyn_td_modal`·`dyn_spacetime_pgd`에 `pgd_preset`/`use_chidenn` 연동, warm-start `mesh_mode` 불일치 차단·하중/정규화 변경 시 `last_c_scale` 리셋·안전 `_preset_dims.get()`, `SolverRecommendRequest.mesh_mode` 추가, NLopt warm-start `total_steps_est` 보정. ③ **`solver_advisor.py`·프론트엔드 (P1-4, P1-5, P2-5~7, P3-2~3)**: `_formatAppliedSolverTag` `"+ITD"` 오매칭·중복 표기 수정, `_matchesAppliedCandidate`로 수동 편집·위저드 적용 시 `appliedSolverId` 해제, `track_fem_pardiso` `preconditioner="auto"` 및 `fem_3d` 요약 정리, `btnSolverSimple` 경고·`guide_wizard_data.js` Auto 노드 `chkPcRb: false`, `#dynAlgo`/동해석 태그/CAD·SPCD 추천 반영, 컨텍스트 메뉴 외부 우클릭 닫힘, `index.html` 버전·`offline_studio_boot.js` 대칭/요약 바 동기화. ④ **테스트 +2건 및 확장**: `test_oc_continue_beta_monotonic_and_final_frame_matches_rho`, `test_nlopt_chained_plus_one_and_cancel_completed_iters`, `test_ui_mesh_mode_wiring_in_to_request`·`test_standalone_static_pgd_preset_and_chidenn_wiring` 확장. | 전체 CPU 회귀 **`268 passed, 4 deselected`**(`172.39s`, `39`개 모듈), `ruff 0`, `JS_OK`, `BOM_FILES: 0`, 라이브 스모크(`AUTO+CH: track_a_pcg True`, `FEM+CH: track_fem False`, `REC_TET4: unstructured_tet4 track_fem_pardiso`). |
| `v3.36.0` | 2026-12-29 | **물리 정확성 3대 업그레이드 — Gmsh `Tet10` 2차 사면체 · Mode-Acceleration 정적 잔차 보정 · `use_chidenn` 응력/에너지 정합화 · 4-GP/8-GP 가우스점 응력** | ① **`Tet10` 풀 파이프라인 (`unstructured_mesh.py`, `hidenn_fem_solver.py`, `cad_tet_mesher.py`)**: Canonical Kratos `3D10N`/VTK `24`/Gmsh `11` 매핑(Gmsh→Canonical **`8↔9` 스왑**, 음의 부피 시 **`1↔2, 4↔6, 8↔9` 동시 스왑**, 4-GP 야코비안 안전 복원), 4-GP Hammer-Stroud 강성(30×30)·**11-점 Keast 4차 정확도 SPD 일관질량**(30×30, Zienkiewicz `[6,1,1,1,-4,-6;32,16]/420` `4.34e-19` 정합 — row-sum 음수 질량 `-0.05` 차단 및 Kratos `10.4.4` 특이 내장 질량 `min_eig=-3e-17` 능가), 외곽면 4 서브-삼각형 분할 렌더링, `assemble_consistent_M`. *(Kratos `10.4.4` 3D10N 발견: 내부 GP4 표 8자리 절사로 full-FP64 `sqrt(5)`와 `~1.1e-8` 일치, 8자리 동일 좌표 대입 시 `1.06e-16`)* ② **정확도 결함 2건 수정 (`cad_tet_mesher.py`, `chidenn_1d_basis.py`, `chidenn_td_solver.py`, `studio_analysis.py`)**: (A) `solve_tet_modal_transient` (`tet4`/`tet10`) 및 `dyn_fem_modal`에 **Mode-Acceleration 정적 잔차 보정** 추가(추가 분해 비용 0, `n_modes=2` 준정적 오차 `< 2%`), (B) `build_1d_element_basis`에 `phi_mid/dphi_mid/phi_gp2/dphi_gp2` 추가 및 `CHiDeNNTDSolver3D.compute_element_von_mises(..., return_gp_max=True)` 구현으로 `use_chidenn=True` 단독 해석 후처리 정합화(`use_chidenn=False` 시 P1 `< 1e-12`). ③ **가우스점 최대 응력 (`mesh_model.py`, `responses.py`, `studio_analysis.py`, Studio UI)**: `unit_h8_gp_stress_matrices` (`S0_gp`) · `compute_element_von_mises_gp_3d` (8-GP) · `HiDeNNFEMSolver3D.compute_element_von_mises_gp` (4-GP/8-GP) 추가, `vm_gp_max_mpa`/`vm_gp_p99_mpa` 리포팅 및 UI `tet10`/GP max 표기(`examples_catalog.py` `_TET10_CACHE`, `app/server.py`, `solver_advisor.py`, `index.html`, `main.js`, `guide_wizard_data.js`). ④ **신규 테스트 (`tests/test_tet10_and_accuracy_upgrades.py`, 7건)**: 6-RBM·2차 패치(`< 1e-12`), Keast-11 SPD, Gmsh 10×2×2 굽힘(`Tet4 66.27% → Tet10 1.77%`, **37× 개선**), Kratos `3D10N`/`3D8N` GP 응력 정합, Mode-Accel, C-HiDeNN 정합, Studio 엔드포인트. | **`275 passed, 4 deselected in 240.10s`** (`40`개 모듈, 신규 `7 passed`), `ruff 0`, `JS_OK`, `BOM_FILES: 0`. **`A01~A05` 실측 (전 5종 `Tet10 ΔVol=0.0%`)**: `A01` `C 4.86→5.71, d 0.0076→0.0091, vmC 1.73→2.29/GP 2.79`, `A02` `C 5.02→5.82, d 0.0061→0.0071, vmC 1.23→1.56/GP 1.75`, **`A03` `C 50.21→80.50 (+60.3%), d 0.0512→0.0836 (+63.3%), vmC 4.24→6.51/GP 8.22 (+93.9%)`**, `A04` `C 1.43→1.70, d 0.0011→0.0014, vmC 0.59→0.63/GP 0.79`, `A05` `C 73.07→82.63, d 0.0596→0.0688, vmC 5.20→5.85/GP 6.69`. |
| `v3.37.0` | 2026-12-30 | **로드맵 4번 — TO `0/1` 이산화 → Kratos `10.4.4` 정적+모달 자동 검증 배지 · ASME V&V 20 3단계 메쉬 수렴성 체크** | ① **TO `0/1` Kratos 정적+모달 독립 검증 (`api.py`, `examples_catalog.py`)**: 기존 `verify_with_kratos()`의 정적 검증 누락(`kr_u=self.max_disp_mm` 자기 대입)을 해소하고 `run_kratos_static_verification` + `run_kratos_eigenvalue_verification`을 `fixed_dofs` 그대로 실행, `OptimizationResult`에 `fixed_dofs`/`representative_force_glob`/`kratos_verification` 저장, `DesignProblem.solve(..., auto_verify_kratos_binary=False, kratos_solid_threshold=0.45)` 추가. `KratosVerificationReport`에 `static`, `material_mode`, `binary_vol_frac`, `grayness_mnd_pct`, `compliance_gap_pct`, `verdict(PASS|WARN|FAIL)` 추가(유클리드 노름 `||u_i||_2` 일치). ② **ASME V&V 20 메쉬 수렴성 엔진 (`verification/mesh_convergence.py`, `verification/__init__.py`, `__init__.py`)**: `tet10`/`tet4`/`itd_hex`/`voxel` 전 4종 3단계(`Coarse→Medium→Fine`) h-Refinement 실행, $h=(V/N_e)^{1/3}$, 변화율 `Δu₂₁%/ΔC₂₁%/Δσ_GP₂₁%`, 고정점 관측 수렴 차수 `p_obs`, Richardson 외삽해, `GCI_fine%`, `CONVERGED|MARGINAL|NOT_CONVERGED` 판정(순환 import 방지를 위한 지연 import 적용). ③ **Studio 연동 (`app/server.py`, `api.js`, `index.html`, `main.js`)**: `RunJobRequest.auto_verify_kratos`, `POST /api/jobs/{job_id}/verify/kratos`(기본 **`material_mode="binary"`**, `#slRho` 임계값 연동), `POST /api/analysis/mesh-convergence`(409 동시성 가드), `#btnMeshConvergence`, `#chkAutoKratos`, `#meshConvCard`, `#kratosBadge` 상세 배지. ④ **테스트 +4건 (`tests/test_kratos_binary_and_mesh_convergence.py`)**: 합성 $p=2$ 정확 복원·진동 판별, `M01`(Hex)/`A01`(`Tet10`) 3단계 수렴성, Kratos `0/1 binary` 및 `simp` 정합(`< 1e-4%`), Studio 엔드포인트 및 UI 토큰. | **`279 passed, 4 deselected in 254.03s`** (`41`개 모듈, 신규 `4 passed`), `ruff 0`, `JS_OK`, `BOM_FILES: 0`. **실측**: `A01 Tet10` `3,198→3,412→3,810 el`, `d=0.008855→0.008856→0.008860 mm` (`Δu₂₁=0.045%`, `ΔC₂₁=0.025%`, **`CONVERGED`**); 미수렴 10회 OC(`Mnd=20.15%`) **`0/1` Kratos 검증**은 `bin_vf=0.15` 체적 붕괴로 **`FAIL`** (`f_gap 98.6%`, `u_gap 90.6%`, `C_gap 90.2%`)을 정직 탐지. |
| `v3.37.1` | 2026-12-30 | **`v3.36.0–v3.37.0` 독립 코드 리뷰 8건 (`CRITICAL 1 · MAJOR 3 · MINOR 3 · NIT 1`) 전수 수정** | ① **[CRITICAL] `meshio` `tet10` `(8,9)` 이중 스왑 제거 (`unstructured_mesh.py`)**: `meshio.read()`가 이미 VTK/Kratos 표준 순서로 변환해 반환하므로 중복 스왑 제거(`_parse_gmsh_msh` 순수 파서 및 `cad_tet_mesher.py` 직접 API 스왑 유지). ② **[MAJOR] ASME V&V 20 `_solve_observed_order` 수리 정합화 (`mesh_convergence.py`)**: 정확한 $p>0$ 존재 조건 `|eps32/eps21| > ln(r32)/ln(r21)` + 단조 이분법(`[1e-3, 10.0]`) 적용(`abs(...)` 부호 접기 제거), `1e-4` 상대 플래토 가드, 원시 FP64 `h_char`/`u`/`C` 기반 계산, `c_type=="diverging"`의 `"CONVERGED"` 판정 차단. ③ **[MAJOR] 동해석 `use_chidenn=True` 후처리 연결 (`studio_analysis.py`)**: `_solve_dynamic_single_algo`가 생성한 `td_solver` 및 `use_chidenn` 플래그를 두 호출처(`run_standalone_analysis`, `run_analysis_comparison`)의 `_summarize_field_metrics`에 전달. ④ **[MAJOR] SPCD+Force 혼합 `f_rep_glob`/`u_glob` 불일치 차단 (`api.py`)**: `best_idx`가 SPCD일 때 타 Force 케이스 폴백 대입 방지. ⑤ **[MINOR/NIT]**: `/api/analysis/mesh-convergence` 업로드 CSV `profiles_dir` 전달(`server.py`), `btnMeshConvergence` `state.running` 잠금 및 `pTxt` HTML 이스케이프(`main.js`), `tet10` `target_h` 하한 `min(span)/10→/18` 완화(`examples_catalog.py`), 독스트링 `tet10` 반영. ⑥ **회귀 테스트 추가**: `test_meshio_gmsh_tet10_no_double_swap`, 비균일 $O(h^1)$·발산·플래토·0.16% 성장 판정. | **`280 passed, 4 deselected in 384.45s`** (`41`개 모듈), `ruff 0`, `JS_OK`, `BOM_FILES: 0`. |
| `v3.38.0` | 2026-12-30 | **로드맵 #5 (`Hex8 Q1M6/B-bar` 잠김 해소) & #6 (3D 선형 좌굴 해석 `K + λK_G = 0`) + HiDeNN 5대 개선 과제 도출** | ① **`Hex8 B-bar` (Hughes 1980) & `Q1M6` (Taylor-Beresford-Wilson) (`mesh_model.py`, `hidenn_fem_solver.py`, `chidenn_td_solver.py`)**: `HexFormulation=("standard"\|"b_bar"\|"q1m6")`, 정형 `unit_h8_b_bar_stiffness_and_stress`·`unit_h8_q1m6_stiffness_and_stress`(9-DOF 버블 정적 응축 + 응축 8-GP 응력 `S0_gp`), 비정형 왜곡 Hex8 패치 정합 `(det J0 / det J) J0^{-1} dN_inc_dxi`, `CHiDeNNTDSolver3D._ke_h8_24` CCW↔lex 순열 연동. ② **3D 선형 좌굴 솔버 (`solvers/buckling_solver.py`)**: `LinearBucklingResult`, `assemble_geometric_stiffness_hex8`(8-GP `S0_gp`, Ferrari-Sigmund void 응력 0 절단, `k_g⊗I_3`), `assemble_geometric_stiffness_unstructured`(`tet4` 1-GP / `tet10` Keast-11 정합 / `hex8` 8-GP), 단일 SPD `factorize_sparse(K_ff)` 재사용 `eigsh(-K_G_ff, M=K_ff, Minv=K_ff^{-1}, which="LA", tol=1e-12)` + 소규모 `eigh` + `ArpackNoConvergence` 복구 + 역하중 `reverse_load_factors` + 잔차 계산. ③ **API & Studio UI 연동 (`__init__.py`, `api.py`, `examples_catalog.py`, `studio_analysis.py`, `app/server.py`, `api.js`, `index.html`, `main.js`)**: `OptimizationResult.check_buckling()`, `run_standalone_buckling()`, `POST /api/analysis/buckling`(409 가드), `#hexFormulation`·`#btnBuckling`·`#bucklingCard` 추가 및 1차 좌굴 모드 3D 변형 뷰어 표시. ④ **신규 테스트 (`tests/test_hex_q1m6_bbar_and_buckling.py`, 4건)**: 대칭(`<1e-14`)·6 RBM/0 스퓨리어스·왜곡 Hex8 3D 패치(`<1e-12`)·CCW↔lex(`<1e-13`), 굽힘/비압축 잠김 해소, `Hex8 Q1M6` & `Gmsh Tet10` Euler 좌굴(`<3%`)·하중 스케일·3D 고정단 포아송 횡압축 반전 확인, TO `check_buckling()` & Studio 엔드포인트. ⑤ **HiDeNN 5대 차기 개선 과제 도출(`v3.39.0` 후보)**: `p`-Multigrid(`C-HiDeNN p=2 → p=1 GMG/Warp/PARDISO`), 분리형 `B-bar`(`ν=0.499` 미수렴 해소), `n=2` 얇은 축 패치 활성화 & `solid-void` 재료 인식 패치 클리핑, `Tet10`/`Q1M6` `r`-adaptivity(`dC/dX`), 동적/좌굴 `C-HiDeNN` 일관질량·행렬-프리 `K_G` 연동. | **`284 passed, 4 deselected in 501.33s`** (`42`개 모듈, 신규 `4 passed in 68.90s`), `ruff 0`, `JS_OK`, `BOM_FILES: 0`. **실측**: `L/h=10` (`12×1×2`): `standard -24.67% → Q1M6 -1.89%` (`C-HiDeNN p=2` 전축 `12×3×3`: `-1.72%`, `238 iters`); `ν=0.499` (`10×2×2`): `standard 0.1476 → B-bar 0.4348 (2.95×) / Q1M6 0.4803 mm (3.25×)`; Euler 기둥 `300×20×10`: `Hex8 Q1M6 λ₁=3.22802 vs 3.19848 (0.923% 오차)` & `Tet10 < 3%`. |
| `v3.39.0` | 2026-12-31 | **HiDeNN 5대 핵심 업그레이드 (`p`-Multigrid · 1D 분리형 `B-bar` · `n≥2` & 재료 인식 패치 클리핑 · `Tet10`/`Hex8 Q1M6/B-bar` `r`-Adaptivity · 행렬-프리 일관질량/좌굴) + 해석적 1D MLS 도함수** | ① **1D 해석적 MLS 도함수 & 패치 클리핑 (`chidenn_1d_basis.py`)**: `_cubic_bspline_deriv` + `_mls_1d_weights_and_deriv` 도입(FD 및 무조건 `1e-13` 리지 제거 → `cond > 1e12` 조건부 정칙화), `active_elem_mask` 연속 활성 구간 패치 클리핑, `Me_1pt/De_1pt/Se_1pt` 1점 감차행렬 사전 계산. ② **`n≥2` 활성화 · 분리형 `B-bar` · 행렬-프리 `M`/`K_G` (`chidenn_td_solver.py`)**: `use_chidenn=True` 임계를 `n≥3→n≥2`로 완화, `reduced_volumetric=False` 기본(2μ 3점 + λ 1점 분리, `SeparatedOperator3D` `c11_terms/lam_terms/mu_terms` 및 PCG/순수 PGD-ALS 양쪽 연동), `material_aware_mask=None` 기본(`solid-void` 계면 로컬 SPD `H8/B-bar/Q1M6` 전환), `matvec_M`(일관질량 `Mx⊗My⊗Mz`) 및 `matvec_KG`(8-GP 행렬-프리 기하강성) 신설. ③ **`p`-Multigrid (`gmg_preconditioner.py`)**: `GeometricMultigridPreconditioner3D` 내 `is_p_multigrid` 래퍼(`p=2 C-HiDeNN` 전/후평활 → `p=1 H8 GMG` Galerkin/V&W-Cycle/Warp/PyPARDISO 최하위 직접해). ④ **`r`-Adaptivity 확장 (`hidenn_fem_solver.py`)**: JAX FP64 `compute_node_coordinate_sensitivity`에 `tet10`(4-GP Hammer-Stroud), `hex8 (b_bar)`, `hex8 (q1m6)`(9-DOF 정적 응축 포함) 지원 및 `rebuild_stiffness_from_coords` 정식화 분기 수정. ⑤ **일관질량·행렬-프리 좌굴 연동 (`buckling_solver.py`, `studio_analysis.py`, `__init__.py`)**: `solve_linear_buckling_chidenn`(`0 B 3D K / K_G`, 단일 `p`-Multigrid 재사용) 신설 및 export, `dyn_td_modal` `use_chidenn=True` 시 `td.matvec_M` 정규화 적용. ⑥ **신규 테스트 (`tests/test_hidenn_v339_upgrades.py`, 4건)**: `n=2`·재료 인식 패치 SPD/RBM, `p`-Multigrid 대칭/반복 절감·`ν=0.499` 분리형 `B-bar`, `tet10/b_bar/q1m6` `dC/dX` FD 대조, `matvec_M`/`matvec_KG`/Euler 좌굴 검증. | **`288 passed, 4 deselected in 367.08s`** (`43`개 모듈, 신규 `4 passed`), `ruff 0`, `BOM_FILES: 0`. **실측**: 1D 기저 `POU=0.0`, `∑dφ=1.39e-17`, `Se row-sum=3.30e-17`, `MA_RBM=5.573e-15`; `12×2×2 L/h=10` `-5.29% → -1.83% (25it)`; `12×3×3 p`-Multigrid **`BJ 188it (0.461s) → V 36it (1.384s, 5.2×↓) / W 36it (1.326s)`**, `sym=1.29e-12`; `ν=0.499 10×3×3` `PCG -24.63% (미수렴) → B-bar 0.56625 mm (-1.79%, 300it, res=1.69e-6)`, `TD B-bar 0.43814 (8m) / 0.56290 mm (-2.37%, 12m)`; `dC/dX FD`: `b_bar 2.67e-8`, `q1m6 4.95e-8`, `tet10 3.24e-8`; 행렬-프리 Euler 좌굴 `λ₁=3.23031 vs 3.19848 (+0.995%, k_mem=0.0, res=9.93e-9, 53.96s)`. |
