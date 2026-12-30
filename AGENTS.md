# AGENTS.md — Antigravity / Local AI Coding Agent Operating Rules

본 저장소에서 작업하는 모든 AI 코딩 에이전트(Antigravity 등)는 코드 작성·수정·테스트 전 반드시 `docs/MASTER_PLAN_PRD_TDD.md` (`v3.39.0`, 설계 기준선 `v1.5.0`)와 아래 규칙을 준수해야 합니다.

## 1. 최우선 실행 목표 (MVP-1 Vertical Slice)
1. Windows 10/11 네이티브 + `uv` 환경에서 `device: "cpu" | "cuda" | "auto"` 전환이 동작해야 합니다.
2. `S01` (정적 3D Cantilever, `examples/stage1_static/s01_3d_cantilever_scaling.py`) → `D03` (로봇 프레임 `data/profiles/*.csv` 5종(70 kgf 보행·주행·착지) 각각에 대한 MBD + 정적 피크 vs 동적 ESL 실증 및 결과 검증, `examples/stage2_dynamic/d03_robot_frame_mbd_proof.py`)을 **Kratos Multiphysics `10.4.4` 독립 검증**까지 끝까지 관통시키는 것이 최우선입니다.
3. 기능 구현·변경·개선 완료 시 `docs/MASTER_PLAN_PRD_TDD.md` 8장(기능 상태 보드 & 변경 이력 로그)을 반드시 함께 갱신하세요.

## 2. CPU-Only 개발 환경 및 GPU 코드 유지 원칙
- **GPU 부재 시 중단 금지**: 현재 로컬 PC에 NVIDIA GPU/CUDA가 없더라도 개발·리팩토링·검증을 중단하지 마세요.
- **이중 백엔드 코드 생략 금지**: `device: "cpu" | "cuda" | "auto"` 경로와 NVIDIA Warp CUDA/CPU 커널 코드는 생략하지 말고 모두 정상 구현하세요.
- **CPU 기준 테스트·벤치마크 실행**: GPU가 감지되지 않으면 `configs/windows_cpu_fallback.yaml` 및 `device="cpu"`로 전환하여 모든 단위 테스트(`uv run pytest -m "not cuda"`)와 `S01`·`D03` 검증 예제를 실행합니다.
- **CUDA 테스트 마킹 유지**: GPU 전용 테스트는 `@pytest.mark.cuda`로 분리하여, 추후 GPU 장비로 이동했을 때 수정 없이 즉시 검증할 수 있게 유지하세요.

## 3. 절대 금지 사항 (Hard Anti-Patterns)
- **모킹(Mocking) / 가짜 수치 금지**: 솔버를 호출하지 않고 하드코딩·추정 공식으로 응력/처짐/고유진동수/안전율을 출력하지 마세요.
- **저랭크 `-TD` 단독 최종 인증 금지**: `C-HiDeNN-TD`는 기본 `rank_rho >= 12`, `n_modes >= 12`를 유지하고, 최종 형상은 반드시 Kratos `10.4.4` (또는 Full 3D FEM) 검증 게이트를 통과해야 합니다.
- **Zero-Shot NN 단독 출력 금지**: NN/INN 출력은 Warm-Start 초기해(`rho_0`)로만 사용하고 물리 반복 최적화를 생략하지 마세요.
- **점(Scatter) 3D 시각화 금지**: 모든 3D 위상·응력 플롯은 `visualization/solid_voxel_plot.py`의 노출면 솔리드 육면체 블럭(`Poly3DCollection`) 또는 VTK/PyVista를 사용하세요.
- **POSIX 전용 코드 금지**: `/tmp`, `fork`, bash 전용 명령어를 하드코딩하지 말고 `pathlib`, `tempfile` 등 Windows 네이티브 호환 API만 사용하세요.

## 4. 수치 정밀도 및 물리 계약 (Numerical & Physics Contracts)
- **FP64 기본 강제**: 1D C-HiDeNN 조립, 비음수 HALS CP 분해, 고유치 해석, 선형 풀이, `NLopt` 민감도 전달은 `np.float64` / `wp.float64`를 사용합니다.
- **1D C-HiDeNN 경계 완전성**: 양 끝단(`x=0, L`)에서 단순 Kronecker-delta 절단 대신 3-절점 MLS 패치를 유지해야 합니다 (`tests/test_chidenn_kronecker_equiv.py` 통과 필수).
- **비음수 CP 분해**: `nonneg_cp_hals.py`의 `fx, fy, fz >= 0` + `E_min` rank-0 바닥 항으로 $\mathbf{K}(\rho) \succ 0$를 보장합니다.
- **OptiStruct 공정 제약 상호배타**: `Single/Split/Radial Draw`, `Extrusion`, `AM Overhang`은 동일 설계영역에 1개만 허용하며 `Symmetry` 및 `MINDIM/MAXDIM`과 조합 가능합니다 (`config.py` 검증 통과 필수).
- **솔버 표준명 & 기준 테스트**: `DesignProblem.solve()`의 `solver_mode` 표준 이름은 `"auto"`, `"fem_3d"`, `"hidenn_td"` (`v3.29.0` 1D 모드 캐시·BLAS·CP/PGD Warm-Start 적용: `≥42k DoF` 대형 정형 3D 탄성 `0.40s/1.5 MB` 고속·초저메모리, 급경계 `0/1` TO는 Kratos `10.4.4` 게이트 필수), `"hidenn_pcg"`이며 구 별칭(`"c_hidenn_td"`, `"hybrid_pgd_pcg"`)은 자동 매핑되고 정규화 결과는 `result.metadata["effective_solver"]`에 기록됩니다. `use_itd_bc=True`(`+ITD` 강제 BC, `0.0` 누설), `use_pc_rb=True`(`+PC+RB`: Predict-Correct + On-the-Fly Deflated RB, 구 별칭 `use_rb_recycle` 하위 호환), `DesignProblem.from_surface_mesh()`(외부 CAD/STL + 서브-셀), `predict_and_correct_pcg`(`+PC`, 구 `Track D`), `fit_greedy_rb`(`+RB`, 구 `Track E`), Stage 0 6대 안전 라우터(`metadata["router_advisories"]`, `len(audit_checks)==5` 유지)를 지원합니다. `dynamic_method`는 `"esl"`, `"modal_adjoint"`, `"direct_adjoint"`를 지원합니다. `solve_hybrid_pgd_pcg` 및 `solve_itd_blended_pcg`는 선택형 `preconditioner="block_jacobi"|"gmg"` (`GeometricMultigridPreconditioner3D` — Level 0 무-`edofs`·무-`atomic_add` Warp Node-Centric Gather + Level 1+ Galerkin $P^T K P$ + `V/W-Cycle` + 최하위 `PyPARDISO` + Device-Resident 버퍼 + `v3.39.0` `p`-Multigrid `p=2 C-HiDeNN → p=1 H8 GMG`, 전략서 [`docs/WARP_PYFANTOM_MEMORY_STRATEGY.md`](docs/WARP_PYFANTOM_MEMORY_STRATEGY.md), GPU 로드맵 [`docs/GPU_GMG_PORTING_GUIDE.md`](docs/GPU_GMG_PORTING_GUIDE.md))를 지원하며, `CHiDeNNTDSolver3D`는 `n>=2` 얇은 축 패치 활성화·해석적 1D MLS 도함수·선택형 `reduced_volumetric=True`(1D 분리형 `B-bar`)·`material_aware_mask`(재료 인식 패치 클리핑)·행렬-프리 `matvec_M`/`matvec_KG` 및 `solve_linear_buckling_chidenn`(`0 B 3D K/K_G`)을 지원하고, `HiDeNNFEMSolver3D`는 `tet10`/`hex8 (b_bar, q1m6)` JAX FP64 `r`-adaptivity(`dC/dX`)를 지원합니다. `DesignProblem.solve()`는 **`preconditioner="auto"|"block_jacobi"|"gmg"`**, **`use_itd_bc: bool | None = None`**(`resolve_smart_solver_plan` **이원 Smart Auto-Router**: CPU `PyPARDISO` ON **`50,000 DoF`**, `SuperLU`/CUDA **`6,000 DoF`**, 진성 `0 B 3D K` 행렬-프리 `f1_hz`, `S05_LARGE_SMOOTH_TD`) 및 통합 직접해 래퍼 `factorize_sparse`(`PyPARDISO mtype=2/-2/11` → `SciPy splu` 자동 폴백)를 기본 제공합니다. 회귀 기준선은 전체 `43`개 테스트 모듈 **`288` passed (`4` CUDA deselected)**, 오프라인 포털 **`60 HTML`**, Studio **`v4.7`** 프리셋 **`14종 (M01~M14)` + 실제 곡면 CAD(`data/cad/`) 해석 전용 `5종 (A01~A05)`** (`gmsh` 오픈소스 **Tet10 2차 / Tet4 1차** / ITD 서브셀 헥사 / 0-1 복셀 4-메쉬 교차 비교 · **Hex8 Q1M6/B-bar 잠김 해소** · **3D 선형 좌굴 해석 `K+λK_G=0`** · 4-GP/8-GP 가우스점 최대 응력 · Mode-Acceleration 정적 잔차 보정 · TO `0/1` Kratos 자동 검증 배지 · ASME 3단계 메쉬 수렴성 체크 · 3D 변형량 스케일링 & 원형 고스트 · 추천 솔버 우클릭 컨텍스트 메뉴 수동 적용 & 상시 활성 솔버 바), 및 전 저장소 `ruff check src tests examples app` `0` errors입니다.

## 5. 표준 검증 명령어
```powershell
# CPU 환경 기본 검증 (GPU 없는 로컬 PC 기본 실행)
uv run pytest -m "not cuda"

# Kratos 제외 빠른 단위 테스트
uv run pytest -m "not kratos and not cuda"

# Kratos 10.4.4 통합 테스트 및 린트
uv run pytest -m kratos
uv run ruff check src tests examples
```
