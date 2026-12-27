# WHT-HTO (`v3.0.0` · 문서 기준 `v3.31.0`)

다물체 동역학(MBD: MuJoCo 등) 기반 로봇 프레임의 **초고속 3D 정적·동적 위상최적화(Static & Dynamic Topology Optimization)** 프레임워크 및 경량 3D CAE 웹 워크벤치입니다.
무설정 **Smart Auto-Router (`solver_mode="auto"`, `preconditioner="auto"`, `use_itd_bc=None`)**, **Intel MKL `PyPARDISO (mtype=2/-2/11)` 통합 직접해 래퍼(`factorize_sparse` → `SciPy splu` 자동 폴백)**, **Matrix-Free 3D GMG V-cycle + NVIDIA Warp CPU/CUDA 커널(`GMGConfig`)**, **옵션 레이어 `+PC` / `+RB` (`use_pc_rb=True`, 구 `use_rb_recycle` 하위 호환) / `+ITD` (`0.0` BC 누설)**, **정확 그래프 컬러링 `+ITD` 순수 PGD-ALS (`solve_itd_pure_pgd_als`)**, **외부 CAD/STL/OBJ 업로드 → 서브-셀 자동 복셀화 (`DesignProblem.from_surface_mesh`, Studio `POST /api/cad/upload`)**, **Stage 0 6대 안전 라우터 (`R01~R06`)**, **3축 C-HiDeNN 합성곱 패치 민감도(`use_chidenn=True`, `< 1e-12`)**, **실시간 Kratos Multiphysics `10.4.4` 단독 최적화·과도 감사**, **Free-Free Inertia Relief**, **확장 제조 공정 제약(`3-pln-xyz`/`cyclic`/`split_draw`/`radial_draw`/`MINDIM`/`MAXDIM`)**, **비정형 Tet4/Hex8 메시 로더**, **이중 원통 허브 로봇 링크 빌더(`DesignProblem.from_robot_hub_link`)**, **전역 `pasteljet` 컬러맵**, 그리고 **59종 예제(`QS` + `H01~H17` + `P01~P12` + `S01~S15` + `D01~D07` + `T01~T06` + `RB_TO`) 오프라인 HTML 해설 포털(총 60개 HTML)**을 통합합니다.

> **내부 단위계 고정**: 모든 내부 솔버는 **`mm - N - s - MPa - tonne`** 단위를 사용합니다. 사용자 입력 밀도(`density_kg_m3`)는 자동 환산(`×1e-12 tonne/mm³`)되며, MuJoCo SI CSV는 `input_units="mujoco_si"` 경계 변환을 지원합니다.

---

## 1. Windows 네이티브 빠른 시작 (`uv` 기준)

> **Python 버전 권장**: **Python 3.12** 권장(`.python-version`에 `3.12` 고정, `>=3.11,<3.14` 지원). `KratosMultiphysics 10.4.4` 공식 Windows 휠(`win_amd64`)이 `3.11~3.13`을 지원하며 `3.14` 휠은 제공되지 않습니다.

```powershell
# 1. 가상환경 생성 및 기본 패키지 + 웹 앱 + 개발 도구 설치
uv venv --python 3.12
uv sync --extra app --extra dev

# (선택) Kratos Multiphysics 10.4.4 교차검증 + Intel MKL PyPARDISO (mtype=2/-2/11) 포함 설치
uv sync --extra app --extra kratos --extra pardiso --extra dev

# 2. 환경 진단 확인 (Python, CPU/GPU 백엔드, Kratos/PyPARDISO 가용성, 프리셋 14종 M01~M14 + 외부 CAD 업로드)
uv run wht-hto-info

# 3. CPU 전용 빠른 단위 테스트 실행 (GPU/Kratos 없는 PC에서도 100% 통과)
uv run pytest -m "not kratos and not cuda"

# (선택) Kratos 10.4.4 통합 포함 전체 검증 (현재 248 passed, 4 CUDA deselected / 38개 모듈 · 60 HTML 포털 · 14 프리셋 M01~M14 · v3.31.0 심층 코드리뷰 수정 & Studio/60 HTML 현행화 · v3.29.0 hidenn_td 공정 재벤치마크(121k DoF 0.40s/1.5 MB) · Phase W1 Hybrid-GMG · Adaptive Solver Advisor · PyPARDISO + Smart Auto-Router · +PC/+RB/+ITD · 13-Track · Studio Track 비교기)
uv run pytest -m "not cuda"

# 4. 고수준 Python 라이브러리 API 퀵스타트 실행
uv run python examples/quickstart_high_level_api.py

# 5. 전 59종 예제 오프라인 HTML 해설 포털 재생성 (outputs/index.html, 총 60개 HTML)
uv run python examples/benchmark_guides.py

# 6. WHT-HTO Studio v4.0 All-in-One 3D CAE 웹 워크벤치 실행 (브라우저에서 http://127.0.0.1:8000 열기)
#    (📊 검증 포털 /portal 60 HTML · Track 비교기 · #preconditioner/#itdBcMode · direct_adjoint · 라이브 +PC/+RB 스윕 · Outer×Inner ESL)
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

# (B) 무설정 이원 Smart Auto-Router 최적화 (권장 기본: solver_mode="auto", preconditioner="auto", use_itd_bc=None)
#     → CPU PyPARDISO ON <50k DoF / SuperLU·CUDA <6k DoF / Multi-RHS / NLopt / Beyond-ESL / Free-Free: fem_3d (PyPARDISO mtype=2 → SuperLU)
#     → 이상 구간: hidenn_pcg + +PC+RB (진성 0 B 3D K, assemble_K 0회, 6~18× 메모리 절감, IoU 100%)
#     → ≥16k CPU / ≥10k CUDA 짝수 격자: 공유 GMG O(N) 자동 활성화; ≥42k DoF 시 S05 hidenn_td 단일 탄성 팁 제공
#     → CAD 서브셀 / 비평면 롤러 / SPCD: +ITD SDF 블렌딩 자동 활성화 (0.0 BC 누설)
res = problem.solve(vol_frac=0.35, n_iter=10, aggregation="ks_minmax")
print(res.summary(), res.metadata["effective_solver"], res.metadata["direct_backend"])
print(res.metadata["router_decision"]["reason"])
for tip in res.metadata["smart_suggestions"]:
    print(f"  [TIP {tip['code']}] {tip['title']}: {tip['message']}")

# (C) 정하중 vs 동하중 비교 & Pareto 체적비 스윕
shank = DesignProblem.from_preset("M05").add_loadcase(dyn_case)
cmp = shank.compare_static_vs_dynamic(dyn_case, vol_frac=0.35, n_iter=8)
pareto = shank.pareto_sweep(vol_fracs=[0.25, 0.35, 0.45], n_iter=6)

# (D) ParaView VTK, STL, Kratos 10.4.4 케이스, JSON 리포트, 3D 솔리드 PNG 내보내기
res.export_vtk("out/design.vtk")
res.export_stl("out/design.stl")
res.export_kratos_case("out/kratos_case")
res.export_report_json("out/report.json")
res.plot_3d(save_path="out/design_3d.png")

# (E) v3.26.0 확장 API (PyPARDISO 직접해 · GMG 전처리기 · CAD/STL +ITD · Smart Router)
from wht_hto import (
    GMGConfig,
    factorize_sparse,
    resolve_smart_solver_plan,
    run_kratos_only_case,
    run_full_transient_audit,
    solve_inertia_relief_static,
    ParametricTOSurrogate,
)

# 외부 STL/OBJ -> 서브-셀 복셀화 + +ITD 자동 감지 (0.0 BC 누설)
cad_prob = DesignProblem.from_surface_mesh("part.stl", nx=24, ny=8, nz=10)
cad_res = cad_prob.solve(vol_frac=0.40, n_iter=16, use_itd_bc=None)

# PyPARDISO 통합 직접해 (mtype=2 SPD / -2 symmetric_indefinite / 11 nonsymmetric -> splu 자동 폴백)
with factorize_sparse(K_ff, matrix_type="spd") as fac:
    u_ff = fac.solve(f_ff)

# 구 별칭 자동 호환: c_hidenn_td -> hidenn_td, hybrid_pgd_pcg -> hidenn_pcg, use_rb_recycle -> use_pc_rb
```

### 2.1 솔버 선택 빠른 가이드 (`auto` 1줄 + 수동 3축 치트시트)

내부 옵션이 많아 보이지만 **평소에는 아무 옵션도 주지 않는 `auto` 1줄만 쓰면 됩니다.** (`auto`는 항상 정확해 `IoU 100% · ΔC 0.00%`만 선택합니다.)

```python
# 1) 기본 권장: 고민 없이 auto (문제 크기·제약·하드웨어에 맞춰 자동 선택)
res = prob.solve(vol_frac=0.35, n_iter=20)

# 2) 실행 전 속도·정확도·메모리 추천 근거표가 궁금할 때
advice = prob.recommend_solvers()
print(advice.format_table())
res = prob.solve(vol_frac=0.35, n_iter=20, **advice.top_ready.solve_kwargs)
```

수동 선택이 꼭 필요할 때만 **3개 축**을 순서대로 고르면 됩니다.
- **축 ① 엔진 (`solver_mode`)**: `"auto"`(기본) · `"fem_3d"`(직접해 기준선) · `"hidenn_pcg"`(대형 급경계 `0/1` TO 주력, `0 B 3D K`, `IoU 100%`) · `"hidenn_td"`(`≥42k` 대형 정형 3D 초저메모리·고속 탄성 `0.40s/1.5 MB` / 연구, 급경계 `0/1` TO는 Kratos 검증 필수)
- **축 ② 전처리기 (`preconditioner`)** *(`hidenn_pcg` 전용)*: `"auto"`(기본) · `"block_jacobi"`(중형/홀수축/최소 메모리) · `"gmg"`(`pyFANTOM` 흡수 Hybrid-GMG: 기본 `galerkin + v + PyPARDISO`)
- **축 ③ 옵션 레이어 (`use_pc_rb`, `use_itd_bc`)**: `use_pc_rb`(PCG 가속, `auto` 시 자동 ON) · `use_itd_bc`(`None`=CAD/롤러/SPCD 자동, `True`=`0.0` 누설 강제)

| 원하는 상황 | 그대로 붙여넣는 호출 예시 |
| :--- | :--- |
| **일반 기본 (고민 없음)** | `prob.solve(vol_frac=0.35, n_iter=20)` |
| **정답 기준선 / 소형·다중하중 직접해** | `prob.solve(..., solver_mode="fem_3d")` |
| **중형·홀수축·초저메모리 PCG** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="block_jacobi", use_pc_rb=True)` |
| **대형·급경계 `0/1` Hybrid-GMG (CPU 권장)** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", use_pc_rb=True)` |
| **극고대비·GPU용 `W-Cycle` + Warp Gather** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", use_pc_rb=True, gmg_config=GMGConfig(coarse_operator="galerkin", cycle="w", use_warp_kernels=True, device="auto"))` |
| **극저메모리 GMG (Level 1+ CSR 제거)** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="gmg", gmg_config=GMGConfig(coarse_operator="arithmetic", cycle="v"))` |
| **외부 CAD/롤러 `+ITD` (`0.0` 누설) 강제** | `prob.solve(..., solver_mode="hidenn_pcg", preconditioner="auto", use_itd_bc=True, use_pc_rb=True)` |
| **대형 정형 3D(`≥42k DoF`) 고속·초저메모리 탄성 / 순수 1D 분리 연구** | `prob.solve(..., solver_mode="hidenn_td", pgd_preset="balanced")` *(급경계 `0/1` TO는 최종 Kratos 검증 필수)* |

> **Studio UI**에는 `솔버 모드` · `전처리기` · `+ITD` · `+PC/+RB` 4개만 노출되어 있으며, `gmg`를 선택하면 기본 `galerkin + v + PyPARDISO`로 자동 동작합니다.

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

## 4. 전 계층 검증 벤치마크 & 오프라인 HTML 포털 (`v3.31.0`)

`outputs/index.html`에서 **`QS` + Stage 0(`H01~H17`) + Stage P(`P01~P12`) + Stage 1(`S01~S15`) + Stage 2(`D01~D07`) + Stage T(`T01~T06`) + 통일 13-Track 종합 비교(`RB_TO`)** 전 **59종 예제**의 3D 솔리드 대시보드 PNG(`pasteljet`, 3D 실제 축 길이비)와 한국어 해설 HTML(**총 60개 HTML**)을 오프라인으로 열람할 수 있습니다.

- **Stage 0 FE·TO 추론 검증 (`examples/stage0_hidenn_inference/`)**: `H01~H17` (`+PC`, `+RB`, `H17` 3계층 Deflated RB-TO `PCG -48.0% / 1.46× vs LU / IoU 100%`, Dual-Gate 주력 `Go 14 · Cond 3 · No-Go 0`).
- **Stage P 기구설계 파라메트릭 DOE·최적화 (`examples/stage_p_mechanical_doe_opt/`)**: `P01~P12` (치수·모핑·하중·재료 4대 축, `12/12` 최종 FEM 제약 `PASS`).
- **Stage 1 정적 벤치마크 (`examples/stage1_static/`)**: `S01~S05`, 6종 솔버 비교 `S06~S08`, 이중 원통 허브 `S09`, 고해상도 3-Way `S10~S15` (`M09~M14`, `13k~17k DoF`, `Track A+PC+RB+ITD` `1.33~4.30×`, `IoU 100.0%`).
- **Stage 2 동적 벤치마크 (`examples/stage2_dynamic/`)**: `D01` 고유진동수/FRF, `D02` 충격파 Outer ESL, `D03` 70 kgf 5종(`10/10 OK`), `D04` 다중 동작 Warm-Start(`2.88×`), `D05` Beyond-ESL Modal Adjoint(`4/4 OK`), `D06` Space-Time PGD/CMS(`64.2×` 압축), `D07` 허브 3-Way(`3/3 OK`).
- **Stage T & 통일 13-Track 종합 (`examples/stage_t_parametric_to_transfer/`)**: `T01~T06` 하중·고정부 변화 전이(`Warm+PC+RB+ITD` `Go 2 · Cond 3 · No-Go 1`), `cold_rb_to_vs_fem_guide.html` (`13-Track × 4쿼리` 원 논문 매핑 · `TD-Bal/High48+ITD` · **`v3.29.0 hidenn_td` `4k~121k DoF` & `24×8×10` TO 공정 재벤치마크 Table 6**).

---

## 5. 핵심 문서
- `docs/MASTER_PLAN_PRD_TDD.md` — 통합 마스터플랜 · PRD · TDD · 이원 Smart Auto-Router 매트릭스 · 플로우차트 · 사용자 치트시트 · 변경이력 대장 (`v3.31.0`)
- `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` — Warp + `pyFANTOM` 초저메모리 통합 전략 · Phase W1 실측 · `v3.29.0/v3.30.0` 2-Regime 비교 (`v3.30.0`, `Phase W1 Done / W2~W4`)
- `docs/GPU_GMG_PORTING_GUIDE.md` — Hybrid Matrix-Free 3D GMG + NVIDIA Warp CUDA 포팅 가이드 (`v3.30.0`)
- `docs/BEYOND_ESL_THEORY_AND_DEV_PLAN.md` — Beyond-ESL 차세대 동적 수반 최적화 이론적 배경 및 Phase 5A~5C 코드 개발 상세 계획
- `dev_log/plan_kratos_dynamic_option_20261223.md` — Kratos-native 동적 옵션(`solver_mode="kratos_only"`, `dynamic_method="kratos_implicit"`) Phase K 상세 계획
- `docs/ADR/` — 핵심 아키텍처 결정 기록 (`ADR-001` 이중 백엔드/FP64/단위계, `ADR-002` 하이브리드/솔버 표준명, `ADR-003` 2-Stage Beyond-ESL)
- `docs/master_plan_infographic.png` — WHT-HTO 4-Layer 전체 아키텍처 인포그래픽
- `outputs/index.html` — 전 59종 벤치마크 오프라인 HTML 해설 포털 (총 60개 HTML)
- `AGENTS.md` — 로컬 AI 코딩 에이전트(Antigravity) 전용 개발 규칙 (CPU 테스트 / GPU 이중 백엔드 유지 원칙 포함)
- `docs/LITERATURE_AUDIT.md` — 이론별 참고 문헌 및 핵심 수식 정리
- `dev_log/` — 일자별 대화·구현·검증 이력 백업 로그
