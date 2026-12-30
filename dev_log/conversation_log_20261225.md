# WHT-HTO 누적 지식 및 작업 로그 (`2026-12-25`)

> 이전 이력: [`conversation_log_20261220.md`](conversation_log_20261220.md) (Turn 1~39)

## Turn 40 (2026-12-25) — `normalize_loadcases` · `mma_obj_scale` 실측 검증 및 UI/문서 정정

### 핵심 질문 및 누적 지식

1. **`normalize_loadcases`는 정해석에서도 필요한가?**
   - **단일 정하중(`len == 1`)**: 불필요 (내부적으로 이미 $C / C_0$ 정규화 수행).
   - **정하중 멀티 로드케이스(`len >= 2`)**: **매우 필요함.** 컴플라이언스가 $F^2$에 비례하므로, 굽힘/비틀림 혼합·하중 크기 10배 이상 차이·`Force + SPCD` 혼합 시 큰 하중만 목적함수/민감도를 지배하는 문제를 방지.
   - 주의: 활성화 시 가중치 `weight`의 의미가 "절대 에너지 기여도" → "초기 대비 상대 컴플라이언스 기여도"로 변경됨.

2. **`mma_obj_scale` "10~100 권장" 근거 및 기본값 `1.0` 유지 결정**
   - 출처: Svanberg (2002) / DTU `mmasub.m` 등 고전 MATLAB MMA 구현에서 대규모 변수($n \sim 10^4+$)의 민감도 과소를 막기 위해 `f0val ∈ [1, 100]`을 쓰던 일반 관행.
   - **WHT-HTO 실측 결과** (`NLopt LD_MMA` / `LD_CCSAQ`, 25 evals, $C/C_0$ 정규화 적용 상태):

     | 메시 / 옵티마이저 | `scale=1.0` ($C_f$ / $M_{nd}$) | `scale=10.0` | `scale=100.0` |
     |---|---|---|---|
     | `8×3×3` / `nlopt_mma` | **376.09** / 68.8% | 390.35 / 70.0% | 417.73 / 72.2% |
     | `8×3×3` / `nlopt_ccsaq` | **433.02** / 72.0% | 485.77 / 76.1% | 521.64 / 79.5% |
     | `20×5×8` / `nlopt_mma` | **46.02** / 53.0% | 49.81 / 56.1% | 54.62 / 59.4% |
     | `20×5×8` / `nlopt_ccsaq` | 56.04 / 57.3% | **37.17** / 37.5% | 60.82 / 57.6% |

   - 결론: `NLopt`은 적응형 페널티·상대 허용오차를 쓰고 이미 $C/C_0 \sim O(1)$로 정규화되어 있으므로 `10~100`이 일관된 이득이 없음. **기본값 `1.0` 유지 확정.**

### 반영 파일
- `app/static/index.html`: `"10~100 권장 (대규모 메시)"` → `"기본 1.0 (C/C₀로 이미 정규화됨)"`, `normalize_loadcases` 정·동하중 멀티 적용 안내 추가.
- `src/wht_hto/api.py`: `mma_obj_scale` 독스트링 실측 근거로 정정.
- `docs/MASTER_PLAN_PRD_TDD.md`: **`v3.6.1`** 헤더 및 §8.2 변경 이력 행 추가.


## Turn 41 (2026-12-25) — Stage 0 HiDeNN/C-HiDeNN-TD/INN-TD FE 추론 검증 10대 벤치마크(`H01~H10`) 계획 수립

### 수행 내용
- `HiDeNN Inference Plan Architect (Neon)` 서브에이전트로 실제 솔버 8종 코드 인스펙션 기반 Gap Analysis 및 정밀 계획 수립.
- 상세 계획서 작성: `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md`
  - **핵심 Gap**: `chidenn_1d_basis.py`의 `eval_chidenn_1d_weights` 부재, `rom_inn_surrogate.py`의 Data-Driven 전용/전역 Lagrange(Runge·OOD)·잔차 게이트 부재, 4D A Priori Parametric C-HiDeNN-TD 부재, `hidenn_fem_solver.py` `r`-adaptivity 루프 부재 등.
  - **10대 벤치마크(`H01~H10`)**: Data-Free 6종(`H01` 패치/Timoshenko 56k DoF, `H02` 고대비·$\nabla_\rho C$ 민감도, `H03` 비평면 BC/L-Bracket 응력, `H04` 비정형 홀/$r$-adapt, `H05` 3D 고유치·MAC, `H06` 과도/착지 4D Space-Time PGD) + 1D 매개변수 사전학습→온라인 추론 4종(`H07` 물성 $\nu$/$\alpha$, `H08` 형상/모핑 $s_x$/$\xi_m$, `H09` 하중위치/각도·FRF $\omega/\omega_1$, `H10` TO 루프 누적·Warm-Start vs Zero-Shot).
  - **공정 비교**: Track A(Data-Driven 1D C-HiDeNN `INN-TD`) vs Track B(Data-Free 4D A Priori Parametric C-HiDeNN-TD), ID/OOD 누수 방지, 물리 잔차 PCG 보정, $N_{\text{be}}$ 손익분기.
  - **정량 Exit Gate**: Go / Conditional-Go / No-Go 합격선 및 `Phase H0~H3` 로드맵.
- `docs/MASTER_PLAN_PRD_TDD.md` 반영: **`v3.8.0`** (`FR-16`, §4.5 `Stage 0`, §5 구조, §6 `Phase H0~H3`, §8.1 `F-18 Planned`, §8.2 누적 행).


## Turn 42 (2026-12-25) — 확장 `Track C~G` 4대 기준 평가 및 향후 고려 대상(`Deferred`) 기록

### 결정 사항
- 1차 `Stage 0` 구현·검증은 **원 논문 순수 축**(`Track A`: 국부 1D C-HiDeNN `INN-TD`, `Track B`: 4D A Priori `Parametric C-HiDeNN-TD`)으로 진행.
- 외부·독자 결합 5종(`Track C` Predict-and-Correct `+hidenn_pcg`, `Track D` Residual-Driven Greedy RB, `Track E` Hermite/Sobolev, `Track F` Multi-Fidelity, `Track G` Craig-Bampton CMS)은 **가치·타당성·논리성·가능성** 4대 기준으로 평가하여 향후 고려 대상으로 기록하고 추후 구현.
- 원 논문 자체 핵심이나 미포함된 **1D 파라미터 매듭 $r$-adaptivity** 및 **Tucker 코어 텐서**도 참고로 명시.

### 반영 파일
- `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md` (§3.3 신설)
- `docs/MASTER_PLAN_PRD_TDD.md` (**`v3.8.1`** 헤더, §4.5 `Stage 0` 확장 Track 표, §8.1 `F-18`, §8.2 누적 행)


## Turn 43 (2026-12-25) — Stage 0 최종 직교 체계 확정 (`Track FEM` / `Track A` / `Track A+ITD` / `Track B` / `Track B+ITD` / `Track C` / `Track C+ITD` & `Track D~H`)

### 확정 네이밍
- **`Track FEM`**: 전통 Full 3D FEM 정답 기준선 (`fem_3d` / `kratos_only`)
- **`Track A`** / **`Track A+ITD`** (Direct HiDeNN, 사전학습 0회): `Track A` = `hidenn_fem`(비정형 Body-fitted) · `hidenn_td`·`hidenn_pcg` / `Track A+ITD` = 단일 형상 `ITD` (`hidenn_td`·`hidenn_pcg` 대상; `hidenn_fem`은 이미 Body-fitted라 불필요)
- **`Track B`** / **`Track B+ITD`** (Data-Driven 1D 사전학습 `INN-TD`): Snapshot + POD + 국부 1D C-HiDeNN (형상 변경 시 동일 배경 격자 POD + OOD 경계 강제)
- **`Track C`** / **`Track C+ITD`** (Data-Free 1D 사전학습 `4D A Priori Parametric C-HiDeNN-TD`): 스냅샷 0회, $(x,y,z,\theta)$ 1D 교대 ALS + 곡면/홀 경계 강제
- **`Track D~H` (`Deferred`)**: `D` Predict-and-Correct · `E` Greedy RB · `F` Hermite/Sobolev · `G` Multi-Fidelity · `H` Craig-Bampton CMS

### 반영 파일
- `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md` (§3.0 매트릭스 신설, §3.1/§3.3 재정렬)
- `docs/MASTER_PLAN_PRD_TDD.md` (**`v3.8.2`** 헤더, §4.5, §8.1 `F-18`, §8.2 누적 행)


## Turn 44 (2026-12-25) — Stage 0 트랙 이름·기능 통합 기준표 확정 및 전 문서 명칭 일괄 정합화 (`v3.8.3`)

### 1. 1차 검증 축 통합 기준표 (7개 트랙: `Track FEM` · `Track A/A+ITD` · `Track B/B+ITD` · `Track C/C+ITD`)

| 트랙명 | 분류 (사전학습) | 핵심 기능 및 포함 솔버 | `+ITD` 역할 / 제약 | 적용 벤치마크 |
| :--- | :--- | :--- | :--- | :--- |
| **`Track FEM`** | 정답 기준선 *(Reference)* | 전통 Full 3D FEM (`fem_3d` / `kratos_only`, `Kratos 10.4.4` Eigenvalue·Bossak) | `N/A` (정답지) | `H01~H10` 전수 |
| **`Track A`** | Direct HiDeNN *(사전학습 0회, 기본)* | 비정형 Body-fitted `hidenn_fem` (`Tet4`/`Hex8` + JAX FP64 `dC/dX` $r$-adapt) · 직교 Matrix-Free `hidenn_td` / `hidenn_pcg` · 동적 `modal_1d_td` / `spacetime_pgd` | 기본 미사용 (`hidenn_fem`은 Body-fitted) | `H01~H06`, `H10` (`H07~H09` 대조선) |
| **`Track A+ITD`** | Direct HiDeNN + ITD *(사전학습 0회)* | `Track A` 직교 격자(`hidenn_td` / `hidenn_pcg`) + *Zhang et al. (2026)* SDF 블렌딩 ($\mathbf{u}=\mathbf{g}+\phi_{\text{SDF}}\mathbf{u}_{\text{TD}}$, $\phi|_{\Gamma_D}=0$) | 페널티·리메싱 없이 비평면·곡면·홀 BC 강제 (`hidenn_fem` 불필요) | `H03`, `H04` |
| **`Track B`** | Data-Driven 1D 사전학습 *(`INN-TD`, 기본)* | $\Theta_{\text{train}}$ 스냅샷 → SVD/POD → **국부 1D C-HiDeNN ($p=2, s=1$)** 보간 (전역 Lagrange 대조), `< 1 ms` 온라인 추론 | 기본 미사용 (비아핀 $\theta_x, \xi_m, \rho_0$ 강점) | `H07~H10` |
| **`Track B+ITD`** | Data-Driven 1D + ITD | 형상·홀 변화 문제에서 `Track B` + SDF 블렌딩 | 동일 고정 배경 격자 위 POD 스냅샷 수집·보간 + OOD 경계 강제 | `H04`(선택), `H08` |
| **`Track C`** | Data-Free 1D 사전학습 *(`4D A Priori`, 기본)* | 스냅샷 0회, 아핀 분해 4D $(x,y,z,\theta)$ 약형식 1D 교대 ALS ($X\to Y\to Z\to \Theta$) 사전 풀이 (`3D K` `0 B`) | 기본 미사용 (**아핀 $\nu, E_2/E_1, s_x, \omega/\omega_1$ 전용**; 비아핀 `N/A`) | `H07~H09` |
| **`Track C+ITD`** | Data-Free 1D + ITD | 스냅샷 0회 `Track C` + SDF 블렌딩 | 리메싱·스냅샷 없이 곡면·홀·아핀 형상 4D 사전학습·추론 | `H04`, `H08`($s_x$) |

### 2. 향후 고려 대상 확장 트랙 (5개, `Deferred` — 1차 원 논문 축 실측 후 착수)

| 트랙명 | 기능 요약 | 출처 / 성격 | 우선순위 |
| :--- | :--- | :--- | :--- |
| **`Track D`** | Predict-and-Correct (`Track B/C` 추론치 → `hidenn_pcg` 1~k회 잔차 보정) | WHT-HTO 독자 결합 | **1순위** (`H02/H03/H10` 한계 시) |
| **`Track E`** | Residual-Driven Weak-Greedy RB (물리 잔차 기반 1D 매듭 적응 추가) | 타 분야 결합(RBM) | **2순위** (`H07/H09` $N_{\text{be}}$ 미달 시) |
| **`Track F`** | Hermite / Sobolev 1D 보간 (`u + ∂u/∂θ` 동시 학습) | 타 분야 결합 | 3순위 (`H07/H08` 수렴 저조 시) |
| **`Track G`** | Multi-Fidelity 전이 (Coarse/$p=1$ → Fine/$p=2$) | 타 분야 결합 | 대격자 $T_{\text{offline}}$ 병목 시 |
| **`Track H`** | Craig-Bampton CMS 파라메트릭 (`dynamics/modal_cms.py`) | 고전 CAE 대조군 | `H05/H06/H09b` 기준선 필요 시 |

> *(원 논문 정합 참고: 고정 매듭 수의 **1D 파라미터 매듭 $r$-adaptivity** 및 **Tucker 코어 텐서**는 원 논문 자체 핵심 확장으로 순수 축 후속 비교 대상으로 유지.)*

### 3. 구 명칭 잔재 일괄 정합화 반영 파일 (`v3.8.3`)
- `dev_log/plan_hidenn_fem_inference_10benchmarks_20261225.md`: §2 `H01~H10` 트랙명, §3.0 7트랙 통합 기준표, §4 의사결정 트리, §5 `itd_sdf_blending.py` 및 `Phase H0~H2` 정합화.
- `docs/MASTER_PLAN_PRD_TDD.md`: **`v3.8.3`** 헤더, `FR-16`, §4.5 `H01~H10` 표 & 7트랙 통합 기준표, §5 `itd_sdf_blending.py`, §6 `Phase H0~H2`, §7 *Zhang et al. (2026)* ITD 문헌 행, §8.1 `F-18`, §8.2 누적 행 추가.
- `dev_log/conversation_log_20261225.md`: Turn 44 통합 기록.


## Turn 45 (2026-12-25) — Stage 0 (`H01~H10`, `F-18`) 구현·실측 완료 및 `28 HTML` 포털 확장 (`v3.9.0`)

### 1. 종합 스코어카드 (`outputs/stage0/stage0_scorecard.{md,json,png}`, Zero-Mocking 실측)
- 집계: **`Go = 4건` (`H01, H02, H03, H10`)**, **`Conditional-Go = 3건` (`H04, H08, H09`)**, **`No-Go = 3건` (`H05, H06, H07`)** (overall: `No-Go`, 정직 판정)

| ID | 벤치마크 | 비교 트랙 | Gate | 핵심 실측 수치 |
| :--- | :--- | :--- | :--- | :--- |
| `H01` | 3D 패치 & Timoshenko 스케일링 | Track FEM vs A | **Go** | 패치 `FEM 1.20e-16 / PCG p=1 3.05e-13 / p=2 3.39e-11`, `64×16×16` `47.94 MB vs 0 B`, Kratos `9.56e-12 / 3.24e-11` |
| `H02` | 고대비장 & SIMP 민감도 | Track FEM vs A | **Go** | `simp_oc15 pcg_c0`: `cos(∇ρC)=1.000000`, `rel_L2=0.000%`, `Spearman=0.99880`, Kratos `4.04e-13` |
| `H03` | 비평면 BC & L-Bracket SPCD | Track FEM vs A / A+ITD | **Go** | `Track A+ITD`: Half-MBB `u_L2=2.86e-10`, L-Bracket SPCD 반력 오차 `4.77e-11`, 누설 **`0.0e+00 mm`** |
| `H04` | 원형 홀 `r`-Adaptivity & ITD | Track A / A+ITD | **Conditional-Go** | Body-fitted Hex8 FD `8.84e-06`, 5스텝(`34.530→34.610`, `min detJ=1.99`); `A+ITD` 서브-셀 `10.11%` / 이진 `9.28%`, 누설 `0.0` |
| `H05` | 3D 고유치·모달 추론 | Track FEM vs A | **No-Go** | 균일 `24×6×6` `modal_1d_td (M=20)` `f1 err 0.157%`, 중복 모드 원시 MAC `0.4467`(대조 `modal_cms 0.002%/1.0000`); 허브 `f1 err 3.170%`, MAC `0.9999` |
| `H06` | 3D 과도 동역학 ST-PGD | Track FEM vs A | **No-Go** | `half_sine_15ms 4×8` 에너지 `7.277%`(피크 `0.301%`), `jump_landing_70kg 4×8` **`0.099%` (`Go`)**, 2,001스텝 압축 `13.3×` (`1.12 vs 14.88 MB`) |
| `H07` | 1D 재료/물성 사전학습 | Track B vs C | **No-Go** | `ν`: `Track B` ID `0.433% / OOD 2.03% / 46.5× / N_be=8 (Go)`, `Track C` 갤러킨 재투영 후 **`ID 0.466% / OOD 2.36% / 49.2× / N_be=60`**; 이종재료 `Track C ID 8.291%` |
| `H08` | 1D 형상/모핑 사전학습 | Track B/B+ITD vs C/C+ITD | **Conditional-Go** | `s_x`: `Track B` ID `0.136% / OOD 1.98% / N_be=8`, `Track C` ID `0.664% / OOD 1.38% / N_be=27`; `ξ_m B` `0.061% / 0.65%`; 홀 `B+ITD` `2.05%`·`B+ITD/C+ITD` 누설 `0.0` |
| `H09` | 1D 하중 위치 & 공진 FRF | Track B vs C | **Conditional-Go** | `θ_x B(C-HiDeNN)` ID `0.314% / OOD 8.927%`(vs Lagrange OOD `37.582%`); 공진 FRF `Track C 4D` **`0.84% / OOD 0.63%` (`Go`)** vs `B C-HiDeNN 14.96%` vs `Lagrange 342.75%` |
| `H10` | TO 루프 & Warm-Start 게이트 | Track FEM vs A / B | **Go** | `Track A pcg` `100.0% / 0.000% / 0.91s`, `td` `94.1% / 0.78% / 31.60s`, `Track B Warm+PCG(10)` `94.1% / 0.75% / 0.66s`, Kratos IoU `100.0%`; 대조 `Zero-Shot` `21.44%`(인증 금지) |

### 2. 핵심 수정 사항 및 검증 결과
- `parametric_chidenn_td.py`: 4D A Priori greedy `m=0` 편향 제거용 Data-Free `3M×3M` 축소 아핀 갤러킨 재투영(`theta_knots` 위 스냅샷 0회, `3D K 0 B`) 적용 → `H07 Track C ν` ID **`22.78% → 0.466%`**, `H08 Track C s_x` OOD **`2.37% → 1.38%`**.
- `h10_to_loop_surrogate_gate.py`: `OptimizationResult.elapsed_s` 속성 부재 수정 → `time.perf_counter()` 실측 벽시계 시간으로 대체.
- Ruff 경고 8건(`h02`, `h04`, `h05`, `h06`, `run_stage0_suite`, `test_stage0_fe_benchmarks`) 정리.
- 산출물: `outputs/stage0/` **`11 PNG · 11 MD · 11 JSON · 10 HTML`**, `examples/benchmark_guides.py` 포털 총 **`28 HTML`** (`outputs/index.html` 포함).
- 검증:
  - `uv run ruff check src tests examples app` → **`All checks passed!`**
  - `uv run pytest -m "not cuda"` → **`190 passed, 2 deselected in 241.44s (0:04:01)`** (28개 테스트 모듈)
  - `uv run pytest tests/test_stage0_fe_benchmarks.py -v` → **`3 passed in 4.48s`**
  - UTF-8 무BOM 점검 → **`CHECKED: 143 BOM_FILES: 0`**


## Turn 46 (2026-12-25) — Stage 0 시험 의도 카탈로그 + `H11~H14` 고전 FEM·2D 5D A Priori 확장 완료 (`v3.9.1`)

### 1. 사용자 요청 및 대응
- `H01~H10` 전 문서(MD/HTML)에 시험 의도 상세 반영 → `examples/stage0_hidenn_inference/stage0_intent_catalog.py` 단일 진실 공급원 구축.
- "Timoshenko만으로는 부족하지 않을까? / 추천 순 진행" → NAFEMS/MacNeal-Harder 고전 FEM 보강(`H11~H13`) + 2D 다변수 사전학습(`H14`) 구현·실측 완료.

### 2. 신규 코어 및 `H11~H14` 실측 결과 (Zero-Mocking)
- `kratos_adapter/implicit_dynamic.py`: `run_kratos_unstructured_static_verification()` 신설 (비정형 Tet4/Hex8 `.mdpa` Kratos `10.4.4` 정적 교차검증).
- `solvers/parametric_chidenn_td.py`: `AffineTerm5D`, `ParametricSolution5D`, `solve_parametric_chidenn_td_5d()` 신설 (정확한 6항 `(s_x, ν)` 아핀 분해 `< 1e-12`).
- 종합 14종 스코어카드: **`Go = 4` (`H01,H02,H03,H10`) · `Conditional-Go = 4` (`H04,H08,H09,H12`) · `No-Go = 6` (`H05,H06,H07,H11,H13,H14`)**
  - **`H11` (`No-Go`, 2.15s)**: Cook BF `24×1×24` `uz=23.578`(`0.984×`, Kratos `1.46e-12`), `+ITD` `24×1×30` **`0.41%` (누설 `0.0`, `Go`)**; Twisted Beam BF `48×4×2` In(`Pz`) `0.00426 (0.786×)` / Out(`Py`) `0.00146 (0.830×)`, Kratos `9.21e-12` (`24×4×2`), `+ITD 24×8×8` **`47.94%` (`No-Go`)** — Twisted 축 라벨(`P_y`/`P_z`) 오류 사전 포착·교정 완료.
  - **`H12` (`Conditional-Go`, 1.58s)**: Lamé 3D 원통 BF `16×24×2` **`u_r 0.051%` / `σ_r 0.23%` / `σ_θ 0.06%` / `σ_vM 0.11%`**, 기울기 **`O(h^1.99)`**, Kratos `6.47e-14~1.44e-13`; `+ITD 24×24×2` **`4.86%`** (누설 `0.0`).
  - **`H13` (`No-Go`, 10.77s)**: 박판 `L/t=20` `32×4×4` P1 `83.2%`(기울기 `1.05`) vs C-HiDeNN `p=2` **`98.1%`**(`1.33`); 근비압축성 `ν=0.495` P1 `62.1%`(Kratos `2.12e-11`) vs `p=2` **`88.6%`**, `Track C 4D` vs P1 FEM `0.13%→4.82%`.
  - **`H14` (`No-Go`, 3.70s)**: 2D `(s_x×ν)` — `Track B (25 스냅샷)` ID `0.538% / OOD 3.10% / 52.2× / N_be=27 (Cond-Go)` vs **`Track C 5D Galerkin (0 스냅샷)`** ID **`0.008%` / OOD `0.03%`** / `29.5×` / `N_be=130` (`Kratos 3.37e-13`).

### 3. 검증 결과
- `uv run ruff check src tests examples app` → **`All checks passed!`**
- `uv run pytest -m "not cuda"` → **`191 passed, 1 failed(기존 알려진 flaky FD `test_direct_transient_adjoint_fd_with_inertia_com_shift` 1.289e-05 vs 1e-05), 2 deselected in 285.75s`**, 해당 테스트 단독 재실행 **`1 passed in 5.30s`**
- `outputs/stage0/` **`15 PNG · 15 MD · 15 JSON · 14 HTML`**, `examples/benchmark_guides.py` 총 **`32 HTML`** (`outputs/index.html` 포함)
- UTF-8 무BOM 점검 → **`CHECKED: 149 BOM_FILES: 0`**


## Turn 47 (2026-12-25) — Stage 0 이중 판정(Dual-Gate: 주력 권장 경로 vs 극한·대조 최악 기준) 스코어카드 개편 (`v3.9.2`)

- **배경**: 단일 최악 배지(`worst_gate_status`) 때문에 극한/대조 케이스(`Twisted +ITD 47.9%`, `ν=0.495 P1 62.1%`, 소형 격자 `Track C 5D N_be=130`)가 잘 통과한 주력 경로까지 실패로 오해될 소지 해소.
- **반영 내용**:
  - `stage0_intent_catalog.py`: 실측 JSON 직독 `extract_stage0_dual_gates()` 신설 (`H06` `n_slabs` 키 버그 시각 검수로 즉시 발견·수정 → **`7.28%`** 정확 표기).
  - `run_stage0_suite.py`: `stage0_scorecard.{json,png,md}` 이중 막대 차트·분리 열·오해 방지 가이드 개편 (**주력 권장 경로: `Go 12 · Cond 2 · No-Go 0`** / **극한·대조 최악 기준: `Go 4 · Cond 4 · No-Go 6`**).
  - `benchmark_guides.py`: 14개 Stage 0 HTML 가이드 KPI 카드 및 `outputs/index.html` 카드에 이중 Gate 표시 연동 (`32 HTML`).
  - `dev_log/analysis_stage0_hidenn_inference_20261225.md`, `docs/MASTER_PLAN_PRD_TDD.md` (`v3.9.2`) 동기화.

## Turn 48 — Stage 0 체크포인트 커밋 (`v3.9.2`) 및 Option A 프로덕션 통합 (`v3.10.0`)
- **체크포인트 커밋·푸시 (`005eac3`)**: Stage 0 (`H01~H14`, 4D/5D A Priori, `+ITD`, Dual-Gate 스코어카드, 32 HTML) 34개 파일 명시적 스테이징(`.omc/` 제외) 후 `origin/main` 푸시 완료.
- **Option A 프로덕션 통합 (`v3.10.0`)**:
  - `src/wht_hto/solvers/predict_and_correct.py` 신설 (`PredictCorrectResult`, `predict_and_correct_pcg`): `Track B`(`INNTDParametricSurrogate`) · `Track C`(`ParametricSolution4D`/`5D`) · 사용자 callable 예측 + Matrix-Free 평형 잔차·BC 누설 게이트 + 미달 시 `hidenn_pcg` / `itd_blended_pcg` 자동 보정 (`3 * solver.n_nodes`, `0 B 3D K`). `solvers/__init__.py` · `__init__.py` export.
  - `src/wht_hto/api.py`: `DesignProblem.solve(use_itd_bc=False)` 추가(캐싱된 `ITDBlendingField`로 `fixed_dofs`·SPCD 모두 `0 B 3D K`, 누설 `0.0`), Stage 0 6대 안전 라우터 `_build_stage0_router_advisories()`(`R01~R06`, `metadata["router_advisories"]`, `len(audit_checks)==5` 유지).
  - `src/wht_hto/examples_catalog.py`, `app/server.py`, `app/static/index.html`, `app/static/js/main.js`: `use_itd_bc` 체크박스 및 `router_advisories` 배너(`#advisoryList`) 연동.
  - `tests/test_track_d_and_itd_integration.py` 5건 신설(Track B ID/OOD, Track C 4D+ITD, 롤러·SPCD 정합, R01~R06 트리거, Studio API 계약).
- **검증**:
  - `node --check app/static/js/main.js`: 오류 없음.
  - `uv run ruff check src tests examples app`: `All checks passed!`.
  - UTF-8 무BOM: `CHECKED: 157 BOM_FILES: 0`.
  - `uv run pytest tests/test_track_d_and_itd_integration.py -v`: `5 passed in 3.94s`.
  - `uv run pytest -m "not cuda"`: **`197 passed, 2 deselected in 270.93s`**.
  - 참고: `CHiDeNNTDSolver3D` 기본 `use_chidenn=None`(p=2) vs P1 스냅샷 불일치 시 `Track D` 잔차 게이트(`0.9467`)가 자동으로 `hidenn_pcg` 보정을 발동해 `7.88e-9`까지 수렴시킴을 확인.

## Turn 49 — 마일스톤 1 (`v3.11.0`): 외부 CAD/STL/OBJ 업로드 → `+ITD` 서브-셀 자동 복셀화 원스톱 파이프라인
- `src/wht_hto/geometry/surface_mesh_io.py` 신설: 순수 NumPy Binary/ASCII STL · Wavefront OBJ · `meshio` 폴백 파서 및 경계 대역 고속 서브-셀 분율 계산(`compute_surface_subcell_volume_fractions`).
- `src/wht_hto/api.py`: `DesignProblem(..., elem_vol_frac=...)`, `DesignProblem.from_surface_mesh(...)`, `+ITD` 블렌딩 `elem_vol_frac` 전달(`metadata["has_subcell_vol_frac"]`).
- `src/wht_hto/examples_catalog.py`, `app/server.py`, `app/static/{index.html,js/api.js,js/main.js}`: `POST /api/cad/upload`, Bounded `_UPLOADED_CADS` (`list_models()` 8종 유지), Studio 업로드 버튼 및 `+ITD` 자동 활성화.
- `tests/test_cad_stl_itd_pipeline.py` 3건 신설 및 회귀 `26 passed in 156.09s`, `ruff` 0, JS 문법 OK, `CHECKED: 159 BOM_FILES: 0`.

## Turn 50 — 마일스톤 2 (`v3.12.0`): `H15` `Track D` 실전 파라메트릭 스윕 데모 + Studio v4.0 라이브 HTTP 스모크 검증
- `examples/stage0_hidenn_inference/h15_track_d_hub_parametric_sweep.py` 신설: `16×4×6` (`1,785 DoF`, `0 B 3D K`) 12쿼리(ID 4 / OOD 4 / 비균일 섭동 4) 실측 및 Kratos `10.4.4` 검증(`Q02_ID: 7.32e-11`, `Q09_SIMP: 1.19e-10`).
- 결과: 즉시 통과 `1/12`건(`Q04_ID_B`, `116.5×`, `0.0001%`), 자동 보정 `11/12`건(`Q08_OOD_B 36.707% → 0.0000%`), 최종 최대 `u_L2 = 0.0001%`, 최대 BC 누설 `5.8e-18 mm`. Dual-Gate 스코어카드: 주력 **`Go 13 · Cond 2 · No-Go 0`**, 극한·대조 **`Go 4 · Cond 4 · No-Go 7`**.
- `examples/benchmark_guides.py` 재생성: 총 **`33 HTML`**, `tests/test_stage0_fe_benchmarks.py` + `tests/test_visualization_dashboards.py` **`12 passed in 8.28s`**.
- Studio v4.0 라이브 `uvicorn` HTTP 스모크(`127.0.0.1:8011`): `/`, `/api/models`(8종), `/api/preview/M01`, `/api/cad/upload`(실제 STL), `/api/run`(`use_itd_bc=True`, `nu=0.49`) → **`LIVE SMOKE OK: CAD_1c37c730 leak= 0.0 advisories= ['R01_NEAR_INCOMPRESSIBLE']`**.

## Turn 51 — 마일스톤 3 (`v3.13.0`): `Track E` Residual-Driven Greedy RB + `H16` 실증 (`34 HTML`)
- `src/wht_hto/solvers/greedy_rb_surrogate.py` 신설 (`GreedyRBHistoryEntry`, `GreedyRBSurrogate`, `fit_greedy_rb`): `A_q V^T` Matrix-Free 캐시 잔차 인증 + 이중 Modified Gram-Schmidt 정직교화 (`solvers/__init__.py`, `__init__.py` export).
- 버그 수정: Vandermonde 6항 아핀 분해에서 `CHiDeNNTDSolver3D.matvec`가 `E0`가 아닌 인자로 전달된 `E_3d`를 곱한다는 점 확인 → `e_25`/`e_20` 전달로 정합화 (`0.6869 → 기계 정밀도`).
- `examples/stage0_hidenn_inference/h16_track_e_greedy_rb_vs_uniform.py` 실측:
  - 1D `ν`: `Track B(5)` OOD `2.645%` vs `Track E(7)` OOD **`0.0008%`** (`110.4×`, `N_be=7`, 정직교 `1.48e-15`).
  - 2D `(s_x×ν)`: `Track B(25)` ID `0.203%` / OOD `2.767%` / `33.0×` vs `Track E(14)` ID **`0.0002%`** / OOD **`0.0067%`** / **`110.4×`** (`44%` 스냅샷 절감, `N_be=22`, 정직교 `1.64e-15`).
- `examples/benchmark_guides.py` 재생성: 총 **`34 HTML`**.
- 검증: `tests/test_greedy_rb_surrogate.py` 통과, 전체 비-CUDA 회귀 **`201 passed, 2 deselected in 285.53s`**, `ruff check src tests examples app`: `All checks passed!`, `CHECKED: 163 BOM_FILES: 0`.

## Turn 52 — 마스터플랜 전 절 정합화 (`v3.13.1`) 및 `AGENTS.md`·`README.md` 동기화
- `docs/MASTER_PLAN_PRD_TDD.md` (`v3.13.1`): `FR-16`(`Planned → Done`, `H01~H16`, `Track D/E`, `34 HTML`), §4.5(`H11~H16`, `S09`, `D06~D07`, Dual-Gate `Go 13 / Cond 3 / No-Go 0`), §5(신규 모듈 5종, Studio v4.0 분리 UI, `31`개 테스트 모듈 `201 passed, 2 CUDA deselected`), §6(`MVP-1`/`Phase 0~5C`/`H0~H3` `Done`, `K1~K3` `On Hold`, `Phase H4` 추가), §8.1(`F-02` CAD/STL/`from_surface_mesh`), §8.2 `v3.13.1` 행 반영.
- `AGENTS.md`, `README.md`: 기준 버전(`v3.13.1`), 회귀 기준선(`201 passed, 2 CUDA deselected`, `31`개 모듈), 포털(`33종 예제 / 34 HTML`), `Track D/E`·`+ITD`·`from_surface_mesh()`·`R01~R06` 동기화.

## Turn 53 — Studio v4.0 All-in-One 통합 워크벤치 (`v3.14.0`)
- `src/wht_hto/examples_catalog.py`: `dynamic_method`에 `"direct_adjoint"` 지원 확대 및 `two_stage_esl_warmstart` 연동.
- `app/server.py`: `OUTPUTS_DIR` 정적 마운트(`/portal`), `GET /api/portal/summary`, `POST /api/parametric/sweep`(실시간 `Track E` Greedy RB & `Track D` Predict-and-Correct `+ITD`, 정확한 `e_20`/`e_25` 2항 Lamé 연산자), `RunJobRequest.dynamic_method` 확장.
- `app/static/{index.html,js/api.js,js/main.js}`: 상단 `📊 검증 포털` 버튼(`/portal/index.html`), `#dynamicMethod` `direct_adjoint` 옵션, 탭 4 `⚡ 파라메트릭 추론 (Track D / Track E)` 패널 추가.
- `tests/test_studio_all_in_one.py` 3건 신설(`3 passed in 3.60s`).
- 검증: `node --check` (`api.js`, `main.js`) OK, `ruff check src tests examples app` `0` errors, `BOM_FILES: 0`, 라이브 `uvicorn` HTTP 스모크 `ALL-IN-ONE SMOKE OK: n_html=34 track_e_basis=6 track_e_err=1.38e-07 track_d_pcg=70 leak=0.0`, 전체 비-CUDA 회귀 **`204 passed, 2 deselected in 262.42s`** (`32개` 모듈).
- `docs/MASTER_PLAN_PRD_TDD.md` (`v3.14.0`), `AGENTS.md`, `README.md` 동기화 완료.

## Turn 54 — Stage 0 (`H01~H16`) 원시 물리량 1:1 대조표 전면 반영 (`v3.15.0`)
- `common_fe_bench.py`: `make_raw_comparison_row()`(FP64 `ref_val`, `test_val`, `delta`, `rel_err_pct`, `accuracy_pct`, `cause`) + `mathtext.fontset="dejavusans"`.
- `stage0_intent_catalog.py` / `run_stage0_suite.py`: `format_raw_comparison_table()`, `render_raw_comparison_markdown()`, `inject_raw_comparison_into_markdown()`(`## 3-0. 원시 물리량 1:1 대조표`) 자동 삽입.
- `benchmark_report_html.py` / `benchmark_guides.py`: `BenchmarkReportSpec.extra_tables` 추가 → 16개 Stage 0 HTML 가이드(`/portal/index.html`)에 원시 물리량 1:1 대조표 노출.
- `h01~h16_*.py` 전수 실측 재실행(2m57s, Zero-Mocking): `raw_comparisons` 5~21행 유한 FP64 검증 완료. `H07`은 `Track C` `N_be=50.0` 경계값으로 `Conditional-Go`(정확도 변동 없음). Dual-Gate 주력 **`Go 13 · Cond 3 · No-Go 0`**, 극한·대조 **`Go 4 · Cond 6 · No-Go 6`**.
- `tests/test_stage0_fe_benchmarks.py`: 16종 `raw_comparisons` 유한성·MD/HTML 표 존재 검증 추가 (`15 passed in 7.88s`, `ruff` 0, `BOM_FILES: 0`).

## Turn 55 — Stage P (`P01~P12`) 대표 기구설계 12종 파라메트릭 DOE · 최적화 실증 스위트 준비
- `dev_log/plan_mechanical_doe_opt_12benchmarks_20261225.md` 신설: 1예제 = 2종 보고서(`Report A: DOE 비교` + `Report B: 최적화 비교`) + 4패널 `pasteljet` 대시보드 + `34→46 HTML` 포털 확장 규격 및 12종 라인업(`P01~P12`) 정의.
- `examples/stage_p_mechanical_doe_opt/common_mech_doe.py` 공용 하니스 및 `tests/test_stage_p_harness.py` 신설 (`ruff` 0, **`1 passed in 3.47s`**, `BOM_FILES: 0`).

## Turn 56 — `v3.16.0`: SIMP $N_e$차원 한계 정리 · 3계층 TO 고속화(`On-the-Fly Deflated/Recycled PCG`) · `H17` 실증(`35 HTML`) · Stage P 4대 축 확정
- **질문 및 핵심 정리**: 요소별 개별 밀도를 두는 SIMP($N_e$차원)에서는 `Track C` 1D 아핀 사전학습으로 밀도장 $\rho$ 전체를 직접 추론할 수 없음 → **① Layer 1(`Track A` 공간 1D 분리 `0 B`) + ② Layer 2(`On-the-Fly Deflated/Recycled PCG` Data-Free 기저 재활용) + ③ Layer 3(`Track B` 외부 조건 Warm-Start)** 3계층 전략 및 **특징 기반 기구설계 파라메트릭 DOE/최적화(`Stage P: P01~P12`, 4대 축: 치수·모핑·하중·재료)**로 역할 분리.
- **시행착오 및 수치 발견 (Zero-Mocking)**:
  - `u_rb`를 `u_init`으로만 넘기면 고대비 SIMP(`1e-9`) 공극 경계 오차로 Block-Jacobi PCG가 오히려 증가(`H17` `-5.1%`, 슬라이딩 원시 스냅샷 FIFO+최신 우선 MGS 수정 후에도 `-0.9%`).
  - **진성 Deflated/Recycled PCG (Saad 2000 / Tang et al. 2009)** — `p_k = (I - V^T A_r^{-1} W) M^{-1} r_k + β p_{k-1}` — 로 전환해 `H17`에서 **`-48.0%` PCG 반복 / `-44.8%` 총 matvec / `1.46×` vs Sparse LU** 실측 달성!
- **코드 & 검증**:
  - `OnTheFlyRBSpace`(`greedy_rb_surrogate.py`), `solve_hybrid_pgd_pcg(..., deflation_basis, deflation_accept_tol)`(`chidenn_td_solver.py`), `DesignProblem.solve(use_rb_recycle=...)`(`api.py`).
  - `h17_to_acceleration_3layer.py` + `stage0_intent_catalog.py` + `run_stage0_suite.py` + `benchmark_guides.py` (`34→35 HTML`).
  - `H17` (`24×6×8`, `4,725 DoF`, 30회 TO): `L1` PCG `8,187`(`3.42s`) vs `L1+2 Deflated RB-TO` PCG `4,261`(`2.71s`, `C_FEM` 오차 `8.64e-9%`, `IoU=100%`, **Kratos `1.19e-12`**) vs `L1+2+3 Warm+RB-TO`(12회) PCG `2,370`(`1.44s`, `C 0.370%`, `IoU=88.5%`, 오프라인 `6.62s` 별도).
  - `MASTER_PLAN_PRD_TDD.md` §4.5.1 신설 및 `F-18`/`F-19`/§8.2 (`v3.16.0`), `plan_mechanical_doe_opt_12benchmarks_20261225.md` 4대 축 확정, `AGENTS.md`/`README.md` 동기화.

---

### Turn 57 — `2026-12-26` (`v3.17.0`: Stage P `P01~P12` 12종 실증 완료 · Studio `H17`/`use_rb_recycle` 연동 · `47 HTML`)
- **사용자 요청**: Stage P (`P01~P12`) 진행 + "H17도 studio에서 볼수 있지? 가시화된 결과로...?"
- **구현 내용**:
  1. `examples/stage_p_mechanical_doe_opt/`: 공용 하니스(`common_mech_doe.py`) 확장(`classify_stage_p_gate`, `smooth_sdf_density`, `active_solid_max_disp`, `von_mises_from_voigt`, `solve_unstructured_track_d`, `draw_structured_solid_panel`/`draw_unstructured_hex8_panel`) + `p01~p12_*.py` 12종 + `run_stage_p_suite.py`(`outputs/stage_p/stage_p_scorecard.{json,png,md}`).
  2. 실행 중 실측 발견 버그 수정(Zero-Mocking): `StructuredHexMesh3D` Y/Z 중심 `0.0` 대칭, `compute_subcell_volume_fractions` `sdf <= 0` 고체 규약, `solve_full_fem_eigenmodes` Hz 반환, 다중 스칼라 POD 절단 방지(`energy_tol=0.0` 개별 1-출력 분리), I-형강 `free` DOF 고유치(`502.9 Hz`), `P03/P04` P-norm(`p=8`) 연속 응력, `P03/P08` OOD PCG 게이트 폴백, `P06/P10` OOD 1스텝 역거듭제곱 보정.
  3. `examples/benchmark_guides.py`: `35 → 47 HTML` 확장(각 Stage P 페이지에 Report A DOE + Report B Opt 1:1 원시 물리량 표 + 4패널 `pasteljet` 대시보드 임베딩).
  4. Studio 연동: `src/wht_hto/examples_catalog.py`, `app/server.py`, `app/static/index.html`, `app/static/js/main.js`에 **`use_rb_recycle` (Deflated RB-TO 가속, H17)** 체크박스 + **H17 3계층 TO 가속 시각화 리포트** 바로가기 + `get_portal_summary()` `n_stage_p_benchmarks`/`h17_url` 추가.
  5. 테스트 확장: `tests/test_stage_p_harness.py`, `tests/test_visualization_dashboards.py`, `tests/test_studio_all_in_one.py`.
- **검증 결과**:
  - `Stage P` (`75.4s`): **12/12 최종 FEM 제약 `PASS`**, 최적해 변수 편차 **`0.00% ~ 3.19%`**, 정확/최적 Gate **`Go 4 · Cond 7 · No-Go 1`** / 종합 Gate **`Go 1 · Cond 9 · No-Go 2`**, Kratos `10.4.4` 5종(`P01/02/03/09/12`) **`u_L2 = 7.83e-14 ~ 3.75e-11`**.
  - `benchmark_guides.py`: **`Generated 47 HTML guides:`**
  - `ruff check src tests examples app`: **`0 errors`**
  - `BOM_FILES: 0`
  - `uv run pytest -m "not cuda"`: **`207 passed, 1 flaky borderline FD (1.239e-5 vs 1e-5)` → 단독 재실행 `PASSED [100%]` (`208 passed, 2 deselected / 33개 모듈`)**.


---

### Turn 58 — `2026-12-26` (`v3.18.0`: `S10~S15` 고해상도 3-Way TO 6종 · `M09~M14` · `53 HTML` · 전 저장소 코드 리뷰 `P0 11건` 전수 수정)
- **사용자 요청**: 고해상도 TO 벤치마크 6종(`S10~S15`) 확장 + 전체 코드 리뷰 수행.
- **코드 리뷰 결과 (`dev_log/code_review_20261226.md`)**: 4개 독립 병렬 리뷰어 전수 검토 → **`P0=11, P1=37, P2=28, P3=18`**.
  - **`P0` 11건 전수 수정**: `api.py`(Beyond-ESL `is_esl`, SPCD 응력 수반 `K_full`/`spcd_dofs_list`, `+ITD` 서브-셀 `elem_vol_frac`), `parametric_chidenn_td.py`(5D `fixed_x_nodes`/`K_red_pen`), `surrogate_gap_check.py`(`NaN` 강제 polish), `static_vs_dynamic.py`·`modal_dynamic.py`·`implicit_dynamic.py`(`fixed_dofs`/`penal`/`axis_scales`), `kratos_opt_runner.py`(`volume_preserving_eta` 음함수 미분), `common_to_highres.py`·`examples_catalog.py`(`ref_point=None`/`arrow_origin` 도심 정렬), `app/server.py`(`mujoco_si` CSV 저장 전 `mm_N_s` 정규화).
  - **핵심 `P1` 및 Kratos 경고 2종 제거**: DOM XSS `escapeHtml`, `/api/run` 동시성 가드, Three.js `.dispose()`, CAD `Lx/Ly/Lz`, `axis_scales` 전 경로 통일, `volume_preserving_eta` `(1-rho_min)`, `signal_conditioning` 경계, CSV `utf-8`, `Deflated PCG` `eigh`, `fit_greedy_rb` 상대 MGS, 바이너리 `.msh` 헤더 판별, `SpaceTimePGD` Newmark 안정성/경계점프, `connectivity_gate`, `_safe_url`, `plt.close`, Kratos `Properties 0` & `ModifyAfterSolverInitialize` 억제.
- **`S10~S15` 고해상도 3-Way 실측 (`S11,S13` 재실행 반영, `OK/OK/OK`, 전 6종 `c_opt == c_py == c_kratos` 소수점 3자리 일치)**:
  - `S10` (`M09`, `20×20×10`): `fem_3d 1.931/42.9s` | `TD 2.414(25.01%)/80.3%/79.4s` | `PCG RB-TO 1.931(0.00%)/100.0%/10.0s`
  - `S11` (`M10`, `32×12×12`): `fem_3d 2.452/43.6s` | `TD 2.564(4.57%)/87.8%/96.6s` | `PCG RB-TO 2.452(0.00%)/100.0%/13.6s`
  - `S12` (`M11`, `36×10×10`): `fem_3d 87.524/44.0s` | `TD 119.721(36.79%)/73.4%/162.9s` | `PCG RB-TO 87.524(0.00%)/100.0%/33.0s`
  - `S13` (`M12`, `24×8×20`): `fem_3d 67.368/37.5s` | `TD 621.218(822.13%)/54.8%/87.9s` | `PCG RB-TO 67.368(0.00%)/100.0%/16.0s`
  - `S14` (`M13`, `28×8×16`): `fem_3d 45.696/49.3s` | `TD 49.812(9.01%)/89.1%/101.8s` | `PCG RB-TO 45.696(0.00%)/100.0%/19.2s`
  - `S15` (`M14`, `40×8×12`): `fem_3d 2.013/22.4s` | `TD 2.034(1.04%)/95.2%/361.8s` | `PCG RB-TO 2.013(0.00%)/100.0%/10.8s`
- **품질 게이트**: `53 HTML`, `ruff` `0 errors`, `node --check` OK, `BOM_FILES: 0` (`228`파일), 신규 회귀 테스트 +7건(`test_code_review_hardening.py` `15 passed`), 전체 CPU 회귀 `215 passed, 2 deselected`.

---

### Turn 59 — `2026-12-26` (`v3.19.0`: Stage T `T01~T06` 하중·고정부 변화 파라메트릭 TO 전이 실증 · `ParametricTOSurrogate` · `59 HTML`)
- **사용자 요청**: 동일 모델에서 하중 크기·방향·위치·고정부 변화 시 근사/추론 TO 모델이 Full 3D FEM과 동일 위상을 내놓는지 검증 계획 수립·실행 및 마스터플랜 반영.
- **구현 내용**:
  1. `dev_log/plan_stage_t_parametric_to_transfer_20261226.md`: `Stage T (T01~T06)` 4-Way 검증 계획 수립.
  2. `src/wht_hto/optimization/parametric_to_surrogate.py`: `ParametricTOSurrogate` (`fit`, 체적 보존 `predict_zero_shot`, `solve_warm_reopt`) 구현 및 `wht_hto` 최상위 export.
  3. `examples/stage_t_parametric_to_transfer/`: `common_param_to.py` + `t01~t06_*.py` + `run_stage_t_suite.py` (`Cold fem_3d` vs `Zero-Shot INN-TD` vs `Warm+RB-TO+ITD` vs `Cold RB-TO+ITD`, `Kratos 10.4.4`, Dual Gate).
  4. `T02` Option A 튜닝 재실행(`vol_frac=0.42`, `σ_lim=1.12×pn_ref=3.07 MPa`, 학습 `[0.80, 1.00, 1.20, 1.40]`, 질의 `1.10/1.30/1.55`, `n_iter=44/18`, `warm_beta_init=1.5`, `mma_obj_scale=1.0`).
  5. `examples/benchmark_guides.py`(`53→59 HTML`), `app/static/index.html`(`59 HTML`), `tests/test_parametric_to_transfer.py`(+3), `MASTER_PLAN_PRD_TDD.md`(`v3.19.0`, `FR-17`, §4.5.2, §5, §6 Phase T, `F-20 Done`, §8.2), `AGENTS.md`, `README.md`.
- **실측 결과 (`Kratos 10.4.4`, 전 쿼리 `Conn=OK`)**:
  - **Dual Gate**: `Zero-Shot INN-TD` (**`Go 0 · Cond 0 · No-Go 6`**) / `Warm+RB-TO+ITD` (**`Go 2 · Cond 3 · No-Go 1`**)
  - `T01` (`θ`): ZS `80.3%/13.0% No-Go` | Warm `81.3%/3.32%/1.9× No-Go` | OOD `+75°`: Warm `43.6%/37.56%`
  - `T02` (`s` 응력제약): 무제약 불변성 **`100.0%`** | ZS `86.2%/66.3% No-Go` | Warm `86.5%/3.88%/2.5× Cond-Go` | OOD `1.55×`: Warm `86.1%/8.35%/2.6×`
  - `T03` (`α`): ZS `82.0%/19.2% No-Go` | Warm `83.8%/6.27%/2.3× Cond-Go` | OOD `1.15`: Warm `82.4%/19.24%`
  - `T04` (`ξ_L`): ZS `78.4%/52.1% No-Go` | Warm **`92.2%/1.54%/2.2× Go`** | OOD `0.12`: Warm `71.2%/21.60%`
  - `T05` (`ξ_BC`+`Roller`): ZS `78.5%/85.9% No-Go` | Warm **`96.0%/0.35%/2.5× Go`** | OOD `0.55`: `66.9%/6.70%` | `Roller`: `65.2%/244.46%`
  - `T06` (`θ×ξ_BC`): ZS `62.7%/135.0% No-Go` | Warm `86.3%/5.57%/4.6× Cond-Go` | OOD `(+60°,0.40)`: `69.8%/51.22%`
- **품질 게이트**: `59 HTML`, `ruff check src tests examples app` **`0 errors`**, `BOM_FILES: 0`, `uv run pytest -m "not cuda"` **`218 passed, 2 deselected in 424.29s`** (`34`개 모듈).

---

### Turn 60 — `2026-12-26` (`v3.19.1`~`v3.20.1`: Stage 약어 기준표 · `Stage T` `ΔC%/IoU` 분석 · `60 HTML` · `11-Track×4-Query` 매트릭스 · `pgd_preset` 3단 · `INN` 용어 분리)
- **작업 내용**:
  1. `docs/MASTER_PLAN_PRD_TDD.md` `§4.5`: 전 5개 Stage(`QS`, `H`, `P`, `S`, `D`, `T`, `M`, `Phase`, `R`, `FR`, `F`) 약어 기준표 추가(`v3.19.1`).
  2. `dev_log/analysis_stage_t_fem_vs_surrogate_20261226.md` & `outputs/stage_t/stage_t_scorecard.md`: 전 18쿼리 부호 포함 `ΔC%`·`IoU` 3대 원인 분해 및 2-Track 실전 권고 정리.
  3. `examples/stage_t_parametric_to_transfer/build_cold_rb_vs_fem_visual.py` & `examples/benchmark_guides.py`: 60번째 HTML 가이드(`outputs/stage_t/cold_rb_to_vs_fem_guide.html`) 및 `cold_rb_to_vs_fem_comparison.png`, `cold_rb_to_load_angle_tracking.png` 신설(`59→60 HTML`).
  4. `examples/stage_t_parametric_to_transfer/run_track_matrix_benchmark.py`: 통일 Track 체계 11-Track × 4-Query(`T01 θ=+15°/+75°`, `T06 (+20°,0.22)/(+60°,0.40)`) `Kratos 10.4.4` 실측 비교 및 `track_matrix_comparison.{json,md,png}` 생성.
  5. `chidenn_td_solver.py`, `api.py`, `examples_catalog.py`, `app/server.py`, `app/static/{index.html,js/main.js}`: `pgd_preset` (`"base" | "balanced" | "refined"`) 3단 프리셋 및 `pgd_refined` 도입(`inn_enhanced` 하위 호환 유지), `INN` 용어를 `Track B (INN-TD)` 전용으로 분리하고 PGD 분해 모드($M$)와 고유진동수 모드($f_k$) 명확히 구분.
  6. 단위 테스트 +2건(`tests/test_pgd_and_verification.py`, `tests/test_studio_all_in_one.py`) 및 `tests/test_visualization_dashboards.py`(`60 HTML`) 갱신.
- **검증 게이트**: `60 HTML`, `ruff check src tests examples app` **`All checks passed!`**, `node --check app/static/js/main.js` **`0`**, `BOM_FILES: 0`, `uv run pytest -m "not cuda"` **`220 passed, 2 deselected in 278.11s`** (`34`개 모듈).

---

### Turn 61 — `2026-12-26` (`v3.21.0`: `+ITD` 진성 Deflated PCG · `solver_mode="auto"` `6,000 DoF` 크로스오버 · Neon 고지능 코드 리뷰 전수 수정)
- **작업 내용**:
  1. `src/wht_hto/solvers/itd_sdf_blending.py`: `solve_itd_blended_pcg`에 `deflation_basis`·`deflation_accept_tol` 진성 A-직교 Deflated PCG 구현 (`phi > 1e-12` + `isfinite` 가드, 동차 기저 `v = u - g = phi * u_tilde` 계약, `eigh` 안정 역행렬, `it % 80` 리프레시 `rel_res` 재계산·`p` 전체 재직교화, `accept_tol = max(pcg_tol, deflation_accept_tol)`).
  2. `src/wht_hto/solvers/chidenn_td_solver.py`: `it % 80` 리프레시 `rel_res` 재계산·`p` 전체 재직교화.
  3. `src/wht_hto/api.py`, `src/wht_hto/__init__.py`: `AUTO_HIDENN_PCG_MIN_DOF = 6_000`, `use_rb_recycle: bool | None = None`, `needs_direct_lu`·`not use_beyond_esl` 보호 가드, `NLopt st_final`용 명시적 `in_final_polish` 플래그.
  4. `examples_catalog.py`, `app/server.py`, `app/static/{index.html,js/main.js}`: `null`/`true`/`false` 3상태 전달 및 UI 안내(`11종`).
  5. **`Gemini Neon (High)` 독립 코드 리뷰 (`P0=3, P1=3, P2=5`) 전수 수정**: `refresh_itd_tracks()` `T01` 4노트 데이터 누수 → 표준 5노트(`[-60, -30, 0, 30, 60]`) 복원, `phi` 극소 오버플로우 방어, `g` 계약, `it % 80` 드리프트, `use_beyond_esl` 허위 메타 차단, `NLopt` 폴리시.
  6. `tests/test_track_d_and_itd_integration.py` (+2건 + 엣지 케이스 강화), `run_track_matrix_benchmark.py --refresh-itd`, `benchmark_guides.py` `60 HTML`.
- **실측 결과 (무누수 표준 5노트 `T01`, `Kratos 10.4.4`)**:
  - `Track A+D+E+ITD`: `T01 ID 5.13→3.57s (1.38×)`, `T01 OOD 4.29→2.31s (2.21×)`, `T06 ID 3.35→2.49s (2.99×)`, `T06 OOD 3.04→2.89s (2.76×)` (`5.0~46.2%` 단축, 전수 `IoU 100.0%/ΔC 0.00%`).
  - `Track B+A+D+E+ITD`: `T01 ID 1.97s (2.49×, 93.2%, -1.87%)`, `T01 OOD 1.90s (2.68×, 43.6%, +37.56%)`, `T06 ID 1.59s (4.68×, 93.2%, +2.20%)`, `T06 OOD 1.77s (4.51×, 69.8%, +51.22%)`.
  - `solver_mode="auto"` 기본값 (`T06`, `7,425 DoF`): `fem_3d 11.48s → auto(hidenn_pcg, rb=True) 3.86s (2.97×, ΔC -0.0000%, IoU 100.00%)`.
- **검증 게이트**: `60 HTML`, `ruff check src tests examples app` **`All checks passed!`**, `node --check app/static/js/main.js` **`0`**, `BOM_FILES: 0`, `uv run pytest -m "not cuda"` **`222 passed, 2 deselected in 315.74s`** (`34`개 모듈).

---

### Turn 62 — `2026-12-26` (`v3.22.0`: Studio 인터랙티브 하중 방향 · 경계조건 위치 Track vs FEM 비교기 · Neon 고지능 코드 리뷰 전수 수정)
- **사용자 요청**: Studio에서 하중 방향·경계조건 위치에 따른 위상최적화/해석 결과를 조정하고, Track별 소요 시간·정확도를 FEM과 비교할 수 있는 구조 설계·구현.
- **작업 내용**:
  1. `src/wht_hto/studio_track_compare.py` (`wht_hto` export): `build_parametric_studio_problem`, `build_track_compare_preview`, `run_studio_track_comparison` (`cantilever_3d` / `ge_bracket_3d` / `mbb_beam_3d`, 하중각 `θ`, 지지 위치 `ξ_BC`, `fixed`/`roller`, `fe_analysis` & `topology_opt`, `Track FEM` 대비 시간·가속비·`ΔC%`·`IoU`/`u_L2`·`σ_P99`·BC누설·`3D K`).
  2. `app/server.py`: `TrackCompareRequest`, `POST /api/track-compare/preview`, `POST /api/track-compare/run`(`_ACTIVE_JOB_ID` 409 동시성 가드).
  3. `app/static/{style.css,index.html,js/api.js,js/main.js}`: 5번째 `[Track 비교]` 탭, 슬라이더 연동 3D 화살표/SPC 콘 미리보기, 4번째 `[Track 비교표]` 탭(행 클릭 → 3D 결과 전환 + 듀얼 SVG 막대차트).
  4. **`Gemini Neon (High)` 독립 코드 리뷰 (`P0=2, P1=6, P2=6`) 전수 수정**: `state.compareMode`로 3D 단색 파랑 버그·Tab 3 `LC-1` 화살표 덮어쓰기 해소, SIMP 응력 스케일(`e_ratio`), `track_a_pcg` `pgd_modes=0` 공정 비교, `bc_leakage` 허위 `0.0` 제거, `cantilever_3d` 단일 비설계 층 & `min_feasible_vol_frac`, `tracks=None` 기본값, `_cmpPreviewSeq`·`state.running` 락·탭 복귀 복원, 프리뷰 `v.role`, 슬라이더 `min/max` 동기화.
  5. `tests/test_studio_track_compare.py` (+5건).
- **검증 게이트**: `ruff check src tests examples app` **`All checks passed!`**, `node --check` **`0`**, `BOM_FILES: 0`, `uv run pytest -m "not cuda"` **`227 passed, 2 deselected in 281.28s`** (`35`개 모듈).

---

### Turn 63 — `2026-12-26` (`v3.22.1`: 누적 지식 저장 — 비아핀 경계조건 `+ITD` 1D 텐서화 원리 · `v3.21~v3.22` 용어 정리 · ID 학습 범위 설계 규칙)
- **누적 지식 1 — 임의 형상·하중각·경계조건 변화의 1D 텐서화 구조 (`wht_hto` API 기준)**:
  - **하중 각도($\theta$) · 재료($E, \nu$)**: 아핀 분리 가능(`AffineLoadTerm4D`: $\cos\theta\mathbf{f}_x + \sin\theta\mathbf{f}_z$) → 스냅샷 0장 순수 4D 텐서 분리(`Track C / C+ITD`, `solve_parametric_itd_4d`).
  - **임의 형상(STL/CAD)**: `DesignProblem.from_surface_mesh()`가 직교 H8 배경 격자 + 경계 서브셀 부피분율($\alpha$) + 비음수 HALS CP 분해(`fx, fy, fz`)로 1D 텐서화.
  - **고정된 임의 BC(롤러/핀)**: `build_separated_bcs_from_fixed_dofs()`가 전체 평면은 1D 강한 Dirichlet로 소거하고 나머지 국소 구속은 Rank-1 1D 페널티 합($\sum \gamma w_x \otimes w_y \otimes w_z$)으로 분해.
  - **움직이는 BC($\xi_{\text{BC}}$)·곡면·SPCD**: 공간과 파라미터가 얽힌 비아핀 문제이므로 **`+ITD` SDF 블렌딩 ($u = g(\theta) + \phi_{\text{SDF}}(\theta)\,\tilde{u}(\theta)$, 누설 `0.0`)** 으로 경계를 곱셈 분리하고, 내부장 $\tilde{u}$만 1D C-HiDeNN 보간(`ITDParametricSurrogate`, `Track B+ITD`) 또는 Matrix-Free `+ITD` Deflated PCG(`Track A+D+E+ITD`)로 연산.
- **누적 지식 2 — `v3.21.0~v3.22.0` 핵심 용어 정리**:
  - **솔버·고속화**: `+ITD`, 진성 A-직교 `Deflated PCG`(`deflation_basis`, `deflation_accept_tol`), `phi > 1e-12`+`isfinite` 가드 / `eigh` 안정 역행렬, 동차 기저(`v = u - g`), `it % 80` 리프레시/드리프트 방지, `solver_mode="auto"` `6,000 DoF` 크로스오버, 직접 LU 보호 가드(`use_beyond_esl`·응력/진동수 `NLopt`·비-ITD `SPCD`), `NLopt st_final`(`in_final_polish`), SIMP 응력 스케일(`e_ratio`), `pgd_modes=0` 공정 비교.
  - **지표·검증**: `IoU`, `ΔC%`, `u_L2%`, `σ_P99`, `BC 누설`, `3D K (0 B)`, `ID`/`OOD`, 4노트 데이터 누수 → 5노트 무누수 복원.
  - **Studio/품질**: `θ`/`ξ_BC`/`fixed` vs `roller`, `pasteljet`/`slRho`, `state.compareMode`, `_ACTIVE_JOB_ID` `409` 동시성 가드, `_cmpPreviewSeq`, `P0/P1/P2`, `ruff`/`node --check`/`BOM_FILES: 0`, `227 passed, 2 deselected`.
- **누적 지식 3 — ID 학습 범위 확장(OOD 차단) 전략과 실전 트랙 선택 기준**:
  - **1D 변수(`T01`)**: 사전에 범위를 넉넉히 잡아 모든 쿼리를 ID로 커버하는 전략이 매우 유효(`-60°~+60°` 5점 → `-90°~+90°` 7점).
  - **3대 트레이드오프(현실적 한계)**: ① **2D+ 차원의 저주**($n^d$ 오프라인 비용 폭증), ② **위상최적화(TO) 비선형 부재 점프**(성긴 간격 시 ID 내 `Zero-Shot` 저하), ③ **이산적 조건 변경**(`Pinned→Roller`, 볼트홀/비설계영역/하중 개수 변경 등 본질적 OOD).
  - **실전 선택 기준**: 1~2변수·고정 범위·10회+ 반복 탐색 → 넓은 ID 범위 `Track B+A+D+E+ITD` (`2.5~4.7×`); 3변수+·신규 모델·구속 변경·소수 회차 → 사전학습 `0초` `Track A+D+E(+ITD)` (`2~4.3×`, `IoU 100.0% / ΔC 0.00%`).
- **반영 위치**: `docs/MASTER_PLAN_PRD_TDD.md` (`§4.5.3 ④`, `§8.2 v3.22.1`) 및 본 누적 로그. (코드 변경 없음, 기준선 `227 passed, 2 CUDA deselected` 유지.)

---

### Turn 64 — `2026-12-26` (`v3.23.0`: 옵션 레이어 `+PC` · `+RB` · `+ITD` 명칭 통일 및 `use_pc_rb` 승격)
- **사용자 요청**: 구 `Track D`를 **`+PC`**, 구 `Track E`를 **`+RB`** 로 명명하여 `+ITD`와 동일한 옵션 레이어 체계로 설명을 통일하고, `use_rb_recycle`도 `+PC`와 `+RB`를 함께 쓴다는 의미가 드러나는 이름으로 변경.
- **작업 내용**:
  1. `api.py` · `parametric_to_surrogate.py` · `examples_catalog.py` · `app/server.py`: 표준 파라미터 **`use_pc_rb: bool | None = None`** 신설 (`use_rb_recycle` 하위 호환 별칭 유지, 충돌 시 `ValueError`, 메타/응답 양쪽 기록).
  2. `studio_track_compare.py`: 표준 키 `track_a_pc_rb` / `track_a_pc_rb_itd` (`Track A+PC+RB` / `Track A+PC+RB+ITD`) + 구 키 별칭(`track_a_de`/`track_a_de_itd`) 자동 매핑.
  3. `app/static/index.html` · `app/static/js/main.js`: `#chkPcRb`, `+PC+RB 가속`, `+PC (Predict-Correct +ITD)` / `+RB (Greedy RB)` 라벨 반영.
  4. `run_track_matrix_benchmark.py --render-from-json` + `benchmark_guides.py` (`60 HTML`) + `MASTER_PLAN_PRD_TDD.md` (`§4.5.3`, `§8.2 v3.23.0`) + `AGENTS.md` + `README.md`.
  5. 테스트 3개 파일(`test_studio_track_compare.py`, `test_studio_all_in_one.py`, `test_track_d_and_itd_integration.py`)에 `use_pc_rb`, 충돌 검증, 별칭 매핑 검증 추가.

---

### Turn 65 — `2026-12-26` (`v3.24.0`: 정확 그래프 컬러링 `+ITD` 순수 PGD-ALS 신설 및 `13-Track` 실측 비교)
- **사용자 요청**: 순수 `-TD`와 `+ITD`를 혼합하고 모드 수를 늘린 조건(`M=48`)도 `_pcg`(`Track A+PC+RB+ITD`)와 동일 벤치마크에 포함해 실측 비교.
- **작업 내용**:
  1. `src/wht_hto/solvers/itd_sdf_blending.py`: `solve_itd_pure_pgd_als` 신설(`0 B 3D K`, CP 오차 `0.0`, exact graph-colored banded 1D assembly `stride=min(2*bw+1, n_axis)`, `scipy.linalg.solve(..., assume_a='sym')`, `3M×3M` `eigh` Galerkin, 단조 back-fit, `0.0` BC 누설, FP64). `solvers/__init__.py` · `__init__.py` export.
  2. `src/wht_hto/api.py` · `src/wht_hto/studio_track_compare.py` · `app/static/index.html`: `solver_mode="hidenn_td", use_itd_bc=True` 경로 및 Studio `[Track 비교]` 체크박스(`track_a_td_bal_itd`, `track_a_td_high_itd`) 연동.
  3. `examples/stage_t_parametric_to_transfer/run_track_matrix_benchmark.py --add-td-itd` (`Kratos 10.4.4`):
     - `T01 ID (+15°)`: `TD-Bal+ITD` `23.58s (0.21×, +6.64%, 86.7%)`, `TD-High48+ITD` `62.86s (0.08×, +2.64%, 90.2%)` vs `A+PC+RB+ITD` `3.57s (1.38×, 0.00%, 100.0%)`
     - `T01 OOD (+75°)`: `TD-Bal+ITD` `21.80s (0.23×, +32.08%, 80.0%)`, `TD-High48+ITD` `62.19s (0.08×, +6.51%, 89.8%)` vs `A+PC+RB+ITD` `2.31s (2.21×, 0.00%, 100.0%)`
     - `T06 ID (+20°, 0.22)`: `TD-Bal+ITD` `27.34s (0.27×, +2.20%, 97.1%)`, `TD-High48+ITD` `76.79s (0.10×, +0.00%, 99.6%)` vs `A+PC+RB+ITD` `2.49s (2.99×, 0.00%, 100.0%)`
     - `T06 OOD (+60°, 0.40)`: `TD-Bal+ITD` `32.29s (0.25×, -0.71%, 96.7%)`, `TD-High48+ITD` `78.87s (0.10×, +0.08%, 99.6%)` vs `A+PC+RB+ITD` `2.89s (2.76×, 0.00%, 100.0%)`
     - 전 쿼리 `BC 누설 = 0.0`, `Conn = OK`. 결론: `+ITD` + `M=48`은 순수 `-TD` 정확도 격차를 크게 해소(`T06 IoU 99.6%`)하나, CPU에서는 `Track A+PC+RB+ITD` 대비 **`17.6~30.8×` 느림**.
  4. 독립 `Gemini Neon (High)` 코드 리뷰 (`0 P0, 0 P1, 6 P2`) 전수 반영 및 `60 HTML` 포털·문서 동기화.

---

### Turn 66 — `2026-12-26` (`v3.25.0`: `13-Track` 누락 없는 전체 기록 · GPU 순위 분석 · `ID`/`OOD` 해설 · Matrix-Free 3D GMG + Warp 커널 + GPU 포팅 가이드)
- **사용자 질문/요청**:
  1. GPU로 가면 순위가 바뀌는지? (`~수백만 DoF`까지 `Track A+PC+RB+ITD` 1위 유지, 억 DoF급 초대형 직교 격자에서만 CP 순수 `Track A (TD)` 역전 가능)
  2. `Track A+PC+RB` (no ITD) 누락 여부 확인 및 **"추리고 생략하지 말고 기록하자"** 요청.
  3. **`ID` vs `OOD`**(`ODD` 오기) 차이 설명.
  4. **GMG 뼈대 선구현 + GPU 환경 보강 구현 가이드** (`docs/GPU_GMG_PORTING_GUIDE.md`) 작성.
- **전체 13-Track × 4쿼리 실측 기록 (누락 없음, `Kratos 10.4.4`, `Conn=OK`)**:
  - `Track FEM` (`24`): `T01 ID 4.91s (1.00×, 0.00%, 100.0%)` | `T01 OOD 5.09s (1.00×, 0.00%, 100.0%)` | `T06 ID 7.46s (1.00×, 0.00%, 100.0%)` | `T06 OOD 7.97s (1.00×, 0.00%, 100.0%)`
  - `Track A (TD-Base)` (`24`): `13.57s (0.36×, +63.70%, 69.9%)` | `17.64s (0.29×, +54.00%, 75.5%)` | `13.82s (0.54×, +6.95%, 92.0%)` | `15.96s (0.50×, -0.33%, 85.0%)`
  - `Track A (TD-Balanced)` (`24`): `25.90s (0.19×, +20.86%, 80.4%)` | `23.67s (0.22×, +29.08%, 82.9%)` | `26.82s (0.28×, +3.24%, 92.8%)` | `26.55s (0.30×, -0.86%, 93.9%)`
  - `Track A (TD-Refined)` (`24`): `64.55s (0.08×, +4.01%, 83.0%)` | `69.58s (0.07×, +28.09%, 84.6%)` | `77.63s (0.10×, +0.70%, 97.5%)` | `64.26s (0.12×, -0.13%, 97.9%)`
  - `Track A (TD-Bal)+ITD` (`24`): `23.58s (0.21×, +6.64%, 86.7%)` | `21.80s (0.23×, +32.08%, 80.0%)` | `27.34s (0.27×, +2.20%, 97.1%)` | `32.29s (0.25×, -0.71%, 96.7%)`
  - `Track A (TD-High48)+ITD` (`24`): `62.86s (0.08×, +2.64%, 90.2%)` | `62.19s (0.08×, +6.51%, 89.8%)` | `76.79s (0.10×, +0.00%, 99.6%)` | `78.87s (0.10×, +0.08%, 99.6%)`
  - `Track A (PCG)` (`24`): `4.65s (1.06×, 0.00%, 100.0%)` | `4.08s (1.25×, 0.00%, 100.0%)` | `3.25s (2.30×, 0.00%, 100.0%)` | `2.81s (2.84×, 0.00%, 100.0%)`
  - `Track A (PCG)+ITD` (`24`): `4.04s (1.22×, 0.00%, 100.0%)` | `3.52s (1.45×, 0.00%, 100.0%)` | `2.99s (2.50×, 0.00%, 100.0%)` | `3.19s (2.50×, 0.00%, 100.0%)`
  - `Track A+PC+RB` (`24`): `3.94s (1.25×, 0.00%, 100.0%)` | `2.58s (1.97×, 0.00%, 100.0%)` | `2.73s (2.73×, 0.00%, 100.0%)` | `2.58s (3.09×, 0.00%, 100.0%)`
  - `Track A+PC+RB+ITD` (`24`): `3.57s (1.38×, 0.00%, 100.0%)` | `2.31s (2.21×, 0.00%, 100.0%)` | `2.49s (2.99×, 0.00%, 100.0%)` | `2.89s (2.76×, 0.00%, 100.0%)`
  - `Track B (INN-TD)` (`0`): `1.68ms (2929×, +5.95%, 91.2%)` | `1.56ms (3272×, +165.51%, 36.8%)` | `2.69ms (2768×, +93.28%, 72.0%)` | `1.62ms (4918×, +302.75%, 44.2%)`
  - `Track B+PC+RB` (`8`): `2.83s (1.74×, -1.87%, 93.2%)` | `2.31s (2.21×, +37.56%, 43.6%)` | `2.06s (3.61×, +2.20%, 93.2%)` | `1.86s (4.27×, +51.22%, 69.8%)`
  - `Track B+PC+RB+ITD` (`8`): `1.97s (2.49×, -1.87%, 93.2%)` | `1.90s (2.68×, +37.56%, 43.6%)` | `1.59s (4.68×, +2.20%, 93.2%)` | `1.77s (4.51×, +51.22%, 69.8%)`
- **`v3.25.0` 구현 내용**: `src/wht_hto/backends/warp_gmg_kernels.py`, `src/wht_hto/solvers/gmg_preconditioner.py`, `chidenn_td_solver.py`·`itd_sdf_blending.py` `preconditioner="block_jacobi"|"gmg"` 연동, `tests/test_gmg_preconditioner.py`(CPU 4 + `@pytest.mark.cuda` 1), `docs/GPU_GMG_PORTING_GUIDE.md`.
- **실측 GMG 효과 (`16×8×8`, `4,131 DoF`, `1e-6` 대비, `tol=1e-7`)**: 표준 고정단 `237→16회 (-93.2%, 0.073→0.047s)`, `+ITD` 롤러 `285→18회 (-93.7%, 0.083→0.049s, leak=0.0)`, Warp CPU 커널 4종 정합 `< 1e-12`.
- **독립 `Gemini Neon (High)` 코드 리뷰 (`Neon GMG Auditor`: `1 P0, 2 P1, 3 P2`) 전수 수정**: `cuda:0` 라우팅·CUDA 스킵 가드(`P0-1`), A-내적 Rayleigh 몫 `1.35/λ_max`(`P1-1`), 최하위 `splu` 대각 평형화+특이치 가드(`P1-2`), `+RB` 0회 지연 생성·홀수 격자/형상 검증·`1e-9`/`ν=0.49`/RBM 회귀 테스트(`P2-1~3`).
- **학술 계보 및 핵심 용어 누적 기록 (`MASTER_PLAN_PRD_TDD.md §4.5.3 ⑤` 반영)**:
  - **두 학파 통합 배경**: 전통 대형 TopOpt 수치해석 학파(*Aage et al. 2017 Nature*, *Wu et al. 2016 IEEE TVCG*, *Wang/de Sturler/Paulino 2007 IJNME*, *Saad 2000*, *Tang 2009*)와 C-HiDeNN/INN 학파(*Li et al. 2023*, *Zhang et al. 2026*, *Park et al. 2025 Nature Commun.*, *Guo et al. 2025 ICML*)의 기여 초점이 달라 한 논문에 함께 등장하지 않았으며, 실무 `5천~수백만 DoF` 로봇·기계 부품 TO에서는 두 학파를 결합한 **`Matrix-Free PCG + GMG + +PC + +RB + +ITD`**가 정확도(`IoU 100% / ΔC 0.00%`)·속도 모두에서 최적.
  - **`INN`**: *Interpolating Neural Network* (국부 형상함수 기반 보간 신경망, 학습 노드 정확 통과). `WHT-HTO`에서는 오직 `Track B (INN-TD)` 전용.
  - **`ID` vs `OOD`**: `ID`(In-Distribution, 내삽: `T01 +15°`, `T06 (+20°, 0.22)`) vs `OOD`(Out-of-Distribution, 외삽/구속 전환: `T01 +75°`, `T06 (+60°, 0.40)`, `Fixed→Roller`).
  - **기록 원칙**: 벤치마크/리포트/마스터플랜 표에서 전 `13-Track`(no-ITD `Track A+PC+RB` 포함)을 생략 없이 전체 기록.

---

### Turn 67 — `2026-12-27` (`v3.25.1`: GMG 실측 스케일링/`0/1 TO` 검증 · 루프 역할 · GMG 비적용 6대 조건 기록)
- **사용자 질문/요청**: ① GMG 사용 여부 옵션화 방식 확인, ② GMG 성능 실측 검증 가능 여부("믿을 수 있나?"), ③ 표의 반복수(`pcg_iters`)가 어떤 계산의 반복수인지, ④ GMG 역할의 쉬운 설명, ⑤ GMG를 사용하면 안 되는 경우, ⑥ 문서 기록 요청.
- **옵션 정책**: 저수준 솔버(`solve_hybrid_pgd_pcg`, `solve_itd_blended_pcg`) 기본값은 `"block_jacobi"`, `"gmg"`는 선택 옵션으로 유지(고수준 `DesignProblem.solve()`·Studio UI 확장은 필요 시 `"auto" | "block_jacobi" | "gmg"`로 연결 가능).
- **CPU 실측 스케일링 & 실제 수렴 `0/1 TO` (`pcg_tol=1e-7`, `Sparse LU` 대비 `u_L2` 오차 `4.9e-11 ~ 5.4e-10`)**:
  - 균일 `16×8×8` (`4,131 DoF`): `LU 0.178s` | `BJ 102it (0.033s)` | `GMG 12it (0.036s, 0.91× vs BJ, 4.95× vs LU)`
  - 균일 `24×8×10` (`7,425 DoF`): `LU 0.376s` | `BJ 132it (0.071s)` | `GMG 14it (0.060s, 1.19× vs BJ, 6.30× vs LU)`
  - 균일 `32×12×12` (`16,731 DoF`): `LU 2.097s` | `BJ 185it (0.230s)` | `GMG 14it (0.134s, 1.72× vs BJ, 15.66× vs LU)`
  - 실제 `0/1 TO` `24×8×10` (std, `7,425 DoF`): `LU 0.459s` | `BJ 303it (0.132s)` | `GMG 41it (0.135s, 0.97× vs BJ, 3.39× vs LU)`
  - 실제 `0/1 TO` `24×8×10` (`+ITD`, `7,425 DoF`): `LU 0.386s` | `BJ 303it (0.132s)` | `GMG 41it (0.147s, 0.90× vs BJ, 2.63× vs LU)`
- **핵심 설명 기록**:
  - **바깥 루프(`n_iter`, TO 형상 최적화 반복)** vs **안쪽 루프(`pcg_iters`, 매 스텝 정적 $K\mathbf{u}=\mathbf{f}$ 선형 풀이 반복)**. `GMG`·`+RB`는 안쪽 루프를, `Track B`는 바깥 루프를 단축.
  - **GMG V-사이클 역할**: 미세 격자에서 고주파 잔주름 2회 다림질(Pre-Smooth) → 조대 격자로 축소(`R`)해 전체 큰 굽힘(저주파)을 직접해로 1회 해결 → 확대 보간(`P`) + 2회 마무리 다림질(Post-Smooth).
  - **GMG 비적용/불리 6대 조건**: ① 비정형 CAD Tet4/Tet10 메쉬(→ AMG/Direct LU), ② 고주파 FRF($K-\omega^2 M$)·접촉·u-p 안장점 등 비-SPD(→ Direct LU), ③ 극단적 종횡비(얇은 판재/쉘)·강한 이방성(→ 방향성 코서닝/라인 스무더), ④ 1복셀 초고대비 미로형 `0/1` 위상(→ Galerkin $P^T K P$/AMG), ⑤ 소형 격자(`< 1만 DoF`) & 다중 하중(`Multi-RHS` 수십 개 동시 해석 → Direct LU), ⑥ Free-Free/국소 점 구속 누락 경계(→ 특이치 평형화 스무딩 폴백).
- **반영 위치**: `docs/GPU_GMG_PORTING_GUIDE.md` (`§1`·`§5`), `docs/MASTER_PLAN_PRD_TDD.md` (`§4.5.3 ⑤`·`§8.2 v3.25.1`), 본 로그. (코드 변경 없음, `233 passed, 3 CUDA deselected` 기준선 유지.)

---

### Turn 68 — `2026-12-27` (`v3.26.0`: `PyPARDISO mtype=2/-2/11` 통합 직접해 래퍼 · Smart Auto-Router · Studio UI 통합)
- **사용자 질문/요청**: ① 만능 `auto` 기본 세팅 + 스마트 추천 라우터 설계/구현, ② 테트라(`Tet4`) 메쉬 및 외부 CAD(`.stl/.obj`) 입력 시 `+ITD`/배경 복셀 처리 설명, ③ `Sparse LU` 대신 `PyPARDISO` (대칭 `mtype=2/-2` 및 비대칭 `mtype=11` 포함) 적용.
- **구현 내용**:
  1. `pyproject.toml`: `pardiso = ["pypardiso>=0.4.6", "mkl>=2024.0"]` 선택 그룹 추가 및 로컬 Windows 설치(`pypardiso 0.4.7`, `mkl 2026.3.0`, `PARDISO_AVAILABLE: True`).
  2. `src/wht_hto/solvers/direct_solver.py`: `factorize_sparse(A, matrix_type="spd"|"symmetric_indefinite"|"nonsymmetric")` (`mtype=2/-2/11` → `mtype=11` → `SciPy splu` 자동 폴백, 1D/2D RHS, `free_memory(everything=True)`, 컨텍스트 매니저, `mkl_rt` 1회 캐싱). `hidenn_fem_solver.py`·`api.py`의 모든 `splu(...)` 교체.
  3. `src/wht_hto/solvers/smart_router.py`: `resolve_smart_solver_plan` (`solver_mode`, `preconditioner="auto"|"block_jacobi"|"gmg"`, `use_itd_bc=None` 자동 감지[CAD 서브셀·롤러·SPCD], Multi-RHS/Free-Free/Beyond-ESL/NLopt 가드, GMG 3대 안전 조건, `smart_suggestions` `S01~S04`).
  4. `api.py`·`examples_catalog.py`·`app/server.py`·`app/static/{index.html,js/main.js}`: `#preconditioner`, `#itdBcMode` 3상태 셀렉터, `[AUTO ROUTER]` / `[SOLVER PLAN]` 근거·`TIP` 배너.
  5. `tests/test_smart_router_and_direct_solver.py` (+4건).
- **Neon 독립 감사(`Neon SmartRouter & PARDISO Auditor`: `2 P0, 3 P1, 4 P2`) 전수 수정**:
  - `PyPardisoError` 동적 예외 포착, `mkl_rt` DLL 경로 1회 캐싱(`PyPardisoSolver.__init__` **`126.5 ms → 0.05 ms`**, `~2,500×`↑), `free_memory(everything=True)` 및 `factorize()` 실패 시 내부 해제(MKL 누수 제거), `PYI034/036` 타입 수정, `asfortranarray` 단일 복사, `scipy_splu` post-free 예외 통일.
  - `auto` + NLopt 응력/고유진동수 보호 가드 덮어쓰기 차단, CAD 업로드 `itdBcMode="auto"`, Free-Free `+ITD` 승격 차단, 명시적 `hidenn_*` + SPCD 자동 `+ITD`, `has_nonplanar_bc` 3축 평면성 판정, `S01` 가드, 수동 `fem_3d`/`SPCD` 안내 문구 정정.
- **실측 `PyPARDISO` (`mkl_rt` 1회 캐싱 후 warm) vs `SuperLU` vs `GMG` (`tol=1e-7`)**:
  - `16×8×8 (4,131 DoF)`: `SuperLU 0.121s` | `PARDISO(m2) 0.025s (4.9×)` | `PARDISO(m11) 0.037s (3.2×)` | `GMG 0.036s (12it, 3.4×)`
  - `24×8×10 (7,425 DoF)`: `SuperLU 0.273s` | `PARDISO(m2) 0.047s (5.8×)` | `PARDISO(m11) 0.061s (4.5×)` | `GMG 0.062s (14it, 4.4×)`
  - `32×12×12 (16,731 DoF)`: `SuperLU 2.039s` | `PARDISO(m2) 0.117s (17.5×)` | `PARDISO(m11) 0.165s (12.4×)` | `GMG 0.145s (14it, 14.1×)`
  - 변위 상대 오차 `4.7e-14 ~ 3.0e-13` (`GMG 4.9e-11 ~ 2.7e-10`).

---

### Turn 69 — `2026-12-27` (`v3.26.0`: 마스터플랜 전수 취소선 개정 · Smart Auto-Router 매트릭스 · 문서/API 가이드 일괄 현행화)
- **사용자 요청**: ① 문제 종류·상태별 자동 세팅 테이블 마스터플랜 반영, ② 마스터플랜 전체 검토 및 변경·오류 항목 취소선(`~~구 내용~~ → 최신`) 개정, ③ 기타 문서 일괄 업데이트, ④ API 사용법 및 사용자 친화적 주석/독스트링 업데이트.
- **반영 파일**:
  - `docs/MASTER_PLAN_PRD_TDD.md`: 헤더(`v3.26.0`), §1.3(깨진 파이프 복구 + `PyPARDISO`), §2.2(`FR-07/16/17`), §4.1(Layer 3), §4.5(`H17`/`S10~S15`/`60 HTML`/`+PC+RB`), §4.5.1, §4.5.3 ⑤ & **⑥ Smart Auto-Router 14행 매트릭스 + 취소선 교훈 대장**, §5(저장소 구조), §6(`Phase G/R`), §7(`Langelaar` 표 복구 + GMG/RB/PARDISO 문헌), §8.1(`F-21~F-23`, `22/23 Done`), §8.2(`v3.26.0`).
  - `AGENTS.md`, `README.md`, `docs/GPU_GMG_PORTING_GUIDE.md`, `examples/benchmark_guides.py` (`60 HTML` 재생성).
  - API 독스트링·사용 예제 확충: `src/wht_hto/__init__.py`, `src/wht_hto/api.py`, `src/wht_hto/solvers/{direct_solver,smart_router,gmg_preconditioner}.py`, `examples/quickstart_high_level_api.py`.


---

### Turn 70 — `2026-12-27` (`v3.26.1`: GPU/CUDA 정적 코드 리뷰 및 지적 7건 선제 패치)
- **사용자 요청**: 현재 PC에 GPU가 없으므로 코드 리뷰 차원에서 CUDA/Warp 경로 검토 후, CPU에서 지금 바로 수정 가능한 7건(`P0-1`, `P0-2`, `P1-2`, `P1-4`, `P2-1`, `P2-2`, `P2-3`) 패치.
- **적용 패치**:
  1. `src/wht_hto/api.py` (`P0-1`): `is_cuda_active` & `eff_precond_pcg=="gmg"` & `gmg_config is None` 시 `GMGConfig(device=active_device, use_warp_kernels=True)` 자동 생성·전달.
  2. `src/wht_hto/backends/warp_backend.py` (`P1-2`, `P2-1`): `_simp_modulus_kernel` 및 NumPy 폴백 음수 `rho` 클램프(`CUDA pow` `NaN` 방지), `ensure_warp_initialized()` 다중 GPU 인덱스 범위 검증(`cuda:99` → `cuda:0`/`cpu`).
  3. `src/wht_hto/dynamics/modal_transient_adjoint.py` (`P1-4`, `P2-2`): `tape.reset()` 추가, `_resolve_warp_device("auto")→"cuda:0"`, `backend_tag="warp_cuda"|"warp_cpu"` 통일.
  4. `tests/test_parametric_chidenn_td.py` (`P0-2`): `wp.init()` 선행 호출 및 Track C 라우팅 계약 docstring 정직화.
  5. `tests/test_config_and_backends.py` (`P1-2`, `P2-1`, `P2-3`): 음수 클램프·`cuda:99` 폴백 + `@pytest.mark.cuda` `test_eval_simp_modulus_warp_cuda_parity()` 신설(`3 → 4` CUDA 테스트).
  6. `tests/test_smart_router_and_direct_solver.py` (`P0-1`): 모의 CUDA `ComputeContext`에서 `GMGConfig(device="cuda:0", use_warp_kernels=True)` 자동 주입 회귀 검증 추가.
- **문서 동기화**: `docs/MASTER_PLAN_PRD_TDD.md`, `docs/GPU_GMG_PORTING_GUIDE.md`, `AGENTS.md`, `README.md` (`v3.26.1`, `237 passed, 4 CUDA deselected`).


---

### Turn 71 — `2026-12-27` (`v3.27.0`: Adaptive Solver Advisor 신설 & Warp + `pyFANTOM` 초저메모리 전략서 수립)
- **사용자 요청**: ① `warp` 적극 활용 전략 수립, ② `pyFANTOM`의 초저메모리 장점 흡수 및 사용/지원 전략 도입, ③ 사용자 문제를 분석해 속도·정확도·메모리 벤치마크 근거를 포함한 추천 솔버 순위표 내장.
- **구현 내용**:
  1. `src/wht_hto/solvers/solver_advisor.py`: `HardwareProfile`, `probe_hardware_profile`, `estimate_solver_memory_mb`, `SolverCandidate`, `SolverRecommendationReport`, `recommend_solvers` (8종 후보 점수화·OOM 75% 가드·실측 벤치마크 근거 표·`ROADMAP`/`INSTALLABLE` 정직 표기·`format_table()`).
  2. `src/wht_hto/api.py`: `DesignProblem._inspect_problem_routing_features()`, `DesignProblem.recommend_solvers()`, `result.metadata["solver_rankings"]` 저장.
  3. `src/wht_hto/examples_catalog.py`, `app/server.py` (`POST /api/solver/recommend`), `app/static/{index.html,js/api.js,js/main.js}` (`[추천 솔버 순위 보기]`, `[추천 솔버 순위]` 탭, 원클릭 `[적용]`, `escapeHtml`).
  4. `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` 신설 (`Phase W1~W4`).
  5. `tests/test_solver_advisor.py` 신설.
- **문서 동기화**: `docs/MASTER_PLAN_PRD_TDD.md` (`F-24 Done`, `Phase W0~W4`), `AGENTS.md`, `README.md`.


---

### Turn 72 — `2026-12-27` (`v3.28.0`: Phase W1 Hybrid-GMG — `pyFANTOM` 흡수 + Warp Gather + Device-Resident)
- **사용자 요청**: `Phase W1` 이어서 진행.
- **구현 내용**:
  1. `src/wht_hto/backends/warp_gmg_kernels.py` & `backends/__init__.py`: `_gmg_h8_matvec_gather_kernel` / `h8_matvec_gather_warp` (무-`edofs`, 무-`atomic_add`, `(i,j,k)` 암묵적 Gather) + device-resident 5종 커널(`_gmg_csr_matvec_kernel`, `_gmg_scale_mask_kernel`, `_gmg_residual_mask_kernel`, `_gmg_axpy_mask_kernel`, `_gmg_prolong_add_3d_kernel`).
  2. `src/wht_hto/solvers/gmg_preconditioner.py`: `GMGConfig(coarse_operator="galerkin"|"arithmetic", cycle="v"|"w", prefer_pardiso_coarse=True)`, Level-0-matrix-free 매크로 요소 Galerkin 조립(`_build_galerkin_level1_csr`), `l>=1` 희소 $P^T A P$, CSR 3×3 Block-Jacobi, 최하위 `factorize_sparse` (`PyPARDISO mtype=2` → `splu`, RBM 가드), `close()`/`__del__()`, Device-Resident `_cycle_warp()` (`1 H2D + 1 D2H`).
  3. `tests/test_gmg_preconditioner.py`: +3건 (Gather 전형상, Galerkin 대수 항등식 `< 1e-13`·V/W SPD·Warp 정합, `sharp01` 개선 + `PyPARDISO`).
  4. `src/wht_hto/solvers/solver_advisor.py` 실측 근거 갱신.
- **실측 핵심**:
  - Warp Gather 정합: `16×8×8` **`1.88e-16`**, `32×12×12` **`1.93e-16`**, 최하위 `coarse_backend=pypardiso`.
  - `32×12×12 sharp01` (`16,731 DoF`, `1e-6`, `tol=1e-7`): `BJ 1,928it(6.314s)` → `GMG-Arith-V 263it(6.101s)` → **`GMG-Gal-V 252it(4.918s, 1.28×, 15.18 MB)`** / `GMG-Gal-W 239it(8.473s)`.
  - `16×8×8 uniform`: `BJ 102it(0.065s)` → `GMG-Gal-V 12it(0.175s)` / `GMG-Gal-W 10it(0.161s)`.
- **문서 동기화**: `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md`, `docs/GPU_GMG_PORTING_GUIDE.md`, `docs/MASTER_PLAN_PRD_TDD.md`, `AGENTS.md`, `README.md`.


---

### Turn 73 — `2026-12-27` (`v3.29.0`: `hidenn_td` 구현 병목 해소 & `4k~121k DoF` 공정 재벤치마크)
- **사용자 질문**: 원 논문 `C-HiDeNN-TD-TO` 대비 우리 구현 실수로 `-TD`가 불리하게 측정된 것은 아닌지 공정 재검증 요청.
- **실제 발견·수정 4건**:
  1. `nonneg_cp_hals.py`: `adaptive_nonneg_cp_hals_3d` warm-start 시 승격 랭크 보존.
  2. `chidenn_td_solver.py`: `_assemble_1d` 벡터화, `_assemble_block_X/Y/Z` BLAS 전환(핫루프 `np.einsum` 제거), 1D 모드-연산자 캐시(`O(M²Rn²)→O(MRn)`), `scipy_solve(assume_a='sym')`, `cp_factors`/`init_modes` warm-start (`24×8×10` Gram 전치 버그 즉시 교정).
  3. `itd_sdf_blending.py`: `solve_itd_pure_pgd_als(..., init_modes=...)`.
  4. `api.py`: TO 루프 CP+PGD warm-start & `adaptive_tol=0.02, max_rank=32`, `p1_switched` 초기화.
- **실측 핵심**:
  - `24×8×10` 16모드 `PGD-ALS`: `0.875s → 0.180s (4.86× cold) / 0.068s (12.8× warm)`, `C=11.1219` 일치.
  - `64×24×24 (121,875 DoF)`: **`TD-Bal 0.403s / 1.5 MB (4.54× vs GMG, 12.9× vs BJ, ΔC -0.10%)`**, cavity **`0.555s / 8.0 MB (3.06× vs GMG, ΔC -0.44%)`**.
  - `24×8×10` 15it TO: `FEM 3.04s(100%)` · `A+PC+RB 3.97s(100%)` · `TD-Bal 7.93s(72.5%, cp_err=0.132)` · `TD-Ref 14.28s(81.0%)` · `TD-Bal+ITD 11.47s(90.1%, cp_err=0.0)`.
- **문서 동기화**: `solver_advisor.py`, `docs/MASTER_PLAN_PRD_TDD.md` (`v3.29.0`), `AGENTS.md`, `README.md`.

---

### Turn 74 — `2026-12-27` (`v3.29.1`: 전 기술문서 · `ADR-002` · `api.py` docstring · `60 HTML` 포털 일괄 동기화)
- **사용자 요청**: `v3.29.0` 공정 재벤치마크(`hidenn_td` 2-Regime 결론)를 바탕으로 전체 기술 문서 일괄 업데이트 요청.
- **갱신 파일**:
  1. `docs/MASTER_PLAN_PRD_TDD.md` (`v3.29.1`): 헤더·`§4.5.3 ①/③/⑤/⑥/⑦/⑧` 취소선 개정 주석 및 중복 `Glossary` 헤딩 제거·`§8.1/8.2` 기록.
  2. `docs/ADR/ADR-002-hidenn-kratos-hybrid-and-solver-naming.md`: 구 `n_dof < 25_000` 폐기 → `Smart Auto-Router`(`6k/16k/10k`) 및 `v3.29.0 hidenn_td` 역할 명시.
  3. `docs/WARP_PYFANTOM_MEMORY_STRATEGY.md` (`v3.29.1`): `§2` 근거 갱신 및 `§6` `Hybrid-GMG vs v3.29.0 hidenn_td` 2-Regime 비교표 신설.
  4. `docs/GPU_GMG_PORTING_GUIDE.md` (`v3.29.1`): `§1` Phase W1 완료 현행화 + `§2` 2-Regime 비교 정직 기술.
  5. `README.md` (`v3.29.1`) · `AGENTS.md` (`v3.29.1`) · `src/wht_hto/api.py` docstring 동기화.
  6. `examples/benchmark_guides.py`: `cold_rb_to_vs_fem_guide.html`에 **`Table 6`** (`v3.29.0` `4k~121k DoF` & `24×8×10` TO 재벤치마크) 추가 및 `60 HTML` 재생성.
- **검증**: `60 HTML` 무결성·링크 깨짐 `0`, `ruff 0`, `BOM_FILES: 0`, `test_visualization_dashboards.py` · `test_solver_advisor.py` 통과 (`Kratos 10.4.4` 게이트 불변).

---

### Turn 75 — `2026-12-27` (`v3.30.0`: 전 알고리즘 재감사 · 진성 `0 B 3D K` 복원 · 이원 Smart Auto-Router · 플로우차트/문서/`60 HTML` 전면 개정)
- **사용자 지시**: `v3.29.0` 교훈에 따라 전 알고리즘·규칙·플로우차트를 재감사하고 오류 부분을 전면 개정 수정.
- **실제 발견·수정 결함**:
  1. `api.py`: `hidenn_pcg` 종료부 `f1_hz` 계산 시 숨은 `assemble_K` 2회 호출(`48×16×16`: **`377.6 MB`**!) 제거 → `_estimate_f1_hz_matrix_free`(전방향 결정적 시드 역반복, `assemble_K 0회`), `lu_tmp_c`/`lu_final` 명시 `free_memory()`, 미사용 CP+`pgd_modes=6` 제거, 멀티로드 공유 `GMG` 캐싱.
  2. `gmg_preconditioner.py` / `chidenn_td_solver.py` / `itd_sdf_blending.py` / `spacetime_pgd_solver.py`: `np.einsum`→BLAS(`_qft` 전치 즉시 교정), 증분 Gram `G_inc`, `gmg_preconditioner` 주입 + `try/finally: close()`.
  3. `smart_router.py` / `solver_advisor.py`: **이원 크로스오버**(`PyPARDISO` ON CPU **`50,000 DoF`** / `SuperLU`·CUDA **`6,000 DoF`**, `auto_crossover_dof`, `S05_LARGE_SMOOTH_TD`), Advisor `PyPARDISO` vs `SuperLU` 분리 근거.
- **사후 실측**:
  - `24×8×10` 1LC: `FEM 2.82s(58.4 MB)` | `BJ noRB 5.20s(3.4 MB)` | `BJ+PC+RB 4.57s(6.0 MB)` | `GMG+PC+RB 5.84s(12.0 MB)` (`f1 +0.00%`).
  - `24×8×10` 3LC: `FEM 1.19s` | `GMG+PC+RB 6.80s(11.7 MB, 2.0× vs BJ noRB)` (`f1 +0.25%`).
  - `48×16×16` 1LC: `FEM 6.50s(370.8 MB)` | `BJ noRB 31.88s(20.2 MB)` | `BJ+PC+RB 26.47s(28.4 MB)` | `GMG+PC+RB 17.23s(58.4 MB)` (`6.3~18.4×` 메모리↓, `f1 +0.98~+1.06%`).
  - 비버그 확정: `Track B beta_init` (`3.0/1.5/1.0` 동일), `GMG +PC+RB` (`3~5%` 단축 유지).
- **문서·포털**: `MASTER_PLAN_PRD_TDD.md`(`§2.2, §4.5.3 ⑥/⑧/⑩, §8.1/8.2`), `ADR-002`, `WARP_PYFANTOM_MEMORY_STRATEGY.md`, `GPU_GMG_PORTING_GUIDE.md`, `README.md`, `AGENTS.md`, `60 HTML`.



---

### Turn 76 — `2026-12-27` (`v3.31.0`: 심층 코드리뷰 P0/P1/P2 전수 수정 · Studio v4.0 정비 · `60 HTML` 포털 전면 현행화)
- **사용자 지시**: 문서·코드 리뷰를 다시 철저하게 진행하고, Studio와 벤치마크 HTML 문서를 모두 업데이트.
- **코어 솔버 & API 수정**:
  1. `mesh_model.py`: `lumped_mass_vector(..., elem_vol_frac=...)` 컷셀 질량 스케일($E/M$ 비 불변).
  2. `api.py`: `_estimate_f1_hz_matrix_free` Free-Free(`<6` 고정) `0.0`·C-HiDeNN(`_ke_h8_24 is None`) BJ 폴백·BJ `max_pcg_iter=800`·`u_hint` 제거, `robust_projection` `intermediate` `K_full`/`spcd_dofs_list` 캡처, `_free_lu` 결정론적 MKL 해제(OC/NLopt/robust/cancel/fallback/`check_gradients`), SPCD 전용 시 `K_ff_loc`/`lu_loc` 생략, 지연 공유 `GMG`(`gmg_factory`).
  3. `chidenn_td_solver.py` / `itd_sdf_blending.py` / `nonneg_cp_hals.py`: `R==0` 빈 연산자 가드, 3×3 블록 역행렬 상대 임계+`LinAlgError`/`isfinite` 폴백, `max(pcg_tol, deflation_accept_tol)`, `u_init` `phi>1e-12` 가드, `it+1<n_iter`·상위 norm 절단, 미사용 `safe_phi` 제거.
  4. `smart_router.py` / `solver_advisor.py`: `AUTO_MULTI_RHS_DIRECT_MAX_DOF_PARDISO=60_000`, `S05` 조건부 억제, 정적 하드웨어 프로브 캐싱, GMG Level 1+ Galerkin CSR 메모리 항, `has_subcell_vol_frac` GMG 점수 정합, `auto_crossover_dof` 노출.
- **Studio v4.0 정비**: `studio_track_compare.py`·`app/server.py` `splu`/`spsolve`→`factorize_sparse`, `preconditioner` 옵션 및 `direct_backend`/`effective_preconditioner` 반환; `examples_catalog.py` `M01~M14` 독스트링·`auto_crossover_dof`; `index.html` 중복 `btnRecommendSolvers` 제거(1개)·`#cmpPreconditioner`·`v3.31.0` 라벨; `main.js` `#lcContainer .lc-item`/`.lc-type`/`"displacement"` 셀렉터 수정·`auto_crossover_dof` 배너/메타·근거 서브텍스트; `style.css` `.advisory-list`/`.solver-sub-reason`.
- **`60 HTML` 오프라인 포털 현행화**: `benchmark_report_html.py`(`WHT-HTO v3.31.0`, 동적 `len(entries)`, 6-Stage 네비), `examples/benchmark_guides.py`·`stage0_intent_catalog.py`(`vs SciPy SuperLU` 출처, `pgd_preset` 통일, `use_pc_rb=True`, 이원 임계 `50k/6k` 정합).
- **검증**: `HTML_COUNT: 60` (`STALE_INDEX_HITS: 0`), `ruff check src tests examples app` `0 errors`, `node --check` `0`, `BTN_REC_COUNT: 1`, **`248 passed, 4 CUDA deselected`** (`38`개 모듈).

---

### Turn 77 — `2026-12-27` (`v3.32.0`: Studio v4.5 Precision CAE UI 리디자인 · 위저드/플로우차트/쉬운 API 허브 · 독립 HTML 오프라인 모드)
- **사용자 지시**: Studio UI를 최신 사양으로 신규 리디자인하고, 아주 쉬운 API 설명서·알고리즘 선택 플로우차트·벤치마크 요약·대화형 솔버 설정 위저드를 탑재하며, 백엔드 없이 HTML 더블클릭(`file://`)으로도 실행 가능하게 구현.
- **구현**:
  1. `app/static/vendor/three/`: `three@0.169.0` (`three.module.js`, `OrbitControls.js`) 로컬 벤더링.
  2. `app/server.py`: 루트 상대 정적 마운트(`/style.css`, `/js`, `/vendor`) + `WizardRecommendRequest` & `POST /api/wizard/recommend` (실제 `probe_hardware_profile`·`resolve_smart_solver_plan`·`recommend_solvers` 연동).
  3. `app/static/js/{guide_wizard_data,guide_wizard,offline_studio_boot}.js`: Classic Script 호환으로 `file://` CORS 오류 0, 4문항 솔버 설정 위저드(원클릭 Studio 적용 & Python 코드 생성), 5계층 인터랙티브 SVG 플로우차트+검색형 초보자 용어사전, 6종 쉬운 Python API 레시피+라이브 코드 생성기, 실측 벤치마크 요약+60 HTML 링크, 백엔드 미연결 시 HTML5 2D 투영 3D 캔버스 프리뷰 및 `/portal/`→`../../outputs/` 자동 변환.
  4. `app/static/{index.html,style.css,js/main.js,js/viewer3d.js,js/charts.js,js/api.js}`: 리사이즈 스플리터(`[`/`]`, `localStorage`), `Auto/Expert` 스위치 + 라이브 `Auto-Router` 요약 카드, 플로팅 KPI 바, 3점 조명/바닥 그리드/PNG 캡처, 차트 호버 크로스헤어·툴팁, 단축키 모달(`?`).
  5. `tests/test_studio_all_in_one.py`: `test_studio_v45_wizard_endpoint_and_dual_mode_static_assets` 추가.
- **검증**: `ALL_JS_OK`, `ruff check src tests examples app` `All checks passed!`, `BOM_FILES: 0`, `ROUTES_AND_WIZARD_OK`, Studio 4개 테스트 모듈 **`34 passed`** (전체 기준선 `249 passed, 4 CUDA deselected`).

---

### Turn 78 — `2026-12-28` (`v3.33.0`: Studio v4.6 백엔드 연결 버그 수정 · 단독 정·동해석 · 해석 전용 5종(`A01~A05`) · FEM vs 다중/1:1 `|B-A|` 비교 · 60 HTML 리포트 브라우저 · 오프라인 복셀 프리뷰)
- **사용자 요청**: (1) 백엔드 실행 후 프론트 실행 시에도 오프라인으로 표시되는 문제, (2) 위상최적화 외 단독 정해석/동해석 지원 + 해석 전용 3D 형상 모델 5종(`A01~A05`) + FEM vs 다른 알고리즘 / 임의의 두 알고리즘 1:1 비교, (3) 벤치마크 HTML 리포트 링크/브라우저, (4) 복셀 프리뷰 부재 개선.
- **근본 원인**: `app/static/index.html`의 `importmap`에 `"three/addons/controls/": "./vendor/three/"` 매핑이 빠져 `viewer3d.js`의 `OrbitControls.js` 임포트가 404 → ESM 전체 부트 실패 → `offline_studio_boot.js` 강제 진입. `offline_studio_boot.js`는 단순 와이어프레임 박스만 그려 복셀 프리뷰가 보이지 않았음.
- **구현**:
  1. `index.html`, `main.js`, `app/server.py`, `offline_studio_boot.js`: `importmap` 수정 + `__WHT_ESM_BOOTED__` 즉시 설정 + `CORSMiddleware` + `GET /api/health` + 연결 상태 배지(`#backendStatusBadge`) + `file://` 시 실행 중 백엔드 자동 감지/전환 배너.
  2. `src/wht_hto/examples_catalog.py`: `ANALYSIS_MODEL_CATALOG` (`A01` 리브 L-브래킷, `A02` 원형 홀 클레비스 판, `A03` 계단형 I-형강, `A04` 아치 포털 프레임, `A05` 중공 윈도우 로봇 암) 추가 (`M01~M14` 14종 불변).
  3. `src/wht_hto/studio_analysis.py` 신설: `run_standalone_analysis`(정해석 7키+`auto`/SPCD/멀티LC, 동해석 5키: `dyn_fem_modal`/`dyn_cms`/`dyn_td_modal`/`dyn_spacetime_pgd`/`dyn_esl_peak`, `audit_checks` 5항목) 및 `run_analysis_comparison`(`vs_fem` / `pair_ab` 1:1 `|B-A|` 차이장 `diff_viewer_payload`), `GET /api/analysis/models`, `POST /api/analysis/run`, `POST /api/analysis/compare`.
  4. `index.html`, `style.css`, `api.js`, `viewer3d.js`, `charts.js`, `main.js`, `guide_wizard_data.js`, `guide_wizard.js`, `offline_studio_boot.js`: `#btnAnalyze`(단독 정/동해석), `von_mises`/`disp_mag` + 실제 `MPa`/`mm` 컬러바, `[단독 해석 비교 (A01~A05)]` 서브탭 + `[A]/[B]/[|B-A|]` 버튼 + 동적 `U(t)` 차트, `GET /api/portal/reports` + `#btnOpenReports` 60 HTML 검색·필터 브라우저, 오프라인 depth-sorted 3D 표면 복셀 프리뷰 렌더러.
  5. `tests/test_studio_standalone_analysis.py` 신설 (+6건, `importmap` 실파일 검증 포함).
- **검증**: JS 7파일 `node --check` `EXIT=0`, `ruff check src tests examples app` `All checks passed!`, `BOM_FILES: 0`, **`255 passed, 4 deselected in 161.24s`** (`39`개 모듈).

## Turn 79 (2026-12-28) — `v3.34.0`: 실제 곡면 CAD(`A01~A05`) · 오픈소스 `Gmsh` Tet4 적합 / ITD 서브셀 헥사 / 0-1 복셀 3-메쉬 선택 & 교차 비교 (`Studio v4.7`)
- **사용자 요청**: `A01~A05`를 실제 곡면 CAD 기반으로 준비하고, ITD 헥사+외형 서브셀 / 테트라 메쉬 / 0-1 복셀 3-메쉬 선택 및 비교 기능 탑재. 테트라 메싱은 오픈소스 전문 라이브러리(`gmsh`) 사용 지시.
- **주요 구현**:
  1. `scripts/generate_cad_benchmarks.py` + `data/cad/a01~a05.{stl,_tet4.msh}` (10개 파일, OCC 체적 대비 `0.00~0.39%`).
  2. `pyproject.toml`(`"gmsh>=4.13"` → `gmsh 5.0.0`) + `src/wht_hto/geometry/cad_tet_mesher.py`: 임시 SciPy Delaunay 제거 및 thread-safe 오픈소스 `gmsh`(`_GMSH_LOCK`, `interruptible=False`, `stl_path` 직독/임시 Binary STL 폴백) 전면 교체.
  3. `src/wht_hto/examples_catalog.py` + `src/wht_hto/studio_analysis.py` + `app/server.py`: `mesh_mode="auto"|"itd_hex"|"tet4"|"voxel"`, `compare_mode="cross_mesh"` 및 이종 `pair_ab`(`"<mesh>::<algo>"`), ITD `elem_vol_frac` 단일 스케일링 보장(이중 곱셈 차단), `cad_overlay`/`vol_err_pct`/`n_cut_cells` 연동.
  4. Studio v4.7 (`viewer3d.js`, `api.js`, `index.html`, `main.js`, `guide_wizard_data.js`): `renderSurfaceMesh`·`renderCadOverlay`·ITD 컷셀 하이라이트, `#meshMode`/`#chkCadOverlay`/`#acMeshMode`/`cross_mesh` UI 및 행 클릭 3-메쉬 전환.
  5. CLI 실증(`examples/stage0_fe_validation/cad_itd_vs_tet4_comparison.py`) + PRD/TDD 단위·통합 테스트 5건(`tests/test_studio_standalone_analysis.py`: `6 → 11`).
- **실측 벤치마크**:
  - `A01` 정해석(CAD `2,243,522.0 mm³`): `Tet4(Gmsh)` `C=4.86 (ΔVol 0.14%, 16.9ms)` vs `ITD+ITD` `C=5.31 (ΔVol 1.00%, 0 B K)` vs `ITD FEM` `C=5.31 (0.00% 차이)` vs `0/1 복셀` `C=5.88 (ΔVol 0.51%)`; 동해석 `f1`: `923.2 / 833.0 / 796.4 Hz`.
  - `A02` 정해석(CAD `1,454,973.7 mm³`): `Tet4(Gmsh)` `C=5.02 (ΔVol 0.39%, 12.5ms)` vs `ITD+ITD` `C=5.70 (ΔVol 0.00%, 131.3ms, 0 B K)` vs `0/1 복셀` `C=5.95 (ΔVol 1.03%)`; 동해석 `f1`: `958.6 / 840.5 (1D-TD 894.9) / 836.8 Hz`.
- **검증**: JS 7파일 `node --check` `EXIT=0`, `ruff check src tests examples app` `All checks passed!`, `BOM_FILES: 0`, 전체 CPU 회귀 **`260 passed, 4 deselected in 199.11s`** (`39`개 모듈).

## Turn 80 (2026-12-28) — `v3.34.1`: Studio `v4.7` 3D 변형량 스케일링 & 원형 고스트 비교 추가
- **사용자 요청**: "변형량 스케일링 하는 기능이 없던데 추가하자."
- **주요 구현**:
  1. 백엔드 실변위 벡터 노출(추가 해석 0회, 유효숫자 5자리): `cad_tet_mesher.py::build_tet4_surface_payload(..., node_disp=...)`, `studio_analysis.py`(`_fmt_sig5`, `_element_disp_vectors`, `ux/uy/uz`, `has_displacement`), `api.py`(`OptimizationResult.u_glob`, `to_web_payload`에 `ux/uy/uz` & `has_displacement`).
  2. Three.js 변형 렌더링(`viewer3d.js`): `undeformedGroup` 신설, `renderVoxels`/`renderSurfaceMesh`에 `deformScale`·`showUndeformed` 연동(단면 클리핑 원형 좌표 기준 고정, 요소 엣지·법선 동시 갱신, 반투명 원형 고스트).
  3. Studio UI(`index.html`, `main.js`): `#viewTools`에 `#slDeformPct`(0~25%), `#deformFactor`(직접 배율 입력 양방향 동기), `0×`/`1×`/`자동 10%` 프리셋 버튼, `#chkUndeformed`(원형 고스트) 추가.
  4. 회귀 테스트 추가: `tests/test_studio_standalone_analysis.py::test_deformation_displacement_vectors_hex_tet4_and_to` (`11→12`).
- **검증**: JS 7파일 `node --check` `OK`, `ruff check src tests examples app` `All checks passed!`, `BOM_FILES: 0`, Studio 4모듈 **`41 passed` (`78.42s`)**, 전체 CPU 회귀 실행 중(`261 passed, 4 CUDA deselected` 확인 후 커밋·푸시).

## Turn 81 (2026-12-29) — `v3.34.2`: 진성 8절점 H8 연속 요소 변형 렌더링 (강체 블럭 이동 → 실제 굽힘·전단·비틀림 왜곡)
- **사용자 피드백**: "변형 스케일을 하니까 요소의 변형이 표현되지 않고 사각 블럭가 이동되는 그런 모양으로만 나오네?"
- **원인**: 헥사(`itd_hex`/`voxel`/TO)에서 `InstancedMesh` 박스 중심만 요소 평균 변위(`ux, uy, uz`)만큼 강체 평행이동시켰기 때문에 요소 8코너 왜곡이 표현되지 않고 틈새가 발생함.
- **조치**:
  1. `studio_analysis.py`·`api.py`: `grid_shape` + little-endian `float32` Base64 전체 절점 변위장 `grid_node_disp_b64` 추가.
  2. `viewer3d.js`: `decodeFloat32Base64` (`DataView` 엔디안 안전) + `deformedHexGroup` 신설. `deformScale > 0`일 때 강체 `InstancedMesh`를 숨기고 공유 코너 절점을 직접 이동한 외향 CCW 6면 노출면 스킨(`BufferGeometry`) + 변형 사각 엣지(`LineSegments`) + `disp_mag` 정점별 부드러운 `pasteljet` 컨투어 + 반투명 원형 고스트 렌더링.
  3. `main.js`: `res._decodedGridDisp` 지연 캐싱 후 `renderVoxels`로 전달.
  4. `tests/test_studio_standalone_analysis.py`: `grid_node_disp_b64` 길이·유한성·고정단 `0.0` 검증 추가.
- **추가 요청 (컨투어 불투명도)**: "그리고 컨투어가 투명한 상태로 나오는데 안투명하게도 되어야지."
  - 원인: (1) `BoxGeometry(voxelSize * 0.965)`의 3.5% 틈새로 배경/내부선 비침, (2) `renderCadOverlay`·`undeformedGroup`의 반투명 채움(`opacity: 0.11~0.14`)이 컨투어 위를 덮음, (3) 컨투어 불투명도 UI 부재.
  - 조치: 복셀 박스 `1.000×` 밀착 + `polygonOffset`, CAD/원형 오버레이를 **외곽선 전용**으로 변경, `#slOpacity`(20~100%, 기본 100% 완전 불투명) + `불투명`/`투명(55%)` 버튼 추가(`viewer3d.js`, `index.html`, `main.js`).

## Turn 82 (2026-12-29) — `v3.35.0`: `+1 반복` 연속 정합성 복구 · UI→Backend 설정 연결 전수 수정 · 추천 솔버 우클릭 컨텍스트 메뉴 수동 적용
- **사용자 요청**:
  1. "+1 반복 해석을 해서 60회 하는 것과 반복수 제어 60회 하는것이 결과가 위상최적화 다르게 나오네?" → "네. 진행합니다. 그 외에도 UI의 솔버, 고급, 그외에 설정이 적용되도록 연결이 잘 되어 있는지 확인해주세요."
  2. "알고리즘 변경하면 그게 적용되는지 모호하더라. 그리고 추천 알고리즘 리스트에서 컨택스트 메뉴로 적용 기능을 추가하고 적용하면 왼쪽 패널의 세팅을 해당 알고리즘 조합으로 적용한 세팅으로 자동 변경하는 (매뉴얼로 변경되고) 기능을 구현하자."
- **주요 구현**:
  1. **`+1 반복` 연속 정합성 복구 (`src/wht_hto/api.py`, `examples_catalog.py`, `app/server.py`)**: `OptimizationResult.rho_design_3d` 원본 설계변수 보존으로 이중 필터링 제거, `continue_state`(`completed_iters`, `total_iters_ref`, `last_beta`, `last_c_scale`, `last_stress_c_k`) 인계, NLopt `maxeval = n_inner + 1` + 이미 feasible한 연속 설계변수의 강제 축소 억제, `A01~A05` `warm_start_job_id` `KeyError` 수정. (참고: NLopt C++ `LD_MMA`/`LD_CCSAQ` 내부 moving asymptote는 직렬화 불가하므로 OC는 `<1e-10` 완전 일치, NLopt는 이중 필터링 없는 실제 1스텝 연속 실행 보장.)
  2. **UI→Backend 누락 연결 복구 (`app/server.py`, `examples_catalog.py`, `studio_analysis.py`, `main.js`)**: `#meshMode`→`RunJobRequest`(`tet4`는 SIMP TO에서 `itd_hex` 안전 매핑), `#pgdPreset`·`#chkChidenn`→`StandaloneAnalysisRequest`, `_getStudioFormStateForGuide()` `getSelectedSymmetry()` 통합.
  3. **솔버 적용 상태 명확화 & 컨텍스트 메뉴 (`index.html`, `style.css`, `main.js`)**: 추천 솔버 테이블 행 우클릭 컨텍스트 메뉴(`#solverContextMenu`: 수동 적용 / Auto 복원 / 근거 보기), 적용 시 좌측 패널 `[솔버·고급]` + `전문가(수동 제어)` 자동 전환 + 컨트롤 플래시(`.ctrl-applied-flash`) + 행 하이라이트(`.solver-row-applied`), 하단 상시 활성 솔버 요약 바(`#activeSolverBadgeBar`), `AUTO SAFE ↔ MANUAL · 수동` 배지(`#solverModeBadge`), `#btnResetSolverAuto`, 실행 결과 `kpiStrip` 조합 태그(`_formatAppliedSolverTag`).
  4. **테스트 +5건**: `test_oc_continue_step_by_step_exact_parity`, `test_nlopt_plus_one_continuation_takes_real_step_and_a01_supported`, `test_ui_mesh_mode_wiring_in_to_request`, `test_studio_solver_context_menu_and_active_bar_contract`, `test_standalone_static_pgd_preset_and_chidenn_wiring`.
- **검증**: 전체 CPU 회귀 **`265 passed, 4 deselected`**(`193.65s`) + UI 계약 테스트 추가 후 Studio 4개 모듈 **`39 passed`**(`41.56s`, 총 **`266 passed, 4 CUDA deselected`**), `JS_OK`, `ruff check` `All checks passed!`, `BOM_FILES: 0`, 라이브 스모크(`track_a_td_base base True`, `LIVE_HAS_CTX: True`, `LIVE_HAS_BAR: True`).

## Turn 83 (2026-12-29) — `v3.35.1`: `v3.35.0` 독립 코드 리뷰 16건 (`P1 5 · P2 7 · P3 4`) 전수 수정
- **배경**: 커밋 `4fa14d7`에 대한 독립 read-only 코드 리뷰 결과 **P0 0건 · P1 5건 · P2 7건 · P3 4건** 보고 → 전수 수정 진행.
- **주요 수정**:
  1. `api.py`: OC 최종 반복 post-update `on_step(..., replace_last=True)`·`best_state_track` 동기화, OC/NLopt `_project_rho_preview`·OC 루프 `prev_beta_cont` 하한 적용(`beta` 역행 차단), 2-Stage Beyond-ESL `stage1` `continue_state` 승계(`last_c_scale=0.0`), NLopt 취소 시 `opt_nl.last_eval_count` 기록.
  2. `examples_catalog.py`·`studio_analysis.py`·`server.py`: TO `mesh_mode` 실제 적용값 보고, `use_chidenn`을 `resolve_smart_solver_plan`에 전달·비-TD/FEM 정직 보고, `track_a_td_bal_itd`·`dyn_td_modal`·`dyn_spacetime_pgd` 연동, warm-start `mesh_mode` 불일치 가드·`last_c_scale` 조건부 리셋, `SolverRecommendRequest.mesh_mode` 추가, `replace_last`·`total_steps_est` 보정.
  3. `solver_advisor.py`·프론트엔드(`main.js`, `guide_wizard_data.js`, `offline_studio_boot.js`, `index.html`): `_formatAppliedSolverTag` `"+ITD"` 오매칭/중복 제거, `_matchesAppliedCandidate` 수동 편집/위저드 `appliedSolverId` 해제, `fem_3d` 요약 정리, `btnSolverSimple` 경고, Auto 노드 `chkPcRb: false`, `#dynAlgo`/CAD/SPCD 추천 반영, 컨텍스트 메뉴 외부 우클릭 닫힘, 버전/오프라인 대칭 동기화.
  4. 테스트 +2건 및 확장: `test_oc_continue_beta_monotonic_and_final_frame_matches_rho`, `test_nlopt_chained_plus_one_and_cancel_completed_iters`, `test_ui_mesh_mode_wiring_in_to_request`, `test_standalone_static_pgd_preset_and_chidenn_wiring`.
- **검증**: 전체 CPU 회귀 **`268 passed, 4 deselected in 172.39s`** (`39`개 모듈), `ruff 0`, `JS_OK`, `BOM_FILES: 0`, 라이브 스모크(`AUTO+CH: track_a_pcg True`, `FEM+CH: track_fem False`, `REC_TET4: unstructured_tet4 track_fem_pardiso`).

## Turn 84 (2026-12-29) — `v3.36.0`: 물리 정확성 3대 업그레이드 (`Gmsh Tet10` · Mode-Acceleration · `use_chidenn` 응력/에너지 정합화 · 4-GP/8-GP 가우스점 응력)
- **사용자 요청**: 정확성 논란 진단 후 `gmsh` 최신 버전(`5.0.0` 이미 최신 확인) 대신 **1번(`Tet10` 2차 사면체 + Kratos `3D10N` 교차 검증) + 2번(모드 가속 보정 · `use_chidenn` 응력/에너지 정합화) + 3번(가우스점 최대 응력)** 일괄 실시.
- **주요 구현**:
  1. `unstructured_mesh.py` · `hidenn_fem_solver.py`: Canonical `tet10` (Gmsh `11` → Kratos `3D10N` **`8↔9` 스왑**), 4-GP Hammer-Stroud `Ke`(30×30) & `elem_volumes`, **11-점 Keast 4차 정확도 SPD 일관질량**(30×30, Zienkiewicz `[6,1,1,1,-4,-6;32,16]/420` **`4.34e-19`** 일치, row-sum 음수 질량 `-0.05` 차단), `assemble_consistent_M`, `compute_element_von_mises_gp`.
  2. `cad_tet_mesher.py`: `generate_tet10_from_surface_mesh`(`setOrder(2)`, 음의 체적 시 `1↔2, 4↔6, 8↔9` 동시 스왑, 4-GP 야코비안 안전 복원), `extract_tet_boundary_surface`(외곽면 4 서브-삼각형 분할), `solve_tet_modal_transient`(`tet10` 일관질량 + `tet4`/`tet10` **Mode-Acceleration 정적 잔차 보정**).
  3. `mesh_model.py` · `responses.py` · `chidenn_1d_basis.py` · `chidenn_td_solver.py`: `unit_h8_gp_stress_matrices` (`S0_gp`) / `compute_element_von_mises_gp_3d` (8-GP), `phi_mid/dphi_mid/phi_gp2/dphi_gp2` + `CHiDeNNTDSolver3D.compute_element_von_mises(..., return_gp_max=True)`.
  4. `examples_catalog.py` · `studio_analysis.py` · `solver_advisor.py` · `app/server.py` · Studio UI(`index.html`, `main.js`, `guide_wizard_data.js`): `tet10` 전 경로 연동(`_TET10_CACHE`), `dyn_fem_modal` Mode-Acceleration, `use_chidenn=True` 후처리 정합화, `vm_gp_max_mpa`/`vm_gp_p99_mpa` 리포팅 및 KPI `GP max` 표기.
- **Kratos `10.4.4` 독립 검증 발견**:
  - `3D10N` 강성: Kratos `10.4.4`는 내부 4-GP 표를 8자리(`0.58541020`, `0.13819660`)로 절사 → full-FP64 `sqrt(5)`와 `~1.1e-8`, 8자리 동일 좌표 시 `1.06e-16` 일치.
  - `3D10N` 일관질량: 우리 Keast-11은 이론해 `4.34e-19` 엄밀 SPD(`min_eig=0.007276 > 0`), 반면 Kratos 내장 `CalculateMassMatrix`는 `29.7143/420`, `min_eig=-3.0e-17` 특이행렬.
- **실측 벤치마크**:
  - `10×2×2` 외팔보 STL (Timoshenko `0.28794 mm`): `Tet4 = 0.09713 mm (66.27% 오차, vm 6.956 MPa)` → **`Tet10 = 0.28285 mm (1.77% 오차, 37× 개선, vmC 10.332 / vmGP 12.660 MPa)`**.
  - `A01~A05` 실제 OCC CAD (전 5종 `Tet10 ΔVol = 0.0%`): `A01` `C 4.86→5.71`, `A02` `C 5.02→5.82`, **`A03` `C 50.21→80.50 (+60.3%), d 0.0512→0.0836 (+63.3%), vmC 4.24→6.51 / vmGP 8.22 (+93.9%)`**, `A04` `C 1.43→1.70`, `A05` `C 73.07→82.63`.
- **검증**: 신규 `tests/test_tet10_and_accuracy_upgrades.py` **`7 passed in 17.02s`**, 전체 CPU 회귀 **`275 passed, 4 deselected in 240.10s`** (`40`개 모듈), `ruff check src tests examples app` **`All checks passed!`**, `JS_OK`, `BOM_FILES: 0`.

## Turn 85 (2026-12-30) — `v3.37.0`: TO `0/1` Kratos `10.4.4` 정적+모달 자동 검증 배지 · ASME V&V 20 3단계 메쉬 수렴성(h-Refinement) 체크
- **사용자 요청**: "다음 작업 실시" (직전 제안 로드맵 4번).
- **주요 구현**:
  1. `src/wht_hto/api.py` · `examples_catalog.py`: 기존 `verify_with_kratos()`의 정적 검증 누락(`kr_u=self.max_disp_mm` 자기 대입) 해소 → 실제 `run_kratos_static_verification` + `run_kratos_eigenvalue_verification`(`fixed_dofs` 일치, 유클리드 노름 `||u_i||_2` 비교) 실행. `OptimizationResult`에 `fixed_dofs`/`representative_force_glob`/`kratos_verification` 추가, `DesignProblem.solve(..., auto_verify_kratos_binary=False, kratos_solid_threshold=0.45)` 추가. `KratosVerificationReport`에 `static`, `material_mode`, `binary_vol_frac`, `grayness_mnd_pct`, `compliance_gap_pct`, `verdict(PASS|WARN|FAIL)` 추가.
  2. `src/wht_hto/verification/mesh_convergence.py` (신규) · `verification/__init__.py` · `__init__.py`: `tet10`/`tet4`/`itd_hex`/`voxel` 전 4종 3단계(`Coarse→Medium→Fine`) h-Refinement 실행, $h=(V/N_e)^{1/3}$, 변화율 `Δu₂₁%/ΔC₂₁%/Δσ_GP₂₁%`, 고정점 관측 수렴 차수 `p_obs`, Richardson 외삽해, ASME `GCI_fine%`, `CONVERGED|MARGINAL|NOT_CONVERGED` 판정.
  3. `app/server.py` · `app/static/{index.html,js/api.js,js/main.js}`: `RunJobRequest.auto_verify_kratos`, `POST /api/jobs/{job_id}/verify/kratos`(기본 `binary`, `#slRho` 임계값 연동), `POST /api/analysis/mesh-convergence`(409 가드), `#btnMeshConvergence`, `#chkAutoKratos`, `#meshConvCard`, `#kratosBadge` 상세 배지.
- **실측 확인**:
  - `A01 Tet10` 3단계 수렴성: `3,198 → 3,412 → 3,810 el`, `d = 0.008855 → 0.008856 → 0.008860 mm`, `Δu₂₁ = 0.045%`, `ΔC₂₁ = 0.025%` → **`CONVERGED`**.
  - 미수렴 10회 OC (`Mnd = 20.15%`): `ρ ≥ 0.45` 이산화 시 `bin_vf = 0.15` 체적 붕괴로 **`FAIL`** (`f_gap 98.611%`, `u_gap 90.555%`, `C_gap 90.201%`, `vm_kr 4.582 MPa`)을 정직하게 탐지.
- **검증**: 신규 `tests/test_kratos_binary_and_mesh_convergence.py` **`4 passed in 13.89s`**, 전체 CPU 회귀 **`279 passed, 4 deselected in 254.03s`** (`41`개 모듈), `ruff 0`, `JS_OK`, `BOM_FILES: 0`.

## Turn 86 (2026-12-30) — `v3.37.1`: `v3.36.0–v3.37.0` 독립 코드 리뷰 8건 전수 수정 및 커밋·푸시
- **독립 코드 리뷰 결과**: `CRITICAL 1 · MAJOR 3 · MINOR 3 · NIT 1` 전수 수정 완료.
  1. `[CRITICAL]` `unstructured_mesh.py`: `meshio` Gmsh `tetra10` 중복 `(8,9)` 스왑 제거(`meshio`가 이미 VTK/Kratos 순서 반환).
  2. `[MAJOR]` `verification/mesh_convergence.py`: `_solve_observed_order`의 정확한 $p>0$ 존재 조건(`|eps32/eps21| > ln(r32)/ln(r21)`) + 단조 이분법(`abs(...)` 접기 제거), `1e-4` 상대 플래토 가드, 원시 FP64 지표 전달, `diverging`의 `"CONVERGED"` 판정 차단.
  3. `[MAJOR]` `studio_analysis.py`: 동해석(`dyn_td_modal`, `dyn_spacetime_pgd`) `use_chidenn=True` 후처리 `td_solver` 전달 연결(두 호출처 모두).
  4. `[MAJOR]` `api.py`: SPCD 지배 케이스일 때 타 Force 케이스 폴백 대입(`f_rep_glob`/`u_glob` 불일치) 차단.
  5. `[MINOR/NIT]`: `app/server.py` 업로드 CSV `profiles_dir` 전달, `main.js` `state.running` 잠금 & `escapeHtml(pTxt)`, `examples_catalog.py` `tet10` `target_h` 하한 `min(span)/10 → /18`, 독스트링 `tet10` 반영.
- **회귀 테스트 추가**: `test_meshio_gmsh_tet10_no_double_swap`, 비균일 $O(h^1)$·발산·플래토·0.16% 성장 판정.
- **검증**: 전체 CPU 회귀 **`280 passed, 4 deselected in 384.45s`** (`41`개 모듈), `ruff check src tests examples app` **`All checks passed!`**, `JS_OK`, `BOM_FILES: 0`.

## Turn 87 (2026-12-30) — `v3.38.0`: 로드맵 #5 (`Hex8 Q1M6/B-bar`) & #6 (3D 선형 좌굴 해석) 완료 + HiDeNN 5대 개선 과제 도출
- **사용자 요청**: `1, 2, 3` (커밋·푸시 `v3.36.0–v3.37.1` + 독립 코드 리뷰 + 로드맵 #5·#6) → "남은 작업 진행" → "단순히 테스트만 할 것이 아니라 결과로 부터 hidenn 기법의 개선 필요 사항을 찾아야하지 않아?"
- **주요 구현**:
  1. `mesh_model.py`, `hidenn_fem_solver.py`, `chidenn_td_solver.py`: `HexFormulation=("standard"|"b_bar"|"q1m6")`, 정형 `unit_h8_b_bar_stiffness_and_stress`·`unit_h8_q1m6_stiffness_and_stress`(9-DOF 버블 정적 응축 + 응축 8-GP `S0_gp`), 비정형 왜곡 Hex8 패치 정합 `(det J0/det J) J0^{-1} dN_inc_dxi`, `CHiDeNNTDSolver3D._ke_h8_24` CCW↔lex 순열(`0,4,3,7,1,5,2,6`).
  2. `solvers/buckling_solver.py` (신규): `LinearBucklingResult`, `assemble_geometric_stiffness_hex8`(8-GP `S0_gp`, Ferrari-Sigmund void 절단), `assemble_geometric_stiffness_unstructured`(`tet4` 1-GP / `tet10` Keast-11 / `hex8` 8-GP), 단일 SPD `factorize_sparse(K_ff)` 재사용 `eigsh(-K_G_ff, M=K_ff, Minv=K_ff^{-1}, which="LA", tol=1e-12)` + 소규모 `eigh` + `ArpackNoConvergence` 복구 + 역하중 `reverse_load_factors` + 잔차 계산.
  3. `__init__.py`, `api.py`(`OptimizationResult.check_buckling()`), `examples_catalog.py`, `studio_analysis.py`(`run_standalone_buckling()`), `app/server.py`(`POST /api/analysis/buckling` 409 가드), Studio UI(`api.js`, `index.html`, `main.js`: `#hexFormulation`, `#btnBuckling`, `#bucklingCard`).
  4. 신규 테스트 `tests/test_hex_q1m6_bbar_and_buckling.py` (4건).
- **실측 벤치마크**:
  - `L/h=10` (`12×1×2`, `200×10×20`): `Hex8-standard -24.67% → Hex8-Q1M6 -1.89%` (`C-HiDeNN p=2` `axes=(T,F,F)`: `-5.29%`); `12×3×3` 전축 `C-HiDeNN p=2`: `-1.72%` (`238 iters`, `0.71s`).
  - `ν=0.499`: `10×2×2` `standard 0.1476 → B-bar 0.4348 (2.95×) / Q1M6 0.4803 mm (3.25×)`; `10×3×3` `C-HiDeNN-PCG -24.63%` (`600 iters 미수렴, res=1.12`).
  - Euler 기둥 `300×20×10`: `Hex8 Q1M6 λ₁=3.22802 vs 3.19848 (0.923% 오차)`, `M2=12.863, M3=29.207, M4=81.993`, `Tet10 < 3%`, 3D 고정단 포아송 횡압축 반전(`λ=+55,094`, `reverse=-3.228019`).
- **HiDeNN 5대 차기 개선 과제 (`v3.39.0` 후보)**: ① `p`-Multigrid (`C-HiDeNN p=2 → p=1 GMG/Warp/PARDISO`), ② 1D 분리형 `B-bar` (`ν=0.499` 잠김·미수렴 해소), ③ `n=2` 얇은 축 패치 활성화 + `solid-void` 재료 인식 패치 클리핑, ④ `Tet10`/`Hex8 Q1M6` `r`-adaptivity (`dC/dX`), ⑤ 동적/좌굴 `C-HiDeNN` 일관질량·행렬-프리 `K_G` 연동.
- **검증**: 신규 **`4 passed in 68.90s`**, 전체 CPU 회귀 **`284 passed, 4 deselected in 501.33s`** (`42`개 모듈), `ruff 0`, `JS_OK`, `BOM_FILES: 0`.

## Turn 88 (2026-12-31) — CLI 상태줄 최적화 및 `v3.39.0`: HiDeNN 5대 핵심 업그레이드 완료
- **사용자 요청**: 상태줄 오류(`exit status 1`) 및 지연 최적화 우선 수행 → HiDeNN 5대 핵심 개선 과제(`4qjs` / `4`) 일괄 구현·검증·문서 동기화·커밋·푸시.
- **CLI 상태줄 최적화 (`C:\Users\GOODMAN\Apps\Antigravity Statusline\statusline.ps1`, `settings.json`)**:
  - UTF-8 BOM(`EF-BB-BF`) 및 Nerd Font 아이콘 보존, `-NonInteractive` 적용, 백업본(`*.bak_20261231`) 유지 → 평균 지연 `6,590.3 ms → 1,349.0 ms` (`4.9×` 가속, `EXIT=0`).
- **`v3.39.0` 주요 구현 (7개 소스 파일 수정 + 1개 테스트 모듈 신설)**:
  1. `solvers/chidenn_1d_basis.py`: `_cubic_bspline_deriv` + `_mls_1d_weights_and_deriv` **해석적 1D MLS 도함수** 및 조건부 정칙화(`cond > 1e12`), `active_elem_mask` 연속 활성 구간 패치 클리핑, `Me_1pt/De_1pt/Se_1pt` 1점 감차행렬 사전 계산.
  2. `solvers/chidenn_td_solver.py`: `use_chidenn=True` 임계 `n≥3→n≥2`, `reduced_volumetric=False` 기본(1D 분리형 `B-bar`: 2μ 3점 + λ 1점, `SeparatedOperator3D` `c11_terms/lam_terms/mu_terms`), `material_aware_mask=None` 기본(`solid-void` 계면 로컬 SPD `H8/B-bar/Q1M6`), 행렬-프리 `matvec_M`·`matvec_KG` 신설, 미사용 변수 `u0_Mx1` 제거.
  3. `solvers/gmg_preconditioner.py`: `GeometricMultigridPreconditioner3D` 내 symmetric SPD `p`-Multigrid (`p=2 C-HiDeNN → p=1 H8 GMG` Galerkin/V&W-Cycle/Warp/PyPARDISO 최하위 직접해).
  4. `solvers/hidenn_fem_solver.py`: JAX FP64 `compute_node_coordinate_sensitivity` (`tet10`, `hex8 b_bar`, `hex8 q1m6` 정적 응축 포함) 및 `rebuild_stiffness_from_coords` 정식화 분기 수정.
  5. `solvers/buckling_solver.py`, `studio_analysis.py`, `__init__.py`: `solve_linear_buckling_chidenn`(`0 B 3D K / K_G`, 단일 `p`-Multigrid 재사용) 신설·export, `dyn_td_modal` 일관질량 `td.matvec_M` 정규화.
  6. `tests/test_hidenn_v339_upgrades.py` (신규 4건): `n≥2` & 재료 인식 패치 SPD/RBM, `p`-Multigrid 대칭/반복 절감 & `ν=0.499` 분리형 `B-bar`, `dC/dX` FD 대조, `matvec_M`/`matvec_KG`/Euler 좌굴 검증.
- **실측 벤치마크 (전후 비교)**:
  - 1D 기저 정밀도 (FD+무조건 `1e-13` 리지 → 해석적 MLS+조건부 리지): `POU 1.49e-13 → 0.0`, `∑dφ 1.77e-11 → 1.39e-17`, `Se row-sum 1.41e-11 → 3.30e-17`, 3D 재료 인식 RBM `3.12e-9 → 5.573e-15`.
  - 얇은 축 `12×2×2 L/h=10`: `-5.29% → -1.83% (w=0.56535 vs 0.57589 mm, 25 iters)`.
  - `p`-Multigrid `12×3×3 L/h=10`: `BJ 188 iters (0.461s) → pMG-V 36 iters (1.384s, 5.2×↓) / pMG-W 36 iters (1.326s)`, `sym=1.29e-12` (`K_p2=0.0`).
  - 비압축 `ν=0.499 10×3×3` (Timoshenko `0.57657 mm`): 기존 `PCG -24.63% (600it 미수렴, res=1.12)` → **`PCG B-bar 0.56625 mm (-1.79%, 300it, res=1.69e-6)`**, `TD B-bar 0.43814 mm (8m, 4 ALS) / 0.56290 mm (-2.37%, 12m, 6 ALS)`.
  - `HiDeNNFEMSolver3D` `dC/dX` vs 중앙차분 FD: `b_bar 2.671e-8`, `q1m6 4.949e-8`, `tet10 3.243e-8`.
  - 행렬-프리 `C-HiDeNN p=2` Euler 좌굴 (`300×20×10`, `16×2×2`): `λ₁=3.23031 vs 3.19848 (+0.995%, k_mem=0.0 MB, max_res=9.93e-9, 53.96s)`.
- **검증**: 대상 테스트 `15 passed, 1 skipped`, 전체 CPU 회귀 **`288 passed, 4 deselected in 367.08s`** (`43`개 모듈), `ruff check src tests examples app` **`All checks passed!`**, `BOM_FILES: 0`.
