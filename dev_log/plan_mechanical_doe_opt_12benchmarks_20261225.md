# Stage P — 대표 기구 설계 12종 파라메트릭 DOE · 최적화 실증 스위트 준비 계획서 (`P01~P12`)

> **문서 버전**: `v1.0.0` | **작성일**: `2026-12-25` | **연계 기준선**: `WHT-HTO v3.15.0` (`MASTER_PLAN_PRD_TDD.md`, Stage 0 `H01~H16`)  
> **핵심 목표**: 통상의 기구 설계에서 흔히 사용하는 **잘 알려진 12종의 기계 요소·로봇 구조물 예제**를 대상으로, 설계 변수 변화에 대한 **Full 3D FEM DOE 해석** vs **HiDeNN 계열 초고속 추론(`Track B / C / D / E`, `+ITD`)**의 **정확도(원시 물리량 1:1 대조) · 속도(손익분기 포함) · 파라메트릭 최적화 수렴성**을 동일한 규격의 **이중 보고서(DOE 보고서 + 최적화 보고서)**로 실증합니다.

---

## 1. 공통 실증 컨셉: 1예제 = 2종 표준 보고서 + 4패널 대시보드 + HTML 포털

모든 예제(`P01~P12`)는 예외 없이 **동일한 설계·검증·보고 규격**을 따르며, **모킹(Mocking) 및 Zero-Shot 단독 인증을 엄격히 금지**합니다.

### 1.1 Report A — 파라메트릭 DOE 비교 보고서 (`pXX_<slug>_doe_report.md`)
1. **설계 변수 정의 및 데이터 누수 차단**:
   - 실제 치수·두께·홀 반경·강성비·주파수 등 기구 설계 변수 $\mathbf{p} = (p_1, p_2[, p_3])$ 정의
   - **Train 매듭**(오프라인 사전학습 전용) vs **미학습 DOE 검증점(25~36점: ID 층화 샘플 + OOD 코너 외삽점)**을 엄격 분리
2. **원시 물리량 1:1 대조표 (대표 ID · OOD · 최악 점)**:
   - 모든 표는 `| 비교 항목 (물리량 · 단위) | 기준값 Ref (FEM / Kratos / 해석해) | 비교값 Test (Track) | 절대차 Δ (Test - Ref) | 상대오차 / 정확도 | 차이 원인 요약 |` 형식 통일
   - 대상 물리량: 최대 변위 $u_{\max}$ (`mm`), 컴플라이언스 $C$ (`N·mm`), 등가응력 $\sigma_{\text{vM}}$ P99/Max (`MPa`), 1차 고유진동수 $f_1$ (`Hz`), 질량 (`g`), 안전율 `SF`
3. **DOE 집계 정확도 및 순위 일치도**:
   - 최대/평균 상대오차(`%`), 결정계수 $R^2$, Spearman 순위 상관계수 $\rho_s$, Top-1 / Top-3 최적 후보군 일치율
4. **속도 · 경제성 · Kratos 교차검증**:
   - 단일 호출 온라인 가속비(`×`), **총 DOE 벽시계 시간 비교**($T_{\text{off}} + N_{\text{DOE}} \cdot T_{\text{on}}$ vs $N_{\text{DOE}} \cdot T_{\text{FEM}}$), 손익분기 호출 수 $N_{\text{be}}$
   - 대표 DOE 점에 대한 `Kratos Multiphysics 10.4.4` 독립 정적/고유치/과도 교차검증 오차

### 1.2 Report B — 파라메트릭 최적화 비교 보고서 (`pXX_<slug>_opt_report.md`)
1. **설계 최적화 문제 정식화**:
   - 예: $\min_{\mathbf{p}} \text{Mass}(\mathbf{p})$ 또는 $\min_{\mathbf{p}} C(\mathbf{p})$ subject to $u_{\max} \le u_{\text{allow}}$, $\sigma_{\text{vM}} \le \sigma_{\text{allow}}$, $f_1 \ge f_{\min}$, $\mathbf{p}_{\min} \le \mathbf{p} \le \mathbf{p}_{\max}$
2. **2-Way 공정 비교**:
   - **Direct FEM Opt**: `SciPy SLSQP`가 매 목적/제약 평가마다 Full 3D FEM을 직접 호출
   - **HiDeNN-Accelerated Opt**: `Track B / C / D / E` 서로게이트 위에서 `SLSQP` 최적화 수행 후, **반드시 최종 최적점 $\mathbf{p}^*_{\text{HiDeNN}}$을 Full 3D FEM(및 해당 시 `Kratos 10.4.4`)으로 독립 재검증**하고, 잔차 허용치 초과 시 `Track D` 자동 보정 실행
3. **최적해 1:1 대조표**:
   - 최적 설계 변수 $\mathbf{p}^*_{\text{FEM}}$ vs $\mathbf{p}^*_{\text{HiDeNN}}$ (`Δ`, `%`)
   - 재검증된 원시 물리 응답(`Mass`, `u_max`, `σ_vM`, `f1`, 제약 만족 여부 `PASS/FAIL`)
   - 총 FEM 호출 횟수 절감률(`%`), End-to-End 최적화 시간 가속비(`×`)

### 1.3 공통 4패널 시각화 대시보드 (`pXX_<slug>_dashboard.png`)
- **① 3D 형상/응력장**: 노출면 솔리드 육면체 블럭(`pasteljet` 컬러맵, `set_box_aspect` 실제 축 길이비)
- **② DOE Parity 산점도**: 가로축 `FEM Ref` vs 세로축 `HiDeNN Pred` (ID/OOD 구분, $y=x$ 기준선, $R^2$·최대 오차 주석)
- **③ DOE & Opt 시간/가속비 막대**: Direct FEM vs HiDeNN (`오프라인 + 온라인` 총 소요 시간 분해 표시)
- **④ 최적화 이력/최적해 비교**: 목적함수·제약 수렴 및 `p*_FEM` vs `p*_HiDeNN` 정량 요약

---

## 2. 대표 기구 설계 실증 예제 12선 (`P01~P12`, 4대 축 완비: 치수 · 모핑 · 하중 · 재료)

> **설계 변수 4대 축 커버리지**: ① 치수·단면·홀(`P01~P06, P09, P10, P12`) · ② 형상/메시 모핑(`P01, P07`) · ③ 하중 크기·위치·각도(`P02, P05, P09, P12`) · ④ 재료 `E, ν, ρ(E)` 및 이종 강성비(`P08, P09, P10, P11`).

| ID | 기구 설계 예제 | 설계 변수 $\mathbf{p}$ (4대 축 확정) | 핵심 물리량 / Report B 최적화 문제 | 주력 비교 트랙 | 비고 (검증 포인트) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **`P01`** | **테이퍼 외팔보 사이징** | 길이 `s_x`, 근단 높이 `s_z`, **끝단 테이퍼 모핑비 `β_taper`** | $u_{\max}$, $C$, $\sigma_{\text{vM}}$, Mass / 변위 제한 최소질량 | `Track B`, `C 5D`, `E`, `D` | **형상 모핑** + 기준선(균일 vs 테이퍼) |
| **`P02`** | **단순지지 이동하중 거더** | **하중 작용 위치 `θ_x ∈ [0.25, 0.75]`**, 빔 높이 `s_z` | 롤러 BC $u_{\max}$, $\sigma_{\text{vM}}$, $C$ / 전 구간 만족 최소 `s_z*` | `Track B+ITD`, `Track D` | **하중 위치** + 비평면 롤러 BC(`0.0 mm`) |
| **`P03`** | L-브래킷 마운트 코너 보강 | 암 길이 `s_x`, 코너 보강 두께 `t_c` | 재진입 코너 $\sigma_{\text{vM}}$ P99/Max, 반력 / 응력 제한 최소질량 | `Track B+ITD`, `Track D` | 응력집중 민감도 & Kratos 교차검증 |
| **`P04`** | 원형 경량화 홀 인장판 | 홀 반경 `r`, 판 폭 `s_z` (리메싱 0회) | Kirsch $K_t$, $u_{\max}$, Mass / $K_t$ 제한 최소질량 | `Track B+ITD`, `Track D` | 고정 배경격자 서브-셀 ITD |
| **`P05`** | **중공 샤프트 복합하중 설계** | **비틀림 토크 `M_x`**, **굽힘 하중 `F_z`**, 벽두께 `t_w` | 복합 $\sigma_{\text{vM}}$, 비틀림각 $\theta_x$ / 안전율 만족 최소 `t_w*` | `Track B`, `Track D` | **복합 하중 크기** (비선형 응력 분담) |
| **`P06`** | I-형강(H-빔) 단면 사이징 | 플랜지 두께 `t_f`, 웨브 두께 `t_w` | $u_{\max}$, $\sigma_{\text{vM}}$, $f_1$, Mass / 처짐+`f1` 동시 제약 | `Track B`, `Track D` | 정적+고유치 다중 물리 DOE |
| **`P07`** | **보강 리브 플레이트 (모핑)** | **절점 모핑 집중 위치 `ξ_m` (`MorphedGrid1D`)**, 리브 높이 `h_r` | 면외 처짐 $w_{\max}$, $\sigma_{\text{vM}}$ / 질량 제한 최대 강성 `ξ_m*` | `Track B`, `Track D` | **메시 모핑** (비아핀 `Track C` 한계 구간) |
| **`P08`** | **이종재료 샌드위치 빔** | **강성비 `log10(E_c/E_s)`**, 코어 두께비 `h_c/H` | $u_{\max}$, $C$, $\sigma_{\text{vM}}$ / 코어 체적 제한 강성 최대화 | `Track B`, `C`, `D` | **이종 재료** 고대비 물성 변화 |
| **`P09`** | **Lamé 원통 압력용기 하우징** | **내압 `p_i (MPa)`**, 외반경 `b (mm)`, **포아송비 `ν`** | $\sigma_r, \sigma_\theta, u_r$ vs 엄밀 해석해 / 목표 내압 최소 `b*` | Body-Fitted `Track B`, `E` | **하중×치수×재료** 3변수 해석해 대조 |
| **`P10`** | **로봇 암 재료·단면 통합 설계** | **재료 스펙트럼 `E ∈ [70, 210] GPa` (`Al↔Ti↔Steel`, `ρ(E)` 연계)**, 높이 `s_z` | $u_{\max}$, $f_1$, Mass / `f1 ≥ f_min` & `u_max ≤ u_allow` 최소질량 | `Track B`, `Track E` | **재료 `E, ρ(E)`×단면** 실무 의사결정 |
| **`P11`** | **진동 절연 마운트 FRF 스윕** | 가진 주파수비 `ω/ω1`, **마운트 재료 강성비 `α_E`** | 공진 피크 $|u(\omega)|$, 전달률 / 운전 대역 진폭 최소화 | `Track C 4D FRF` vs `Track B` | **재료 강성×주파수** (Runge 진동 억제) |
| **`P12`** | **이중 원통 허브 로봇 링크(70 kgf)** | **외력 배율 `α_F`**, **하중 각도 `θ_F`**, 허브 슬리브 `t_s` | $u_{\max}$, $\sigma_{\text{vM}}$ P99, $f_1$ / 최악 하중 안전율 최소 `t_s*` | `Track B+ITD`, `Track D` + Kratos | **하중 크기·각도** + 실전 로봇 링크 |

---

## 3. 저장소 구조 및 공용 엔진 설계

```text
examples/stage_p_mechanical_doe_opt/
├── common_mech_doe.py                 # 공용 DOE 생성기 · 지표 계산 · SLSQP 비교 · 이중 MD/PNG 렌더러 (준비 완료)
├── p01_cantilever_sizing.py           # (Batch 1)
├── p02_simply_supported_girder.py     # (Batch 1)
├── p03_lbracket_corner_stress.py      # (Batch 1)
├── p04_perforated_plate_hole.py       # (Batch 1)
├── p05_hollow_torsion_shaft.py        # (Batch 1)
├── p06_ibeam_section_sizing.py        # (Batch 1)
├── p07_rib_stiffened_plate.py         # (Batch 2)
├── p08_bimaterial_sandwich_beam.py    # (Batch 2)
├── p09_lame_cylinder_housing.py       # (Batch 2)
├── p10_robot_arm_modal_sizing.py      # (Batch 2)
├── p11_vibration_mount_frf.py         # (Batch 2)
├── p12_robot_hub_link_70kg.py         # (Batch 2)
└── run_stage_p_suite.py               # 전 12종 마스터 러너 + stage_p_scorecard.{json,png,md}

outputs/stage_p/                       # 각 예제별 JSON · PNG · _doe_report.md · _opt_report.md · HTML 가이드
tests/test_stage_p_harness.py          # 공용 하니스 회귀 테스트 (준비 완료)
```

- **오프라인 HTML 포털 확장**: `examples/benchmark_guides.py`에 `P01~P12` 가이드 12종을 추가하여 **`34 → 46 HTML`**로 확장 (Studio v4.0 `/portal/index.html`에서 즉시 열람).

---

## 4. 정량 통과 기준 (Stage P Exit Gate)

| 구분 | `Go` | `Conditional-Go` | `No-Go` |
| :--- | :--- | :--- | :--- |
| **DOE 정확도 (ID)** | 최대 오차 $\le 1\%$, $R^2 \ge 0.999$, $\rho_s \ge 0.99$ | 최대 오차 $\le 3\%$, $R^2 \ge 0.99$ | 초과 |
| **DOE 정확도 (OOD / Track D)** | 최종 보정 후 최대 오차 $\le 1\%$ | $1\% \sim 5\%$ | $> 5\%$ (Raw 단독은 별도 대조 표기) |
| **최적화 최적해 정합** | $|\mathbf{p}^*_{\text{HiDeNN}} - \mathbf{p}^*_{\text{FEM}}| \le 2\%$, FEM 검증 제약 `PASS` | $2\% \sim 5\%$ | 제약 `FAIL` 또는 $> 5\%$ |
| **속도 및 경제성** | 온라인 가속 $\ge 20\times$, $N_{\text{be}} \le 15$ | 가속 $\ge 5\times$, $N_{\text{be}} \le 50$ | 초과 |

---

## 5. 단계별 실행 로드맵

1. **준비 단계 (완료)**: 본 계획서 수립 + 공용 하니스 `common_mech_doe.py` 및 단위 테스트 `tests/test_stage_p_harness.py` 구현.
2. **Batch 1 (`P01~P06`) 구현 · 실측 · 검수 (완료)**: 테이퍼 외팔보·롤러 거더·L-브래킷·홀 인장판·중공 샤프트·I-형강 실측 및 Kratos 10.4.4 교차검증(`P01/02/03`).
3. **Batch 2 (`P07~P12`) 구현 · 실측 · 검수 (완료)**: 리브 플레이트·이종 샌드위치·Lamé 원통·로봇 암 모달·진동 절연 FRF·70 kgf 허브 링크 실측 및 Kratos 10.4.4 교차검증(`P09/12`).
4. **통합 스코어카드 & 포털 확장 (완료)**: `run_stage_p_suite.py` (`75.4s`) → `outputs/stage_p/stage_p_scorecard.{json,png,md}` 및 `benchmark_guides.py` (**`35 → 47 HTML`**), Studio `use_rb_recycle` / `H17` 연동, 전체 회귀 테스트 **`208 passed, 2 deselected`** (`33`개 모듈), 마스터플랜 `v3.17.0` 동기화.

---

## 6. 최종 실측 결과 요약 (`v3.17.0`, Zero-Mocking FP64, `75.4s`)

- **정확도·최적화 Gate**: **`Go 4 · Conditional-Go 7 · No-Go 1`** (`P07` 비아핀 모핑 `R²=0.965`)
- **종합 Gate (경제성 포함)**: **`Go 1 · Conditional-Go 9 · No-Go 2`** (`P11` `8×3×3` 소형 FEM `4.2×`)
- **최적화 최종 FEM 재검증 제약**: **`12 / 12 PASS`**, 변수 최대 편차 **`0.00% ~ 3.19%`**
- **Kratos `10.4.4` 5종 독립 교차검증**: `P01 (1.02e-12)`, `P02 (3.75e-11)`, `P03 (4.40e-13)`, `P09 (7.83e-14)`, `P12 (8.63e-13)`

| ID | ID 최대오차 | OOD(보정) | $R^2$ | 온라인 가속 | $N_{be}$ | Opt 편차 | 제약 | Opt 가속 | 정확/최적 Gate | 종합 Gate |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`P01`** | 0.963% | 0.000% | 0.99997 | 94.0× | 32 | 0.38% | PASS | 19.5× | `Go` | `Conditional-Go` |
| **`P02`** | 1.801% | 0.000% | 0.99947 | 23.8× | 30 | 0.19% | PASS | 12.6× | `Conditional-Go` | `Conditional-Go` |
| **`P03`** | 0.772% | 0.000% | 0.99967 | 57.1× | 34 | 2.51% | PASS | 18.1× | `Conditional-Go` | `Conditional-Go` |
| **`P04`** | 0.066% | 0.266% | 0.99997 | 45.9× | 35 | 2.76% | PASS | 10.2× | `Conditional-Go` | `Conditional-Go` |
| **`P05`** | 0.411% | 0.102% | 0.99998 | 26.3× | 7 | 1.56% | PASS | 15.0× | `Go` | `Go` |
| **`P06`** | 0.055% | 0.000% | 0.99998 | 153.9× | 26 | 2.08% | PASS | 17.1× | `Conditional-Go` | `Conditional-Go` |
| **`P07`** | 2.293% | 0.000% | 0.96502 | 291.8× | 24 | 0.17% | PASS | 4.4× | `No-Go` | `No-Go` |
| **`P08`** | 0.274% | 0.000% | 0.99998 | 58.5× | 30 | 1.71% | PASS | 73.3× | `Go` | `Conditional-Go` |
| **`P09`** | 0.550% | 0.000% | 0.99998 | 70.3× | 26 | 3.19% | PASS | 10.4× | `Conditional-Go` | `Conditional-Go` |
| **`P10`** | 1.926% | 0.931% | 0.99817 | 27.9× | 30 | 0.09% | PASS | 5.9× | `Conditional-Go` | `Conditional-Go` |
| **`P11`** | 0.010% | 0.028% | 1.00000 | 4.2× | 40 | 0.00% | PASS | 6.7× | `Go` | `No-Go` |
| **`P12`** | 0.017% | 0.174% | 0.99999 | 63.9× | 8 | 0.00% | PASS | 12.2× | `Conditional-Go` | `Conditional-Go` |
