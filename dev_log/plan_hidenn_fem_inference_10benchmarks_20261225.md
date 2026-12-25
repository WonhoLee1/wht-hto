# Stage 0 정밀 계획서: HiDeNN · C-HiDeNN-TD · INN-TD 유한요소(FE) 추론 능력 10대 벤치마크 (`H01`~`H10`)

> **작성일**: `2026-12-25` | **설계 기준**: `docs/MASTER_PLAN_PRD_TDD.md` (`v3.8.3` 반영) | **설계 지원**: `HiDeNN Inference Plan Architect (Neon)`  
> **목적**: 위상최적화(`C-HiDeNN-TD-TO`) 투입 전에 HiDeNN 계열 추론기(① Data-Free 3D/4D 공간·모달·시공간 솔버, ② **1D 매개변수 사전학습 → 초고속 온라인 추론 `Parametric C-HiDeNN-TD / INN-TD`**)가 표준 Full 3D FEM 및 `Kratos Multiphysics 10.4.4` 대비 충분한 **정확도(변위·응력·컴플라이언스·민감도 $\nabla_\rho C$·고유진동수)**와 **성능(속도·메모리·손익분기 $N_{\text{be}}$)**을 제공하는지 정량 **Go / Conditional-Go / No-Go**로 판정합니다.

---

## 1. 현행 코드 기반 Gap Analysis (사실 확인)

실제 저장소 솔버 코드를 직접 점검한 결과, 이미 완성된 기능과 **"1D 매개변수 사전학습 → 초고속 온라인 추론"** 및 정밀 FE 검증을 위해 보완해야 할 핵심 갭(Gap)은 다음과 같습니다.

| 모듈 (실제 심볼) | 현재 구현 완료 범위 | 확인된 한계 및 핵심 Gap |
| :--- | :--- | :--- |
| **`chidenn_1d_basis.py`**<br>`build_1d_element_basis`, `_mls_1d_weights` | 균일 1D 격자 FP64 적분 행렬 `(Me, De, Se)` 생성, 양 끝단 3-절점 MLS 패치로 $p=2$ 완전성 + Kronecker-delta 유지 (`use_chidenn=False` 시 표준 P1 등가). | ① 균일 간격(`h = L/n_elem`) 전용, `use_chidenn=True` 도함수가 유한차분(`eps_fd=1e-6*h`).<br>② **1D 파라미터 축 $\theta$ 보간 가중치 공개 API(`eval_chidenn_1d_weights(theta, knots)`) 부재**. |
| **`nonneg_cp_hals.py`**<br>`nonneg_cp_hals_3d`, `adaptive_nonneg_cp_hals_3d` | 3D 텐서 $E(x,y,z) \approx f_0 + \sum_{r=1}^R f_x \otimes f_y \otimes f_z$ ($f \ge 0$) 비음수 HALS CP 분해(SPD $\mathbf{K}\succ 0$ 보장), 잔차 기반 적응형 랭크 증설. | `T.ndim == 3` 전용. 4D $(x,y,z,\theta)$ 비아핀 물성/밀도 텐서의 비음수 CP 분해 미구현. |
| **`chidenn_td_solver.py`**<br>`CHiDeNNTDSolver3D`, `solve_pure_pgd_als`, `solve_hybrid_pgd_pcg` | Data-Free 3D 공간 C-HiDeNN-TD (`0 B 3D K`), `inn_enhanced` ON/OFF ($3M\times 3M$ Galerkin + Top-6 2-pass Back-Fitting), 3축 `use_chidenn`, `3×3` Block-Jacobi Matrix-Free PCG, `SeparatedPenaltyBC`, `compute_element_strain_energies`. | ① **순수 3D 공간 $(x,y,z)$ 단일 파라미터 점 솔버**: 1D 파라미터 축 $\theta$ 포함 **4D A Priori Parametric C-HiDeNN-TD** ($\mathbf{u}(x,y,z,\theta)$) 미구현.<br>② 고대비($10^{-3}\sim 1.0$) 대각 트러스·비평면 롤러 페널티 BC에서 저모드 `hidenn_td`의 $C$ 과소추정($C_{\text{pgd}} \le C_{\text{fem}}$), `pcg C1`의 얇은 롤러 지점 오버슈트.<br>③ **CPU NumPy 전용** (`warp_backend.py`의 CUDA 커널은 현재 `_simp_modulus_kernel` 1개).<br>④ C-HiDeNN $p=2$ 전용 응력 회복 연산자($\mathbf{B}_{\text{C-HiDeNN}}$) 부재(현재 P1 H8 중심 응력 `S0_centroid`만 사용). |
| **`rom_inn_surrogate.py`**<br>`LinearSuperpositionEvaluator`, `PODReducedOrderModel`, `INNTDParametricSurrogate` | Level 1 15-기저 선형 중첩, SVD POD + `solve_galerkin`, **스냅샷 기반** 텐서곱 POD + 1D 전역 Lagrange 보간(`_lagrange_1d_weights`), `predict_grad_mu`, `recommend_warm_start_rho`. | **4대 핵심 Gap**:<br>① **Data-Driven 보간기 전용**: `INNTDParametricSurrogate.fit()`에 Full FEM `snapshots_grid` 필수, **무데이터(Data-Free) A Priori PDE Trainer/Solver** 없음.<br>② **전역 Lagrange 한계**: 매듭 증가 시 **Runge 진동**·**OOD 외삽 폭주** 취약 (국부 1D C-HiDeNN 패치/스플라인 미적용).<br>③ **물리 잔차 게이트·보정 부재**: `predict(mu)` 후 $\|K(\mu)\hat u - f(\mu)\|/\|f(\mu)\|$ 검사 및 PCG 보정 없음.<br>④ **성능/경제성 계측 부재**: $T_{\text{offline}}$, $T_{\text{online}}$, 손익분기 $N_{\text{be}}$ 측정 및 $\nabla_\rho C$ 검증 부재. |
| **`node_morphing_td.py`**<br>`MorphedGrid1D`, `assemble_1d_nonuniform_matrices`, `solve_morphed_pgd_displacement` | 비균일 1D 좌표(`scale`, `concentrate`)에서 3D 조립 없이 PGD 풀이 및 변형에너지 평가. | ① 비균일 1D 기저가 **선형 P1(`2×2`) 전용** (C-HiDeNN $p=2$ 미적용).<br>② $dC/d\mathbf{x}_s$ 기반 1D $r$-adaptivity 자동 최적화 루프 미구현. |
| **`hidenn_fem_solver.py`**<br>`HiDeNNFEMSolver3D`, `compute_node_coordinate_sensitivity` | 비정형 Tet4/Hex8 정적 `splu` 풀이 + JAX FP64 AD 정확 절점 민감도 `dC/dX` (`1.2e-9~6.1e-8` 검증). | ① `dC/dX` 계산까지만 있고 `det J > 0`을 지키며 절점을 이동·재해석하는 **$r$-adaptivity 반복 루프** 미구현.<br>② `splu` 고정(대규모 반복법 미지원). |
| **`modal_1d_td.py`**<br>`solve_3d_separated_td_eigenmodes` | Zero-3D-assembly 1D 분리 PGD-LOBPCG + $3M\times 3M$ Rayleigh-Ritz 고유치 (`CHiDeNNTDSolver3D`/`MorphedGrid1D`/`fixed_dofs` 지원). | 고대비 SIMP·중복모드 상한 편향 한계, MAC 검증, 1D 분리 고유치 민감도 $\partial\lambda_k/\partial\rho_e$ 정밀도 미검증. |
| **`spacetime_pgd_solver.py`**<br>`solve_spacetime_pgd_3d`, `SpaceTimePGDConfig` | 4D $(x,y,z,t)$ Data-Free Space-Time PGD + `Time-Slab PGD` (`0 B 3D K/M`, `10,001`스텝 `64.2×` 압축 실증). | ① 5D $(x,y,z,t,\theta)$ 파라메트릭 확장 없음.<br>② 고대비 SIMP·공진 근접·70 kgf 착지 하중에서 **Kratos Bossak Implicit Dynamic 대비 직접 변위/응력/피크시점 오차** 미검증. |

---

## 2. 10대 대표 유한요소 벤치마크 스위트 (`H01`~`H10`)

- **`H01~H06`**: Data-Free 3D 공간·비정형·모달·시공간 FE 추론 능력 검증
- **`H07~H10`**: **1D 매개변수 사전학습 → 초고속 온라인 추론(`Parametric C-HiDeNN-TD / INN-TD`)** 및 TO 루프 직결 검증

| ID | 문제명 & 물리/이론 검증 기준 | 격자 / DoF & 스케일링 | 검증 대상 트랙 / 솔버 | 1D 사전학습 변수($\theta$) & 학습/ID/OOD 분할 | 핵심 측정 지표 | TO 연계 의미 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`H01`** | **3D 패치 테스트 & Timoshenko 외팔보 스케일링**<br>(일정변형률·순수굽힘 해석해 + `fem_3d` + `Kratos 10.4.4`) | $12{\times}4{\times}4$ (975) → $24{\times}8{\times}8$ (6,075) → $48{\times}12{\times}12$ (24,843) → $64{\times}16{\times}16$ (56,355 DoF) | **`Track FEM`** (`fem_3d`, `kratos`)<br>**`Track A`** (`hidenn_td` OFF/ON, `hidenn_pcg` C=OFF/ON, $p=2$) | 없음 (Data-Free 공간 기준선) | 변위 $L_2/\max$, 컴플라이언스, 전단잠김 완화율($p=2$ vs $p=1$), `3D K` 메모리(0 B vs sparse), DoF별 시간 크로스오버 | C-HiDeNN $p=2$ 고차 보간 이득과 `0 B` 메모리 크로스오버 DoF 확정 |
| **`H02`** | **고대비 비균일장 & 실제 SIMP 위상 민감도 검증**<br>(Smooth / 이진 대각 트러스 $E_{\min}/E_0=10^{-6}$ / TO 중간·최종 스냅샷 vs `fem_3d`·`Kratos`) | $20{\times}6{\times}8$ (3,969 DoF) & $30{\times}6{\times}10$ (7,161 DoF) | **`Track FEM`** (`fem_3d`, `kratos`)<br>**`Track A`** (`hidenn_td` OFF/ON, $R\in\{8,12,24\}$, $M\in\{8,12,24\}$; `hidenn_pcg` C=OFF/ON) | 없음 (공간 비분리 고대비 스트레스 테스트) | 변위 $L_2/\max$, $C$ 오차, **민감도 $\nabla_\rho C$ 코사인 유사도 $\cos\theta_g$ & 상대오차**, Top-10% 요소 Spearman $\rho_s$, CP 오차 | **TO 성패 핵심 게이트**: 민감도 방향 왜곡 시 OC/MMA 가짜 위상 수렴 차단 |
| **`H03`** | **비평면 BC(롤러·핀선·SPCD) & L-Bracket 응력집중**<br>(Void cutout 재진입 코너 + Half-MBB 롤러 + SPCD $-0.5\,\text{mm}$ vs `fem_3d`·`Kratos`) | L-Bracket $20{\times}8{\times}20$ (12,393 DoF), Roller $30{\times}6{\times}10$ (7,161 DoF) | **`Track FEM`** (`fem_3d`, `kratos`)<br>**`Track A`** (`hidenn_td` ON/OFF `penalty_scale` 스윕, `hidenn_pcg` C=OFF/ON)<br>**`Track A+ITD`** (비평면 BC·L-Bracket SDF 블렌딩) | 없음 | $\sigma_{\text{vM}}$ P99/Max 오차, P-norm 응력 및 $\nabla_\rho \sigma_{\text{PN}}$ 일치, SPCD 반력 오차, 경계 누설 변위 | `S03/S06/S07` 롤러·SPCD·응력 제약 TO에서 `Track A` vs `Track A+ITD` 한계 획정 |
| **`H04`** | **비정형 3D 원형 홀 인장판 & 절점 모핑 $r$-Adaptivity**<br>(Kirsch 응력집중 $K_t\approx 3.0$ + `Kratos` Body-Fitted `.mdpa`) | 비정형 Tet4/Hex8 (1,500~6,000 DoF) + `MorphedGrid1D` $24{\times}8{\times}8$ (6,075 DoF) | **`Track FEM`** (`kratos`)<br>**`Track A`** (`hidenn_fem` Body-fitted $r$-adapt, `MorphedGrid1D` PGD)<br>**`Track A+ITD`** (배경격자 원형 홀 SDF 블렌딩) | 선택적 $\theta = \xi_{\text{morph}}\in[-0.5, 0.5]$ | $u$/$C$ 오차, 홀 주변 $\sigma_{\text{vM}}$·$K_t$ 개선율, `dC/dX` FD (`<1e-7`), $r$-adapt 에너지 오차 감소율, $\min\det J > 0$ | §4.6 비정형 곡면·원통 허브 경계 오차 대응 및 `hidenn_fem` / `A+ITD` 라우팅 검증 |
| **`H05`** | **3D 고유치·모달 추론 검증 (균일 보 + 고대비 허브 링크)**<br>(Pedersen 2000 수정 질량 보간, `Kratos` Eigenvalue + `eigsh` 기준) | $24{\times}6{\times}6$ (3,675 DoF) → $32{\times}8{\times}12$ (11,583 DoF) | **`Track FEM`** (`eigsh`, `kratos`)<br>**`Track A`** (`modal_1d_td` $M_{\text{basis}}\in\{8,12,20\}$)<br>대조: `modal_cms` | 없음 | $f_1\sim f_6$ 상대오차(상한 편향), MAC ($\ge 0.95$), **고유치 민감도 $\partial\lambda_1/\partial\rho$ 코사인 유사도**, 메모리·시간 | `D01/D03/D05` $f_1\ge f_{\min}$ 제약 및 모달 수반법에서 `modal_1d_td` 투입 가능성 판정 |
| **`H06`** | **3D 과도 동역학 추론 검증 (충격파 · 공진근접 · 70 kgf 착지)**<br>(Half-sine 15 ms, $0.85 f_1$ 사인파, `leg_jump_landing_70kg.csv` vs `Kratos` Bossak) | $16{\times}6{\times}6$ (2,499 DoF, $N_t=401$) & $24{\times}6{\times}6$ (3,675 DoF, $N_t=2001\sim 10001$) | **`Track FEM`** (Full Newmark, `kratos` Bossak)<br>**`Track A`** (`spacetime_pgd` 1-Slab vs 4-Slab) | 시간 축 $t$ 분리 (4D $(x,y,z,t)$ Data-Free) | 시간적분 에너지 오차, 피크 변위 및 피크 시점 $t^*$ 오차, 슬랩 경계 $(u,v)$ 점프, 4D 압축률, 시간 | `D02/D05/D06` ESL 피크 시점 $t^*$ 추출 및 장시간 동해석 메모리 절감 검증 |
| **`H07`** | **[1D 사전학습 #1] 재료/물성 매개변수 추론**<br>(2-영역 외팔보: 포아송비 $\nu$ 및 이종재료 강성비 $\alpha=E_2/E_1$ vs `fem_3d`·`Kratos`) | $20{\times}6{\times}6$ (3,087) → $32{\times}8{\times}8$ (8,019 DoF) | **`Track FEM`** (`fem_3d`, `kratos`) · **`Track A`**<br>**`Track B`**: `INN-TD` (Lagrange vs 1D C-HiDeNN $p=2$) / `POD-Galerkin`<br>**`Track C`**: **4D A Priori Parametric C-HiDeNN-TD** (스냅샷 0회) | $\theta_1=\nu$: Train 7매듭 $[0.20,0.40]$, ID 10점, OOD 4점($0.15,0.18,0.42,0.45$)<br>$\theta_2=\log_{10}\alpha$: Train 7매듭 $[-2.5,0]$, ID 10점, OOD($-3.0,+0.3$) | ID/OOD $u$·$C$·$\sigma_{\text{vM}}$ 오차, 물리 잔차 $r_{\text{rel}}$, $T_{\text{offline}}$, $T_{\text{online}}$ (`ms`), **$N_{\text{be}}$**, 메모리 | 재료 스윕·SIMP 연속화 중 스냅샷 없는 아핀 A Priori C-HiDeNN-TD 우월성 검증 |
| **`H08`** | **[1D 사전학습 #2] 형상/절점 모핑 매개변수 추론**<br>(링크 길이 스케일 $s_x$ & 리브 집중 위치 $\xi_m$ vs `fem_3d`·`Kratos`) | $24{\times}6{\times}6$ (3,675 DoF, `MorphedGrid1D`) | **`Track FEM`** · **`Track A`**<br>**`Track B` / `Track B+ITD`**: `INN-TD` (Lagrange vs 1D C-HiDeNN)<br>**`Track C` / `Track C+ITD`**: 아핀 $s_x$ (`K_x∝s_x^-1`, `M_x∝s_x`), 비아핀 $\xi_m$은 `N/A` | $\theta=s_x$: Train 7매듭 $[0.7,1.3]$, ID 9점, OOD 4점($0.60,0.65,1.40,1.50$)<br>$\theta=\xi_m$: Train 7매듭 $[0.25,0.75]$, ID 8점, OOD($0.15,0.85$) | ID/OOD $u$·$C$·$\sigma_{\text{vM}}$ 오차, 형상 민감도 $\partial C/\partial \theta$ 오차, $r_{\text{rel}}$, $T_{\text{offline}}$, $T_{\text{online}}$, $N_{\text{be}}$ | 로봇 링크 치수 변경 시 즉각 재평가 및 형상-위상 동시 최적화 기반 |
| **`H09`** | **[1D 사전학습 #3] 하중 각도/위치 & 가진 주파수 FRF 추론**<br>((a) 하중 각도 $\theta_F$·X-위치 $\theta_x$, (b) 조화 주파수 $\theta_\omega=\omega/\omega_1$ 공진 통과 FRF vs `fem_3d`·`Kratos`) | $24{\times}6{\times}6$ (3,675 DoF) | **`Track FEM`** (`compute_modal_frf`, `kratos`) · **`Track A`**<br>**`Track B`**: `INN-TD` (`Lagrange` vs `C-HiDeNN-1D`)<br>**`Track C`**: `4D FRF A Priori` (b) · 대조: `LinearSuperposition` (a) | $\theta_x$: Train 7점 $[0.3,0.9]$, ID 8점, OOD($0.2,1.0$)<br>$\theta_\omega$: Train 11점 $[0.25,1.75]$, ID 25점(공진 정점 포함), OOD($0.15,1.95$) | 공진 피크 진폭·위상 오차, 국부 $\sigma_{\text{vM}}$ 오차, Runge 진동 유무, $T_{\text{offline}}$, $T_{\text{online}}$, $N_{\text{be}}$ | `D01` FRF, `D03/D04` 모션·하중 변경 시 Level 1 초고속 응답 평가 및 ESL 가속 |
| **`H10`** | **[1D 사전학습 #4 + TO 루프 직결] TO 궤적 민감도 누적 & Warm-Start 게이트**<br>(Cantilever $24{\times}8{\times}8$ & Half-MBB $30{\times}6{\times}10$ 25회 TO 궤적 + 체적비/하중비 $\theta$ 재최적화) | $24{\times}8{\times}8$ (6,075) & $30{\times}6{\times}10$ (7,161 DoF) | **`Track FEM`** (`fem_3d`, `kratos_only`)<br>**`Track A`** (`hidenn_td` ON, `hidenn_pcg` C=OFF `u_init`)<br>**`Track B`**: `INN-TD` Warm-Start + `hidenn_pcg` (대조군: `Pure Zero-Shot INN-TD`) | $\theta = v_f\in[0.25,0.55]$ 또는 하중비 $F_y/F_z$: Train 5점, ID 2점, OOD 2점 | 매 반복 $\nabla_\rho C$ $\cos\theta_g$, 최종 `IoU`, Kratos `C_Kr` 오차, `26-conn`, 총 Wall-clock Speedup, $N_{\text{be}}$ | **최종 Go/No-Go 종합 게이트**: FE 추론 오차의 TO 누적 영향 및 Zero-Shot 금지 실증 |

---

## 3. 최종 직교 Track × `+ITD` 실험(DoE) 체계 & 1D 매개변수 사전학습 프로토콜

> **네이밍 원칙 (`v3.8.2` 확정)**: 원 논문 정통 축은 **`Track FEM / A / B / C`** 4개로 고정하고, *Zhang et al. (2026)*의 **Immersed Tensor Decomposition (`ITD`, SDF 블렌딩 강제 BC)**는 별도 고립 트랙이 아니라 **`+ITD` 직교 레이어(옵션)**로 결합합니다.

### 3.0 트랙 이름 및 기능 통합 기준표 (`v3.8.3` 확정)

| 트랙명 | 분류 (사전학습) | 핵심 기능 및 포함 솔버 | 수학 / 알고리즘 원리 | `+ITD` 역할 / 제약 | 주요 검증 구간 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Track FEM`** | 정답 기준선<br>*(Reference)* | 전통 Full 3D FEM (`fem_3d` / `kratos_only`, `Kratos 10.4.4` Eigenvalue·Bossak) | 희소 전역 강성·질량 행렬 조립 및 직접/반복 풀이 | `N/A` (정답지) | `H01~H10` 전수 |
| **`Track A`** | Direct HiDeNN<br>*(사전학습 0회, 기본)* | 비정형 Body-fitted `hidenn_fem` (`Tet4`/`Hex8` + JAX FP64 `dC/dX` $r$-adaptivity) · 직교 Matrix-Free `hidenn_td` / `hidenn_pcg` · 동적 `modal_1d_td` / `spacetime_pgd` | 단발 직접 풀이 (`0 B 3D K` 분리 PGD-ALS, Block-Jacobi PCG, 3축 C-HiDeNN $p=2$) | 기본 미사용 (`hidenn_fem`은 Body-fitted) | `H01~H06`, `H10`<br>(`H07~H09` 대조선) |
| **`Track A+ITD`** | Direct HiDeNN + ITD<br>*(사전학습 0회)* | `Track A`의 직교 배경 격자 텐서 솔버(`hidenn_td` / `hidenn_pcg`) + **`ITD` SDF 블렌딩 강제 BC** | *Zhang et al. (2026)*: $\mathbf{u}=\mathbf{g}+\phi_{\text{SDF}}\mathbf{u}_{\text{TD}}$ ($\phi_{\text{SDF}}|_{\Gamma_D}=0$) | 페널티·리메싱 없이 비평면·곡면·홀 Dirichlet BC 강제 (`hidenn_fem` 불필요) | `H03`, `H04` |
| **`Track B`** | Data-Driven 1D 사전학습<br>*(`INN-TD`, 기본)* | 스냅샷 기반 POD + **국부 1D C-HiDeNN ($p=2, s=1$)** 보간 (현행 전역 Lagrange와 대조) | $\Theta_{\text{train}}$ 스냅샷 → SVD/POD → 1D 보간 (`< 1 ms` 온라인 추론; 비아핀 $\theta_x, \xi_m, \rho_0$ 강점) | 기본 미사용 | `H07~H10` |
| **`Track B+ITD`** | Data-Driven 1D + ITD | 형상·홀 변화 문제에서 `Track B` + **`ITD` SDF 블렌딩** | 동일 고정 직교 배경 격자 위에서 POD 스냅샷 수집·보간 + 곡면/경계 조건 강제 | OOD 형상·치수 추론 시에도 경계 조건 정밀 유지 | `H04`(선택), `H08` |
| **`Track C`** | Data-Free 1D 사전학습<br>*(`4D A Priori`, 기본)* | **`4D A Priori Parametric C-HiDeNN-TD`** (스냅샷 0회, `3D K` `0 B`) | 아핀 분해 하에 4D $(x,y,z,\theta)$ 약형식 1D 교대 ALS ($X\to Y\to Z\to \Theta$) 사전 풀이 → $\Theta_m(\theta^*)$ 평가 | 기본 미사용; **아핀 변수($\nu, E_2/E_1, s_x, \omega/\omega_1$) 전용** (비아핀 $\xi_m, v_f$ `N/A`) | `H07~H09` |
| **`Track C+ITD`** | Data-Free 1D + ITD | 스냅샷 0회 `Track C` + **`ITD` SDF 블렌딩** | 리메싱·스냅샷 없이 곡면·원형 홀·아핀 형상 파라미터가 포함된 4D 사전학습·추론 | 곡면·홀 Dirichlet BC 강제 (아핀 변수 한정) | `H04`, `H08`($s_x$) |

- **`H01~H06`**: `Track FEM` vs `Track A` (+ `H03/H04`에서 **`Track A+ITD`** 비교).
- **`H07~H10`**: **동일 문제 · 동일 $\Theta_{\text{train}}/\Theta_{\text{ID}}/\Theta_{\text{OOD}}$ 분할** 위에서 `Track FEM` vs `Track A` vs **`Track B` / `Track B+ITD`** vs **`Track C` / `Track C+ITD`** 1:1 공정 비교 DoE (비아핀 $\xi_m$, $v_f$는 `Track C` `N/A` 표기).

### 3.1 `Track B` vs `Track C` 공정 비교 설계

| 비교 항목 | **`Track B`: Data-Driven Trainer (Snapshot + POD + 1D-INN)** | **`Track C`: Data-Free Solver (4D A Priori Parametric C-HiDeNN-TD)** |
| :--- | :--- | :--- |
| **수학적 정식화** | 학습 매듭 $\{\theta_j\}_{j=1}^{N_{\text{tr}}}$에서 스냅샷 $\mathbf{U}(\theta_j)$ 수집 → POD $\mathbf{U}\approx \sum_{k=1}^r c_k(\theta)\boldsymbol{\phi}_k$ → 1D 보간 $c_k(\theta^*)=\sum_j w_j(\theta^*) c_k(\theta_j)$<br>(현행 전역 Lagrange vs **신규 국부 1D C-HiDeNN $p=2, s=1$ / P1** 비교) | 아핀 분해 $\mathbf{K}(\theta)=\sum_{q=1}^{Q_K} g_q(\theta)\mathbf{K}_q$, $\mathbf{f}(\theta)=\sum_{q=1}^{Q_f} h_q(\theta)\mathbf{f}_q$ 하에 4D 약형식 $\int_\Theta (\delta\mathbf{u}^T\mathbf{K}(\theta)\mathbf{u} - \delta\mathbf{u}^T\mathbf{f}(\theta))\,d\theta = 0$을 $\mathbf{u}_d(x,y,z,\theta)=\sum_{m=1}^M X_{m,d}(x)Y_{m,d}(y)Z_{m,d}(z)\Theta_{m,d}(\theta)$로 1D 교대 ALS ($X\to Y\to Z\to \Theta$) 풀이 (**스냅샷 0회**). |
| **적합 1D 변수 $\theta$** | 비아핀·비선형 매핑 (하중 위치 $\theta_x$, 리브 집중 $\xi_m$, 최적 위상 시드 $\rho^*(\theta)$) | 아핀/저랭크 분해 가능 PDE 파라미터 ($\nu$ 라메 계수 2항, $E_2/E_1$ 2항, 링크 스케일 $s_x$ 3항, FRF 주파수 $\omega$ 3항, 감쇠 $\zeta$ 2항) |
| **오프라인 비용 $T_{\text{offline}}$** | $N_{\text{tr}} \cdot T_{\text{FEM}} + T_{\text{SVD}} + T_{\text{interp\_fit}}$ (전부 합산) | $T_{\text{CP/affine}} + T_{\text{4D-ALS}}$ (Full FEM 0회, `3D K` 0 B) |
| **온라인 추론 $T_{\text{online}}$** | 1D 가중치 평가 + $r$개 POD 선형결합 (`< 1 ms`) | $\Theta_m(\theta^*)$ 1D 평가 → 스칼라($C$, 특정 절점) $O(M)$ (`< 0.1 ms`), 전 3D장 복원 $O(M\cdot N_{\text{node}})$ (`1~5 ms`) |

### 3.2 공정 비교 규칙 · 손익분기($N_{\text{be}}$) · 누수 방지 · 안전 가드레일

1. **손익분기 호출 수(Break-Even Count)**:
   $$N_{\text{be}} = \left\lceil \frac{T_{\text{offline}}}{T_{\text{FEM,single}} - T_{\text{online}}} \right\rceil \quad (T_{\text{online}} < T_{\text{FEM,single}})$$
   - 스칼라 추론과 전 3D장 복원의 $T_{\text{online}}$을 분리 기록하고, `T_offline`에 스냅샷·CP·POD·ALS 전처리 시간을 모두 포함.
2. **ID(보간) vs OOD(외삽) 분할 & 데이터 누수 방지**:
   - 모든 $\theta$ 실험에서 $\Theta_{\text{train}}$ (내부 70~80%), $\Theta_{\text{ID}}$ (매듭 사이 중간점), $\Theta_{\text{OOD}}$ (양 끝단 외삽 15~25%) 엄격 분리.
   - POD 기저·CP 인자·정규화 상수·적응형 매듭 선정은 오직 $\Theta_{\text{train}}$만 사용; $\Theta_{\text{ID}}/\Theta_{\text{OOD}}$는 최종 채점 1회만 평가.
3. **물리 잔차 게이트 & Zero-Shot 단독 인증 금지**:
   - 추론 직후 Matrix-Free `CHiDeNNTDSolver3D.matvec`로 $r_{\text{rel}}(\theta^*) = \|\mathbf{K}(\theta^*)\hat{\mathbf{u}} - \mathbf{f}(\theta^*)\|_2 / \|\mathbf{f}(\theta^*)\|_2$ 검증.
   - **Level 1**: $r_{\text{rel}} \le 1\%$ 시 즉시 채택, 초과(OOD 등) 시 $\hat{\mathbf{u}}$ 초기치로 `solve_hybrid_pgd_pcg(..., u_init=u_hat)` 자동 보정.
   - **Level 2 (TO 루프)**: `INN-TD` 출력 $\rho_0(\theta)$는 Warm-Start 초기해 / PCG 초기 변위 시드로만 사용하고 물리 반복 최적화 및 **Kratos `10.4.4` 최종 검증 게이트**를 반드시 수행.

### 3.3 향후 고려 대상 확장 Track (`Track D`~`Track H`, `Deferred` — 1차 원 논문 축 이후 검토)

1차 `Stage 0` 검증은 과학적 공정성을 위해 **원 논문 정통 축**(`Track FEM`, `Track A`, `Track B`, `Track C`, 및 직교 **`+ITD`** 레이어)에 집중한다. 아래 5개 확장 Track은 HiDeNN/INN-TD 원 논문 자체의 표준 기법이 아니라 WHT-HTO 독자 결합 또는 타 전산역학 분야 기법이므로 **향후 고려 대상(Deferred)**으로 기록하고, 실측 결과에서 한계가 드러날 때 우선순위대로 추후 구현한다.

| Track | 출처 · 성격 | 가치 (Value) | 타당성 (Feasibility) | 논리성 (Soundness) | 가능성 (Potential) | 권장 착수 조건 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Track D`**<br>Predict-and-Correct<br>(`Track B/C` + `hidenn_pcg` 보정) | **WHT-HTO 독자 결합**<br>(Warm-Start Matrix-Free PCG) | **매우 높음 (5/5)**: OOD·고대비·민감도($\nabla_\rho C$)에서 실전 TO 신뢰도 직접 확보 | **매우 높음 (5/5)**: 기존 `solve_hybrid_pgd_pcg(..., u_init=...)` 즉시 재사용 | **높음 (4/5)**: 추론 해를 초기치로만 쓰고 선형 평형 잔차를 직접 감소시키므로 수학적 비일관성 없음 | **매우 높음 (5/5)**: `C-HiDeNN-TD-TO` 실전 주력 아키텍처로 직결 | `H02/H03/H10`에서 순수 `Track A/B/C`의 민감도/OOD 오차 한계 확인 시 **1순위 착수** |
| **`Track E`**<br>Residual-Driven Weak-Greedy RB<br>(잔차 기반 1D 매듭 추가) | **타 분야 결합**<br>(Certified RBM: Patera/Rozza) | **높음 (4/5)**: 공진 피크(`H09b`)·고대비(`H07`)에서 적은 $N_{\text{tr}}$로 정밀 포착 | **높음 (4/5)**: `matvec` 잔차 평가만으로 매듭 추가 루프 구현 가능 | **매우 높음 (5/5)**: 후험 오차 지표(잔차 노름)에 근거한 최적 매듭 선정으로 이론적 근거 견고 | **높음 (4/5)**: 오프라인 비용($N_{\text{be}}$) 대폭 절감 가능 | 균일 매듭 `Track B`가 `H07/H09`에서 $N_{\text{be}}$ 기준 미달 시 **2순위 착수** |
| **`Track F`**<br>Hermite / Sobolev 1D 보간<br>(`u + ∂u/∂θ` 동시 학습) | **타 분야 결합**<br>(GEK / Sobolev Training) | **중상 (3.5/5)**: 동일 $N_{\text{tr}}$로 ID/OOD 및 형상·물성 민감도 정확도 향상 | **중간 (3/5)**: 파라미터 도함수(`dK/dθ` 기반 어드조인트) 추가 조립·저장 필요 | **높음 (4/5)**: 1차 도함수 연속성($C^1$)과 테일러 정밀도를 직접 보장 | **높음 (4/5)**: 형상-위상 동시 최적화(`H08`)에 유리 | `H07/H08`에서 매듭 수 증가 대비 오차 감소가 더딜 때 검토 |
| **`Track G`**<br>Multi-Fidelity 전이<br>(Coarse/`p=1` → Fine/`p=2`) | **타 분야 결합**<br>(Multi-Fidelity / Multigrid) | **높음 (4/5)**: 대규모(>50k DoF) 오프라인 스냅샷 비용을 획기적으로 절감 | **중간 (3/5)**: 격자 간 prolongation 연산자 및 계층 정렬 구현 필요 | **높음 (4/5)**: 저주파/전역 거동을 Coarse에서 확보하고 국부 보정만 Fine에서 수행 | **중상 (3.5/5)**: GPU 미보유 CPU 대격자 환경에서 실질 이득 큼 | `H01/H10` 대격자에서 `Track B`의 $T_{\text{offline}}$이 병목일 때 검토 |
| **`Track H`**<br>Craig-Bampton CMS 파라메트릭 | **타 분야 대조군**<br>(구조동역학 부분구조법, 1968) | **중간 (3/5)**: 공진 통과 FRF(`H09b`)·장시간 과도(`H06`)에서 초고속 기준선 제공 | **매우 높음 (5/5)**: 기존 `dynamics/modal_cms.py` 그대로 활용 가능 | **매우 높음 (5/5)**: 선형 동역학 고전 정석 기법으로 오차 특성 명확 | **중간 (3/5)**: 고정 형상 동적 스윕에 특화, 위상 변경에는 재축소 필요 | `H05/H06/H09b`에서 `modal_1d_td`/`spacetime_pgd` 대비 기준선 필요 시 활용 |

> **원 논문 정합성 참고**: `Track E`(매듭 추가)와 달리 **고정 개수의 1D 매듭 좌표 $\theta^{(j)}$ 자체를 최적화하는 `r`-adaptivity**(*Zhang 2021*, *Park 2025*)와 **Tucker 코어 텐서 $\boldsymbol{\mathcal{G}}$**(*Park 2025*)는 HiDeNN/INN-TD 원 논문 자체의 핵심 기법이므로, 추후 순수 논문 축 확장 시 우선 비교 대상으로 둔다.

---

## 4. `C-HiDeNN-TD-TO` Go / Conditional-Go / No-Go 정량 Exit Gate

| 검증 범주 | 핵심 지표 | **Go (주력 채택)** | **Conditional-Go (조건부 하이브리드)** | **No-Go (투입 중단·재설계)** |
| :--- | :--- | :--- | :--- | :--- |
| **정적 변위** (`H01~H04`) | 상대 $L_2$ / 최대 변위 오차 | $\le 1.0\%$ / $\le 2.0\%$ | $1.0\%\sim 5.0\%$ / $2.0\%\sim 8.0\%$ | $> 5.0\%$ 또는 $> 8.0\%$ |
| **컴플라이언스** (`H01~H04`) | $|C - C_{\text{ref}}| / C_{\text{ref}}$ | $\le 1.0\%$ | $1.0\%\sim 5.0\%$ | $> 5.0\%$ |
| **국부 응력** (`H03~H04`) | $\sigma_{\text{vM}}$ P99 / Max 오차 | $\le 3.0\%$ / $\le 5.0\%$ | $3.0\%\sim 10.0\%$ / $5.0\%\sim 15.0\%$ | $> 10.0\%$ 또는 $> 15.0\%$ |
| **TO 민감도 (핵심)** (`H02, H10`) | $\cos(\nabla_\rho C, \nabla_\rho C_{\text{ref}})$ / 상대 $L_2$ / Top-10% $\rho_s$ | $\ge 0.995$ / $\le 5\%$ / $\ge 0.98$ | $0.97\sim 0.995$ / $5\%\sim 15\%$ / $0.92\sim 0.98$ | $< 0.97$ 또는 $> 15\%$ |
| **고유치·모달** (`H05`) | $f_1$ 오차 / $f_2\sim f_3$ / MAC | $\le 1.0\%$ / $\le 2.0\%$ / $\ge 0.98$ | $1.0\%\sim 3.0\%$ / $2.0\%\sim 5.0\%$ / $0.93\sim 0.98$ | $> 3.0\%$ 또는 MAC $< 0.93$ |
| **과도 동역학** (`H06`) | 시간적분 에너지 / 피크 변위 / $t^*$ | $\le 1.0\%$ / $\le 2.0\%$ / $\le 1\,\Delta t$ | $1.0\%\sim 5.0\%$ / $2.0\%\sim 6.0\%$ / $\le 3\,\Delta t$ | $> 5.0\%$ 또는 피크 누락 |
| **1D 매개변수 추론** (`H07~H09`) | ID $u$ / OOD(+보정) $r_{\text{rel}}$ / 가속 / $N_{\text{be}}$ | ID $\le 1\%$, OOD $\le 5\%$ (보정 $\le 1\%$), $\ge 20\times$, $N_{\text{be}}\le 15$ | ID $\le 3\%$, 보정 $\le 2\%$, $\ge 5\times$, $N_{\text{be}}\le 40$ | ID $> 3\%$, 발산, 또는 $N_{\text{be}} > 50$ |
| **메모리·대규모** (`H01, H06`) | `3D K` 메모리 / 4D 압축률 | `0 B` (`> 10×` RAM 절감) | `0 B` (`3~10×` RAM 절감) | 메모리 이점 없음 |
| **TO 루프 종합** (`H10`) | 최종 `IoU` / `C_Kr` 오차 / `26-conn` | `IoU` $\ge 90\%$, `C_Kr` $\le 2\%$, `OK` | `IoU` $80\sim 90\%$, `C_Kr` $\le 8\%$, `OK` | `IoU` $< 80\%$ 또는 `Conn=WARN` |

### 조건부 통과 시 의사결정 트리
1. `H02·H03·H10`: 순수 `hidenn_td (ON)`가 `cos >= 0.995` 및 `C <= 1%` 달성 시 주력 채택; 미달 시 **`hidenn_pcg (C=OFF, u_init warm-start)`**를 TO 내부 표준으로 채택(`hidenn_td`는 대형 >25k DoF 초기 시드 전용, `C=ON`은 평면 클램프 굽힘 거친 격자 한정).
2. `H04`: `hidenn_fem`이 `Kratos` 오차 `<= 2%` 및 `r-adapt` 개선 입증 시 Bounding-Box 채움률 `< 0.45` 자동 라우팅.
3. `H05·H06`: `modal_1d_td`/`spacetime_pgd` 조건부 통과 시 대형 탐색 전용 + Kratos Eigenvalue/Bossak 최종 인증 의무화; 미달 시 `modal_cms` + `modal_transient_adjoint` 고정.
4. `H07~H10`: 아핀 파라미터는 **`Track C` / `Track C+ITD` (`4D A Priori`)**, 비아핀(하중위치·Warm-Start $\rho_0$)은 **`Track B` / `Track B+ITD` (`1D C-HiDeNN INN-TD`)** 채택. OOD 잔차 초과 시 향후 `Track D`(Predict-and-Correct PCG 보정) 착수 검토.

---

## 5. 파일 구조 및 CPU-Only 실행 로드맵 (`Phase H0`~`H3`)

```text
src/wht_hto/solvers/
 ├─ chidenn_1d_basis.py            # [보강] eval_chidenn_1d_weights(x_eval, knots, p, s, a)
 ├─ rom_inn_surrogate.py           # [보강] interp_kind="chidenn_1d"|"linear"|"lagrange", 잔차·1-step PCG 보정
 ├─ parametric_chidenn_td.py       # [신규] Track C: 4D A Priori Parametric C-HiDeNN-TD (X→Y→Z→Θ ALS)
 ├─ itd_sdf_blending.py            # [신규] +ITD 직교 레이어: SDF 블렌딩 φ|_ΓD=0 강제 BC (geometry/voxel_sdf.py 연계)
 └─ hidenn_fem_solver.py           # [보강] run_r_adaptivity_steps() (det J > 0 선탐색)

examples/stage0_hidenn_inference/  # [신규] Stage 0: 10대 FE 추론 검증 스위트
 ├─ common_fe_bench.py             # 공통 지표(u/C/σ_vM/∇C cos·L2/MAC/tracemalloc/N_be)·JSON·스코어카드
 ├─ h01_patch_and_beam_scaling.py
 ├─ h02_high_contrast_sensitivity.py
 ├─ h03_nonplanar_bc_and_lbracket.py
 ├─ h04_unstructured_and_radaptivity.py
 ├─ h05_modal_1d_td_vs_kratos.py
 ├─ h06_spacetime_pgd_vs_kratos.py
 ├─ h07_param_1d_material_inn_td.py
 ├─ h08_param_1d_geometry_morphing.py
 ├─ h09_param_1d_load_and_frf_sweep.py
 ├─ h10_to_loop_surrogate_gate.py
 └─ run_stage0_suite.py            # H01~H10 일괄 실행 → stage0_scorecard.json + Go/No-Go 리포트

tests/
 ├─ test_parametric_chidenn_td.py  # 4D A Priori 정합, Runge 억제, 누수 방지, @pytest.mark.cuda
 └─ test_stage0_fe_benchmarks.py   # 축소 격자 빠른 회귀 + @pytest.mark.kratos 교차검증
```

| 단계 | 작업 내용 | 검증 기준 | CPU 추정 시간 |
| :--- | :--- | :--- | :--- |
| **Phase H0** | 공통 벤치(`common_fe_bench.py`), `eval_chidenn_1d_weights`, `rom_inn_surrogate` 1D C-HiDeNN/잔차, `parametric_chidenn_td.py`, `itd_sdf_blending.py`, `hidenn_fem_solver` $r$-adaptivity | `uv run pytest tests/test_parametric_chidenn_td.py -m "not cuda"` + `ruff` 0 | `< 10 s` |
| **Phase H1** | `H01~H06` Data-Free FE 벤치마크 (**`Track FEM` vs `Track A` / `Track A+ITD`**) & `Kratos 10.4.4` 교차 실행 | 6개 JSON/PNG(`pasteljet`, 3D 실비율), `H01` 56k DoF `0 B`, `H02` $\nabla_\rho C$ `cos` | `2~4 min` |
| **Phase H2** | `H07~H10` 1D 매개변수 사전학습 (**`Track FEM` vs `Track A` vs `Track B`/`Track B+ITD` vs `Track C`/`Track C+ITD`**, ID/OOD, $N_{\text{be}}$) & TO 게이트 실행 | 4개 JSON/PNG + `stage0_scorecard.json` Go/No-Go 자동 판정 | `3~5 min` |
| **Phase H3** | `benchmark_guides.py` `Stage 0` HTML 포털 연동(18 → **28 HTML**), 회귀 테스트 통합, 마스터플랜 갱신 | `pytest -m "not cuda"` 전수 통과, `ruff` 0, HTML 링크/BOM 0 | 회귀 `+15~25 s` |

- **GPU(`@pytest.mark.cuda`) 확장성**: 모든 신규 4D ALS·PCG `matvec`에 `device: Literal["cpu", "cuda", "auto"] = "auto"` 시그니처 유지 및 Warp CUDA 패리티 테스트(`< 1e-5`)를 `@pytest.mark.cuda`로 분리.
