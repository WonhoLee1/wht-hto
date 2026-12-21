# Beyond-ESL 차세대 동적 위상최적화 이론적 배경 및 코드 개발 상세 계획

> **문서 버전**: `v1.0.0` | **기준일**: `2026-12-21` | **연동 마스터플랜**: [`MASTER_PLAN_PRD_TDD.md` (`v3.1.1`)](MASTER_PLAN_PRD_TDD.md)
> **대상 범위**: `WHT-HTO` Phase 5A(`F-14`: Modal Transient Adjoint) · Phase 5B(`F-15`: Direct Transient Adjoint) · Phase 5C(`F-16`: Space-Time PGD / INN-TD)의 엄밀한 수학 정식화, 기존 코드베이스 직결 아키텍처, 마일스톤 및 정량 검증 게이트 명세서.
> **단위·정밀도 계약**: 내부 솔버 단위계 `mm - N - s - MPa - tonne`, 전역 `FP64`(`np.float64` / `wp.float64` / `jax_enable_x64=True`), Windows CPU/CUDA 이중 백엔드 유지.

---

## 1. 배경 및 ESLM(등가정하중법)의 수학적 한계

### 1.1 3D 과도 동역학 지배방정식 vs ESLM 정적 서브문제

로봇 프레임의 이산 선형 과도 동역학 방정식은 다음과 같습니다.

$$
\mathbf{M}(\rho)\,\ddot{\mathbf{u}}(t) + \mathbf{C}(\rho)\,\dot{\mathbf{u}}(t) + \mathbf{K}(\rho)\,\mathbf{u}(t) = \mathbf{f}(t, \rho), \qquad \mathbf{u}(0) = \mathbf{u}_0,\; \dot{\mathbf{u}}(0) = \dot{\mathbf{u}}_0
$$

여기서 $\mathbf{f}(t, \rho) = \mathbf{f}_{\text{ext}}(t) + \mathbf{f}_{\text{inert}}(\rho, t)$는 모터 축 6-DoF RBE 하중과 강체 운동에 의한 설계 의존 D'Alembert 관성력의 합입니다.

등가정하중법(ESLM)은 외곽 반복(Outer Loop)에서 현재 설계 $\rho^{(k)}$의 과도 응답 $\mathbf{u}_{\text{dyn}}(t_s)$를 구한 뒤, 핵심 시점 $t_s \in \mathcal{T}^*$에서 등가정하중을 정의합니다.

$$
\mathbf{f}_{\text{ESL}}^{(s)}(\rho^{(k)}) = \mathbf{K}(\rho^{(k)})\,\mathbf{u}_{\text{dyn}}(t_s) = \mathbf{f}(t_s, \rho^{(k)}) - \mathbf{M}(\rho^{(k)})\ddot{\mathbf{u}}_{\text{dyn}}(t_s) - \mathbf{C}(\rho^{(k)})\dot{\mathbf{u}}_{\text{dyn}}(t_s)
$$

내곽 최적화(Inner Loop)에서는 $\mathbf{f}_{\text{ESL}}^{(s)}$를 상수로 고정한 정적 평형식 $\mathbf{K}(\rho)\mathbf{u}_s = \mathbf{f}_{\text{ESL}}^{(s)}$만 풀며, 정적 자기수반(self-adjoint) 민감도를 사용합니다.

### 1.2 Stolpe (2014, 2018) KKT 비일치성 요약

동일 목적함수 $J(\mathbf{u}(t_s), \rho)$에 대해 **진정한 동적 민감도**와 **ESLM 내곽 정적 민감도**를 비교하면 다음 차이가 발생합니다.

- **진정한 동적 민감도 방정식** ($\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{K}\mathbf{u}=\mathbf{f}$를 $\rho_e$로 미분):
  $$
  \mathbf{K}\frac{\partial \mathbf{u}}{\partial \rho_e} = \frac{\partial \mathbf{f}}{\partial \rho_e} - \frac{\partial \mathbf{K}}{\partial \rho_e}\mathbf{u} - \underbrace{\left(\frac{\partial \mathbf{M}}{\partial \rho_e}\ddot{\mathbf{u}} + \mathbf{M}\frac{\partial \ddot{\mathbf{u}}}{\partial \rho_e} + \frac{\partial \mathbf{C}}{\partial \rho_e}\dot{\mathbf{u}} + \mathbf{C}\frac{\partial \dot{\mathbf{u}}}{\partial \rho_e}\right)}_{\text{ESLM 내곽 루프에서 누락되는 동적 민감도 항}}
  $$
- **ESLM 내곽 정적 민감도 방정식** ($\mathbf{f}_{\text{ESL}}$ 고정):
  $$
  \mathbf{K}\frac{\partial \mathbf{u}_s}{\partial \rho_e} = -\frac{\partial \mathbf{K}}{\partial \rho_e}\mathbf{u}_s \quad \left(+\,\frac{\partial \mathbf{f}_{\text{inert}}}{\partial \rho_e}\;\text{보정 가능}\right)
  $$

따라서 다음 조건에서는 ESLM의 외곽 반복이 진정한 KKT 최적점에 도달하지 않거나 진동합니다(Stolpe 2014; Stolpe et al. 2018).
1. **공진 근접 / 위상 이동**: 설계 변경에 따라 고유진동수 $\omega_k(\rho)$가 가진 주파수 근처를 통과하면 $\partial\ddot{\mathbf{u}}/\partial\rho_e$와 감쇠 위상항이 폭발적으로 커집니다.
2. **급충격 과도 구간**: 예) [`data/profiles/leg_jump_landing_70kg.csv`](../data/profiles/leg_jump_landing_70kg.csv)(상승 `15 ms`, `11 g`, `3.2 BW`)처럼 고주파 성분과 관성 응답이 동시에 지배하는 경우.
3. **고속 가감속 관성 지배 모션**: 병진·원심·오일러 관성력이 질량 분포($\rho$)에 강하게 의존할 때.

> **WHT-HTO `v3.0.0` 현재 구현과의 관계**: 현재 `WHT-HTO`는 `Outer ESL`에 Pedersen(2000) 실 고유모드 재추출, 모드 가속 보정, 그리고 `+2 u^T (df_inert / drho_e)` 설계 의존 관성 민감도까지 통합되어 표준 정적 피크 TO를 크게 능가합니다. 그러나 여전히 **$\partial\ddot{\mathbf{u}}/\partial\rho$, $\partial\mathbf{C}/\partial\rho$, $\partial\omega_k/\partial\rho$, $\partial\boldsymbol{\phi}_k/\partial\rho$**의 완전한 시간영역 연쇄 미분은 포함하지 못합니다.

### 1.3 재사용 가능한 WHT-HTO `v3.0.0` 기존 자산

| 기존 모듈 / 함수 | 파일 경로 | Beyond-ESL 재사용 역할 |
| :--- | :--- | :--- |
| `compute_structural_eigenmodes` | `src/wht_hto/dynamics/esl_extractor.py` | Pedersen(2000) 수정 질량 기반 M-직교정규 고유치/고유벡터 추출 |
| `newmark_modal_integrate` | `src/wht_hto/dynamics/transient_newmark.py` | 무조건 안정 Newmark-$\beta$ ($\gamma=0.5, \beta=0.25$) 전방 적분 기준선 |
| `compute_dalembert_sensitivity_u_dot_df` | `src/wht_hto/mbd/inertia_loads.py` | COM 이동 어드조인트 항 포함 `u^T (df_inert / drho_e)` 정확 민감도 |
| `project_dalembert_modal_forces` | `src/wht_hto/mbd/inertia_loads.py` | 벡터화 모달 관성력 투영 $\boldsymbol{\Phi}^T \mathbf{f}_{\text{inert}}(\rho, t)$ |
| `evaluate_eigenfreq_constraint` | `src/wht_hto/optimization/responses.py` | Pedersen(2000) 질량 미분 계수(`drho_m`) 및 KS smooth-min 패턴 |
| `NLopt (LD_CCSAQ / LD_MMA)` | `src/wht_hto/optimization/nlopt_optimizer.py` | 다중 제약(체적·$f_1$·응력·동적 목적/제약) 1차 표준 옵티마이저 |
| `jax_backend.py` / `warp_backend.py` | `src/wht_hto/backends/` | FP64 JAX AD(`jax_enable_x64=True`) 및 NVIDIA Warp CPU/CUDA 커널 |
| `run_kratos_implicit_dynamic_verification` | `src/wht_hto/kratos_adapter/implicit_dynamic.py` | Kratos `10.4.4` Bossak/Newmark 독립 최종 교차검증 게이트 |

---

## 2. Beyond-ESL 3대 기법 정량 비교 및 2-Stage 운용 전략

### 2.1 3대 대안 기법 비교표

| 비교 항목 | Phase 5A: `Modal Transient Adjoint` (최우선 권장) | Phase 5B: `Direct Transient Adjoint` (기준선·비선형) | Phase 5C: `Space-Time PGD / INN-TD` (연구 확장) |
| :--- | :--- | :--- | :--- |
| **핵심 아이디어** | 상위 $m=20\sim 50$ 고유모드 좌표계 $q_k(t)$ Newmark-$\beta$ 적분 전체를 AD/수반 역전파 + Mode-Acceleration 정적 보정 | 3D 과도 방정식 $\mathbf{M}\ddot{\mathbf{u}}+\mathbf{C}\dot{\mathbf{u}}+\mathbf{K}\mathbf{u}=\mathbf{f}$ 전 시간구간 역방향 수반 적분(Binomial Checkpointing) | 공간 $(x,y,z)$뿐 아니라 시간 $t$까지 1D 모드 $T_m(t)$로 분리해 시간 루프 없이 교대 ALS 풀이 |
| **시간 복잡도 (1회 반복)** | $O(N_{\text{eig}} + m N_t + N_b N_{\text{solve}})$ (`m=20~50`, `N_b<=15`) | $O(N_{\text{fact}} + N_t \cdot N_{\text{bsolve}})$ + 체크포인트 재적분 $O(\log N_t)$ | $O(M_{\text{st}} \cdot (n_x+n_y+n_z+N_t))$ (비분리 충격 시 $M_{\text{st}}$ 증가) |
| **메모리 복잡도** | $O(m \cdot n_{\text{dof}} + m \cdot N_t)$ (초경량) | $O(s_{\text{ckpt}} \cdot n_{\text{dof}})$ (Revolve: $s_{\text{ckpt}} \sim \log N_t$) | $O(M_{\text{st}} \cdot (n_x+n_y+n_z+N_t))$ (초저메모리) |
| **민감도 정확도** | 절단 모드 내 **Exact** + 정적 잔차 **Exact** (국부 고주파 동적 관성은 $m$ 증가 시 수렴) | 이산 방정식 대비 **이론상 완전 Exact** (모드 절단 0) | 저랭크 분리 오차 존재(충격파에서 모드 증가 필요) |
| **관성·감쇠·공진 이동 반영** | O (완전 반영) | O (완전 반영) | O (잔차 수렴 시 반영) |
| **급충격·비선형 확장** | 선형 + 급충격(Mode-Acceleration 보강) | 선형·비선형·접촉까지 확장 가능 | 선형 시공간 분리 문제에 최적 |
| **WHT-HTO 적합성 / 난이도** | **최상** (기존 `newmark`/`eigsh`/`warp`/`jax` 직결) / **중** | **상** (소·중규모 검증 기준선) / **중~상** | **상** (`C-HiDeNN-TD` 철학 일치) / **상** |

### 2.2 2-Stage 실무 운용 전략

1. **Stage 1 — 고속 탐색 (`dynamic_method="esl"`, 기본 유지)**:
   복수 동작(`D04` 등) 및 초기 설계 공간 탐색은 기존 **Outer ESL**로 빠르게 수행하여 실행 가능하고 연결성이 검증된 초기 위상 $\rho_{\text{ESL}}^*$를 확보합니다.
2. **Stage 2 — 정밀 동적 수반 최적화 (`dynamic_method="modal_adjoint"`, `two_stage_esl_warmstart=True`)**:
   공진 근접·급충격이 지배적인 고속 로봇 프레임에는 $\rho_{\text{ESL}}^*$로 Warm-Start한 뒤 **`Modal Transient Adjoint`**를 수행하여 관성·감쇠·공진 이동 민감도를 직접 최적화합니다.
3. **최종 독립 검증 게이트**:
   최적화된 형상은 반드시 **Kratos Multiphysics `10.4.4` Implicit Dynamic(Bossak/Newmark-$\beta$)**으로 전 시계열 응력($\sigma_{\text{vM}}$ P99/Max), 변위, $f_1$, DAF, 3D 연결성을 독립 검증합니다.

---

## 3. [Phase 5A — 최우선] 모달 과도 수반법 완전 수학 정식화

### 3.1 전방 해석: Pedersen (2000) 고유치 & 모달 Newmark-$\beta$

설계변수 $\rho \xrightarrow{\text{Symm/Filter/Mfg/Heaviside}} \rho_{\text{phys}}$에 대해 강성과 질량을 보간합니다.

$$
E_e(\rho_e) = E_{\min} + \rho_e^p (E_0 - E_{\min}), \qquad
\rho_{m,e}(\rho_e) = \begin{cases}
\rho_e, & \rho_e \ge \rho_c \\
\rho_c \left(\dfrac{\rho_e}{\rho_c}\right)^6, & \rho_e < \rho_c
\end{cases}
$$

저밀도 인공 모드를 제거한 일반화 고유치 문제($m=20\sim 50$개 최저 모드)를 풉니다.

$$
\mathbf{K}(\rho)\,\boldsymbol{\phi}_k = \lambda_k\,\mathbf{M}(\rho)\,\boldsymbol{\phi}_k, \qquad \boldsymbol{\phi}_j^T \mathbf{M}(\rho)\,\boldsymbol{\phi}_k = \delta_{jk}, \qquad \omega_k = \sqrt{\lambda_k}
$$

자유도 축소 방정식(모달 감쇠비 $\zeta_k$, 일반화 하중 $p_{k,n} = \boldsymbol{\phi}_k^T \mathbf{f}(t_n, \rho)$)은 다음과 같습니다.

$$
\ddot{q}_k(t) + 2\zeta_k\omega_k \dot{q}_k(t) + \omega_k^2 q_k(t) = p_k(t), \qquad k = 1, \dots, m
$$

기존 [`newmark_modal_integrate`](../src/wht_hto/dynamics/transient_newmark.py)와 완전히 동일한 평균 가속도 Newmark-$\beta$ ($\gamma = \tfrac{1}{2}, \beta = \tfrac{1}{4}$, $a_0 = \frac{4}{\Delta t^2}, a_1 = \frac{2}{\Delta t}, a_2 = \frac{4}{\Delta t}$) 이산화식을 사용합니다.

$$
c_k = 2\zeta_k\omega_k, \qquad k_{\text{eff},k} = \lambda_k + a_0 + a_1 c_k
$$
$$
q_{k,n+1} = \frac{p_{k,n+1} + (a_0 q_{k,n} + a_2 \dot{q}_{k,n} + \ddot{q}_{k,n}) + c_k(a_1 q_{k,n} + \dot{q}_{k,n})}{k_{\text{eff},k}}
$$
$$
\ddot{q}_{k,n+1} = a_0(q_{k,n+1} - q_{k,n}) - a_2\dot{q}_{k,n} - \ddot{q}_{k,n}, \qquad \dot{q}_{k,n+1} = \dot{q}_{k,n} + \frac{\Delta t}{2}(\ddot{q}_{k,n} + \ddot{q}_{k,n+1})
$$

### 3.2 Mode-Acceleration 정적 보정 및 15기저 고속화

상위 $m$개 모드만 절단하면 급충격 시 고주파 국부 하중 경로의 정적 오차가 남습니다. **Mode-Acceleration** 보정으로 정적 절단 오차를 정확히 `0`으로 만듭니다.

$$
\mathbf{u}_n = \boldsymbol{\Phi}\mathbf{q}_n + \mathbf{U}_{\text{stat},n} - \boldsymbol{\Phi}\mathbf{q}_{\text{qs},n}, \qquad
\mathbf{U}_{\text{stat},n} = \mathbf{K}(\rho)^{-1}\mathbf{f}(t_n, \rho), \qquad
q_{\text{qs},k,n} = \frac{p_{k,n}}{\lambda_k}
$$

**15기저 고속화 (전 시간스텝 $\mathbf{K}^{-1}$ 재풀이 제거)**:
시변 하중 벡터 $\mathbf{f}(t_n, \rho)$는 선형 중첩으로 정확히 분리됩니다.
- **외부 6-DoF RBE 기저 (6개)**: $\mathbf{B}_{\text{rbe}} \in \mathbb{R}^{n_{\text{dof}} \times 6}$에 시계열 계수 $\mathbf{c}_{\text{ext}}(t_n) = [F_x, F_y, F_z, M_x, M_y, M_z]^T(t_n)$
- **D'Alembert 강체 관성력 기저 (병진/중력 3개 + 각가속도·원심력 텐서 $\mathbf{A}(t) = [\boldsymbol{\alpha}]_\times + [\boldsymbol{\omega}]_\times^2$ 성분 9개, 합계 최대 12개; 대칭·중력 결합 시 실질 12\~15개 단위 정적 기저)**

$$
\mathbf{f}(t_n, \rho) = \sum_{b=1}^{N_b} \mathbf{b}_b(\rho)\,c_{b,n}, \qquad
\mathbf{K}(\rho)\,\mathbf{V}_b = \mathbf{b}_b(\rho) \implies \mathbf{U}_{\text{stat},n} = \sum_{b=1}^{N_b} \mathbf{V}_b\,c_{b,n}
$$

매 최적화 반복에서 $\mathbf{K}_{\mathcal{F}\mathcal{F}}$ 분해(`splu`) 또는 `hidenn_pcg` 1회 준비 후 $N_b \le 15$회 전진·후진 대입만으로 $N_t = 400\sim 1050$ 스텝의 정적 보정 변위장을 밀리초 단위로 정확히 복원합니다. 또한 `mode_accel_corr_ratio = ||U_stat - Phi q_qs|| / ||Phi q||`를 진단 지표로 기록하여 모드 수 $m$의 충분성을 정량 점검합니다.

### 3.3 지원 동적 목적함수 및 제약조건 (3종)

1. **시간적분 동적 컴플라이언스 / 변형에너지** (기본 목적함수, `objective="time_integrated_compliance"`):
   $$
   J_{\text{MDC}} = \frac{1}{T} \sum_{n=0}^{N_t - 1} w_n\,\mathbf{f}_n^T \mathbf{u}_n, \qquad
   J_U = \frac{1}{2T} \sum_{n=0}^{N_t - 1} w_n\,\mathbf{u}_n^T \mathbf{K}\mathbf{u}_n
   $$
   여기서 $w_n$은 사다리꼴 시간 적분 가중치이며, Mode-Acceleration 항은 $\mathbf{f}_n^T \mathbf{u}_n = \mathbf{p}_n^T (\mathbf{q}_n - \mathbf{q}_{\text{qs},n}) + \sum_{a,b} c_{a,n} c_{b,n} \mathbf{b}_a^T \mathbf{V}_b$로 완전 분리되어 $n_{\text{dof}} \times N_t$ 전체 배열을 메모리에 올리지 않고도 계산됩니다.
2. **시간-공간 KS 피크 동적 에너지·국부 변위** (`objective="ks_peak_energy"` 또는 `"ks_peak_disp"`):
   $$
   J_{\text{KS-E}} = \frac{1}{\kappa_t} \ln\left(\frac{1}{N_t}\sum_{n=0}^{N_t-1} \exp(\kappa_t E_n / E_{\text{ref}})\right)
   $$
   국부 변위 제약은 관측 벡터 $\mathbf{l}$에 대해 $u_{\text{obs},n} = (\boldsymbol{\Phi}^T \mathbf{l})^T (\mathbf{q}_n - \mathbf{q}_{\text{qs},n}) + (\mathbf{V}^T \mathbf{l})^T \mathbf{c}_n$로 축소 계산합니다.
3. **시간-공간 P-norm 동적 폰미제스 응력 제약** (선택 확장, `M5A-4` 이후):
   상위 에너지 피크 $S$개 시간스텝(또는 전체 스트라이드 샘플)에서 복원한 $\mathbf{u}_n$에 기존 `pnorm_stress_qp_with_grad`와 이중(시간-공간) KS/P-norm 집계를 적용합니다.

### 3.4 일관 이산 수반 민감도 (Consistent Discrete Adjoint — Jensen et al. 2014)

연속 수반(미분 후 이산화)과 달리 **이산화 후 미분(Differentiate-then-Backprop)**을 적용하면 Newmark-$\beta$ 유한차분(FD) 도함수와 기계 정밀도 수준으로 일치합니다.

#### 단계 A: 시간 루프 역전파 (3종 백엔드 교차검증)

상태 $\mathbf{s}_n = [\mathbf{q}_n, \dot{\mathbf{q}}_n, \ddot{\mathbf{q}}_n]^T$와 전방 연산자 $\mathbf{s}_{n+1} = \mathcal{F}_n(\mathbf{s}_n, \boldsymbol{\lambda}, \mathbf{p}_n, \mathbf{p}_{n+1})$에 대해 $J$의 직접 미분 $\bar{\mathbf{q}}_n = \frac{\partial J}{\partial \mathbf{q}_n}$, $\bar{\mathbf{p}}_n^{\text{dir}} = \frac{\partial J}{\partial \mathbf{p}_n}$를 시드로 역방향 점화식을 수행합니다.

- **`analytic` (NumPy FP64 기준선)**: `newmark_modal_adjoint_backward()` — 역방향 상태 수반 $[\boldsymbol{\eta}_q, \boldsymbol{\eta}_{\dot{q}}, \boldsymbol{\eta}_{\ddot{q}}]$을 $n = N_t - 1 \to 0$으로 전파하며, $\bar{\boldsymbol{\lambda}}^{\text{time}} = \sum_n \frac{\partial \mathcal{F}_n}{\partial \boldsymbol{\lambda}}^T \boldsymbol{\eta}_{n+1}$ 및 $\bar{\mathbf{p}}_n^{\text{time}}$를 누적합니다.
- **`jax` (FP64 `jax.lax.scan`)**: `jax_enable_x64=True` 환경에서 동일 Newmark 전방 루프를 `jax.lax.scan`으로 작성하고 `jax.value_and_grad`로 자동 역전파합니다.
- **`warp` (CPU/CUDA `wp.Tape()`)**: NVIDIA Warp 커널에서 모달 스텝 전방 테이프를 기록하고 `tape.backward()`로 역전파합니다(GPU 부재 시 CPU 디바이스 자동 폴백, CUDA 코드 경로 유지).
- **수락 기준**: 동일 입력에서 `analytic` vs `jax` vs `warp` 민감도 상대오차 `< 1e-12`.

#### 단계 B: 절단 고유공간 라그랑주 수반 (전체 $N$개 모드 불필요)

단계 A와 정적 보정에서 모인 $\bar{\lambda}_k = \frac{\partial J}{\partial \lambda_k}$ 및 $\bar{\boldsymbol{\phi}}_k = \frac{\partial J}{\partial \boldsymbol{\phi}_k}$를 고유치/고유벡터 제약에 연결하는 라그랑주 범함수를 정의합니다.

$$
\mathcal{L} = J(\boldsymbol{\Lambda}, \boldsymbol{\Phi}, \mathbf{V}, \rho)
+ \sum_{k=1}^{m} \boldsymbol{\mu}_k^T (\mathbf{K} - \lambda_k \mathbf{M})\boldsymbol{\phi}_k
+ \sum_{k=1}^{m} \gamma_k (\boldsymbol{\phi}_k^T \mathbf{M}\boldsymbol{\phi}_k - 1)
+ \sum_{b=1}^{N_b} \boldsymbol{\nu}_b^T (\mathbf{K}\mathbf{V}_b - \mathbf{b}_b)
$$

정류 조건 $\frac{\partial \mathcal{L}}{\partial \lambda_k} = 0$ 및 $\frac{\partial \mathcal{L}}{\partial \boldsymbol{\phi}_k} = 0$으로부터 다음 조건을 얻습니다.

1. **직교 제약**: $\boldsymbol{\phi}_k^T \mathbf{M} \boldsymbol{\mu}_k = \bar{\lambda}_k$
2. **수반 방정식**: $(\mathbf{K} - \lambda_k \mathbf{M})\boldsymbol{\mu}_k + 2\gamma_k \mathbf{M}\boldsymbol{\phi}_k = -\bar{\boldsymbol{\phi}}_k$
3. 양변에 $\boldsymbol{\phi}_k^T$를 좌곱하면 $(\mathbf{K}-\lambda_k\mathbf{M})\boldsymbol{\phi}_k=\mathbf{0}$이므로 **정규화 승수**가 즉시 결정됩니다:
   $$
   \gamma_k = -\frac{1}{2}\,\boldsymbol{\phi}_k^T \bar{\boldsymbol{\phi}}_k
   $$
4. **전체 $N$개 모드 없이 푸는 직교 분해 해법**:
   $$
   \boldsymbol{\mu}_k = \bar{\lambda}_k \boldsymbol{\phi}_k + \sum_{\substack{j=1 \\ j \neq k}}^{m} c_{kj}\,\boldsymbol{\phi}_j + \boldsymbol{\mu}_k^\perp, \qquad \boldsymbol{\Phi}^T \mathbf{M} \boldsymbol{\mu}_k^\perp = \mathbf{0}
   $$
   - 보유 모드 교차 계수:
     $$
     c_{kj} = -\frac{\boldsymbol{\phi}_j^T \bar{\boldsymbol{\phi}}_k}{\lambda_j - \lambda_k}
     $$
     근접·중복 고유치($|\lambda_j - \lambda_k| / \max(\lambda_k, \lambda_j) < \epsilon_{\text{deg}}$, 기본 `1e-3`)에서는 Tikhonov 정규화 $\frac{\lambda_j - \lambda_k}{(\lambda_j - \lambda_k)^2 + \delta^2}$ 또는 부공간 블록 평균 처리를 적용합니다.
   - 직교 여공간 성분 $\boldsymbol{\mu}_k^\perp$ (모든 보유 모드 $\boldsymbol{\Phi}$와 $\mathbf{M}$-직교이므로 특이하지 않음):
     $$
     (\mathbf{K} - \lambda_k \mathbf{M})\,\boldsymbol{\mu}_k^\perp = -\mathbf{r}_k^\perp, \qquad
     \mathbf{r}_k^\perp = \bar{\boldsymbol{\phi}}_k - \mathbf{M}\boldsymbol{\Phi}(\boldsymbol{\Phi}^T \bar{\boldsymbol{\phi}}_k)
     $$
     이미 조립된 `lu_ff` ($\mathbf{K}_{\mathcal{F}\mathcal{F}}^{-1}$)를 전처리기로 쓰는 **$\mathbf{M}$-직교 투영 PCG/MINRES** (또는 고정점 반복)로 통상 `3~8`회 만에 `< 1e-10` 수렴합니다.
5. **15기저 Mode-Acceleration 정적 수반 방정식**:
   $$
   \mathbf{K}\,\boldsymbol{\nu}_b = -\frac{\partial J}{\partial \mathbf{V}_b}, \qquad b = 1, \dots, N_b
   $$
   동일한 `lu_ff` (또는 `hidenn_pcg`)를 재사용하여 즉시 해를 구합니다.

#### 단계 C: 최종 요소별 민감도 합산

$$
\frac{dJ}{d\rho_e} = \left.\frac{\partial J}{\partial \rho_e}\right|_{\text{explicit}}
+ \sum_{k=1}^{m} \left[\boldsymbol{\mu}_k^T \left(\frac{\partial \mathbf{K}}{\partial \rho_e} - \lambda_k \frac{\partial \mathbf{M}}{\partial \rho_e}\right)\boldsymbol{\phi}_k
+ \gamma_k\,\boldsymbol{\phi}_k^T \frac{\partial \mathbf{M}}{\partial \rho_e}\boldsymbol{\phi}_k\right]
+ \sum_{b=1}^{N_b} \boldsymbol{\nu}_b^T \left(\frac{\partial \mathbf{K}}{\partial \rho_e}\mathbf{V}_b - \frac{\partial \mathbf{b}_b}{\partial \rho_e}\right)
+ \sum_{n=0}^{N_t - 1} \left(\sum_{k=1}^{m} \bar{p}_{k,n}\,\boldsymbol{\phi}_k\right)^T \frac{\partial \mathbf{f}_{\text{inert}}(\rho, t_n)}{\partial \rho_e}
$$

마지막 항과 $\boldsymbol{\nu}_b^T \frac{\partial \mathbf{b}_b}{\partial \rho_e}$는 기존 [`compute_dalembert_sensitivity_u_dot_df`](../src/wht_hto/mbd/inertia_loads.py)를 수반 변위 벡터($\sum_k \bar{p}_{k,n}\boldsymbol{\phi}_k$ 또는 $-\boldsymbol{\nu}_b$)로 그대로 호출해 COM 이동 어드조인트 항까지 누락 없이 계산합니다. 이후 기존 Helmholtz / 제조 공정 필터 / Heaviside 연쇄법칙으로 설계변수 $\rho$에 대한 최종 그래디언트를 반환합니다.

---

## 4. [Phase 5B] 직접 3D 과도 수반법 (`Direct Transient Adjoint`) + Revolve Checkpointing

모드 절단이 전혀 없는 **이론상 완전한 동적 수반 기준선**이자 향후 비선형·접촉 과도 최적화 확장을 위한 경로입니다.

1. **전방 Newmark-$\beta$ (3D 유효 강성 1회 분해)**:
   Rayleigh 감쇠 $\mathbf{C} = \alpha_M \mathbf{M} + \beta_K \mathbf{K}$ 하에서 선형 문제는 유효 강성 행렬 $\hat{\mathbf{K}} = \mathbf{K} + a_1 \mathbf{C} + a_0 \mathbf{M}$을 최적화 1회 반복당 **단 1회** `splu` 분해한 뒤 $N_t$ 스텝 전진·후진 대입만 수행합니다.
2. **일관 이산 역방향 수반 점화식** (Jensen et al. 2014):
   전방 상태 $(\mathbf{u}_n, \dot{\mathbf{u}}_n, \ddot{\mathbf{u}}_n)$로부터 $\hat{\mathbf{K}}^T \boldsymbol{\lambda}_n = \text{RHS}_n(\boldsymbol{\lambda}_{n+1}, \partial J / \partial \mathbf{u}_n)$를 역순으로 풀이하며, 동일한 `splu` 인자를 재사용합니다.
3. **Binomial Checkpointing (`Revolve`, Griewank & Walther 2000)**:
   전체 궤적 메모리 $O(N_t \cdot n_{\text{dof}})$ 대신 $S$개 체크포인트 슬롯만 유지하여 메모리 사용량을 $O(S \cdot n_{\text{dof}})$ (예: $N_t=1000, S=10$ 시 약 `100×` 절감)로 줄이는 대신 재계산 횟수를 최소 $\binom{t+S}{S} \ge N_t$ 수준으로 억제합니다.
4. **역할**: 소·중규모 격자(`<= 10,000 DoF`)에서 Phase 5A(`Modal Transient Adjoint`)의 모드 절단 오차 검증 및 비선형·급충격 확장 기반.

---

## 5. [Phase 5C] 시공간 분리 `Space-Time PGD / INN-TD`

`C-HiDeNN-TD`의 1D 변수 분리 철학을 시간 축 $t$까지 확장하여 시간 루프를 제거합니다.

1. **4D 시공간 분리 표현**:
   $$
   u_d(x, y, z, t) \approx \sum_{m=1}^{M_{\text{st}}} X_{d,m}(x)\,Y_{d,m}(y)\,Z_{d,m}(z)\,T_{d,m}(t), \qquad d \in \{x, y, z\}
   $$
   시간 축에도 1D 유한요소(또는 1D C-HiDeNN) 기저 행렬 $\mathbf{M}_t, \mathbf{C}_t, \mathbf{K}_t \in \mathbb{R}^{N_t \times N_t}$를 조립하고, 공간(`CHiDeNNTDSolver3D` / `MorphedGrid1D`)과 시간(`T_m`) 방향 교대 Galerkin ALS를 수행합니다.
2. **급충격 비분리성 대응 — `Time-Slab PGD`**:
   `leg_jump_landing_70kg.csv`와 같은 급충격파는 단일 전 구간에서 시간 모드 $M_{\text{st}}$가 폭증하므로, 시간 구간 $[0, T]$를 짧은 슬랩 $[t_{s}, t_{s+1}]$으로 분할하고 이전 슬랩 종단 조건을 다음 슬랩 초기 조건으로 연속 전달하는 **Time-Slab PGD**를 기본 전략으로 채택합니다.
3. **메모리 이점**: 전 시공간 해가 $O(M_{\text{st}}(n_x+n_y+n_z+N_t))$로 압축되어 고해상도 3D + 긴 모션 주기(`> 10,000` 스텝)의 초저메모리 해석·최적화에 유리합니다.

---

## 6. 코드 아키텍처 및 단계별 개발 계획

### 6.1 신규·수정 모듈 구조 및 공개 API 명세

| 모듈 경로 | 신규/수정 | 핵심 클래스 · 함수 시그니처 |
| :--- | :---: | :--- |
| `src/wht_hto/dynamics/modal_transient_adjoint.py` | 신규 (5A) | `ModalTransientAdjointConfig`, `ModalTransientAdjointResult`, `newmark_modal_adjoint_backward(...)`, `solve_eigenvector_adjoint_modes(...)`, `evaluate_modal_transient_objective_and_grad(...)` |
| `src/wht_hto/dynamics/direct_transient_adjoint.py` | 신규 (5B) | `DirectTransientAdjointConfig`, `revolve_schedule(...)`, `evaluate_direct_transient_objective_and_grad(...)` |
| `src/wht_hto/dynamics/spacetime_pgd_solver.py` | 신규 (5C) | `SpaceTimePGDConfig`, `SpaceTimePGDSolution`, `solve_spacetime_pgd_3d(...)` |
| `src/wht_hto/dynamics/__init__.py` | 수정 | Phase 5 공개 심볼 re-export |
| `src/wht_hto/api.py` | 수정 (5A) | `DesignProblem.solve(..., dynamic_method="esl", modal_adjoint_config=None, two_stage_esl_warmstart=True)` 및 `check_gradients(dynamic_method=...)` 연동 |
| `src/wht_hto/__init__.py` | 수정 (5A) | `ModalTransientAdjointConfig`, `ModalTransientAdjointResult`, `evaluate_modal_transient_objective_and_grad` 최상위 export |
| `examples/stage2_dynamic/d05_beyond_esl_modal_adjoint.py` | 신규 (5A) | 공진 근접 사인파 & `leg_jump_landing_70kg.csv` Outer ESL vs `Modal Transient Adjoint` 1:1 비교 대시보드 + HTML 포털 연동 |
| `tests/test_modal_transient_adjoint.py` | 신규 (5A) | 3종 백엔드 일치, 단일/중복 고유치 FD, COM 이동 관성 FD, Mode-Acceleration 잔차 0, 2-Stage 수렴, Kratos 교차검증 |

#### 핵심 데이터클래스 초안 (`modal_transient_adjoint.py`)

```python
@dataclass(frozen=True)
class ModalTransientAdjointConfig:
    """Configuration for Phase 5A Modal Transient Adjoint optimization."""
    n_modes: int = 24
    objective: Literal["time_integrated_compliance", "time_integrated_energy", "ks_peak_energy", "ks_peak_disp"] = "time_integrated_compliance"
    time_backend: Literal["analytic", "jax", "warp"] = "analytic"
    device: Literal["cpu", "cuda", "auto"] = "auto"
    include_mode_acceleration: bool = True
    include_inertia: bool = True
    damping_zeta: float = 0.03
    ks_kappa: float = 12.0
    deg_eig_tol: float = 1e-3
    deg_reg_eps: float = 1e-6
    perp_pcg_tol: float = 1e-10
    perp_pcg_max_iter: int = 30
    pedersen_cutoff: float = 0.1
    warn_mode_accel_ratio: float = 0.25

@dataclass
class ModalTransientAdjointResult:
    """Result container including value, exact gradient, and diagnostic ratios."""
    objective_value: float
    grad_rho_3d: np.ndarray
    freqs_hz: list[float]
    daf: float
    mode_accel_corr_ratio: float
    max_perp_residual: float
    deg_mode_pairs: list[tuple[int, int]]
    time_backend_used: str
    elapsed_s: float
```

### 6.2 단계별 마일스톤 및 정량 Exit Gate

| 마일스톤 | 구현 범위 | 정량 완료 기준 (Exit Gate) |
| :--- | :--- | :--- |
| **`M5A-1`** | `modal_transient_adjoint.py` 코어: 전방 Newmark-$\beta$ + 15기저 Mode-Acceleration + `newmark_modal_adjoint_backward()` (`analytic` FP64 + `jax.lax.scan` FP64 + `warp` CPU/CUDA 테이프) | 3종 백엔드(`analytic`/`jax`/`warp`) 간 $\bar{\boldsymbol{\lambda}}, \bar{\mathbf{p}}$ 상대오차 **`< 1e-12`**, 시간 루프 단독 FD 상대오차 **`< 1e-6`**, GPU 부재 시 `warp` CPU 폴백 정상 동작 |
| **`M5A-2`** | `solve_eigenvector_adjoint_modes()` (절단 고유공간 라그랑주 수반 + 중복 고유치 Tikhonov/부공간 보호 + `lu_ff` 전처리 직교 여공간 PCG/MINRES) + COM 이동 `compute_dalembert_sensitivity_u_dot_df` 합산 | 단일·근접·중복 고유치 케이스(정사각 대칭 빔 포함) 전체에 대해 `dJ/drho_e` 중심 유한차분(FD) 상대오차 **`< 1e-5`**, 여공간 수반 잔차 **`< 1e-9`** |
| **`M5A-3`** | `api.py` & `__init__.py` 통합: `dynamic_method="esl" \| "modal_adjoint"`, `two_stage_esl_warmstart=True`, `check_gradients()`, `NLopt (LD_CCSAQ / LD_MMA)` 연결 | 기존 **`108 passed`** 전체 회귀 무손상 + 신규 `test_modal_transient_adjoint.py` 통과 + `DesignProblem.check_gradients(dynamic_method="modal_adjoint")` **`< 1e-5`** |
| **`M5A-4`** | `D05` 벤치마크 (`d05_beyond_esl_modal_adjoint.py`): ① 공진 근접 사인파, ② `leg_jump_landing_70kg.csv` (15 ms, 11 g)에서 `Outer ESL` vs `Modal Transient Adjoint` (Stage 2 Warm-Start) 비교 + Kratos `10.4.4` Implicit Dynamic 검증 + 대시보드 PNG & HTML 포털 연동 | Kratos `10.4.4` Implicit Dynamic 기준 **동적 피크 변형에너지·von Mises P99·최대 변위**에서 `Modal Transient Adjoint`가 `Outer ESL` 대비 정량 개선 입증(미달 시 원인·트레이드오프 투명 보고), `Conn=OK` 달성 |
| **`M5B-1`** | `direct_transient_adjoint.py`: 3D 유효 강성 1회 분해 + Revolve Binomial Checkpointing + `M5A` 대비 모드 절단 오차 교차검증 | 소·중규모 3D 격자 FD **`< 1e-5`**, `Revolve` vs 전체 저장 수반 상대오차 **`< 1e-12`**, 메모리 절감률 측정 보고 |
| **`M5C-1`** | `spacetime_pgd_solver.py`: 4D $(x,y,z,t)$ 분리 교대 ALS + `Time-Slab PGD` + `CHiDeNNTDSolver3D`/`MorphedGrid1D` 연계 | **[완료 · 실측]** 6×2×2 단일 슬랩 `M=1` `20.75%`→`M=10` **`1.290e-04`** (팁 변위 `8.705e-03`, `0.567 s`), 4-슬랩 급충격 **`1.153e-04`** (팁 변위 `1.475e-03`, 경계 점프 `0.0`, `0.645 s`), `12×4×4` `10,001` 스텝 **`3.68 MB vs 74.4 MB` (`20.2×` 압축, `1.230 s`)**, `test_spacetime_pgd.py` `5 passed` |

### 6.3 연산량 및 메모리 예산 추정 (`Phase 5A`, CPU 단일 노드 기준 추정치)

| 격자 규모 (`n_el` / `n_dof`) | 모드 수 `m` | 스텝 `N_t` | `Outer ESL` 1회 반복 | `Modal Adjoint` 1회 반복 (예상) | 1회 반복 추가 메모리 |
| :--- | ---: | ---: | :---: | :---: | :---: |
| `18×6×6` (`648` el / `2,592` DoF) | `24` | `401` | `~0.15 s` | `~0.25–0.45 s` (eigsh 1회 + `lu_ff` 1회 + PCG 24모드) | `< 10 MB` |
| `30×6×10` (`1,800` el / `7,161` DoF) | `30` | `401` | `~0.8–1.5 s` | `~1.8–3.5 s` | `< 35 MB` |

*(참고: 위 시간은 구현 전 설계 추정치이며, 실제 수치는 `M5A-4` 실행 후 실측치로 대체 기록한다.)*

---

## 7. 수치적 함정(Pitfalls) 및 리스크 방어 체크리스트

1. **중복·교차 고유치 (Mode Crossing / Veering)**:
   대칭 로봇 링크에서 $\lambda_k \approx \lambda_j$이면 $c_{kj} = -\boldsymbol{\phi}_j^T\bar{\boldsymbol{\phi}}_k / (\lambda_j - \lambda_k)$가 발산합니다.
   - **방어**: 상대 간격 `deg_eig_tol=1e-3` 이내 쌍을 `deg_mode_pairs`로 기록하고 Tikhonov 정규화(또는 부공간 대칭 목적함수 KS 집계)를 적용하며, `M5A-2`에서 정사각 대칭 빔 테스트로 FD 통과를 강제합니다.
2. **Pedersen (2000) 질량 보간 접합점 ($\rho = \rho_c$)**:
   $\rho_c(\rho/\rho_c)^6$의 1차 도함수는 $\rho = \rho_c$에서 불연속($6$ vs $1$)입니다.
   - **방어**: 기존 `evaluate_eigenfreq_constraint`와 동일 규칙을 유지하되, FD 검증 시 접합점 회피 또는 평활화 옵션($C^1$ 구간 다항식 보간 검토)을 문서화합니다.
3. **모드 절단에 따른 고주파 동적 관성 오차**:
   Mode-Acceleration은 정적 잔차를 완전히 보정하지만 고주파 국부 관성 효과($\mathbf{M}\ddot{\mathbf{u}}_{\text{high}}$)는 누락됩니다.
   - **방어**: `mode_accel_corr_ratio > warn_mode_accel_ratio (0.25)`이면 경고 출력 및 `n_modes` 자동 증설 권장, 최종 **Kratos `10.4.4` Implicit Dynamic**에서 직접 교차검증합니다.
4. **감쇠 모델 일관성 (Modal $\zeta$ vs Rayleigh $\alpha_M, \beta_K$)**:
   Phase 5A(`modal_adjoint`)와 Phase 5B(`direct_adjoint`)/Kratos 간 비교 시 감쇠 정의가 다르면 $J$ 값이 어긋납니다.
   - **방어**: `D05` 비교 시 `compute_rayleigh_damping(f1, f2, zeta)`로 맞춘 Rayleigh 감쇠와 동등 모달 $\zeta_k = \frac{\alpha_M}{2\omega_k} + \frac{\beta_K \omega_k}{2}$ 옵션을 함께 지원합니다.
5. **Windows CPU/CUDA 폴백 및 FP64 계약**:
   `time_backend="jax"`는 `jax_enable_x64=True`, `time_backend="warp"`는 `wp.float64`를 강제하고 CUDA 미감지 PC에서는 `cpu`로 자동 폴백하되 `@pytest.mark.cuda` 커널 경로는 생략하지 않고 유지합니다.

---

## 8. 검증된 참고 문헌

- **Stolpe, M. (2014).** *On the equivalent static loads approach for dynamic response structural optimization.* Structural and Multidisciplinary Optimization (SMO), 50(6).
- **Stolpe, M., Verbart, A., & Rojas Labanda, S. (2018).** *The equivalent static loads method for structural optimization does not in general generate optimal designs.* SMO, 58(1), 139–154.
- **Pedersen, N. L. (2000).** *Maximization of eigenvalues using topology optimization.* SMO, 20(1), 2–11.
- **Kang, B.-S., Park, G.-J., & Arora, J. S. (2006).** *A review of optimization of structures subjected to transient loads.* SMO, 31(2), 81–95.
- **Jensen, J. S., Nakshatrala, P. B., & Tortorelli, D. A. (2014).** *On the consistency of adjoint sensitivity analysis for structural optimization of linear dynamic problems.* SMO, 49(5), 831–837.
- **Zhao, J., & Wang, C. (2016).** *Dynamic response topology optimization in the time domain using functionally graded material / adjoint sensitivity.* SMO, 53(1), 101–114.
- **Griewank, A., & Walther, A. (2000).** *Algorithm 799: Revolve: an implementation of checkpointing for the reverse or adjoint mode of computational differentiation.* ACM Transactions on Mathematical Software, 26(1), 19–45.
- **Chinesta, F., Leygue, A., Bordeu, F., Aguado, J. V., Cueto, E., González, D., Alfaro, I., Ammar, A., & Huerta, A. (2013).** *PGD-based computational vademecum for efficient design, optimization and control.* Archives of Computational Methods in Engineering (ACME), 20(1), 31–59.
- **Li, H., Knapik, S., ..., Park, C., ..., & Liu, W. K. (2023).** *C-HiDeNN-TD for high-resolution topology optimization.* Computational Mechanics, 72(2), 363–382.
- **Guo, J., Park, C., Xie, X., Sang, Z., Wagner, G. J., & Liu, W. K. (2024).** *C-HiDeNN-TD: a scalable surrogate modeling approach for large-scale physical systems.* arXiv:2409.00329.
- **Guo, J., et al. (2025).** *Interpolating Neural Network-Tensor Decomposition (INN-TD).* ICML / PMLR v267.
