# GPU Matrix-Free 3D GMG 포팅 및 보강 구현 가이드 (`v3.30.0`)

본 문서는 `WHT-HTO`의 **`Track A+PC+RB` / `Track A+PC+RB+ITD`** 선형 솔버에 탑재된 **FP64 Matrix-Free 3D Geometric Multigrid (GMG) V-cycle 전처리기**와 **NVIDIA Warp CPU/CUDA 커널**을 추후 NVIDIA GPU(CUDA) 환경으로 옮겨 극한 성능($O(N)$ 확장성, `1M~30M+ DoF`)으로 보강하기 위한 실전 가이드입니다.

---

## 1. 현재 구현 완료 구조 (CPU-Only 환경에서도 즉시 동작·검증 완료)

| 모듈 | 역할 | 현재 상태 (`v3.28.0`) |
| :--- | :--- | :--- |
| [`src/wht_hto/backends/warp_gmg_kernels.py`](../src/wht_hto/backends/warp_gmg_kernels.py) | FP64 `@wp.kernel` (기존 4종 + Phase W1 무-`edofs`·무-`atomic_add` Node-Centric Gather 및 device-resident 5종 커널) + 호스트 래퍼 | Warp `"cpu"` 정합성 `1.88e-16~1.93e-16` 통과 / `"cuda:0"` 무수정 JIT 컴파일 가능 |
| [`src/wht_hto/solvers/gmg_preconditioner.py`](../src/wht_hto/solvers/gmg_preconditioner.py) | `GMGConfig(coarse_operator="galerkin"\|"arithmetic", cycle="v"\|"w", prefer_pardiso_coarse=True)`, `GMGLevel`, `GeometricMultigridPreconditioner3D` | 세미 코서닝, Level 1+ Galerkin $P^T K P$, V/W-Cycle, 최하위 `PyPARDISO (mtype=2)`(미설치 시 `splu`), device-resident 버퍼(`apply()`당 `1 H2D + 1 D2H`) |
| [`src/wht_hto/solvers/chidenn_td_solver.py`](../src/wht_hto/solvers/chidenn_td_solver.py) | `solve_hybrid_pgd_pcg(..., preconditioner="block_jacobi"|"gmg", gmg_config=None)` | 기본값 `"block_jacobi"` 유지(회귀 0건), `"gmg"` 선택 시 즉시 연결 |
| [`src/wht_hto/solvers/itd_sdf_blending.py`](../src/wht_hto/solvers/itd_sdf_blending.py) | `solve_itd_blended_pcg(..., preconditioner="block_jacobi"|"gmg", gmg_config=None)` | `+ITD` SDF 블렌딩(`Phi K Phi`) · `+RB` Deflated PCG 동시 호환, BC 누설 `0.0` |
| [`tests/test_gmg_preconditioner.py`](../tests/test_gmg_preconditioner.py) | 단위 테스트 4종 + GPU 전용 `@pytest.mark.cuda` 테스트 1종 | CPU 4/4 통과, CUDA 1건은 GPU 장비 이동 즉시 `uv run pytest -m cuda`로 검증 |

### CPU 실측 결과 (`16×8×8` = `4,131 DoF`, `1e-6` SIMP 고대비, `pcg_tol=1e-7`)

| 조건 | `Block-Jacobi` PCG | `GMG V-cycle` PCG | 반복수 절감 | CPU 시간 변화 | `BC 누설` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 표준 고정단 외팔보 (`solve_hybrid_pgd_pcg`) | `237회` (`0.073s`) | **`16회` (`0.047s`)** | **`-93.2%`** | **`1.55×` 단축** | `0.0` |
| `+ITD` 롤러 SDF 블렌딩 (`solve_itd_blended_pcg`) | `285회` (`0.083s`) | **`18회` (`0.049s`)** | **`-93.7%`** | **`1.69×` 단축** | `0.0` |

> 계층 구성: `16×8×8 (4,131 DoF) → 8×4×4 (675 DoF) → 4×2×2 (135 DoF) → 2×2×2 (81 DoF, splu 직접해)`.
> 고대비(`1e-6`) 조건에서도 **PCG 반복수가 격자 크기와 거의 무관하게 16~18회 수준**으로 수렴하며, V-cycle 대칭성 오차는 `< 1e-12`입니다.

### CPU 스케일링 및 실제 수렴 `0/1 TO` 밀도장 실측 (`pcg_tol=1e-7`, `Sparse LU` 정답 대비)

| 케이스 | DoF | `Sparse LU` | `Block-Jacobi` PCG | `GMG V-cycle` PCG | `GMG vs BJ` | `GMG vs LU` | `GMG` 변위 오차 (`vs LU`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 균일 `16×8×8` | `4,131` | `0.178s` | `102회` (`0.033s`) | `12회` (`0.036s`) | `0.91×` | **`4.95×`** | `2.7e-10` |
| 균일 `24×8×10` | `7,425` | `0.376s` | `132회` (`0.071s`) | `14회` (`0.060s`) | **`1.19×`** | **`6.30×`** | `4.9e-11` |
| 균일 `32×12×12` | `16,731` | `2.097s` | `185회` (`0.230s`) | **`14회` (`0.134s`)** | **`1.72×`** | **`15.66×`** | `9.0e-11` |
| 실제 `0/1 TO` `24×8×10` (std) | `7,425` | `0.459s` | `303회` (`0.132s`) | `41회` (`0.135s`) | `0.97×` | **`3.39×`** | `5.4e-10` |
| 실제 `0/1 TO` `24×8×10` (`+ITD`) | `7,425` | `0.386s` | `303회` (`0.132s`) | `41회` (`0.147s`) | `0.90×` | **`2.63×`** | `5.2e-10` |

> **정직한 한계 해석**:
> - V-cycle 1회 비용이 Block-Jacobi 1회보다 약 `6~7×` 비싸므로 소형 격자(`4k~7k DoF`)에서는 반복수가 크게 줄어도 총 시간이 비슷할 수 있습니다(`0.90~1.19×`). 격자가 커질수록(`16k → 50k → 1M+ DoF`) 반복수 고정($O(N)$) 이점이 압도적으로 커집니다.
> - 날카로운 `0/1` 수렴 위상(`24×8×10`)에서는 단순 산술평균 조대 격자 근사 때문에 반복수가 `14→41회`로 상승합니다(그래도 `BJ 303회` 대비 `-86.5%`). 향후 GPU 고도화 시 Galerkin $P^T K P$ 또는 Chebyshev 스무더로 추가 개선 가능합니다.

---

## 2. 왜 GPU에서 `Track A+PC+RB+ITD + GMG`가 정답인가?

- **`Track A (PCG)`의 Block-Jacobi 한계**: 격자 크기 $N$이 커지면 조건수 $\kappa \propto h^{-2} \propto N^{2/3}$이므로 반복수가 $N^{1/3}$으로 증가합니다(예: `16³` ~240회 → `64³` ~950회 → `128³` ~1,900회).
- **`GMG V-cycle`의 $O(N)$ 확장성**: 격자가 8배 커져도 PCG 반복수가 거의 상수(15~25회)로 유지됩니다.
- **순수 `-TD`와의 2-Regime 정직 비교 (`v3.29.0` 실측 반영)**:
  - **급경계 `0/1` 고대비 TO 및 GPU 처리량 (`1M~30M+ DoF`)**: `GMG-PCG`는 GPU 대역폭을 100% 포화시키는 3D 스텐실 커널만 수행하고 **정확도(`IoU 100% / ΔC 0.00%`) 손실 없이** 확장됩니다(중형 `24×8×10` 15it TO에서 `FEM 3.04s / A+PC+RB 3.97s [IoU 100%]` vs `TD-Bal 7.93s [IoU 72.5%]` · `TD-Bal+ITD 11.47s [IoU 90.1%]`).
  - **`≥42k DoF` 대형 정형 3D의 부드러운/공동 단일 탄성 해석(CPU)**: 반대로 `v3.29.0` 1D 모드 캐시·BLAS·Warm-Start가 적용된 `hidenn_td`가 `O(N^{1/3})` 상수 시간·초저메모리로 `GMG`를 앞섭니다(`64×24×24`, `121,875 DoF`: 균일 `TD-Bal 0.403s / 1.5 MB` vs `GMG-Gal-V 1.830s / 113.1 MB`, 공동 `0.555s / 8.0 MB` vs `1.699s / 113.1 MB`). *(상세 표: [`WARP_PYFANTOM_MEMORY_STRATEGY.md` §6](WARP_PYFANTOM_MEMORY_STRATEGY.md).)*
- **호환성**: 기존 `+PC` 잔차 게이트, `+RB` Deflated PCG, `+ITD` SDF 블렌딩(`0.0` 누설)과 직교하게 그대로 결합됩니다.

---

## 3. GPU 장비 이식 후 4단계 보강 구현 체크리스트

### Phase G1 — CUDA 즉시 활성화 및 기준 프로파일링
1. **CUDA 전용 테스트 즉시 실행 (`4`건, `v3.26.1` 패치 반영 완료)**:
   ```powershell
   uv run pytest -m cuda -v
   ```
   `test_gmg_preconditioner.py::test_warp_gmg_kernels_cuda_parity`, `test_modal_transient_adjoint.py::test_warp_cuda_modal_adjoint`, `test_config_and_backends.py::test_eval_simp_modulus_warp_cuda_parity`, `test_parametric_chidenn_td.py::test_parametric_chidenn_td_cuda_parity` 통과 확인. *(참고: `v3.26.1`에서 `api.py`의 CUDA 활성 시 `GMGConfig(device=active_device, use_warp_kernels=True)` 자동 주입, `ensure_warp_initialized` 다중 GPU 인덱스 검증, `_simp_modulus_kernel` 음수 `NaN` 클램프, `tape.reset()`이 이미 선제 패치됨.)*
2. **GMGConfig CUDA 실행**:
   ```python
   from wht_hto import GMGConfig, solve_itd_blended_pcg

   cfg = GMGConfig(device="cuda", use_warp_kernels=True, n_pre_smooth=2, n_post_smooth=2)
   sol = solve_itd_blended_pcg(td, E_3d, f_glob, blending, preconditioner="gmg", gmg_config=cfg)
   ```
3. **병목 계측**: `wp.ScopedTimer("step", synchronize=True)`로 **Host↔Device 복사 시간** vs **실제 커널 시간**을 분리 기록합니다. (현재 래퍼는 교육·안전성 우선 구조라 매 스텝 `wp.array(...).numpy()` 왕복이 포함됨 → Phase G2에서 제거!)

### Phase G2 — Atomic-Free Node-Centric Gather 커널 & Device-Resident 버퍼 *(완료 — `v3.28.0 / Phase W1`)*
> **구현 완료**: `src/wht_hto/backends/warp_gmg_kernels.py`에 `_gmg_h8_matvec_gather_kernel`(무-`edofs`, 무-`atomic_add`, 정합 `1.88e-16~1.93e-16`) 및 `_gmg_csr_matvec_kernel`/`_gmg_scale_mask_kernel`/`_gmg_residual_mask_kernel`/`_gmg_axpy_mask_kernel`/`_gmg_prolong_add_3d_kernel`을 추가했고, `src/wht_hto/solvers/gmg_preconditioner.py`에 Level 1+ Galerkin $P^T K P$, `V/W-Cycle`, 최하위 `PyPARDISO (mtype=2)`, 및 persistent device-resident 버퍼(`apply()`당 `1 H2D + 1 D2H`)를 완료했습니다. GPU 장비 이식 시에는 최외곽 PCG까지 GPU 상주로 확장하면 Host 동기화를 수렴 스칼라 1개로 줄일 수 있습니다.

**원 설계 메모**: `warp_gmg_kernels.py::_gmg_h8_matvec_elem_kernel`의 `wp.atomic_add` 경합 및 매 V-cycle 레벨 호출 시 CPU↔GPU 메모리 왕복.

1. **Node-Centric Gather 커널 신설** (`src/wht_hto/backends/warp_gmg_kernels.py`):
   - 스레드 1개 = 절점 `n = (ix, iy, iz)` 1개.
   - 인접한 최대 8개 H8 요소를 순회하며 자신의 `3`개 성분만 레지스터에 누적 → **`wp.atomic_add` 0회, 메모리 쓰기 충돌 0건**.
   - `+ITD` 모드에서는 `phi` 곱셈을 커널 입출력에 융합(Fused `Phi K Phi`).
2. **Device-Resident 레벨 버퍼 캐시** (`src/wht_hto/solvers/gmg_preconditioner.py`):
   - `__init__` 시 각 레벨의 `wp_E`, `wp_b_inv`, `wp_phi`, `wp_active`, 작업 버퍼 `wp_u/wp_r/wp_res`를 `device="cuda:0"`에 1회만 할당합니다.
   - `apply()` 내부에서 `.numpy()` 호출을 제거하고, **최외곽 PCG 전체가 GPU 안에서만 실행**되게 전환합니다(Host 동기화는 수렴 판정 스칼라 1개만).
3. **최하위 레벨 직접해(Coarse Solver)**:
   - `n_dof_L <= 1200`이면 현재 `splu` 유지 가능, **단 GPU-CPU 왕복이 병목이 되면** `nvidia-cudss`(또는 Warp dense Cholesky / 20회 Chebyshev)로 최하위 레벨도 GPU에 상주시킵니다.

### Phase G3 — Mixed-Precision (FP32 V-cycle + FP64 Outer PCG)
- **외곽 PCG 루프(`u, r, p, Ap, rz, pAp`)**: **엄밀 FP64 유지** (최종 해 정밀도 `1e-7~1e-10` 보장, `AGENTS.md §4` 준수).
- **내부 GMG V-cycle 전처리기(`M^{-1} r`)**: **FP32(`wp.float32`)로 전환** → GPU 메모리 대역폭 **2배** 향상, L2 캐시 적중률 급상승.
- 단, SIMP 대비가 `1e-8` 이상 극단적일 때는 Flexible PCG(FCG) 또는 20회 주기 exact FP64 residual refresh로 수렴 안정성을 확인합니다.
- **검증 게이트**: FP64 PCG + FP32 V-cycle의 `u` 상대 오차 `< 1e-6`, `compliance` 오차 `< 1e-6`.

### Phase G4 — CUDA Graph 캡처 · Chebyshev 스무더 · GPU-Resident `+RB`
1. **CUDA Graph 캡처** (`wp.capture_begin` / `wp.capture_end` / `wp.capture_launch`):
   - V-cycle은 고정된 소형 커널을 수십 번 호출하므로, `10만 DoF` 이하에서 커널 런치 오버헤드가 지배적입니다.
   - Graph 캡처 시 V-cycle 1회 런치 비용을 수 μs 수준으로 줄일 수 있습니다.
2. **Chebyshev(또는 Colored Gauss-Seidel) 스무더**:
   - 현재 Damped Block-Jacobi도 `-93%` 절감을 달성하지만, 대칭 Chebyshev 다항식 스무더(`degree=2~3`)로 교체하면 `n_dof`가 수백만일 때 추가 `1.3~1.8×` 가속이 가능합니다.
   - `omega_eff` 추정에 이미 `8`회 power iteration이 구현되어 있으므로, `[0.06 * lambda_max, 1.05 * lambda_max]` 스펙트럼 구간을 그대로 재사용할 수 있습니다.
3. **GPU-Resident `+RB` Deflation**:
   - `OnTheFlyRBSpace`의 기저 행렬 `V_defl`, `W_defl`을 GPU 버퍼에 유지하고 `v_defl @ r` / `v_defl.T @ dq`를 cuBLAS(`wp`/CuPy/PyTorch DLPack 무복사 공유)로 처리하면 **`+PC+RB+ITD+GMG`** 통합 파이프라인이 완성됩니다.
4. **대규모 격자 자동 전환 (`api.py`)**:
   - GPU 활성 + `n_dof >= 50_000`일 때 `preconditioner="gmg"`를 자동 선택하도록 `solver_mode="auto"` 정책을 확장합니다(CPU 기준선은 실측 후 결정).

---

## 4. GPU 이식 완료 판정 기준 (Pass/Fail Gates)

| 검증 항목 | 명령 / 방법 | 통과 기준 |
| :--- | :--- | :--- |
| Warp CUDA 커널 정합성 | `uv run pytest -m cuda -v` | 전 4개 커널 + V-cycle vs NumPy `< 1e-12` |
| 기존 CPU/Kratos 회귀 | `uv run pytest -m "not cuda"` | 전체 통과 (`0` failed) |
| V-cycle SPD 대칭성 | 표준 · `+ITD` · `1e-6` 대비 | 대칭 오차 `< 1e-12`, `x^T M^{-1} x > 0` |
| 격자 독립성 (Mesh-Independence) | `16³ → 32³ → 64³` (`pcg_tol=1e-7`) | PCG 반복수 증가율 `< 1.5×` (Block-Jacobi는 `~4×`) |
| `+ITD` 경계 무결성 | 롤러 · 곡면 · SPCD (`g != 0`) | `BC 누설 == 0.0` (엄밀 FP64) |
| Kratos `10.4.4` 독립 검증 | 최종 형상 교차검증 | `IoU == 100.0%`, `|ΔC| < 1e-4%` |
| 정적 분석 & 인코딩 | `ruff check src tests examples app` | `0 errors`, `BOM_FILES: 0` |

---

## 5. 주의사항, 루프 역할 구분 및 GMG 비적용 조건

### 5.1 바깥 루프(`n_iter`) vs 안쪽 루프(`pcg_iters`) 구분
- **바깥 루프 (위상최적화 설계 반복 `n_iter`, 예: 24회)**: 밀도장 $\rho$를 갱신해 형상을 최적화하는 루프 → **`Track B` (Warm-Start)**가 이 횟수를 단축(`24→8회`).
- **안쪽 루프 (정적 해석 $K\mathbf{u}=\mathbf{f}$ 선형 풀이 `pcg_iters`)**: 매 TO 스텝마다 변위 $\mathbf{u}$를 잔차 `<= 1e-7`까지 수정하는 루프 → **`+RB` (Deflated RB)**와 **`GMG` (Multigrid)**가 이 횟수를 단축(`IoU 100%` 유지).
- **GMG V-사이클 역할**: 미세 격자에서 **고주파 잔주름 오차**를 2회 다림질(Pre-Smoothing)로 펴고, 절반씩 축소한 최하위 거친 격자(`R`)에서 **전체 큰 굽힘 오차(저주파)**를 직접해로 단번에 계산한 뒤, 미세 격자로 확대 보간(`P`)하고 2회 마무리 다림질(Post-Smoothing)로 정리합니다.

### 5.2 GMG를 사용하면 안 되거나 불리한 6가지 경우 & 대안 선택표

| # | 비적용 / 불리 조건 | 이유 | 권장 대안 |
| :---: | :--- | :--- | :--- |
| **1** | **비정형 CAD 메쉬** (`Tet4` / `Tet10`, 상용 CAE의 대다수) | 기하학적으로 깔끔한 2배 조대 계층 격자를 자동 생성하기 어려움 | **AMG** (대수 다중격자) / **Sparse Direct LU** (`PARDISO`, `MUMPS`) |
| **2** | **고주파 동적(FRF) · 접촉 · u-p 혼합요소** (비-SPD / 부정치 / 안장점) | $K-\omega^2 M$ 음의 고윳값·비대칭 계에서는 일반 GMG 조대 보정이 오차를 증폭시켜 발산 | **Direct LU** 또는 전용 블록/Uzawa 스무더 |
| **3** | **극단적 종횡비(얇은 판재/쉘) · 강한 이방성 재료** | 등방성 코서닝 시 수렴률 붕괴 | 방향성 세미 코서닝 / 라인·평면 스무더 |
| **4** | **1복셀 초고대비 미로형 `0/1` 위상** (`1e-9` 복잡한 박벽) | 산술평균 조대 격자가 단절 부재를 연결된 것으로 오인(가짜 브리지)해 반복수 상승(`14→41회`) | **Galerkin $P^T K P$** 또는 **AMG** |
| **5** | **소형 격자 (`< 1만 DoF`) & 다중 하중(`Multi-RHS`, 수십 개 동시 해석)** | V-cycle 셋업/1회 비용이 더 크거나, 하중마다 PCG를 반복 실행해야 해 분해 1회만 하는 직접해보다 불리 | **Direct LU** 또는 **`Block-Jacobi` + `+RB`** |
| **6** | **Free-Free(관성완화) · 국소 점 구속 누락 가능 경계** | 조대 격자 샘플링(`::2`) 시 구속이 빠져 RBM 특이행렬 발생 위험 | `v3.25.0` 대각 평형화 + 특이치 스무딩 폴백(자동 적용) / **Direct LU** |

### 5.3 구현 주의사항
- **FP64 → FP32 일괄 하향 금지**: 외곽 PCG 잔차와 `eigh` Deflation 계산까지 FP32로 내리면 고대비(`1e-6~1e-9`) SIMP에서 수렴이 멈추거나 가짜 수렴이 발생합니다.
- **불균형 `n_pre_smooth != n_post_smooth` 금지**: 대칭이 깨지면 일반 PCG가 발산합니다(`GMGConfig.__post_init__`가 자동 차단).
- **비균일 격자/C-HiDeNN 주의**: Level 0이 `use_chidenn=True`일 때도 현재 계층은 Level 1+에서 H8 근사 코서닝으로 정상 동작하지만, `s_patch`가 큰 경우 `n_pre_smooth=3`으로 늘리면 수렴률이 안정됩니다.
- **옵션 정책 (`v3.30.0` 이원 크로스오버)**: 기본값은 `preconditioner="auto"` (`DesignProblem.solve` · Studio UI, `Smart Auto-Router` 연동 — CPU `PyPARDISO` ON 시 `<50k DoF` 직접해 / `≥50k DoF` `GMG`, `SuperLU`·CUDA 시 `<6k DoF` 직접해 / `6k~15.9k` `block_jacobi` / `≥16k` CPU · `≥10k` CUDA 짝수 격자 `"gmg"` 자동 전환, 멀티로드 공유 캐싱). 직접해 백엔드는 `direct_solver.py`가 `PyPARDISO (mtype=2/-2/11)` 설치 시 자동 사용하고 미설치 시 `SciPy splu`로 폴백합니다.

### 5.4 `PyPARDISO (mtype=2/-2/11)` vs `SuperLU` vs `GMG` 실측 (Windows 11, MKL `2026.3.0`, `mkl_rt` 1회 캐싱 후 warm)

| 격자 (DoF) | `SciPy SuperLU` | `PyPARDISO (mtype=2)` | `PyPARDISO (mtype=11)` | `GMG V-cycle` (`pgd_modes=0`, `tol=1e-7`) |
| :--- | :---: | :---: | :---: | :---: |
| `16×8×8` (`4,131`) | `0.121s` | **`0.025s` (`4.9×`)** | `0.037s` (`3.2×`) | `0.036s` (`12it`, `3.4×` vs LU) |
| `24×8×10` (`7,425`) | `0.273s` | **`0.047s` (`5.8×`)** | `0.061s` (`4.5×`) | `0.062s` (`14it`, `4.4×` vs LU) |
| `32×12×12` (`16,731`) | `2.039s` | **`0.117s` (`17.5×`)** | `0.165s` (`12.4×`) | `0.145s` (`14it`, `14.1×` vs LU) |

> 정밀도: `PyPARDISO` vs `SuperLU` 변위 상대 오차 `4.7e-14 ~ 3.0e-13`, `GMG` vs `SuperLU` `4.9e-11 ~ 2.7e-10`. `mkl_rt` DLL 1회 캐싱으로 `PyPardisoSolver.__init__` 시간이 `126.5 ms → 0.05 ms`로 단축되었습니다. 선택 의존성 설치: `uv sync --extra pardiso`.
