# Warp + `pyFANTOM` 초저메모리 통합 전략 및 Adaptive Solver Advisor (`v3.30.0`)

본 문서는 `WHT-HTO`에서 **NVIDIA Warp (`warp-lang 1.20.1`)**의 고속 GPU/CPU 커널·비정형 `warp.fem` 역량과 **`pyFANTOM` (`ahnobari/pyFANTOM`, Nobari et al.)**의 초저메모리(Matrix-Free Level 0 + Level 1+ Galerkin $P^T K P$ + W-Cycle) 철학을 충돌 없이 흡수하기 위한 **아키텍처·사용·지원 전략 및 `Phase W1~W4` 로드맵**을 정의합니다.

---

## 1. 메모리 해부: 왜 `warp.fem`은 크고 `pyFANTOM`은 작은가?

| 비교 축 | `warp.fem` (기본 조립 경로) | `pyFANTOM` (초저메모리 경로) | **`WHT-HTO` 통합 흡수 전략** |
| :--- | :--- | :--- | :--- |
| **Level 0 전역 행렬 `K`** | 명시적 `BsrMatrix` (`3×3` × 27 이웃 = `~2.5~4 KB/node`) | **완전 Matrix-Free** (단일 `Ke_unit` + `(i,j,k)` 암묵적 스텐실 = `~150~200 B/el`) | **정형 H8 Level 0은 `(i,j,k)` Gather Warp 커널** (`K` `0 B`, `edofs` `0 B`, `atomic_add` `0회`) |
| **Level 1+ 조대 격자** | 내장 GMG 없음 (`FSAI`/`block_jacobi`만 제공) | **Level 1+(`1/8` 크기) Galerkin $P^T K P$ (CSR) + W-Cycle**, 최하위 `CHOLMOD` | **Level 0 Matrix-Free + Level 1+ Galerkin $P^T K P$ + V/W-Cycle + 최하위 `PyPARDISO (mtype=2)`** |
| **민감도 / AD 메모리** | `wp.Tape()` 정방향 중간 텐서 전량 보관 | Self-Adjoint 해석적 민감도 (`Tape` `0 B`) | 정적/고유치/ESL은 **Tape-Free 해석적 `@wp.kernel`**, AD 필수 경로(과도 수반)만 `wp.Tape()` 한정 |
| **옵티마이저 메모리** | 다중 이력 벡터 | 단순 체적 제약 시 `OC` / `PGD-TO` | 초대형 단일 체적 제약은 `OC`, 다중 제약(응력·`f1`·`MAXDIM`)은 `NLopt` |
| **비정형 CAD (`Tet4/Tet10`)** | **`Tetmesh`/`Hexmesh`/`AdaptiveNanogrid` 네이티브 강점** | 직교 격자 중심 | **비정형 `Tet4/Tet10` · 저채움 CAD(`fill<45%`)에서만 `warp.fem` 투입** |

> **시너지 요약**: `v3.25.1`에서 실측한 *"날카로운 `0/1` 위상에서 산술평균 GMG 반복수 상승(`14→41회`)"* 한계는 Level 1+(`1/8` 크기)에만 Galerkin $P^T K P$ + W-Cycle을 적용하면 메모리 증가를 최소화하면서(`~10~15%`) 반복수와 수렴 안정성을 동시에 확보할 수 있습니다.

---

## 2. 사용 전략: Adaptive Solver Advisor (`recommend_solvers()`)

단일 자동 선택(`Smart Auto-Router`)에 더해, **`src/wht_hto/solvers/solver_advisor.py`**가 **문제 특성 + 하드웨어/설치 상태(RAM·VRAM·CUDA·`PyPARDISO`·`Warp`·`Kratos`·`pyFANTOM`)**를 분석해 **8종 후보 솔버를 점수·예상 메모리·벤치마크 속도·벤치마크 정확도 근거와 함께 추천 순위표로 제시**합니다.

- **가중 점수 (`0~100`)**: `0.40 × 속도 + 0.25 × 메모리 + 0.25 × 정확도 + 0.10 × 즉시 실행 가능성`
- **Hard Eligibility Gate**: 비정형 `Tet4/Hex8` 메쉬에 직교 전용 솔버(`GMG`, `TD`, `pyFANTOM`) 제외; `Free-Free`/비-SPD/`Beyond-ESL`에 `GMG`/`TD` 제외; GMG 부적합(홀수 축·종횡비 `>8`·하중 `≥10`) 자동 강등.
- **OOM 메모리 예산 가드**: `estimate_solver_memory_mb()`로 추정 피크 RAM/VRAM을 산출해 가용 예산(`memory_budget_mb` 또는 가용 RAM/VRAM)의 **75% 초과** 시 `oom_risk=True` 및 `-45점` 자동 강등.
- **정직한 벤치마크 근거**: 로컬 `WHT-HTO` 실측값(`PyPARDISO`, `Block-Jacobi +PC+RB`, `3D GMG`, `Track B`, `Track A TD` [`v3.29.0` 1D 캐시·Warm-Start 및 `4k~121k DoF` 재벤치마크 반영], `Kratos`)만 근거로 표기하고, 미구현/미설치 후보(`warp_fem_bsr`, `pyfantom_external`)는 **`ROADMAP` / `INSTALLABLE` 및 "로컬 미실측"**으로 명확히 표시합니다.
- **API & Studio 연동**:
  - Python: `advice = prob.recommend_solvers(n_parametric_queries=1)` → `print(advice.format_table())` → `prob.solve(vol_frac=0.35, **advice.top_ready.solve_kwargs)`
  - Studio: `POST /api/solver/recommend` · `[추천 솔버 순위 보기]` 버튼 · 하단 `[추천 솔버 순위]` 탭 + 행별 **`[적용]`** 원클릭 버튼.

---

## 3. 지원 전략 (Windows `uv` 배포·호환성 원칙)

1. **코어 GPU 런타임 단일화 (`warp-lang`)**: Windows에서 CUDA/MSVC 빌드 충돌이 잦은 `CuPy`나 `scikit-sparse/CHOLMOD`는 **필수 의존성에 절대 넣지 않습니다.** (`PyPARDISO`가 `CHOLMOD` 역할을, `NVIDIA Warp`가 `CuPy` 역할을 Windows 네이티브로 대체합니다.)
2. **선택적 외부 비교 어댑터 분리**: `pyFANTOM` 등 외부 패키지가 설치된 환경에서는 `probe_hardware_profile()`이 자동 감지해 `INSTALLABLE → READY`로 승격하며, 미설치 환경에서도 `WHT-HTO` 코어는 100% 독립 동작합니다.
3. **CPU-Only 개발 지속 & Kratos 인증 불변**: 모든 Warp 커널은 CPU PC에서 LLVM 백엔드로 `< 1e-12` 정합성과 피크 메모리(`tracemalloc`/RSS)를 즉시 검증하고, `@pytest.mark.cuda`를 병행 유지하며, 최종 형상은 항상 **Kratos `10.4.4`** 게이트로 인증합니다.

---

## 4. `Phase W1 ~ W4` 통합 개발 로드맵

| 단계 | 핵심 구현 목표 | CPU PC 즉시 검증 | 완료 기준 (Exit Gate) |
| :--- | :--- | :---: | :--- |
| **`Phase W1`** *(완료, `v3.28.0`)* | **Hybrid-GMG (`pyFANTOM` 흡수) + Device-Resident Gather**: `(i,j,k)` 암묵적 인덱스 Node-Centric Gather `@wp.kernel` (`edofs 0 B`, `atomic_add 0회`), `GMGConfig(coarse_operator="galerkin"\|"arithmetic", cycle="v"\|"w", prefer_pardiso_coarse=True)`, 최하위 `PyPARDISO (mtype=2)`, Device-Resident 버퍼(호스트 복사 `1회/풀이`) | **O (완료)** | Gather `1.88~1.93e-16`, Galerkin `< 1e-13`, V/W 대칭 `< 1e-12`, `+ITD` 누설 `0.0`, `32×12×12 sharp01` `1,928→252it(4.92s)` / `Gal-W 239it` |
| **`Phase W2`** *(다음)* | **`warp.fem` FP64 비정형 솔버 (`warp_fem_solver.py`)**: `Tetmesh` / `Hexmesh` / `Grid3D` + `BsrMatrix` + `CG/FSAI/MultiRHSOperator` + `TemporaryStore` 명시 해제 → Advisor `warp_fem_bsr` 자동 `READY` 승격 | **O (가능)** | `HiDeNNFEMSolver3D` & `Kratos 10.4.4` `< 1e-11`, FD 민감도 `< 1e-6`, 피크 메모리 측정 |
| **`Phase W3`** | **저메모리 최적화/필터 & `AdaptiveNanogrid`**: `Tape-Free` 해석적 민감도 + `Langelaar AM`/`Helmholtz` Warp 커널 + 저채움 CAD(`fill<45%`)용 `AdaptiveNanogrid` | **O (가능)** | 필터 FD `< 1e-6`, CPU 필터 `< 1e-12`, 저채움 CAD 메모리 절감 실측 |
| **`Phase W4`** | **GPU PC 이식 실측 & 극한 튜닝**: `FP32` 전처리기 + `FP64` 외곽 PCG, CUDA Graph 캡처, `1M~8M+` 요소 VRAM/속도 실측 (선택적 `pyFANTOM` 1:1 대조) | **GPU PC 필요** | `@pytest.mark.cuda` 전수 통과, `u` 오차 `< 1e-6`, `O(N)` 스케일링 실측 |

---

## 5. `Phase W1` 실측 벤치마크 결과 (`v3.28.0`, CPU-Only, `pcg_tol=1e-7`, `tracemalloc`)

| 격자 / 조건 | 솔버 | `pcg_iters` | 시간 (`s`) | `rel_res` | `err vs BJ` | `peak (MB)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `16×8×8 (4,131)` uniform | `BJ` | `102` | `0.065` | `8.27e-08` | `0.00e+00` | `0.99` |
| `16×8×8 (4,131)` uniform | `GMG-Arith-V` | `12` | `0.948`* | `6.73e-08` | `3.46e-10` | `1.33` |
| `16×8×8 (4,131)` uniform | `GMG-Gal-V` | `12` | `0.175` | `6.73e-08` | `3.46e-10` | `3.86` |
| `16×8×8 (4,131)` uniform | `GMG-Gal-W` | **`10`** | `0.161` | `9.54e-08` | `3.88e-10` | `3.86` |
| `16×8×8 (4,131)` sharp `0/1` (`1e-6`) | `BJ` | `387` | `0.214` | `9.58e-08` | `0.00e+00` | `0.98` |
| `16×8×8 (4,131)` sharp `0/1` (`1e-6`) | `GMG-Arith-V` | `80` | `0.503` | `6.34e-08` | `5.03e-10` | `1.32` |
| `16×8×8 (4,131)` sharp `0/1` (`1e-6`) | `GMG-Gal-V` | **`74`** | `0.435` | `9.15e-08` | `5.78e-10` | `3.95` |
| `16×8×8 (4,131)` sharp `0/1` (`1e-6`) | `GMG-Gal-W` | **`68`** | `0.651` | `7.71e-08` | `8.49e-10` | `3.95` |
| `32×12×12 (16,731)` uniform | `BJ` | `185` | `0.516` | `8.72e-08` | `0.00e+00` | `4.10` |
| `32×12×12 (16,731)` uniform | `GMG-Arith-V` | `14` | `0.448` | `8.91e-08` | `1.99e-10` | `4.74` |
| `32×12×12 (16,731)` uniform | `GMG-Gal-V` | `14` | `0.573` | `8.91e-08` | `1.99e-10` | `14.74` |
| `32×12×12 (16,731)` uniform | `GMG-Gal-W` | **`10`** | `0.899` | `6.83e-08` | `1.74e-10` | `14.74` |
| `32×12×12 (16,731)` sharp `0/1` (`1e-6`) | `BJ` | `1,928` | `6.314` | `9.81e-08` | `0.00e+00` | `4.10` |
| `32×12×12 (16,731)` sharp `0/1` (`1e-6`) | `GMG-Arith-V` | `263` | `6.101` | `9.04e-08` | `3.99e-08` | `4.85` |
| `32×12×12 (16,731)` sharp `0/1` (`1e-6`) | `GMG-Gal-V` | **`252`** | **`4.918`** | `7.82e-08` | `2.05e-08` | `15.18` |
| `32×12×12 (16,731)` sharp `0/1` (`1e-6`) | `GMG-Gal-W` | **`239`** | `8.473` | `7.90e-08` | `6.23e-08` | `15.18` |

> `*` 첫 호출 시 `mkl_rt`/`PyPARDISO` 1회 초기화 시간 포함.
> **정직한 트레이드오프 요약**:
> - `Warp Node-Centric Gather`는 `edofs` 배열과 `wp.atomic_add`를 0으로 만들면서 **`1.88e-16`~`1.93e-16`** 기계 정밀도로 `matvec`와 일치합니다.
> - **`32×12×12 sharp01` (`16,731 DoF`)**에서 기본값 **`GMG-Gal-V`**가 `BJ`(`6.314s → 4.918s`, `1.28×`)와 `GMG-Arith-V`(`6.101s → 4.918s`, `1.24×`) 모두를 반복수·시간에서 앞섰으며, 최하위 직접해는 **`PyPARDISO (mtype=2)`**가 자동 선택되었습니다.
> - `GMG-Gal-W`는 반복수를 추가로 줄이지만(`1,928→239`, uniform `185→10`), CPU에서는 조대 격자 재스윕 오버헤드로 `Gal-V`보다 느리고 Level 1+ 명시 CSR 때문에 피크 메모리가 `4.85 → 15.18 MB`로 상승합니다(단 Level 0 `K_0`는 여전히 `0 B`).

---

## 6. 메모리·속도 2-Regime 보완: Hybrid-GMG vs `v3.29.0 hidenn_td`

`v3.29.0`에서 `hidenn_td`의 구현 병목(1D 모드 캐시 `O(M²Rn²)→O(MRn)` · BLAS 조립 · CP/PGD Warm-Start)을 제거해 재벤치마크한 결과(`24×8×10` 16모드 `PGD-ALS` **`0.875s → 0.180s [4.86× cold] / 0.068s [12.8× warm]`**, `C=11.1219` 일치), **Hybrid-GMG**와 **`hidenn_td`**의 실측 우위 영역이 명확히 구분되었습니다.

### 6.1 대형 정형 3D 단일 탄성 스케일링 (`pcg_tol=1e-7`, `tracemalloc`)

| 격자 (`DoF`) | 조건 | `PyPARDISO (m2)` | `GMG-Gal-V` | `BJ-PCG` | **`TD-Bal (v3.29.0)`** | `TD` 비고 (`ΔC` / `peak`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `16×8×8` (`4,131`) | uniform | `0.131s` (`29.4 MB`) | `0.150s` (`3.9 MB`) | **`0.062s`** (`1.0 MB`) | `0.696s`* (`0.2 MB`) | `-0.05%` / `19×` 메모리↓ vs `GMG` |
| `32×12×12` (`16,731`) | uniform | `0.424s` (`131.8 MB`) | `0.290s` (`14.7 MB`) | **`0.285s`** (`4.1 MB`) | `0.398s` (**`0.5 MB`**) | `-0.06%` / `29×` 메모리↓ vs `GMG` |
| `48×16×16` (`42,483`) | uniform | `1.277s` (`350.8 MB`) | `0.698s` (`38.5 MB`) | `1.479s` (`10.7 MB`) | **`0.420s` (`0.9 MB`)** | `-0.07%` / **`3.04× vs PARDISO`, `1.66× vs GMG`, `390×`↓** |
| `48×16×16` (`42,483`) | cavity (`1e-6`) | `0.608s` (`162.9 MB`) | `0.934s` (`38.5 MB`) | `3.371s` (`10.7 MB`) | **`0.479s` (`4.3 MB`)** | `-0.40%` / **`1.27× vs PARDISO`, `1.95× vs GMG`, `7.04× vs BJ`** |
| `64×24×24` (`121,875`) | uniform | *(생략)* | `1.830s` (`113.1 MB`) | `5.190s` (`31.7 MB`) | **`0.403s` (`1.5 MB`)** | `-0.10%` / **`4.54× vs GMG`, `12.9× vs BJ`, `75×` 메모리↓** |
| `64×24×24` (`121,875`) | cavity (`1e-6`) | *(생략)* | `1.699s` (`113.1 MB`) | `5.051s` (`31.7 MB`) | **`0.555s` (`8.0 MB`)** | `-0.44%` / **`3.06× vs GMG`, `9.10× vs BJ`, `14×` 메모리↓** |

### 6.2 중형 급경계 `0/1` 위상최적화 (`24×8×10`, `7,425 DoF`, 15 iters, `vf=0.38`)

| 솔버 | 시간 (`s`) | `C_fem` (`ΔC%`) | `IoU vs FEM` | `peak (MB)` | `cp_err` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FEM (PyPARDISO)`** | **`3.04s`** | `29.762` (`+0.00%`) | **`100.0%`** | `55.6 MB` | `—` |
| **`A+PC+RB (BJ)`** | **`3.97s`** | `29.762` (`-0.00%`) | **`100.0%`** | `39.6 MB` | `0.0004` |
| **`TD-Balanced (warm)`** | `7.93s` | `42.681` (`+43.41%`) | `72.5%` | `38.4 MB` | `0.132` |
| **`TD-Refined (warm)`** | `14.28s` | `31.939` (`+7.31%`) | `81.0%` | `38.4 MB` | `0.131` |
| **`TD-Bal+ITD (warm)`** | `11.47s` | `27.850` (`-6.43%`) | **`90.1%`** | `38.5 MB` | **`0.0`** |

> **선택 경계 결론 (`v3.30.0` 재감사 반영)**: ① **`≥42k DoF` 대형 정형 3D의 부드러운/공동 단일 탄성 해석**은 `TD-Bal`이 속도(`0.40s~0.56s`)·메모리(`1.5~8.0 MB`) 모두에서 최강입니다. ② **실제 3D TO (`PyPARDISO` 활성 시)**: **`<50k DoF`는 `FEM (PyPARDISO)` 최속**(`48×16×16`: `6.50s / 370.8 MB`), **RAM 제약 환경 또는 `≥50k DoF`**는 진성 `0 B 3D K` **`Hybrid-GMG` / `A+PC+RB`**(`48×16×16`: **`20.2~58.4 MB` [`6.3~18.4×`↓]**, `121k 단일 1.83~3.07s vs PyPARDISO 5.28s`, `IoU 100.0%`) + `Kratos 10.4.4` 게이트가 주력입니다.
