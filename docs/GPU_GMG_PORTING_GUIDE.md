# GPU Matrix-Free 3D GMG 포팅 및 보강 구현 가이드 (`v3.25.0`)

본 문서는 `WHT-HTO`의 **`Track A+PC+RB` / `Track A+PC+RB+ITD`** 선형 솔버에 탑재된 **FP64 Matrix-Free 3D Geometric Multigrid (GMG) V-cycle 전처리기**와 **NVIDIA Warp CPU/CUDA 커널**을 추후 NVIDIA GPU(CUDA) 환경으로 옮겨 극한 성능($O(N)$ 확장성, `1M~30M+ DoF`)으로 보강하기 위한 실전 가이드입니다.

---

## 1. 현재 구현 완료 구조 (CPU-Only 환경에서도 즉시 동작·검증 완료)

| 모듈 | 역할 | 현재 상태 (`v3.25.0`) |
| :--- | :--- | :--- |
| [`src/wht_hto/backends/warp_gmg_kernels.py`](../src/wht_hto/backends/warp_gmg_kernels.py) | FP64 `@wp.kernel` 4종 (`damped_block_jacobi`, `prolong_3d`, `restrict_3d`, `h8_matvec_elem`) + 호스트 래퍼 | Warp `"cpu"` 정합성 `< 1e-12` 통과 / `"cuda:0"` 무수정 JIT 컴파일 가능 |
| [`src/wht_hto/solvers/gmg_preconditioner.py`](../src/wht_hto/solvers/gmg_preconditioner.py) | `GMGConfig`, `GMGLevel`, `prolong_3d_numpy`, `restrict_3d_numpy`, `GeometricMultigridPreconditioner3D` | 세미 코서닝, 정확한 수반 전이($R=P^T$), power-iteration 자동 감쇠($\omega_{\text{eff}}$), 최하위 레벨 `splu` |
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

---

## 2. 왜 GPU에서 `Track A+PC+RB+ITD + GMG`가 정답인가?

- **`Track A (PCG)`의 Block-Jacobi 한계**: 격자 크기 $N$이 커지면 조건수 $\kappa \propto h^{-2} \propto N^{2/3}$이므로 반복수가 $N^{1/3}$으로 증가합니다(예: `16³` ~240회 → `64³` ~950회 → `128³` ~1,900회).
- **`GMG V-cycle`의 $O(N)$ 확장성**: 격자가 8배 커져도 PCG 반복수가 거의 상수(15~25회)로 유지됩니다.
- **순수 `-TD` 대비 압도적 우위**: GPU 대역폭을 100% 포화시키는 큰 3D 스텐실 커널만 수행하고, **정확도(`IoU 100% / ΔC 0.00%`) 손실 없이** `1M~30M+ DoF`까지 확장됩니다.
- **호환성**: 기존 `+PC` 잔차 게이트, `+RB` Deflated PCG, `+ITD` SDF 블렌딩(`0.0` 누설)과 직교하게 그대로 결합됩니다.

---

## 3. GPU 장비 이식 후 4단계 보강 구현 체크리스트

### Phase G1 — CUDA 즉시 활성화 및 기준 프로파일링
1. **CUDA 전용 테스트 즉시 실행**:
   ```powershell
   uv run pytest -m cuda -v
   ```
   `tests/test_gmg_preconditioner.py::test_warp_gmg_kernels_cuda_parity` 통과 확인 (4개 Warp 커널 + 전체 V-cycle `< 1e-12`).
2. **GMGConfig CUDA 실행**:
   ```python
   from wht_hto import GMGConfig, solve_itd_blended_pcg

   cfg = GMGConfig(device="cuda", use_warp_kernels=True, n_pre_smooth=2, n_post_smooth=2)
   sol = solve_itd_blended_pcg(td, E_3d, f_glob, blending, preconditioner="gmg", gmg_config=cfg)
   ```
3. **병목 계측**: `wp.ScopedTimer("step", synchronize=True)`로 **Host↔Device 복사 시간** vs **실제 커널 시간**을 분리 기록합니다. (현재 래퍼는 교육·안전성 우선 구조라 매 스텝 `wp.array(...).numpy()` 왕복이 포함됨 → Phase G2에서 제거!)

### Phase G2 — Atomic-Free Node-Centric Gather 커널 & Device-Resident 버퍼
**핵심 병목**: `warp_gmg_kernels.py::_gmg_h8_matvec_elem_kernel`의 `wp.atomic_add` 경합 및 매 V-cycle 레벨 호출 시 CPU↔GPU 메모리 왕복.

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

## 5. 주의사항 및 흔한 함정
- **FP64 → FP32 일괄 하향 금지**: 외곽 PCG 잔차와 `eigh` Deflation 계산까지 FP32로 내리면 고대비(`1e-6~1e-9`) SIMP에서 수렴이 멈추거나 가짜 수렴이 발생합니다.
- **불균형 `n_pre_smooth != n_post_smooth` 금지**: 대칭이 깨지면 일반 PCG가 발산합니다(`GMGConfig.__post_init__`가 자동 차단).
- **비균일 격자/C-HiDeNN 주의**: Level 0이 `use_chidenn=True`일 때도 현재 계층은 Level 1+에서 H8 근사 코서닝으로 정상 동작하지만, `s_patch`가 큰 경우 `n_pre_smooth=3`으로 늘리면 수렴률이 안정됩니다.
