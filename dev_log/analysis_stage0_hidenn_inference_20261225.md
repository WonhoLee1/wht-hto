# Stage 0 HiDeNN · C-HiDeNN-TD · INN-TD 14대 FE 추론 & 1D/2D 사전학습 실측 분석 리포트

> **작성일**: `2026-12-25` | **기준 버전**: `WHT-HTO v3.9.2` (`F-18 Done`, 이중 판정 스코어카드 반영, 설계 기준선 `v1.5.0`)  
> **검증 원칙**: **Zero-Mocking** — 모든 수치는 실제 솔버(`Sparse LU/CG`, `Kratos 10.4.4`, `C-HiDeNN-TD`, `Matrix-Free PCG`, `+ITD SDF`, `4D/5D A Priori`, `INN-TD`, `time.perf_counter()` 실측) 실행 결과입니다.  
> **참고**: 사용자 검토 전 단계이므로 `git commit` / `git push`는 수행하지 않은 상태입니다.

---

## 1. Executive Summary

- **이중 판정 (Dual-Gate) 종합 집계**:
  - **주력 권장 경로 Gate** *(실전 기본 사용 가능 여부)*: **`Go = 12건` · `Conditional-Go = 2건` (`H13, H14`) · `No-Go = 0건`**
  - **극한·대조 최악 Gate** *(단독 사용 금지·라우팅 경계 확인용)*: **`Go = 4건` (`H01, H02, H03, H10`) · `Conditional-Go = 4건` (`H04, H08, H09, H12`) · `No-Go = 6건` (`H05, H06, H07, H11, H13, H14`)**
- > **오해 방지 안내**: `No-Go`는 기술 전체 폐기나 실패가 아니라, **"해당 극한·대조 조건에서 무검증 단독 기본 솔버로 쓰지 말라"**는 라우팅 경계 표시입니다. 모든 실전 주력 경로는 `Go 12 / Conditional-Go 2 / No-Go 0`으로 검증되었습니다.
- **코드·테스트·인코딩 무결성**:
  - `uv run pytest -m "not cuda"` → **`191 passed, 1 failed(기존 알려진 flaky FD 1.289e-05 vs 1e-05), 2 deselected in 285.75s`** (`test_direct_transient_adjoint_fd_with_inertia_com_shift` 단독 재실행 **`1 passed in 5.30s`**)
  - `uv run pytest tests/test_parametric_chidenn_td.py -m "not cuda" -v` → **`9 passed, 1 deselected in 10.74s`**
  - `uv run ruff check src tests examples app` → **`All checks passed!`**
  - UTF-8 무BOM 점검 → **`CHECKED: 149 BOM_FILES: 0`**
- **바로가기**:
  - 오프라인 HTML 포털(총 32 HTML): [`../outputs/index.html`](../outputs/index.html)
  - 종합 스코어카드: [`../outputs/stage0/stage0_scorecard.md`](../outputs/stage0/stage0_scorecard.md) · [`../outputs/stage0/stage0_scorecard.png`](../outputs/stage0/stage0_scorecard.png)
  - 마스터플랜(`v3.9.1`): [`../docs/MASTER_PLAN_PRD_TDD.md`](../docs/MASTER_PLAN_PRD_TDD.md)
  - 상세 설계 계획서: [`plan_hidenn_fem_inference_10benchmarks_20261225.md`](plan_hidenn_fem_inference_10benchmarks_20261225.md)

![Stage 0 종합 스코어카드](../outputs/stage0/stage0_scorecard.png)

---

## 2. `H01~H14` 시험별 설계 의도 및 검증 포인트

Stage 0는 **위상최적화(TO) 투입 전 사전 자격 심사**로, **① `H01~H06` Data-Free FE 추론 능력(공간·민감도·경계·비정형·모달·시공간)**, **② `H07~H10` 1D 매개변수 사전학습(`Track B` vs `Track C`) 및 TO 루프 누적 게이트**, **③ `H11~H14` NAFEMS/MacNeal-Harder 고전 FEM 보강 및 2D 다변수(`5D A Priori`) 확장** 세 축으로 설계되었습니다.

| ID | 핵심 검증 질문 (시험 의도) | 시험 설계 및 확인 포인트 | TO / 아키텍처 의사결정 역할 |
| :--- | :--- | :--- | :--- |
| **`H01`** | **3D 강성행렬 `0 B`로도 고차 굽힘·대규모 스케일링 정확도가 유지되는가?** | 일정변형률 3D 패치 테스트 + Timoshenko 외팔보 `12×4×4`(975) → `64×16×16`(56,355 DoF) 스케일링 (`p=1` vs `p=2`, Sparse K vs `0 B`) | 경계 3-절점 MLS 완전성, 전단 잠김 완화 및 메모리 크로스오버 DoF 확정 |
| **`H02`** | **고대비 비균일 SIMP 위상에서도 TO 민감도(`∇ρC`) 방향이 훼손되지 않는가?** | `smooth` / `binary_diag` / 실제 OC 15회 `simp_oc15`에서 `R=12/24`, `inn_enhanced` ON/OFF, `hidenn_pcg(C=0/1)` 민감도 코사인·Spearman 측정 | **TO 성패 핵심 게이트**: 민감도 방향 왜곡 시 OC/MMA 가짜 수렴 원천 차단 |
| **`H03`** | **페널티 없이 SDF 블렌딩(`+ITD`)만으로 비평면 롤러·SPCD·응력집중을 정확히 강제하는가?** | Half-MBB 분리 롤러 + L-Bracket 재진입 코너 `SPCD(-0.5 mm)`에서 `penalty_scale` 스윕 vs `Track A+ITD` 비교 | 페널티 튜닝 및 조건수 악화 없이 `BC` 누설 `0.0 mm` 강제 경로 검증 |
| **`H04`** | **원형 홀 곡면에서 비정형 `r`-Adaptivity와 직교 배경격자 `+ITD`의 오차·장단점은 무엇인가?** | Body-fitted Hex8 `160 el` JAX AD `+dC/dX` `r`-adapt(5스텝, `det J > 0`) vs `20×2×12` 직교 배경격자 Subcell/Binary `+ITD` | 곡면·원통 허브 경계에서 `+ITD`와 Body-fitted `hidenn_fem`/Kratos 자동 라우팅 기준 확보 |
| **`H05`** | **3D `K/M` 조립 없는 1D 분리 고유치(`modal_1d_td`)가 공진 회피 제약 인증에 충분한가?** | 균일 정사각 보(`24×6×6`, `M=8/12/20` + 대조 `modal_cms`) + 고대비 허브(`24×6×8`, `M=16`) vs `eigsh`/Kratos | `f1` 상한 편향 및 중복 모드 MAC 거동 확인 → 공진 인증 `Kratos`/`modal_cms` 게이트 유지 근거 |
| **`H06`** | **4D 시공간 분리(`Space-Time PGD`)가 시간 루프 없이 급충격·70 kgf 착지와 장시간 압축을 감당하는가?** | `half_sine_15ms`(`1×10` vs `4×8`) + `leg_jump_landing_70kg.csv`(`4×8`) + 2,001스텝 압축 + Kratos Bossak 40스텝 | 슬랩 분할 시 에너지·피크·`t*` 정밀도와 장시간 시계열 메모리 절감 한계 획정 |
| **`H07`** | **1D 재료/물성(`ν`, 이종재료) 스윕에서 스냅샷 학습(`Track B`)과 무데이터 4D(`Track C`) 중 무엇이 효율적인가?** | 동일 Train/ID/OOD 분할에서 포아송비 `ν ∈ [0.20, 0.40]` 및 이종재료 `log10(E2/E1)` 정확도·속도·손익분기 `N_be` 비교 | 소수 스윕/고대비(`Track B`) vs 스냅샷 0회 아핀 대량 스윕(`Track C`) 선택 기준 확립 |
| **`H08`** | **링크 길이(`s_x`)·메시 모핑(`ξ_m`)·원형 홀 반경 변화에서 `Track B/C`와 `+ITD`가 어떻게 분담되는가?** | 아핀 `s_x`(`B` vs `C`), 비아핀 `ξ_m`(`B`, `C=N/A`), 고정 배경격자 원형 홀(`B+ITD`, `C+ITD`) 비교 | 아핀/비아핀 적용 경계 및 리메싱 없는 곡면 형상 OOD 경계 강제 검증 |
| **`H09`** | **공진 피크 통과 FRF와 하중 위치 스윕에서 Runge 진동 없이 정확한 대리모델은 무엇인가?** | 하중 위치 `θ_x`(`C-HiDeNN` vs `Lagrange`) + 공진 통과 FRF(`f1=490.08 Hz`, 11매듭 `Lagrange` vs `C-HiDeNN` vs `Track C 4D FRF`) | 급격한 공진 극점 앞에서 데이터 보간 한계 및 물리 기반 4D 복소 갤러킨 우위 실증 |
| **`H10`** | **실제 20회 TO 루프 누적 오차는 얼마이며, Zero-Shot 대신 `Warm-Start+PCG`가 왜 필수인가?** | `18×6×6` 외팔보 20회 TO(`fem_3d`/`kratos_only`/`hidenn_pcg`/`hidenn_td`) + `Track B Warm+PCG(10)` vs `Zero-Shot(0)` | 단발 오차의 TO 누적 영향 확인 및 **무검증 Zero-Shot 단독 인증 금지 원칙** 정량 입증 |
| **`H11`** | **비정형 왜곡 전단(Cook)과 3D 굽힘-비틀림 연성(Twisted Beam)에서 Body-Fitted vs `+ITD` 정확도는?** | Cook `4→24` BF Hex8 + `r`-adapt + `+ITD(24×1×30)` / Twisted `12→48` BF + `+ITD(24×8×8)` + Kratos 정합 | 축 회전 박판 비틀림에서 `+ITD` 한계 확인 및 Body-fitted `hidenn_fem`/Kratos 라우팅 근거 |
| **`H12`** | **로봇 원통 허브 보어와 직결되는 3D Lamé 원통 엄밀 해석해(`σ_r, σ_θ`)에서 수렴 차수는?** | 1/4 대칭 평면변형률(`a=20, b=40 mm, p_i=100 MPa`) BF `4×6×2→16×24×2` + Kratos + `+ITD(16·24)` | 곡면 원통 보어 응력 해석해 대비 실측 `h`-수렴 차수(`O(h^1.99)`) 및 `+ITD` 압력 근사 오차 측정 |
| **`H13`** | **박판 굽힘(`L/t=20`) 전단 잠김과 근비압축성(`ν→0.495`) 체적 잠김을 C-HiDeNN `p=2`가 완화하는가?** | 박판 `L/t=20` `8×2×2→32×4×4` + `ν∈[0.30, 0.495]` 스윕 (`P1 FEM`, Kratos, `p=2`, `Track C 4D`) | 얇은 리브·탄성체 극한에서 `p=2` 잠김 완화율 및 비압축성 혼합 정식화 필요성 획정 |
| **`H14`** | **2D 매개변수 공간(`s_x × ν`)에서 스냅샷 0회 `Track C 5D`가 25스냅샷 `Track B`를 능가하는가?** | `16×4×4` Train `5×5=25` / ID `9` / OOD 코너 `4`, `Track B (2D)` vs `Track C 5D`(6항 아핀 분해 `<1e-12`) | 다변수 차원의 저주 회피 및 외삽(OOD) 물리 정합성 검증 |

---

## 3. `H01~H14` 전수 정량 스코어카드

| ID | 벤치마크 | 비교 트랙 | Exit Gate | 실행 시간 | 핵심 실측 수치 | 상세 산출물 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| **`H01`** | 3D 패치 & Timoshenko 스케일링 | `Track FEM` vs `Track A` | **Go** | 36.90s | 패치 오차 `FEM=1.20e-16`, `PCG p=1=3.05e-13`, `p=2=3.39e-11`; `64×16×16` (56,355 DoF) Sparse K `47.94 MB` vs `Track A 0 B`; Kratos `u_L2`: `9.56e-12` (`12×4×4`), `3.24e-11` (`24×8×8`); Timoshenko `0.1577 mm` vs FEM `0.1504` / `TD p=2 0.1549` | [MD](../outputs/stage0/h01_patch_and_beam_scaling.md) · [PNG](../outputs/stage0/h01_patch_and_beam_scaling.png) · [HTML](../outputs/stage0/h01_patch_scaling_guide.html) |
| **`H02`** | 고대비 비균일장 & SIMP 민감도 | `Track FEM` vs `Track A` | **Go** | 25.19s | `simp_oc15 pcg_c0`: `cos(∇ρC)=1.000000`, `rel_L2=0.000%`, `Spearman=0.99880`, Kratos `4.04e-13`; `td_inn_off_r12` `0.95558 (No-Go)` vs `td_inn_on_r12` `0.99731 (Cond-Go)` vs `td_inn_on_r24` `0.99123` (`CP_err=0.55%`) | [MD](../outputs/stage0/h02_high_contrast_sensitivity.md) · [PNG](../outputs/stage0/h02_high_contrast_sensitivity.png) · [HTML](../outputs/stage0/h02_sensitivity_guide.html) |
| **`H03`** | 비평면 BC(롤러·핀선·SPCD) & L-Bracket | `Track FEM` vs `A` / `A+ITD` | **Go** | 5.86s | `Track A+ITD`: Half-MBB 롤러 `u_L2=2.86e-10`, `σ_vM P99=1.80e-09`, BC 누설 **`0.0e+00 mm`** (`0.092s`); L-Bracket SPCD `-0.5 mm` 반력 오차 `4.77e-11`, 누설 **`0.0e+00 mm`** (`0.056s`); Kratos `1.59e-12` | [MD](../outputs/stage0/h03_nonplanar_bc_and_lbracket.md) · [PNG](../outputs/stage0/h03_nonplanar_bc_and_lbracket.png) · [HTML](../outputs/stage0/h03_nonplanar_itd_guide.html) |
| **`H04`** | 원형 홀 인장판 비정형 `r`-Adaptivity & ITD | `Track A` / `A+ITD` | **Conditional-Go** | 3.26s | Body-fitted Hex8 (160 el) `dC/dX` JAX AD vs FD `8.84e-06`, `r`-adapt 5스텝(`34.530 → 34.610 N·mm`, `+0.233%`, `min det(J)=1.99`); `Track A+ITD` (`20×2×12`) vs Body-fitted 서브-셀 `10.11%` / 이진 `9.28%`, 누설 **`0.0e+00 mm`** (동일 배경 FEM 대비 `u_L2=2.24e-03`) | [MD](../outputs/stage0/h04_unstructured_and_radaptivity.md) · [PNG](../outputs/stage0/h04_unstructured_and_radaptivity.png) · [HTML](../outputs/stage0/h04_hole_radapt_guide.html) |
| **`H05`** | 3D 고유치·모달 추론 (균일 보 + 허브 링크) | `Track FEM` vs `Track A` (+대조 `CMS`) | **No-Go** | 4.05s | 균일 `24×6×6` `modal_1d_td (M=20)`: `f1=383.79 vs 383.19 Hz (0.157%)`, `f2~3=0.305%`, 원시 MAC **`0.4467`** (대조 `modal_cms`: `0.002%`, `MAC=1.0000`, `Go`); 허브 `24×6×8` `M=16`: `f1=723.49 vs 701.26 Hz (3.170%)`, `f2~3=6.930%`, `MAC=0.9999`; Kratos `lumped` vs `consistent` `0.09%` | [MD](../outputs/stage0/h05_modal_1d_td_vs_kratos.md) · [PNG](../outputs/stage0/h05_modal_1d_td_vs_kratos.png) · [HTML](../outputs/stage0/h05_modal_1d_guide.html) |
| **`H06`** | 3D 과도 동역학 ST-PGD (충격파 · 70 kgf 착지) | `Track FEM` vs `Track A` | **No-Go** | 7.43s | `half_sine_15ms`: `1×10` 에너지 `1.505%` (`Cond-Go`), `4×8` 에너지 **`7.277%`** (피크 `0.301%`, `t*` 차 1 step, 경계 점프 `0.0`); `jump_landing_70kg 4×8` 에너지 **`0.099%`** (피크 `0.015%`, **`Go`**); 2,001스텝 압축 **`13.3×`** (`1.12 vs 14.88 MB`); Kratos Bossak 40스텝 피크 `0.10806 mm` | [MD](../outputs/stage0/h06_spacetime_pgd_vs_kratos.md) · [PNG](../outputs/stage0/h06_spacetime_pgd_vs_kratos.png) · [HTML](../outputs/stage0/h06_spacetime_guide.html) |
| **`H07`** | 1D 재료/물성 사전학습 (`ν`, 이종재료) | `Track B` vs `Track C` | **No-Go** | 3.21s | `ν`: `Track B (C-HiDeNN 1D)` ID `0.433%`, OOD `2.03%`, `46.5×`, `N_be=8 (Go)` / `Track B (Lagrange)` ID `0.433%`, OOD `1.30%`; `Track C (4D A Priori, 0 스냅샷)` 갤러킨 재투영 후 ID **`0.466%`**, OOD `2.36%`, `49.2×`, `N_be=60 (No-Go)`. 이종재료: `Track B` ID `1.309%` / OOD `7.83%` (`N_be=8`) vs `Track C` ID **`8.291%`** / OOD `4.39%` (`N_be=148`) | [MD](../outputs/stage0/h07_param_1d_material_inn_td.md) · [PNG](../outputs/stage0/h07_param_1d_material_inn_td.png) · [HTML](../outputs/stage0/h07_param_material_guide.html) |
| **`H08`** | 1D 형상/모핑 사전학습 (`s_x`, `ξ_m`, 원형 홀 `+ITD`) | `Track B/B+ITD` vs `Track C/C+ITD` | **Conditional-Go** | 3.65s | `s_x` (아핀): `Track B` ID `0.136%`, OOD `1.98%`, `N_be=8`; `Track C` ID `0.664%`, OOD **`1.38%`**, `N_be=27`. `ξ_m` (비아핀): `Track B` ID `0.061%`, OOD `0.65%` (`Track C N/A`). 원형 홀 `r=16`: `Track B+ITD` ID `2.05%`, OOD 누설 **`0.0e+00 mm`**; `Track C+ITD` 누설 **`0.0e+00 mm`** | [MD](../outputs/stage0/h08_param_1d_geometry_morphing.md) · [PNG](../outputs/stage0/h08_param_1d_geometry_morphing.png) · [HTML](../outputs/stage0/h08_param_morph_guide.html) |
| **`H09`** | 1D 하중 위치 & 공진 통과 FRF | `Track B` vs `Track C` | **Conditional-Go** | 1.23s | `θ_x`: `Track B (C-HiDeNN 1D)` ID `0.314%`, OOD `8.927%` (`0.291 ms`, `Cond-Go`) vs `Lagrange` OOD `37.582%`. 공진 FRF (`f1=490.08 Hz`): **`Track C (4D Complex FRF)`** ID **`0.84%`**, OOD **`0.63%`** (`0.222 ms`, **`Go`**) vs `Track B C-HiDeNN` `14.96%` vs `Lagrange 11매듭` **`342.75%`** | [MD](../outputs/stage0/h09_param_1d_load_and_frf_sweep.md) · [PNG](../outputs/stage0/h09_param_1d_load_and_frf_sweep.png) · [HTML](../outputs/stage0/h09_param_frf_guide.html) |
| **`H10`** | TO 루프 민감도 누적 & Warm-Start 게이트 | `Track FEM` vs `A` / `B` (+`Zero-Shot`) | **Go** | 40.63s | `fem_3d (20)`: `1.17s` (Ref); `Track A hidenn_pcg (20)`: `IoU=100.0%`, `C_FEM` 오차 **`0.000%`**, `0.91s` (`Go`); `Track A hidenn_td (20)`: `IoU=94.1%`, 오차 `0.78%`, `31.60s` (`Go`); `Track B Warm+PCG (10)`: `IoU=94.1%`, 오차 **`0.75%`**, **`0.66s`** (`Go`); `Kratos kratos_only` vs `fem_3d` IoU **`100.0%`**; 대조 `Pure Zero-Shot (0 iter)`: `IoU=90.4%`, 오차 **`21.44%`** (`0.368 ms`, `No-Go Policy`) | [MD](../outputs/stage0/h10_to_loop_surrogate_gate.md) · [PNG](../outputs/stage0/h10_to_loop_surrogate_gate.png) · [HTML](../outputs/stage0/h10_to_gate_guide.html) |
| **`H11`** | Cook's Membrane & 90° Twisted Beam | Body-Fitted vs `Track A+ITD` | **No-Go** | 2.15s | Cook BF `24×1×24`: `uz=23.578` (`0.984×`, Kratos `1.46e-12`), `+ITD 24×1×30` **`0.41%` (`Go`, 누설 `0.0`)**; Twisted BF `48×4×2`: In(`Pz`) `0.00426 (0.786×)` / Out(`Py`) `0.00146 (0.830×)`, Kratos `9.21e-12` (`24×4×2`); Twisted `+ITD 24×8×8` **`47.94%` (`No-Go`, 누설 `0.0`)** | [MD](../outputs/stage0/h11_cooks_membrane_and_twisted_beam.md) · [PNG](../outputs/stage0/h11_cooks_membrane_and_twisted_beam.png) · [HTML](../outputs/stage0/h11_cooks_twisted_guide.html) |
| **`H12`** | Lamé 3D 두꺼운 원통 압력용기 | Exact vs BF vs `Track A+ITD` | **Conditional-Go** | 1.58s | BF `16×24×2`: **`u_r 0.051%`**, **`σ_r 0.23%`**, **`σ_θ 0.06%`**, **`σ_vM 0.11%`** (`Go`), 기울기 **`O(h^1.99)`**, Kratos `6.47e-14~1.44e-13`; `+ITD 24×24×2` **`u_r 4.86%`** (`Cond-Go`, 누설 `0.0`) | [MD](../outputs/stage0/h12_lame_3d_cylinder_exact.md) · [PNG](../outputs/stage0/h12_lame_3d_cylinder_exact.png) · [HTML](../outputs/stage0/h12_lame_cylinder_guide.html) |
| **`H13`** | 박판(`L/t=20`) & 근비압축성 잠김 | `P1 FEM` vs `p=2` vs `Track C` | **No-Go** | 10.77s | 박판 `L/t=20` `32×4×4`: P1 `83.2%` (기울기 `1.05`) vs `p=2` **`98.1%`** (`1.33`); `ν=0.495`: P1 `62.1%` (Kratos `2.12e-11`) vs `p=2` **`88.6%`**, `Track C 4D` vs P1 FEM `0.13%→4.82%` | [MD](../outputs/stage0/h13_thin_plate_and_incompressible_locking.md) · [PNG](../outputs/stage0/h13_thin_plate_and_incompressible_locking.png) · [HTML](../outputs/stage0/h13_locking_guide.html) |
| **`H14`** | 2D 매개변수(`s_x × ν`) 사전학습 | `Track B (25)` vs `Track C 5D (0)` | **No-Go** | 3.70s | `Track B (2D C-HiDeNN, 25)`: ID `0.538% / OOD 3.10% / 52.2× / N_be=27 (Cond-Go)`; **`Track C 5D Galerkin (0)`**: ID **`0.008%`**, OOD **`0.03%`**, `29.5×`, `N_be=130` (`Kratos 3.37e-13`) | [MD](../outputs/stage0/h14_param_2d_inn_vs_5d_apriori.md) · [PNG](../outputs/stage0/h14_param_2d_inn_vs_5d_apriori.png) · [HTML](../outputs/stage0/h14_param_2d_5d_guide.html) |

---

## 4. 트랙별 강점 · 한계 종합 평가

| 트랙 | 실측으로 입증된 강점 | 확인된 한계 / 주의점 | 권장 역할 (`WHT-HTO`) |
| :--- | :--- | :--- | :--- |
| **`Track FEM`** (`fem_3d` / `kratos_only`) | `H01` 패치 `1.20e-16`, `H03`·`H02`·`H10` Kratos 교차검증 `100.0%` IoU / `10^-12~10^-13` 정합 | `64×16×16` (56k DoF) Sparse K `47.94 MB` 메모리 부담 | 최종 인증 게이트 및 기준선(Reference) |
| **`Track A`** (`hidenn_pcg`, `hidenn_td`, `hidenn_fem`, `modal_1d_td`, `spacetime_pgd`) | `hidenn_pcg (C=OFF)`가 `0 B 3D K`로 `H02 cos(∇ρC)=1.000000`, `H10 IoU=100.0% / 0.91s`(FEM보다 빠름). `hidenn_td (inn_enhanced)`도 `H10 IoU=94.1% / 0.78%`. `r`-adaptivity `+dC/dX` FD `8.84e-06` | 저모드 순수 `hidenn_td`는 고대비 대각에서 `cos=0.956~0.997` 편차; `modal_1d_td`는 고대비 허브 `f1` 상한 편향 `3.17%`; `half_sine_15ms 4×8` 에너지 오차 `7.28%` | **`hidenn_pcg (C=OFF)` 기본 주력 솔버**, `hidenn_td`는 초기 시드·대규모 메모리 절약용 |
| **`Track A+ITD`** (직교 격자 + SDF 블렌딩) | `H03` Half-MBB 롤러(`u_L2=2.86e-10`)·L-Bracket SPCD(`4.77e-11`)에서 페널티 `γ` 없이 **BC 누설 `0.0e+00 mm`** 달성 | `H04` 곡면 원형 홀에서 직교 배경격자 계단·서브-셀 근사로 Body-fitted 대비 컴플라이언스 오차 `9.28~10.11%` | 비평면·롤러·SPCD 정형 격자 강제 BC 표준화 (곡면 응력 집중부는 `hidenn_fem`/Kratos 병행) |
| **`Track B` / `Track B+ITD`** (`INN-TD` 1D C-HiDeNN) | `H07 ν` ID `0.433% / 46.5× / N_be=8`, `H08 s_x` `0.136% / N_be=8`·`ξ_m` `0.061%`, `H09 θ_x` OOD `8.93%`(vs Lagrange `37.58%`), `H10 Warm+PCG (10 iter)` **`0.66s / 0.75%`** | 공진 정점 FRF(`H09`)처럼 급격한 국부 극점에서는 `14.96%` 오차(단 `Lagrange 342.75%`보다 월등), `Zero-Shot` 단독 사용 시 `H10` 오차 `21.44%` | 비아핀 매개변수(`θ_x, ξ_m, v_f`) 고속 Warm-Start 시드 전용 (**단독 인증 금지**) |
| **`Track C` / `Track C+ITD`** (4D A Priori, 스냅샷 0회) | `3M×3M` 축소 아핀 갤러킨 재투영 적용 후 `H07 ν` ID **`22.78% → 0.466%`**(`49.2×`), `H08 s_x` OOD **`2.37% → 1.38%`**, `H09 공진 FRF` **`0.84% / OOD 0.63%`** (`0.222 ms`, **`Go`**) | 오프라인 4D ALS 비용으로 `N_be`가 상대적으로 큼(`ν: 60`, `s_x: 27`, 이종재료: `148`), 이종재료 `ID 8.291%` | 공진 통과 FRF 스윕 및 스냅샷 수집이 어려운 아핀 1D 매개변수(`ν, s_x, ω`) 사전학습 |

---

## 5. `No-Go` / `Conditional-Go` 구간 원인 분석 및 향후 시사점

### 5.1 `No-Go` 6건 정직 해석 (`H05~H07`, `H11`, `H13`, `H14`)
1. **`H05` (3D 고유치·모달 추론)**:
   - 균일 `24×6×6` 보(`60×60 mm` 정사각 단면)는 1·2차 굽힘 모드가 **중복 고유치(degenerate)**여서 `f1` 오차가 **`0.157%`**(`f2~3 0.305%`)로 매우 정확한데도 **원시 인덱스 기준 `MAC=0.4467`**로 낮게 산출되었습니다(회전 부분공간 비교가 필요).
   - 반면 비대칭 이중 원통 허브(`24×6×8`)는 `MAC=0.9999`이지만 고대비 물성으로 인해 1D 분리 Rayleigh-Ritz 상한 편향 **`f1 err=3.170%`**(`f2~3 6.930%`)가 실측되었습니다. 대조군 **`modal_cms` (Craig-Bampton CMS)**는 `0.002% / MAC=1.0000 (Go)`로 정확했습니다.
   - **시사점**: 최종 공진 회피 인증은 반드시 **`modal_cms` 또는 `Kratos 10.4.4 Eigenvalue` 게이트**를 유지해야 합니다.
2. **`H06` (3D 과도 동역학 `Space-Time PGD`)**:
   - `jump_landing_70kg 4×8`은 에너지 오차 **`0.099%`**(피크 `0.015%`, **`Go`**)로 매우 우수했고 2,001스텝 압축 **`13.3×`**도 확인되었습니다.
   - 단, `half_sine_15ms 4×8` 슬랩 분할에서 에너지 적분 오차가 **`7.277%`**(`No-Go`, 피크 변위 오차는 `0.301%`)로 상승해 `1×10` (`1.505%`) 대비 오히려 나빠졌습니다.
   - **시사점**: 짧은 급충격 구간에서는 슬랩 수 대비 슬랩당 모드 수($M$) 및 슬랩 경계 정규화 튜닝이 필요합니다.
3. **`H07` (1D 재료/물성 사전학습)**:
   - 포아송비 `ν`는 `Track B` **`Go`**(`0.433%, N_be=8`), `Track C`는 `3M×3M` 갤러킨 재투영으로 ID 오차가 **`22.78% → 0.466%`**까지 급감했으나 `N_be=60`(기준 `<=50`) 및 OOD `2.36%`로 `No-Go` 판정되었습니다.
   - 이종재료 대비 `log10(E2/E1)`에서 `Track C`는 ID `8.291%` / `N_be=148`로 고대비 결합 오차가 컸습니다.
   - **시사점**: 고대비 이종재료나 `ν` 소수 질의는 `Track B` 또는 후속 적응 매듭(`Track E`)이 유리합니다.
4. **`H11` (Cook's Membrane & 90° Twisted Beam)**:
   - Cook BF(`23.578, 0.984×`) · Cook `+ITD`(`0.41%, Go`) · Twisted BF(`Kratos 9.21e-12`)는 모두 정확하나, 축 회전 박판 Twisted Beam에 직교 배경격자 `+ITD`를 적용하면 **`47.94%` 오차**(`No-Go`)가 발생 → 비틀린 박판 정밀 검증은 Body-fitted `hidenn_fem`/Kratos 필수.
5. **`H13` (박판 `L/t=20` & 근비압축성 `ν→0.495`)**:
   - 박판 `L/t=20`에서 C-HiDeNN `p=2`는 P1 H8(`83.2%`) 대비 **`98.1%`**로 전단 잠김을 크게 완화했고, `ν=0.495`에서도 P1(`62.1%`) 대비 **`88.6%`**를 유지했습니다. 다만 `ν→0.5` 극한은 변위 기반 요소의 본질적 체적 잠김 영역이므로 고무/탄성체에는 B-bar/혼합 정식화가 필요합니다.
6. **`H14` (2D `s_x × ν` `Track B` vs `Track C 5D`)**:
   - **`Track C 5D Galerkin` (스냅샷 0회)**은 ID **`0.008%`**, OOD **`0.03%`**로 `Track B`(25 스냅샷, `0.538% / 3.10%`)를 정확도·외삽 모두 67~100배 압도했으나, 소형 격자(`16×4×4`)의 짧은 FEM 시간 대비 오프라인 비용(`2.304s`) 때문에 `N_be=130(>50)`으로 보수 판정되었습니다.

### 5.2 `Conditional-Go` 4건 해석 (`H04`, `H08`, `H09`, `H12`)
- **`H12`**: Lamé 3D 원통 Body-fitted `16×24×2`는 해석해와 `0.051%~0.23%`(`O(h^1.99)`, `Go`)로 완벽 일치하며, 직교 배경격자 `+ITD 24×24×2`는 내벽 압력 대역 근사로 `u_r L2=4.86%`(누설 `0.0`)를 기록했습니다.
- **`H04`**: Body-fitted Hex8 `r`-adaptivity(`+dC/dX` FD `8.84e-06`)는 건전하지만 직교 배경격자 `Track A+ITD`는 곡면 홀 컴플라이언스 차(`9.28~10.11%`)를 줄이기 위해 배경격자 세분화 또는 Body-fitted 전환 기준이 필요합니다.
- **`H08`**: 아핀 `s_x`는 `Track B`/`C` 모두 양호하고, 비아핀 `ξ_m`과 홀 `r` 변화는 `Track B` / `Track B+ITD`(BC 누설 `0.0`)가 강점입니다.
- **`H09`**: 하중 위치 `θ_x` OOD(`8.93%`)는 외삽 범위 축소 또는 잔차 게이트 보정(`Track D`)이 유효하며, 공진 FRF는 **`Track C 4D Complex FRF` (`0.84% / OOD 0.63%`, `Go`)**가 데이터 보간(`Lagrange 342.75%`, `C-HiDeNN 14.96%`)을 압도했습니다.

### 5.3 확장 트랙 `Track D~H` (`Deferred`) 우선순위 검토 기준
- **1순위 `Track D` (Predict-and-Correct: `Track B/C` + `hidenn_pcg` 잔차 보정)**: `H09` `θ_x` OOD, `H10` Zero-Shot→Warm+PCG(`0.66s / 0.75%`) 결과가 직접적 타당성을 입증.
- **2순위 `Track E` (Residual-Driven Greedy RB)**: `H07` `ν` / 이종재료의 `N_be` (`60~148`) 절감 목적.
- **보조 확인 (`H05`)**: 정사각 단면 중복 고유치 MAC 비교를 **부공간 각도(subspace principal angle) / MAC 매칭**으로 보강할지 검토 가능.

---

## 6. 산출물 및 변경 파일 목록

### 6.1 Stage 0 생성 산출물 (`outputs/stage0/`, `15 PNG · 15 MD · 15 JSON · 14 HTML`)
- 종합: `stage0_scorecard.{json,md,png}`
- 개별 벤치마크: `h01_patch_and_beam_scaling.{json,md,png}` ~ `h14_param_2d_inn_vs_5d_apriori.{json,md,png}`
- HTML 해설 가이드: `h01_patch_scaling_guide.html` ~ `h14_param_2d_5d_guide.html` + 포털 [`../outputs/index.html`](../outputs/index.html) (총 `32 HTML`)

### 6.2 주요 소스 / 테스트 / 문서 파일
- 신규 코어: `src/wht_hto/solvers/parametric_chidenn_td.py` (`4D/5D`), `src/wht_hto/solvers/itd_sdf_blending.py`, `src/wht_hto/kratos_adapter/implicit_dynamic.py` (`run_kratos_unstructured_static_verification`)
- 확장 코어: `src/wht_hto/solvers/chidenn_1d_basis.py`, `src/wht_hto/solvers/rom_inn_surrogate.py`, `src/wht_hto/solvers/hidenn_fem_solver.py`
- 벤치마크 스위트: `examples/stage0_hidenn_inference/{stage0_intent_catalog.py, common_fe_bench.py, h01~h14_*.py, run_stage0_suite.py}`, `examples/benchmark_guides.py`
- 테스트: `tests/test_parametric_chidenn_td.py` (`9+1 CUDA`), `tests/test_stage0_fe_benchmarks.py` (`3`), `tests/test_visualization_dashboards.py` (`32 HTML` 검증)
- 문서: `docs/MASTER_PLAN_PRD_TDD.md` (`v3.9.1`), `dev_log/conversation_log_20261225.md` (`Turn 45~46`), 본 파일(`dev_log/analysis_stage0_hidenn_inference_20261225.md`)
