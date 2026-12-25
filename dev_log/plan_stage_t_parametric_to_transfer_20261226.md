# Stage T (`T01~T06`): 하중·고정부 변화에 대한 파라메트릭 TO 추론 및 고속 재최적화 검증 계획

> **작성일**: `2026-12-26` | **대상 버전**: `v3.19.0` (`F-20`, `FR-17`)
> **핵심 질문**: 동일 설계 영역에서 **하중(크기·방향·위치·비율)** 또는 **고정부(위치·구속 타입)**가 바뀔 때, 추론 모델이 **`fem_3d`와 동일한 위상 구조**를 즉각(`Zero-Shot`) 또는 소수 물리 보정(`Warm+RB-TO`)으로 정확·고속으로 내놓을 수 있는가?

## 1. 물리적 타당성 및 벤치마크 설계 근거

| ID | 변화 파라미터 | 물리적 핵심 현상 및 검증 의도 | 격자 (요소수) | 학습 점 (`N_train`) | 평가 쿼리 (`ID` / `OOD` / `BC_TYPE`) |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **`T01`** | 끝단 하중 각도 $\theta$ | 하중 방향 변화에 따른 주응력 경로 연속 회전 — `Zero-Shot` vs `Warm+RB-TO` 정합 검증 | `24×6×10` (`1,440`) | 5점 `[-60,-30,0,30,60]°` | ID `+15°`, ID `-45°`, OOD `+75°` |
| **`T02`** | 하중 크기 배율 $s$ (응력 제약) | 무제약 순수 컴플라이언스 크기 불변성(`IoU=100%`) 사전 입증 + `max_stress_mpa` 활성 시 비선형 코너 보강 위상 변화 | `16×4×16` (`768` 활성) | 4점 `[0.6, 1.0, 1.4, 1.8]` | ID `1.2`, ID `1.6`, OOD `2.1` |
| **`T03`** | 굽힘/비틀림 비율 $\alpha$ | 관통 홀 프레임에서 굽힘(I-빔) → 비틀림(폐단면 튜브) **위상 분기** — `Zero-Shot` 혼성 한계 vs `Warm+RB-TO` | `28×8×8` (`1,792` 활성) | 5점 `[0, 0.25, 0.5, 0.75, 1.0]` | ID `0.35`, ID `0.65`, OOD `1.15` |
| **`T04`** | 상판 하중 위치 $\xi_L$ | 하중 작용점 이동에 따른 지지 트러스 이동 — `Zero-Shot` **고스팅(ghosting)/단절** 여부 확인 | `30×6×10` (`1,800`) | 5점 `[0.20,0.35,0.50,0.65,0.80]` | ID `0.42`, ID `0.72`, OOD `0.12` |
| **`T05`** | 지지부 위치 $\xi_{BC}$ + 구속 전환 | 고정부 이동 및 이산 구속 전환(`Pinned-Pinned → Pinned-Roller`) 시 연결성 붕괴 여부 및 보정 수렴 속도 | `28×6×10` (`1,680`) | 4점 `[0.15, 0.25, 0.35, 0.45]` | ID `0.20`, OOD `0.55`, `BC_TYPE` Roller |
| **`T06`** | 2D 복합 $(\theta, \xi_{BC})$ | 하중 방향 × 고정부 위치 동시 변화 2D 텐서 그리드 (`3×3=9` 스냅샷) GE 브래킷 전이 실증 | `24×8×10` (`1,920` 활성) | `3×3` `[-45,0,45]° × [0.15,0.25,0.35]` | ID `(+20°,0.22)`, ID `(-25°,0.30)`, OOD `(+60°,0.40)` |

## 2. 4-Way 공정 비교 프로토콜 (Zero-Mocking · Kratos `10.4.4`)

모든 쿼리(`6종 × 3쿼리 = 18쿼리`)에서 동일 체적비 `vf`, 동일 하중 벡터(`distribute_6dof_rbe_load(..., ref_point=None)`), 동일 `fixed_dofs`로 아래 4개 경로를 실측 비교하고 **`Kratos 10.4.4`**로 독립 재평가합니다.

1. **`Cold fem_3d`**: Full 3D Sparse LU 기준 정답 (`n_iter_cold=24`, `T02=20`)
2. **`Zero-Shot INN-TD`**: `ParametricTOSurrogate.predict_zero_shot()` (`0`회 물리 반복, 체적비 보존 투영)
3. **`Warm + RB-TO + ITD`**: `ParametricTOSurrogate.solve_warm_reopt()` (`Zero-Shot` 초기해 + `n_iter_warm=8`, `T02=10`, `0 B 3D K`)
4. **`Cold RB-TO + ITD`**: `hidenn_pcg` (`use_rb_recycle=True`, `n_iter_cold=24`, `0 B 3D K` 순수 콜드 기준)

## 3. 이중 판정 게이트 (Dual Exit Gate)

- **`Zero-Shot` Gate (ID 기준)**: `Go` (`IoU >= 85%`, `C_Kr err <= 5%`, `Conn=OK`) · `Conditional-Go` (`IoU >= 70%`, `C_Kr err <= 15%`, `Conn=OK`) · `No-Go` (그 외)
- **`Warm+RB-TO` Gate (ID 기준)**: `Go` (`IoU >= 85%`, `C_Kr err <= 3%`, `Conn=OK`, `speedup >= 1.5×`) · `Conditional-Go` (`IoU >= 75%`, `C_Kr err <= 10%`, `Conn=OK`) · `No-Go` (그 외)
- 손익분기 쿼리 수: $N_{\text{be}} = \lceil T_{\text{offline}} / \max(T_{\text{cold\_fem}} - T_{\text{warm\_rb}}, 10^{-6}) \rceil$

## 4. 산출물 청사진
- 코어 API: `src/wht_hto/optimization/parametric_to_surrogate.py` (`ParametricTOSurrogate`)
- 스위트: `examples/stage_t_parametric_to_transfer/{common_param_to,t01..t06,run_stage_t_suite}.py`
- 테스트: `tests/test_parametric_to_transfer.py`
- 포털: `outputs/stage_t/` (`JSON/PNG/MD/HTML`) + `outputs/index.html` (`53 → 59 HTML`)
