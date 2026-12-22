# Kratos-native 동적 옵션 추가 계획 (Phase K, 2026-12-23)

> 기준 문서: `docs/MASTER_PLAN_PRD_TDD.md` (`v3.7.0`), 설계 기준선 `v1.5.0`
> 상태: `Planned (구현 보류)` — 2026-12-23 사용자 지시로 마스터플랜 계획 기록만 유지, Kratos 구현(K1~K3)은 보류

## 1. 배경 및 목표

- 현재 Studio v4.0의 물리 솔버(`auto`/`fem_3d`/`hidenn_pcg`/`hidenn_td`)와 동적 기법(`esl`/`modal_adjoint`)은 모두 내부 HiDeNN/FEM 엔진이 주 경로이며, Kratos `10.4.4`는 `/verify/kratos` 사후 검증과 코어 API의 `polish_with_kratos()`에만 제한 노출되어 있음.
- 마스터플랜 `FR-07`은 `kratos_only`·`hidenn_kratos_hybrid`를 명시하지만 `DesignProblem.solve()`의 `solver_mode` Literal 및 Studio UI에는 미노출 상태.
- 목표: HiDeNN을 거치지 않고 **Kratos Multiphysics `10.4.4`가 해석·동적 응답 추출·최적화를 직접 수행하는 옵션**을 Studio와 코어 API에 추가.

## 2. 옵션 설계

### 2.1 Solver 엔진 옵션 — `solver_mode="kratos_only"`

- 정적 문제: 기존 `run_kratos_only_case()` (`src/wht_hto/kratos_adapter/kratos_opt_runner.py`)를 Studio job 파이프라인에 연결.
- 기존 구현은 `static ForceLoadCase` 전용(`kratos_opt_runner.py:151-153`), Kratos C++ `sparse_lu` 반복 풀이, S06~S08에서 `IoU=100.0%, err=0.00%` 검증 완료.
- Studio 노출 위치: `app/server.py` RunJobRequest `solver_mode` Literal, `src/wht_hto/examples_catalog.py`, `app/static/index.html` solver 드롭다운.

### 2.2 동적 기법 옵션 — `dynamic_method="kratos_implicit"`

- 명칭(UI): `Kratos 10.4.4 Implicit Dynamic (Native)`.
- Kratos-native Outer ESL 루프:
  1. Kratos EigenvalueAnalysisStage(모달) + Kratos Implicit Dynamic(Bossak/Newmark-β)로 MBD 시계열 + D'Alembert 관성력을 전 구간 적분.
  2. Kratos 변위 이력 `u_Kratos(t)`에서 동적 변형에너지 피크 시점을 선정하고 ESL 등가하중 `f_ESL = K(ρ) u_Kratos(t*)`를 추출.
  3. 추출된 정적 ForceLoadCase(멀티 ESL)에 대해 `run_kratos_only_case()` SIMP TO 수행.
  4. `esl_tol` 수렴까지 Outer 루프 반복(이전 `ρ` Warm-Start).
  5. 최종 형상에 대해 Kratos 모달(`f1`) + Implicit Dynamic 전 구간 재해석 및 리포트.
- 기존 `KratosTransientResult` (`kratos_adapter/implicit_dynamic.py`)는 피크 통계만 반환하므로, 피크 시점 절점 변위 스냅샷/에너지 이력 반환 필드를 추가해야 함.
- 신규 계획 모듈: `src/wht_hto/kratos_adapter/kratos_dynamic_esl.py`.

## 3. 단계별 계획

| 단계 | 범위 | 핵심 파일 | Exit Gate |
| --- | --- | --- | --- |
| **K1** | Studio Kratos-only 정적 최적화 옵션 | `app/server.py`, `app/static/index.html`, `src/wht_hto/examples_catalog.py`, `kratos_opt_runner.py` payload 변환 | Studio에서 `solver_mode="kratos_only"` 실행 성공, S06~S08 동일 `IoU=100%`, 취소/SSE 진행/프레임 동작, 서버 계약 테스트 1건 및 `pytest -m "not cuda"` 무손상 |
| **K2** | `dynamic_method="kratos_implicit"` Kratos-native Outer ESL | `kratos_adapter/implicit_dynamic.py`(스냅샷 반환), `kratos_adapter/kratos_dynamic_esl.py`(신규), `api.py`, `examples_catalog.py`, `app/server.py`, `app/static/index.html` | Kratos Implicit Dynamic 변위 스냅샷이 기존 `run_kratos_implicit_dynamic_verification` 피크와 `< 1e-10` 일치, ESL 합력 평형 오차 `< 1e-10`, D02/D03 1케이스 실측 재현, Studio 동적 옵션 실행 성공, 신규 `@pytest.mark.kratos` 테스트 통과 |
| **K3** | Kratos OptApp 기반 완전 동적 최적화(장기 R&D) | `kratos_adapter/kratos_opt_runner.py` 확장 | Kratos 내부 동적 민감도 또는 유한차분 민감도 정합성 확보 시 착수(현재 10.4.4 단독 동적 TO 미지원 전제) |

## 4. 제약·리스크 및 가드레일

1. **속도**: `kratos_only`는 S06~S08(`30×6×10`)에서 28.4~41.2 s 소요. Studio 대형 격자에서는 수 분 이상 걸릴 수 있으므로 ETA 표시·취소·시간 상한 안내를 필수로 하며 기본 옵션은 HiDeNN 경로 유지.
2. **지원 범위**: K1/K2 초기 범위는 정형 H8 + 정적 ForceLoadCase(멀티 ESL 포함)만 지원. SPCD·응력 제약·비정형 Kratos body-fitted 메시는 명시적 오류로 차단하고 후속 확장.
3. **모킹 금지**: 모든 수치·프레임은 실제 Kratos `10.4.4` 실행 결과에서만 산출.
4. **정직한 라벨링**: Kratos-native 옵션은 정밀 기준선/1:1 비교용이며 HiDeNN 대비 느린 속도를 UI에 명시.
5. **임시 파일 정리**: Kratos 실행은 `tempfile.TemporaryDirectory` 사용, Windows 경로 호환 유지.

## 5. 검증 명령 (구현 단계)

```powershell
uv run pytest -m "not cuda"
uv run pytest -m kratos
uv run ruff check src tests examples app
```
