# WHT-HTO Studio v4.5 (`v3.32.0`) UI/UX 리디자인 구현 계획

- **목표**: Zero-Build (`uv run wht-hto-app --reload`) 및 **백엔드 없는 독립 HTML(`file://` 더블클릭)** 듀얼 모드 지원, Precision CAE 디자인 시스템, **아주 쉬운 Python API 설명서 · 인터랙티브 알고리즘 선택 플로우차트 · 핵심 벤치마크 요약 · 대화형 솔버 설정 위저드** 통합.
- **불변 계약**: `app.version = "4.0.0"`, 기존 DOM ID 및 테스트(`248 passed, 4 CUDA deselected`), `ruff 0`, `node --check 0`, `BOM_FILES: 0`, `.omc/` 제외.
- **단계**:
  1. `dev_log` 계획 백업 및 `app/static/vendor/three/` 오프라인 `three@0.169.0` 내장
  2. `app/server.py`: 루트 상대 경로 정적 마운트(`/style.css`, `/js`, `/vendor`) + `POST /api/wizard/recommend`
  3. `guide_wizard_data.js`, `guide_wizard.js`, `offline_studio_boot.js` (Classic Script 호환 — `file://` CORS 0)
  4. `style.css`, `index.html`, `viewer3d.js`, `charts.js`, `api.js`, `main.js` 전면 리디자인
  5. 회귀 테스트, 정적/런타임 스모크 검증, 문서(`MASTER_PLAN_PRD_TDD.md`, `README.md`, `AGENTS.md`, `dev_log`) 동기화 및 푸시
