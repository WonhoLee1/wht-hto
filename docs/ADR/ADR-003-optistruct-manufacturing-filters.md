# ADR-003: Altair OptiStruct 급 제조 공정 제약 필터 체인

- **상태**: 확정 (`v1.5.0`)
- **결정**: `Symmetry -> MINDIM Filter -> (Draw | Extrusion | AM Overhang) -> Heaviside`의 미분가능 필터 체인을 표준화하고, `Single/Split/Radial Draw`, `Extrusion`, `AM Overhang` 간 상호 배타 규칙을 Pydantic 설정 스키마에서 사전 검증한다.
