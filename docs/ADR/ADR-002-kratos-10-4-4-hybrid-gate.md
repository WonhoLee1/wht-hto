# ADR-002: Kratos Multiphysics 10.4.4 검증 게이트 및 단독/하이브리드 어댑터

- **상태**: 확정 (`v1.5.0`)
- **결정**: `KratosMultiphysics==10.4.4` (`StructuralMechanicsApplication`, `OptimizationApplication`)를 공식 독립 검증 엔진(모달 기반 동해석 + Implicit Dynamic Bossak/Newmark-$\beta$) 및 `kratos_only` 기준선, `hidenn_kratos_hybrid` 1-step Polish 엔진으로 통합한다.
- **근거**: 저랭크 `-TD` 단독 실행 시 국부 3D 힌지/단절을 과소평가할 수 있음이 프로토타입(`C01`/`C06`)에서 실증됨.
