# ADR-003: Altair OptiStruct 급 제조 공정 제약 필터 체인

- **상태**: 확정 (`v1.5.0`, `v3.7.6` 체인 순서 정정)
- **결정**: `Helmholtz H -> Symmetry S -> (Draw | Extrusion | AM Overhang) P -> MINDIM opening M -> Heaviside`의 미분가능 필터 체인을 표준화하고, 역전파는 정확한 pullback `M^T ∘ P^T ∘ S^T ∘ H^T`를 사용한다. `Single/Split/Radial Draw`, `Extrusion`, `AM Overhang` 간 상호 배타 규칙은 Pydantic 설정 스키마에서 사전 검증한다. `check_gradients`는 이 전체 체인을 검증한다 (`v3.7.6`).
