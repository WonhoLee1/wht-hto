# ADR-001: Windows Native CPU/GPU 이중 백엔드 (NVIDIA Warp + JAX)

- **상태**: 확정 (`v1.5.0`)
- **결정**: Windows 네이티브에서 CPU/CUDA GPU를 모두 공식 지원하는 `warp-lang`(NVIDIA Warp)을 1차 GPU/CPU 물리 커널 엔진으로 채택하고, `JAX`를 자동미분·1D-TD·INN-TD 연산 및 Warp 인터롭(`wp.from_jax`/`wp.to_jax`) 백엔드로 병행한다.
- **정밀도 계약**: 선형/고유치/CP/NLopt 경로는 `float64` 고정, 데이터 병렬 3D 필터·에너지 평가만 선택적 `float32` 허용.
