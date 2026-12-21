# ADR-001: Dual CPU/CUDA Compute Backends, Strict FP64, and Locked Internal Units

- **Status**: Accepted
- **Date**: 2026-12-20 (updated 2026-12-22)

## Context
WHT-HTO must run seamlessly on Windows 10/11 developer workstations that may or may not have an NVIDIA GPU, while interfacing with external MBD tools (MuJoCo SI units) and Kratos Multiphysics `10.4.4`. Floating-point precision loss (FP32) or silent unit mismatches corrupt stiffness conditioning, eigenfrequencies, and adjoint gradients.

## Decision
1. **Locked Internal Unit System**: All internal solvers operate exclusively in `mm - N - s - MPa - tonne`. User densities in `kg/m³` are automatically converted (`× 1e-12 tonne/mm³`) via `MaterialConfig`, and MuJoCo SI CSV logs are converted at the ingestion boundary (`input_units="mujoco_si"`).
2. **Strict FP64 Default**: 1D C-HiDeNN basis assembly, non-negative HALS CP decomposition, eigenproblem solves, linear solves, Newmark-$\beta$ / adjoint reverse loops, and `NLopt` / `IPOPT` sensitivity exchange use `np.float64` / `wp.float64` / `jax_enable_x64=True`.
3. **Dual CPU/CUDA Paths Preserved**: Runtime device switching (`"cpu" | "cuda" | "auto"`) falls back automatically to CPU when no CUDA driver is present without stripping GPU kernels. GPU-only tests are isolated under `@pytest.mark.cuda`.

## Consequences
- Every unit and integration test executes deterministically on CPU-only Windows hosts (`uv run pytest -m "not cuda"`).
- Central finite-difference gradient checks consistently achieve relative errors `< 1e-5`.
- Moving to a CUDA workstation requires zero code changes to validate GPU parity.
