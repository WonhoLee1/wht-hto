# ADR-002: HiDeNN + Kratos 10.4.4 Hybrid Architecture and Canonical Solver Naming

- **Status**: Accepted
- **Date**: 2026-12-21

## Context
Low-rank separated tensor-decomposition (`TD`) solvers accelerate high-resolution 3D topology optimization with zero 3D global stiffness assembly, but high-contrast diagonal trusses and localized pin/roller supports can introduce approximation discrepancies. Black-box zero-shot neural networks also risk violating equilibrium or producing disconnected load paths.

## Decision
1. **Canonical Solver Modes**: `DesignProblem.solve()` exposes four standard `solver_mode` names: `"auto"` (`fem_3d` for `n_dof < 25_000`, `hidenn_pcg` above), `"fem_3d"`, `"hidenn_td"` (pure 1D separated PGD-ALS), and `"hidenn_pcg"` (matrix-free 1D operator + `3×3` Block-Jacobi PCG). Legacy aliases `"c_hidenn_td"` and `"hybrid_pgd_pcg"` map automatically, and the normalized name is stored in `result.metadata["effective_solver"]`.
2. **No Standalone Low-Rank or Zero-Shot Certification**: NN/INN surrogates (`INNTDParametricSurrogate`, `WarmStartBank`) serve strictly as warm-start seeds (`rho_0`). Final topologies pass the 26-connected H8 connectivity gate and independent Kratos Multiphysics `10.4.4` verification (`verify_with_kratos()`).
3. **Closed-Loop Auto-Polish**: When `SurrogateGapReport.requires_kratos_polish` triggers (`> 10%` displacement or `f1` discrepancy), `DesignProblem.polish_with_kratos()` invokes warm-started live Kratos `10.4.4` iterations (`run_kratos_polish_step`).

## Consequences
- Users gain matrix-free scalability without sacrificing FEA trustworthiness.
- `S06~S08` benchmarks provide transparent 6-solver comparisons including `kratos_only`.
- Optional `chidenn_p1_finish=True` narrows residual `p=2` convolution discrepancies at thin supports against `p=1` H8 Kratos verification.
