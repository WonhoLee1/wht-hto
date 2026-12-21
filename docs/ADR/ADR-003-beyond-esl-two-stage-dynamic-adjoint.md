# ADR-003: Beyond-ESL Two-Stage Dynamic Adjoint Strategy

- **Status**: Accepted
- **Date**: 2026-12-21

## Context
Classical Equivalent Static Loads (ESLM) fix `f_ESL` while computing static sensitivities, omitting `∂ü/∂ρ`, damping, and resonance-shift derivatives (Stolpe 2014, 2018). Conversely, unconstrained pure dynamic adjoint optimization near resonance can exploit `Dynamic Isolation` by disconnecting load paths to drop `f1` below excitation frequency, and full 3D direct transient adjoints carry high memory/compute cost on large grids.

## Decision
1. **Two-Stage Hybrid Workflow (`dynamic_method="esl" | "modal_adjoint" | "direct_adjoint"`)**:
   - **Stage 1 (`Outer ESL`)**: Rapidly discovers a connected global load-bearing topology (`55%` of iteration budget when `two_stage_esl_warmstart=True`).
   - **Stage 2 (`Modal Transient Adjoint`)**: Refines the topology with exact discrete FP64 Newmark-$\beta$ reverse sensitivities (`analytic` / `jax.lax.scan` / `warp wp.Tape()`), 18-basis Mode-Acceleration correction, COM-shift inertia adjoints, and Daleckii-Krein pairwise repeated-eigenvalue regularization.
2. **Exact Baselines & Long-Horizon Compression**:
   - **Phase 5B (`Direct Transient Adjoint`)** provides zero-truncation verification using optimal Griewank-Walther `revolve_schedule` binomial checkpointing.
   - **Phase 5C (`Space-Time PGD / Time-Slab PGD`)** eliminates full 4D storage (`20.2×` compression at `10,001` steps) via zero-3D-assembly separated modes.
3. **Mandatory Resonance Guardrail**: Near-resonance dynamic optimizations must enforce `min_freq_hz >= 1.2 * f_exc` to prevent artificial dynamic isolation.

## Consequences
- `D05` Kratos `10.4.4` Bossak verification demonstrates consistent improvements over Outer ESL alone (near-resonance `U_mean +1.51%`, `U_peak +2.03%`, `f1 +2.54 Hz`, `P99 +0.47%`).
- `NLopt (LD_CCSAQ/LD_MMA)` is auto-promoted whenever `dynamic_method != "esl"` because exact dynamic sensitivities contain mixed signs.
