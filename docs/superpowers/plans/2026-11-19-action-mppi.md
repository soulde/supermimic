# Action MPPI Implementation Plan

> Execute inline with tests first; follow verification-before-completion.

**Goal:** optional TD-MPC2-style action-space planning in collection and playback.
**Spec:** docs/superpowers/specs/2026-11-19-action-mppi-design.md
**Architecture:** generic MPPI search + chunked world-model rollout adapter + runner/playback integration.
**Tech Stack:** existing PyTorch, TensorDict, tyro; no new dependencies.

## Constraints and review focus
No real training/GPU job. Preserve default actor path and FSQ. Verify candidate/task row layout, per-env warm starts/reset, correct pre-step reward and survival, terminal V, bounded memory, model/normalizer isolation and critic checkpoint availability.

- [x] Add synthetic failing tests for MPPI quadratic improvement, bounds, invalid scores, resets, config validation/roundtrip and rollout scoring.
- [x] Implement planning/mppi.py search with validated MPPICfg; no environment-specific logic.
- [x] Implement planning/world_model_rollout.py adapter; add explicit-state env reset and task-specific actor forward for priors.
- [x] Connect optional planner to runner real collection with warmup, exact history and per-env task ids; load critic for playback and reset controller at episode/task boundaries.
- [x] Add user-facing CLI examples and document V-vs-Q adaptation, action units and actor-only ONNX; run full pytest/Ruff and independent review.

## Verification record
- Search/rollout/playback missing-feature tests failed before their implementations.
- Quadratic action optimization, bounds, per-env warm starts/reset, invalid-value fallback, task-preserving chunked priors, survival/value scoring, module mode preservation, collection warmup and CLI/checkpoint behavior are covered.
- Full headless CPU suite: 308 passed; one preexisting PyTorch TF32 deprecation warning.
- Ruff check on src/ and planning tests: passed. Formatting checks on touched planning/model/env/runner/viewer files: passed. git diff --check: passed.
- Independent read-only review found no actionable problems.
- No real simulation/training or GPU planning benchmark was run. Original checkout remains clean; feature work remains uncommitted on feat/encoder-fsq.
