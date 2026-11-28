# Reward Model Implementation Plan

> Execute inline with test-driven-development and verification-before-completion.

**Goal:** optional differentiable R(s,a) supervised by real simulator rewards.
**Spec:** docs/superpowers/specs/2026-11-19-reward-model-design.md
**Architecture:** independent normalized scalar MLP; optional learner shares WM replay samples. Enabled path replaces only imagined analytic rewards.
**Tech Stack:** existing PyTorch/TensorDict/tyro; no dependencies.

## Global constraints
- Preserve disabled behavior and replay schema; default off.
- Hidden dimensions inherit critic unless explicitly overridden.
- Learn pre-step (s,a)->same-step reward, including terminal transitions.
- No GPU training, dataset downloads or original-worktree changes.

## Review focus
Temporal alignment; goal reconstruction; frozen reward weights with differentiable inputs; CUDA graph state; checkpoint configuration consistency.

## Tasks
- [x] Tests first: new tests/test_reward_model.py for model, config, replay, env, learner and checkpoint contracts; run to observe missing feature failures.
- [x] models.py: RewardModelCfg, reward_model_state helper, normalized RewardModel; runner constructs optional model and checkpoints it.
- [x] learners/reward_model_learner.py: MSE fitting from detached replay inputs, real normalization updates, separate optimizer and captured update.
- [x] runner stores scalar reward when enabled and trains RM on WM replay batches. WM env uses pre-step state; policy freezes RM and tracks graph buffers.
- [x] Documentation, focused/full pytest, Ruff and final diff review.

## Completion record
- New missing-feature test failed before implementation (RewardModel absent).
- Synthetic supervised regression fit, pre-step labels including terminal transitions, gradient isolation, enabled/disabled and checkpoint paths pass.
- JSON optional-tuple roundtrip regression failed before extending config coercion; passes after fix.
- Final command: MUJOCO_GL=disable WANDB_CACHE_DIR=/tmp/supermimic-fsq-wandb-cache PYTHONPATH=src /home/jvwei/supermimic/.venv/bin/python -m pytest -q -p no:cacheprovider => 278 passed, 1 existing TF32 deprecation warning.
- Ruff lint/format and git diff --check pass. Independent read-only review found no actionable problems.
- No real simulator training or CUDA execution was performed; original checkout stays clean. Changes remain uncommitted in feat/encoder-fsq.
