# Repository Guidelines

## Project Structure & Module Organization

SuperMimic is a Python package for humanoid motion tracking using a differentiable world model built on mjlab. Code lives in `src/supermimic/`: `learners/` implements policy and world-model learning, `runners/` coordinates training and export, `envs/` defines environments, `tasks/` holds task specifications and configurations, and `utils/` contains kinematics, rewards, and logging helpers. Executable entry points are in `scripts/`. Tests live in `tests/`, with shared mocks in `tests/conftest.py`. The sibling `../mjlab_research` checkout supplies mjlab and its simulation dependencies.

## Build, Test, and Development Commands

Use Python 3.13 and uv from the repository root:

- `uv sync` installs the package and development dependencies, including editable mjlab from `../mjlab_research`.
- `uv build` builds distribution artifacts using `uv_build`.
- `MUJOCO_GL=disable uv run pytest` runs the test suite headlessly.
- `uv run pytest tests/test_replay_buffer.py` runs a focused test file.
- `uvx ruff@0.15.0 check --diff src/` and `uvx ruff@0.15.0 format --diff src/` reproduce CI style checks.
- `uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 --wandb-path <RUN_PATH>` plays a trained model.

Training starts with `uv run src/supermimic/scripts/train.py <TASK_ID> --runner.run_name <description>`. Supported tasks include `SuperMimic-GenCoord-G1` and `SuperMimic-MaxCoord-G1`.

## Coding Style & Naming Conventions

Use two-space Python indentation, matching the Ruff configuration. Use `snake_case` for functions, variables, and modules; `PascalCase` for classes; and uppercase constants. Preserve type annotations and keep representation-specific logic explicit. Ruff handles formatting, import sorting, and linting; pre-commit runs Ruff checks with fixes and formatting.

## Testing Guidelines

Use pytest with `test_*.py` files and `test_*` functions. Reuse shared mocks for focused tests of tensor shapes, buffer schemas, losses, and reset behavior. Add regression tests for behavioral fixes. No minimum coverage percentage is configured. Run focused tests during development and the full suite before submitting.

## Commit & Pull Request Guidelines

Recent commits use short, imperative subjects such as “Drop the action noise in data collection.” Follow that style. PRs should explain the problem, resulting behavior, relevant task or representation, and validation commands and results. Link related issues; include plots or playback evidence when motion behavior changes.

## Training & Data Safety

Before GPU work, check `nvidia-smi`, `free -h`, and `pueue status`. Use Pueue for formal training with explicit working directory, environment, configuration, and unique output path. Run a minimal smoke test first. Preserve checkpoints, logs, datasets, and existing processes; keep credentials out of code and experiment logs.
