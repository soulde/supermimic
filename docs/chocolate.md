# Chocolate motion tracking

Changes live on `develop`. Available tasks:

- `SuperMimic-GenCoord-Chocolate`
- `SuperMimic-MaxCoord-Chocolate`

Both use the existing Chocolate MJCF, 23 position actions, 12 tracking bodies,
the `torso_link` root, 200 Hz physics and 50 Hz control. Gains and neutral pose
come directly from Chocolate's `amp_go2-main` configuration; action scale is 0.5.
Model inertia and armature are preserved; effort limits come from its URDF.
Asset provenance is in `src/supermimic/assets/chocolate/robot.json`.

## Motion data

`data/chocolate/rgmt_lafan1_flat/` contains the unmodified selected RGMT files.
The selection manifest records 29 retained clips and 19 excluded clips. This is
a conservative category filter, not a frame-by-frame visual audit.

Generate training files in a **new** directory:

```bash
uv run python -m supermimic.scripts.convert_chocolate_motions \
  data/chocolate/rgmt_lafan1_flat \
  data/chocolate/rgmt_lafan1_flat/root_state
```

Conversion validates 50 Hz, names, shapes, finite values and unit wxyz quaternions;
extracts torso pose/twist; and orders joint columns by the MJCF. It refuses an
existing destination. Output hashes and source hashes are recorded in the new
`manifest.json`. NPZ files are local data and ignored by Git.

Chocolate tasks default to `root_state/*.npz`, without downloading the G1 W&B
motion. Override with `--motion-file '<glob>'`, or set
`SUPERMIMIC_CHOCOLATE_MOTIONS` before importing tasks. W&B experiment logging
still uses the existing runner's configuration.

## Development and execution

Standard setup requires the sibling `../mjlab_research` checkout described in the
root README. Plain `~/mjlab` lacks the research motion loader/FK interfaces.
The local validation setup uses `.deps/mjlab_research` at commit `6ea3e57` and a
repository `.venv`; it reuses the existing MJLab site's PyTorch dependencies
without changing that environment. This validation setup is not a full
`uv sync` of the lockfile (PyTorch is 2.9.0 rather than the declared 2.14 floor).

Tests in that setup:

```bash
source .venv/bin/activate
MUJOCO_GL=disable python -m pytest -q
```

For a fully synced setup, use `uv run` as usual. Example training invocation
(not started by this change):

```bash
uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-Chocolate \
  --num-envs 256 --runner.run-name chocolate_gencoord_<unique_name>
```

Before formal training, check GPU ownership, memory and Pueue, run a GPU smoke
test, and submit through Pueue with explicit directory/environment and a unique
run name. No formal training or GPU training validation has been performed.

## Validation

Both representations passed CPU environment reset/step checks, small actor and
world-model forward/backward passes, and world-model checkpoint round trips.
Tests cover conversion failures, refusing output overwrites, controller fidelity,
task defaults and analytic IK recovery of all joints.
The complete suite passed 232 tests; Ruff lint/format checks passed. Wheel and
source distribution builds passed, and the model compiled from the extracted
wheel with all 20 meshes present.

All 29 clips contain 291,103 frames (97.03 minutes). Seven sampled frames per clip
were compared against MJCF FK for the tracked bodies: maximum position error
`5.98e-7 m` and quaternion absolute-dot error `2.66e-7`. The source data's fixed
camera transform differs from the current MJCF; that frame is not tracked.

## Local checkpoint playback

For offline runs, place the original serialized training config in
`run_config.json` next to `actor.pt` and `world_model.pt`. Defaults are not used
to guess an architecture. Then run:

```bash
source .venv/bin/activate
python src/supermimic/scripts/play.py SuperMimic-GenCoord-Chocolate \
  --checkpoint-dir logs/playback/chocolate_latest_20261119_0916 \
  --motion-file 'data/chocolate/rgmt_lafan1_flat/root_state/*.npz' \
  --viewer viser --host 127.0.0.1 --port 8080
```

Open <http://127.0.0.1:8080>; use **Motion Clip** to select a clip. For this
motion-only training run, keep **Task** set to `motion` (the velocity encoder
has not been trained). `--wandb-path` still supports online runs and cannot
be combined with `--checkpoint-dir`.

## Locomotion data update — 2026-11-19

New task defaults use `data/chocolate/locomotion_v2_20261119/root_state/*.npz`.
This preserves all 29 original clips and adds 11 missing LaFAN walks, 3 missing
LaFAN runs, and 13 ordinary KIT gait clips. Total: 56 clips, 463,128 frames,
154.38 minutes. The old set remains available at its original path.

See the new dataset's README, manifest and validation report for exclusions,
source hashes, the short KIT clip, and the distinction between model compatibility
and visually/dynamically validated gait quality. The training subset contains
31 locomotion clips; their frame fraction increased from 18.08% to 48.51%.
Return-adaptive sampling is unchanged, so this fraction is not a guaranteed
sampling probability. Existing checkpoints need additional training to benefit.

A future fresh-run wrapper naming the new source is
`scripts/pueue/chocolate_gencoord_train_locomotion_v2.sh`. No training was restarted
as part of this data update. The original run's wrapper and playback snapshot
keep their original sources for reproducibility.
