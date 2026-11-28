# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation
- `SuperMimic-GenCoord-Chocolate` — Chocolate with generalized coordinates
- `SuperMimic-MaxCoord-Chocolate` — Chocolate with maximal coordinates
- `SuperMimic-GenCoord-DR02` — DR02 Pro with generalized coordinates
- `SuperMimic-MaxCoord-DR02` — DR02 Pro with maximal coordinates

See [Chocolate setup and local motion data](docs/chocolate.md) for model sources,
motion conversion, controller settings, and validation details.
See [DR02 setup and official data adapters](docs/dr02.md) for the Deep Robotics
reference model, data formats and validation scope.

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).

### Encoder FSQ configuration

Goal encoder outputs use FSQ before concatenation with the unchanged state
input to the shared decoder. Defaults: 32 latent dimensions, 32 levels per
scalar. The continuous latent BC objective is unchanged.

```bash
# Change quantization granularity (latent width remains independent).
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.latent-dim 32 --runner.fsq.levels 32
# Disable quantization and use the original tanh latent.
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.fsq.no-enabled
```

`runner.fsq` is serialized with the other runner/network configuration and
restored for playback/export. Configurations predating FSQ keep the original
continuous latent; the initial flat `fsq_levels` field is also accepted on load.

### Optional reward model

The reward model learns `r_t = R(s_t, a_t)` from real simulator rewards, with
`s_t = [rep_state_t, tracking_goal_t, sim_ctx_t, previous_action_t]`. It replaces
only rewards in imagined rollouts. Real collection rewards and termination rules
stay unchanged. The model outputs the original dt-scaled single-step reward.

| Configuration | Default | Meaning |
| --- | --- | --- |
| `runner.reward_model.enabled` | `False` | Use learned rewards instead of analytic rollout rewards |
| `runner.reward_model.hidden_dims` | `None` | Inherit `runner.critic_hidden_dims` (default `(256, 128)`), or supply an independent size |
| `runner.reward_model.lr` | `2e-4` | Supervised reward-model learning rate |

```bash
# Learned reward with the same hidden layers as the critic.
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.reward-model.enabled
# Override the reward model's network and learning rate independently.
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.reward-model.enabled --runner.reward-model.hidden-dims 256 128 --runner.reward-model.lr 0.0002
# Analytic reward baseline (also the default).
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.reward-model.no-enabled
```

Reward fitting shares the world model's real replay batches and logs MSE as
`Loss/reward`. Only one extra scalar reward is stored per replay transition;
tracking goals are reconstructed from the saved state and motion frame. During
policy optimization the reward weights are frozen, while input gradients remain
available to BPTT. The model and its normalization buffers are saved inside
`world_model.pt`; its configuration is saved with the runner configuration.
Older configurations keep reward modeling disabled. Warm-starting old dynamics
in a new reward-enabled run initializes a fresh reward model with a warning;
loading a reward-enabled checkpoint for playback requires its reward weights.

### Optional action-space MPPI

MPPI searches future **joint actions**, after the decoder, using the existing
world model and configured reward path. It follows the elite-weighted Gaussian
search, policy priors and receding-horizon warm start from
[TD-MPC2's official planner](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py).
The terminal estimate uses this project's **V(s)** critic rather than TD-MPC2's
Q ensemble. Actor/critic training and FSQ remain unchanged.

| `runner.mppi` field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `False` | Plan real collection/playback actions; otherwise use the actor |
| `horizon` | `3` | Planned control steps |
| `iterations` | `6` | Elite distribution updates per plan |
| `num_samples` | `512` | Total candidate action sequences per environment |
| `num_elites` | `64` | Highest-return candidates used for refitting |
| `num_pi_trajs` | `24` | Candidates supplied by actor rollouts |
| `temperature` | `0.5` | Multiplier on centered elite returns before softmax |
| `min_std`, `max_std` | `0.05`, `2.0` | Sampling standard-deviation bounds |
| `policy_std` | `0.05` | Noise for deterministic-actor priors; first prior has none |
| `action_min`, `action_max` | `-1.0`, `1.0` | Raw action bounds before joint command scale/offset |
| `gamma` | `None` | Inherit `runner.policy.gamma`, or override |
| `use_terminal_value` | `True` | Bootstrap V at the horizon; requires actor-critic |
| `env_batch_size` | `8` | Real environments planned in one group |
| `rollout_batch_size` | `1024` | Maximum simultaneous world-model trajectories |
| `warmup_steps` | `100` | Collection steps before planning; also requires one WM update |

```bash
# Learned rewards + action MPPI for data collection.
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.reward-model.enabled --runner.mppi.enabled
# Smaller search for a comparison experiment.
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --runner.mppi.enabled --runner.mppi.num-samples 128 --runner.mppi.num-elites 16 --runner.mppi.num-pi-trajs 8
# Playback: follow the saved planner configuration, or override its switch.
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 --wandb-path ENTITY/PROJECT/RUN --mppi True
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 --wandb-path ENTITY/PROJECT/RUN --mppi False
```

BPTT runs without a critic must set `--runner.mppi.no-use-terminal-value`.
Playback with terminal value requires the saved `critic.pt`. Planning scores
include the current transition reward before applying its soft termination
probability to later rewards/value. Both task routing and sensor history are
preserved when candidate trajectories are expanded/chunked. Warm starts reset
per done environment and on viewer task/reset changes. Fully invalid searches
fall back to a bounded actor action. Training samples an elite and adds exploration
noise; playback executes the best elite's first action.

MPPI is a Python world-model controller; exported actor ONNX files remain
actor-only. Planning can substantially increase collection/playback time,
especially with thousands of environments; chunk sizes limit simultaneous
rollout memory, not total planning work. No real-time rate is guaranteed.
