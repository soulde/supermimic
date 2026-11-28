"""Optional learned reward contracts, using only synthetic CPU transitions."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import tyro
from tensordict import TensorDict

from supermimic.learners.policy_learner import BpttPolicyLearner, BpttPolicyLearnerCfg
from supermimic.models import RewardModel, RewardModelCfg, reward_model_state
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import (
  BaseRunner,
  SuperMimicRunnerCfg,
  WorldModel,
  build_reward_model,
)
from tests.test_multi_task_world_model_env import BATCH, _make_env
from tests.test_policy_learner import _DummyActor, _TwoStepEnv


def test_scalar_reward_shape_and_input_gradients():
  model = RewardModel(7, 2, (16, 8)).eval()
  state = torch.randn(3, 4, 7, requires_grad=True)
  action = torch.randn(3, 4, 2, requires_grad=True)
  output = model(state, action)
  assert output.shape == (3, 4)
  output.sum().backward()
  for x in (state, action):
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_state_layout_keeps_goal_context_and_previous_action():
  chunks = [torch.full((2, n), float(i)) for i, n in enumerate([3, 4, 1, 2])]
  torch.testing.assert_close(reward_model_state(*chunks), torch.cat(chunks, -1))


def test_config_cli_roundtrip_and_inherited_size():
  cfg = tyro.cli(
    SuperMimicRunnerCfg,
    args=["--reward-model.enabled", "--reward-model.lr", "0.001"],
  )
  cfg.critic_hidden_dims = (24, 12)
  rebuilt = load_runner_cfg({"runner_cfg": asdict(cfg)})
  assert rebuilt == cfg
  model = build_reward_model(cfg, 10, 6, 2, 3, "cpu")
  assert model is not None
  linears = [m for m in model.mlp if isinstance(m, nn.Linear)]
  assert [m.out_features for m in linears] == [24, 12, 1]
  assert linears[0].in_features == 10 + 6 + 3 + 2 + 2
  cfg.reward_model.hidden_dims = (9,)
  model = build_reward_model(cfg, 10, 6, 2, 3, "cpu")
  assert model.mlp[0].out_features == 9
  cfg.reward_model.enabled = False
  assert build_reward_model(cfg, 10, 6, 2, 3, "cpu") is None


def test_legacy_config_keeps_reward_model_disabled():
  raw = asdict(SuperMimicRunnerCfg())
  del raw["reward_model"]
  assert not load_runner_cfg({"runner_cfg": raw}).reward_model.enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_collection_pairs_pre_step_inputs_with_real_reward(enabled):
  runner = object.__new__(BaseRunner)
  runner.cfg = SuperMimicRunnerCfg(reward_model=RewardModelCfg(enabled=enabled))
  runner.device = "cpu"
  runner._num_actions = 2
  runner._representation = SimpleNamespace(full_state_dim=3, actor_obs_mode="rep_state")
  runner._sim_context = SimpleNamespace(output_dim=1)
  runner.replay_buffer = SimpleNamespace(insert=Mock())
  runner.action_manager = SimpleNamespace(action=torch.full((2, 2), -1.0))
  times = torch.tensor([4, 7])
  reward = torch.tensor([0.2, -0.5])

  def step(action):
    times.add_(1)
    runner.action_manager.action.copy_(action)
    return TensorDict({}, [2]), reward, torch.tensor([False, True]), {}

  runner.env = SimpleNamespace(
    unwrapped=SimpleNamespace(
      command_manager=SimpleNamespace(
        get_term=lambda _: SimpleNamespace(time_steps=times)
      )
    ),
    num_envs=2,
    step=step,
  )
  state = torch.randn(2, 3)
  action = torch.randn(2, 2)
  runner._step_and_store(action, state, extra_fields={"sim_ctx": torch.zeros(2, 1)})
  stored = runner.replay_buffer.insert.call_args.args[0]
  assert ("reward" in runner._buffer_schema()) == enabled
  assert ("reward" in stored.keys()) == enabled
  torch.testing.assert_close(stored["motion_time"], torch.tensor([4, 7]))
  torch.testing.assert_close(stored["prev_action"], torch.full((2, 2), -1.0))
  torch.testing.assert_close(stored["state"], state)
  torch.testing.assert_close(stored["action"], action)
  if enabled:
    torch.testing.assert_close(stored["reward"], reward)
    assert stored["terminated"][1]


class _InputReward(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.tensor(1.0))
    self.inputs = None

  def forward(self, state, action):
    self.inputs = state
    return self.weight * (state.sum(-1) + action.sum(-1))


def test_imagined_reward_reads_pre_step_state_and_action():
  env = _make_env()
  env.reward_model = _InputReward()
  env.reset()
  before = reward_model_state(
    env.rep_state, env._wm_goal_obs, env.sim_ctx, env.last_actions
  )
  action = torch.randn(BATCH, env.num_actions, requires_grad=True)
  _, rewards, _, _ = env.step(action)
  torch.testing.assert_close(env.reward_model.inputs, before)
  torch.testing.assert_close(rewards, before.sum(-1) + action.sum(-1))
  env.representation.compute_wm_reward_from_reference.assert_not_called()
  rewards.sum().backward()
  torch.testing.assert_close(action.grad, torch.ones_like(action))


def test_disabled_env_keeps_analytic_reward():
  env = _make_env()
  env.reset()
  _, reward, _, _ = env.step(torch.zeros(BATCH, env.num_actions))
  env.representation.compute_wm_reward_from_reference.assert_called_once()
  assert reward.shape == (BATCH,)


def test_policy_freezes_reward_weights_but_preserves_action_gradient():
  class Env(_TwoStepEnv):
    def __init__(self):
      super().__init__()
      self.reward_model = _InputReward()

    def step(self, actions):
      obs, _, done, extras = super().step(actions)
      return obs, self.reward_model(torch.zeros_like(actions), actions), done, extras

    def _obs(self):
      obs = super()._obs()
      obs["actor"] = torch.ones_like(obs["actor"])
      return obs

  env = Env()
  actor = _DummyActor()
  learner = BpttPolicyLearner(actor, env, BpttPolicyLearnerCfg(horizon=2))
  original = env.reward_model.weight.detach().clone()
  learner.update()
  assert not env.reward_model.weight.requires_grad
  assert env.reward_model.weight.grad is None
  assert actor.weight.item() > 0
  torch.testing.assert_close(env.reward_model.weight, original)
  assert any(t is env.reward_model.weight for t in learner._graph_state())


def test_reward_checkpoint_roundtrip_and_missing_weights():
  def wm(enabled):
    return WorldModel(
      representation=nn.Identity(),
      dynamics=nn.Linear(2, 2),
      sim_context=nn.Linear(1, 1),
      num_goals=3,
      num_actions=2,
      reward_model=RewardModel(5, 2, (8,)) if enabled else None,
    )

  source, target = wm(True), wm(True)
  bundle = source.bundle()
  assert "reward_model" in bundle
  target.load_bundle(bundle)
  x, a = torch.randn(4, 5), torch.randn(4, 2)
  torch.testing.assert_close(source.reward_model(x, a), target.reward_model(x, a))
  with pytest.raises(ValueError, match="reward_model"):
    target.load_bundle(wm(False).bundle())
  wm(False).load_bundle(bundle)


def test_supervised_fit_uses_matching_transition_and_restores_trainability():
  from supermimic.learners.reward_model_learner import RewardModelLearner

  torch.manual_seed(12)
  model = RewardModel(8, 1, (16,))
  model.requires_grad_(False)
  rep = SimpleNamespace(
    represent=lambda x: x[..., :2],
    extract_aux_state=lambda x: x,
    compute_wm_goal=lambda motion, time, aux: (
      time[:, None].float() + aux[:, :1],
      None,
    ),
  )
  # State width = rep 2 + goal 1 + context 4 + previous action 1.
  batch = TensorDict(
    {
      "state": torch.randn(4, 3, 2),
      "action": torch.randn(4, 3, 1),
      "prev_action": torch.randn(4, 3, 1),
      "sim_ctx": torch.randn(4, 3, 4),
      "motion_time": torch.arange(12).view(4, 3),
      "reward": torch.linspace(-0.3, 0.3, 12).view(4, 3),
    },
    [4, 3],
  )
  learner = RewardModelLearner(model, rep, object(), RewardModelCfg(lr=0.01))
  inputs = learner.prepare_batch(batch)
  expected = torch.cat(
    [
      batch["state"],
      (batch["motion_time"].float() + batch["state"][..., 0]).unsqueeze(-1),
      batch["sim_ctx"],
      batch["prev_action"],
    ],
    -1,
  )
  torch.testing.assert_close(inputs["reward_state"], expected)
  torch.testing.assert_close(inputs["reward"], batch["reward"])
  first = learner.update([batch])["Loss/reward"].item()
  for _ in range(50):
    last = learner.update([batch])["Loss/reward"].item()
  assert last < first * 0.1
  assert all(p.requires_grad for p in model.parameters())
  assert all(torch.isfinite(p).all() for p in model.parameters())


def test_custom_reward_architecture_survives_json_roundtrip():
  import json

  cfg = SuperMimicRunnerCfg(
    reward_model=RewardModelCfg(enabled=True, hidden_dims=(48, 24), lr=0.001)
  )
  raw = json.loads(json.dumps({"runner_cfg": asdict(cfg)}))
  assert load_runner_cfg(raw) == cfg


def test_custom_reward_architecture_cli():
  cfg = tyro.cli(
    SuperMimicRunnerCfg,
    args=["--reward-model.enabled", "--reward-model.hidden-dims", "48", "24"],
  )
  assert cfg.reward_model.hidden_dims == (48, 24)


def test_reward_batch_inputs_do_not_retain_supervised_gradients():
  from supermimic.learners.reward_model_learner import RewardModelLearner

  model = RewardModel(5, 1, (8,))
  rep = SimpleNamespace(
    represent=lambda x: x,
    extract_aux_state=lambda x: x,
    compute_wm_goal=lambda motion, time, aux: (time[:, None].float(), None),
  )
  learner = RewardModelLearner(model, rep, None, RewardModelCfg())
  full_state = torch.randn(2, 3, 2, requires_grad=True)
  batch = TensorDict(
    {
      "state": full_state,
      "action": torch.randn(2, 3, 1),
      "prev_action": torch.randn(2, 3, 1),
      "sim_ctx": torch.zeros(2, 3, 1),
      "motion_time": torch.zeros(2, 3, dtype=torch.long),
      "reward": torch.ones(2, 3),
    },
    [2, 3],
  )
  learner.update([batch])
  assert full_state.grad is None
