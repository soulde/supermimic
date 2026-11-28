"""MPPI rollout scoring, task routing, mode isolation and resource bounds."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.planning.mppi import MPPICfg
from supermimic.planning.world_model_rollout import WorldModelRollout
from tests.conftest import make_actor_obs
from tests.test_multi_encoder_ae import _make_actor
from tests.test_multi_task_world_model_env import _make_env


def test_explicit_task_forward_preserves_original_slot_routing_and_aux_cache():
  actor = _make_actor().eval()
  obs = make_actor_obs(8)
  actor(obs)
  saved = actor.auxiliary_loss()
  for name in ("motion", "velocity"):
    result = actor.forward_for_task(obs, name)
    goal = actor.goal_normalizers[name](obs[f"goal_{name}"])
    z = actor.quantizer(actor.encoders[name](goal))
    expected = actor.decoder(
      torch.cat([z, actor.obs_normalizer(obs["history"]).flatten(1)], -1)
    )
    torch.testing.assert_close(result, expected)
  assert actor.auxiliary_loss() is saved
  assert actor.slot_ranges(8) == [(0, 4), (4, 8)]


def test_planning_reset_keeps_exact_history_and_initial_state():
  env = _make_env(history_length=3)
  obs = env.reset()
  start = TensorDict(
    {
      "rep_state": env.rep_state.clone(),
      "aux_state": env.aux_state.clone(),
      "sim_ctx": env.sim_ctx,
      "prev_action": env.last_actions,
      "motion_time": env.motion_times,
      "history": obs["history"] + 0.2,
    },
    [env.num_envs],
  )
  reset_obs = env.reset_from_state(start)
  torch.testing.assert_close(reset_obs["history"], start["history"])
  torch.testing.assert_close(env.rep_state, start["rep_state"])


class TinyEnv:
  num_actions = 1
  max_step_reward = float("inf")

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.representation = nn.Linear(1, 1)
    self.reward_model = None
    self.max_batch = 0

  def reset_from_state(self, start):
    self.state = start["rep_state"]
    self.max_batch = max(self.max_batch, len(start))
    return self.obs()

  def step(self, action):
    self.state = self.state + action
    return self.obs(), action[:, 0], torch.full((len(action),), 0.5), {}

  def obs(self):
    return TensorDict(
      {
        "history": self.state[:, None],
        "critic": self.state,
        "goal_motion": torch.zeros_like(self.state),
        "goal_velocity": torch.zeros_like(self.state),
      },
      [len(self.state)],
    )


class TaskActor(nn.Module):
  task_specs = [SimpleNamespace(name="motion"), SimpleNamespace(name="velocity")]

  def __init__(self):
    super().__init__()
    self.linear = nn.Linear(1, 1)
    self.linear.eval()  # nonuniform child mode must be restored exactly
    self.seen_training = []

  def forward_for_task(self, obs, task):
    self.seen_training.append(self.training)
    return torch.full_like(obs["critic"], 0.4 if task == "motion" else -0.4)


def starts():
  return TensorDict(
    {
      "rep_state": torch.zeros(2, 1),
      "task_id": torch.tensor([0, 1]),
      "goal_velocity": torch.ones(2, 1),
    },
    [2],
  )


def cfg(**kwargs):
  return MPPICfg(
    num_samples=4,
    num_elites=2,
    num_pi_trajs=1,
    horizon=2,
    rollout_batch_size=2,
    **kwargs,
  )


def test_score_survival_discount_terminal_value_and_chunk_limit():
  env, actor = TinyEnv(), TaskActor()
  critic = nn.Linear(1, 1, bias=False)
  critic.weight.data.fill_(2)
  rollout = WorldModelRollout(env, actor, critic, cfg(), gamma=0.9)
  # r0=1, r1=2, survival=.5,.25; V(s2)=2*3.
  actions = torch.tensor([1.0, 2.0]).view(1, 1, 2, 1).expand(2, 3, -1, -1)
  value = rollout.evaluate(starts(), actions)
  expected = 1 + 0.9 * 0.5 * 2 + 0.9**2 * 0.25 * 6
  torch.testing.assert_close(value, torch.full((2, 3), expected))
  assert env.max_batch <= 2
  assert actor.training and not actor.linear.training
  assert env.dynamics.training and env.representation.training and critic.training
  assert critic.weight.grad is None


def test_policy_priors_follow_each_original_task_even_when_chunked():
  env, actor = TinyEnv(), TaskActor()
  rollout = WorldModelRollout(
    env, actor, None, cfg(use_terminal_value=False), gamma=1.0
  )
  priors = rollout.policy_trajectories(starts(), count=3, horizon=2, policy_std=0)
  torch.testing.assert_close(priors[0], torch.full((3, 2, 1), 0.4))
  torch.testing.assert_close(priors[1], torch.full((3, 2, 1), -0.4))
  assert not any(actor.seen_training)
  assert actor.training and not actor.linear.training
  assert env.max_batch <= 2


def test_terminal_value_requires_a_trained_critic():
  with pytest.raises(ValueError, match="critic"):
    WorldModelRollout(TinyEnv(), TaskActor(), None, cfg(), gamma=0.99)
