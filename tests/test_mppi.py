"""Action MPPI on small synthetic control problems, without simulation/GPU."""

import json
from dataclasses import asdict

import pytest
import torch
from tensordict import TensorDict

from supermimic.planning.mppi import MPPICfg, MPPIPlanner
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


class QuadraticRollout:
  def policy_trajectories(self, start, count, horizon, policy_std):
    return torch.zeros(len(start), count, horizon, 1)

  def evaluate(self, start, actions):
    target = start["target"][:, None, None, :]
    return -(actions - target).square().sum((-1, -2))


def starts(targets):
  return TensorDict(
    {"target": torch.tensor(targets).float().unsqueeze(-1)}, [len(targets)]
  )


def test_planning_improves_actions_and_respects_bounds():
  torch.manual_seed(9)
  cfg = MPPICfg(
    horizon=3,
    num_samples=128,
    num_elites=16,
    num_pi_trajs=4,
    iterations=4,
    temperature=10.0,
    env_batch_size=1,
  )
  planner = MPPIPlanner(QuadraticRollout(), cfg, num_actions=1)
  action = planner.plan(starts([0.7, -0.6]))
  torch.testing.assert_close(action[:, 0], torch.tensor([0.7, -0.6]), atol=0.15, rtol=0)
  assert action.abs().max() <= 1
  assert not action.requires_grad


def test_warmstart_shifts_and_reset_is_per_environment():
  cfg = MPPICfg(horizon=3, num_samples=4, num_elites=2, num_pi_trajs=0, iterations=1)
  planner = MPPIPlanner(QuadraticRollout(), cfg, num_actions=1)
  planner.plan(starts([0.2, -0.4]))
  saved = planner._prev_mean.clone()
  planner.reset(torch.tensor([True, False]))
  shifted = planner._initial_mean(2, torch.device("cpu"), torch.float32)
  torch.testing.assert_close(shifted[0], torch.zeros_like(shifted[0]))
  torch.testing.assert_close(shifted[1, :-1], saved[1, 1:])
  assert shifted[1, -1].item() == 0


def test_all_invalid_scores_fall_back_to_actor_and_clear_warm_start():
  class Invalid(QuadraticRollout):
    def evaluate(self, start, actions):
      return torch.full(actions.shape[:2], float("nan"))

    def policy_trajectories(self, start, count, horizon, policy_std):
      return torch.full((len(start), count, horizon, 1), 0.3)

  cfg = MPPICfg(num_samples=8, num_elites=2, num_pi_trajs=0, iterations=2)
  planner = MPPIPlanner(Invalid(), cfg, num_actions=1)
  torch.testing.assert_close(planner.plan(starts([0.5, -0.5])), torch.full((2, 1), 0.3))
  assert torch.isfinite(planner._prev_mean).all()
  assert not planner._valid.any()


def test_nonfinite_scores_do_not_beat_negative_valid_scores():
  class Mixed(QuadraticRollout):
    def evaluate(self, start, actions):
      values = super().evaluate(start, actions)
      values[:, 1:] = float("nan")
      return values

    def policy_trajectories(self, start, count, horizon, policy_std):
      return torch.full((len(start), count, horizon, 1), 0.4)

  cfg = MPPICfg(num_samples=4, num_elites=2, num_pi_trajs=1, iterations=1)
  planner = MPPIPlanner(Mixed(), cfg, num_actions=1)
  torch.testing.assert_close(planner.plan(starts([0.6])), torch.full((1, 1), 0.4))


@pytest.mark.parametrize(
  "kwargs",
  [
    {"horizon": 0},
    {"iterations": 0},
    {"num_samples": 0},
    {"num_elites": 513},
    {"num_pi_trajs": 513},
    {"num_pi_trajs": -1},
    {"temperature": 0.0},
    {"min_std": -1.0},
    {"min_std": 3.0},
    {"action_min": 2.0},
    {"gamma": 1.1},
    {"rollout_batch_size": 0},
    {"env_batch_size": 0},
    {"warmup_steps": -1},
    {"max_std": float("nan")},
  ],
)
def test_invalid_config(kwargs):
  with pytest.raises(ValueError):
    MPPICfg(**kwargs)


def test_mppi_config_roundtrip_and_legacy_default():
  cfg = SuperMimicRunnerCfg(mppi=MPPICfg(enabled=True, horizon=5, num_samples=128))
  raw = json.loads(json.dumps({"runner_cfg": asdict(cfg)}))
  assert load_runner_cfg(raw) == cfg
  del raw["runner_cfg"]["mppi"]
  assert not load_runner_cfg(raw).mppi.enabled


def test_collection_uses_planner_only_after_model_update_and_warmup():
  from types import SimpleNamespace
  from unittest.mock import Mock

  from supermimic.runners.supermimic_runner import SuperMimicRunner

  runner = object.__new__(SuperMimicRunner)
  runner.cfg = SuperMimicRunnerCfg(mppi=MPPICfg(enabled=True, warmup_steps=2))
  runner.policy_learner = SimpleNamespace(actor=Mock(return_value=torch.ones(2, 1)))
  runner.planner = SimpleNamespace(plan=Mock(return_value=torch.full((2, 1), 0.2)))
  runner._model_updates = 0
  runner._collection_steps = 2
  runner._collection_task_ids = torch.tensor([0, 1])
  runner.action_manager = SimpleNamespace(action=torch.full((2, 1), -0.1))
  obs = TensorDict(
    {"history": torch.zeros(2, 1, 1), "goal_velocity": torch.ones(2, 3)}, [2]
  )
  state, aux = torch.zeros(2, 1), torch.zeros(2, 7)
  args = (obs, state, aux, torch.tensor([4, 8]), torch.zeros(2, 1))
  torch.testing.assert_close(runner._collection_actions(*args), torch.ones(2, 1))
  runner._model_updates = 1
  runner._collection_steps = 1
  torch.testing.assert_close(runner._collection_actions(*args), torch.ones(2, 1))
  runner._collection_steps = 2
  torch.testing.assert_close(runner._collection_actions(*args), torch.full((2, 1), 0.2))
  start = runner.planner.plan.call_args.args[0]
  torch.testing.assert_close(start["prev_action"], runner.action_manager.action)
  torch.testing.assert_close(start["history"], obs["history"])
  torch.testing.assert_close(start["task_id"], torch.tensor([0, 1]))


def test_mppi_cli_controls_match_documented_flags():
  import tyro

  cfg = tyro.cli(
    SuperMimicRunnerCfg,
    args=[
      "--mppi.enabled",
      "--mppi.horizon",
      "5",
      "--mppi.no-use-terminal-value",
    ],
  )
  assert cfg.mppi.enabled and cfg.mppi.horizon == 5
  assert not cfg.mppi.use_terminal_value
