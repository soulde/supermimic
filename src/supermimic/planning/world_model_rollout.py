"""Chunked MPPI scoring and actor priors on an independent imagination env."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.planning.mppi import MPPICfg

if TYPE_CHECKING:
  import torch.nn as nn

  from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
  from supermimic.models import MultiEncoderAE


def _repeat_start(start: TensorDict, count: int) -> TensorDict:
  return TensorDict(
    {key: value.repeat_interleave(count, dim=0) for key, value in start.items()},
    batch_size=[len(start) * count],
  )


class WorldModelRollout:
  """Use existing reward/termination and V(s), without modifying the learner env."""

  def __init__(
    self,
    env: MultiTaskWorldModelEnv,
    actor: MultiEncoderAE,
    critic: nn.Module | None,
    cfg: MPPICfg,
    gamma: float,
  ):
    if cfg.use_terminal_value and critic is None:
      raise ValueError(
        "MPPI terminal value requires a trained critic; disable use_terminal_value for BPTT"
      )
    self.env = env
    self.actor = actor
    self.critic = critic
    self.cfg = cfg
    self.gamma = gamma
    self._value_max = env.max_step_reward / (1 - gamma) if gamma < 1 else float("inf")

  @contextmanager
  def _evaluation_mode(self):
    modules = [self.actor, self.env.dynamics, self.env.representation]
    if self.env.reward_model is not None:
      modules.append(self.env.reward_model)
    if self.critic is not None:
      modules.append(self.critic)
    modes = {
      submodule: submodule.training for root in modules for submodule in root.modules()
    }
    for module in modules:
      module.eval()
    try:
      yield
    finally:
      # Preserve mixed modes, including normalizers deliberately in eval mode.
      for module, training in modes.items():
        module.training = training

  def _policy(self, obs: TensorDict, start: TensorDict) -> torch.Tensor:
    actions = obs["history"].new_empty(len(start), self.env.num_actions)
    for task_id, spec in enumerate(self.actor.task_specs):
      indices = (start["task_id"] == task_id).nonzero().flatten()
      if indices.numel() == 0:
        continue
      task_obs = obs[indices]
      key = f"goal_{spec.name}"
      # Preserve user/current velocity commands over the planning horizon;
      # motion goals are recomputed relative to each predicted root state.
      if spec.name != "motion" and key in start.keys():
        task_obs[key] = start[key][indices]
      actions[indices] = self.actor.forward_for_task(task_obs, spec.name)
    return actions

  @torch.no_grad()
  def policy_trajectories(
    self, start: TensorDict, count: int, horizon: int, policy_std: float
  ) -> torch.Tensor:
    repeated = _repeat_start(start, count)
    trajectories = []
    with self._evaluation_mode():
      for lo in range(0, len(repeated), self.cfg.rollout_batch_size):
        hi = min(lo + self.cfg.rollout_batch_size, len(repeated))
        chunk = repeated[lo:hi]
        obs = self.env.reset_from_state(chunk)
        steps = []
        # First prior per original env is deterministic, others get actor noise.
        noisy = (
          torch.arange(lo, hi, device=chunk["task_id"].device) % count != 0
        ).unsqueeze(-1)
        for _ in range(horizon):
          action = self._policy(obs, chunk)
          if policy_std > 0:
            action = action + policy_std * torch.randn_like(action) * noisy
          action = action.nan_to_num(0.0).clamp(
            self.cfg.action_min, self.cfg.action_max
          )
          steps.append(action)
          obs, _, _, _ = self.env.step(action)
        trajectories.append(torch.stack(steps, dim=1))
    return torch.cat(trajectories).reshape(
      len(start), count, horizon, self.env.num_actions
    )

  @torch.no_grad()
  def evaluate(self, start: TensorDict, actions: torch.Tensor) -> torch.Tensor:
    batch, samples, horizon, _ = actions.shape
    repeated = _repeat_start(start, samples)
    flat = actions.flatten(0, 1)
    values = []
    with self._evaluation_mode():
      for lo in range(0, len(flat), self.cfg.rollout_batch_size):
        hi = min(lo + self.cfg.rollout_batch_size, len(flat))
        obs = self.env.reset_from_state(repeated[lo:hi])
        value = actions.new_zeros(hi - lo)
        survival = torch.ones_like(value)
        discount = 1.0
        for t in range(horizon):
          obs, reward, term_prob, _ = self.env.step(flat[lo:hi, t])
          value = value + discount * survival * reward
          survival = survival * (1 - term_prob)
          discount *= self.gamma
        if self.cfg.use_terminal_value:
          terminal = self.critic(obs["critic"]).squeeze(-1).clamp(max=self._value_max)
          value = value + discount * survival * terminal
        values.append(value)
    return torch.cat(values).reshape(batch, samples)
