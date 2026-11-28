"""TD-MPC2-style action-sequence search, independent of the rollout model.

Reference: nicklashansen/tdmpc2, TDMPC2._plan. Adapted to batched environments
and bounded rollout chunks; the evaluator provides the existing reward/value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
from tensordict import TensorDict


@dataclass
class MPPICfg:
  enabled: bool = False
  horizon: int = 3
  iterations: int = 6
  num_samples: int = 512
  num_elites: int = 64
  num_pi_trajs: int = 24
  temperature: float = 0.5
  min_std: float = 0.05
  max_std: float = 2.0
  policy_std: float = 0.05
  """Prior noise for the deterministic actor; first prior stays noise-free."""
  action_min: float = -1.0
  action_max: float = 1.0
  """Bounds in raw joint-action units, before Dynamics.proc scale/offset."""
  use_terminal_value: bool = True
  gamma: float | None = None
  """None inherits policy.gamma."""
  env_batch_size: int = 8
  rollout_batch_size: int = 1024
  """Maximum concurrent world-model trajectories, independent of sample count."""
  warmup_steps: int = 100
  """Real collection steps before planning; also requires a completed WM update."""

  def __post_init__(self) -> None:
    for name in (
      "horizon",
      "iterations",
      "num_samples",
      "num_elites",
      "env_batch_size",
      "rollout_batch_size",
    ):
      value = getattr(self, name)
      if type(value) is not int or value <= 0:
        raise ValueError(f"mppi.{name} must be a positive integer")
    for name in ("num_pi_trajs", "warmup_steps"):
      value = getattr(self, name)
      if type(value) is not int or value < 0:
        raise ValueError(f"mppi.{name} must be a non-negative integer")
    if self.num_elites > self.num_samples or self.num_pi_trajs > self.num_samples:
      raise ValueError("mppi elites and policy trajectories cannot exceed num_samples")
    for name in (
      "temperature",
      "min_std",
      "max_std",
      "policy_std",
      "action_min",
      "action_max",
    ):
      if not math.isfinite(getattr(self, name)):
        raise ValueError(f"mppi.{name} must be finite")
    if self.temperature <= 0 or not 0 < self.min_std <= self.max_std:
      raise ValueError("mppi needs temperature > 0 and 0 < min_std <= max_std")
    if self.policy_std < 0 or self.action_min >= self.action_max:
      raise ValueError("mppi needs policy_std >= 0 and action_min < action_max")
    if self.gamma is not None and not 0 < self.gamma <= 1:
      raise ValueError("mppi.gamma must be in (0, 1]")


class TrajectoryRollout(Protocol):
  def policy_trajectories(
    self, start: TensorDict, count: int, horizon: int, policy_std: float
  ) -> torch.Tensor:
    """Return prior actions of shape (B, count, horizon, A)."""
    ...

  def evaluate(self, start: TensorDict, actions: torch.Tensor) -> torch.Tensor:
    """Score (B, N, H, A) action sequences, returning (B, N)."""
    ...


class MPPIPlanner:
  """Batched receding-horizon MPPI, with per-environment warm-start state."""

  def __init__(self, rollout: TrajectoryRollout, cfg: MPPICfg, num_actions: int):
    self.rollout = rollout
    self.cfg = cfg
    self.num_actions = num_actions
    self._prev_mean: torch.Tensor | None = None
    self._valid: torch.Tensor | None = None
    self.last_stats: dict[str, torch.Tensor] = {}

  def reset(self, dones: torch.Tensor | None = None) -> None:
    """Discard warm starts at episode/task boundaries, optionally per env."""
    if self._valid is None:
      return
    if dones is None:
      self._valid = torch.zeros_like(self._valid)
    else:
      self._valid = self._valid & ~dones.to(self._valid.device).bool().reshape(-1)

  def _initial_mean(
    self, batch: int, device: torch.device, dtype: torch.dtype
  ) -> torch.Tensor:
    mean = torch.zeros(
      batch, self.cfg.horizon, self.num_actions, device=device, dtype=dtype
    )
    if self._prev_mean is not None and self._prev_mean.shape == mean.shape:
      mean[:, :-1] = torch.where(
        self._valid[:, None, None], self._prev_mean[:, 1:], mean[:, :-1]
      )
    return mean

  @torch.no_grad()
  def plan(self, start: TensorDict, *, eval_mode: bool = True) -> torch.Tensor:
    cfg = self.cfg
    first = next(value for value in start.values() if value.is_floating_point())
    initial = self._initial_mean(len(start), first.device, first.dtype)
    means, valid_rows, selected, best_values = [], [], [], []
    for lo in range(0, len(start), cfg.env_batch_size):
      hi = min(lo + cfg.env_batch_size, len(start))
      batch = start[lo:hi]
      mean = initial[lo:hi]
      std = torch.full_like(mean, cfg.max_std)
      priors = self.rollout.policy_trajectories(
        batch, max(cfg.num_pi_trajs, 1), cfg.horizon, cfg.policy_std
      ).clamp(cfg.action_min, cfg.action_max)
      fallback = priors[:, 0, 0].nan_to_num(0.0).clamp(cfg.action_min, cfg.action_max)
      for _ in range(cfg.iterations):
        noise = torch.randn(
          len(batch),
          cfg.num_samples,
          cfg.horizon,
          self.num_actions,
          device=mean.device,
          dtype=mean.dtype,
        )
        actions = (mean[:, None] + std[:, None] * noise).clamp(
          cfg.action_min, cfg.action_max
        )
        actions[:, : cfg.num_pi_trajs] = priors[:, : cfg.num_pi_trajs]
        values = self.rollout.evaluate(batch, actions)
        values = torch.where(torch.isfinite(values), values, -torch.inf)
        elite_values, indices = values.topk(cfg.num_elites, dim=1)
        elites = actions.gather(
          1, indices[..., None, None].expand(-1, -1, cfg.horizon, self.num_actions)
        )
        valid = torch.isfinite(elite_values[:, 0])
        scores = torch.where(valid[:, None], elite_values, 0.0)
        weights = (cfg.temperature * (scores - scores[:, :1])).softmax(dim=1)
        mean = (weights[..., None, None] * elites).sum(dim=1)
        std = (
          (weights[..., None, None] * (elites - mean[:, None]).square())
          .sum(dim=1)
          .sqrt()
        )
        std = std.clamp(cfg.min_std, cfg.max_std)
      if eval_mode:
        action = elites[:, 0, 0]
      else:
        index = torch.multinomial(weights, 1)
        action = elites.gather(
          1, index[..., None, None].expand(-1, -1, cfg.horizon, self.num_actions)
        )[:, 0, 0]
        action = action + std[:, 0] * torch.randn_like(action)
      selected.append(
        torch.where(valid[:, None], action, fallback).clamp(
          cfg.action_min, cfg.action_max
        )
      )
      means.append(torch.where(valid[:, None, None], mean, 0.0))
      valid_rows.append(valid)
      best_values.append(torch.where(valid, elite_values[:, 0], 0.0))
    self._prev_mean = torch.cat(means)
    self._valid = torch.cat(valid_rows)
    self.last_stats = {
      "MPPI/value": torch.cat(best_values).mean(),
      "MPPI/valid_fraction": self._valid.float().mean(),
    }
    return torch.cat(selected)
