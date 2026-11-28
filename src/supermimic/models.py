from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
  from supermimic.representations import StateRepresentation
  from supermimic.tasks.task_spec import TaskSpec


class _CudaGraphNormalization(EmpiricalNormalization):
  """EmpiricalNormalization with in-place _std update for CUDA graph compatibility.

  The upstream update() does ``self._std = torch.sqrt(self._var)`` which creates
  a new tensor, invalidating data pointers captured by CUDA graphs (the
  captured training updates). This subclass uses copy_() instead.
  """

  @torch.jit.unused
  def update(self, x: torch.Tensor) -> None:
    std_buf = self._std
    super().update(x)
    std_buf.copy_(self._std)
    self._std = std_buf


def build_mlp(
  input_dim: int,
  hidden_dims: tuple[int, ...],
  output_dim: int,
) -> nn.Sequential:
  """Build an MLP: ``input_dim → (Linear → LN → GELU)* → Linear(output_dim)``."""
  layers: list[nn.Module] = []
  curr = input_dim
  for h in hidden_dims:
    layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
    curr = h
  layers.append(nn.Linear(curr, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  """Differentiable forward model: ``(rep_state, action, aux_state) -> (next_aux, next_rep)``.

  ``action`` is the raw post-clamp policy output — same distribution the
  policy sees back as ``last_action`` in its observation. Dynamics applies
  ``proc = action * scale + offset`` internally before normalization.
  """

  def __init__(
    self,
    representation: StateRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
  ):
    super().__init__()

    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    self.mlp = build_mlp(
      self.num_rep_state + num_actions + sim_ctx_dim,
      hidden_dims,
      output_dim=representation.prediction_dim,
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    """Map raw policy output to proc joint commands: ``action * scale + offset``."""
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_norm = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    prediction = self.mlp(torch.cat([state_norm, action_norm, sim_ctx], dim=-1))
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    return [self.state_normalizer, self.action_normalizer]


@dataclass
class RewardModelCfg:
  """Optional learned reward for imagined rollouts, supervised by real rewards."""

  enabled: bool = False
  hidden_dims: tuple[int, ...] | None = None
  """None inherits critic_hidden_dims; an explicit tuple overrides it."""
  lr: float = 2e-4

  def __post_init__(self) -> None:
    if not math.isfinite(self.lr) or self.lr <= 0:
      raise ValueError("reward_model.lr must be positive and finite")
    if self.hidden_dims is not None and any(
      type(width) is not int or width <= 0 for width in self.hidden_dims
    ):
      raise ValueError("reward_model.hidden_dims must contain positive integers")


def reward_model_state(
  rep_state: torch.Tensor,
  tracking_goal: torch.Tensor,
  sim_ctx: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """Pre-step Markov state for R(s_t, a_t); shared by replay and imagination."""
  return torch.cat([rep_state, tracking_goal, sim_ctx, last_action], dim=-1)


class RewardModel(nn.Module):
  """Normalized scalar R(s, a) with the same MLP blocks as the critic.

  Actions are raw policy outputs, including the previous action inside s.
  Output remains in the simulator's dt-scaled per-step reward units.
  """

  def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, ...]):
    super().__init__()
    self.input_normalizer = _CudaGraphNormalization(state_dim + action_dim)
    self.mlp = build_mlp(state_dim + action_dim, hidden_dims, output_dim=1)

  def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    inputs = self.input_normalizer(torch.cat([state, action], dim=-1))
    return self.mlp(inputs).squeeze(-1)

  @torch.no_grad()
  def update_normalization(self, state: torch.Tensor, action: torch.Tensor) -> None:
    normalizer = self.input_normalizer
    normalizer.train()
    normalizer.update(torch.cat([state, action], dim=-1).flatten(0, -2))
    normalizer.eval()


@dataclass
class FSQCfg:
  """Quantization of goal encoder outputs; latent width is runner.latent_dim."""

  enabled: bool = True
  levels: int = 32
  """Number of discrete levels in each latent dimension."""


class FiniteScalarQuantization(nn.Module):
  """Independent scalar quantization with straight-through rounding.

  Uses the FSQ tanh bound and even-level offset (Mentzer et al., 2023).
  No learned codebook, index packing or latent projection is needed. With
  32 levels, normalized codes are [-16, ..., 15] / 16, including zero.
  """

  def __init__(self, levels: int = 32):
    super().__init__()
    if type(levels) is not int or levels < 3:
      raise ValueError("FSQ levels must be an integer >= 3")
    self.levels = levels
    self._half_range = (levels - 1) * (1 + 1e-3) / 2
    self._offset = 0.5 if levels % 2 == 0 else 0.0
    self._shift = math.atanh(self._offset / self._half_range)
    self._half_width = levels // 2

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    bounded = torch.tanh(x + self._shift) * self._half_range - self._offset
    quantized = bounded + (bounded.round() - bounded).detach()
    return quantized / self._half_width


class MultiEncoderAE(nn.Module):
  """Per-task goal encoders + shared decoder, FSQ-quantized latent.

  Slots are contiguous blocks of the batch routed to each task's encoder.
  ``slot_mix`` is resolved into ``(lo, hi)`` per forward from the current
  batch size, so one instance serves both sim collection and BPTT rollout.

  Aux loss: latent BC pulling each non-anchor encoder's latent toward the
  anchor encoder's latent on the same state (anchor query stop-grad).

  Obs TensorDict layout:
    ``obs_td["history"]``            — last ``history_length`` obs frames
                                       (sensor or rep_state), (B, H, obs_dim),
                                       newest last; flattened into the
                                       decoder input
    ``obs_td[f"goal_{task.name}"]``  — full-batch goal per task; only the
                                       task's slot range is read
  """

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    latent_bc_weight: float,
    history_length: int,
    fsq: FSQCfg | None = None,
  ):
    super().__init__()
    if not task_specs:
      raise ValueError("task_specs must be non-empty")
    self.obs_dim = obs_dim
    self.history_length = history_length
    fsq = fsq if fsq is not None else FSQCfg()
    self.quantizer = FiniteScalarQuantization(fsq.levels) if fsq.enabled else nn.Tanh()
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    # Anchor: the first task. The aux-loss hook regularizes each non-anchor
    # encoder against the anchor encoder on the same state.
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
    )
    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=latent_dim)
        for ts in task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )

    self.set_slot_mix(slot_mix)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    """Set fractional slot allocation per task. Missing entries default to 0."""
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    """Contiguous ``(lo, hi)`` per task at the given batch size; last absorbs remainder."""
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))

    self._aux_loss = self._compute_aux_loss(obs_td, slots)

    z = self.quantizer(torch.cat(enc_outs, dim=0))
    history_n = self.obs_normalizer(obs_td["history"])
    return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

  def forward_for_task(self, obs_td: TensorDict, task_name: str) -> torch.Tensor:
    """Single-task inference without changing slots or the training BC cache."""
    goal = self.goal_normalizers[task_name](obs_td[f"goal_{task_name}"])
    z = self.quantizer(self.encoders[task_name](goal))
    history = self.obs_normalizer(obs_td["history"]).flatten(start_dim=1)
    return self.decoder(torch.cat([z, history], dim=-1))

  def _compute_aux_loss(
    self, obs_td: TensorDict, slots: list[tuple[int, int]]
  ) -> torch.Tensor:
    """Per-env BC loss pulling each non-anchor encoder's latent toward the
    anchor encoder's latent on the same state.

    Goals are detached before the BC encoder forwards so BC's gradient only
    updates the non-anchor encoder's parameters — never the decoder or the
    anchor encoder.

    Anchor query is also under ``no_grad``. Skipped in eval mode.
    Returns ``(num_envs,)``; anchor / empty slots contribute zero.
    """
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if not self.training or self.latent_bc_weight == 0.0:
      return out
    anchor = self._anchor
    anchor_goal_d = self.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      goal_n_d = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
      z = torch.tanh(self.encoders[name](goal_n_d))
      with torch.no_grad():
        z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    obs = obs_td["history"][:, -1]
    self.obs_normalizer.update(obs)
    for name, (lo, hi) in zip(
      self._task_names, self.slot_ranges(obs.shape[0]), strict=True
    ):
      if lo == hi:
        continue
      self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
