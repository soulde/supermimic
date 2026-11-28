"""Supervised reward fitting on real pre-step replay transitions."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)
from supermimic.models import RewardModel, RewardModelCfg, reward_model_state

if TYPE_CHECKING:
  from supermimic.representations import StateRepresentation


class RewardModelLearner:
  """Train independently of dynamics; keep policy gradients out of these weights."""

  def __init__(
    self,
    model: RewardModel,
    representation: StateRepresentation,
    motion,
    cfg: RewardModelCfg,
    device: str = "cpu",
  ) -> None:
    self.model = model
    self.representation = representation
    self.motion = motion
    self.params = list(model.parameters())
    self.optimizers = build_optimizers([model], cfg.lr, device=device)
    self._captured_update = CapturedUpdate(
      self._update_from, lambda: graph_state([model], self.optimizers)
    )

  @torch.no_grad()
  def prepare_batch(self, td: TensorDict) -> TensorDict:
    """Reconstruct goals at t (not t+1); include every reward, even terminal ones."""
    full_state = td["state"]
    aux = self.representation.extract_aux_state(full_state)
    goal, _ = self.representation.compute_wm_goal(
      self.motion, td["motion_time"].reshape(-1), aux.flatten(0, -2)
    )
    goal = goal.reshape(*td.batch_size, -1)
    state = reward_model_state(
      self.representation.represent(full_state), goal, td["sim_ctx"], td["prev_action"]
    )
    return TensorDict(
      {"reward_state": state, "action": td["action"], "reward": td["reward"]},
      batch_size=td.batch_size,
    ).detach()

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.model.train()
    self.model.requires_grad_(True)
    batches = torch.stack([self.prepare_batch(td) for td in data])
    self.model.update_normalization(batches["reward_state"], batches["action"])
    return self._captured_update(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    losses = []
    for batch in batches.unbind(0):
      predicted = self.model(batch["reward_state"], batch["action"])
      loss = (predicted - batch["reward"]).square().mean()
      _optimize_step(self.optimizers, loss, self.params, max_norm=1.0)
      losses.append(loss.detach())
    return {"Loss/reward": torch.stack(losses).mean()}
