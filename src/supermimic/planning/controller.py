"""Construct the optional controller and its exact-state input contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensordict import TensorDict

from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.planning.mppi import MPPIPlanner
from supermimic.planning.world_model_rollout import WorldModelRollout

if TYPE_CHECKING:
  import torch
  import torch.nn as nn

  from supermimic.models import MultiEncoderAE
  from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, WorldModel


def planner_start(
  rep_state: torch.Tensor,
  aux_state: torch.Tensor,
  last_action: torch.Tensor,
  motion_times: torch.Tensor,
  sim_ctx: torch.Tensor,
  actor_obs: TensorDict,
  task_ids: torch.Tensor,
) -> TensorDict:
  fields = {
    "rep_state": rep_state,
    "aux_state": aux_state,
    "prev_action": last_action,
    "motion_time": motion_times,
    "sim_ctx": sim_ctx,
    "history": actor_obs["history"],
    "task_id": task_ids,
  }
  fields.update(
    {key: value for key, value in actor_obs.items() if key.startswith("goal_")}
  )
  return TensorDict(fields, batch_size=[rep_state.shape[0]], device=rep_state.device)


def build_mppi_planner(
  cfg: SuperMimicRunnerCfg,
  wm: WorldModel,
  env,
  actor: MultiEncoderAE,
  critic: nn.Module | None,
  device: str,
) -> MPPIPlanner | None:
  if not cfg.mppi.enabled:
    return None
  planning_env = MultiTaskWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    batch_size=cfg.mppi.rollout_batch_size,
    replay_buffer=None,
    task_specs=actor.task_specs,
    history_length=cfg.history_length,
    termination_softness=cfg.termination_softness,
    device=device,
    reward_model=wm.reward_model,
    sensor_noise=False,
  )
  gamma = cfg.policy.gamma if cfg.mppi.gamma is None else cfg.mppi.gamma
  rollout = WorldModelRollout(planning_env, actor, critic, cfg.mppi, gamma)
  return MPPIPlanner(rollout, cfg.mppi, wm.num_actions)
