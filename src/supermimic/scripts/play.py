"""Play a SuperMimic multi-encoder actor against the sim."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

import supermimic.tasks  # noqa: F401
from supermimic.models import build_mlp
from supermimic.planning.controller import build_mppi_planner
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import setup_device
from supermimic.scripts.viewers import (
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  create_wm_vis_model,
)
from supermimic.utils.wandb_artifacts import (
  download_artifact_cached,
  download_model_dir,
)


@dataclass
class PlayConfig:
  wandb_path: str | None = None
  checkpoint_dir: str | None = None
  """Local actor.pt, world_model.pt and original run_config.json, instead of W&B."""
  motion_file: str | None = None
  mppi: bool | None = None
  """None follows saved runner.mppi.enabled; True/False overrides it."""
  initial_task: Literal["motion", "velocity"] = "motion"
  """Task selected when the viewer opens. Switch live via the GUI dropdown."""
  device: str | None = None
  num_steps_rollout: int = 1000000
  viewer: Literal["auto", "native", "viser"] = "viser"
  host: str = "127.0.0.1"
  port: int = 8080


def load_play_source(cfg: PlayConfig):
  """Load the original architecture and checkpoint source without guessing defaults."""
  if bool(cfg.wandb_path) == bool(cfg.checkpoint_dir):
    raise ValueError("Specify exactly one of wandb_path or checkpoint_dir")
  if cfg.checkpoint_dir:
    model_dir = Path(cfg.checkpoint_dir).expanduser().resolve()
    for name in ("actor.pt", "world_model.pt", "run_config.json"):
      if not (model_dir / name).is_file():
        raise FileNotFoundError(model_dir / name)
    runner_cfg = load_runner_cfg(
      json.loads((model_dir / "run_config.json").read_text())
    )
    print(f"[INFO] Using local checkpoint: {model_dir}")
    return runner_cfg, model_dir, []

  import wandb

  print(f"[INFO] Connecting to WandB run: {cfg.wandb_path}")
  run = wandb.Api().run(cfg.wandb_path)
  runner_cfg = load_runner_cfg(run.config)
  motion_artifacts = [a for a in run.used_artifacts() if a.type == "motions"]
  return runner_cfg, download_model_dir(run), motion_artifacts


def load_planning_critic(runner_cfg, wm, model_dir: Path, device: str):
  """Planner terminal V must come from saved weights, never a random critic."""
  if not runner_cfg.mppi.enabled or not runner_cfg.mppi.use_terminal_value:
    return None
  path = model_dir / "critic.pt"
  if not path.is_file():
    raise FileNotFoundError(
      f"MPPI terminal value requires saved critic weights: {path}"
    )
  dim = wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim
  critic = build_mlp(dim, runner_cfg.critic_hidden_dims, output_dim=1).to(device)
  critic.load_state_dict(torch.load(path, map_location=device, weights_only=True))
  return critic.eval()


def play(task_id: str, cfg: PlayConfig) -> None:
  device = setup_device(cfg.device)

  print(f"[INFO] Loading environment: {task_id}")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True

  runner_cfg, model_dir, motion_artifacts = load_play_source(cfg)
  check_representation_matches(task_id, runner_cfg.representation)
  if cfg.mppi is not None:
    runner_cfg.mppi.enabled = cfg.mppi

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  motion_names: list[str] = []
  if cfg.motion_file is not None:
    expanded = os.path.expanduser(cfg.motion_file)
    if any(c in expanded for c in "*?[]"):
      files = sorted(glob.glob(expanded))
    else:
      files = [expanded]
    if not files:
      raise ValueError(f"No motion files matched: {cfg.motion_file}")
    command_term.motion_file = files
    motion_names = [Path(f).stem for f in files]
    print(f"[INFO] Using {len(files)} local motion(s)")
  elif motion_artifacts:
    motion_files = []
    for artifact in motion_artifacts:
      print(f"[INFO] Found linked motion artifact: {artifact.name}")
      motion_files.append(str(download_artifact_cached(artifact) / "motion.npz"))
    command_term.motion_file = (
      motion_files if len(motion_files) > 1 else motion_files[0]
    )
    motion_names = [a.name.split(":")[0] for a in motion_artifacts]
    print(f"[INFO] Loaded {len(motion_files)} motion(s)")

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))

  wm = build_world_model(runner_cfg, env, device)
  representation = wm.representation
  dynamics = wm.dynamics

  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()
  critic = load_planning_critic(runner_cfg, wm, model_dir, device)
  planner = build_mppi_planner(runner_cfg, wm, env, actor, critic, device)

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)

  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  else:
    resolved = cfg.viewer
  print(f"[INFO] Starting viewer: {resolved}")

  if resolved == "native":
    SuperMimicNativeViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
      planner=planner,
    ).run()
  else:
    import viser

    SuperMimicViserViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      motion_names=motion_names,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
      planner=planner,
      viser_server=viser.ViserServer(host=cfg.host, port=cfg.port, label="SuperMimic"),
    ).run()

  env.close()


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(PlayConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  play(chosen_task, args)


if __name__ == "__main__":
  main()
