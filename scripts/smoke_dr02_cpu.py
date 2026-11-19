"""CPU-only DR02 physics/model/checkpoint smoke test with unique output paths."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td


def main(output_dir: Path):
  torch.set_num_threads(2)
  torch.manual_seed(42)
  output = output_dir
  output.mkdir(parents=True, exist_ok=False)
  results = []
  for rep in ("gencoord", "maxcoord"):
    task = f"SuperMimic-{'GenCoord' if rep == 'gencoord' else 'MaxCoord'}-DR02"
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 2
    cfg.seed = 42
    cfg.commands[
      "motion"
    ].motion_file = "data/dr02/deep_robotics_20261119/root_state/walk1_subject1.npz"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    try:
      runner = SuperMimicRunnerCfg(
        representation=rep,
        dynamics_hidden_dims=(64, 64),
        actor_hidden_dims=(64, 32),
        latent_dim=8,
      )
      wm = build_world_model(runner, env, "cpu")
      actor = build_actor(runner, wm, "cpu")
      obs, _ = env.reset()
      full = obs["full_state"]
      state = wm.representation.represent(full)
      aux = wm.representation.extract_aux_state(full)
      motion = env.unwrapped.command_manager.get_term("motion")
      goals = {
        ts.name: ts.extract_training_goal(motion.motion, motion.time_steps, aux)
        for ts in actor.task_specs
      }
      action = actor(build_actor_obs_td(goals, state[:, None, :]))
      next_aux, next_state = wm.dynamics(
        state, action, aux, wm.sim_context.read(env.unwrapped)
      )
      loss = (next_state - state.detach()).square().mean() + action.square().mean()
      loss.backward()
      assert torch.isfinite(loss)
      for module in (actor, wm.dynamics):
        assert any(p.grad is not None for p in module.parameters())
        assert all(
          torch.isfinite(p.grad).all()
          for p in module.parameters()
          if p.grad is not None
        )
      optimizer = torch.optim.Adam(
        [*actor.parameters(), *wm.dynamics.parameters()], lr=2e-4
      )
      optimizer.step()
      for _ in range(3):
        obs, reward, done, extras = env.step(action.detach())
        assert torch.isfinite(reward).all()
        assert all(torch.isfinite(x).all() for x in obs.values())
      path = output / (rep + "_world_model.pt")
      torch.save(wm.bundle(), path)
      wm.load_bundle(torch.load(path, map_location="cpu", weights_only=True))
      actor_path = output / (rep + "_actor.pt")
      torch.save(actor.state_dict(), actor_path)
      actor.load_state_dict(
        torch.load(actor_path, map_location="cpu", weights_only=True)
      )
      result = {
        "representation": rep,
        "loss": float(loss.detach()),
        "state_shape": list(state.shape),
        "action_shape": list(action.shape),
        "cpu_adam_step": True,
        "checkpoint_roundtrip": True,
      }
      results.append(result)
      print("DR02 CPU SMOKE OK", json.dumps(result), flush=True)
    finally:
      env.close()
  (output / "validation.json").write_text(
    json.dumps({"results": results, "gpu_validation": False}, indent=2) + "\n"
  )


if __name__ == "__main__":
  if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit(
      "Run with CUDA_VISIBLE_DEVICES='' to keep this validation CPU-only"
    )
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/validation")
    / ("dr02_cpu_" + datetime.now().strftime("%Y%m%d_%H%M%S")),
  )
  main(parser.parse_args().output_dir)
