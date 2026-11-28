"""Playback uses an explicit local run config without touching W&B."""

import dataclasses
import json
from unittest.mock import Mock

import pytest

from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.scripts.play import PlayConfig, load_play_source


def test_local_play_loads_saved_config_without_network(tmp_path, monkeypatch):
  import wandb

  (tmp_path / "actor.pt").write_bytes(b"actor")
  (tmp_path / "world_model.pt").write_bytes(b"world")
  saved = SuperMimicRunnerCfg(history_length=3, actor_obs="proprio")
  (tmp_path / "run_config.json").write_text(
    json.dumps({"runner_cfg": dataclasses.asdict(saved)})
  )
  api = Mock(side_effect=AssertionError("Local playback contacted W&B"))
  monkeypatch.setattr(wandb, "Api", api)
  runner, model_dir, motions = load_play_source(
    PlayConfig(checkpoint_dir=str(tmp_path))
  )
  assert runner.history_length == 3
  assert runner.actor_obs == "proprio"
  assert model_dir == tmp_path
  assert motions == []
  api.assert_not_called()


@pytest.mark.parametrize(
  "kwargs", [{}, {"wandb_path": "a/b/c", "checkpoint_dir": "local"}]
)
def test_play_requires_exactly_one_model_source(kwargs):
  with pytest.raises(ValueError, match="exactly one"):
    load_play_source(PlayConfig(**kwargs))


def test_local_play_requires_the_original_training_config(tmp_path):
  (tmp_path / "actor.pt").write_bytes(b"actor")
  (tmp_path / "world_model.pt").write_bytes(b"world")
  with pytest.raises(FileNotFoundError, match="run_config.json"):
    load_play_source(PlayConfig(checkpoint_dir=str(tmp_path)))


def test_mppi_playback_requires_and_loads_saved_critic(tmp_path):
  from types import SimpleNamespace

  import torch

  from supermimic.models import build_mlp
  from supermimic.planning.mppi import MPPICfg
  from supermimic.scripts.play import load_planning_critic

  cfg = SuperMimicRunnerCfg(critic_hidden_dims=(8,), mppi=MPPICfg(enabled=True))
  wm = SimpleNamespace(
    representation=SimpleNamespace(rep_state_dim=4),
    num_goals=3,
    sim_context=SimpleNamespace(output_dim=1),
  )
  with pytest.raises(FileNotFoundError, match="critic.pt"):
    load_planning_critic(cfg, wm, tmp_path, "cpu")
  critic = build_mlp(8, (8,), output_dim=1)
  torch.save(critic.state_dict(), tmp_path / "critic.pt")
  loaded = load_planning_critic(cfg, wm, tmp_path, "cpu")
  x = torch.randn(2, 8)
  torch.testing.assert_close(critic(x), loaded(x))
  assert not loaded.training
  cfg.mppi.enabled = False
  assert load_planning_critic(cfg, wm, tmp_path, "cpu") is None


@pytest.mark.parametrize("value, expected", [("True", True), ("False", False)])
def test_mppi_play_cli_override(value, expected):
  import tyro

  assert tyro.cli(PlayConfig, args=["--mppi", value]).mppi is expected
