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
