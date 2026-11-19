"""Offline checkpoint logging must not contact the W&B API."""

from types import SimpleNamespace
from unittest.mock import Mock

import supermimic.utils.wandb_artifacts as artifacts


def test_offline_checkpoint_artifact_never_prunes_remote_versions(
  monkeypatch, tmp_path
):
  checkpoint = tmp_path / "world_model.pt"
  checkpoint.write_bytes(b"checkpoint")
  run = SimpleNamespace(
    id="smoke", entity="local", project="smoke", offline=True, log_artifact=Mock()
  )
  api = Mock(side_effect=AssertionError("Offline training contacted the W&B API"))
  monkeypatch.setattr(artifacts.wandb, "run", run)
  monkeypatch.setattr(artifacts.wandb, "Api", api)
  artifacts.log_model_artifact([str(checkpoint)])
  run.log_artifact.assert_called_once()
  api.assert_not_called()
