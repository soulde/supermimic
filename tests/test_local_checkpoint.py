from types import SimpleNamespace

import pytest
import torch

from supermimic.runners.supermimic_runner import load_local_checkpoint


def test_load_local_checkpoint_restores_all_models(tmp_path):
  actor = torch.nn.Linear(2, 1)
  critic = torch.nn.Linear(2, 1)
  torch.save({"marker": torch.tensor(42)}, tmp_path / "world_model.pt")
  torch.save(actor.state_dict(), tmp_path / "actor.pt")
  torch.save(critic.state_dict(), tmp_path / "critic.pt")
  restored_actor = torch.nn.Linear(2, 1)
  restored_critic = torch.nn.Linear(2, 1)
  bundles = []
  load_local_checkpoint(
    tmp_path,
    SimpleNamespace(load_bundle=bundles.append),
    SimpleNamespace(actor=restored_actor, critic=restored_critic),
    "cpu",
  )
  assert bundles[0]["marker"].item() == 42
  assert torch.equal(actor.weight, restored_actor.weight)
  assert torch.equal(critic.weight, restored_critic.weight)


def test_missing_checkpoint_does_not_partially_load(tmp_path):
  with pytest.raises(FileNotFoundError):
    load_local_checkpoint(tmp_path, None, None, "cpu")
