"""Chocolate model and named RGMT motion conversion contracts."""

import numpy as np
import pytest

from supermimic.assets.chocolate import ROOT_BODY, get_spec, model_joint_names
from supermimic.utils.chocolate_motion import convert_motion


def motion_fixture():
  names = model_joint_names()
  joints = np.arange(len(names), dtype=np.float32)[None].repeat(3, axis=0)
  return {
    "fps": np.array(50),
    "joint_names": np.array(names[::-1]),
    "joint_pos": joints[:, ::-1],
    "joint_vel": (joints + 100)[:, ::-1],
    "body_names": np.array(["unrelated", ROOT_BODY]),
    "body_pos_w": np.arange(18, dtype=np.float32).reshape(3, 2, 3),
    "body_quat_w": np.tile([1.0, 0, 0, 0], (3, 2, 1)),
    "body_lin_vel_w": np.ones((3, 2, 3), dtype=np.float32),
    "body_ang_vel_w": np.full((3, 2, 3), 2, dtype=np.float32),
  }


def test_model_has_free_root_and_no_preexisting_motors():
  model = get_spec().compile()
  assert model.body(1).name == ROOT_BODY
  assert (model.nq, model.nv, model.nu) == (30, 29, 0)
  assert len(model_joint_names()) == 23
  assert model.sensor("imu_ang_vel").dim == 3


def test_conversion_reorders_joints_and_selects_named_root():
  source = motion_fixture()
  converted = convert_motion(source)
  assert converted["joint_names"].tolist() == model_joint_names()
  np.testing.assert_array_equal(converted["joint_pos"][0], np.arange(23))
  np.testing.assert_array_equal(converted["joint_vel"][0], np.arange(23) + 100)
  np.testing.assert_array_equal(converted["root_pos_w"], source["body_pos_w"][:, 1])
  np.testing.assert_array_equal(converted["root_quat_w"][:, 0], 1)
  assert all(converted[k].dtype == np.float32 for k in converted if k != "joint_names")


@pytest.mark.parametrize(
  "problem", ["duplicate", "missing", "root", "nan", "rate", "shape", "quaternion"]
)
def test_conversion_rejects_incompatible_motion(problem):
  source = motion_fixture()
  if problem == "duplicate":
    source["joint_names"][0] = source["joint_names"][1]
  elif problem == "missing":
    source["joint_names"][0] = "unknown"
  elif problem == "root":
    source["body_names"] = np.array(["unrelated", "unknown"])
  elif problem == "nan":
    source["joint_pos"][0, 0] = np.nan
  elif problem == "rate":
    source["fps"] = np.array(30)
  elif problem == "shape":
    source["joint_vel"] = source["joint_vel"][:-1]
  else:
    source["body_quat_w"][:] = 0
  with pytest.raises(ValueError):
    convert_motion(source)


def test_registered_chocolate_tasks_and_g1_defaults():
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401

  for representation in ("GenCoord", "MaxCoord"):
    cfg = load_env_cfg(f"SuperMimic-{representation}-Chocolate")
    assert cfg.commands["motion"].anchor_body_name == ROOT_BODY
    assert cfg.commands["motion"].body_names[0] == ROOT_BODY
    assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(0.02)
    assert cfg.sim.nconmax >= 128
    assert cfg.sim.njmax >= 1024
    assert "self_collisions" not in cfg.rewards
    play = load_env_cfg(f"SuperMimic-{representation}-Chocolate", play=True)
    assert play.commands["motion"].sampling_mode == "start"
  assert (
    load_env_cfg("SuperMimic-GenCoord-G1").commands["motion"].anchor_body_name
    == "pelvis"
  )


def test_maxcoord_ik_recovers_chocolate_joints():
  """Tracked links must partition all 23 joints into supported IK chains."""
  import torch
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.forward_kinematics import ForwardKinematics
  from mjlab.utils.lab_api.math import matrix_from_quat

  import supermimic.tasks  # noqa: F401
  from supermimic.assets.chocolate import ROBOT
  from supermimic.utils.analytic_ik import AnalyticIK

  model = get_spec().compile()
  tracked = load_env_cfg("SuperMimic-MaxCoord-Chocolate").commands["motion"].body_names
  bodies = torch.arange(1, model.nbody)
  rows = torch.tensor([model.body(name).id - 1 for name in tracked])
  adrs = torch.tensor(model.jnt_qposadr[1:].copy())
  fk = ForwardKinematics(model, bodies, adrs, rows)
  ik = AnalyticIK(model, bodies, adrs, rows, "cpu", torch.float32)
  q = torch.tensor([[ROBOT["joints"][name]["default_pos"] for name in fk.joint_names]])
  vel = torch.full_like(q, 0.1)
  zero = torch.zeros((1, 3))
  _, quat, _, avel = fk(zero, torch.tensor([[1.0, 0, 0, 0]]), q, zero, zero, vel)
  actual_q, actual_vel = ik(matrix_from_quat(quat), avel)
  torch.testing.assert_close(actual_q, q, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(actual_vel, vel, atol=1e-5, rtol=1e-5)


def test_directory_conversion_refuses_existing_destination(tmp_path):
  from supermimic.scripts.convert_chocolate_motions import convert_directory

  source, output = tmp_path / "source", tmp_path / "output"
  source.mkdir()
  np.savez(source / "clip.npz", **motion_fixture())
  manifest = convert_directory(source, output)
  assert len(manifest["files"]) == 1
  original = (output / "clip.npz").read_bytes()
  with pytest.raises(FileExistsError):
    convert_directory(source, output)
  assert (output / "clip.npz").read_bytes() == original


def test_directory_validation_finishes_before_creating_outputs(tmp_path):
  from supermimic.scripts.convert_chocolate_motions import convert_directory

  source, output = tmp_path / "source", tmp_path / "output"
  source.mkdir()
  np.savez(source / "a_valid.npz", **motion_fixture())
  invalid = motion_fixture()
  invalid["fps"] = np.array(30)
  np.savez(source / "z_invalid.npz", **invalid)
  with pytest.raises(ValueError):
    convert_directory(source, output)
  assert not output.exists()


def test_chocolate_training_uses_local_data_instead_of_g1_registry():
  from supermimic.scripts.train import TrainConfig

  cfg = TrainConfig.from_task("SuperMimic-GenCoord-Chocolate")
  assert cfg.registry_name is None
  assert "root_state" in cfg.env.commands["motion"].motion_file
  assert "locomotion_v2_20261119" in cfg.env.commands["motion"].motion_file
  assert TrainConfig.from_task("SuperMimic-GenCoord-G1").registry_name


def test_chocolate_controller_matches_amp_and_model_armature():
  from mjlab.entity import Entity

  from supermimic.assets.chocolate import ACTION_SCALE, ROBOT, get_robot_cfg

  model = Entity(get_robot_cfg()).spec.compile()
  original = get_spec().compile()
  assert model.nu == 23
  assert ACTION_SCALE == 0.5
  for joint in model_joint_names():
    expected = ROBOT["joints"][joint]
    act = next(
      i for i in range(model.nu) if model.actuator_trnid[i, 0] == model.joint(joint).id
    )
    assert model.actuator_gainprm[act, 0] == expected["stiffness"]
    assert model.actuator_biasprm[act, 2] == -expected["damping"]
    np.testing.assert_array_equal(
      model.actuator_forcerange[act],
      [-expected["effort_limit"], expected["effort_limit"]],
    )
    assert (
      model.dof_armature[model.joint(joint).dofadr]
      == original.dof_armature[original.joint(joint).dofadr]
    )
