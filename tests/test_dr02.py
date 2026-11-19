"""DR02 official model, source layouts and task compatibility."""

import json

import numpy as np
import pytest

from supermimic.assets.dr02 import ROBOT, TRACKING_BODIES, get_spec, model_joint_names
from supermimic.utils.dr02_motion import convert_motion


def test_dr02_model_matches_the_29_action_urdf():
  model = get_spec().compile()
  assert (model.nq, model.nv, model.nu, model.nbody) == (36, 35, 0, 41)
  assert model.body(1).name == "base_link"
  assert len(model_joint_names()) == 29
  assert not any(name.startswith("neck_") for name in model_joint_names())
  assert model.sensor("imu_ang_vel").dim == 3
  assert ROBOT["joints"]["left_hip_y_joint"]["stiffness"] == 300
  assert ROBOT["joints"]["left_ankle_x_joint"]["damping"] == 1


def official_fixture():
  layout = ROBOT["official_bfs"]
  names = model_joint_names()
  order = [names.index(n) for n in layout["joint_names"]]
  return {
    "fps": np.array([50]),
    "joint_pos": np.tile(np.arange(29, dtype=np.float32)[order], (3, 1)),
    "joint_vel": np.ones((3, 29), dtype=np.float32),
    "body_pos_w": np.zeros((3, 40, 3), dtype=np.float32),
    "body_quat_w": np.tile([1.0, 0, 0, 0], (3, 40, 1)),
    "body_lin_vel_w": np.ones((3, 40, 3), dtype=np.float32),
    "body_ang_vel_w": np.zeros((3, 40, 3), dtype=np.float32),
  }


def test_official_bfs_is_reordered_explicitly():
  converted = convert_motion(official_fixture(), source_format="official_bfs")
  np.testing.assert_array_equal(converted["joint_pos"][0], np.arange(29))
  assert converted["joint_names"].tolist() == model_joint_names()
  assert converted["root_pos_w"].shape == (3, 3)
  assert converted["fps"].shape == ()


def test_headerless_official_data_is_not_guessed_as_named_data():
  with pytest.raises(ValueError):
    convert_motion(official_fixture(), source_format="named")


def test_named_dr02_accepts_the_official_single_element_fps_field():
  source = official_fixture()
  source["joint_names"] = np.array(ROBOT["official_bfs"]["joint_names"])
  source["body_names"] = np.array(ROBOT["official_bfs"]["body_names"])
  out = convert_motion(source, source_format="named")
  np.testing.assert_array_equal(out["joint_pos"][0], np.arange(29))


def test_dr02_nominal_actuation_matches_the_official_metadata():
  from mjlab.entity import Entity

  from supermimic.assets.dr02 import get_robot_cfg

  model = Entity(get_robot_cfg()).spec.compile()
  assert model.nu == 29
  for name, joint in ROBOT["joints"].items():
    j = model.joint(name)
    act = next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == j.id)
    assert model.actuator_gainprm[act, 0] == joint["stiffness"]
    assert model.actuator_biasprm[act, 2] == -joint["damping"]
    np.testing.assert_array_equal(
      model.actuator_forcerange[act], [-joint["effort_limit"], joint["effort_limit"]]
    )
    assert model.dof_armature[j.dofadr] == joint["armature"]


@pytest.mark.parametrize("problem", ["rate", "shape", "nan", "quaternion", "layout"])
def test_official_conversion_rejects_invalid_data(problem):
  source = official_fixture()
  if problem == "rate":
    source["fps"] = np.array([30])
  elif problem == "shape":
    source["joint_vel"] = source["joint_vel"][:-1]
  elif problem == "nan":
    source["joint_pos"][0, 0] = np.nan
  elif problem == "quaternion":
    source["body_quat_w"][:] = 0
  else:
    source["joint_names"] = np.array(model_joint_names())
  with pytest.raises(ValueError):
    convert_motion(source, source_format="official_bfs")


def test_dr02_directory_conversion_refuses_overwriting(tmp_path):
  from supermimic.scripts.convert_dr02_motions import convert_directory

  source = tmp_path / "official.npz"
  output = tmp_path / "converted"
  np.savez(source, **official_fixture())
  result = convert_directory(source, output, source_format="official_bfs")
  assert len(result["files"]) == 1
  saved = (output / source.name).read_bytes()
  with pytest.raises(FileExistsError):
    convert_directory(source, output, source_format="official_bfs")
  assert (output / source.name).read_bytes() == saved


def test_gmr_npz_preserves_wxyz_and_derives_world_velocities():
  t = np.arange(4, dtype=np.float32) * 0.02
  names = model_joint_names()[::-1]
  source = {
    "fps": np.array(50),
    "joint_names": np.array(json.dumps(names)),
    "dof_pos": np.arange(29, dtype=np.float32)[::-1][None] + 2 * t[:, None],
    "root_pos": np.stack([2 * t, 0 * t, 0 * t + 0.9], axis=-1),
    "root_rot": np.stack([np.cos(t / 2), 0 * t, 0 * t, np.sin(t / 2)], axis=-1),
  }
  out = convert_motion(source, source_format="gmr_npz")
  np.testing.assert_allclose(out["root_quat_w"], source["root_rot"])
  np.testing.assert_allclose(
    out["root_lin_vel_w"], np.tile([2, 0, 0], (4, 1)), atol=1e-5
  )
  np.testing.assert_allclose(
    out["root_ang_vel_w"], np.tile([0, 0, 1], (4, 1)), atol=1e-5
  )
  np.testing.assert_allclose(out["joint_vel"], 2, atol=1e-4)


def test_ik_recovers_all_dr02_joints():
  import torch
  from mjlab.utils.forward_kinematics import ForwardKinematics
  from mjlab.utils.lab_api.math import matrix_from_quat

  from supermimic.utils.analytic_ik import AnalyticIK

  model = get_spec().compile()
  bodies = torch.arange(1, model.nbody)
  rows = torch.tensor([model.body(name).id - 1 for name in TRACKING_BODIES])
  adrs = torch.tensor(model.jnt_qposadr[1:].copy())
  fk = ForwardKinematics(model, bodies, adrs, rows)
  ik = AnalyticIK(model, bodies, adrs, rows, "cpu", torch.float32)
  q = torch.zeros((2, 29))
  vel = torch.full_like(q, 0.1)
  zero = torch.zeros((2, 3))
  _, quat, _, avel = fk(
    zero, torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1), q, zero, zero, vel
  )
  actual_q, actual_vel = ik(matrix_from_quat(quat), avel)
  torch.testing.assert_close(actual_q, q, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(actual_vel, vel, atol=1e-5, rtol=1e-5)


def test_dr02_tasks_use_local_data_and_root_anchor():
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.scripts.train import TrainConfig

  for rep in ("GenCoord", "MaxCoord"):
    task = f"SuperMimic-{rep}-DR02"
    cfg = load_env_cfg(task)
    assert cfg.commands["motion"].anchor_body_name == "base_link"
    assert cfg.commands["motion"].body_names == TRACKING_BODIES
    assert TrainConfig.from_task(task).registry_name is None
    assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(0.02)
