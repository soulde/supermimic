"""Convert named RGMT Chocolate body-state clips to mjlab root-state clips."""

from collections.abc import Mapping

import numpy as np

from supermimic.assets.chocolate import ROOT_BODY, model_joint_names


def _names(data: Mapping, key: str) -> list[str]:
  names = np.asarray(data[key])
  if names.ndim != 1 or names.dtype.kind != "U":
    raise ValueError(f"{key} must be a 1D array of strings")
  result = names.tolist()
  if len(set(result)) != len(result):
    raise ValueError(f"{key} contains duplicate names")
  return result


def convert_motion(data: Mapping) -> dict[str, np.ndarray]:
  """Validate 50 Hz RGMT data, select torso state, and reorder joints by name.

  RGMT NPZ body quaternions are wxyz, matching MuJoCo and mjlab. No resampling,
  coordinate transform, pose offset, or modification of input arrays is applied.
  """
  try:
    return _convert_motion(data)
  except KeyError as exc:
    raise ValueError(f"Missing RGMT field: {exc.args[0]}") from exc


def _convert_motion(data: Mapping) -> dict[str, np.ndarray]:
  fps = np.asarray(data["fps"])
  if fps.shape != () or not np.isfinite(fps) or float(fps) != 50:
    raise ValueError("Chocolate motions must be sampled at 50 Hz")
  joints, bodies = _names(data, "joint_names"), _names(data, "body_names")
  expected = model_joint_names()
  if set(joints) != set(expected):
    raise ValueError(f"Motion joints do not match Chocolate: {joints}")
  if ROOT_BODY not in bodies:
    raise ValueError(f"Missing root body: {ROOT_BODY}")
  joint_pos = np.asarray(data["joint_pos"])
  if joint_pos.ndim != 2 or joint_pos.shape[0] == 0:
    raise ValueError("joint_pos must contain a nonempty frame matrix")
  frames, root = joint_pos.shape[0], bodies.index(ROOT_BODY)
  order = [joints.index(name) for name in expected]
  result = {"fps": np.array(50, dtype=np.float32), "joint_names": np.array(expected)}
  for key in ("joint_pos", "joint_vel"):
    arr = np.asarray(data[key], dtype=np.float32)
    if arr.shape != (frames, len(joints)) or not np.isfinite(arr).all():
      raise ValueError(f"Invalid shape or nonfinite values in {key}")
    result[key] = arr[:, order]
  for source, target, width in (
    ("body_pos_w", "root_pos_w", 3),
    ("body_quat_w", "root_quat_w", 4),
    ("body_lin_vel_w", "root_lin_vel_w", 3),
    ("body_ang_vel_w", "root_ang_vel_w", 3),
  ):
    arr = np.asarray(data[source], dtype=np.float32)
    if arr.shape != (frames, len(bodies), width) or not np.isfinite(arr).all():
      raise ValueError(f"Invalid shape or nonfinite values in {source}")
    if width == 4 and not np.allclose(np.linalg.norm(arr, axis=-1), 1, atol=1e-3):
      raise ValueError("Body quaternions must be unit wxyz quaternions")
    result[target] = arr[:, root].copy()
  return result
