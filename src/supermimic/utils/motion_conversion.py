"""Shared validation for named 50 Hz body-state motion clips."""

from collections.abc import Mapping

import numpy as np


def _names(data: Mapping, key: str) -> list[str]:
  names = np.asarray(data[key])
  if names.ndim != 1 or names.dtype.kind != "U":
    raise ValueError(f"{key} must be a 1D array of strings")
  result = names.tolist()
  if len(set(result)) != len(result):
    raise ValueError(f"{key} contains duplicate names")
  return result


def convert_named_motion(
  data: Mapping, *, joint_names: list[str], root_body: str
) -> dict[str, np.ndarray]:
  """Extract a named root and reorder all joints without changing input arrays."""
  try:
    return _convert_motion(data, joint_names, root_body)
  except KeyError as exc:
    raise ValueError(f"Missing motion field: {exc.args[0]}") from exc


def _convert_motion(
  data: Mapping, expected: list[str], root_body: str
) -> dict[str, np.ndarray]:
  fps = np.asarray(data["fps"])
  if fps.shape != () or not np.isfinite(fps) or float(fps) != 50:
    raise ValueError("Robot motions must be sampled at 50 Hz")
  joints, bodies = _names(data, "joint_names"), _names(data, "body_names")
  if set(joints) != set(expected):
    raise ValueError(f"Motion joints do not match the robot: {joints}")
  if root_body not in bodies:
    raise ValueError(f"Missing root body: {root_body}")
  joint_pos = np.asarray(data["joint_pos"])
  if joint_pos.ndim != 2 or joint_pos.shape[0] == 0:
    raise ValueError("joint_pos must contain a nonempty frame matrix")
  frames, root = joint_pos.shape[0], bodies.index(root_body)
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
