"""Explicit, safe DR02 motion adapters for official and named NPZ layouts."""

import json
from collections.abc import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.assets.dr02 import ROBOT, ROOT_BODY, model_joint_names
from supermimic.utils.motion_conversion import convert_named_motion


def convert_motion(
  data: Mapping, *, source_format: str = "named"
) -> dict[str, np.ndarray]:
  """Convert 50 Hz clips; GMR NPZ quaternions are wxyz (PKL is not supported).

  Headerless BFS or GMR layouts require an explicit format, never a shape guess.
  The two neck joints stay fixed as in the official 29-action URDF/config.
  """
  try:
    if source_format == "gmr_npz":
      return _gmr_motion(data)
    if source_format == "named":
      named = dict(data)
    elif source_format == "official_bfs":
      named = dict(data)
      layout = ROBOT["official_bfs"]
      for key in ("joint_names", "body_names"):
        if key in named and np.asarray(named[key]).tolist() != layout[key]:
          raise ValueError(f"{key} conflicts with the official BFS layout")
        named[key] = np.array(layout[key])
    else:
      raise ValueError(f"Unknown DR02 source format: {source_format}")
    fps = np.asarray(named["fps"])
    if fps.size != 1:
      raise ValueError("Expected a single frame rate")
    named["fps"] = fps.reshape(())
    return convert_named_motion(
      named, joint_names=model_joint_names(), root_body=ROOT_BODY
    )
  except KeyError as exc:
    raise ValueError(f"Missing DR02 motion field: {exc.args[0]}") from exc


def _gmr_motion(data: Mapping) -> dict[str, np.ndarray]:
  fps = np.asarray(data["fps"])
  if fps.size != 1 or not np.isfinite(fps).all() or float(fps.reshape(())) != 50:
    raise ValueError("DR02 motions must be sampled at 50 Hz")
  expected = model_joint_names()
  names = np.asarray(data.get("joint_names", ROBOT["gmr_joint_names"]))
  if names.ndim == 0 and names.dtype.kind == "U":
    names = np.asarray(json.loads(str(names)))
  if names.ndim != 1 or names.dtype.kind != "U":
    raise ValueError("joint_names must be a string list or JSON string list")
  names = names.tolist()
  if len(names) != len(set(names)) or set(names) != set(expected):
    raise ValueError("GMR joint names do not match DR02")
  q = np.asarray(data["dof_pos"], dtype=np.float32)
  if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] != len(names):
    raise ValueError("GMR dof_pos needs at least two frames and all 29 joints")
  n = q.shape[0]
  pos = np.asarray(data["root_pos"], dtype=np.float32)
  quat = np.asarray(data["root_rot"], dtype=np.float32)
  if pos.shape != (n, 3) or quat.shape != (n, 4):
    raise ValueError("Invalid GMR root pose dimensions")
  if not all(np.isfinite(a).all() for a in (q, pos, quat)):
    raise ValueError("Nonfinite GMR state")
  if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-3):
    raise ValueError("GMR NPZ root_rot must be unit wxyz quaternions")
  q = q[:, [names.index(name) for name in expected]]
  lo = np.maximum(np.arange(n) - 1, 0)
  hi = np.minimum(np.arange(n) + 1, n - 1)
  rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
  omega = (rot[hi] * rot[lo].inv()).as_rotvec() / ((hi - lo)[:, None] * 0.02)
  return {
    "fps": np.array(50, dtype=np.float32),
    "joint_names": np.array(expected),
    "joint_pos": q,
    "joint_vel": np.gradient(q, 0.02, axis=0).astype(np.float32),
    "root_pos_w": pos.copy(),
    "root_quat_w": quat.copy(),
    "root_lin_vel_w": np.gradient(pos, 0.02, axis=0).astype(np.float32),
    "root_ang_vel_w": omega.astype(np.float32),
  }
