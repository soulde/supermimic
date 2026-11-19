"""Prepare a versioned DR02 bundle from pinned official data and checked local gaits."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np

from supermimic.assets.dr02 import ROBOT, TRACKING_BODIES, get_spec
from supermimic.utils.dr02_motion import convert_motion

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / ".deps/deep-robotics-mimic"
DESTINATION = REPO / "data/dr02/deep_robotics_20261119"
LAFAN = Path("/home/jvwei/datasets/lafan1_retargeted/lafan1_dr02/amp_npz50")
KIT = Path("/home/jvwei/datasets/RGMT/retargeted/dr02/KIT/npz50")


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_model(data, motion, model):
  q = motion["joint_pos"]
  excess = float(
    max(0, np.maximum(model.jnt_range[1:, 0] - q, q - model.jnt_range[1:, 1]).max())
  )
  if excess > 1e-3:
    raise ValueError(f"Joint limit excess: {excess} rad")
  result = {"max_joint_limit_excess_rad": excess}
  if "body_names" in data:
    names = np.asarray(data["body_names"]).tolist()
  elif "body_pos_w" in data:
    names = ROBOT["official_bfs"]["body_names"]
  else:
    return result
  state = mujoco.MjData(model)
  ids = [model.body(name).id for name in TRACKING_BODIES]
  rows = [names.index(name) for name in TRACKING_BODIES]
  pos_error, quat_error = 0.0, 0.0
  for t in np.linspace(0, len(q) - 1, 11, dtype=int):
    state.qpos[:3] = motion["root_pos_w"][t]
    state.qpos[3:7] = motion["root_quat_w"][t]
    state.qpos[7:] = q[t]
    mujoco.mj_forward(model, state)
    pos_error = max(
      pos_error, float(np.abs(state.xpos[ids] - data["body_pos_w"][t, rows]).max())
    )
    quat_error = max(
      quat_error,
      float(
        np.abs(
          1 - np.abs(np.sum(state.xquat[ids] * data["body_quat_w"][t, rows], axis=-1))
        ).max()
      ),
    )
  if pos_error > 1e-4 or quat_error > 1e-5:
    raise ValueError(
      f"Model FK mismatch: {pos_error} m / {quat_error} quaternion dot error"
    )
  return result | {
    "sampled_fk_position_error_m": pos_error,
    "sampled_quaternion_dot_error": quat_error,
  }


def main():
  import subprocess

  if DESTINATION.exists():
    raise FileExistsError(f"Refusing existing dataset: {DESTINATION}")
  commit = subprocess.check_output(
    ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
  ).strip()
  if commit != ROBOT["provenance"]["commit"]:
    raise ValueError("Upstream checkout does not match the model provenance")
  entries = [
    (
      UPSTREAM / "dataset/gmr/walk1_subject1.npz",
      "walk1_subject1.npz",
      "official_bfs",
      "official_fk",
    )
  ]
  for name in ("bow", "boxing", "dance1_subject1", "wave_hand"):
    entries.append(
      (
        UPSTREAM / f"dataset/raw/npz/{name}.npz",
        name + ".npz",
        "gmr_npz",
        "official_gmr",
      )
    )
  excluded = [
    {
      "file": "dataset/gmr/A5_-_pick_up_box_stageii.npz",
      "reason": "External box interaction; also exclude its raw source",
    }
  ]
  used = {name for _, name, _, _ in entries}
  for path in sorted(LAFAN.glob("*.npz")):
    if not re.match(r"^(walk|run|sprint)", path.stem):
      continue
    if path.name in used:
      excluded.append(
        {
          "file": str(path),
          "reason": "Keep authoritative official motion identity; avoid duplicate retarget",
        }
      )
      continue
    entries.append((path, path.name, "named", "local_lafan_locomotion"))
    used.add(path.name)
  for path in sorted(KIT.rglob("*.npz")):
    if not re.search(r"(walk|run|sprint)", path.stem, re.I):
      continue
    if re.search(
      r"(support|table|beam|handrail|stairs|nordic|egyptian)", path.stem, re.I
    ):
      excluded.append(
        {
          "file": str(path),
          "reason": "External support/obstacle/prop interaction or stylized gait",
        }
      )
      continue
    name = "kit_" + str(path.relative_to(KIT)).replace("/", "__")
    entries.append((path, name, "named", "local_kit_locomotion"))
  model = get_spec().compile()
  prepared = []
  for path, name, fmt, group in entries:
    try:
      with np.load(path, allow_pickle=False) as data:
        motion = convert_motion(data, source_format=fmt)
        validation = validate_model(data, motion, model)
    except (ValueError, KeyError) as exc:
      if group.startswith("official"):
        raise
      excluded.append({"file": str(path), "reason": str(exc)})
      continue
    prepared.append((path, name, fmt, group, motion, validation))
  (DESTINATION / "raw").mkdir(parents=True, exist_ok=False)
  (DESTINATION / "root_state").mkdir()
  records = []
  for path, name, fmt, group, motion, validation in prepared:
    raw, target = DESTINATION / "raw" / name, DESTINATION / "root_state" / name
    shutil.copy2(path, raw)
    assert digest(raw) == digest(path)
    with target.open("xb") as stream:
      np.savez_compressed(stream, **motion)
    records.append(
      {
        "file": name,
        "source": str(path),
        "source_format": fmt,
        "group": group,
        "frames": len(motion["joint_pos"]),
        "source_sha256": digest(path),
        "output_sha256": digest(target),
        "validation": validation,
      }
    )
  summary = {
    "clips": len(records),
    "frames": sum(r["frames"] for r in records),
    "minutes": sum(r["frames"] for r in records) / 50 / 60,
    "fps": 50,
  }
  manifest = {
    "summary": summary,
    "upstream_commit": commit,
    "selection": "Official non-interaction examples plus compatible local locomotion; compatibility checks do not certify dynamic feasibility or natural gait.",
    "files": records,
    "excluded": excluded,
  }
  (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(json.dumps(summary, indent=2))
  print("Excluded candidates:", len(excluded))


if __name__ == "__main__":
  main()
