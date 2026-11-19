"""Build a versioned Chocolate motion union from checked local retargets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from supermimic.utils.chocolate_motion import convert_motion

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "data/chocolate/rgmt_lafan1_flat"
LAFAN = Path("/home/jvwei/datasets/lafan1_retargeted/chocolate_all_20261024/amp_npz50")
KIT = Path("/home/jvwei/datasets/RGMT/retargeted/chocolate/KIT/npz50")
REPORTS = REPO / "docs/investigations/chocolate-locomotion"


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("destination", type=Path)
  destination = parser.parse_args().destination.resolve()
  if destination.exists():
    raise FileExistsError(f"Refusing existing dataset: {destination}")
  old_manifest = json.loads((BASE / "root_state/manifest.json").read_text())
  old_hashes = {r["file"]: r["output_sha256"] for r in old_manifest["files"]}
  entries = []
  for path in sorted((BASE / "root_state").glob("*.npz")):
    if digest(path) != old_hashes[path.name]:
      raise ValueError(f"Base dataset changed: {path}")
    with np.load(path, allow_pickle=False) as clip:
      frames = len(clip["joint_pos"])
    entries.append(dict(name=path.name, path=path, group="base", frames=frames))

  lafan = json.loads((REPORTS / "lafan_validation.json").read_text())
  kit = json.loads((REPORTS / "kit_validation.json").read_text())
  excluded = []
  for r in lafan:
    if r["already_present"]:
      excluded.append(
        dict(
          source=str(LAFAN / r["file"]),
          reason="Motion identity already present; keep its original retarget version",
        )
      )
      continue
    entries.append(
      dict(name=r["file"], path=LAFAN / r["file"], group="lafan_added", validation=r)
    )
  for r in kit:
    if not r["selected"]:
      excluded.append(dict(source=str(KIT / r["file"]), reason=r["reason"]))
      continue
    entries.append(
      dict(
        name="kit_" + r["file"].replace("/", "__"),
        path=KIT / r["file"],
        group="kit_added",
        validation=r,
      )
    )
  names = [r["name"] for r in entries]
  if len(names) != len(set(names)):
    raise ValueError("Duplicate output clip names")
  # Validate all added clips and retain only the compact root/joint arrays before writing.
  for entry in entries:
    if entry["group"] == "base":
      continue
    with np.load(entry["path"], allow_pickle=False) as clip:
      entry["converted"] = convert_motion(clip)
      entry["frames"] = len(entry["converted"]["joint_pos"])
    report = entry["validation"]
    error = report.get(
      "max_tracked_position_error_m", report.get("max_position_error_m")
    )
    if error > 1e-4 or report["max_joint_limit_excess_rad"] > 1e-3:
      raise ValueError(f"Incompatible model state: {entry['path']}")

  (destination / "root_state").mkdir(parents=True, exist_ok=False)
  (destination / "raw_added").mkdir()
  records = []
  for entry in entries:
    source = entry["path"]
    target = destination / "root_state" / entry["name"]
    if entry["group"] == "base":
      shutil.copy2(source, target)
    else:
      raw = destination / "raw_added" / entry["name"]
      shutil.copy2(source, raw)
      if digest(raw) != digest(source):
        raise ValueError(f"Copy verification failed: {source}")
      with target.open("xb") as stream:
        np.savez_compressed(stream, **entry["converted"])
    records.append(
      dict(
        file=entry["name"],
        source=str(source),
        group=entry["group"],
        frames=entry["frames"],
        duration_s=entry["frames"] / 50,
        source_sha256=digest(source),
        output_sha256=digest(target),
        validation=entry.get("validation"),
      )
    )
  summary = dict(
    clips=len(records),
    added_clips=sum(r["group"] != "base" for r in records),
    frames=sum(r["frames"] for r in records),
    duration_s=sum(r["duration_s"] for r in records),
    fps=50,
  )
  manifest = dict(
    summary=summary,
    base_dataset=str(BASE),
    selection="Preserve original clips; add missing LaFAN locomotion identities and KIT gaits without stairs, supports, handrails, props or stylized walking. Category and model checks, not a visual/physics feasibility certification.",
    files=records,
    excluded=excluded,
  )
  (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
