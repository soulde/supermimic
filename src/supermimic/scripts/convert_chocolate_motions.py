"""Convert a directory of named RGMT clips without overwriting existing outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from supermimic.utils.chocolate_motion import convert_motion


def convert_directory(source: Path, destination: Path) -> dict:
  source, destination = (
    source.expanduser().resolve(),
    destination.expanduser().resolve(),
  )
  if destination.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
  files = sorted(source.glob("*.npz"))
  if not files:
    raise ValueError(f"No NPZ clips found in {source}")
  # Validate every clip before creating any output. Only root/joint state is retained.
  clips = []
  for path in files:
    with np.load(path, allow_pickle=False) as archive:
      clips.append((path, convert_motion(archive)))
  destination.mkdir(parents=True, exist_ok=False)
  records = []
  for path, motion in clips:
    target = destination / path.name
    with target.open("xb") as stream:
      np.savez_compressed(stream, **motion)
    records.append(
      {
        "file": path.name,
        "frames": len(motion["joint_pos"]),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
      }
    )
  manifest = {
    "source": str(source),
    "fps": 50,
    "quaternion_order": "wxyz",
    "root_body": "torso_link",
    "joint_names": clips[0][1]["joint_names"].tolist(),
    "files": records,
  }
  (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  return manifest


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("destination", type=Path)
  args = parser.parse_args()
  manifest = convert_directory(args.source, args.destination)
  print(f"Converted {len(manifest['files'])} clips to {args.destination}")


if __name__ == "__main__":
  main()
