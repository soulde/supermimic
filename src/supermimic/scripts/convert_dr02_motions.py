"""Convert DR02 NPZ clips into a new, checksum-recorded motion directory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from supermimic.utils.dr02_motion import convert_motion


def convert_directory(source: Path, destination: Path, *, source_format: str = "named"):
  source, destination = (
    source.expanduser().resolve(),
    destination.expanduser().resolve(),
  )
  if destination.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
  files = [source] if source.is_file() else sorted(source.glob("*.npz"))
  if not files:
    raise ValueError(f"No NPZ clips found: {source}")
  clips = []
  for path in files:
    with np.load(path, allow_pickle=False) as data:
      clips.append((path, convert_motion(data, source_format=source_format)))
  destination.mkdir(parents=True, exist_ok=False)
  records = []
  for path, motion in clips:
    target = destination / path.name
    with target.open("xb") as stream:
      np.savez_compressed(stream, **motion)
    records.append(
      {
        "file": path.name,
        "source": str(path),
        "frames": len(motion["joint_pos"]),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
      }
    )
  manifest = {
    "source_format": source_format,
    "fps": 50,
    "quaternion_order": "wxyz",
    "files": records,
  }
  (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  return manifest


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("destination", type=Path)
  parser.add_argument(
    "--source-format", choices=("named", "official_bfs", "gmr_npz"), default="named"
  )
  args = parser.parse_args()
  result = convert_directory(
    args.source, args.destination, source_format=args.source_format
  )
  print(f"Converted {len(result['files'])} DR02 clips to {args.destination}")


if __name__ == "__main__":
  main()
