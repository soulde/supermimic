#!/usr/bin/env bash
set -euo pipefail
cd /home/jvwei/supermimic
source /home/jvwei/supermimic/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=disable
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=2
export MPLCONFIGDIR=/home/jvwei/supermimic/.cache/matplotlib
export XDG_CACHE_HOME=/home/jvwei/supermimic/.cache
export TORCHINDUCTOR_CACHE_DIR=/home/jvwei/supermimic/.cache/torchinductor
export TRITON_CACHE_DIR=/home/jvwei/supermimic/.cache/triton
exec python -u src/supermimic/scripts/play.py SuperMimic-GenCoord-Chocolate \
  --checkpoint-dir /home/jvwei/supermimic/logs/playback/chocolate_latest_20261119_0916 \
  --motion-file '/home/jvwei/supermimic/data/chocolate/rgmt_lafan1_flat/root_state/*.npz' \
  --device cuda:0 --viewer viser --host 127.0.0.1 --port 8080
