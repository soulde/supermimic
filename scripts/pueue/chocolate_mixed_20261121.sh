#!/usr/bin/env bash
set -euo pipefail
cd /home/jvwei/supermimic
source /home/jvwei/supermimic/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=disable
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=2
export MPLCONFIGDIR=/home/jvwei/supermimic/.cache/matplotlib
export XDG_CACHE_HOME=/home/jvwei/supermimic/.cache
export TORCHINDUCTOR_CACHE_DIR=/home/jvwei/supermimic/.cache/torchinductor
export TRITON_CACHE_DIR=/home/jvwei/supermimic/.cache/triton
run_id=chocolate_mixed_20261121_seed42
output=/home/jvwei/supermimic/logs/launches/$run_id
mkdir -p "$(dirname "$output")"
mkdir "$output"
export WANDB_DIR="$output"
exec > >(tee "$output/train.log") 2>&1
git rev-parse HEAD > "$output/source-commit.txt"
git diff --binary > "$output/source.diff"
git -C .deps/mjlab_research rev-parse HEAD > "$output/mjlab-commit.txt"
tar --exclude=__pycache__ -czf "$output/source.tar.gz" src pyproject.toml uv.lock scripts/pueue
printf 'Run: %s\nWorking directory: %s\nPython: %s\n' "$run_id" "$PWD" "$(command -v python)"
python - <<'PY'
import subprocess,torch,warp as wp,mujoco
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if active:
    raise SystemExit(f'Refusing to occupy a GPU with existing compute processes: {active}')
wp.init()
assert wp.is_cuda_available(), 'Warp CUDA is unavailable'
print('Runtime:',torch.__version__,wp.__version__,mujoco.__version__)
print('GPU:',torch.cuda.get_device_name())
PY
exec python -u src/supermimic/scripts/train.py SuperMimic-GenCoord-Chocolate \
  --device cuda:0 --num-envs 4096 --env.seed 42 \
  --motion-file '/home/jvwei/supermimic/data/chocolate/locomotion_v2_20261119/root_state/*.npz' \
  --runner.checkpoint-dir /home/jvwei/supermimic/logs/checkpoints/chocolate_motion_to_mixed_20261121 \
  --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 \
  --runner.run-name "$run_id" --runner.max-iterations 300000 \
  --runner.buffer-size 1000 --runner.replay-ratio 16 \
  --runner.wm.num-batches 10 --runner.wm.batch-size 2048 --runner.wm.horizon 8 \
  --runner.policy.num-batches 1 --runner.policy.batch-size 4096 --runner.policy.horizon 32 \
  --runner.save-interval 1000 --runner.log-interval 100
