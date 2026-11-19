# Chocolate training launch — 2026-11-18

User requested the official G1 default training scale. Work is on `develop`.
Only one GPU job is scheduled at a time; existing tasks are left untouched.

## Environment

- Directory: `/home/jvwei/supermimic`
- Environment: `/home/jvwei/supermimic/.venv` (activated explicitly by wrappers)
- Task: `SuperMimic-GenCoord-Chocolate`
- Device: `cuda:0`, RTX 5000 Ada 32 GB, driver 570.86.10
- MuJoCo: 4.0.1; PyTorch: 2.9.0+cu128 (preexisting shared runtime)
- Warp: official `1.19.0+cu12` wheel from NVIDIA's GitHub release; the default
  CUDA 13 build is incompatible with this driver. System driver is unchanged.
- Local motion source: `data/chocolate/rgmt_lafan1_flat/root_state/*.npz`
- W&B: offline; no external artifact pruning in offline mode
- Seed: 42; CPU math threads: 4; inductor compile workers: 2

## Configuration

The smoke test uses the full training sizes below, for 40 iterations, logging
every four steps and checkpointing every 16. It must succeed before formal training.

| Parameter | Formal value |
|---|---:|
| Simulation environments | 4096 |
| Iterations | 1,000,000 |
| Replay buffer time slots | 1000 |
| Replay ratio | 16 |
| World-model batches / batch size / horizon | 10 / 2048 / 8 |
| Policy batches / batch size / horizon | 1 / 4096 / 32 |
| Dynamics hidden dimensions | 2048, 2048, 2048 |
| Actor hidden dimensions | 2048, 1024, 512, 256 |
| Critic hidden dimensions | 256, 128 |
| Formal log / checkpoint interval | 100 / 1000 |

Wrappers are in `scripts/pueue/`. Each launch refuses to reuse its launch
output directory, records the source commit/diff and an archive including new
source files, and keeps stdout in `logs/launches/<run_id>/train.log`.
The runner prints its timestamped checkpoint directory under
`logs/SuperMimic-GenCoord-Chocolate/` in the launch log.

If CUDA OOM occurs, do not retry unchanged; record reduced sizes here before
submitting a new task. Throughput and expected duration will be estimated from
successful training iterations rather than compilation time.

## Launch ledger

- Pueue 787: official-size GPU smoke test, launched 2026-11-18 21:54:30 +08:00.
  Wrapper: `scripts/pueue/chocolate_gencoord_smoke.sh`.
  Launch output: `logs/launches/chocolate_gencoord_smoke_20261118_2148/`.
- Pueue 787 exited with code 1: PyTorch 2.9 inductor read the legacy TF32 flag
  after mjlab had selected the new precision API; simulation also reported
  constraint overflow with G1 allocations. Its outputs are retained.
- Added a 2.9-only TF32 compatibility branch (other versions unchanged), covered
  by a reproducing regression test. Increased Chocolate contact/constraint
  allocations from 35/250 to 128/1024; model physics and controller are unchanged.
- Pueue 788: corrected official-size smoke, launched 21:59:00 +08:00; output
  `logs/launches/chocolate_gencoord_smoke_v2_20261118_2159/`.
- Pueue 788 passed (21:59:00–22:02:23 +08:00): 40 iterations, finite
  world-model/policy losses and finite saved checkpoint tensors. No constraint
  overflow. Last `Loss/state=0.285`, `Policy/reward=1.3529`.
  Checkpoints: `logs/SuperMimic-GenCoord-Chocolate/2026-11-18_21-59-12/`.
  Verification: `logs/launches/chocolate_gencoord_smoke_v2_20261118_2159/validation.json`.
- Formal Pueue 789 launched 22:02:46 +08:00, label
  `chocolate-gencoord-official-seed42`, using the exact formal sizes above.
  Output: `logs/launches/chocolate_gencoord_20261118_seed42/`.

## Initial formal-run verification (22:04 +08:00)

Pueue 789 remains Running and has passed iteration 300. The recorded checkpoint
folder is `logs/SuperMimic-GenCoord-Chocolate/2026-11-18_22-02-56/`; initial
world-model, actor and critic files exist. The first trained checkpoint will
replace the latest files at iteration 1000; offline artifact versions preserve
periodic outputs. Smoke-trained checkpoint files were independently loaded and
checked for finite tensors before launching the formal run.

At the iteration-300 log: world-model state loss 0.0541, policy reward 2.7729,
gradient norm 1.7157; all reported learning metrics are finite. Whole-card GPU
memory is approximately 24.5 GB including desktop applications. Warm iteration
blocks take about 22 seconds per 100 iterations: a rough 2–3 days for 1M,
subject to changing simulation/learning load. No constraint-buffer overflow or
CUDA OOM has occurred since the corrected smoke test.

Occasional Newton solver and line-search iteration-limit warnings are present
with the base task's 10/20 iteration limits (3/13 messages over the first ~200
steps); these are retained in the logs. This is distinct from the earlier
constraint-buffer overflow. No running task was stopped or hidden to remove
warnings. Convergence and longer-run stability remain to be monitored.

Additional runtime fixes are covered by the test suite: 234 passed, with the
expected PyTorch 2.9 legacy-TF32 deprecation warning. No model gains were retuned.

Monitor with `pueue log 789 --lines 60` or `pueue follow 789`. The source wrapper,
source archive, runtime versions, full command and W&B offline config make the
run configuration recoverable without relying on the interactive shell.

## Stopped for Viser playback — 2026-11-19

At the user's request, Pueue 789 was stopped with SIGINT at 09:13:45 +08:00.
The task and all prior outputs remain; it is marked Killed rather than completed.
The latest saved model files (09:09) were copied into the independent, SHA-256
verified snapshot `logs/playback/chocolate_latest_20261119_0916/`. Every loaded
checkpoint tensor was finite. The original training config was recovered from
the offline W&B run record and stored as the snapshot's `run_config.json`.

Viser playback runs in tmux session `chocolate-viser`, using the socket
`/tmp/clawdbot-tmux-sockets/clawdbot.sock`, with one environment on CUDA.
The service binds to loopback at <http://127.0.0.1:8080> (HTTP 200 verified).
Default task is `motion`; the Motion Clip dropdown selects among the 29 clips.
The velocity encoder was not trained, so it should not be used to assess this run.

Wrapper: `scripts/tmux/play_chocolate.sh`. The local play entry point accepts
`--checkpoint-dir` containing `actor.pt`, `world_model.pt`, and `run_config.json`;
it does not require uploading or contacting W&B. Monitor with:

```bash
tmux -S /tmp/clawdbot-tmux-sockets/clawdbot.sock attach -t chocolate-viser
tmux -S /tmp/clawdbot-tmux-sockets/clawdbot.sock capture-pane -p -t chocolate-viser -S -100
```

### Tailscale access

At the user's request, Viser is also available at <http://100.85.223.50:8080>.
A `socat` relay in tmux window `chocolate-viser:tailnet` binds specifically to
this host's Tailscale IPv4 and accepts the Tailscale `100.64.0.0/10` source range.
The model process remains on loopback and was not restarted. No LAN/public
interface or firewall configuration was changed. HTTP and WebSocket ping/pong
through the Tailscale address were verified locally; remote peers still need
access allowed by their existing tailnet ACLs.

Wrapper: `scripts/tmux/chocolate_viser_tailnet.sh`.
