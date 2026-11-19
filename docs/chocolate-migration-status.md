# Chocolate migration status

**Status: migration successful (2026-11-19, develop).**

This milestone concerns the MJLab/SuperMimic engineering integration. It does
not claim that the learned gait is finished or meets a hardware deployment bar.

Validated scope:

- Self-contained Chocolate MJCF and 20 mesh assets; model inertias/armatures and
  URDF effort limits retained. AMP controller and action scale reused unchanged.
- GenCoord and MaxCoord task registration, CPU reset/step and model forward /
  backward checks; MaxCoord analytic IK recovers all 23 joint states.
- Official-size GenCoord GPU smoke and a prior 4096-environment training run
  exceeding 174,000 iterations with finite learning metrics and saved checkpoints.
- Local checkpoint configuration recovery, Viser playback and verified
  HTTP/WebSocket access through the optional Tailscale relay.
- Versioned locomotion data union: 56 clips, 463,128 frames at 50 Hz; whole-set
  loader/FK and source/output checksums verified. Original data/checkpoints kept.
- Fresh verification before this commit: 238 tests passed; Ruff lint and format
  checks passed. Earlier wheel/sdist builds and packaged-model compilation passed.

The prior training was stopped at the user's request. Pueue 790 is the new
locomotion-set GPU smoke test; the fresh formal run will start only after its
losses/checkpoints have been verified. The new experiment uses the official G1
training scale and seed 42, with an independent output directory.

Operational detail and limitations are in `chocolate-training.md` and
`data/chocolate/locomotion_v2_20261119/README.md`. NPZ data, checkpoints, runtime
logs, environments and dependency checkouts are excluded from the commit.
