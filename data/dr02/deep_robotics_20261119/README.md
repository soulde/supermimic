# DR02 motion bundle — 2026-11-19

35 clips, 232,751 frames at 50 Hz: **77.58 minutes**. All originals are retained
under `raw/`; SuperMimic root/joint-state files are under `root_state/`.
`manifest.json` records source paths, formats, hashes, model checks and exclusions.
`validation.json` records whole-set loader/FK/hash checks.

| Source | Clips |
|---|---:|
| Official FK walking (`walk1_subject1`) | 1 |
| Official GMR NPZ bow, boxing, dance, wave | 4 |
| Compatible local LaFAN walking/running/sprinting | 17 |
| Compatible local KIT gaits | 13 |

The official project is pinned to commit
`2ebc666f50dce859bcc24d1eed356a9c8b77ceb8` and uses the BSD-3-Clause license
retained with the DR02 assets. The official pick-up-box clip is excluded for
external-object interaction. Local stairs, support/table/handrail/beam, Nordic
pole and stylized walking candidates are excluded. A local alternative of the
already included official walking identity is skipped to avoid duplication.

The official headerless FK data uses an explicit documented BFS name table;
it is not treated as model-order data. Official GMR **NPZ** root rotations are
wxyz and scalar JSON joint-name strings are safely parsed. Positions/joints
are preserved, and velocities are differentiated at 50 Hz. Pickle files (whose
rotation convention differs) are not loaded.

All additions passed format, finite-state and joint-limit checks. Body-state
sources additionally passed sampled model FK checks; raw GMR clips have no
source body-state arrays to compare against. Whole-set FK returned finite
states at 100 sampled frames. These are model-compatibility checks, not a
visual/dynamic gait-quality certification. Some KIT clips include starts/stops,
and the short run clip is retained without artificial extension.

Rebuild into a new versioned directory by adapting the destination constant in
`scripts/prepare_dr02_motions.py`; existing destinations are refused. The pinned
upstream checkout must contain the five official example NPZs and source model.
All local source datasets and Chocolate's dataset/checkpoints are unchanged.
