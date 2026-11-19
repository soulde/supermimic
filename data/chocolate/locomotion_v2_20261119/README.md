# Chocolate locomotion supplement v2 — 2026-11-19

This is the default motion set for new Chocolate tasks. Existing datasets,
checkpoints, playback snapshots and the stopped training run are preserved.

| Component | Clips |
|---|---:|
| Original RGMT flat subset | 29 |
| Missing LaFAN1 Chocolate walks | 11 |
| Missing LaFAN1 Chocolate runs | 3 |
| Additional KIT flat-ground gaits | 13 |
| Total | 56 |

The KIT additions comprise 11 walks (straight, turning, backward, and different
speeds), one run and one walk/run transition. Across both sources there are
31 locomotion clips, 74.88 minutes out of 154.38 total minutes (48.51% of frames;
previously 18.08%). These percentages describe dataset content, not the actual
probabilities produced by return-adaptive sampling.

`root_state/` holds 50 Hz mjlab-compatible training NPZs. `raw_added/` holds
byte-identical copies of the 27 source additions. `manifest.json` records every
source, hash, output name and model validation result, plus excluded candidates.
`validation.json` records whole-set MotionLoader/FK/hash checks.

Sources:
- `/home/jvwei/datasets/lafan1_retargeted/chocolate_all_20261024/amp_npz50`
- `/home/jvwei/datasets/RGMT/retargeted/chocolate/KIT/npz50`

Four LaFAN identities already in the original set were skipped even though their
retarget versions differ, avoiding duplicate motion identities. KIT files with
stairs, supports, tables, handrails, beams, Nordic poles, or stylized Egyptian
walking were excluded. Ordinary gait starts/stops are retained without trimming.
The short KIT `run02` clip is 1.2 seconds; its duration is recorded rather than
silently extending or looping it.

All additions passed names, array shape, 50 Hz, finite-value, unit-quaternion,
joint-limit and sampled tracked-body FK checks. The source LaFAN manual-review
file does not exclude any selected walk/run clip. These checks establish model
compatibility, not dynamic feasibility or visually natural foot contact. No new
training, visual assessment or gait-quality claim is implied by adding files.

Reproduce into a NEW destination (existing destinations are refused):

```bash
source .venv/bin/activate
python scripts/prepare_chocolate_locomotion.py <new-dataset-directory>
```

The script uses the checked selection reports under
`docs/investigations/chocolate-locomotion/`. Future training can use
`scripts/pueue/chocolate_gencoord_train_locomotion_v2.sh`; it has not been submitted.
The historical wrapper for Pueue 789 intentionally still names its original data.
