# Chocolate RGMT LaFAN1 flat-ground subset

Source: `/home/jvwei/datasets/RGMT/retargeted/chocolate/lafan1/npz50`.

50 Hz NPZ files copied without modification. Selection is conservative and based on action categories, not frame-by-frame visual review. Floor contact is permitted. Obstacles, external pushes, potential handheld props, and ambiguous mixed activities are excluded. `fight` is retained as an individual motion category; partner contact has not been visually verified.

See `manifest.json` for every retained/excluded file, reason, duration, and source SHA-256. Source data is unchanged.

The `root_state/` directory contains derived files for the research mjlab motion loader. Joint order is checked against the Chocolate MJCF; sampled tracking-body FK matches the source body states to within `5.98e-7 m`. See `docs/chocolate.md` at the repository root for conversion and validation details. The original files in this directory remain unmodified.
