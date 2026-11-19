# Chocolate Integration Implementation Plan

**Goal:** Add Chocolate models, motion conversion, and two SuperMimic tasks on develop.
**Architecture:** Package local robot assets; adapt existing observation factories;
convert RGMT files to the upstream motion schema without changing the loader.
**Spec:** `docs/superpowers/specs/2026-11-18-chocolate-design.md`

- [x] Add model and converter regression tests; confirm they fail before implementation.
- [x] Copy model resources and AMP controller metadata with provenance; implement asset factory.
- [x] Implement safe motion conversion with explicit name, shape, rate and finite checks.
- [x] Register Chocolate variants and use local motion defaults without W&B downloads.
- [x] Convert selected data to a new directory and verify all clips and FK compatibility.
- [x] Run tests/style checks and environment smoke where supported; document commands and limits.

Use the current checkout as requested by the user. Do not change the external MJLab
installation, source assets, datasets, GPU jobs or existing experiment outputs.

## Verification and implementation decisions

- `python -m pytest -q`: 232 passed. Ruff checks and format checks pass.
- Both CPU environments reset/stepped; both small actor/world models propagated
  finite gradients and saved/loaded a temporary checkpoint.
- Wheel and sdist built successfully; extracted wheel model compiled with all
  20 mesh resources present.
- Tracked bodies deliberately exclude fixed frames and split the hinges into
  supported 2/3-joint IK chains; a failing IK regression demonstrated why.
- Action scale is expressed as a per-joint dictionary (all values remain 0.5)
  because the runner expects mjlab to materialize a tensor rather than a float.
- Source URDF and the current MJCF have differing fixed camera frames; the
  camera is not tracked, and all tracked frames matched source data in FK checks.
- No formal training or GPU validation was run. The local dependency environment
  borrows PyTorch 2.9.0; it is not a lockfile-equivalent 2.14 environment.
- Code review found no blocking issue; velocity limits remain metadata rather
  than a simulated torque-speed envelope, as documented with the asset.
