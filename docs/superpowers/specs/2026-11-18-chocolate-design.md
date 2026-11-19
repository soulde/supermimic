# Chocolate integration

Implement on `develop`, as requested. Reuse the existing Chocolate MJCF, meshes,
model physics from `~/chocolate_training`. Per the user's later direction,
reuse the Chocolate controller in `~/amp_go2-main` rather than estimating gains.
Register GenCoord and MaxCoord Chocolate tasks without changing G1 defaults.
Convert the already selected RGMT LaFAN1 subset to the upstream root-state motion
schema, explicitly checking names and reordering joint columns to MJCF order.
Never overwrite the original or copied reference data. Keep converted data local.

Using the existing MJCF is preferable to reconverting URDF because it preserves
provided collision geometry and inertias. Root state comes from `torso_link`;
quaternions are wxyz and the expected control rate is 50 Hz. Preserve MJCF inertia
and armature, read effort limits from the source URDF, and copy AMP Kp/Kd, neutral
pose, action scale 0.5, physics timestep 0.005 and decimation 4 unchanged.
Track 12 bodies partitioning all hinges into two/three-joint chains for analytic IK.

Validate model compilation, conversion errors, joint/body ordering, CPU FK against
MuJoCo, task configurations, and a small environment smoke test if the available
runtime supports the required upstream mjlab version. No formal training is requested.
