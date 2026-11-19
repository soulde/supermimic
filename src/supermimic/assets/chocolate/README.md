# Chocolate assets

The model and referenced meshes were copied from
`~/chocolate_training/source/chocolate_asset/description/`.
`robot.json` records source paths and SHA-256 hashes.

The robot MJCF retains source link transforms, mass, inertia, joint limits,
armatures and primitive collision shapes. Scene lights, textures, simulation
options and motor actuators were removed; mjlab owns the scene and actuators.
A torso IMU site with gyro, velocimeter and accelerometer was added.

At the user's request, Kp/Kd, initial pose and action scale are copied unchanged
from `amp_go2-main/legged_gym/legged_gym/envs/chocolate/chocolate_amp_config.py`.
Effort and velocity metadata come from the Chocolate URDF, not the separate
Isaac Lab profile. MuJoCo applies the per-joint effort limits. The velocity
limits are recorded as model metadata, not implemented as a torque-speed curve.
No gain estimation or hardware validation was performed.

All 23 joints are actuated; 12 tracking bodies partition the tree into the
two/three-hinge chains required by SuperMimic's analytic IK. Fixed camera,
toe and wrist frames remain in the model but are not separate tracking targets.
