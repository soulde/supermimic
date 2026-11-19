# DR02 Pro model

Model, meshes and nominal controls originate from
[DeepRoboticsLab/deep-robotics-mimic](https://github.com/DeepRoboticsLab/deep-robotics-mimic),
commit `2ebc666f50dce859bcc24d1eed356a9c8b77ceb8`. The upstream BSD-3-Clause license
is retained in `LICENSE`; `robot.json` records source hashes and layout provenance.

Adaptations:

- Remove the source's 31 motor actuators; mjlab creates 29 position actuators.
- Freeze `neck_z_joint` and `neck_y_joint` at zero, matching the official URDF's
  fixed neck and the official policy/data's 29 actions. Preserve neck/head mass
  and link transforms; no body is removed.
- Name existing collision geoms for entity queries and foot-friction events.
- Add a base-frame IMU site and gyro/velocimeter/accelerometer sensors.
- Keep source mass, inertia, collision geometry, joint axes and position limits.
- Apply the official training config's nominal PD gains, effort limits and
  armatures (including 0.01 for ankles/wrists), zero neutral pose, action scale
  0.5 and 0.9 m initial root height.

The original `RandomPDActuatorCfg`'s motor-strength/PD randomization and delayed
control are not transplanted into the built-in position servo. Velocity limits
are preserved as metadata, not a torque-speed envelope. This is a nominal MJLab
controller migration, not a claim of identical actuator dynamics or hardware
validation. Neither gains nor inertial parameters were estimated or retuned.

The 14 tracked bodies match the official list, root first, and cover the 29
controlled joints in two/three-hinge analytic IK chains. `base_link` is the
SuperMimic root-goal anchor rather than the upstream PPO task's torso `body`.
