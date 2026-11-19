"""Official Deep Robotics DR02 model and nominal controller (BSD-3-Clause)."""

import json
from pathlib import Path

import mujoco

ASSET_DIR = Path(__file__).resolve().parent
ROBOT = json.loads((ASSET_DIR / "robot.json").read_text())
ROOT_BODY = ROBOT["root_body"]
TRACKING_BODIES = (
  "base_link",
  "body",
  "left_shoulder_x_link",
  "left_elbow_link",
  "left_wrist_x_link",
  "right_shoulder_x_link",
  "right_elbow_link",
  "right_wrist_x_link",
  "left_hip_x_link",
  "left_knee_link",
  "left_ankle_x_link",
  "right_hip_x_link",
  "right_knee_link",
  "right_ankle_x_link",
)
FOOT_GEOMS = r"(left|right)_ankle_x_link_collision_\d+"


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ASSET_DIR / "mjcf/dr02.xml"))


def model_joint_names() -> list[str]:
  return [j.name for j in get_spec().joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]


def get_robot_cfg():
  """Use the official nominal gains, effort limits, armatures and neutral pose."""
  from mjlab.actuator import BuiltinPositionActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(name,),
      stiffness=joint["stiffness"],
      damping=joint["damping"],
      effort_limit=joint["effort_limit"],
      armature=joint["armature"],
    )
    for name, joint in ROBOT["joints"].items()
  )
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, ROBOT["root_height"]),
      joint_pos={name: joint["default_pos"] for name, joint in ROBOT["joints"].items()},
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=actuators, soft_joint_pos_limit_factor=0.95
    ),
  )
