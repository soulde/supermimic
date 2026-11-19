"""Chocolate model and the unchanged controller from amp_go2-main."""

import json
from pathlib import Path

import mujoco

ASSET_DIR = Path(__file__).resolve().parent
XML_PATH = ASSET_DIR / "mjcf" / "chocolate.xml"
ROBOT = json.loads((ASSET_DIR / "robot.json").read_text())
ROOT_BODY = ROBOT["root_body"]
ACTION_SCALE = ROBOT["action_scale"]
FOOT_GEOMS = r"g_[lr]_ankle_roll(_front)?"
# Each tracked child spans two or three hinges from its nearest tracked parent,
# as required by MaxCoord's analytic IK. Fixed camera/toe/wrist frames are omitted.
TRACKING_BODIES = (
  "torso_link",
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
)


def get_spec() -> mujoco.MjSpec:
  """Load a fresh robot-only spec; mjlab adds position actuators."""
  return mujoco.MjSpec.from_file(str(XML_PATH))


def model_joint_names() -> list[str]:
  """Return the natural hinge order, also used by mjlab's FK and actions."""
  return [
    joint.name
    for joint in get_spec().joints
    if joint.type == mujoco.mjtJoint.mjJNT_HINGE
  ]


def model_body_names() -> tuple[str, ...]:
  return tuple(body.name for body in get_spec().bodies if body.name != "world")


def get_robot_cfg():
  """Preserve model inertia/armature; use AMP gains and URDF force limits."""
  from mjlab.actuator import BuiltinPositionActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
  from mjlab.utils.spec_config import CollisionCfg

  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(name,),
      stiffness=ROBOT["joints"][name]["stiffness"],
      damping=ROBOT["joints"][name]["damping"],
      effort_limit=ROBOT["joints"][name]["effort_limit"],
    )
    for name in model_joint_names()
  )
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, ROBOT["root_height"]),
      joint_pos={name: joint["default_pos"] for name, joint in ROBOT["joints"].items()},
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=actuators, soft_joint_pos_limit_factor=0.9
    ),
    collisions=(
      CollisionCfg(
        geom_names_expr=("g_.*",),
        contype=2,
        conaffinity=3,
        condim=3,
        priority=0,
      ),
    ),
  )
