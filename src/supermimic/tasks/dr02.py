"""DR02 Pro tasks built from official model/control and common observations."""

import os
from pathlib import Path

from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from supermimic.assets.dr02 import (
  FOOT_GEOMS,
  ROBOT,
  ROOT_BODY,
  TRACKING_BODIES,
  get_robot_cfg,
  model_joint_names,
)
from supermimic.tasks.env_cfgs import gencoord_env_cfg, maxcoord_env_cfg


def default_motion_source() -> str:
  default = (
    Path(__file__).resolve().parents[3]
    / "data/dr02/deep_robotics_20261119/root_state/*.npz"
  )
  return os.path.expanduser(os.environ.get("SUPERMIMIC_DR02_MOTIONS", str(default)))


def dr02_env_cfg(play: bool = False, *, maxcoord: bool = False):
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_robot_cfg()}
  cfg.scene.sensors = ()
  cfg.actions["joint_pos"].scale = {
    name: ROBOT["action_scale"] for name in model_joint_names()
  }
  motion = cfg.commands["motion"]
  motion.anchor_body_name = ROOT_BODY
  motion.body_names = TRACKING_BODIES
  motion.motion_file = default_motion_source()
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (ROOT_BODY,)
  cfg.viewer.body_name = ROOT_BODY
  cfg.sim.mujoco.timestep = ROBOT["physics_dt"]
  cfg.decimation = round(ROBOT["control_dt"] / ROBOT["physics_dt"])
  cfg.sim.nconmax, cfg.sim.njmax = 128, 1024
  if play:
    cfg.episode_length_s = int(1e9)
    motion.pose_range, motion.velocity_range = {}, {}
    motion.sampling_mode = "start"
  factory = maxcoord_env_cfg if maxcoord else gencoord_env_cfg
  return factory(play=play, base_cfg=cfg)
