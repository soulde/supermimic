"""Register SuperMimic tasks."""

from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

from .chocolate import chocolate_env_cfg
from .dr02 import dr02_env_cfg
from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

for representation in ("GenCoord", "MaxCoord"):
  task_id = f"SuperMimic-{representation}-Chocolate"
  if task_id not in list_tasks():
    register_mjlab_task(
      task_id=task_id,
      env_cfg=chocolate_env_cfg(maxcoord=representation == "MaxCoord"),
      play_env_cfg=chocolate_env_cfg(play=True, maxcoord=representation == "MaxCoord"),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )

for representation in ("GenCoord", "MaxCoord"):
  task_id = f"SuperMimic-{representation}-DR02"
  if task_id not in list_tasks():
    register_mjlab_task(
      task_id=task_id,
      env_cfg=dr02_env_cfg(maxcoord=representation == "MaxCoord"),
      play_env_cfg=dr02_env_cfg(play=True, maxcoord=representation == "MaxCoord"),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass
