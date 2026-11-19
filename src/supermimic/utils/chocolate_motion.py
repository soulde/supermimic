"""Convert named Chocolate motions while preserving the original validation contract."""

from collections.abc import Mapping

import numpy as np

from supermimic.assets.chocolate import ROOT_BODY, model_joint_names
from supermimic.utils.motion_conversion import convert_named_motion


def convert_motion(data: Mapping) -> dict[str, np.ndarray]:
  return convert_named_motion(
    data, joint_names=model_joint_names(), root_body=ROOT_BODY
  )
