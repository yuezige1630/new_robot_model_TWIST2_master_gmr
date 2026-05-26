from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Any

import numpy as np


HumanFrameSMPLX = Dict[str, Tuple[np.ndarray, np.ndarray]]


@dataclass
class GensongActionPacket:
    qpos: np.ndarray
    qvel: np.ndarray
    hand_left: np.ndarray
    hand_right: np.ndarray
    meta: Dict[str, Any]
