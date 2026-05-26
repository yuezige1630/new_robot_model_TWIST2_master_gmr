from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class _RangeTracker:
    open_ref: float = 0.0
    closed_ref: float = 0.0
    initialized: bool = False

    def update_and_ratio(self, value: float) -> float:
        if not self.initialized:
            self.open_ref = value
            self.closed_ref = value * 0.60
            self.initialized = True

        # Real-time tracking with hold behavior:
        # only update extrema when we observe a new more-open/more-closed sample.
        # This avoids collapsing references when the hand holds still.
        if value > self.open_ref:
            self.open_ref = value
        if value < self.closed_ref:
            self.closed_ref = value

        min_gap = max(abs(self.open_ref) * 0.02, 1e-4)
        if self.open_ref - self.closed_ref < min_gap:
            self.closed_ref = self.open_ref - min_gap

        denom = self.open_ref - self.closed_ref
        if denom < 1e-6:
            return 0.0

        ratio = (self.open_ref - value) / denom
        return float(np.clip(ratio, 0.0, 1.0))


class DexHandMapper:
    """Map XRobot hand keypoints to gensong 11-DoF hand targets per side."""

    def __init__(self) -> None:
        self._finger_trackers = {
            "left": {k: _RangeTracker() for k in ["thumb", "index", "middle", "ring", "pinky", "pinch"]},
            "right": {k: _RangeTracker() for k in ["thumb", "index", "middle", "ring", "pinky", "pinch"]},
        }
        self._last_left = np.zeros(11, dtype=np.float32)
        self._last_right = np.zeros(11, dtype=np.float32)

    @staticmethod
    def _unpack(data) -> Tuple[bool, Dict[str, list]]:
        if data is None:
            return False, {}
        if isinstance(data, tuple) and len(data) == 2:
            return bool(data[0]), data[1] if isinstance(data[1], dict) else {}
        if isinstance(data, dict):
            return True, data
        return False, {}

    @staticmethod
    def _pos(hand_dict: Dict[str, list], key: str) -> Optional[np.ndarray]:
        v = hand_dict.get(key)
        if v is None or len(v) != 2:
            return None
        pos = np.asarray(v[0], dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            return None
        return pos

    def _compute_one_side(self, side: str, active: bool, hand_dict: Dict[str, list]) -> np.ndarray:
        if not active:
            return self._last_left.copy() if side == "left" else self._last_right.copy()

        prefix = "LeftHand" if side == "left" else "RightHand"
        wrist = self._pos(hand_dict, f"{prefix}Wrist")
        if wrist is None:
            wrist = self._pos(hand_dict, f"{prefix}Palm")
        if wrist is None:
            return self._last_left.copy() if side == "left" else self._last_right.copy()

        tips = {
            "thumb": self._pos(hand_dict, f"{prefix}ThumbTip"),
            "index": self._pos(hand_dict, f"{prefix}IndexTip"),
            "middle": self._pos(hand_dict, f"{prefix}MiddleTip"),
            "ring": self._pos(hand_dict, f"{prefix}RingTip"),
            "pinky": self._pos(hand_dict, f"{prefix}LittleTip"),
        }

        ratios = {}
        for name, tip in tips.items():
            if tip is None:
                ratios[name] = 0.0
                continue
            dist = float(np.linalg.norm(tip - wrist))
            ratios[name] = self._finger_trackers[side][name].update_and_ratio(dist)

        thumb_tip = tips["thumb"]
        index_tip = tips["index"]
        if thumb_tip is not None and index_tip is not None:
            pinch_dist = float(np.linalg.norm(thumb_tip - index_tip))
            pinch_ratio = self._finger_trackers[side]["pinch"].update_and_ratio(pinch_dist)
        else:
            pinch_ratio = 0.0

        cmd = np.array(
            [
                pinch_ratio * 1.36,           # thumb_cmc_yaw
                ratios["thumb"] * 0.58,      # thumb_cmc_pitch
                ratios["thumb"] * 1.08,      # thumb_ip
                ratios["index"] * 1.60,      # index_mcp_pitch
                ratios["index"] * 1.43,      # index_dip
                ratios["middle"] * 1.60,     # middle_mcp_pitch
                ratios["middle"] * 1.43,     # middle_dip
                ratios["ring"] * 1.60,       # ring_mcp_pitch
                ratios["ring"] * 1.43,       # ring_dip
                ratios["pinky"] * 1.60,      # pinky_mcp_pitch
                ratios["pinky"] * 1.43,      # pinky_dip
            ],
            dtype=np.float32,
        )

        if side == "left":
            self._last_left = cmd.copy()
        else:
            self._last_right = cmd.copy()
        return cmd

    def map_hands(self, left_hand_data, right_hand_data) -> Tuple[np.ndarray, np.ndarray]:
        left_active, left_dict = self._unpack(left_hand_data)
        right_active, right_dict = self._unpack(right_hand_data)
        left_cmd = self._compute_one_side("left", left_active, left_dict)
        right_cmd = self._compute_one_side("right", right_active, right_dict)
        return left_cmd, right_cmd
