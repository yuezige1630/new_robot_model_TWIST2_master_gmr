#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Make direct script execution work: `python3 deploy_gensong/xrobot_to_gensong_stream.py`.
if __package__ is None or __package__ == "":
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.dirname(_HERE)
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

from deploy_gensong.adapters.xrobot_to_smplx_frame import build_unreal_human_frame
from deploy_gensong.io.redis_pub import GensongNoopPublisher, GensongRedisPublisher
from deploy_gensong.io.session_recorder import GensongSessionRecorder
from deploy_gensong.retarget.hand_mapper import DexHandMapper
from deploy_gensong.types import GensongActionPacket

try:
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting import IK_CONFIG_DICT
    from general_motion_retargeting import ROBOT_XML_DICT
    from general_motion_retargeting import RobotMotionViewer
except Exception:
    GMR = None
    IK_CONFIG_DICT = {}
    ROBOT_XML_DICT = {}
    RobotMotionViewer = None

try:
    from deploy_gensong.io.unreal_streamer import unrealRobotStreamer
except Exception:
    unrealRobotStreamer = None

try:
    import mujoco as mj
except ImportError:
    mj = None


class CsvReplayStreamer:
    XROBOT_BODY_KEYS = [
        "Pelvis",
        "Left_Hip",
        "Right_Hip",
        "Spine1",
        "Spine",
        "Left_Knee",
        "Right_Knee",
        "Spine2",
        "Left_Ankle",
        "Right_Ankle",
        "Spine3",
        "Left_Foot",
        "Right_Foot",
        "Neck",
        "Left_Collar",
        "Right_Collar",
        "Head",
        "Left_Shoulder",
        "Right_Shoulder",
        "Left_Elbow",
        "Right_Elbow",
        "Left_Wrist",
        "Right_Wrist",
        "Left_Hand",
        "Right_Hand",
    ]
    UNREAL_TO_XROBOT = {
        "Hips": ["Pelvis"],
        "Spine": ["Spine", "Spine1"],
        "Spine3": ["Spine3"],
        "LeftUpperLeg": ["Left_Hip"],
        "LeftLowerLeg": ["Left_Knee"],
        "LeftToe": ["Left_Foot"],
        "LeftUpperArm": ["Left_Elbow"],
        "LeftLowerArm": ["Left_Wrist"],
        "LeftHand": ["Left_Hand"],
        "RightUpperArm": ["Right_Elbow"],
        "RightLowerArm": ["Right_Wrist"],
        "RightHand": ["Right_Hand"],
    }
    LEFT_HAND_KEYS = [
        "LeftHandWrist",
        "LeftHandPalm",
        "LeftHandThumbTip",
        "LeftHandIndexTip",
        "LeftHandMiddleTip",
        "LeftHandRingTip",
        "LeftHandLittleTip",
    ]
    RIGHT_HAND_KEYS = [
        "RightHandWrist",
        "RightHandPalm",
        "RightHandThumbTip",
        "RightHandIndexTip",
        "RightHandMiddleTip",
        "RightHandRingTip",
        "RightHandLittleTip",
    ]

    def __init__(self, csv_file: Optional[str], csv_dir: str, loop: bool = False) -> None:
        self.csv_path = self._resolve_csv_path(csv_file, csv_dir)
        self.loop = bool(loop)
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise RuntimeError(f"CSV contains no data rows: {self.csv_path}")
        self._idx = 0
        print(f"[Gensong] Using CSV replay stream: {self.csv_path} ({len(self.rows)} rows, loop={self.loop})")

    @staticmethod
    def _resolve_csv_path(csv_file: Optional[str], csv_dir: str) -> Path:
        if csv_file:
            path = Path(csv_file).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"CSV file was not found: {path}")
            return path

        directory = Path(csv_dir).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(f"CSV directory was not found: {directory}")
        candidates = sorted(directory.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError(f"No .csv files found in CSV directory: {directory}")
        return candidates[0]

    @staticmethod
    def _parse_bool(value, default: bool = False) -> bool:
        if value is None or value == "":
            return default
        return str(value).strip().lower() in ("1", "true", "yes", "y")

    @staticmethod
    def _parse_pose(row: Dict[str, str], prefix: str, key: str) -> Optional[List[List[float]]]:
        fields = [f"{prefix}{key}_{suffix}" for suffix in ("px", "py", "pz", "qw", "qx", "qy", "qz")]
        values = [row.get(field, "") for field in fields]
        if any(value == "" for value in values):
            return None
        try:
            nums = [float(value) for value in values]
        except ValueError:
            return None
        pos = nums[:3]
        quat = np.asarray(nums[3:], dtype=np.float64)
        qnorm = np.linalg.norm(quat)
        if qnorm < 1e-8 or not np.isfinite(quat).all():
            return None
        quat = (quat / qnorm).tolist()
        return [pos, quat]

    def _parse_xrobot_body(self, row: Dict[str, str]) -> Dict[str, List[List[float]]]:
        out: Dict[str, List[List[float]]] = {}
        for key in self.XROBOT_BODY_KEYS:
            pose = self._parse_pose(row, "xrobot_", key)
            if pose is not None:
                out[key] = pose
        if out:
            return out

        for unreal_name, xrobot_names in self.UNREAL_TO_XROBOT.items():
            pose = self._parse_pose(row, "unreal_", unreal_name)
            if pose is None:
                continue
            for xrobot_name in xrobot_names:
                out[xrobot_name] = [list(pose[0]), list(pose[1])]
        return out

    def _parse_hand(self, row: Dict[str, str], prefix: str, keys: List[str]) -> Dict[str, List[List[float]]]:
        out: Dict[str, List[List[float]]] = {}
        for key in keys:
            pose = self._parse_pose(row, prefix, key)
            if pose is not None:
                out[key] = pose
        return out

    @staticmethod
    def _default_controller() -> Dict[str, object]:
        return {
            "LeftController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "RightController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "timestamp": int(time.time_ns()),
        }

    def get_current_frame(self):
        if self._idx >= len(self.rows):
            if not self.loop:
                return None, (False, {}), (False, {}), self._default_controller(), None
            self._idx = 0

        row = self.rows[self._idx]
        self._idx += 1

        body_valid = self._parse_bool(row.get("body_valid"), default=True)
        left_valid = self._parse_bool(row.get("left_hand_valid"), default=False)
        right_valid = self._parse_bool(row.get("right_hand_valid"), default=False)

        body_data = self._parse_xrobot_body(row) if body_valid else {}
        left_hand_data = self._parse_hand(row, "left_", self.LEFT_HAND_KEYS) if left_valid else {}
        right_hand_data = self._parse_hand(row, "right_", self.RIGHT_HAND_KEYS) if right_valid else {}

        controller_data = self._default_controller()
        controller_json = row.get("controller_json", "")
        if controller_json:
            try:
                parsed = json.loads(controller_json)
                if isinstance(parsed, dict):
                    controller_data = parsed
            except json.JSONDecodeError:
                pass

        return (
            body_data if body_data else None,
            (left_valid and bool(left_hand_data), left_hand_data),
            (right_valid and bool(right_hand_data), right_hand_data),
            controller_data,
            None,
        )

    def close(self) -> None:
        return None


class FakeUnrealRobotStreamer:
    """Synthetic stand-in for unrealRobotStreamer, useful when DataRead SDK is unavailable."""

    def __init__(
        self,
        fake_source_fps: float = 60.0,
        motion_scale: float = 1.0,
        drop_body_every: int = 0,
    ) -> None:
        self._source_dt = 1.0 / max(float(fake_source_fps), 1.0)
        self._motion_scale = float(max(motion_scale, 0.0))
        self._drop_body_every = int(max(drop_body_every, 0))
        self._frame_idx = 0

    @staticmethod
    def _pose(pos: np.ndarray, quat_wxyz: np.ndarray) -> List[List[float]]:
        return [pos.astype(np.float64).tolist(), quat_wxyz.astype(np.float64).tolist()]

    @staticmethod
    def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
        half = 0.5 * float(yaw)
        return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)

    def _build_body(self, t: float) -> Dict[str, List[List[float]]]:
        scale = self._motion_scale
        yaw = 0.08 * math.sin(0.50 * t) * scale
        base_quat = self._yaw_to_quat_wxyz(yaw)

        pelvis = np.array(
            [
                0.03 * math.sin(0.70 * t) * scale,
                0.00,
                1.00 + 0.015 * math.sin(1.70 * t) * scale,
            ],
            dtype=np.float64,
        )
        spine = pelvis + np.array([0.00, 0.00, 0.06], dtype=np.float64)
        spine1 = pelvis + np.array([0.00, 0.00, 0.12], dtype=np.float64)
        spine2 = pelvis + np.array([0.00, 0.00, 0.24], dtype=np.float64)
        spine3 = pelvis + np.array([0.00, 0.00, 0.35], dtype=np.float64)

        gait = math.sin(2.30 * t) * scale
        left_hip = pelvis + np.array([0.00, 0.09, -0.08], dtype=np.float64)
        right_hip = pelvis + np.array([0.00, -0.09, -0.08], dtype=np.float64)
        left_knee = pelvis + np.array([0.02, 0.09, -0.45 - 0.05 * gait], dtype=np.float64)
        right_knee = pelvis + np.array([0.02, -0.09, -0.45 + 0.05 * gait], dtype=np.float64)
        left_ankle = pelvis + np.array([0.04, 0.09, -0.75 - 0.03 * gait], dtype=np.float64)
        right_ankle = pelvis + np.array([0.04, -0.09, -0.75 + 0.03 * gait], dtype=np.float64)
        left_foot = pelvis + np.array([0.08, 0.09, -0.90 - 0.02 * gait], dtype=np.float64)
        right_foot = pelvis + np.array([0.08, -0.09, -0.90 + 0.02 * gait], dtype=np.float64)

        arm = math.sin(1.90 * t) * scale
        left_shoulder = spine3 + np.array([0.00, 0.18, 0.12], dtype=np.float64)
        right_shoulder = spine3 + np.array([0.00, -0.18, 0.12], dtype=np.float64)
        left_elbow = spine3 + np.array([0.03 + 0.02 * arm, 0.35, 0.09], dtype=np.float64)
        right_elbow = spine3 + np.array([0.03 - 0.02 * arm, -0.35, 0.09], dtype=np.float64)
        left_wrist = spine3 + np.array([0.05 + 0.03 * arm, 0.56, 0.06], dtype=np.float64)
        right_wrist = spine3 + np.array([0.05 - 0.03 * arm, -0.56, 0.06], dtype=np.float64)

        neck = spine3 + np.array([0.00, 0.00, 0.11], dtype=np.float64)
        head = spine3 + np.array([0.02, 0.00, 0.22], dtype=np.float64)

        out = {
            "Pelvis": self._pose(pelvis, base_quat),
            "Spine": self._pose(spine, base_quat),
            "Spine1": self._pose(spine1, base_quat),
            "Spine2": self._pose(spine2, base_quat),
            "Spine3": self._pose(spine3, base_quat),
            "Left_Hip": self._pose(left_hip, base_quat),
            "Right_Hip": self._pose(right_hip, base_quat),
            "Left_Knee": self._pose(left_knee, base_quat),
            "Right_Knee": self._pose(right_knee, base_quat),
            "Left_Ankle": self._pose(left_ankle, base_quat),
            "Right_Ankle": self._pose(right_ankle, base_quat),
            "Left_Foot": self._pose(left_foot, base_quat),
            "Right_Foot": self._pose(right_foot, base_quat),
            "Left_Shoulder": self._pose(left_shoulder, base_quat),
            "Right_Shoulder": self._pose(right_shoulder, base_quat),
            "Left_Elbow": self._pose(left_elbow, base_quat),
            "Right_Elbow": self._pose(right_elbow, base_quat),
            "Left_Wrist": self._pose(left_wrist, base_quat),
            "Right_Wrist": self._pose(right_wrist, base_quat),
            "Left_Hand": self._pose(left_wrist + np.array([0.01, 0.03, 0.00], dtype=np.float64), base_quat),
            "Right_Hand": self._pose(right_wrist + np.array([0.01, -0.03, 0.00], dtype=np.float64), base_quat),
            "Neck": self._pose(neck, base_quat),
            "Head": self._pose(head, base_quat),
        }
        return out

    def _build_hand(self, t: float, side: str) -> Tuple[bool, Dict[str, List[List[float]]]]:
        is_left = side == "left"
        prefix = "LeftHand" if is_left else "RightHand"
        sign = 1.0 if is_left else -1.0
        open_close = 0.5 + 0.5 * math.sin(3.0 * t + (0.0 if is_left else 0.8))

        wrist = np.array([0.40, 0.24 * sign, 1.10], dtype=np.float64)
        palm = wrist + np.array([0.02, 0.00, -0.01], dtype=np.float64)

        # fingertips move toward the wrist as the hand closes
        span = 0.10 - 0.06 * open_close
        thumb = wrist + np.array([0.06 - 0.04 * open_close, 0.03 * sign, -0.01], dtype=np.float64)
        index = wrist + np.array([span + 0.03, 0.06 * sign, 0.00], dtype=np.float64)
        middle = wrist + np.array([span + 0.04, 0.02 * sign, 0.00], dtype=np.float64)
        ring = wrist + np.array([span + 0.03, -0.02 * sign, 0.00], dtype=np.float64)
        little = wrist + np.array([span + 0.02, -0.06 * sign, 0.00], dtype=np.float64)

        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        hand_data = {
            f"{prefix}Wrist": self._pose(wrist, quat),
            f"{prefix}Palm": self._pose(palm, quat),
            f"{prefix}ThumbTip": self._pose(thumb, quat),
            f"{prefix}IndexTip": self._pose(index, quat),
            f"{prefix}MiddleTip": self._pose(middle, quat),
            f"{prefix}RingTip": self._pose(ring, quat),
            f"{prefix}LittleTip": self._pose(little, quat),
        }
        return True, hand_data

    def get_current_frame(self):
        t = self._frame_idx * self._source_dt
        self._frame_idx += 1

        if self._drop_body_every > 0 and self._frame_idx % self._drop_body_every == 0:
            body_data = None
        else:
            body_data = self._build_body(t)

        left_hand_data = self._build_hand(t, side="left")
        right_hand_data = self._build_hand(t, side="right")

        controller_data = {
            "LeftController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "RightController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "timestamp": int(time.time_ns()),
        }
        headset_pose = None
        return body_data, left_hand_data, right_hand_data, controller_data, headset_pose


class _FakeModel:
    def __init__(self, nq: int) -> None:
        self.nq = int(nq)
        self.njnt = 0


class FakeRetarget:
    """Fallback retargeter used when GMR dependencies are unavailable."""

    def __init__(self, nq: int = 64) -> None:
        self.model = _FakeModel(max(int(nq), 32))
        self.robot_dof_names = self._build_dof_map(self.model.nq)
        self._step = 0

    @staticmethod
    def _build_dof_map(nq: int) -> Dict[str, int]:
        mapping = {f"joint_{i}": i for i in range(nq)}
        hand_block = 22
        hand_start = max(0, nq - hand_block)
        left = GensongTeleopStreamer.LEFT_HAND_JOINTS
        right = GensongTeleopStreamer.RIGHT_HAND_JOINTS
        for i, name in enumerate(left):
            mapping[name] = hand_start + i
        for i, name in enumerate(right):
            mapping[name] = hand_start + len(left) + i
        return mapping

    def retarget(self, human_frame: Dict[str, Tuple[np.ndarray, np.ndarray]], offset_to_ground: bool = True) -> np.ndarray:
        q = np.zeros(self.model.nq, dtype=np.float64)

        pelvis = human_frame.get("pelvis")
        if pelvis is not None:
            pos, quat = pelvis
            if self.model.nq >= 3:
                q[:3] = np.asarray(pos, dtype=np.float64)
            if self.model.nq >= 7:
                q[3:7] = np.asarray(quat, dtype=np.float64)
                n = np.linalg.norm(q[3:7])
                if n > 1e-8:
                    q[3:7] /= n
                else:
                    q[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        if offset_to_ground and self.model.nq >= 3:
            q[2] = max(q[2], 0.75)

        base_start = 7 if self.model.nq > 7 else 0
        hand_reserved = 22
        base_end = max(base_start, self.model.nq - hand_reserved)
        phase = 0.03 * self._step
        for i in range(base_start, base_end):
            q[i] = 0.08 * math.sin(phase + i * 0.11)

        self._step += 1
        return q


class QposPostProcessor:
    def __init__(
        self,
        model,
        ema_alpha: float = 0.35,
        max_joint_speed: float = 8.0,
    ) -> None:
        self.alpha = float(np.clip(ema_alpha, 0.0, 1.0))
        self.max_joint_speed = float(max_joint_speed)

        self._prev_qpos: Optional[np.ndarray] = None
        self._hinge_qpos_indices = self._collect_hinge_qpos_indices(model)

    @staticmethod
    def _collect_hinge_qpos_indices(model) -> List[int]:
        indices: List[int] = []
        if model is None or mj is None:
            return indices
        for j in range(model.njnt):
            if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                indices.append(int(model.jnt_qposadr[j]))
        return indices

    def _sanitize(self, qpos: np.ndarray) -> np.ndarray:
        q = np.asarray(qpos, dtype=np.float64).copy()
        if self._prev_qpos is None:
            q[~np.isfinite(q)] = 0.0
            return q
        bad = ~np.isfinite(q)
        if bad.any():
            q[bad] = self._prev_qpos[bad]
        return q

    def _unwrap_for_velocity(self, current: np.ndarray, previous: np.ndarray) -> np.ndarray:
        out = current.copy()
        for idx in self._hinge_qpos_indices:
            out[idx] = np.unwrap([previous[idx], current[idx]])[1]
        return out

    def process(self, qpos_raw: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        dt = max(float(dt), 1e-4)
        qpos = self._sanitize(qpos_raw)

        if self._prev_qpos is None:
            qvel = np.zeros_like(qpos, dtype=np.float64)
            self._prev_qpos = qpos.copy()
            return qpos, qvel

        qpos_ema = self.alpha * qpos + (1.0 - self.alpha) * self._prev_qpos

        max_delta = self.max_joint_speed * dt
        delta = np.clip(qpos_ema - self._prev_qpos, -max_delta, max_delta)
        qpos_limited = self._prev_qpos + delta

        qpos_unwrapped = self._unwrap_for_velocity(qpos_limited, self._prev_qpos)
        qvel = (qpos_unwrapped - self._prev_qpos) / dt

        self._prev_qpos = qpos_limited.copy()
        return qpos_limited, qvel


class GensongTeleopStreamer:
    LEFT_HAND_JOINTS = [
        "thumb_cmc_yaw",
        "thumb_cmc_pitch",
        "thumb_ip",
        "index_mcp_pitch",
        "index_dip",
        "middle_mcp_pitch",
        "middle_dip",
        "ring_mcp_pitch",
        "ring_dip",
        "pinky_mcp_pitch",
        "pinky_dip",
    ]
    RIGHT_HAND_JOINTS = [f"{name}_right" for name in LEFT_HAND_JOINTS]

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.target_fps = float(args.target_fps)
        self.target_dt = 1.0 / self.target_fps

        if args.fake_stream:
            self.streamer = FakeUnrealRobotStreamer(
                fake_source_fps=args.fake_source_fps,
                motion_scale=args.fake_motion_scale,
                drop_body_every=args.fake_drop_body_every,
            )
            print("[Gensong] Using fake unrealRobot stream.")
        elif args.stream_source == "csv":
            self.streamer = CsvReplayStreamer(
                csv_file=args.csv_file,
                csv_dir=args.csv_dir,
                loop=args.csv_loop,
            )
        else:
            if unrealRobotStreamer is None:
                raise RuntimeError(
                    "unrealRobotStreamer is unavailable. Please make sure DataRead SDK is present and loadable, "
                    "or run with --fake_stream."
                )
            self.streamer = unrealRobotStreamer()
            print("[Gensong] Using unrealRobotStreamer (DataRead SDK).")
        if args.fake_retarget or GMR is None:
            self.retarget = FakeRetarget(nq=args.fake_nq)
            if GMR is None:
                print("[Gensong] GMR is unavailable; using fake retarget.")
            else:
                print("[Gensong] Using fake retarget (--fake_retarget).")
        else:
            if args.src_human not in IK_CONFIG_DICT or "gensong_wheel" not in IK_CONFIG_DICT[args.src_human]:
                raise RuntimeError(
                    f"No GMR IK config for src_human={args.src_human!r} and tgt_robot='gensong_wheel'."
                )
            self.retarget = GMR(
                src_human=args.src_human,
                tgt_robot="gensong_wheel",
                actual_human_height=args.actual_human_height,
                verbose=args.verbose,
            )

        self.hand_mapper = DexHandMapper()
        if args.no_redis:
            self.publisher = GensongNoopPublisher()
            print("[Gensong] Redis publishing is disabled (--no_redis).")
        else:
            self.publisher = GensongRedisPublisher(host=args.redis_ip, port=args.redis_port, db=args.redis_db)
            self.publisher.ping()

        self.post = QposPostProcessor(
            model=self.retarget.model,
            ema_alpha=args.ema_alpha,
            max_joint_speed=args.max_joint_speed,
        )

        self.hand_index_map_left, self.hand_index_map_right = self._build_hand_index_map(self.retarget.robot_dof_names)

        xml_file = str(ROBOT_XML_DICT["gensong_wheel"]) if "gensong_wheel" in ROBOT_XML_DICT else ""

        self.recorder = GensongSessionRecorder(
            xml_file=xml_file,
            output_dir=args.record_dir,
            enabled=(not args.no_record),
            session_name=args.session_name,
        )

        self._enable_viewer = bool(args.enable_viewer) and RobotMotionViewer is not None
        self._viewer_fps = float(args.viewer_fps)
        self._viewer_dt = 1.0 / max(self._viewer_fps, 1.0)
        self._last_viewer_time = 0.0
        self._viewer = None
        if self._enable_viewer:
            self._viewer = RobotMotionViewer(
                robot_type="gensong_wheel",
                motion_fps=self._viewer_fps,
                transparent_robot=0,
                record_video=False,
            )
            print(f"[Gensong] Viewer enabled @ {self._viewer_fps:.1f} Hz")

        self._last_human_frame = None
        self._last_valid_packet: Optional[GensongActionPacket] = None
        self._last_valid_ts = 0.0
        self._seq = 0
        self._default_qpos = np.zeros(self.retarget.model.nq, dtype=np.float64)

    @staticmethod
    def _build_hand_index_map(robot_dof_names: Dict[str, int]) -> Tuple[List[int], List[int]]:
        left_names = GensongTeleopStreamer.LEFT_HAND_JOINTS
        right_names = GensongTeleopStreamer.RIGHT_HAND_JOINTS
        left_idx = [robot_dof_names[name] for name in left_names if name in robot_dof_names]
        right_idx = [robot_dof_names[name] for name in right_names if name in robot_dof_names]
        return left_idx, right_idx

    def _overlay_hand_qpos(self, qpos: np.ndarray, left_cmd: np.ndarray, right_cmd: np.ndarray) -> np.ndarray:
        out = qpos.copy()
        for idx, val in zip(self.hand_index_map_left, left_cmd):
            out[idx] = float(val)
        for idx, val in zip(self.hand_index_map_right, right_cmd):
            out[idx] = float(val)
        return out

    def _make_packet(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        hand_left: np.ndarray,
        hand_right: np.ndarray,
        stale: bool,
        missing_keys: List[str],
        dt: float,
    ) -> GensongActionPacket:
        now_ms = int(time.time() * 1000)
        meta = {
            "seq": self._seq,
            "t_action_ms": now_ms,
            "target_fps": self.target_fps,
            "stale": bool(stale),
            "source": f"{self.args.stream_source}_gmr_{self.args.src_human}_to_gensong_wheel",
            "missing_keys": missing_keys,
            "dt": float(dt),
        }
        self._seq += 1
        return GensongActionPacket(
            qpos=np.asarray(qpos, dtype=np.float64),
            qvel=np.asarray(qvel, dtype=np.float64),
            hand_left=np.asarray(hand_left, dtype=np.float32),
            hand_right=np.asarray(hand_right, dtype=np.float32),
            meta=meta,
        )

    def _build_stale_packet(self) -> GensongActionPacket:
        if self._last_valid_packet is None:
            zeros_qvel = np.zeros_like(self._default_qpos)
            zeros_hand = np.zeros(11, dtype=np.float32)
            return self._make_packet(
                qpos=self._default_qpos,
                qvel=zeros_qvel,
                hand_left=zeros_hand,
                hand_right=zeros_hand,
                stale=True,
                missing_keys=["no_valid_frame"],
                dt=self.target_dt,
            )

        qvel = np.zeros_like(self._last_valid_packet.qvel)
        return self._make_packet(
            qpos=self._last_valid_packet.qpos,
            qvel=qvel,
            hand_left=self._last_valid_packet.hand_left,
            hand_right=self._last_valid_packet.hand_right,
            stale=True,
            missing_keys=["stale_timeout"],
            dt=self.target_dt,
        )

    def run(self) -> None:
        print("[Gensong] Streamer ready.")
        if self.args.no_redis:
            print(f"[Gensong] Dry-run mode @ {self.target_fps:.1f} Hz (no Redis output).")
        else:
            print(f"[Gensong] Publishing keys with suffix: gensong_wheel @ {self.target_fps:.1f} Hz")

        last_loop_time = time.time()

        try:
            while True:
                loop_start = time.time()
                dt = max(loop_start - last_loop_time, 1e-4)
                last_loop_time = loop_start

                body_data, left_hand_data, right_hand_data, controller_data, _ = self.streamer.get_current_frame()

                if self.args.exit_on_left_key and isinstance(controller_data, dict):
                    left_exit = bool(controller_data.get("LeftController", {}).get("key_one", False))
                    if left_exit:
                        print("[Gensong] Exit requested by left controller key_one.")
                        break

                packet: Optional[GensongActionPacket] = None

                if body_data is not None:
                    human_frame, missing = build_unreal_human_frame(body_data, self._last_human_frame)
                    if len(missing) == 0:
                        self._last_human_frame = human_frame
                        qpos_raw = self.retarget.retarget(human_frame, offset_to_ground=True)

                        hand_left, hand_right = self.hand_mapper.map_hands(left_hand_data, right_hand_data)
                        qpos_hand = self._overlay_hand_qpos(np.asarray(qpos_raw, dtype=np.float64), hand_left, hand_right)

                        qpos, qvel = self.post.process(qpos_hand, dt)
                        packet = self._make_packet(
                            qpos=qpos,
                            qvel=qvel,
                            hand_left=hand_left,
                            hand_right=hand_right,
                            stale=False,
                            missing_keys=[],
                            dt=dt,
                        )
                        self._last_valid_packet = packet
                        self._last_valid_ts = time.time()
                        self.recorder.add_frame(packet)

                now = time.time()
                if packet is None:
                    time_since_valid = now - self._last_valid_ts
                    if time_since_valid >= self.args.stale_timeout:
                        packet = self._build_stale_packet()
                    elif self._last_valid_packet is not None:
                        packet = self._make_packet(
                            qpos=self._last_valid_packet.qpos,
                            qvel=np.zeros_like(self._last_valid_packet.qvel),
                            hand_left=self._last_valid_packet.hand_left,
                            hand_right=self._last_valid_packet.hand_right,
                            stale=False,
                            missing_keys=["reused_last_valid"],
                            dt=dt,
                        )
                    else:
                        packet = self._build_stale_packet()

                self.publisher.publish(packet)

                if self._enable_viewer and self._viewer is not None and body_data is not None:
                    now = time.time()
                    if now - self._last_viewer_time >= self._viewer_dt:
                        qpos_viewer = self._last_valid_packet.qpos if self._last_valid_packet else packet.qpos
                        self._viewer.step(
                            root_pos=qpos_viewer[:3],
                            root_rot=qpos_viewer[3:7],
                            dof_pos=qpos_viewer[7:],
                            human_motion_data=self.retarget.scaled_human_data,
                            show_human_body_name=False,
                            rate_limit=False,
                            follow_camera=True,
                        )
                        self._last_viewer_time = now

                if self.args.max_steps > 0 and self._seq >= self.args.max_steps:
                    print(f"\n[Gensong] Reached max_steps={self.args.max_steps}.")
                    break

                if self.args.print_fps:
                    loop_dt = time.time() - loop_start
                    print(f"[Gensong] loop_dt={loop_dt*1000:.2f} ms stale={packet.meta['stale']} seq={packet.meta['seq']}", end="\r")

                elapsed = time.time() - loop_start
                if elapsed < self.target_dt:
                    time.sleep(self.target_dt - elapsed)
        finally:
            if self._viewer is not None:
                self._viewer.close()
                time.sleep(0.2)
            saved = self.recorder.finalize(fallback_fps=self.target_fps)
            if saved is not None:
                print(f"\n[Gensong] Session saved: {saved}")
            print("[Gensong] Stream stopped.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="unrealRobotStreamer -> GMR -> Gensong trajectory streamer (Redis)")
    parser.add_argument("--redis_ip", type=str, default="localhost", help="Redis host")
    parser.add_argument("--redis_port", type=int, default=6379, help="Redis port")
    parser.add_argument("--redis_db", type=int, default=0, help="Redis db index")
    parser.add_argument("--no_redis", action="store_true", help="Disable Redis output and run as dry-run")
    parser.add_argument("--stream_source", choices=["sdk", "csv"], default="sdk", help="Input source for body/hand data")
    parser.add_argument("--csv_dir", type=str, default="./logs/sdk_csv", help="Directory of recorded SDK CSV files")
    parser.add_argument("--csv_file", type=str, default=None, help="Specific SDK CSV file to replay; overrides --csv_dir")
    parser.add_argument("--csv_loop", action="store_true", help="Loop CSV replay when the file reaches EOF")
    parser.add_argument("--target_fps", type=float, default=100.0, help="Target publish frequency")
    parser.add_argument("--stale_timeout", type=float, default=0.2, help="Stale timeout in seconds")
    parser.add_argument("--src_human", type=str, default="real", help="GMR source key in IK_CONFIG_DICT")
    parser.add_argument("--actual_human_height", type=float, default=1.70, help="Actual human height in meters")
    parser.add_argument("--ema_alpha", type=float, default=0.35, help="EMA alpha for qpos smoothing")
    parser.add_argument("--max_joint_speed", type=float, default=8.0, help="Per-joint speed limit [rad/s or m/s]")
    parser.add_argument("--record_dir", type=str, default="./logs/gensong_sessions", help="Directory to save pkl")
    parser.add_argument("--session_name", type=str, default=None, help="Optional session name")
    parser.add_argument("--no_record", action="store_true", help="Disable recording to pkl")
    parser.add_argument("--exit_on_left_key", action="store_true", help="Exit when LeftController key_one is pressed")
    parser.add_argument("--print_fps", action="store_true", help="Print loop timing")
    parser.add_argument("--verbose", action="store_true", help="Verbose GMR init logs")
    parser.add_argument("--fake_stream", action="store_true", help="Use synthetic stream (no DataRead SDK needed)")
    parser.add_argument("--fake_source_fps", type=float, default=60.0, help="Source FPS for fake stream generator")
    parser.add_argument("--fake_motion_scale", type=float, default=1.0, help="Amplitude scale for fake motion")
    parser.add_argument("--fake_drop_body_every", type=int, default=0, help="If >0, periodically drop body frames to test stale logic")
    parser.add_argument("--fake_retarget", action="store_true", help="Use synthetic retarget output (no GMR/mink needed)")
    parser.add_argument("--fake_nq", type=int, default=64, help="qpos dimension used by fake retarget")
    parser.add_argument("--max_steps", type=int, default=0, help="If >0, stop after publishing this many packets")
    parser.add_argument("--enable_viewer", action="store_true", help="Enable MuJoCo viewer for coordinate frame visualization")
    parser.add_argument("--viewer_fps", type=float, default=60.0, help="Viewer FPS when --enable_viewer is used")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = GensongTeleopStreamer(args)
    app.run()


if __name__ == "__main__":
    main()
