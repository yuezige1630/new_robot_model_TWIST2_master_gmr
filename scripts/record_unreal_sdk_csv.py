#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy_gensong.adapters.xrobot_to_smplx_frame import build_unreal_human_frame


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

UNREAL_BODY_KEYS = [
    "Hips",
    "Spine",
    "Spine3",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "LeftToe",
    "LeftUpperArm",
    "LeftLowerArm",
    "LeftHand",
    "RightUpperArm",
    "RightLowerArm",
    "RightHand",
]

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

POSE_FIELDS = ["px", "py", "pz", "qw", "qx", "qy", "qz"]


def _load_unreal_streamer_class():
    root = Path(__file__).resolve().parents[1]
    module_path = root / "deploy_gensong" / "io" / "unreal_streamer.py"
    spec = importlib.util.spec_from_file_location("unreal_streamer_mod", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.unrealRobotStreamer


def _pose_columns(prefix: str, keys: Iterable[str]) -> List[str]:
    return [f"{prefix}{key}_{field}" for key in keys for field in POSE_FIELDS]


def _build_header(body_names: str) -> List[str]:
    header = [
        "sample_index",
        "record_time_ns",
        "t_rel_s",
        "dt_s",
        "body_valid",
        "left_hand_valid",
        "right_hand_valid",
    ]
    if body_names in ("xrobot", "both"):
        header.extend(_pose_columns("xrobot_", XROBOT_BODY_KEYS))
    if body_names in ("unreal", "both"):
        header.extend(_pose_columns("unreal_", UNREAL_BODY_KEYS))
    header.extend(_pose_columns("left_", LEFT_HAND_KEYS))
    header.extend(_pose_columns("right_", RIGHT_HAND_KEYS))
    header.append("controller_json")
    return header


def _blank_pose_values() -> List[str]:
    return [""] * len(POSE_FIELDS)


def _flatten_pose(pose) -> List[object]:
    if pose is None or len(pose) != 2:
        return _blank_pose_values()
    pos = np.asarray(pose[0], dtype=np.float64)
    quat = np.asarray(pose[1], dtype=np.float64)
    if pos.shape != (3,) or quat.shape != (4,):
        return _blank_pose_values()
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        return _blank_pose_values()
    return [
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
    ]


def _append_pose_group(row: List[object], data: Optional[Dict[str, object]], keys: Iterable[str]) -> None:
    data = data or {}
    for key in keys:
        row.extend(_flatten_pose(data.get(key)))


def _unpack_hand(hand_frame) -> Tuple[bool, Dict[str, object]]:
    if isinstance(hand_frame, tuple) and len(hand_frame) == 2:
        valid, data = hand_frame
        return bool(valid), data if isinstance(data, dict) else {}
    return False, {}


def _make_output_path(path_arg: Optional[str]) -> Path:
    if path_arg:
        return Path(path_arg).expanduser()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path("logs") / "sdk_csv" / f"unreal_sdk_{stamp}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record DataRead SDK/unrealRobotStreamer frames to CSV.")
    parser.add_argument("--output", type=str, default=None, help="CSV output path. Default: logs/sdk_csv/*.csv")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to record. 0 means until Ctrl-C.")
    parser.add_argument("--fps", type=float, default=100.0, help="Polling FPS. <=0 records as fast as possible.")
    parser.add_argument("--max_frames", type=int, default=0, help="Stop after this many written rows. 0 disables.")
    parser.add_argument(
        "--body_names",
        choices=["xrobot", "unreal", "both"],
        default="both",
        help="Body column naming to record.",
    )
    parser.add_argument(
        "--include_invalid",
        action="store_true",
        help="Write rows even when SDK has no updated body frame. Default skips invalid body frames.",
    )
    parser.add_argument("--flush_every", type=int, default=50, help="Flush CSV every N written rows.")
    parser.add_argument("--print_every", type=int, default=100, help="Print progress every N written rows.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = _make_output_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    unreal_robot_streamer = _load_unreal_streamer_class()
    streamer = unreal_robot_streamer()

    header = _build_header(args.body_names)
    period = 1.0 / args.fps if args.fps > 0 else 0.0
    start = time.time()
    last_sample_t = start
    written = 0
    polled = 0

    print(f"[RecordSDK] Writing: {output_path}")
    print(f"[RecordSDK] body_names={args.body_names} fps={args.fps} duration={args.duration}")

    try:
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            while True:
                loop_t = time.time()
                if args.duration > 0 and (loop_t - start) >= args.duration:
                    break
                if args.max_frames > 0 and written >= args.max_frames:
                    break

                body_data, left_hand_frame, right_hand_frame, controller_data, _ = streamer.get_current_frame()
                polled += 1

                body_valid = body_data is not None
                left_valid, left_hand_data = _unpack_hand(left_hand_frame)
                right_valid, right_hand_data = _unpack_hand(right_hand_frame)

                if body_valid or args.include_invalid:
                    now_ns = time.time_ns()
                    now = time.time()
                    row: List[object] = [
                        written,
                        now_ns,
                        now - start,
                        now - last_sample_t,
                        int(body_valid),
                        int(left_valid),
                        int(right_valid),
                    ]
                    last_sample_t = now

                    if args.body_names in ("xrobot", "both"):
                        _append_pose_group(row, body_data, XROBOT_BODY_KEYS)

                    if args.body_names in ("unreal", "both"):
                        unreal_data = {}
                        if body_data is not None:
                            unreal_data, _missing = build_unreal_human_frame(body_data, None)
                        _append_pose_group(row, unreal_data, UNREAL_BODY_KEYS)

                    _append_pose_group(row, left_hand_data, LEFT_HAND_KEYS)
                    _append_pose_group(row, right_hand_data, RIGHT_HAND_KEYS)
                    row.append(json.dumps(controller_data, separators=(",", ":"), ensure_ascii=False))

                    writer.writerow(row)
                    written += 1

                    if args.flush_every > 0 and written % args.flush_every == 0:
                        f.flush()
                    if args.print_every > 0 and written % args.print_every == 0:
                        elapsed = max(time.time() - start, 1e-6)
                        print(f"[RecordSDK] written={written} polled={polled} rate={written / elapsed:.1f} rows/s")

                elapsed = time.time() - loop_t
                if period > 0 and elapsed < period:
                    time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("\n[RecordSDK] Interrupted by user.")
    finally:
        streamer.close()

    print(f"[RecordSDK] Done. rows={written} polled={polled} saved={output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
