#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure this script imports the local `general_motion_retargeting` package in
# the current repo instead of an external editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# BVH bones commonly found in commercial mocap exports; normalize them to
# LAFAN-like names expected by bvh_lafan1_to_gensong_wheel IK config.
BONE_ALIASES = {
    "LeftUpperLeg": "LeftUpLeg",
    "RightUpperLeg": "RightUpLeg",
    "LeftLowerLeg": "LeftLeg",
    "RightLowerLeg": "RightLeg",
    "LeftUpperArm": "LeftArm",
    "RightUpperArm": "RightArm",
    "LeftLowerArm": "LeftForeArm",
    "RightLowerArm": "RightForeArm",
}


LEFT_HAND_DOF_NAMES = [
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
RIGHT_HAND_DOF_NAMES = [f"{name}_right" for name in LEFT_HAND_DOF_NAMES]


@dataclass
class MinMaxTracker:
    min_v: float = 0.0
    max_v: float = 0.0
    initialized: bool = False
    invert: bool = False

    def update_and_ratio(self, value: float) -> float:
        if not np.isfinite(value):
            return 0.0
        if not self.initialized:
            self.min_v = value
            self.max_v = value
            self.initialized = True
        else:
            self.min_v = min(self.min_v, value)
            self.max_v = max(self.max_v, value)

        span = self.max_v - self.min_v
        if span < 1e-8:
            return 0.0
        ratio = (value - self.min_v) / span
        ratio = float(np.clip(ratio, 0.0, 1.0))
        if self.invert:
            ratio = 1.0 - ratio
        return ratio


@dataclass
class FingerMappingState:
    trackers: Dict[str, Dict[str, MinMaxTracker]]
    last_left: np.ndarray
    last_right: np.ndarray


@dataclass
class HandQposMapInfo:
    left_idx: List[int]
    right_idx: List[int]
    left_names_present: List[str]
    right_names_present: List[str]
    left_names_missing: List[str]
    right_names_missing: List[str]


def create_finger_state() -> FingerMappingState:
    metric_names = [
        "thumb_cmc_pitch",
        "thumb_ip",
        "index_mcp",
        "index_dip",
        "middle_mcp",
        "middle_dip",
        "ring_mcp",
        "ring_dip",
        "pinky_mcp",
        "pinky_dip",
        "pinch_dist",
    ]
    trackers = {"left": {}, "right": {}}
    for side in ["left", "right"]:
        for m in metric_names:
            trackers[side][m] = MinMaxTracker(invert=(m == "pinch_dist"))
    return FingerMappingState(
        trackers=trackers,
        last_left=np.zeros(11, dtype=np.float64),
        last_right=np.zeros(11, dtype=np.float64),
    )


def collect_required_human_keys(ik: Dict) -> List[str]:
    required = set()
    if ik.get("use_ik_match_table1", False):
        required.update(v[0] for v in ik.get("ik_match_table1", {}).values())
    if ik.get("use_ik_match_table2", False):
        required.update(v[0] for v in ik.get("ik_match_table2", {}).values())
    return sorted(required)


def parse_bvh_frame_time(bvh_file: str) -> float:
    with open(bvh_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.match(r"\s*Frame Time:\s*([0-9eE+\-.]+)", line)
            if m:
                value = float(m.group(1))
                if value > 1e-8:
                    return value
    return 1.0 / 30.0


def select_bvh_loader_format(src_human: str, requested_format: str) -> str:
    if requested_format != "auto":
        return requested_format
    if src_human == "bvh_unreal_quat_compare":
        return "unreal"
    return "lafan1"


def _quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / max(np.linalg.norm(q1), 1e-8)
    q2 = q2 / max(np.linalg.norm(q2), 1e-8)
    return float(2.0 * np.arccos(np.clip(abs(np.dot(q1, q2)), -1.0, 1.0)))


def should_skip_unreal_bind_pose(frames_raw: List[Dict[str, List[np.ndarray]]]) -> bool:
    if len(frames_raw) < 2 or "Hips" not in frames_raw[0] or "Hips" not in frames_raw[1]:
        return False

    root_jump = np.linalg.norm(np.asarray(frames_raw[1]["Hips"][0]) - np.asarray(frames_raw[0]["Hips"][0]))
    if root_jump < 0.5:
        return False

    ref_quat = frames_raw[0]["Hips"][1]
    major_bones = [
        "Spine3",
        "LeftUpperArm",
        "LeftLowerArm",
        "LeftHand",
        "RightUpperArm",
        "RightLowerArm",
        "RightHand",
        "LeftToe",
        "RightToe",
    ]
    angles = [
        _quat_angle(ref_quat, frames_raw[0][name][1])
        for name in major_bones
        if name in frames_raw[0]
    ]
    return bool(angles and max(angles) < np.deg2rad(1.0))


def normalize_frame_for_lafan(frame: Dict[str, List[np.ndarray]]) -> Dict[str, List[np.ndarray]]:
    out: Dict[str, List[np.ndarray]] = {}
    for k, v in frame.items():
        out[k] = [np.asarray(v[0], dtype=np.float64), np.asarray(v[1], dtype=np.float64)]

    for src, dst in BONE_ALIASES.items():
        if dst not in out and src in out:
            out[dst] = [out[src][0].copy(), out[src][1].copy()]

    # Ensure FootMod keys exist as expected by the LAFAN IK configs.
    if "LeftFootMod" not in out and "LeftFoot" in out and "LeftToe" in out:
        out["LeftFootMod"] = [out["LeftFoot"][0].copy(), out["LeftToe"][1].copy()]
    if "RightFootMod" not in out and "RightFoot" in out and "RightToe" in out:
        out["RightFootMod"] = [out["RightFoot"][0].copy(), out["RightToe"][1].copy()]

    return out


def _pos(frame: Dict[str, List[np.ndarray]], name: str) -> Optional[np.ndarray]:
    value = frame.get(name)
    if value is None or len(value) != 2:
        return None
    pos = np.asarray(value[0], dtype=np.float64)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        return None
    return pos


def _joint_flexion(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cosv = np.dot(ba, bc) / (n1 * n2)
    cosv = np.clip(cosv, -1.0, 1.0)
    # Flexion-like quantity: straight chain -> ~0, bent -> larger.
    return float(np.pi - np.arccos(cosv))


def _extract_hand_metrics(frame: Dict[str, List[np.ndarray]], side: str) -> Optional[Dict[str, float]]:
    s = "Left" if side == "left" else "Right"
    required = {
        "hand": _pos(frame, f"{s}Hand"),
        "thumb0": _pos(frame, f"{s}ThumbFinger"),
        "thumb1": _pos(frame, f"{s}ThumbFinger1"),
        "thumb2": _pos(frame, f"{s}ThumbFinger2"),
        "index0": _pos(frame, f"{s}IndexFinger"),
        "index1": _pos(frame, f"{s}IndexFinger1"),
        "index2": _pos(frame, f"{s}IndexFinger2"),
        "index3": _pos(frame, f"{s}IndexFinger3"),
        "middle0": _pos(frame, f"{s}MiddleFinger"),
        "middle1": _pos(frame, f"{s}MiddleFinger1"),
        "middle2": _pos(frame, f"{s}MiddleFinger2"),
        "middle3": _pos(frame, f"{s}MiddleFinger3"),
        "ring0": _pos(frame, f"{s}RingFinger"),
        "ring1": _pos(frame, f"{s}RingFinger1"),
        "ring2": _pos(frame, f"{s}RingFinger2"),
        "ring3": _pos(frame, f"{s}RingFinger3"),
        "pinky0": _pos(frame, f"{s}PinkyFinger"),
        "pinky1": _pos(frame, f"{s}PinkyFinger1"),
        "pinky2": _pos(frame, f"{s}PinkyFinger2"),
        "pinky3": _pos(frame, f"{s}PinkyFinger3"),
    }
    if any(v is None for v in required.values()):
        return None

    hand = required["hand"]
    thumb0, thumb1, thumb2 = required["thumb0"], required["thumb1"], required["thumb2"]
    index0, index1, index2, index3 = required["index0"], required["index1"], required["index2"], required["index3"]
    middle0, middle1, middle2, middle3 = required["middle0"], required["middle1"], required["middle2"], required["middle3"]
    ring0, ring1, ring2, ring3 = required["ring0"], required["ring1"], required["ring2"], required["ring3"]
    pinky0, pinky1, pinky2, pinky3 = required["pinky0"], required["pinky1"], required["pinky2"], required["pinky3"]

    return {
        "thumb_cmc_pitch": _joint_flexion(hand, thumb0, thumb1),
        "thumb_ip": _joint_flexion(thumb0, thumb1, thumb2),
        "index_mcp": _joint_flexion(hand, index0, index1),
        "index_dip": _joint_flexion(index1, index2, index3),
        "middle_mcp": _joint_flexion(hand, middle0, middle1),
        "middle_dip": _joint_flexion(middle1, middle2, middle3),
        "ring_mcp": _joint_flexion(hand, ring0, ring1),
        "ring_dip": _joint_flexion(ring1, ring2, ring3),
        "pinky_mcp": _joint_flexion(hand, pinky0, pinky1),
        "pinky_dip": _joint_flexion(pinky1, pinky2, pinky3),
        "pinch_dist": float(np.linalg.norm(thumb2 - index3)),
    }


def _metrics_to_hand_cmd(metrics: Dict[str, float], side: str, state: FingerMappingState) -> np.ndarray:
    tr = state.trackers[side]

    thumb_cmc_pitch = tr["thumb_cmc_pitch"].update_and_ratio(metrics["thumb_cmc_pitch"]) * 0.58
    thumb_ip = tr["thumb_ip"].update_and_ratio(metrics["thumb_ip"]) * 1.08

    index_mcp = tr["index_mcp"].update_and_ratio(metrics["index_mcp"]) * 1.60
    index_dip = tr["index_dip"].update_and_ratio(metrics["index_dip"]) * 1.43

    middle_mcp = tr["middle_mcp"].update_and_ratio(metrics["middle_mcp"]) * 1.60
    middle_dip = tr["middle_dip"].update_and_ratio(metrics["middle_dip"]) * 1.43

    ring_mcp = tr["ring_mcp"].update_and_ratio(metrics["ring_mcp"]) * 1.60
    ring_dip = tr["ring_dip"].update_and_ratio(metrics["ring_dip"]) * 1.43

    pinky_mcp = tr["pinky_mcp"].update_and_ratio(metrics["pinky_mcp"]) * 1.60
    pinky_dip = tr["pinky_dip"].update_and_ratio(metrics["pinky_dip"]) * 1.43

    thumb_cmc_yaw = tr["pinch_dist"].update_and_ratio(metrics["pinch_dist"]) * 1.36

    return np.array(
        [
            thumb_cmc_yaw,
            thumb_cmc_pitch,
            thumb_ip,
            index_mcp,
            index_dip,
            middle_mcp,
            middle_dip,
            ring_mcp,
            ring_dip,
            pinky_mcp,
            pinky_dip,
        ],
        dtype=np.float64,
    )


def extract_hand_targets(
    frame: Dict[str, List[np.ndarray]],
    state: FingerMappingState,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    left_metrics = _extract_hand_metrics(frame, "left")
    right_metrics = _extract_hand_metrics(frame, "right")

    if left_metrics is not None:
        left_cmd = _metrics_to_hand_cmd(left_metrics, "left", state)
        state.last_left = left_cmd.copy()
    else:
        left_cmd = state.last_left.copy()

    if right_metrics is not None:
        right_cmd = _metrics_to_hand_cmd(right_metrics, "right", state)
        state.last_right = right_cmd.copy()
    else:
        right_cmd = state.last_right.copy()

    return left_cmd, right_cmd, (left_metrics is not None), (right_metrics is not None)


def build_hand_qpos_map_info(robot_dof_names: Dict[str, int]) -> HandQposMapInfo:
    left_names_present = [name for name in LEFT_HAND_DOF_NAMES if name in robot_dof_names]
    right_names_present = [name for name in RIGHT_HAND_DOF_NAMES if name in robot_dof_names]
    left_names_missing = [name for name in LEFT_HAND_DOF_NAMES if name not in robot_dof_names]
    right_names_missing = [name for name in RIGHT_HAND_DOF_NAMES if name not in robot_dof_names]
    left_idx = [robot_dof_names[name] for name in left_names_present]
    right_idx = [robot_dof_names[name] for name in right_names_present]
    return HandQposMapInfo(
        left_idx=left_idx,
        right_idx=right_idx,
        left_names_present=left_names_present,
        right_names_present=right_names_present,
        left_names_missing=left_names_missing,
        right_names_missing=right_names_missing,
    )


def overlay_hand_qpos(
    qpos: np.ndarray,
    left_idx: List[int],
    right_idx: List[int],
    left_cmd: np.ndarray,
    right_cmd: np.ndarray,
) -> np.ndarray:
    out = qpos.copy()
    for idx, val in zip(left_idx, left_cmd):
        out[idx] = float(val)
    for idx, val in zip(right_idx, right_cmd):
        out[idx] = float(val)
    return out


def infer_root_and_dof(qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, d = qpos.shape

    # Free-root layout: [x, y, z, qw, qx, qy, qz, ...]
    if d >= 7:
        maybe_quat = qpos[:, 3:7]
        norms = np.linalg.norm(maybe_quat, axis=1)
        if np.mean(np.abs(norms - 1.0)) < 0.2:
            root_pos = qpos[:, :3]
            root_rot_xyzw = maybe_quat[:, [1, 2, 3, 0]]
            dof_pos = qpos[:, 7:]
            return root_pos, root_rot_xyzw, dof_pos

    # Planar / wheel-base fallback: [base_x, base_y, base_yaw, ...]
    root_pos = np.zeros((t, 3), dtype=np.float64)
    root_rot_xyzw = np.zeros((t, 4), dtype=np.float64)
    root_rot_xyzw[:, 3] = 1.0

    if d >= 1:
        root_pos[:, 0] = qpos[:, 0]
    if d >= 2:
        root_pos[:, 1] = qpos[:, 1]
    if d >= 3:
        yaw = qpos[:, 2]
        root_rot_xyzw[:, 2] = np.sin(0.5 * yaw)
        root_rot_xyzw[:, 3] = np.cos(0.5 * yaw)
        dof_pos = qpos[:, 3:]
    else:
        dof_pos = qpos.copy()

    return root_pos, root_rot_xyzw, dof_pos


def align_for_fk(primary: np.ndarray, secondary: np.ndarray, expected_dim: int) -> np.ndarray:
    candidates = [primary, secondary]
    chosen = min(candidates, key=lambda x: abs(x.shape[1] - expected_dim))

    if chosen.shape[1] == expected_dim:
        return chosen
    if chosen.shape[1] < expected_dim:
        pad = expected_dim - chosen.shape[1]
        zeros = np.zeros((chosen.shape[0], pad), dtype=chosen.dtype)
        return np.concatenate([zeros, chosen], axis=1)
    return chosen[:, -expected_dim:]


def visualize_qpos_sequence(
    xml_file: str,
    qpos_seq: np.ndarray,
    motion_fps: float,
    *,
    loop: bool = False,
    rate_limit: bool = True,
    record_video: bool = False,
    video_path: Optional[str] = None,
    video_width: int = 1280,
    video_height: int = 720,
) -> None:
    try:
        import imageio
        import mujoco as mj
        import mujoco.viewer as mjv
    except Exception as e:
        raise RuntimeError(
            "Visualization requires mujoco and imageio in the current environment."
        ) from e

    model = mj.MjModel.from_xml_path(str(xml_file))
    data = mj.MjData(model)

    cam_body_id = 0
    for name in ["chest_link", "base_link", "body"]:
        body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        if body_id != -1:
            cam_body_id = int(body_id)
            break

    writer = None
    renderer = None
    if record_video:
        if video_path is None:
            raise ValueError("`video_path` must be provided when `record_video=True`.")
        video_file = Path(video_path)
        video_file.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(video_file), fps=max(1, int(round(motion_fps))))
        renderer = mj.Renderer(model, height=video_height, width=video_width)
        print(f"[Visualize] Recording to: {video_file}")

    dt = 1.0 / max(float(motion_fps), 1e-6)
    frame_idx = 0
    next_tick = time.perf_counter()

    with mjv.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -12.0

        while viewer.is_running():
            if frame_idx >= len(qpos_seq):
                if loop:
                    frame_idx = 0
                else:
                    break

            qpos = qpos_seq[frame_idx]
            data.qpos[:] = 0.0
            copy_len = min(model.nq, qpos.shape[0])
            data.qpos[:copy_len] = qpos[:copy_len]
            data.qvel[:] = 0.0
            mj.mj_forward(model, data)

            viewer.cam.lookat[:] = data.xpos[cam_body_id]
            viewer.sync()

            if writer is not None and renderer is not None:
                renderer.update_scene(data, camera=viewer.cam)
                writer.append_data(renderer.render())

            frame_idx += 1
            if rate_limit:
                next_tick += dt
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()

    if writer is not None:
        writer.close()
    if renderer is not None:
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BVH motion to gensong_wheel pkl via GMR")
    parser.add_argument("--bvh_file", type=str, required=True, help="Path to BVH file")
    parser.add_argument(
        "--src_human",
        type=str,
        default="bvh_lafan1",
        help="Source human profile key in IK_CONFIG_DICT (e.g., bvh_lafan1, bvh_unreal).",
    )
    parser.add_argument("--save_path", type=str, default=None, help="Output .pkl path")
    parser.add_argument("--target_fps", type=float, default=30.0, help="Downsample target FPS")
    parser.add_argument("--actual_human_height", type=float, default=1.75, help="Actual human height in meters")
    parser.add_argument(
        "--bvh_format",
        type=str,
        default="auto",
        choices=["auto", "lafan1", "nokov", "unreal"],
        help="BVH coordinate conversion. auto uses unreal for bvh_unreal_quat_compare.",
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        default=None,
        help="Source frame index to start from. Default auto-skips Unreal bind pose when detected.",
    )
    parser.add_argument("--disable_fingers", action="store_true", help="Disable finger mapping to hand DoFs")
    parser.add_argument("--visualize", action="store_true", help="Visualize retargeted qpos in MuJoCo")
    parser.add_argument("--loop", action="store_true", help="Loop playback when visualizing")
    parser.add_argument("--no_rate_limit", action="store_true", help="Visualize as fast as possible")
    parser.add_argument("--record_video", action="store_true", help="Record visualization to mp4")
    parser.add_argument("--video_path", type=str, default=None, help="Output mp4 path when recording")
    parser.add_argument("--video_width", type=int, default=1280, help="Video width when recording")
    parser.add_argument("--video_height", type=int, default=720, help="Video height when recording")
    parser.add_argument("--verbose", action="store_true", help="Verbose GMR logs")
    args = parser.parse_args()

    bvh_file = args.bvh_file
    if args.save_path is None:
        stem = Path(bvh_file).stem
        args.save_path = str(Path("assets") / "example_motions" / f"{stem}_gensong_wheel.pkl")

    try:
        import torch
        from general_motion_retargeting import GeneralMotionRetargeting as GMR
        from general_motion_retargeting import IK_CONFIG_DICT
        from general_motion_retargeting.kinematics_model import KinematicsModel
        from general_motion_retargeting.utils.lafan1 import load_bvh_file
    except Exception as e:
        raise RuntimeError(
            "Failed to import GMR modules. Please run this script in your `gmr` environment "
            "(python>=3.10 with mujoco/mink installed)."
        ) from e

    bvh_format = select_bvh_loader_format(args.src_human, args.bvh_format)
    frames_raw, human_height_default = load_bvh_file(bvh_file, format=bvh_format)

    frame_time = parse_bvh_frame_time(bvh_file)
    src_fps = 1.0 / frame_time
    step = max(1, int(round(src_fps / max(args.target_fps, 1e-3))))
    start_frame = args.start_frame if args.start_frame is not None else 0
    if args.start_frame is None and bvh_format == "unreal" and should_skip_unreal_bind_pose(frames_raw):
        start_frame = 1
        print("[BVH->Gensong] Auto-skipping frame 0 Unreal bind/rest pose.")
    if start_frame < 0 or start_frame >= len(frames_raw):
        raise RuntimeError(f"Invalid start frame {start_frame}; BVH has {len(frames_raw)} frames.")
    frames = [normalize_frame_for_lafan(frames_raw[i]) for i in range(start_frame, len(frames_raw), step)]
    aligned_fps = src_fps / step

    retarget = GMR(
        src_human=args.src_human,
        tgt_robot="gensong_wheel",
        actual_human_height=args.actual_human_height or human_height_default,
        verbose=args.verbose,
    )

    # Validate required human keys from IK config.
    if args.src_human not in IK_CONFIG_DICT or "gensong_wheel" not in IK_CONFIG_DICT[args.src_human]:
        raise RuntimeError(
            f"No IK config mapping for src_human='{args.src_human}' and tgt_robot='gensong_wheel' in IK_CONFIG_DICT."
        )
    ik_path = Path(IK_CONFIG_DICT[args.src_human]["gensong_wheel"])
    with open(ik_path, "r", encoding="utf-8") as f:
        ik = json.load(f)
    print(f"[BVH->Gensong] IK config: {ik_path}")
    print(f"[BVH->Gensong] BVH format: {bvh_format}, start frame: {start_frame}, step: {step}")
    required_keys = collect_required_human_keys(ik)
    if not required_keys:
        raise RuntimeError("IK config has no required human keys (empty match tables).")
    if not frames:
        raise RuntimeError("No frames loaded from BVH after FPS alignment.")

    sample_keys = set(frames[0].keys())
    present_required = [k for k in required_keys if k in sample_keys]
    missing_required = [k for k in required_keys if k not in sample_keys]
    print(
        f"[BVH->Gensong] Required human keys ({args.src_human}): "
        f"{len(present_required)}/{len(required_keys)} present in sampled frame."
    )
    if missing_required:
        show_missing = ", ".join(missing_required[:10])
        suffix = " ..." if len(missing_required) > 10 else ""
        print(f"[BVH->Gensong] Missing required keys: {show_missing}{suffix}")
    elif args.src_human == "bvh_unreal":
        print("[BVH->Gensong] bvh_unreal precheck passed on sampled frame.")

    hand_map_info = build_hand_qpos_map_info(retarget.robot_dof_names)
    hand_left_idx = hand_map_info.left_idx
    hand_right_idx = hand_map_info.right_idx
    print(
        "[BVH->Gensong] Hand DoF mapping: "
        f"left {len(hand_left_idx)}/{len(LEFT_HAND_DOF_NAMES)}, "
        f"right {len(hand_right_idx)}/{len(RIGHT_HAND_DOF_NAMES)}."
    )
    if hand_map_info.left_names_missing:
        print(f"[BVH->Gensong] Missing left hand DoFs: {', '.join(hand_map_info.left_names_missing)}")
    if hand_map_info.right_names_missing:
        print(f"[BVH->Gensong] Missing right hand DoFs: {', '.join(hand_map_info.right_names_missing)}")
    finger_state = create_finger_state()

    qpos_list = []
    skipped = 0
    finger_used = 0
    left_hand_available = 0
    right_hand_available = 0
    both_hand_available = 0
    for frame in frames:
        missing = [k for k in required_keys if k not in frame]
        if missing:
            skipped += 1
            continue
        qpos = retarget.retarget(frame)
        if not args.disable_fingers and (len(hand_left_idx) > 0 or len(hand_right_idx) > 0):
            left_cmd, right_cmd, left_ok, right_ok = extract_hand_targets(frame, finger_state)
            qpos = overlay_hand_qpos(qpos, hand_left_idx, hand_right_idx, left_cmd, right_cmd)
            finger_used += 1
            if left_ok:
                left_hand_available += 1
            if right_ok:
                right_hand_available += 1
            if left_ok and right_ok:
                both_hand_available += 1
        qpos_list.append(qpos.copy())

    if not qpos_list:
        raise RuntimeError(
            "No valid frames were retargeted. Please check BVH bone naming and IK key coverage."
        )

    qpos_arr = np.asarray(qpos_list, dtype=np.float64)
    root_pos, root_rot, dof_pos = infer_root_and_dof(qpos_arr)

    # Compute local_body_pos with FK (same style as existing motion_data pipeline).
    kinematics = KinematicsModel(retarget.xml_file, device="cpu")
    dof_for_fk = align_for_fk(dof_pos, qpos_arr, kinematics.num_dof)

    t = qpos_arr.shape[0]
    fk_root_pos = torch.zeros((t, 3), dtype=torch.float32)
    fk_root_rot = torch.zeros((t, 4), dtype=torch.float32)
    fk_root_rot[:, -1] = 1.0

    local_body_pos, _ = kinematics.forward_kinematics(
        fk_root_pos,
        fk_root_rot,
        torch.from_numpy(dof_for_fk).to(dtype=torch.float32),
    )

    motion_data = {
        "fps": float(aligned_fps),
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "local_body_pos": local_body_pos.detach().cpu().numpy(),
        "link_body_list": list(kinematics.body_names),
    }

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(motion_data, f)

    print("[BVH->Gensong] Done")
    print(f"  Input BVH: {bvh_file}")
    print(f"  Source FPS: {src_fps:.2f}")
    print(f"  Output FPS: {aligned_fps:.2f}")
    print(f"  Frames retargeted: {len(qpos_list)}")
    print(f"  Frames skipped (missing keys): {skipped}")
    if not args.disable_fingers:
        print(
            "  Hand keypoints available: "
            f"left={left_hand_available}, right={right_hand_available}, both={both_hand_available}"
        )
    print(f"  Finger mapping applied: {finger_used} frames")
    print(f"  Saved: {save_path}")

    if args.visualize:
        video_path = args.video_path
        if args.record_video and video_path is None:
            video_path = str(save_path.with_suffix(".mp4"))
        print("[BVH->Gensong] Launching viewer...")
        visualize_qpos_sequence(
            xml_file=retarget.xml_file,
            qpos_seq=qpos_arr,
            motion_fps=aligned_fps,
            loop=args.loop,
            rate_limit=not args.no_rate_limit,
            record_video=args.record_video,
            video_path=video_path,
            video_width=args.video_width,
            video_height=args.video_height,
        )


if __name__ == "__main__":
    main()
