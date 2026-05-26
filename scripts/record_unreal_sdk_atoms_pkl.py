#!/usr/bin/env python3
"""Record VDMocap DataRead SDK streams into atom-segmented .pkl files.

Workflow (9 manipulation atoms, in order):
  1. Perform Atom 01, press Enter or Space -> saves atom01.pkl, starts Atom 02
  2. Repeat through Atom 09
  3. Press Enter/Space after Atom 09 to finalize atom09.pkl and exit

Ctrl-C saves the in-progress segment before exit.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy_gensong.adapters.xrobot_to_smplx_frame import build_unreal_human_frame

PKL_FORMAT = "twist2_sdk_mocap_atom_v1"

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

ATOM_LIBRARY: List[Dict[str, str]] = [
    {
        "atom_id": "atom01",
        "title": "整机复位待命",
        "function": "任务起始预备动作，整机回归安全中立姿态",
        "description": "移动底盘锁定位置，单臂收回至基准姿态，末端执行器完全张开",
        "completion": "各关节角度归位、底盘姿态稳定、末端开度达到标准值",
    },
    {
        "atom_id": "atom02",
        "title": "双臂安全趋近",
        "function": "平稳靠近目标箱体，规避碰撞、剐蹭风险",
        "description": "单臂沿规划路径匀速进给，末端保持水平姿态，全程远离周边障碍物与箱体边缘",
        "completion": "适配常规工位、狭小空间、密集物料区的靠近作业",
    },
    {
        "atom_id": "atom03",
        "title": "末端执行器合拢夹持",
        "function": "完成物料稳定抓取，为核心取料动作",
        "description": "末端执行器匀速向内合拢，结合力传感器反馈自适应调节夹持力度，夹持到位后锁止姿态",
        "completion": "力觉+视觉双重校验，避免夹空、打滑、物料变形",
    },
    {
        "atom_id": "atom04",
        "title": "垂直抬升脱离",
        "function": "将箱体垂直抬起，脱离原有支撑面",
        "description": "保持夹持锁止状态，单臂竖直向上抬升，离地高度根据箱体尺寸自适应调节（常规 5~15cm）",
        "completion": "视觉确认箱体底部完全脱离台面/地面，无接触、无拖拽",
    },
    {
        "atom_id": "atom05",
        "title": "平稳转运",
        "function": "跨工位、跨区域物料输送",
        "description": "单臂姿态全程固定，保持箱体水平；移动底盘匀速行进，无急停、无抖动",
        "completion": "支持直线行进、绕障行进，适配短/长距离转运",
    },
    {
        "atom_id": "atom06",
        "title": "目标点位悬停对位",
        "function": "放置物料前完成高精度定位校准",
        "description": "底盘抵达目标区域后锁定，单臂带动箱体减速悬停，微调位置与姿态",
        "completion": "对齐放置基准位置，适配平面摆放、多层堆叠、限位区域放置",
    },
    {
        "atom_id": "atom07",
        "title": "垂直下放贴合",
        "function": "平稳下放箱体，完成落料前置动作",
        "description": "单臂带动箱体竖直匀速下降，实时监测接触受力，接触支撑面后自动减速缓冲",
        "completion": "可适配轻微不平整地面/台面，自适应调整下放姿态",
    },
    {
        "atom_id": "atom08",
        "title": "末端执行器同步松夹释放",
        "function": "完成物料释放，为核心放料动作",
        "description": "确认箱体完全由支撑面承载后，末端执行器缓慢张开释放物料",
        "completion": "防止单侧受力导致箱体倾倒、偏移",
    },
    {
        "atom_id": "atom09",
        "title": "回位",
        "function": "单次搬运任务收尾，整机回归安全状态",
        "description": "末端保持张开状态，单臂收回至安全姿态，底盘可返回待命区或下一作业点",
        "completion": "等待新任务指令",
    },
]


@dataclass
class FrameSample:
    record_time_ns: int
    t_rel_s: float
    dt_s: float
    body_valid: bool
    left_hand_valid: bool
    right_hand_valid: bool
    xrobot_body: Dict[str, Tuple[np.ndarray, np.ndarray]]
    unreal_body: Dict[str, Tuple[np.ndarray, np.ndarray]]
    left_hand: Dict[str, Tuple[np.ndarray, np.ndarray]]
    right_hand: Dict[str, Tuple[np.ndarray, np.ndarray]]
    controller: dict


class AtomSegmentBuffer:
    def __init__(self, atom_meta: Dict[str, str], segment_start_t: float) -> None:
        self.atom_meta = dict(atom_meta)
        self.segment_start_t = segment_start_t
        self.frames: List[FrameSample] = []

    def add(self, frame: FrameSample) -> None:
        self.frames.append(frame)

    def __len__(self) -> int:
        return len(self.frames)


def _load_unreal_streamer_class():
    module_path = ROOT / "deploy_gensong" / "io" / "unreal_streamer.py"
    spec = importlib.util.spec_from_file_location("unreal_streamer_mod", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.unrealRobotStreamer


def _unpack_hand(hand_frame) -> Tuple[bool, Dict[str, object]]:
    if isinstance(hand_frame, tuple) and len(hand_frame) == 2:
        valid, data = hand_frame
        return bool(valid), data if isinstance(data, dict) else {}
    return False, {}


def _copy_pose_dict(data: Optional[Dict[str, object]]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if not data:
        return out
    for key, pose in data.items():
        if pose is None or len(pose) != 2:
            continue
        pos = np.asarray(pose[0], dtype=np.float64)
        quat = np.asarray(pose[1], dtype=np.float64)
        if pos.shape != (3,) or quat.shape != (4,):
            continue
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            continue
        out[key] = (pos.copy(), quat.copy())
    return out


def _pose_dict_to_stacked(
    frames: List[FrameSample],
    attr: str,
    keys: Iterable[str],
) -> Tuple[np.ndarray, np.ndarray]:
    key_list = list(keys)
    t = len(frames)
    n = len(key_list)
    pos = np.full((t, n, 3), np.nan, dtype=np.float64)
    quat = np.full((t, n, 4), np.nan, dtype=np.float64)
    for ti, frame in enumerate(frames):
        data: Dict[str, Tuple[np.ndarray, np.ndarray]] = getattr(frame, attr)
        for ki, key in enumerate(key_list):
            pose = data.get(key)
            if pose is None:
                continue
            pos[ti, ki] = pose[0]
            quat[ti, ki] = pose[1]
    return pos, quat


def _estimate_fps(timestamps_ns: np.ndarray, fallback_fps: float) -> float:
    if timestamps_ns.shape[0] < 2:
        return fallback_fps
    dt = np.diff(timestamps_ns.astype(np.float64)) * 1e-9
    dt = dt[np.isfinite(dt)]
    dt = dt[dt > 1e-4]
    if dt.size == 0:
        return fallback_fps
    fps = 1.0 / float(np.median(dt))
    return float(np.clip(fps, 1.0, 240.0))


def buffer_to_pkl_dict(
    buffer: AtomSegmentBuffer,
    *,
    body_names: str,
    session_name: str,
    fallback_fps: float,
) -> dict:
    frames = buffer.frames
    if not frames:
        timestamps_ns = np.zeros((0,), dtype=np.int64)
        t_rel_s = np.zeros((0,), dtype=np.float64)
        dt_s = np.zeros((0,), dtype=np.float64)
    else:
        timestamps_ns = np.asarray([f.record_time_ns for f in frames], dtype=np.int64)
        t_rel_s = np.asarray([f.t_rel_s for f in frames], dtype=np.float64)
        dt_s = np.asarray([f.dt_s for f in frames], dtype=np.float64)

    fps = _estimate_fps(timestamps_ns, fallback_fps)
    atom_meta = dict(buffer.atom_meta)
    payload: dict = {
        "format": PKL_FORMAT,
        "atom_id": atom_meta["atom_id"],
        "atom_meta": atom_meta,
        "session_name": session_name,
        "body_names": body_names,
        "fps": fps,
        "num_frames": len(frames),
        "segment_duration_s": float(t_rel_s[-1] - t_rel_s[0]) if len(frames) >= 2 else 0.0,
        "record_time_ns": timestamps_ns,
        "t_rel_s": t_rel_s,
        "dt_s": dt_s,
        "body_valid": np.asarray([f.body_valid for f in frames], dtype=bool),
        "left_hand_valid": np.asarray([f.left_hand_valid for f in frames], dtype=bool),
        "right_hand_valid": np.asarray([f.right_hand_valid for f in frames], dtype=bool),
        "left_hand_keys": list(LEFT_HAND_KEYS),
        "right_hand_keys": list(RIGHT_HAND_KEYS),
        "controller_data": [f.controller for f in frames],
    }

    if body_names in ("xrobot", "both"):
        payload["xrobot_body_keys"] = list(XROBOT_BODY_KEYS)
        payload["xrobot_pos"], payload["xrobot_quat"] = _pose_dict_to_stacked(frames, "xrobot_body", XROBOT_BODY_KEYS)
    if body_names in ("unreal", "both"):
        payload["unreal_body_keys"] = list(UNREAL_BODY_KEYS)
        payload["unreal_pos"], payload["unreal_quat"] = _pose_dict_to_stacked(frames, "unreal_body", UNREAL_BODY_KEYS)

    lh_pos, lh_quat = _pose_dict_to_stacked(frames, "left_hand", LEFT_HAND_KEYS)
    rh_pos, rh_quat = _pose_dict_to_stacked(frames, "right_hand", RIGHT_HAND_KEYS)
    payload["left_hand_pos"] = lh_pos
    payload["left_hand_quat"] = lh_quat
    payload["right_hand_pos"] = rh_pos
    payload["right_hand_quat"] = rh_quat
    return payload


def save_atom_pkl(
    buffer: AtomSegmentBuffer,
    output_path: Path,
    *,
    body_names: str,
    session_name: str,
    fallback_fps: float,
    min_frames: int,
) -> Path:
    n = len(buffer)
    if n < min_frames:
        print(f"[RecordAtoms] Warning: {buffer.atom_meta['atom_id']} has only {n} frames (< {min_frames}).")
    motion = buffer_to_pkl_dict(
        buffer,
        body_names=body_names,
        session_name=session_name,
        fallback_fps=fallback_fps,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(motion, f)
    return output_path


def _make_session_dir(output_dir: Optional[str], session_name: Optional[str]) -> Tuple[Path, str]:
    name = session_name or time.strftime("sdk_atoms_%Y%m%d_%H%M%S")
    if output_dir:
        session_dir = Path(output_dir).expanduser() / name
    else:
        session_dir = Path("logs") / "sdk_pkl" / name
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir, name


def _print_atom_banner(atom_meta: Dict[str, str], index: int, total: int) -> None:
    print("\n" + "=" * 72)
    print(f"[Atom {index:02d}/{total}] {atom_meta['atom_id']} — {atom_meta['title']}")
    print(f"  功能: {atom_meta['function']}")
    print(f"  动作: {atom_meta['description']}")
    print(f"  完成: {atom_meta['completion']}")
    print("  >>> 完成本段动作后按 [Enter] 或 [Space] 保存并进入下一段 <<<")
    print("=" * 72 + "\n")


def _print_usage_hint() -> None:
    print(
        "\n[RecordAtoms] 操作说明:\n"
        "  - 按顺序完成 Atom 01 ~ Atom 09\n"
        "  - 每完成一个动作原子，按 Enter 或 Space 保存当前段为 atomXX.pkl\n"
        "  - 第 1 段从启动即开始录制，无需先按键\n"
        "  - Ctrl-C 会保存当前未结束段后退出\n"
    )


class SegmentKeyListener:
    """Non-blocking Enter/Space detector on a TTY stdin."""

    def __init__(self, debounce_s: float = 0.35) -> None:
        self._debounce_s = debounce_s
        self._last_fire = 0.0
        self._old_term: Optional[list] = None
        self._enabled = sys.stdin.isatty()

    def __enter__(self) -> "SegmentKeyListener":
        if self._enabled:
            self._old_term = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._enabled and self._old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_term)

    def poll_segment(self) -> bool:
        if not self._enabled:
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return False
        ch = sys.stdin.read(1)
        if ch not in ("\n", "\r", " "):
            return False
        now = time.time()
        if now - self._last_fire < self._debounce_s:
            return False
        self._last_fire = now
        return True


def capture_frame(
    streamer,
    *,
    body_names: str,
    session_start: float,
    last_sample_t: float,
    include_invalid: bool,
) -> Tuple[Optional[FrameSample], float]:
    body_data, left_hand_frame, right_hand_frame, controller_data, _ = streamer.get_current_frame()
    body_valid = body_data is not None
    left_valid, left_hand_data = _unpack_hand(left_hand_frame)
    right_valid, right_hand_data = _unpack_hand(right_hand_frame)

    if not body_valid and not include_invalid:
        return None, last_sample_t

    now = time.time()
    xrobot_body = _copy_pose_dict(body_data) if body_data is not None else {}
    unreal_body: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if body_data is not None and body_names in ("unreal", "both"):
        unreal_dict, _ = build_unreal_human_frame(body_data, None)
        unreal_body = _copy_pose_dict(unreal_dict)

    frame = FrameSample(
        record_time_ns=time.time_ns(),
        t_rel_s=now - session_start,
        dt_s=now - last_sample_t,
        body_valid=body_valid,
        left_hand_valid=left_valid,
        right_hand_valid=right_valid,
        xrobot_body=xrobot_body if body_names in ("xrobot", "both") else {},
        unreal_body=unreal_body,
        left_hand=_copy_pose_dict(left_hand_data),
        right_hand=_copy_pose_dict(right_hand_data),
        controller=controller_data if isinstance(controller_data, dict) else {},
    )
    return frame, now


def update_manifest(manifest_path: Path, entry: dict) -> None:
    records: List[dict] = []
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError):
            records = []
    records.append(entry)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record DataRead SDK mocap into atom-segmented .pkl files (Enter/Space to split)."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Session root directory. Default: logs/sdk_pkl/<session_name>/",
    )
    parser.add_argument("--session_name", type=str, default=None, help="Session folder name.")
    parser.add_argument("--fps", type=float, default=100.0, help="Polling FPS. <=0 records as fast as possible.")
    parser.add_argument(
        "--body_names",
        choices=["xrobot", "unreal", "both"],
        default="both",
        help="Body naming to store in each .pkl.",
    )
    parser.add_argument(
        "--include_invalid",
        action="store_true",
        help="Record rows even when SDK body frame is invalid.",
    )
    parser.add_argument("--min_frames", type=int, default=1, help="Warn if a saved segment has fewer frames.")
    parser.add_argument("--print_every", type=int, default=100, help="Print progress every N frames in current segment.")
    parser.add_argument(
        "--no_tty",
        action="store_true",
        help="Disable keyboard segmentation (for non-interactive/debug; segments never auto-advance).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    session_dir, session_name = _make_session_dir(args.output_dir, args.session_name)
    manifest_path = session_dir / "atom_manifest.json"

    unreal_robot_streamer = _load_unreal_streamer_class()
    streamer = unreal_robot_streamer()

    period = 1.0 / args.fps if args.fps > 0 else 0.0
    session_start = time.time()
    last_sample_t = session_start
    saved_paths: List[Path] = []

    atom_index = 0
    total_atoms = len(ATOM_LIBRARY)
    current_buffer = AtomSegmentBuffer(ATOM_LIBRARY[atom_index], segment_start_t=session_start)

    _print_usage_hint()
    _print_atom_banner(ATOM_LIBRARY[atom_index], atom_index + 1, total_atoms)
    print(f"[RecordAtoms] Session: {session_dir}")
    print(f"[RecordAtoms] body_names={args.body_names} target_fps={args.fps}")

    segment_frames = 0
    polled = 0

    def finalize_current_segment() -> Optional[Path]:
        nonlocal current_buffer, segment_frames, atom_index
        atom_meta = current_buffer.atom_meta
        out_path = session_dir / f"{atom_meta['atom_id']}.pkl"
        path = save_atom_pkl(
            current_buffer,
            out_path,
            body_names=args.body_names,
            session_name=session_name,
            fallback_fps=args.fps if args.fps > 0 else 100.0,
            min_frames=args.min_frames,
        )
        update_manifest(
            manifest_path,
            {
                "atom_id": atom_meta["atom_id"],
                "title": atom_meta["title"],
                "path": str(path),
                "num_frames": len(current_buffer),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        saved_paths.append(path)
        print(f"[RecordAtoms] Saved {path.name}: {len(current_buffer)} frames")
        segment_frames = 0
        atom_index += 1
        if atom_index < total_atoms:
            current_buffer = AtomSegmentBuffer(ATOM_LIBRARY[atom_index], segment_start_t=time.time())
            _print_atom_banner(ATOM_LIBRARY[atom_index], atom_index + 1, total_atoms)
        return path

    all_done = False

    listener: Optional[SegmentKeyListener] = None if args.no_tty else SegmentKeyListener()

    try:
        ctx = listener if listener is not None else _null_context()
        with ctx:
            while not all_done:
                loop_t = time.time()

                frame, last_sample_t = capture_frame(
                    streamer,
                    body_names=args.body_names,
                    session_start=session_start,
                    last_sample_t=last_sample_t,
                    include_invalid=args.include_invalid,
                )
                polled += 1
                if frame is not None:
                    current_buffer.add(frame)
                    segment_frames += 1
                    if args.print_every > 0 and segment_frames % args.print_every == 0:
                        print(
                            f"[RecordAtoms] {current_buffer.atom_meta['atom_id']}: "
                            f"{segment_frames} frames (polled={polled})"
                        )

                if listener is not None and listener.poll_segment():
                    if atom_index >= total_atoms:
                        print("[RecordAtoms] All 9 atoms already saved.")
                        all_done = True
                    else:
                        finalize_current_segment()
                        if atom_index >= total_atoms:
                            print("[RecordAtoms] All 9 atoms recorded. Press Ctrl-C to exit.")
                            all_done = True

                elapsed = time.time() - loop_t
                if period > 0 and elapsed < period:
                    time.sleep(period - elapsed)

    except KeyboardInterrupt:
        print("\n[RecordAtoms] Interrupted.")
        if len(current_buffer) > 0 and atom_index < total_atoms:
            finalize_current_segment()
    finally:
        streamer.close()

    print(f"\n[RecordAtoms] Session complete: {session_dir}")
    print(f"[RecordAtoms] Saved {len(saved_paths)} segment(s):")
    for p in saved_paths:
        print(f"  - {p}")
    print(f"[RecordAtoms] Manifest: {manifest_path}")
    return 0


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


if __name__ == "__main__":
    sys.exit(main())
