#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if np.isfinite(n) and n > 1e-12:
        return q / n
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def load_vendor_csv(path: str):
    import pandas as pd
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    return df


def infer_fps_from_time_ms(df, fallback_fps=60.0):
    if "time(ms)" not in df.columns:
        return fallback_fps
    t = df["time(ms)"].to_numpy(dtype=np.float64)
    if t.size < 2:
        return fallback_fps
    dt_ms = np.diff(t)
    dt_ms = dt_ms[np.isfinite(dt_ms) & (dt_ms > 0)]
    if dt_ms.size == 0:
        return fallback_fps
    dt = float(np.median(dt_ms)) / 1000.0
    if dt <= 1e-6:
        return fallback_fps
    fps = 1.0 / dt
    if fps < 1.0 or fps > 240.0:
        return fallback_fps
    return float(fps)


def detect_csv_schema(df) -> str:
    cols = set(df.columns)
    if any(c.endswith(" position X(m)") for c in cols):
        return "vendor_text"
    # Example: unreal_Hips_px, unreal_Hips_qw
    if any(re.match(r"^unreal_.+_px$", c) for c in cols):
        return "unreal_prefixed"
    return "unknown"


def extract_joint_names(df, schema: str):
    joints = []
    if schema == "vendor_text":
        suffix = " position X(m)"
        for c in df.columns:
            if c.endswith(suffix):
                joints.append(c[: -len(suffix)])
    elif schema == "unreal_prefixed":
        for c in df.columns:
            m = re.match(r"^unreal_(.+)_px$", c)
            if m:
                joints.append(m.group(1))
    return sorted(set(joints))


def row_to_human_data(df, idx, joints, schema: str):
    row = df.iloc[idx]
    out = {}
    for j in joints:
        if schema == "vendor_text":
            px = float(row.get(f"{j} position X(m)", np.nan))
            py = float(row.get(f"{j} position Y(m)", np.nan))
            pz = float(row.get(f"{j} position Z(m)", np.nan))
            qw = float(row.get(f"{j} quaternion W", np.nan))
            qx = float(row.get(f"{j} quaternion X", np.nan))
            qy = float(row.get(f"{j} quaternion Y", np.nan))
            qz = float(row.get(f"{j} quaternion Z", np.nan))
        elif schema == "unreal_prefixed":
            px = float(row.get(f"unreal_{j}_px", np.nan))
            py = float(row.get(f"unreal_{j}_py", np.nan))
            pz = float(row.get(f"unreal_{j}_pz", np.nan))
            qw = float(row.get(f"unreal_{j}_qw", np.nan))
            qx = float(row.get(f"unreal_{j}_qx", np.nan))
            qy = float(row.get(f"unreal_{j}_qy", np.nan))
            qz = float(row.get(f"unreal_{j}_qz", np.nan))
        else:
            continue

        if not (
            np.isfinite(px)
            and np.isfinite(py)
            and np.isfinite(pz)
            and np.isfinite(qw)
            and np.isfinite(qx)
            and np.isfinite(qy)
            and np.isfinite(qz)
        ):
            continue
        out[j] = [[px, py, pz], [qw, qx, qy, qz]]
    return out


def align_world_y_to_x(human_data: Dict[str, List[List[float]]]) -> Dict[str, List[List[float]]]:
    """human +Y forward -> robot +X forward.

    Position: (x,y,z) -> (y,-x,z)
    Quaternion: q' = q_world ⊗ q, where q_world = Rz(-90deg) in wxyz.
    """
    q_world = np.array([0.70710678, 0.0, 0.0, -0.70710678], dtype=np.float64)
    out: Dict[str, List[List[float]]] = {}
    for k, v in human_data.items():
        p = np.asarray(v[0], dtype=np.float64).reshape(3)
        q = _normalize_quat_wxyz(np.asarray(v[1], dtype=np.float64))
        p2 = np.array([p[1], -p[0], p[2]], dtype=np.float64)
        q2 = _normalize_quat_wxyz(_quat_mul_wxyz(q_world, q))
        out[k] = [p2.tolist(), q2.tolist()]
    return out


def align_world_x_to_y(human_data: Dict[str, List[List[float]]]) -> Dict[str, List[List[float]]]:
    """human +X forward -> robot +Y forward.

    Position: (x,y,z) -> (-y,x,z)
    Quaternion: q' = q_world ⊗ q, where q_world = Rz(90deg) in wxyz.
    """
    q_world = np.array([0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float64)
    out: Dict[str, List[List[float]]] = {}
    for k, v in human_data.items():
        p = np.asarray(v[0], dtype=np.float64).reshape(3)
        q = _normalize_quat_wxyz(np.asarray(v[1], dtype=np.float64))
        p2 = np.array([-p[1], p[0], p[2]], dtype=np.float64)
        q2 = _normalize_quat_wxyz(_quat_mul_wxyz(q_world, q))
        out[k] = [p2.tolist(), q2.tolist()]
    return out


def align_world_180_yaw(human_data: Dict[str, List[List[float]]]) -> Dict[str, List[List[float]]]:
    """Rotate 180deg around Z axis.

    Position: (x,y,z) -> (-x,-y,z)
    Quaternion: q' = q_world ⊗ q, where q_world = Rz(180deg) in wxyz.
    """
    q_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    out: Dict[str, List[List[float]]] = {}
    for k, v in human_data.items():
        p = np.asarray(v[0], dtype=np.float64).reshape(3)
        q = _normalize_quat_wxyz(np.asarray(v[1], dtype=np.float64))
        p2 = np.array([-p[0], -p[1], p[2]], dtype=np.float64)
        q2 = _normalize_quat_wxyz(_quat_mul_wxyz(q_world, q))
        out[k] = [p2.tolist(), q2.tolist()]
    return out


def main():
    ap = argparse.ArgumentParser(description="Vendor CSV -> GMR -> robot viewer")
    ap.add_argument(
        "--csv_file",
        type=str,
        required=True,
        help="Vendor CSV file with position+quaternion columns.",
    )
    ap.add_argument(
        "--robot",
        type=str,
        default="gensong_wheel",
        help="Target robot name.",
    )
    ap.add_argument(
        "--src_human",
        type=str,
        default="real",
        help="GMR src_human (must exist in params.IK_CONFIG_DICT).",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Playback FPS. If omitted, inferred from time(ms).",
    )
    ap.add_argument("--start", type=int, default=0, help="Start frame index.")
    ap.add_argument(
        "--end", type=int, default=-1, help="End frame index (inclusive). -1 means last."
    )
    ap.add_argument("--stride", type=int, default=1, help="Frame stride.")
    ap.add_argument("--loop", action="store_true", help="Loop playback.")
    ap.add_argument(
        "--rate_limit", action="store_true", help="Rate limit playback to fps."
    )
    ap.add_argument(
        "--world_align",
        type=str,
        default="y2x",
        choices=["none", "y2x", "x2y", "180"],
        help="World coordinate alignment: none=disable, y2x=+Y->+X (-90deg), x2y=+X->+Y (+90deg), 180=180deg rotation.",
    )
    ap.add_argument(
        "--record_video", action="store_true", help="Record an mp4 under videos/."
    )
    args = ap.parse_args()

    df = load_vendor_csv(args.csv_file)
    schema = detect_csv_schema(df)
    if schema == "unknown":
        raise SystemExit(
            "Unsupported CSV schema. Expected either "
            "'<joint> position X(m)' style columns or 'unreal_<joint>_px' style columns."
        )
    print(f"[CSV] Detected schema: {schema}")

    joints = extract_joint_names(df, schema)
    if len(joints) == 0:
        raise SystemExit("No joints found in CSV.")
    print(f"[CSV] Found {len(joints)} joints.")

    inferred_fps = infer_fps_from_time_ms(df, fallback_fps=60.0)
    fps = float(args.fps) if args.fps is not None else inferred_fps

    retarget = GMR(
        src_human=args.src_human,
        tgt_robot=args.robot,
        actual_human_height=None,
        verbose=True,
    )

    video_path = None
    if args.record_video:
        stem = args.csv_file.split("/")[-1].rsplit(".", 1)[0]
        video_path = f"videos/{args.robot}_{stem}.mp4"

    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=video_path,
    )

    start = max(int(args.start), 0)
    end = int(args.end)
    if end < 0:
        end = len(df) - 1
    end = min(end, len(df) - 1)

    i = start
    while True:
        if i > end:
            if args.loop:
                i = start
            else:
                break

        human = row_to_human_data(df, i, joints, schema)

        if args.world_align == "none":
            aligned = human
        elif args.world_align == "y2x":
            aligned = align_world_y_to_x(human)
        elif args.world_align == "x2y":
            aligned = align_world_x_to_y(human)
        elif args.world_align == "180":
            aligned = align_world_180_yaw(human)
        else:
            aligned = human

        qpos = retarget.retarget(aligned, offset_to_ground=True)
        viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retarget.scaled_human_data,
            show_human_body_name=False,
            rate_limit=args.rate_limit,
            follow_camera=True,
        )

        i += max(int(args.stride), 1)

    viewer.close()
    time.sleep(0.2)


if __name__ == "__main__":
    main()
