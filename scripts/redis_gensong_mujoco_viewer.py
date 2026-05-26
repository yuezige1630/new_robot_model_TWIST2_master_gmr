#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

# Ensure direct execution imports the local package in this repo.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import redis
except ImportError as exc:
    raise RuntimeError("redis-py is required. Install it in the gmr env with `pip install redis[hiredis]`.") from exc

try:
    import mujoco as mj
    import mujoco.viewer as mjv
except ImportError as exc:
    raise RuntimeError("MuJoCo is required. Please run this script in the `gmr` conda environment.") from exc


def load_gmr_params():
    params_path = REPO_ROOT / "general_motion_retargeting" / "params.py"
    spec = importlib.util.spec_from_file_location("gmr_params", params_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load GMR params from {params_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GMR_PARAMS = load_gmr_params()
ROBOT_BASE_DICT = _GMR_PARAMS.ROBOT_BASE_DICT
ROBOT_XML_DICT = _GMR_PARAMS.ROBOT_XML_DICT
VIEWER_CAM_DISTANCE_DICT = _GMR_PARAMS.VIEWER_CAM_DISTANCE_DICT


def parse_json_array(raw: Optional[bytes], *, key: str) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        value = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        print(f"[RedisViewer] Failed to decode {key}: {exc}")
        return None

    if isinstance(value, dict):
        value = value.get("qpos", value.get("data", value.get("value")))
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except Exception as exc:
        print(f"[RedisViewer] Failed to parse {key} as numeric array: {exc}")
        return None
    if arr.size == 0 or not np.isfinite(arr).all():
        print(f"[RedisViewer] Ignoring invalid {key}: size={arr.size}")
        return None
    return arr


def parse_meta(raw: Optional[bytes]) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        value = json.loads(raw.decode("utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def copy_qpos_to_data(data: mj.MjData, qpos: np.ndarray) -> Tuple[int, int]:
    data.qpos[:] = 0.0
    copy_len = min(int(data.qpos.shape[0]), int(qpos.shape[0]))
    data.qpos[:copy_len] = qpos[:copy_len]
    return copy_len, int(qpos.shape[0])


def print_qpos_order(model: mj.MjModel) -> None:
    names = [f"qpos_{i}" for i in range(int(model.nq))]
    for j in range(model.njnt):
        start = int(model.jnt_qposadr[j])
        joint_type = int(model.jnt_type[j])
        joint_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"

        if joint_type in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            names[start] = joint_name
        elif joint_type == int(mj.mjtJoint.mjJNT_BALL):
            for k, label in enumerate(["quat_w", "quat_x", "quat_y", "quat_z"]):
                names[start + k] = f"{joint_name}_{label}"
        elif joint_type == int(mj.mjtJoint.mjJNT_FREE):
            labels = ["pos_x", "pos_y", "pos_z", "quat_w", "quat_x", "quat_y", "quat_z"]
            for k, label in enumerate(labels):
                names[start + k] = f"{joint_name}_{label}"

    print("[RedisViewer] MuJoCo qpos order:")
    for i, name in enumerate(names):
        print(f"  [{i}] {name}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize retargeted qpos from Redis in MuJoCo.")
    parser.add_argument("--robot", type=str, default="gensong_wheel", choices=sorted(ROBOT_XML_DICT.keys()))
    parser.add_argument("--xml_file", type=str, default=None, help="Override robot XML path.")
    parser.add_argument("--redis_ip", type=str, default="localhost", help="Redis host.")
    parser.add_argument("--redis_port", type=int, default=6379, help="Redis port.")
    parser.add_argument("--redis_db", type=int, default=0, help="Redis DB index.")
    parser.add_argument("--qpos_key", type=str, default=None, help="Redis key containing the mapped qpos JSON array.")
    parser.add_argument("--meta_key", type=str, default=None, help="Redis key containing metadata JSON.")
    parser.add_argument("--fps", type=float, default=60.0, help="Viewer polling/render FPS.")
    parser.add_argument("--stale_timeout", type=float, default=0.5, help="Seconds before showing stale warning.")
    parser.add_argument("--camera_follow", action="store_true", help="Keep the camera centered on the robot base body.")
    parser.add_argument("--print_status", action="store_true", help="Print live Redis seq/stale/qpos info.")
    parser.add_argument("--print_qpos_order", action="store_true", help="Print MuJoCo qpos order before launching viewer.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    robot_name = args.robot
    qpos_key = args.qpos_key or f"traj_qpos_{robot_name}"
    meta_key = args.meta_key or f"traj_meta_{robot_name}"
    xml_file = args.xml_file or str(ROBOT_XML_DICT[robot_name])

    model = mj.MjModel.from_xml_path(xml_file)
    data = mj.MjData(model)
    if args.print_qpos_order:
        print_qpos_order(model)

    redis_client = redis.Redis(host=args.redis_ip, port=args.redis_port, db=args.redis_db)
    redis_client.ping()

    cam_body_id = 0
    base_body = ROBOT_BASE_DICT.get(robot_name)
    if base_body:
        body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, base_body)
        if body_id != -1:
            cam_body_id = int(body_id)

    dt = 1.0 / max(float(args.fps), 1e-6)
    last_data_time = 0.0
    last_seq = None
    last_marker = None
    last_status_time = 0.0
    next_tick = time.perf_counter()

    print(f"[RedisViewer] Connected to Redis {args.redis_ip}:{args.redis_port}/{args.redis_db}")
    print(f"[RedisViewer] Reading qpos key: {qpos_key}")
    print(f"[RedisViewer] Robot XML: {xml_file}")

    with mjv.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = VIEWER_CAM_DISTANCE_DICT.get(robot_name, 3.0)
        viewer.cam.elevation = -12.0

        while viewer.is_running():
            raw_qpos, raw_meta = redis_client.mget(qpos_key, meta_key)
            qpos = parse_json_array(raw_qpos, key=qpos_key)
            meta = parse_meta(raw_meta)

            if qpos is not None:
                copied, received = copy_qpos_to_data(data, qpos)
                mj.mj_forward(model, data)
                last_seq = meta.get("seq", last_seq)
                marker = meta.get("seq", meta.get("t_action_ms", raw_qpos))
                if marker != last_marker:
                    last_marker = marker
                    last_data_time = time.time()
                if args.camera_follow:
                    viewer.cam.lookat[:] = data.xpos[cam_body_id]

                if args.print_status and time.time() - last_status_time > 0.5:
                    stale = bool(meta.get("stale", False))
                    print(
                        f"[RedisViewer] seq={last_seq} copied={copied}/{model.nq} "
                        f"received={received} stale={stale}",
                        end="\r",
                    )
                    last_status_time = time.time()
            elif last_data_time == 0.0 and time.time() - last_status_time > 1.0:
                print(f"[RedisViewer] Waiting for Redis key `{qpos_key}` ...", end="\r")
                last_status_time = time.time()

            if last_data_time > 0.0 and time.time() - last_data_time > args.stale_timeout:
                if args.print_status and time.time() - last_status_time > 0.5:
                    print(f"[RedisViewer] No fresh qpos for {time.time() - last_data_time:.2f}s", end="\r")
                    last_status_time = time.time()

            viewer.sync()

            next_tick += dt
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()


if __name__ == "__main__":
    # Helps MuJoCo find relative mesh paths when launched from another directory.
    os.chdir(REPO_ROOT)
    main()
