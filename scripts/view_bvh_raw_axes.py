#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

# Use local repo modules without importing top-level general_motion_retargeting __init__.
REPO_ROOT = Path(__file__).resolve().parents[1]
GMR_ROOT = REPO_ROOT / "general_motion_retargeting"
if str(GMR_ROOT) not in sys.path:
    sys.path.insert(0, str(GMR_ROOT))

from utils.lafan_vendor.extract import read_bvh
import utils.lafan_vendor.utils as lafan_utils


def parse_bvh_header_info(bvh_file: str) -> Tuple[List[str], float]:
    root_channels: List[str] = []
    frame_time = 1.0 / 30.0
    seen_root = False

    with open(bvh_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("ROOT "):
                seen_root = True
                continue

            if seen_root and not root_channels:
                m = re.match(r"CHANNELS\s+\d+\s+(.+)$", s)
                if m:
                    root_channels = m.group(1).split()

            m_time = re.match(r"Frame Time:\s*([0-9eE+\-.]+)$", s)
            if m_time:
                value = float(m_time.group(1))
                if value > 1e-8:
                    frame_time = value
                break

    return root_channels, frame_time


def infer_up_axis(global_pos: np.ndarray, bones: Sequence[str]) -> str:
    if "Hips" in bones and "Head" in bones:
        hips_i = bones.index("Hips")
        head_i = bones.index("Head")
        delta = global_pos[0, head_i] - global_pos[0, hips_i]
    else:
        delta = np.ptp(global_pos[0], axis=0)

    axis_idx = int(np.argmax(np.abs(delta)))
    axis_name = "XYZ"[axis_idx]
    sign = "+" if float(delta[axis_idx]) >= 0.0 else "-"
    return f"{sign}{axis_name}"


def add_sphere(viewer, mj, pos: np.ndarray, radius: float, rgba: Tuple[float, float, float, float]) -> None:
    geom = viewer.user_scn.geoms[viewer.user_scn.ngeom]
    mj.mjv_initGeom(
        geom,
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0], dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    viewer.user_scn.ngeom += 1


def add_arrow(
    viewer,
    mj,
    start: np.ndarray,
    end: np.ndarray,
    rgba: Tuple[float, float, float, float],
    width: float,
) -> None:
    geom = viewer.user_scn.geoms[viewer.user_scn.ngeom]
    mj.mjv_initGeom(
        geom,
        type=mj.mjtGeom.mjGEOM_ARROW,
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    mj.mjv_connector(
        geom,
        type=mj.mjtGeom.mjGEOM_ARROW,
        width=float(width),
        from_=np.asarray(start, dtype=np.float64),
        to=np.asarray(end, dtype=np.float64),
    )
    viewer.user_scn.ngeom += 1


def draw_axes(
    viewer,
    mj,
    origin: np.ndarray,
    basis: np.ndarray,
    axis_len: float,
    axis_width: float,
    alpha: float = 1.0,
) -> None:
    colors = (
        (1.0, 0.0, 0.0, alpha),  # +X red
        (0.0, 1.0, 0.0, alpha),  # +Y green
        (0.0, 0.0, 1.0, alpha),  # +Z blue
    )
    for i in range(3):
        end = origin + basis[:, i] * axis_len
        add_arrow(viewer, mj, origin, end, colors[i], axis_width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize raw BVH coordinate axes (no frame conversion).")
    parser.add_argument("--bvh_file", type=str, required=True, help="Input BVH file.")
    parser.add_argument("--scale", type=float, default=0.01, help="Position scale (default 0.01 for cm->m).")
    parser.add_argument("--start_frame", type=int, default=0, help="Start frame index.")
    parser.add_argument("--end_frame", type=int, default=None, help="End frame index (exclusive).")
    parser.add_argument("--step", type=int, default=1, help="Frame stride.")
    parser.add_argument("--loop", action="store_true", help="Loop playback.")
    parser.add_argument("--no_rate_limit", action="store_true", help="Play as fast as possible.")
    parser.add_argument("--fps", type=float, default=None, help="Override playback fps.")
    parser.add_argument("--axis_length", type=float, default=0.20, help="World axis arrow length.")
    parser.add_argument("--axis_width", type=float, default=0.006, help="Arrow width.")
    parser.add_argument("--draw_joint_axes", action="store_true", help="Draw RGB local axes for every joint.")
    parser.add_argument("--joint_axis_length", type=float, default=0.05, help="Per-joint local axis length.")
    parser.add_argument("--draw_joint_points", action="store_true", help="Draw spheres at each joint.")
    parser.add_argument("--joint_radius", type=float, default=0.01, help="Joint sphere radius.")
    parser.add_argument("--hide_bones", action="store_true", help="Hide bone links.")
    args = parser.parse_args()

    bvh_file = args.bvh_file
    if args.step < 1:
        raise ValueError("--step must be >= 1.")

    root_channels, frame_time = parse_bvh_header_info(bvh_file)
    start = args.start_frame if args.start_frame > 0 else None
    anim = read_bvh(bvh_file, start=start, end=args.end_frame)
    global_quat, global_pos = lafan_utils.quat_fk(anim.quats, anim.pos, anim.parents)

    indices = list(range(0, global_pos.shape[0], args.step))
    if not indices:
        raise RuntimeError("No frame to display after applying start/end/step.")

    bvh_up = infer_up_axis(global_pos, anim.bones)
    play_fps = args.fps if args.fps is not None else (1.0 / max(frame_time * args.step, 1e-8))

    print("[BVH Raw View] File:", bvh_file)
    print("[BVH Raw View] Root channels:", " ".join(root_channels) if root_channels else "<unknown>")
    print(f"[BVH Raw View] Source frame time: {frame_time:.6f} s ({1.0 / frame_time:.2f} FPS)")
    print(f"[BVH Raw View] Playback FPS: {play_fps:.2f}")
    print(f"[BVH Raw View] Frames used: {len(indices)} / {global_pos.shape[0]} (step={args.step})")
    print(f"[BVH Raw View] Inferred up axis from pose: {bvh_up}")
    print("[BVH Raw View] Axis colors: X=Red, Y=Green, Z=Blue")
    print("[BVH Raw View] This viewer keeps RAW BVH coordinates (no Y-up -> Z-up conversion).")

    try:
        import mujoco as mj
        import mujoco.viewer as mjv
    except Exception as e:
        raise RuntimeError("This script requires mujoco Python package.") from e

    xml = """
<mujoco model="bvh_raw_axes_viewer">
  <option gravity="0 0 0" timestep="0.01"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1" rgba="0.2 0.2 0.2 0.2"/>
  </worldbody>
</mujoco>
"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)

    frame_id = 0
    next_tick = time.perf_counter()
    dt = 1.0 / max(play_fps, 1e-6)

    with mjv.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 130.0
        viewer.cam.elevation = -20.0

        while viewer.is_running():
            if frame_id >= len(indices):
                if args.loop:
                    frame_id = 0
                else:
                    break

            fi = indices[frame_id]
            pos = global_pos[fi] * args.scale
            quat = global_quat[fi]

            data.qpos[:] = 0.0
            data.qvel[:] = 0.0
            mj.mj_forward(model, data)

            viewer.user_scn.ngeom = 0

            root_pos = pos[0]
            viewer.cam.lookat[:] = root_pos

            add_sphere(viewer, mj, np.zeros(3, dtype=np.float64), 0.012, (1.0, 1.0, 1.0, 1.0))
            draw_axes(
                viewer,
                mj,
                origin=np.zeros(3, dtype=np.float64),
                basis=np.eye(3, dtype=np.float64),
                axis_len=args.axis_length,
                axis_width=args.axis_width,
                alpha=1.0,
            )

            if not args.hide_bones:
                for j, parent in enumerate(anim.parents):
                    if parent < 0:
                        continue
                    add_arrow(
                        viewer,
                        mj,
                        pos[parent],
                        pos[j],
                        rgba=(0.82, 0.82, 0.82, 0.95),
                        width=0.0028,
                    )

            if args.draw_joint_points:
                for j in range(pos.shape[0]):
                    add_sphere(viewer, mj, pos[j], args.joint_radius, (1.0, 0.7, 0.1, 0.95))

            if args.draw_joint_axes:
                for j in range(pos.shape[0]):
                    basis = R.from_quat(quat[j], scalar_first=True).as_matrix()
                    draw_axes(
                        viewer,
                        mj,
                        origin=pos[j],
                        basis=basis,
                        axis_len=args.joint_axis_length,
                        axis_width=max(0.0018, args.axis_width * 0.5),
                        alpha=0.92,
                    )

            viewer.sync()
            frame_id += 1

            if not args.no_rate_limit:
                next_tick += dt
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()


if __name__ == "__main__":
    main()
