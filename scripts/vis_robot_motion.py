from general_motion_retargeting import RobotMotionViewer, load_robot_motion
import argparse
import os
from tqdm import tqdm
import numpy as np
import mujoco as mj


def print_qpos_order(model):
    qpos_names = [f"qpos_{i}" for i in range(int(model.nq))]
    for j in range(model.njnt):
        start = int(model.jnt_qposadr[j])
        joint_type = int(model.jnt_type[j])
        joint_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"

        if joint_type in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            qpos_names[start] = joint_name
        elif joint_type == int(mj.mjtJoint.mjJNT_BALL):
            labels = ["quat_w", "quat_x", "quat_y", "quat_z"]
            for k, label in enumerate(labels):
                qpos_names[start + k] = f"{joint_name}_{label}"
        elif joint_type == int(mj.mjtJoint.mjJNT_FREE):
            labels = ["pos_x", "pos_y", "pos_z", "quat_w", "quat_x", "quat_y", "quat_z"]
            for k, label in enumerate(labels):
                qpos_names[start + k] = f"{joint_name}_{label}"

    print("MuJoCo qpos order (column-aligned):")
    for i, name in enumerate(qpos_names):
        print(f"  [{i}:{i}] {name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="unitree_g1")
                        
    parser.add_argument("--robot_motion_path", type=str, required=True)

    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_path", type=str, 
                        default="videos/example.mp4")
    parser.add_argument(
        "--print_qpos_order",
        action="store_true",
        help="Print MuJoCo qpos index order.",
    )
    parser.add_argument(
        "--print_qpos",
        action="store_true",
        help="Print qpos values in MuJoCo order while playing.",
    )
    parser.add_argument(
        "--qpos_print_interval",
        type=int,
        default=1,
        help="Print qpos every N frames when --print_qpos is enabled.",
    )
                        
    args = parser.parse_args()
    
    robot_type = args.robot
    robot_motion_path = args.robot_motion_path
    
    if not os.path.exists(robot_motion_path):
        raise FileNotFoundError(f"Motion file {robot_motion_path} not found")
    
    motion_data, motion_fps, motion_root_pos, motion_root_rot, motion_dof_pos, motion_local_body_pos, motion_link_body_list = load_robot_motion(robot_motion_path)
    
    env = RobotMotionViewer(robot_type=robot_type,
                            motion_fps=motion_fps,
                            camera_follow=False,
                            record_video=args.record_video, video_path=args.video_path)

    if args.print_qpos_order:
        print_qpos_order(env.model)
    
    frame_idx = 0
    while True:
        if args.print_qpos and frame_idx % max(args.qpos_print_interval, 1) == 0:
            qpos = np.concatenate(
                [motion_root_pos[frame_idx], motion_root_rot[frame_idx], motion_dof_pos[frame_idx]]
            )
            print(f"frame {frame_idx} qpos: {np.array2string(qpos, precision=6, separator=', ')}")

        env.step(motion_root_pos[frame_idx], 
                motion_root_rot[frame_idx], 
                motion_dof_pos[frame_idx], 
                rate_limit=True)
        frame_idx += 1
        if frame_idx >= len(motion_root_pos):
            frame_idx = 0
    env.close()
