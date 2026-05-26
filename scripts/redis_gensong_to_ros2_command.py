#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import redis
except ImportError as exc:
    raise RuntimeError("The ROS2 bridge needs redis-py. Install it with `python3 -m pip install redis`.") from exc

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Float64MultiArray, MultiArrayDimension, MultiArrayLayout
except ImportError as exc:
    raise RuntimeError(
        "ROS2 Python packages are not available. Source your ROS2 setup.bash before running this script."
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = REPO_ROOT / "assets" / "gensong_wheel_new" / "urdf" / "gensong_wheel_outfit_cover.xml"

COMMAND_ORDER: List[Tuple[str, str]] = [
    ("arm1_left_joint", "qpos"),
    ("arm2_left_joint", "qpos"),
    ("arm3_left_joint", "qpos"),
    ("arm4_left_joint", "qpos"),
    ("wrist1_left_joint", "qpos"),
    ("wrist2_left_joint", "qpos"),
    ("wrist3_left_joint", "qpos"),
    ("thumb_cmc_yaw", "qpos"),
    ("thumb_cmc_pitch", "qpos"),
    ("index_mcp_pitch", "qpos"),
    ("middle_mcp_pitch", "qpos"),
    ("ring_mcp_pitch", "qpos"),
    ("pinky_mcp_pitch", "qpos"),
    ("arm1_right_joint", "qpos"),
    ("arm2_right_joint", "qpos"),
    ("arm3_right_joint", "qpos"),
    ("arm4_right_joint", "qpos"),
    ("wrist1_right_joint", "qpos"),
    ("wrist2_right_joint", "qpos"),
    ("wrist3_right_joint", "qpos"),
    ("thumb_cmc_yaw_right", "qpos"),
    ("thumb_cmc_pitch_right", "qpos"),
    ("index_mcp_pitch_right", "qpos"),
    ("middle_mcp_pitch_right", "qpos"),
    ("ring_mcp_pitch_right", "qpos"),
    ("pinky_mcp_pitch_right", "qpos"),
    ("chest_joint", "qpos"),
    ("waist_up_joint", "qpos"),
    ("waist_low_joint", "qpos"),
    ("leg_up_joint", "qpos"),
    ("leg_low_joint", "qpos"),
    ("wheel_drive_left_joint", "qvel"),
    ("wheel_drive_right_joint", "qvel"),
]


def command_labels() -> List[str]:
    return [
        f"{joint}/target_{'dq' if source == 'qvel' else 'q'}"
        for joint, source in COMMAND_ORDER
    ]


def parse_joint_indices(xml_file: Path) -> Dict[str, int]:
    tree = ET.parse(xml_file)
    qpos_index = 0
    indices: Dict[str, int] = {}

    for joint in tree.getroot().iter("joint"):
        name = joint.attrib.get("name")
        if not name:
            continue
        indices[name] = qpos_index

        joint_type = joint.attrib.get("type", "hinge")
        if joint_type == "free":
            qpos_index += 7
        elif joint_type == "ball":
            qpos_index += 4
        else:
            qpos_index += 1

    missing = [joint for joint, _ in COMMAND_ORDER if joint not in indices]
    if missing:
        raise RuntimeError(f"Missing command joints in {xml_file}: {missing}")
    return indices


def decode_array(raw: Optional[bytes], key: str) -> Optional[List[float]]:
    if raw is None:
        return None
    try:
        value = json.loads(raw.decode("utf-8"))
        if isinstance(value, dict):
            value = value.get("qpos", value.get("qvel", value.get("data", value.get("value"))))
        arr = [float(v) for v in value]
    except Exception as exc:
        print(f"[RedisROS2] Failed to decode {key}: {exc}")
        return None

    if len(arr) == 0 or not all(math.isfinite(v) for v in arr):
        print(f"[RedisROS2] Ignoring invalid {key}: size={len(arr)}")
        return None
    return arr


def make_layout(labels: Sequence[str]) -> MultiArrayLayout:
    layout = MultiArrayLayout()
    layout.dim = [
        MultiArrayDimension(label=label, size=0, stride=0)
        for label in labels
    ]
    layout.data_offset = 0
    return layout


class RedisToCommandNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("redis_gensong_to_ros2_command")
        self.args = args
        self.labels = command_labels()
        self.layout = make_layout(self.labels)
        self.joint_indices = parse_joint_indices(Path(args.xml_file))
        self.last_command = [0.0] * len(COMMAND_ORDER)
        self.last_marker = None
        self.last_status_time = 0.0

        self.redis_client = redis.Redis(
            host=args.redis_ip,
            port=args.redis_port,
            db=args.redis_db,
            socket_connect_timeout=1.0,
        )
        self.redis_client.ping()

        qos = QoSProfile(depth=1)
        desc_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.command_pub = self.create_publisher(Float64MultiArray, args.command_topic, qos)
        self.desc_pub = self.create_publisher(Float64MultiArray, args.description_topic, desc_qos)

        self.publish_description()
        self.timer = self.create_timer(1.0 / max(args.rate, 1e-6), self.tick)
        self.get_logger().info(
            f"Redis {args.redis_ip}:{args.redis_port}/{args.redis_db} "
            f"({args.qpos_key}, {args.qvel_key}) -> {args.command_topic}"
        )

    def publish_description(self) -> None:
        msg = Float64MultiArray()
        msg.layout = self.layout
        msg.data = []
        self.desc_pub.publish(msg)

    def build_command(self, qpos: Sequence[float], qvel: Optional[Sequence[float]]) -> List[float]:
        out = list(self.last_command)
        for i, (joint_name, source) in enumerate(COMMAND_ORDER):
            idx = self.joint_indices[joint_name]
            if source == "qpos":
                if idx < len(qpos):
                    out[i] = float(qpos[idx])
            elif qvel is not None and idx < len(qvel):
                out[i] = float(qvel[idx])
            else:
                out[i] = 0.0
        return out

    def tick(self) -> None:
        raw_qpos, raw_qvel, raw_meta = self.redis_client.mget(
            self.args.qpos_key,
            self.args.qvel_key,
            self.args.meta_key,
        )
        qpos = decode_array(raw_qpos, self.args.qpos_key)
        if qpos is None:
            return
        qvel = decode_array(raw_qvel, self.args.qvel_key)

        command = self.build_command(qpos, qvel)
        self.last_command = command

        msg = Float64MultiArray()
        msg.layout = self.layout
        msg.data = list(command)
        self.command_pub.publish(msg)

        if self.args.publish_description_every > 0:
            now = time.time()
            if now - self.last_status_time >= self.args.publish_description_every:
                self.publish_description()
                self.last_status_time = now

        if self.args.print_status:
            marker = raw_meta or raw_qpos
            if marker != self.last_marker:
                self.last_marker = marker
                preview = ", ".join(f"{v:.4f}" for v in command[:6])
                print(
                    f"[RedisROS2] publish {self.args.command_topic}: "
                    f"[{preview}, ...]",
                    end="\r",
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bridge gensong_wheel Redis qpos/qvel to ROS2 /command.")
    parser.add_argument("--redis_ip", type=str, default=os.environ.get("REDIS_IP", "localhost"))
    parser.add_argument("--redis_port", type=int, default=int(os.environ.get("REDIS_PORT", "6379")))
    parser.add_argument("--redis_db", type=int, default=int(os.environ.get("REDIS_DB", "0")))
    parser.add_argument("--qpos_key", type=str, default="traj_qpos_gensong_wheel")
    parser.add_argument("--qvel_key", type=str, default="traj_qvel_gensong_wheel")
    parser.add_argument("--meta_key", type=str, default="traj_meta_gensong_wheel")
    parser.add_argument("--command_topic", type=str, default="/command")
    parser.add_argument("--description_topic", type=str, default="/command_description")
    parser.add_argument("--xml_file", type=str, default=str(DEFAULT_XML))
    parser.add_argument("--rate", type=float, default=100.0)
    parser.add_argument("--publish_description_every", type=float, default=1.0)
    parser.add_argument("--print_status", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = RedisToCommandNode(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
