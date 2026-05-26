from __future__ import annotations

import json
from typing import Optional

try:
    import redis
except ImportError:
    redis = None

from deploy_gensong.types import GensongActionPacket


class GensongRedisPublisher:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        robot_name: str = "gensong_wheel",
    ) -> None:
        if redis is None:
            raise RuntimeError(
                "redis-py is not installed. Install `redis` package or run deploy_gensong with --no_redis."
            )
        self.robot_name = robot_name
        self.redis_client = redis.Redis(host=host, port=port, db=db)
        self.pipeline = self.redis_client.pipeline()

        self.key_qpos = f"traj_qpos_{robot_name}"
        self.key_qvel = f"traj_qvel_{robot_name}"
        self.key_hand_left = f"traj_hand_left_{robot_name}"
        self.key_hand_right = f"traj_hand_right_{robot_name}"
        self.key_meta = f"traj_meta_{robot_name}"

    def ping(self) -> bool:
        return bool(self.redis_client.ping())

    def publish(self, packet: GensongActionPacket) -> None:
        meta = dict(packet.meta)

        self.pipeline.set(self.key_qpos, json.dumps(packet.qpos.tolist()))
        self.pipeline.set(self.key_qvel, json.dumps(packet.qvel.tolist()))
        self.pipeline.set(self.key_hand_left, json.dumps(packet.hand_left.tolist()))
        self.pipeline.set(self.key_hand_right, json.dumps(packet.hand_right.tolist()))
        self.pipeline.set(self.key_meta, json.dumps(meta))
        self.pipeline.execute()

    def close(self) -> None:
        # redis-py does not require explicit close for normal script lifecycle.
        pass


class GensongNoopPublisher:
    """Dry-run publisher used when Redis is unavailable or explicitly disabled."""

    def ping(self) -> bool:
        return True

    def publish(self, packet: GensongActionPacket) -> None:
        _ = packet

    def close(self) -> None:
        pass
