from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
try:
    import torch
except ImportError:
    torch = None

from deploy_gensong.types import GensongActionPacket

try:
    from general_motion_retargeting.kinematics_model import KinematicsModel
except ImportError:
    KinematicsModel = None


class GensongSessionRecorder:
    def __init__(
        self,
        xml_file: str,
        output_dir: str,
        enabled: bool = True,
        session_name: Optional[str] = None,
    ) -> None:
        self.xml_file = str(xml_file)
        self.output_dir = Path(output_dir)
        self.enabled = enabled
        self.session_name = session_name or time.strftime("gensong_session_%Y%m%d_%H%M%S")

        self._qpos: List[np.ndarray] = []
        self._qvel: List[np.ndarray] = []
        self._hand_left: List[np.ndarray] = []
        self._hand_right: List[np.ndarray] = []
        self._timestamps_ms: List[int] = []

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def add_frame(self, packet: GensongActionPacket) -> None:
        if not self.enabled:
            return
        self._qpos.append(np.asarray(packet.qpos, dtype=np.float64).copy())
        self._qvel.append(np.asarray(packet.qvel, dtype=np.float64).copy())
        self._hand_left.append(np.asarray(packet.hand_left, dtype=np.float64).copy())
        self._hand_right.append(np.asarray(packet.hand_right, dtype=np.float64).copy())
        self._timestamps_ms.append(int(packet.meta.get("t_action_ms", int(time.time() * 1000))))

    @staticmethod
    def _estimate_fps(timestamps_ms: np.ndarray, fallback_fps: float) -> float:
        if timestamps_ms.shape[0] < 2:
            return fallback_fps
        dt = np.diff(timestamps_ms.astype(np.float64)) / 1000.0
        dt = dt[np.isfinite(dt)]
        dt = dt[dt > 1e-4]
        if dt.size == 0:
            return fallback_fps
        fps = 1.0 / np.median(dt)
        return float(np.clip(fps, 1.0, 240.0))

    @staticmethod
    def _infer_root_and_dof(qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t, d = qpos.shape
        if d >= 7:
            maybe_quat = qpos[:, 3:7]
            norms = np.linalg.norm(maybe_quat, axis=1)
            if np.mean(np.abs(norms - 1.0)) < 0.2:
                root_pos = qpos[:, :3]
                root_rot_xyzw = maybe_quat[:, [1, 2, 3, 0]]
                dof_pos = qpos[:, 7:]
                return root_pos, root_rot_xyzw, dof_pos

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

    @staticmethod
    def _align_for_fk(primary: np.ndarray, secondary: np.ndarray, expected_dim: int) -> np.ndarray:
        candidates = [primary, secondary]
        chosen = min(candidates, key=lambda x: abs(x.shape[1] - expected_dim))

        if chosen.shape[1] == expected_dim:
            return chosen
        if chosen.shape[1] < expected_dim:
            pad = expected_dim - chosen.shape[1]
            zeros = np.zeros((chosen.shape[0], pad), dtype=chosen.dtype)
            return np.concatenate([zeros, chosen], axis=1)
        return chosen[:, -expected_dim:]

    def _compute_local_body_pos(
        self,
        qpos: np.ndarray,
        dof_pos: np.ndarray,
    ) -> Tuple[np.ndarray, List[str]]:
        if KinematicsModel is None or torch is None:
            return np.zeros((qpos.shape[0], 0, 3), dtype=np.float32), []

        try:
            kinematics = KinematicsModel(self.xml_file, device="cpu")
            dof_for_fk = self._align_for_fk(dof_pos, qpos, kinematics.num_dof)

            t = qpos.shape[0]
            fk_root_pos = torch.zeros((t, 3), dtype=torch.float32)
            fk_root_rot = torch.zeros((t, 4), dtype=torch.float32)
            fk_root_rot[:, -1] = 1.0

            local_body_pos, _ = kinematics.forward_kinematics(
                fk_root_pos,
                fk_root_rot,
                torch.from_numpy(dof_for_fk).to(dtype=torch.float32),
            )
            return local_body_pos.detach().cpu().numpy(), list(kinematics.body_names)
        except Exception:
            return np.zeros((qpos.shape[0], 0, 3), dtype=np.float32), []

    def finalize(self, fallback_fps: float = 100.0) -> Optional[Path]:
        if not self.enabled or len(self._qpos) == 0:
            return None

        qpos = np.stack(self._qpos, axis=0)
        timestamps_ms = np.asarray(self._timestamps_ms, dtype=np.int64)

        fps = self._estimate_fps(timestamps_ms, fallback_fps)
        root_pos, root_rot, dof_pos = self._infer_root_and_dof(qpos)
        local_body_pos, link_body_list = self._compute_local_body_pos(qpos, dof_pos)

        motion_data = {
            "fps": fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": local_body_pos,
            "link_body_list": link_body_list,
        }

        save_path = self.output_dir / f"{self.session_name}.pkl"
        with open(save_path, "wb") as f:
            pickle.dump(motion_data, f)
        return save_path
