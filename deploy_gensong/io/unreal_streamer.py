from __future__ import annotations

import time
from ctypes import CDLL, Structure, c_bool, c_float, c_int, c_uint, c_ushort, create_string_buffer, pointer
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LENGTH_BODY = 23
LENGTH_HAND = 20


class MocapData(Structure):
    _fields_ = [
        ("isUpdate", c_bool),
        ("frameIndex", c_uint),
        ("frequency", c_int),
        ("nsResult", c_int),
        ("sensorState_body", c_int * LENGTH_BODY),
        ("position_body", c_float * 3 * LENGTH_BODY),
        ("quaternion_body", c_float * 4 * LENGTH_BODY),
        ("gyr_body", c_float * 3 * LENGTH_BODY),
        ("acc_body", c_float * 3 * LENGTH_BODY),
        ("velocity_body", c_float * 3 * LENGTH_BODY),
        ("sensorState_rHand", c_int * LENGTH_HAND),
        ("position_rHand", c_float * 3 * LENGTH_HAND),
        ("quaternion_rHand", c_float * 4 * LENGTH_HAND),
        ("gyr_rHand", c_float * 3 * LENGTH_HAND),
        ("acc_rHand", c_float * 3 * LENGTH_HAND),
        ("velocity_rHand", c_float * 3 * LENGTH_HAND),
        ("sensorState_lHand", c_int * LENGTH_HAND),
        ("position_lHand", c_float * 3 * LENGTH_HAND),
        ("quaternion_lHand", c_float * 4 * LENGTH_HAND),
        ("gyr_lHand", c_float * 3 * LENGTH_HAND),
        ("acc_lHand", c_float * 3 * LENGTH_HAND),
        ("velocity_lHand", c_float * 3 * LENGTH_HAND),
        ("isUseFaceBlendShapesARKit", c_bool),
        ("isUseFaceBlendShapesAudio", c_bool),
        ("faceBlendShapesARKit", c_float * 52),
        ("faceBlendShapesAudio", c_float * 26),
        ("localQuat_RightEyeball", c_float * 4),
        ("localQuat_LeftEyeball", c_float * 4),
        ("gestureResultL", c_int),
        ("gestureResultR", c_int),
    ]


_BODY_INDEX = {
    "Hips": 0,
    "RightUpperLeg": 1,
    "RightLowerLeg": 2,
    "RightFoot": 3,
    "RightToe": 4,
    "LeftUpperLeg": 5,
    "LeftLowerLeg": 6,
    "LeftFoot": 7,
    "LeftToe": 8,
    "Spine": 9,
    "Spine1": 10,
    "Spine2": 11,
    "Spine3": 12,
    "Neck": 13,
    "Head": 14,
    "RightShoulder": 15,
    "RightUpperArm": 16,
    "RightLowerArm": 17,
    "RightHand": 18,
    "LeftShoulder": 19,
    "LeftUpperArm": 20,
    "LeftLowerArm": 21,
    "LeftHand": 22,
}

_HAND_INDEX = {
    "Hand": 0,
    "ThumbFinger2": 3,
    "IndexFinger3": 7,
    "MiddleFinger3": 11,
    "RingFinger3": 15,
    "PinkyFinger3": 19,
}

_LEFT_FINGER_QUAT = [0.5, 0.5, 0.5, 0.5]
_RIGHT_FINGER_QUAT = [0.7071, 0.0, 0.7071, 0.0]

# Fixed SDK connection params requested by user.
_SDK_INDEX = 0
_SDK_DST_IP = "10.85.5.221"
_SDK_DST_PORT = 7000
_SDK_LOCAL_PORT = 0
_SDK_WORLD_SPACE = 0  # WS_Geo

_INITIAL_POSITION_BODY = [
    [0.0, 0.0, 1.022],
    [0.074, 0.0, 1.002],
    [0.097, 0.0, 0.593],
    [0.104, 0.0, 0.111],
    [0.114, 0.159, 0.005],
    [-0.074, 0.0, 1.002],
    [-0.097, 0.001, 0.593],
    [-0.104, 0.0, 0.111],
    [-0.114, 0.158, 0.004],
    [0.0, 0.033, 1.123],
    [0.0, 0.03, 1.246],
    [0.0, 0.014, 1.362],
    [0.0, -0.048, 1.475],
    [0.0, -0.048, 1.549],
    [0.0, -0.016, 1.682],
    [0.071, -0.061, 1.526],
    [0.178, -0.061, 1.526],
    [0.421, -0.061, 1.526],
    [0.682, -0.061, 1.526],
    [-0.071, -0.061, 1.526],
    [-0.178, -0.061, 1.526],
    [-0.421, -0.061, 1.526],
    [-0.682, -0.061, 1.526],
]

_INITIAL_POSITION_HAND_RIGHT = [
    [0.682, -0.061, 1.526],
    [0.71, -0.024, 1.526],
    [0.728, -0.008, 1.526],
    [0.755, 0.013, 1.526],
    [0.707, -0.05, 1.526],
    [0.761, -0.024, 1.525],
    [0.812, -0.023, 1.525],
    [0.837, -0.022, 1.525],
    [0.709, -0.058, 1.526],
    [0.764, -0.046, 1.528],
    [0.816, -0.046, 1.528],
    [0.845, -0.046, 1.528],
    [0.709, -0.064, 1.526],
    [0.761, -0.069, 1.527],
    [0.812, -0.069, 1.527],
    [0.835, -0.069, 1.527],
    [0.708, -0.072, 1.526],
    [0.755, -0.089, 1.522],
    [0.791, -0.089, 1.522],
    [0.81, -0.089, 1.522],
]

_INITIAL_POSITION_HAND_LEFT = [
    [-0.682, -0.061, 1.526],
    [-0.71, -0.024, 1.526],
    [-0.728, -0.008, 1.526],
    [-0.755, 0.013, 1.526],
    [-0.707, -0.05, 1.526],
    [-0.761, -0.024, 1.525],
    [-0.812, -0.023, 1.525],
    [-0.837, -0.022, 1.525],
    [-0.709, -0.058, 1.526],
    [-0.764, -0.046, 1.528],
    [-0.816, -0.046, 1.528],
    [-0.845, -0.046, 1.528],
    [-0.709, -0.064, 1.526],
    [-0.761, -0.069, 1.527],
    [-0.812, -0.069, 1.527],
    [-0.835, -0.069, 1.527],
    [-0.708, -0.072, 1.526],
    [-0.755, -0.089, 1.522],
    [-0.791, -0.089, 1.522],
    [-0.81, -0.089, 1.522],
]


def _sdk_path_candidates() -> List[Path]:
    root = Path(__file__).resolve().parents[2]
    return [
        root / "DataRead_Python_Linux_SDK" / "DataRead_Python_Demo" / "libVDMocapSDK_DataRead.so",
        root / "DataRead_Python_Linux_SDK" / "SDK" / "Linux SDK" / "ubuntu_22_04_x64" / "libVDMocapSDK_DataRead.so",
    ]


def _load_dataread_lib() -> CDLL:
    errs: List[str] = []
    existing = [p for p in _sdk_path_candidates() if p.exists()]
    if not existing:
        searched = "\n".join(f"- {p}" for p in _sdk_path_candidates())
        raise RuntimeError(
            "DataRead SDK shared library was not found. Checked paths:\n"
            f"{searched}"
        )

    for so_path in existing:
        try:
            return CDLL(str(so_path))
        except OSError as e:
            errs.append(f"- {so_path}: {e}")

    raise RuntimeError(
        "Failed to load DataRead SDK shared library from available paths:\n"
        + "\n".join(errs)
    )


def _float3x(values: List[List[float]], rows: int):
    arr_t = (c_float * 3) * rows
    out = arr_t()
    for i in range(rows):
        for j in range(3):
            out[i][j] = c_float(float(values[i][j]))
    return out


def _pose_from_ctypes(pos_xyz, quat_wxyz) -> List[List[float]]:
    pos = [float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])]
    quat = [float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])]
    return [pos, quat]


def _pose_with_fixed_quat(pos_xyz, fixed_quat: List[float]) -> List[List[float]]:
    pos = [float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])]
    return [pos, list(fixed_quat)]


class unrealRobotStreamer:
    """DataRead SDK streamer adapter with XRobot-style output for deploy_gensong."""

    def __init__(self) -> None:
        self._lib = _load_dataread_lib()
        self._index = c_int(_SDK_INDEX)
        self._dst_ip = create_string_buffer(_SDK_DST_IP.encode("gbk"), 30)
        self._dst_port = c_ushort(_SDK_DST_PORT)
        self._local_port = c_ushort(_SDK_LOCAL_PORT)
        self._is_open = False

        self._configure_signatures()
        self._open_and_connect()

    def _configure_signatures(self) -> None:
        self._lib.UdpOpen.restype = c_bool
        self._lib.UdpClose.restype = None
        self._lib.UdpIsOpen.restype = c_bool
        self._lib.UdpRemove.restype = c_bool
        self._lib.UdpSetPositionInInitialTpose.restype = c_bool
        self._lib.UdpSendRequestConnect.restype = c_bool
        self._lib.UdpRecvMocapData.restype = c_bool

    def _open_and_connect(self) -> None:
        if not bool(self._lib.UdpIsOpen(self._index)):
            opened = bool(self._lib.UdpOpen(self._index, self._local_port))
            if not opened:
                raise RuntimeError("DataRead SDK UdpOpen failed.")
            self._is_open = True
            time.sleep(0.1)

        c_body = _float3x(_INITIAL_POSITION_BODY, LENGTH_BODY)
        c_rhand = _float3x(_INITIAL_POSITION_HAND_RIGHT, LENGTH_HAND)
        c_lhand = _float3x(_INITIAL_POSITION_HAND_LEFT, LENGTH_HAND)

        pose_ok = bool(
            self._lib.UdpSetPositionInInitialTpose(
                self._index,
                self._dst_ip,
                self._dst_port,
                c_int(_SDK_WORLD_SPACE),
                c_body,
                c_rhand,
                c_lhand,
            )
        )
        if not pose_ok:
            raise RuntimeError("DataRead SDK UdpSetPositionInInitialTpose failed.")

        conn_ok = bool(self._lib.UdpSendRequestConnect(self._index, self._dst_ip, self._dst_port))
        if not conn_ok:
            raise RuntimeError("DataRead SDK UdpSendRequestConnect failed.")

    def close(self) -> None:
        if not hasattr(self, "_lib"):
            return
        try:
            self._lib.UdpRemove(self._index, self._dst_ip, self._dst_port)
        except Exception:
            pass
        is_open = False
        try:
            is_open = bool(self._lib.UdpIsOpen(self._index))
        except Exception:
            is_open = self._is_open
        if is_open:
            try:
                self._lib.UdpClose(self._index)
            except Exception:
                pass
            self._is_open = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def get_controller_data(self) -> Dict[str, object]:
        return {
            "LeftController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "RightController": {
                "index_trig": 0.0,
                "grip": 0.0,
                "key_one": False,
                "key_two": False,
                "axis": [0.0, 0.0],
                "axis_click": False,
            },
            "timestamp": int(time.time_ns()),
        }

    @staticmethod
    def _build_body_frame(mocap_data: MocapData) -> Dict[str, List[List[float]]]:
        idx = _BODY_INDEX
        body = {
            "Pelvis": _pose_from_ctypes(mocap_data.position_body[idx["Hips"]], mocap_data.quaternion_body[idx["Hips"]]),
            "Left_Hip": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftUpperLeg"]], mocap_data.quaternion_body[idx["LeftUpperLeg"]]
            ),
            "Right_Hip": _pose_from_ctypes(
                mocap_data.position_body[idx["RightUpperLeg"]], mocap_data.quaternion_body[idx["RightUpperLeg"]]
            ),
            "Spine1": _pose_from_ctypes(
                mocap_data.position_body[idx["Spine1"]], mocap_data.quaternion_body[idx["Spine1"]]
            ),
            "Spine": _pose_from_ctypes(
                mocap_data.position_body[idx["Spine"]], mocap_data.quaternion_body[idx["Spine"]]
            ),
            "Left_Knee": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftLowerLeg"]], mocap_data.quaternion_body[idx["LeftLowerLeg"]]
            ),
            "Right_Knee": _pose_from_ctypes(
                mocap_data.position_body[idx["RightLowerLeg"]], mocap_data.quaternion_body[idx["RightLowerLeg"]]
            ),
            "Spine2": _pose_from_ctypes(
                mocap_data.position_body[idx["Spine2"]], mocap_data.quaternion_body[idx["Spine2"]]
            ),
            "Left_Ankle": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftFoot"]], mocap_data.quaternion_body[idx["LeftFoot"]]
            ),
            "Right_Ankle": _pose_from_ctypes(
                mocap_data.position_body[idx["RightFoot"]], mocap_data.quaternion_body[idx["RightFoot"]]
            ),
            "Spine3": _pose_from_ctypes(
                mocap_data.position_body[idx["Spine3"]], mocap_data.quaternion_body[idx["Spine3"]]
            ),
            "Left_Foot": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftToe"]], mocap_data.quaternion_body[idx["LeftToe"]]
            ),
            "Right_Foot": _pose_from_ctypes(
                mocap_data.position_body[idx["RightToe"]], mocap_data.quaternion_body[idx["RightToe"]]
            ),
            "Neck": _pose_from_ctypes(mocap_data.position_body[idx["Neck"]], mocap_data.quaternion_body[idx["Neck"]]),
            "Left_Collar": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftShoulder"]], mocap_data.quaternion_body[idx["LeftShoulder"]]
            ),
            "Right_Collar": _pose_from_ctypes(
                mocap_data.position_body[idx["RightShoulder"]], mocap_data.quaternion_body[idx["RightShoulder"]]
            ),
            "Head": _pose_from_ctypes(mocap_data.position_body[idx["Head"]], mocap_data.quaternion_body[idx["Head"]]),
            "Left_Shoulder": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftShoulder"]], mocap_data.quaternion_body[idx["LeftShoulder"]]
            ),
            "Right_Shoulder": _pose_from_ctypes(
                mocap_data.position_body[idx["RightShoulder"]], mocap_data.quaternion_body[idx["RightShoulder"]]
            ),
            "Left_Elbow": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftUpperArm"]], mocap_data.quaternion_body[idx["LeftUpperArm"]]
            ),
            "Right_Elbow": _pose_from_ctypes(
                mocap_data.position_body[idx["RightUpperArm"]], mocap_data.quaternion_body[idx["RightUpperArm"]]
            ),
            "Left_Wrist": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftLowerArm"]], mocap_data.quaternion_body[idx["LeftLowerArm"]]
            ),
            "Right_Wrist": _pose_from_ctypes(
                mocap_data.position_body[idx["RightLowerArm"]], mocap_data.quaternion_body[idx["RightLowerArm"]]
            ),
            "Left_Hand": _pose_from_ctypes(
                mocap_data.position_body[idx["LeftHand"]], mocap_data.quaternion_body[idx["LeftHand"]]
            ),
            "Right_Hand": _pose_from_ctypes(
                mocap_data.position_body[idx["RightHand"]], mocap_data.quaternion_body[idx["RightHand"]]
            ),
        }
        return body

    @staticmethod
    def _build_hand_frame(prefix: str, positions, quaternions) -> Dict[str, List[List[float]]]:
        i = _HAND_INDEX
        finger_quat = _LEFT_FINGER_QUAT if prefix.startswith("Left") else _RIGHT_FINGER_QUAT
        hand = {
            f"{prefix}Wrist": _pose_from_ctypes(positions[i["Hand"]], quaternions[i["Hand"]]),
            f"{prefix}Palm": _pose_from_ctypes(positions[i["Hand"]], quaternions[i["Hand"]]),
            f"{prefix}ThumbTip": _pose_with_fixed_quat(positions[i["ThumbFinger2"]], finger_quat),
            f"{prefix}IndexTip": _pose_with_fixed_quat(positions[i["IndexFinger3"]], finger_quat),
            f"{prefix}MiddleTip": _pose_with_fixed_quat(positions[i["MiddleFinger3"]], finger_quat),
            f"{prefix}RingTip": _pose_with_fixed_quat(positions[i["RingFinger3"]], finger_quat),
            f"{prefix}LittleTip": _pose_with_fixed_quat(positions[i["PinkyFinger3"]], finger_quat),
        }
        return hand

    def get_current_frame(
        self,
    ) -> Tuple[
        Optional[Dict[str, List[List[float]]]],
        Tuple[bool, Dict[str, List[List[float]]]],
        Tuple[bool, Dict[str, List[List[float]]]],
        Dict[str, object],
        Optional[object],
    ]:
        mocap_data = MocapData()
        recv_ok = bool(self._lib.UdpRecvMocapData(self._index, self._dst_ip, self._dst_port, pointer(mocap_data)))

        controller_data = self.get_controller_data()
        if (not recv_ok) or (not bool(mocap_data.isUpdate)):
            return None, (False, {}), (False, {}), controller_data, None

        body_data = self._build_body_frame(mocap_data)
        left_hand_data = self._build_hand_frame("LeftHand", mocap_data.position_lHand, mocap_data.quaternion_lHand)
        right_hand_data = self._build_hand_frame("RightHand", mocap_data.position_rHand, mocap_data.quaternion_rHand)

        return body_data, (True, left_hand_data), (True, right_hand_data), controller_data, None
