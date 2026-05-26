from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from deploy_gensong.types import HumanFrameSMPLX


XROBOT_TO_SMPLX = {
    "Pelvis": "pelvis",
    "Left_Hip": "left_hip",
    "Right_Hip": "right_hip",
    "Spine1": "spine1",
    "Left_Knee": "left_knee",
    "Right_Knee": "right_knee",
    "Spine2": "spine2",
    "Left_Ankle": "left_ankle",
    "Right_Ankle": "right_ankle",
    "Spine3": "spine3",
    "Left_Foot": "left_foot",
    "Right_Foot": "right_foot",
    "Neck": "neck",
    "Head": "head",
    "Left_Shoulder": "left_shoulder",
    "Right_Shoulder": "right_shoulder",
    "Left_Elbow": "left_elbow",
    "Right_Elbow": "right_elbow",
    "Left_Wrist": "left_wrist",
    "Right_Wrist": "right_wrist",
    "Left_Hand": "left_hand",
    "Right_Hand": "right_hand",
}

XROBOT_TO_UNREAL = {
    "Pelvis": "Hips",
    "Spine": "Spine",
    "Spine1": "Spine",
    "Spine3": "Spine3",
    "Left_Hip": "LeftUpperLeg",
    "Left_Knee": "LeftLowerLeg",
    "Left_Foot": "LeftToe",
    "Left_Elbow": "LeftUpperArm",
    "Left_Wrist": "LeftLowerArm",
    "Left_Hand": "LeftHand",
    "Right_Elbow": "RightUpperArm",
    "Right_Wrist": "RightLowerArm",
    "Right_Hand": "RightHand",
}

# Required by smplx_to_gensong_wheel IK config.
REQUIRED_FOR_GENSONG = [
    "pelvis",
    "spine3",
    "left_hip",
    "left_knee",
    "left_foot",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]

REQUIRED_FOR_GENSONG_UNREAL = [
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


def _to_pose(value) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if value is None or len(value) != 2:
        return None
    pos = np.asarray(value[0], dtype=np.float64)
    quat = np.asarray(value[1], dtype=np.float64)
    if pos.shape != (3,) or quat.shape != (4,):
        return None
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        return None
    qnorm = np.linalg.norm(quat)
    if qnorm < 1e-8:
        return None
    quat = quat / qnorm
    return pos, quat


def _estimate_missing(frame: HumanFrameSMPLX) -> None:
    pelvis = frame.get("pelvis")
    if pelvis is None:
        return
    pelvis_pos, pelvis_quat = pelvis

    spine3 = frame.get("spine3")
    if spine3 is None:
        spine3 = (pelvis_pos + np.array([0.0, 0.0, 0.35]), pelvis_quat)
        frame["spine3"] = spine3
    spine3_pos, spine3_quat = spine3

    defaults = {
        "left_hip": (pelvis_pos + np.array([0.0, 0.09, -0.08]), pelvis_quat),
        "right_hip": (pelvis_pos + np.array([0.0, -0.09, -0.08]), pelvis_quat),
        "left_knee": (pelvis_pos + np.array([0.0, 0.09, -0.45]), pelvis_quat),
        "right_knee": (pelvis_pos + np.array([0.0, -0.09, -0.45]), pelvis_quat),
        "left_foot": (pelvis_pos + np.array([0.06, 0.09, -0.90]), pelvis_quat),
        "right_foot": (pelvis_pos + np.array([0.06, -0.09, -0.90]), pelvis_quat),
        "left_shoulder": (spine3_pos + np.array([0.0, 0.18, 0.12]), spine3_quat),
        "right_shoulder": (spine3_pos + np.array([0.0, -0.18, 0.12]), spine3_quat),
        "left_elbow": (spine3_pos + np.array([0.0, 0.36, 0.08]), spine3_quat),
        "right_elbow": (spine3_pos + np.array([0.0, -0.36, 0.08]), spine3_quat),
        "left_wrist": (spine3_pos + np.array([0.0, 0.56, 0.05]), spine3_quat),
        "right_wrist": (spine3_pos + np.array([0.0, -0.56, 0.05]), spine3_quat),
    }

    for name, pose in defaults.items():
        if name not in frame:
            frame[name] = pose


def _estimate_missing_unreal(frame: HumanFrameSMPLX) -> None:
    hips = frame.get("Hips")
    if hips is None:
        return
    hips_pos, hips_quat = hips

    spine3 = frame.get("Spine3")
    if spine3 is None:
        spine3 = (hips_pos + np.array([0.0, 0.0, 0.35]), hips_quat)
        frame["Spine3"] = spine3
    spine3_pos, spine3_quat = spine3

    defaults = {
        "Spine": (hips_pos + np.array([0.0, 0.0, 0.12]), hips_quat),
        "LeftUpperLeg": (hips_pos + np.array([0.0, 0.09, -0.08]), hips_quat),
        "LeftLowerLeg": (hips_pos + np.array([0.0, 0.09, -0.45]), hips_quat),
        "LeftToe": (hips_pos + np.array([0.08, 0.09, -0.90]), hips_quat),
        "LeftUpperArm": (spine3_pos + np.array([0.0, 0.36, 0.08]), spine3_quat),
        "RightUpperArm": (spine3_pos + np.array([0.0, -0.36, 0.08]), spine3_quat),
        "LeftLowerArm": (spine3_pos + np.array([0.0, 0.56, 0.05]), spine3_quat),
        "RightLowerArm": (spine3_pos + np.array([0.0, -0.56, 0.05]), spine3_quat),
        "LeftHand": (spine3_pos + np.array([0.0, 0.62, 0.05]), spine3_quat),
        "RightHand": (spine3_pos + np.array([0.0, -0.62, 0.05]), spine3_quat),
    }

    for name, pose in defaults.items():
        if name not in frame:
            frame[name] = pose


def build_smplx_human_frame(
    xrobot_body_frame: Optional[Dict[str, list]],
    last_human_frame: Optional[HumanFrameSMPLX] = None,
) -> Tuple[HumanFrameSMPLX, List[str]]:
    """Convert XRobot body frame to SMPLX-style human frame used by GMR."""
    frame: HumanFrameSMPLX = {}

    if xrobot_body_frame is not None:
        for xrobot_name, smplx_name in XROBOT_TO_SMPLX.items():
            pose = _to_pose(xrobot_body_frame.get(xrobot_name))
            if pose is not None:
                frame[smplx_name] = pose

    if last_human_frame is not None:
        for required_key in REQUIRED_FOR_GENSONG:
            if required_key not in frame and required_key in last_human_frame:
                frame[required_key] = (
                    np.asarray(last_human_frame[required_key][0], dtype=np.float64),
                    np.asarray(last_human_frame[required_key][1], dtype=np.float64),
                )

    _estimate_missing(frame)

    missing = [key for key in REQUIRED_FOR_GENSONG if key not in frame]
    return frame, missing


def build_unreal_human_frame(
    xrobot_body_frame: Optional[Dict[str, list]],
    last_human_frame: Optional[HumanFrameSMPLX] = None,
) -> Tuple[HumanFrameSMPLX, List[str]]:
    """Convert SDK body frame to the Unreal/BVH names expected by GMR IK configs."""
    frame: HumanFrameSMPLX = {}

    if xrobot_body_frame is not None:
        for xrobot_name, unreal_name in XROBOT_TO_UNREAL.items():
            pose = _to_pose(xrobot_body_frame.get(xrobot_name))
            if pose is not None:
                if unreal_name in frame:
                    continue
                frame[unreal_name] = pose

    if last_human_frame is not None:
        for required_key in REQUIRED_FOR_GENSONG_UNREAL:
            if required_key not in frame and required_key in last_human_frame:
                frame[required_key] = (
                    np.asarray(last_human_frame[required_key][0], dtype=np.float64),
                    np.asarray(last_human_frame[required_key][1], dtype=np.float64),
                )

    _estimate_missing_unreal(frame)

    missing = [key for key in REQUIRED_FOR_GENSONG_UNREAL if key not in frame]
    return frame, missing
