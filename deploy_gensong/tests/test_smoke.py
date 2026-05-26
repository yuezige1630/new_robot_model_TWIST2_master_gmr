from __future__ import annotations

import numpy as np

from deploy_gensong.adapters.xrobot_to_smplx_frame import build_smplx_human_frame
from deploy_gensong.retarget.hand_mapper import DexHandMapper
from deploy_gensong.types import GensongActionPacket


def _make_pose(x, y, z):
    return [[x, y, z], [1.0, 0.0, 0.0, 0.0]]


def test_adapter_basic():
    xrobot = {
        "Pelvis": _make_pose(0.0, 0.0, 1.0),
        "Spine3": _make_pose(0.0, 0.0, 1.3),
        "Left_Hip": _make_pose(0.0, 0.1, 0.9),
        "Left_Knee": _make_pose(0.0, 0.1, 0.6),
        "Left_Foot": _make_pose(0.05, 0.1, 0.1),
        "Left_Shoulder": _make_pose(0.0, 0.2, 1.4),
        "Right_Shoulder": _make_pose(0.0, -0.2, 1.4),
        "Left_Elbow": _make_pose(0.0, 0.35, 1.3),
        "Right_Elbow": _make_pose(0.0, -0.35, 1.3),
        "Left_Wrist": _make_pose(0.0, 0.5, 1.2),
        "Right_Wrist": _make_pose(0.0, -0.5, 1.2),
    }
    frame, missing = build_smplx_human_frame(xrobot)
    assert "pelvis" in frame
    assert "spine3" in frame
    assert len(missing) == 0


def test_hand_mapper_shape():
    mapper = DexHandMapper()
    left = (
        True,
        {
            "LeftHandWrist": _make_pose(0.0, 0.0, 0.0),
            "LeftHandThumbTip": _make_pose(0.1, 0.0, 0.0),
            "LeftHandIndexTip": _make_pose(0.12, 0.02, 0.0),
            "LeftHandMiddleTip": _make_pose(0.13, 0.00, 0.0),
            "LeftHandRingTip": _make_pose(0.12, -0.02, 0.0),
            "LeftHandLittleTip": _make_pose(0.10, -0.04, 0.0),
        },
    )
    right = (
        True,
        {
            "RightHandWrist": _make_pose(0.0, 0.0, 0.0),
            "RightHandThumbTip": _make_pose(0.1, 0.0, 0.0),
            "RightHandIndexTip": _make_pose(0.12, 0.02, 0.0),
            "RightHandMiddleTip": _make_pose(0.13, 0.00, 0.0),
            "RightHandRingTip": _make_pose(0.12, -0.02, 0.0),
            "RightHandLittleTip": _make_pose(0.10, -0.04, 0.0),
        },
    )
    lcmd, rcmd = mapper.map_hands(left, right)
    assert lcmd.shape == (11,)
    assert rcmd.shape == (11,)
    assert np.isfinite(lcmd).all()
    assert np.isfinite(rcmd).all()


def test_packet_fields():
    packet = GensongActionPacket(
        qpos=np.zeros(8),
        qvel=np.zeros(8),
        hand_left=np.zeros(11),
        hand_right=np.zeros(11),
        meta={"seq": 1},
    )
    assert packet.qpos.shape == (8,)
    assert packet.hand_left.shape == (11,)


if __name__ == "__main__":
    test_adapter_basic()
    test_hand_mapper_shape()
    test_packet_fields()
    print("deploy_gensong smoke tests passed")
