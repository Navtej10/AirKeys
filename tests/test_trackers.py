import math
import pytest

from src import config
from src.camera import parse_camera_source
from src.trackers import Landmark, build_hand_outputs, get_tracker


def _make_21_landmarks(wrist=(0.5, 0.8), scale=0.16):
    """Create a 21-landmark neutral hand skeleton."""
    lms = [Landmark(x=wrist[0], y=wrist[1], z=0.0, score=0.95) for _ in range(21)]
    mcp_offsets = {
        "thumb": (-0.06, -0.05),
        "index": (-0.04, -scale),
        "middle": (0.0, -scale),
        "ring": (0.04, -scale),
        "pinky": (0.07, -scale * 0.9),
    }
    for finger, (dx, dy) in mcp_offsets.items():
        mx, my = wrist[0] + dx, wrist[1] + dy
        mcp_id = config.FINGER_MCP_IDS[finger]
        pip_id = config.FINGER_PIP_IDS[finger]
        tip_id = config.FINGERTIP_IDS[finger]
        lms[mcp_id] = Landmark(x=mx, y=my, z=0.0, score=0.95)
        lms[pip_id] = Landmark(x=mx, y=my - scale * 0.35, z=-0.01, score=0.95)
        lms[tip_id] = Landmark(x=mx, y=my - scale * 0.65, z=-0.02, score=0.95)
    return lms


def test_build_hand_outputs_populates_skeleton_and_fingertips():
    lms = _make_21_landmarks(wrist=(0.5, 0.8), scale=0.18)
    skeleton, fingertips = build_hand_outputs("Right", lms, timestamp=12.5)

    assert skeleton.hand_label == "Right"
    assert len(skeleton.landmarks) == 21
    assert math.isclose(skeleton.hand_scale, 0.18, rel_tol=1e-5)
    assert len(fingertips) == 5

    by_name = {tip.finger_name: tip for tip in fingertips}
    idx = by_name["index"]
    assert idx.hand_label == "Right"
    assert idx.timestamp == 12.5
    assert math.isclose(idx.wrist_x, 0.5)
    assert math.isclose(idx.wrist_y, 0.8)
    assert math.isclose(idx.mcp_y, 0.8 - 0.18)
    assert math.isclose(idx.hand_scale, 0.18, rel_tol=1e-5)
    assert idx.pip_y is not None


def test_build_hand_outputs_clamps_minimum_hand_scale():
    lms = [Landmark(x=0.5, y=0.5, z=0.0, score=1.0) for _ in range(21)]
    skeleton, fingertips = build_hand_outputs("Left", lms, timestamp=1.0)

    assert skeleton.hand_scale == config.MIN_HAND_SCALE
    assert all(tip.hand_scale == config.MIN_HAND_SCALE for tip in fingertips)


def test_get_tracker_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown tracker backend"):
        get_tracker("does_not_exist")


def test_parse_camera_source():
    assert parse_camera_source(0) == 0
    assert parse_camera_source("1") == 1
    assert parse_camera_source(" 2 ") == 2
    assert parse_camera_source("http://192.168.1.10:8080/video") == "http://192.168.1.10:8080/video"
