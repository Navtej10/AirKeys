import math
from typing import Dict, List

from src import config
from src.tap_detector import TapDetector
from src.trackers import Fingertip, FrameResult, Landmark, build_hand_outputs


FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]


def _make_frame(
    t: float,
    hand_label: str = "Right",
    wrist_xy=(0.5, 0.8),
    hand_scale: float = 0.16,
    tip_dy_offsets: Dict[str, float] = None,
    tip_x_overrides: Dict[str, float] = None,
    score: float = 0.95,
) -> FrameResult:
    """Build a synthetic FrameResult with optional per-finger relative y offsets."""
    tip_dy_offsets = tip_dy_offsets or {}
    tip_x_overrides = tip_x_overrides or {}

    lms = [Landmark(x=wrist_xy[0], y=wrist_xy[1], z=0.0, score=score) for _ in range(21)]
    base_offsets = {
        "thumb": (-0.06, -0.05),
        "index": (-0.03, -hand_scale),
        "middle": (0.0, -hand_scale),
        "ring": (0.03, -hand_scale),
        "pinky": (0.06, -hand_scale * 0.9),
    }

    for finger in FINGER_ORDER:
        dx, dy = base_offsets[finger]
        mx, my = wrist_xy[0] + dx, wrist_xy[1] + dy
        tip_x = tip_x_overrides.get(finger, mx)
        tip_y = my - hand_scale * 0.6 + tip_dy_offsets.get(finger, 0.0)

        lms[config.FINGER_MCP_IDS[finger]] = Landmark(x=mx, y=my, z=0.0, score=score)
        lms[config.FINGER_PIP_IDS[finger]] = Landmark(
            x=mx, y=my - hand_scale * 0.3, z=0.0, score=score
        )
        lms[config.FINGERTIP_IDS[finger]] = Landmark(x=tip_x, y=tip_y, z=0.0, score=score)

    skeleton, fingertips = build_hand_outputs(hand_label, lms, timestamp=t)
    return FrameResult(fingertips=fingertips, hands=[skeleton], num_hands_detected=1)


def _run_sequence(detector: TapDetector, frames: List[FrameResult]):
    events = []
    for frame in frames:
        events.extend(detector.update(frame))
    return events


def test_single_finger_relative_tap_fires_once_at_contact_point():
    detector = TapDetector()
    # Start right at t=0.0 to verify zero-timestamp initialization does not block first tap.
    # Relative offsets in frame units (hand_scale=0.16 => +0.048 is +0.30 hand_scales).
    sequence = [
        (0.00, 0.000, 0.47),
        (0.03, 0.000, 0.47),
        (0.06, 0.035, 0.46),
        (0.09, 0.065, 0.45),  # down spike
        (0.12, 0.066, 0.42),  # stop on surface (x=0.42)
        (0.15, 0.066, 0.42),  # settled stop
        (0.18, 0.030, 0.43),  # rebound
        (0.21, 0.000, 0.44),  # rebound completes
    ]

    frames = [
        _make_frame(
            t=t,
            tip_dy_offsets={"index": dy},
            tip_x_overrides={"index": tx},
        )
        for t, dy, tx in sequence
    ]
    events = _run_sequence(detector, frames)

    assert len(events) == 1
    ev = events[0]
    assert ev.hand_label == "Right"
    assert ev.finger_name == "index"
    assert math.isclose(ev.x, 0.42, abs_tol=1e-4)


def test_whole_hand_rigid_translation_produces_zero_false_taps():
    detector = TapDetector()
    # Entire hand translates down, pauses, and moves back up rigidly.
    wrist_ys = [0.70, 0.70, 0.76, 0.84, 0.84, 0.84, 0.77, 0.70]
    frames = [
        _make_frame(t=i * 0.033, wrist_xy=(0.5, wy))
        for i, wy in enumerate(wrist_ys)
    ]
    events = _run_sequence(detector, frames)
    assert events == []


def test_fast_wrist_sweep_suppresses_tap_initiation():
    detector = TapDetector()
    # Wrist sweeps rapidly rightward while index happens to curl down and up.
    frames = []
    dys = [0.0, 0.0, 0.04, 0.07, 0.07, 0.07, 0.03, 0.0]
    for i, dy in enumerate(dys):
        frames.append(
            _make_frame(
                t=i * 0.033,
                wrist_xy=(0.2 + i * 0.06, 0.8),
                tip_dy_offsets={"index": dy},
            )
        )
    events = _run_sequence(detector, frames)
    assert events == []


def test_same_frame_multi_finger_burst_picks_strongest_winner_only():
    detector = TapDetector()
    # Index taps strongly while middle has a sympathetic smaller dip in exact same frames.
    idx_dys = [0.0, 0.0, 0.04, 0.08, 0.08, 0.08, 0.04, 0.0]
    mid_dys = [0.0, 0.0, 0.025, 0.045, 0.045, 0.045, 0.015, -0.01]
    frames = [
        _make_frame(
            t=i * 0.033,
            tip_dy_offsets={"index": idy, "middle": mdy},
        )
        for i, (idy, mdy) in enumerate(zip(idx_dys, mid_dys))
    ]
    events = _run_sequence(detector, frames)
    assert len(events) == 1
    assert events[0].finger_name == "index"


def test_cross_frame_same_hand_sympathetic_burst_is_suppressed():
    detector = TapDetector()
    # Middle completes 33ms (1 frame) after index on the same hand -> suppressed.
    idx_dys = [0.0, 0.0, 0.04, 0.08, 0.08, 0.08, 0.04, 0.0, 0.0]
    mid_dys = [0.0, 0.0, 0.00, 0.03, 0.06, 0.06, 0.06, 0.02, -0.01]
    frames = [
        _make_frame(
            t=i * 0.033,
            tip_dy_offsets={"index": idy, "middle": mdy},
        )
        for i, (idy, mdy) in enumerate(zip(idx_dys, mid_dys))
    ]
    events = _run_sequence(detector, frames)
    assert len(events) == 1
    assert events[0].finger_name == "index"


def test_two_hands_can_tap_within_same_frame_independently():
    detector = TapDetector()
    dys = [0.0, 0.0, 0.04, 0.08, 0.08, 0.08, 0.04, 0.0]
    events = []
    for i, dy in enumerate(dys):
        t = i * 0.033
        left = _make_frame(t=t, hand_label="Left", wrist_xy=(0.3, 0.8), tip_dy_offsets={"index": dy})
        right = _make_frame(t=t, hand_label="Right", wrist_xy=(0.7, 0.8), tip_dy_offsets={"middle": dy})
        combined = FrameResult(
            fingertips=left.fingertips + right.fingertips,
            hands=left.hands + right.hands,
            num_hands_detected=2,
        )
        events.extend(detector.update(combined))

    assert len(events) == 2
    assert {(e.hand_label, e.finger_name) for e in events} == {
        ("Left", "index"),
        ("Right", "middle"),
    }


def test_low_score_landmarks_are_ignored():
    detector = TapDetector()
    dys = [0.0, 0.0, 0.04, 0.08, 0.08, 0.08, 0.04, 0.0]
    frames = [
        _make_frame(t=i * 0.033, tip_dy_offsets={"index": dy}, score=0.1)
        for i, dy in enumerate(dys)
    ]
    assert _run_sequence(detector, frames) == []


def test_legacy_bare_fingertip_fallback_still_detects_taps():
    detector = TapDetector()
    ys = [0.40, 0.40, 0.46, 0.52, 0.52, 0.52, 0.47, 0.42]
    events = []
    for i, y in enumerate(ys):
        tip = Fingertip(
            hand_label="Right",
            finger_name="index",
            x=0.5,
            y=y,
            z=0.0,
            timestamp=i * 0.033,
        )
        events.extend(detector.update([tip]))

    assert len(events) == 1
    assert events[0].finger_name == "index"
