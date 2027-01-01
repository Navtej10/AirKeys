import json
import math

from src import config
from src.key_mapper import HomeRowMonitor, KeyMapper
from src.trackers import FrameResult, Landmark, build_hand_outputs


def _synthetic_home_row_anchors(
    origin_x=0.22, origin_y=0.48, pitch_x=0.055, angle_deg=0.0
):
    rad = math.radians(angle_deg)
    ux = (math.cos(rad), math.sin(rad))
    home_lxs = {
        "a": 0.75,
        "s": 1.75,
        "d": 2.75,
        "f": 3.75,
        "j": 6.75,
        "k": 7.75,
        "l": 8.75,
        ";": 9.75,
    }
    anchors = {}
    for ch, lx in home_lxs.items():
        anchors[ch] = (
            origin_x + (lx - 0.75) * pitch_x * ux[0],
            origin_y + (lx - 0.75) * pitch_x * ux[1],
        )
    return anchors


def _make_two_hand_frame(
    t: float,
    anchors: dict,
    thumb_mid=(0.50, 0.60),
    score: float = 0.95,
) -> FrameResult:
    left_lms = [Landmark(0.32, 0.75, 0.0, score) for _ in range(21)]
    right_lms = [Landmark(0.68, 0.75, 0.0, score) for _ in range(21)]

    for finger, ch in config.HOME_ROW_LEFT_FINGERS.items():
        tx, ty = anchors[ch]
        left_lms[config.FINGERTIP_IDS[finger]] = Landmark(tx, ty, 0.0, score)
        left_lms[config.FINGER_MCP_IDS[finger]] = Landmark(tx, ty + 0.08, 0.0, score)
    left_lms[config.FINGERTIP_IDS["thumb"]] = Landmark(
        thumb_mid[0] - 0.03, thumb_mid[1], 0.0, score
    )

    for finger, ch in config.HOME_ROW_RIGHT_FINGERS.items():
        tx, ty = anchors[ch]
        right_lms[config.FINGERTIP_IDS[finger]] = Landmark(tx, ty, 0.0, score)
        right_lms[config.FINGER_MCP_IDS[finger]] = Landmark(tx, ty + 0.08, 0.0, score)
    right_lms[config.FINGERTIP_IDS["thumb"]] = Landmark(
        thumb_mid[0] + 0.03, thumb_mid[1], 0.0, score
    )

    l_skel, l_tips = build_hand_outputs("Left", left_lms, t)
    r_skel, r_tips = build_hand_outputs("Right", right_lms, t)
    return FrameResult(
        fingertips=l_tips + r_tips,
        hands=[l_skel, r_skel],
        num_hands_detected=2,
    )


def test_build_from_home_row_maps_all_keys_including_specials_and_tilt():
    anchors = _synthetic_home_row_anchors(
        origin_x=0.20, origin_y=0.50, pitch_x=0.05, angle_deg=10.0
    )
    rad = math.radians(10.0)
    uy = (-math.sin(rad), math.cos(rad))
    # Home row midpoint around 'g'/'h' (~4.5 units right of 'a'), place SPACE 2 rows down.
    mid_x = 0.5 * (anchors["f"][0] + anchors["j"][0])
    mid_y = 0.5 * (anchors["f"][1] + anchors["j"][1])
    space_pt = (mid_x + 2.0 * 0.05 * uy[0], mid_y + 2.0 * 0.05 * uy[1])

    mapper = KeyMapper()
    mapper.build_from_home_row(anchors, space_point=space_pt)

    assert len(mapper.key_centers) == 43  # 40 QWERTY + SPACE, BACKSPACE, ENTER
    by_char = {kc.char: kc for kc in mapper.key_centers}
    for ch, (ax, ay) in anchors.items():
        assert math.isclose(by_char[ch].x, ax, abs_tol=1e-4)
        assert math.isclose(by_char[ch].y, ay, abs_tol=1e-4)

    # Wide spacebar segment catches both left-thumb and right-thumb SPACE taps.
    left_thumb_tap = (by_char["c"].x + uy[0] * 0.05, by_char["c"].y + uy[1] * 0.05)
    right_thumb_tap = (by_char["m"].x + uy[0] * 0.05, by_char["m"].y + uy[1] * 0.05)
    assert mapper.nearest_key(*left_thumb_tap, finger_name="thumb", hand_label="Left")[0] == "SPACE"
    assert mapper.nearest_key(*right_thumb_tap, finger_name="thumb", hand_label="Right")[0] == "SPACE"


def test_out_of_bounds_rejection_and_probabilistic_candidates():
    anchors = _synthetic_home_row_anchors()
    mapper = KeyMapper()
    mapper.build_from_home_row(anchors)

    # Far outside keyboard area -> rejected.
    assert mapper.nearest_key(0.99, 0.99) is None
    assert mapper.candidates(0.01, 0.01) == []

    # Ambiguous midpoint between 'f' and 'g': left index prefers 'f'/'g', probabilities sum to 1.
    by_char = {kc.char: kc for kc in mapper.key_centers}
    mx = 0.5 * (by_char["f"].x + by_char["g"].x)
    my = by_char["f"].y
    cands = mapper.candidates(mx, my, finger_name="index", hand_label="Left", top_k=5)
    assert len(cands) >= 2
    assert cands[0].char in {"f", "g"}
    assert cands[0].probability >= cands[1].probability
    full_cands = mapper.candidates(mx, my, finger_name="index", hand_label="Left", top_k=50)
    assert math.isclose(sum(c.probability for c in full_cands), 1.0, abs_tol=1e-5)


def test_save_load_v2_and_legacy_v1_roundtrip(tmp_path):
    anchors = _synthetic_home_row_anchors()
    mapper = KeyMapper()
    mapper.build_from_home_row(anchors)

    v2_path = str(tmp_path / "cal_v2.json")
    mapper.save(v2_path)
    loaded = KeyMapper()
    assert loaded.load(v2_path) is True
    assert len(loaded.key_centers) == len(mapper.key_centers)
    assert loaded.space_segment is not None
    assert math.isclose(loaded.key_pitch_x, mapper.key_pitch_x, rel_tol=1e-6)

    # Legacy v1 list format still loads cleanly.
    v1_path = str(tmp_path / "cal_v1.json")
    with open(v1_path, "w") as f:
        json.dump([{"char": "a", "x": 0.2, "y": 0.5}, {"char": ";", "x": 0.7, "y": 0.5}], f)
    v1_mapper = KeyMapper()
    assert v1_mapper.load(v1_path) is True
    assert len(v1_mapper.key_centers) == 2


def test_auto_reanchor_shifts_layout_after_hold_and_ignores_active_taps():
    base_anchors = _synthetic_home_row_anchors(origin_x=0.20, origin_y=0.45, pitch_x=0.05)
    mapper = KeyMapper()
    mapper.build_from_home_row(base_anchors)

    monitor = HomeRowMonitor(hold_seconds=0.8, cooldown_seconds=2.0)

    # Shift hands +0.09 in x, +0.05 in y on the bare desk.
    shifted_anchors = _synthetic_home_row_anchors(origin_x=0.29, origin_y=0.50, pitch_x=0.05)

    # Active tap resets dwell even if hands are shifted.
    for i in range(10):
        frame = _make_two_hand_frame(t=i * 0.1, anchors=shifted_anchors)
        assert monitor.try_auto_reanchor(mapper, frame, timestamp=i * 0.1, had_taps=(i == 5)) is None

    # Now hold still for >= 0.8s without taps -> re-anchor triggers.
    shift = None
    for i in range(10):
        t = 2.0 + i * 0.1
        frame = _make_two_hand_frame(t=t, anchors=shifted_anchors)
        res = monitor.try_auto_reanchor(mapper, frame, timestamp=t, had_taps=False)
        if res is not None:
            shift = res
            break

    assert shift is not None
    assert math.isclose(shift[0], 0.09, abs_tol=1e-4)
    assert math.isclose(shift[1], 0.05, abs_tol=1e-4)

    # Shifted 'f' position now resolves back to 'f'.
    matched = mapper.nearest_key(*shifted_anchors["f"], finger_name="index", hand_label="Left")
    assert matched is not None and matched[0] == "f"


def test_auto_reanchor_rejects_bad_posture_and_tiny_jitter_and_supports_manual():
    base_anchors = _synthetic_home_row_anchors(origin_x=0.20, origin_y=0.45, pitch_x=0.05)
    mapper = KeyMapper()
    mapper.build_from_home_row(base_anchors)
    monitor = HomeRowMonitor(hold_seconds=0.4, cooldown_seconds=1.0)

    # Tiny 1mm jitter (< REANCHOR_MIN_SHIFT_PITCHES) does not trigger shift.
    tiny_shift = _synthetic_home_row_anchors(origin_x=0.202, origin_y=0.451, pitch_x=0.05)
    for i in range(6):
        t = i * 0.1
        assert monitor.try_auto_reanchor(
            mapper, _make_two_hand_frame(t, tiny_shift), timestamp=t
        ) is None

    # Scale mismatch (2x larger hand span) is rejected safely even on manual force.
    bad_scale = _synthetic_home_row_anchors(origin_x=0.10, origin_y=0.45, pitch_x=0.10)
    assert monitor.force_reanchor(mapper, _make_two_hand_frame(5.0, bad_scale), timestamp=5.0) is None

    # Valid shifted pose with force_reanchor works immediately.
    valid_shift = _synthetic_home_row_anchors(origin_x=0.28, origin_y=0.48, pitch_x=0.05)
    forced = monitor.force_reanchor(mapper, _make_two_hand_frame(6.0, valid_shift), timestamp=6.0)
    assert forced is not None
    assert math.isclose(forced[0], 0.08, abs_tol=1e-4)


def test_home_row_pose_ignores_swapped_mirrored_handedness_labels():
    anchors = _synthetic_home_row_anchors(origin_x=0.20, origin_y=0.45, pitch_x=0.05)
    frame = _make_two_hand_frame(1.0, anchors)
    # Simulate MediaPipe flipping handedness labels on a horizontally mirrored frame.
    for hand in frame.hands:
        hand.hand_label = "Right" if hand.hand_label == "Left" else "Left"
    for tip in frame.fingertips:
        tip.hand_label = "Right" if tip.hand_label == "Left" else "Left"

    monitor = HomeRowMonitor(hold_seconds=0.3)
    settled = None
    for i in range(6):
        settled = monitor.update_dwell(frame, timestamp=1.0 + i * 0.1)
    assert settled is not None
    captured_anchors, _ = settled
    assert math.isclose(captured_anchors["a"][0], anchors["a"][0], abs_tol=1e-5)
    assert math.isclose(captured_anchors[";"][0], anchors[";"][0], abs_tol=1e-5)

