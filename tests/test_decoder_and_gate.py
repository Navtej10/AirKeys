import math

from evaluate_session import edit_alignment, load_session_streams, word_accuracy
from src import config, keystroke_output
from src.decoder import WordDecoder
from src.key_mapper import KeyMapper
from src.posture_gate import PostureGate
from src.session_logger import SessionLogger
from src.trackers import FrameResult, Landmark, build_hand_outputs


def _build_test_mapper() -> KeyMapper:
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
    anchors = {
        ch: (0.20 + (lx - 0.75) * 0.055, 0.45)
        for ch, lx in home_lxs.items()
    }
    mapper = KeyMapper()
    mapper.build_from_home_row(anchors)
    return mapper


def _make_two_hand_frame(
    t: float,
    left_wrist=(0.30, 0.75),
    right_wrist=(0.70, 0.75),
    left_tip_shift=(0.0, 0.0),
    right_tip_shift=(0.0, 0.0),
    include_right: bool = True,
) -> FrameResult:
    hands = []
    tips = []

    l_lms = [Landmark(left_wrist[0], left_wrist[1], 0.0, 0.95) for _ in range(21)]
    for i, finger in enumerate(["pinky", "ring", "middle", "index"]):
        tx = 0.20 + i * 0.055 + left_tip_shift[0]
        ty = 0.45 + left_tip_shift[1]
        l_lms[config.FINGERTIP_IDS[finger]] = Landmark(tx, ty, 0.0, 0.95)
        l_lms[config.FINGER_MCP_IDS[finger]] = Landmark(tx, ty + 0.12, 0.0, 0.95)
    l_lms[config.FINGERTIP_IDS["thumb"]] = Landmark(
        0.42 + left_tip_shift[0], 0.56 + left_tip_shift[1], 0.0, 0.95
    )
    ls, lt = build_hand_outputs("Left", l_lms, t)
    hands.append(ls)
    tips.extend(lt)

    if include_right:
        r_lms = [Landmark(right_wrist[0], right_wrist[1], 0.0, 0.95) for _ in range(21)]
        for i, finger in enumerate(["index", "middle", "ring", "pinky"]):
            tx = 0.53 + i * 0.055 + right_tip_shift[0]
            ty = 0.45 + right_tip_shift[1]
            r_lms[config.FINGERTIP_IDS[finger]] = Landmark(tx, ty, 0.0, 0.95)
            r_lms[config.FINGER_MCP_IDS[finger]] = Landmark(tx, ty + 0.12, 0.0, 0.95)
        r_lms[config.FINGERTIP_IDS["thumb"]] = Landmark(
            0.55 + right_tip_shift[0], 0.56 + right_tip_shift[1], 0.0, 0.95
        )
        rs, rt = build_hand_outputs("Right", r_lms, t)
        hands.append(rs)
        tips.extend(rt)

    return FrameResult(fingertips=tips, hands=hands, num_hands_detected=len(hands))


def test_word_decoder_fixes_spatial_adjacent_key_slips_end_to_end():
    mapper = _build_test_mapper()
    by_char = {kc.char: kc for kc in mapper.key_centers}
    decoder = WordDecoder(enabled=True)

    # Simulate typing "hello" where tap 2 hits 62% of the way from 'e' toward 'w' (raw='hwllo').
    pts = [
        (by_char["h"].x, by_char["h"].y),
        (0.38 * by_char["e"].x + 0.62 * by_char["w"].x, by_char["e"].y),
        (by_char["l"].x, by_char["l"].y),
        (by_char["l"].x, by_char["l"].y),
        (by_char["o"].x, by_char["o"].y),
    ]
    provisionals = []
    for px, py in pts:
        cands = mapper.candidates(px, py, top_k=6)
        provisionals.append(decoder.push_tap(cands))

    assert "".join(provisionals) == "hwllo"
    commit = decoder.commit_word(terminator="SPACE")
    assert commit.raw == "hwllo"
    assert commit.final == "hello"
    assert commit.changed is True
    assert commit.backspaces == 5


def test_word_decoder_handles_backspace_punctuation_edits_and_raw_mode():
    mapper = _build_test_mapper()
    by_char = {kc.char: kc for kc in mapper.key_centers}
    decoder = WordDecoder(enabled=True)

    # Type 'h', wrong 'x', BACKSPACE, 'w'-slip-for-'e', 'l', 'l', 'o', ',' -> "hello,"
    seq = [
        (by_char["h"].x, by_char["h"].y),
        (by_char["x"].x, by_char["x"].y),
        (by_char["BACKSPACE"].x, by_char["BACKSPACE"].y),
        (0.38 * by_char["e"].x + 0.62 * by_char["w"].x, by_char["e"].y),
        (by_char["l"].x, by_char["l"].y),
        (by_char["l"].x, by_char["l"].y),
        (by_char["o"].x, by_char["o"].y),
        (by_char[","].x, by_char[","].y),
    ]
    for px, py in seq:
        decoder.push_tap(mapper.candidates(px, py, top_k=6))

    commit = decoder.commit_word(terminator="SPACE")
    assert commit.final == "hello,"
    assert commit.changed is True

    # Single-edit rescues: insertion ("qick" -> "quick") and deletion ("thhe" -> "the").
    for ch in "qick":
        decoder.push_tap(mapper.candidates(by_char[ch].x, by_char[ch].y, top_k=6))
    assert decoder.commit_word().final == "quick"

    for ch in "thhe":
        decoder.push_tap(mapper.candidates(by_char[ch].x, by_char[ch].y, top_k=6))
    assert decoder.commit_word().final == "the"

    # Numeric tokens are never rewritten.
    for ch in "123":
        decoder.push_tap(mapper.candidates(by_char[ch].x, by_char[ch].y, top_k=6))
    num_commit = decoder.commit_word()
    assert num_commit.final == "123"
    assert num_commit.changed is False

    # Raw mode bypasses correction.
    raw_decoder = WordDecoder(enabled=False)
    raw_decoder.push_tap(mapper.candidates(by_char["h"].x, by_char["h"].y, top_k=6))
    raw_decoder.push_tap(mapper.candidates(by_char["w"].x, by_char["w"].y, top_k=6))
    raw_decoder.push_tap(mapper.candidates(by_char["l"].x, by_char["l"].y, top_k=6))
    raw_decoder.push_tap(mapper.candidates(by_char["l"].x, by_char["l"].y, top_k=6))
    raw_decoder.push_tap(mapper.candidates(by_char["o"].x, by_char["o"].y, top_k=6))
    raw_commit = raw_decoder.commit_word()
    assert raw_commit.final == "hwllo"
    assert raw_commit.changed is False


def test_posture_gate_requires_two_hands_in_zone_and_supports_manual_pause():
    mapper = _build_test_mapper()
    gate = PostureGate(enabled=True, activate_frames=2, grace_seconds=0.15)

    # 1st valid frame warms up streak, 2nd activates.
    assert gate.update(_make_two_hand_frame(0.0), mapper, timestamp=0.0) is False
    assert gate.update(_make_two_hand_frame(0.03), mapper, timestamp=0.03) is True
    assert gate.status_label() == "ACTIVE"

    # Single-frame dropout within grace stays active, beyond grace pauses.
    assert gate.update(_make_two_hand_frame(0.10, include_right=False), mapper, timestamp=0.10) is True
    assert gate.update(_make_two_hand_frame(0.30, include_right=False), mapper, timestamp=0.30) is False
    assert "need 2 hands" in gate.status_label()

    # Re-activate with 2 hands, then reach far right off the desk -> immediate pause.
    gate.update(_make_two_hand_frame(0.40), mapper, timestamp=0.40)
    assert gate.update(_make_two_hand_frame(0.43), mapper, timestamp=0.43) is True
    assert gate.update(
        _make_two_hand_frame(0.46, right_wrist=(0.98, 0.75), right_tip_shift=(0.40, 0.0)),
        mapper,
        timestamp=0.46,
    ) is False
    assert "out of zone" in gate.status_label()

    # Manual toggle locks out injection.
    assert gate.toggle_manual_pause() is True
    assert gate.update(_make_two_hand_frame(0.50), mapper, timestamp=0.50) is False
    assert gate.status_label() == "PAUSED (manual)"


def test_session_logger_and_evaluate_session_compare_raw_vs_decoded(tmp_path):
    with SessionLogger(out_dir=str(tmp_path)) as logger:
        for ch in "hwllo":
            logger.log_tap("Left", "index", 0.4, 0.4, ch, 0.01, fusion_mode="vision+audio")
        logger.log_tap(
            "Right",
            "thumb",
            0.5,
            0.6,
            "SPACE",
            0.01,
            fusion_mode="vision+audio",
            event_type="commit",
            decoded_text="hello",
        )
        for ch in "world":
            logger.log_tap("Right", "ring", 0.6, 0.4, ch, 0.01, fusion_mode="vision_override")
        logger.log_tap(
            "Right",
            "thumb",
            0.5,
            0.6,
            "SPACE",
            0.01,
            fusion_mode="vision+audio",
            event_type="commit",
            decoded_text="world",
        )
        csv_path = logger.path

    raw_chars, decoded_chars, has_decoded, fusion = load_session_streams(csv_path)
    assert has_decoded is True
    assert "".join(raw_chars) == "hwllo world "
    assert "".join(decoded_chars) == "hello world "
    assert fusion == {"vision+audio": 7, "vision_override": 5}

    _, _, _, raw_correct = edit_alignment("hello world", raw_chars)
    w_corr, w_tot, w_acc = word_accuracy("hello world", decoded_chars)
    assert raw_correct < len("hello world")
    assert (w_corr, w_tot) == (2, 2)
    assert math.isclose(w_acc, 1.0)


def test_replace_word_respects_inject_flag_and_sends_backspaces(monkeypatch):
    class _FakeController:
        def __init__(self):
            self.ops = []

        def tap(self, key):
            self.ops.append(("tap", str(key)))

        def type(self, text):
            self.ops.append(("type", text))

    fake = _FakeController()
    monkeypatch.setattr(keystroke_output, "_get_controller", lambda: fake)

    config.INJECT_KEYSTROKES = False
    keystroke_output.replace_word(4, "test")
    assert fake.ops == []

    config.INJECT_KEYSTROKES = True
    keystroke_output.replace_word(3, "the")
    assert len(fake.ops) == 4
    assert fake.ops[:3] == [("tap", "Key.backspace")] * 3
    assert fake.ops[3] == ("type", "the")
    config.INJECT_KEYSTROKES = False
