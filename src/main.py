"""
AirKeys webcam prototype -- entry point.

Usage:
    python -m src.main --calibrate   # guided per-key calibration, saves profile
    python -m src.main --run         # live typing using saved calibration
    python -m src.main --run --no-inject   # log detected keys only, don't type

Press 'q' at any time to quit the OpenCV window.
"""

import argparse
import sys
import time

import cv2

from . import config
from .audio_tap import AudioTapMonitor
from .camera import CameraSource
from .decoder import WordDecoder
from .hand_tracker import HandTracker
from .tap_detector import TapDetector
from .key_mapper import HomeRowMonitor, KeyMapper
from .posture_gate import GlobalPauseHotkey, PostureGate
from .visualizer import Visualizer
from . import keystroke_output
from .session_logger import SessionLogger


def open_camera(is_laptop: bool = False) -> CameraSource:
    flip_mode = "flip_both" if is_laptop else "mirror"
    cam = CameraSource(source=config.CAMERA_SOURCE, flip_mode=flip_mode)
    if not cam.is_opened():
        print(
            f"ERROR: could not open camera source {config.CAMERA_SOURCE!r}. "
            f"Check config.CAMERA_SOURCE / --camera and that no other app is using it."
        )
        sys.exit(1)
    return cam


def _run_home_row_calibration(is_laptop: bool):
    """
    Two-step natural bare-desk calibration:
      1. Hold 8 fingers steadily on home row (ASDF / JKL;) for ~1s.
      2. Tap either thumb once for SPACE (or press SPACE to use resting thumbs).
    """
    home_monitor = HomeRowMonitor(
        hold_seconds=config.HOME_ROW_CALIBRATION_HOLD_S,
        stillness_max_delta=config.HOME_ROW_STILLNESS_MAX_DELTA,
    )
    anchors = None
    resting_thumb = None
    space_point = None
    switch_to_corners = False

    with (
        HandTracker() as tracker,
        AudioTapMonitor(enabled=config.AUDIO_ENABLED) as audio_monitor,
        open_camera(is_laptop=is_laptop) as cap,
    ):
        detector = TapDetector(audio_monitor=audio_monitor)
        viz = Visualizer()
        start_time = time.time()
        last_ts_ms = -1

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                now = time.time()
                ts_ms = max(last_ts_ms + 1, int((now - start_time) * 1000))
                last_ts_ms = ts_ms
                result = tracker.process(frame, ts_ms)
                taps = detector.update(result)

                if anchors is None:
                    settled = home_monitor.update_dwell(
                        result, timestamp=now, had_taps=False
                    )
                    if settled is not None:
                        anchors, resting_thumb = settled
                        print("Home-row pose captured. Now tap thumb or press SPACEBAR for SPACE.")
                    pct = int(home_monitor.dwell_progress(now) * 100)
                    hud = [
                        "Step 1/2: Rest 8 fingers on home row (ASDF / JKL;)",
                        f"Status: {home_monitor.status_reason} ({pct}%)",
                        "c = 4-corner calibration   q = abort",
                    ]
                else:
                    thumb_taps = [t for t in taps if t.finger_name == "thumb"]
                    if thumb_taps:
                        space_point = (thumb_taps[0].x, thumb_taps[0].y)
                        print(f"SPACE calibrated via thumb tap -> ({space_point[0]:.3f}, {space_point[1]:.3f})")
                        break
                    hud = [
                        "Step 2/2: Tap either THUMB once for SPACE",
                        "SPACEBAR = use resting thumbs   q = abort",
                        f"audio: {audio_monitor.status_label()}",
                    ]

                frame = viz.draw(frame, result.fingertips, hud, hands=result.hands)
                viz.register_taps(taps)
                cv2.imshow("AirKeys - Calibration", frame)

                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    print("Calibration aborted.")
                    return
                if k == ord("c") and anchors is None:
                    switch_to_corners = True
                    break
                if k == ord(" ") and anchors is not None:
                    space_point = resting_thumb
                    print("SPACE calibrated from resting thumb position.")
                    break
        finally:
            cv2.destroyAllWindows()

    if switch_to_corners:
        run_calibration(is_laptop=is_laptop, use_corners=True)
        return

    if anchors is None:
        return

    mapper = KeyMapper()
    mapper.build_from_home_row(anchors, space_point=space_point)
    mapper.save()
    print(f"\nHome-row calibration saved to {config.CALIBRATION_PATH}")
    print(f"Mapped {len(mapper.key_centers)} keys (pitch_x={mapper.key_pitch_x:.3f}, pitch_y={mapper.key_pitch_y:.3f}).")


def run_calibration(is_laptop: bool, use_corners: bool = False):
    """Run natural home-row calibration (default) or 4-corner/per-key fallback."""
    if not use_corners:
        _run_home_row_calibration(is_laptop=is_laptop)
        return

    if is_laptop:
        calibration_keys = config.LAPTOP_CALIBRATION_KEYS
    else:
        calibration_keys = [c for row in config.QWERTY_ROWS for c in row]
    recorded = {}

    with (
        HandTracker() as tracker,
        AudioTapMonitor(enabled=config.AUDIO_ENABLED) as audio_monitor,
        open_camera(is_laptop=is_laptop) as cap,
    ):
        detector = TapDetector(audio_monitor=audio_monitor)
        viz = Visualizer()
        key_idx = 0
        start_time = time.time()
        last_ts_ms = -1
        last_calibration_time = 0.0

        try:
            while key_idx < len(calibration_keys):
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                ts_ms = max(last_ts_ms + 1, int((time.time() - start_time) * 1000))
                last_ts_ms = ts_ms
                result = tracker.process(frame, ts_ms)
                taps = detector.update(result)

                current_char = calibration_keys[key_idx]
                time_since = time.time() - last_calibration_time
                
                index_taps = [t for t in taps if t.finger_name == "index"]

                if index_taps and time_since > 5.0:
                    # Use the first tap this frame as the calibration sample.
                    tap = index_taps[0]
                    recorded[current_char] = (tap.x, tap.y)
                    print(f"Calibrated '{current_char}' -> ({tap.x:.3f}, {tap.y:.3f}) with {tap.finger_name} finger")
                    key_idx += 1
                    last_calibration_time = time.time()
                    if key_idx >= len(calibration_keys):
                        break

                if time.time() - last_calibration_time < 5.0:
                    hud = [
                        f"SUCCESS! Get ready for next key...",
                        ""
                    ]
                else:
                    hud = [
                        f"Tap key: '{calibration_keys[key_idx]}'  ({key_idx + 1}/{len(calibration_keys)})",
                        f"audio: {audio_monitor.status_label()}",
                        "SPACE = skip this key   q = abort",
                    ]
                frame = viz.draw(frame, result.fingertips, hud, hands=result.hands)
                viz.register_taps(taps)
                cv2.imshow("AirKeys - Calibration", frame)

                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    print("Calibration aborted.")
                    return
                if k == ord(" "):
                    print(f"Skipped '{current_char}'.")
                    key_idx += 1

        finally:
            cv2.destroyAllWindows()

    mapper = KeyMapper()
    mapper.build_from_calibration_taps(recorded, is_laptop=is_laptop)
    mapper.save()
    print(f"\nCalibration saved to {config.CALIBRATION_PATH}")
    print(f"Explicitly calibrated {len(recorded)}/{len(calibration_keys)} keys.")


def run_live(
    inject: bool,
    is_laptop: bool,
    raw_mode: bool = False,
    use_posture_gate: bool = True,
):
    mapper = KeyMapper()
    if not mapper.load():
        print(
            "No calibration profile found. Run with --calibrate first:\n"
            "    python -m src.main --calibrate"
        )
        sys.exit(1)

    config.INJECT_KEYSTROKES = inject

    posture_gate = PostureGate(enabled=use_posture_gate and config.POSTURE_GATE_ENABLED)
    decoder = WordDecoder(enabled=(not raw_mode) and config.AUTOCORRECT_ENABLED)

    def _on_hotkey():
        paused = posture_gate.toggle_manual_pause()
        if paused:
            decoder.clear()
        print(f"Manual pause toggled -> {'PAUSED' if paused else 'RESUMED'}")

    with (
        HandTracker() as tracker,
        AudioTapMonitor(enabled=config.AUDIO_ENABLED) as audio_monitor,
        GlobalPauseHotkey(config.PAUSE_HOTKEY, _on_hotkey),
        SessionLogger() as session_log,
        open_camera(is_laptop=is_laptop) as cap,
    ):
        detector = TapDetector(audio_monitor=audio_monitor)
        reanchor_monitor = HomeRowMonitor()
        viz = Visualizer()
        start_time = time.time()
        last_ts_ms = -1
        typed_buffer = []
        last_reanchor_notice = -float("inf")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                now = time.time()
                ts_ms = max(last_ts_ms + 1, int((now - start_time) * 1000))
                last_ts_ms = ts_ms
                result = tracker.process(frame, ts_ms)
                gate_active = posture_gate.update(result, mapper, timestamp=now)
                taps = detector.update(result)

                shift = reanchor_monitor.try_auto_reanchor(
                    mapper, result, timestamp=now, had_taps=bool(taps)
                )
                if shift is not None:
                    last_reanchor_notice = now
                    print(f"Auto re-anchored layout by dx={shift[0]:+.3f}, dy={shift[1]:+.3f}")

                if gate_active:
                    for tap in taps:
                        cands = mapper.candidates(
                            tap.x,
                            tap.y,
                            finger_name=tap.finger_name,
                            hand_label=tap.hand_label,
                            top_k=config.DECODER_TOP_K_CANDIDATES,
                        )
                        if not cands:
                            session_log.log_tap(
                                tap.hand_label,
                                tap.finger_name,
                                tap.x,
                                tap.y,
                                None,
                                None,
                                fusion_mode=tap.fusion_mode,
                            )
                            continue

                        char = cands[0].char
                        dist = cands[0].distance

                        if char in {"SPACE", "ENTER"}:
                            commit = decoder.commit_word(terminator=char)
                            session_log.log_tap(
                                tap.hand_label,
                                tap.finger_name,
                                tap.x,
                                tap.y,
                                char,
                                dist,
                                fusion_mode=tap.fusion_mode,
                                event_type="commit",
                                decoded_text=commit.final,
                            )
                            if commit.changed:
                                if commit.backspaces:
                                    del typed_buffer[-commit.backspaces:]
                                typed_buffer.extend(list(commit.final))
                                if inject:
                                    keystroke_output.replace_word(
                                        commit.backspaces, commit.final
                                    )
                                print(
                                    f"word-fix '{commit.raw}' -> '{commit.final}' "
                                    f"(mode={tap.fusion_mode})"
                                )
                            else:
                                print(
                                    f"tap -> '{char}'  (dist={dist:.3f}, "
                                    f"hand={tap.hand_label}, finger={tap.finger_name}, "
                                    f"mode={tap.fusion_mode})"
                                )
                            typed_buffer.append(" " if char == "SPACE" else "\n")
                            if inject:
                                keystroke_output.type_character(char)
                        else:
                            action = decoder.push_tap(cands)
                            session_log.log_tap(
                                tap.hand_label,
                                tap.finger_name,
                                tap.x,
                                tap.y,
                                char,
                                dist,
                                fusion_mode=tap.fusion_mode,
                            )
                            if action == "BACKSPACE":
                                if typed_buffer:
                                    typed_buffer.pop()
                            elif action is not None:
                                typed_buffer.append(action)

                            print(
                                f"tap -> '{char}'  (dist={dist:.3f}, "
                                f"hand={tap.hand_label}, finger={tap.finger_name}, "
                                f"mode={tap.fusion_mode})"
                            )
                            if inject:
                                keystroke_output.type_character(char)

                        typed_buffer[:] = typed_buffer[-40:]

                reanchor_status = (
                    "RE-ANCHORED"
                    if (now - last_reanchor_notice) < 1.5
                    else "ready"
                )
                hud = [
                    f"gate: {posture_gate.status_label()} | drift: {reanchor_status}",
                    f"audio: {audio_monitor.status_label()} | autocorrect: {'ON' if decoder.enabled else 'RAW'}",
                    f"buffer: {''.join(typed_buffer).replace(chr(10), ' ')}",
                    f"inject: {'ON' if inject else 'OFF'} | hotkey: {config.PAUSE_HOTKEY}",
                    "p = pause   w = raw/auto   r = re-anchor   q = quit",
                ]
                frame = viz.draw(frame, result.fingertips, hud, hands=result.hands)
                viz.register_taps(taps)
                cv2.imshow("AirKeys - Live", frame)

                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("p"):
                    _on_hotkey()
                if k == ord("w"):
                    decoder.enabled = not decoder.enabled
                    decoder.clear()
                    print(f"Autocorrect -> {'ON' if decoder.enabled else 'RAW'}")
                if k == ord("r"):
                    forced = reanchor_monitor.force_reanchor(mapper, result, timestamp=now)
                    if forced is not None:
                        last_reanchor_notice = now
                        print(f"Manual re-anchor dx={forced[0]:+.3f}, dy={forced[1]:+.3f}")
        finally:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="AirKeys webcam prototype")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="run guided calibration")
    mode.add_argument("--run", action="store_true", help="run live tap detection")
    parser.add_argument(
        "--inject", action="store_true",
        help="actually send detected keys as OS keystrokes (default: log only)",
    )
    parser.add_argument(
        "--laptop", action="store_true",
        help="Use laptop mode (flips camera upside-down, calibrates using 4 corners)",
    )
    parser.add_argument(
        "--tracker", choices=["rtmpose", "mediapipe"],
        help="Override the tracker backend used (default from config)",
    )
    parser.add_argument(
        "--camera",
        help="Camera index (e.g. 0, 1) or video/stream URL (default from config)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable microphone acoustic tap fusion and run in vision-only mode",
    )
    parser.add_argument(
        "--corners",
        action="store_true",
        help="Use legacy tap-by-tap / 4-corner calibration instead of home-row pose",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable word-level autocorrect and emit raw provisional keys only",
    )
    parser.add_argument(
        "--no-posture-gate",
        action="store_true",
        help="Disable two-hand typing-posture safety lock (allow single-hand taps)",
    )
    args = parser.parse_args()

    if args.tracker:
        config.TRACKER_BACKEND = args.tracker
    if args.camera is not None:
        config.CAMERA_SOURCE = args.camera
    if args.no_audio:
        config.AUDIO_ENABLED = False

    if args.calibrate:
        run_calibration(is_laptop=args.laptop, use_corners=args.corners)
    elif args.run:
        run_live(
            inject=args.inject,
            is_laptop=args.laptop,
            raw_mode=args.raw,
            use_posture_gate=not args.no_posture_gate,
        )


if __name__ == "__main__":
    main()
