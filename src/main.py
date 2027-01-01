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
from .hand_tracker import HandTracker
from .tap_detector import TapDetector
from .key_mapper import KeyMapper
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


def run_calibration(is_laptop: bool):
    """
    Guided calibration: prompts the user to tap keys.
    If laptop mode is true, prompts for 4 corner keys. Otherwise prompts for all keys.
    Whichever fingertip triggers a confirmed tap event while a key is
    "active" gets recorded as that key's position. Press SPACE to skip a key
    you don't want to calibrate (it'll be extrapolated later), 'q' to abort.
    """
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
        last_calibration_time = 0.0

        try:
            while key_idx < len(calibration_keys):
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                ts_ms = int((time.time() - start_time) * 1000)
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


def run_live(inject: bool, is_laptop: bool):
    mapper = KeyMapper()
    if not mapper.load():
        print(
            "No calibration profile found. Run with --calibrate first:\n"
            "    python -m src.main --calibrate"
        )
        sys.exit(1)

    config.INJECT_KEYSTROKES = inject

    with (
        HandTracker() as tracker,
        AudioTapMonitor(enabled=config.AUDIO_ENABLED) as audio_monitor,
        SessionLogger() as session_log,
        open_camera(is_laptop=is_laptop) as cap,
    ):
        detector = TapDetector(audio_monitor=audio_monitor)
        viz = Visualizer()
        start_time = time.time()
        typed_buffer = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                ts_ms = int((time.time() - start_time) * 1000)
                result = tracker.process(frame, ts_ms)
                taps = detector.update(result)

                for tap in taps:
                    match = mapper.nearest_key(tap.x, tap.y)
                    char, dist = match if match is not None else (None, None)

                    session_log.log_tap(
                        tap.hand_label,
                        tap.finger_name,
                        tap.x,
                        tap.y,
                        char,
                        dist,
                        fusion_mode=tap.fusion_mode,
                    )

                    if char is None:
                        continue

                    typed_buffer.append(char)
                    typed_buffer[:] = typed_buffer[-40:]
                    print(f"tap -> '{char}'  (dist={dist:.3f}, "
                          f"hand={tap.hand_label}, finger={tap.finger_name}, "
                          f"mode={tap.fusion_mode})")
                    if inject:
                        keystroke_output.type_character(char)

                hud = [
                    f"hands detected: {result.num_hands_detected}",
                    f"audio: {audio_monitor.status_label()}",
                    f"buffer: {''.join(typed_buffer)}",
                    f"keystroke injection: {'ON' if inject else 'OFF (log only)'}",
                    "q = quit",
                ]
                frame = viz.draw(frame, result.fingertips, hud, hands=result.hands)
                viz.register_taps(taps)
                cv2.imshow("AirKeys - Live", frame)

                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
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
    args = parser.parse_args()

    if args.tracker:
        config.TRACKER_BACKEND = args.tracker
    if args.camera is not None:
        config.CAMERA_SOURCE = args.camera
    if args.no_audio:
        config.AUDIO_ENABLED = False

    if args.calibrate:
        run_calibration(is_laptop=args.laptop)
    elif args.run:
        run_live(inject=args.inject, is_laptop=args.laptop)


if __name__ == "__main__":
    main()
