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
from .hand_tracker import HandTracker
from .tap_detector import TapDetector
from .key_mapper import KeyMapper
from .visualizer import Visualizer
from . import keystroke_output
from .session_logger import SessionLogger


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print(
            f"ERROR: could not open camera index {config.CAMERA_INDEX}. "
            f"Check config.CAMERA_INDEX and that no other app is using it."
        )
        sys.exit(1)
    return cap


def run_calibration():
    """
    Guided calibration: prompts the user to tap each key of QWERTY_ROWS in
    order. Whichever fingertip triggers a confirmed tap event while a key is
    "active" gets recorded as that key's position. Press SPACE to skip a key
    you don't want to calibrate (it'll be extrapolated later), 'q' to abort.
    """
    flat_keys = [c for row in config.QWERTY_ROWS for c in row]
    recorded = {}

    with HandTracker() as tracker:
        detector = TapDetector()
        viz = Visualizer()
        cap = open_camera()
        key_idx = 0
        start_time = time.time()

        try:
            while key_idx < len(flat_keys):
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break
                frame = cv2.flip(frame, 1)  # mirror for intuitive placement

                ts_ms = int((time.time() - start_time) * 1000)
                result = tracker.process(frame, ts_ms)
                taps = detector.update(result.fingertips)

                current_char = flat_keys[key_idx]

                if taps:
                    # Use the first tap this frame as the calibration sample.
                    tap = taps[0]
                    recorded[current_char] = (tap.x, tap.y)
                    print(f"Calibrated '{current_char}' -> ({tap.x:.3f}, {tap.y:.3f})")
                    key_idx += 1

                hud = [
                    f"Tap key: '{current_char}'  ({key_idx + 1}/{len(flat_keys)})",
                    "SPACE = skip this key   q = abort",
                ]
                frame = viz.draw(frame, result.fingertips, hud)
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
            cap.release()
            cv2.destroyAllWindows()

    mapper = KeyMapper()
    mapper.build_from_calibration_taps(recorded)
    mapper.save()
    print(f"\nCalibration saved to {config.CALIBRATION_PATH}")
    print(f"Explicitly calibrated {len(recorded)}/{len(flat_keys)} keys; "
          f"the rest were extrapolated.")


def run_live(inject: bool):
    mapper = KeyMapper()
    if not mapper.load():
        print(
            "No calibration profile found. Run with --calibrate first:\n"
            "    python -m src.main --calibrate"
        )
        sys.exit(1)

    config.INJECT_KEYSTROKES = inject

    with HandTracker() as tracker, SessionLogger() as session_log:
        detector = TapDetector()
        viz = Visualizer()
        cap = open_camera()
        start_time = time.time()
        typed_buffer = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break
                frame = cv2.flip(frame, 1)

                ts_ms = int((time.time() - start_time) * 1000)
                result = tracker.process(frame, ts_ms)
                taps = detector.update(result.fingertips)

                for tap in taps:
                    match = mapper.nearest_key(tap.x, tap.y)
                    char, dist = match if match is not None else (None, None)

                    session_log.log_tap(
                        tap.hand_label, tap.finger_name, tap.x, tap.y, char, dist
                    )

                    if char is None:
                        continue

                    typed_buffer.append(char)
                    typed_buffer[:] = typed_buffer[-40:]
                    print(f"tap -> '{char}'  (dist={dist:.3f}, "
                          f"hand={tap.hand_label}, finger={tap.finger_name})")
                    if inject:
                        keystroke_output.type_character(char)

                hud = [
                    f"hands detected: {result.num_hands_detected}",
                    f"buffer: {''.join(typed_buffer)}",
                    f"keystroke injection: {'ON' if inject else 'OFF (log only)'}",
                    "q = quit",
                ]
                frame = viz.draw(frame, result.fingertips, hud)
                viz.register_taps(taps)
                cv2.imshow("AirKeys - Live", frame)

                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            cap.release()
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
    args = parser.parse_args()

    if args.calibrate:
        run_calibration()
    elif args.run:
        run_live(inject=args.inject)


if __name__ == "__main__":
    main()
