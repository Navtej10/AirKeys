"""
AirKeys Mode 2 -- on-screen overlay keyboard.

Unlike src/main.py (which assumes a downward-facing camera watching a bare
desk, and needs a per-user calibration pass), this mode works with your
laptop's normal, forward-facing, upright webcam. A QWERTY keyboard is drawn
directly on the live camera feed at fixed positions; you "type" by moving
your pointer fingertip over a key and pinching (or dwelling, per
config.CLICK_MODE) to select it. No calibration step -- just run it.

Usage:
    python -m src.overlay_main                # log detected keys only
    python -m src.overlay_main --inject        # also send real OS keystrokes

Press 'q' to quit.
"""

import argparse
import time

import cv2

from . import config
from .hand_tracker import HandTracker
from .overlay_keyboard import OverlayKeyboard
from .gesture_detector import make_click_detector, group_fingertips_by_hand, DwellClickDetector
from .session_logger import SessionLogger
from . import keystroke_output


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera index {config.CAMERA_INDEX}. "
            f"Check config.CAMERA_INDEX and that no other app is using it."
        )
    return cap


def apply_char_to_buffer(buffer: list, char: str):
    if char == "BACKSPACE":
        if buffer:
            buffer.pop()
    elif char == "SPACE":
        buffer.append(" ")
    elif char == "ENTER":
        buffer.append("\n")
    else:
        buffer.append(char)


def main():
    parser = argparse.ArgumentParser(description="AirKeys Mode 2: on-screen overlay keyboard")
    parser.add_argument(
        "--inject", action="store_true",
        help="actually send detected keys as OS keystrokes (default: log only)",
    )
    args = parser.parse_args()
    config.INJECT_KEYSTROKES = args.inject

    keyboard = OverlayKeyboard()
    click_detector = make_click_detector()
    is_dwell = isinstance(click_detector, DwellClickDetector)

    with HandTracker() as tracker, SessionLogger() as session_log:
        cap = open_camera()
        start_time = time.time()
        typed_buffer = []
        last_flash = {"key": None, "at": 0.0}

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break
                frame = cv2.flip(frame, 1)

                ts_ms = int((time.time() - start_time) * 1000)
                result = tracker.process(frame, ts_ms)
                by_hand = group_fingertips_by_hand(result.fingertips)

                # Determine what each hand's pointer finger is currently hovering.
                hovered_key_by_hand = {}
                pointer_px_by_hand = {}
                for hand_label, tips in by_hand.items():
                    pointer = tips.get(config.POINTER_FINGER)
                    if pointer is None:
                        continue
                    key = keyboard.hit_test(pointer.x, pointer.y)
                    hovered_key_by_hand[hand_label] = key
                    pointer_px_by_hand[hand_label] = (pointer.x, pointer.y)

                # Fire click events (pinch or dwell, per config.CLICK_MODE).
                if is_dwell:
                    hovered_char_by_hand = {
                        h: (k.char if k else None) for h, k in hovered_key_by_hand.items()
                    }
                    clicks = click_detector.update(by_hand, hovered_char_by_hand)
                else:
                    clicks = click_detector.update(by_hand)

                flash_key = None
                for click in clicks:
                    key = keyboard.hit_test(click.x, click.y)
                    char = key.char if key else None

                    session_log.log_tap(
                        click.hand_label, config.POINTER_FINGER, click.x, click.y, char, None
                    )

                    if char is None:
                        continue

                    apply_char_to_buffer(typed_buffer, char)
                    typed_buffer[:] = typed_buffer[-60:]
                    print(f"click -> '{char}'  (hand={click.hand_label})")
                    keystroke_output.type_character(char)

                    flash_key = key
                    last_flash = {"key": key, "at": time.time()}

                if last_flash["key"] is not None and time.time() - last_flash["at"] < 0.15:
                    flash_key = last_flash["key"]

                # Draw the keyboard, highlighting whichever key any hand is hovering.
                any_hovered = next((k for k in hovered_key_by_hand.values() if k), None)
                frame = keyboard.draw(frame, hovered_key=any_hovered, flash_key=flash_key)

                # Draw pointer fingertip dots on top so they're visible over the keys.
                h, w = frame.shape[:2]
                for (x, y) in pointer_px_by_hand.values():
                    cv2.circle(frame, (int(x * w), int(y * h)), 8, (255, 0, 255), -1)

                hud = f"buffer: {''.join(typed_buffer[-40:])!r}   mode={config.CLICK_MODE}   q=quit"
                cv2.putText(frame, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.imshow("AirKeys - Overlay Mode", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
