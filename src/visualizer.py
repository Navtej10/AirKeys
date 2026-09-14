"""
Debug visualization only -- draws fingertip dots, tap flash markers, and a
text HUD onto the frame so you can *see* what the tracker/detector are doing
while you tune thresholds.

This overlay is a development aid, not part of the "no visual guide" product
experience -- the eventual real system shows nothing on the surface itself.
"""

import time
from typing import List, Tuple

import cv2

from .hand_tracker import Fingertip
from .tap_detector import TapEvent

_TAP_FLASH_DURATION_S = 0.25


class Visualizer:
    def __init__(self):
        self._recent_taps: List[Tuple[TapEvent, float]] = []  # (event, seen_at)

    def register_taps(self, taps: List[TapEvent]):
        now = time.time()
        for t in taps:
            self._recent_taps.append((t, now))

    def draw(self, frame, fingertips: List[Fingertip], hud_lines: List[str], mapped_chars=None):
        h, w = frame.shape[:2]

        # Fingertip dots
        for tip in fingertips:
            px, py = int(tip.x * w), int(tip.y * h)
            color = (0, 255, 0) if tip.finger_name == "index" else (0, 200, 255)
            cv2.circle(frame, (px, py), 6, color, -1)
            cv2.putText(
                frame, tip.finger_name[:3], (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
            )

        # Tap flashes (fade out after _TAP_FLASH_DURATION_S)
        now = time.time()
        still_recent = []
        for event, seen_at in self._recent_taps:
            age = now - seen_at
            if age > _TAP_FLASH_DURATION_S:
                continue
            still_recent.append((event, seen_at))
            px, py = int(event.x * w), int(event.y * h)
            radius = int(10 + 40 * (age / _TAP_FLASH_DURATION_S))
            cv2.circle(frame, (px, py), radius, (0, 0, 255), 2)
        self._recent_taps = still_recent

        # HUD text
        y0 = 24
        for i, line in enumerate(hud_lines):
            cv2.putText(
                frame, line, (12, y0 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return frame
