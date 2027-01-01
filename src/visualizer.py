"""
Debug visualization only -- draws fingertip dots, tap flash markers, and a
text HUD onto the frame so you can *see* what the tracker/detector are doing
while you tune thresholds.

This overlay is a development aid, not part of the "no visual guide" product
experience -- the eventual real system shows nothing on the surface itself.
"""

import time
from typing import List, Optional, Sequence, Tuple

import cv2

from . import config
from .hand_tracker import Fingertip, HandSkeleton
from .tap_detector import TapEvent

_TAP_FLASH_DURATION_S = 0.25


class Visualizer:
    def __init__(self):
        self._recent_taps: List[Tuple[TapEvent, float]] = []  # (event, seen_at)

    def register_taps(self, taps: List[TapEvent]):
        now = time.time()
        for t in taps:
            self._recent_taps.append((t, now))

    def _draw_skeletons(self, frame, hands: Sequence[HandSkeleton]):
        h, w = frame.shape[:2]
        for hand in hands:
            wx, wy = int(hand.wrist.x * w), int(hand.wrist.y * h)
            cv2.circle(frame, (wx, wy), 5, (200, 200, 200), -1)
            for finger_name in config.FINGERTIP_IDS:
                mcp = hand.mcp(finger_name)
                pip = hand.pip(finger_name)
                tip = hand.fingertip(finger_name)
                pts = [
                    (wx, wy),
                    (int(mcp.x * w), int(mcp.y * h)),
                    (int(pip.x * w), int(pip.y * h)),
                    (int(tip.x * w), int(tip.y * h)),
                ]
                for a, b in zip(pts, pts[1:]):
                    cv2.line(frame, a, b, (160, 160, 160), 1, cv2.LINE_AA)

    def draw(
        self,
        frame,
        fingertips: List[Fingertip],
        hud_lines: List[str],
        mapped_chars=None,
        hands: Optional[Sequence[HandSkeleton]] = None,
    ):
        h, w = frame.shape[:2]

        if hands:
            self._draw_skeletons(frame, hands)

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
            ring_color = (0, 220, 0) if event.audio_confirmed else (0, 80, 255)
            cv2.circle(frame, (px, py), radius, ring_color, 2)
        self._recent_taps = still_recent

        # HUD text
        y0 = 24
        for i, line in enumerate(hud_lines):
            cv2.putText(
                frame, line, (12, y0 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return frame
