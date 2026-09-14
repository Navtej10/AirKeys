"""
On-screen overlay keyboard for Mode 2 (hover + pinch-click).

Unlike key_mapper.py (which fits a per-user calibration grid to an
invisible desk), this keyboard lives at FIXED normalized coordinates on
screen -- there's nothing to calibrate. You watch the webcam window, see
the keyboard drawn on top of your live hand, and move your hand until your
pointer fingertip is over the key you want.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config


@dataclass
class OverlayKey:
    char: str          # the character/action this key produces
    label: str         # what's drawn on the key (may differ from char, e.g. "SPACE")
    x0: float           # normalized rect bounds
    y0: float
    x1: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


class OverlayKeyboard:
    def __init__(self):
        self.keys: List[OverlayKey] = []
        self._build_layout()

    def _build_layout(self):
        rows = list(config.QWERTY_ROWS)  # 4 rows of characters
        extra_row = config.OVERLAY_EXTRA_ROW  # 1 row of special keys

        total_rows = len(rows) + 1
        area_h = config.OVERLAY_BOTTOM - config.OVERLAY_TOP
        row_h = area_h / total_rows

        for row_idx, row in enumerate(rows):
            self._add_row(row, row_idx, row_h, is_extra=False)

        self._add_row(extra_row, len(rows), row_h, is_extra=True)

    def _add_row(self, row_chars: List[str], row_idx: int, row_h: float, is_extra: bool):
        gap = config.OVERLAY_KEY_GAP
        area_w = config.OVERLAY_RIGHT - config.OVERLAY_LEFT
        n = len(row_chars)
        key_w = (area_w - gap * (n - 1)) / n

        y0 = config.OVERLAY_TOP + row_idx * row_h
        y1 = y0 + row_h - gap

        for col_idx, char in enumerate(row_chars):
            x0 = config.OVERLAY_LEFT + col_idx * (key_w + gap)
            x1 = x0 + key_w
            label = char.upper() if len(char) == 1 else char
            self.keys.append(OverlayKey(char=char, label=label, x0=x0, y0=y0, x1=x1, y1=y1))

    def hit_test(self, x: float, y: float) -> Optional[OverlayKey]:
        for key in self.keys:
            if key.contains(x, y):
                return key
        return None

    def draw(self, frame: np.ndarray, hovered_key: Optional[OverlayKey] = None,
              flash_key: Optional[OverlayKey] = None) -> np.ndarray:
        h, w = frame.shape[:2]
        overlay = frame.copy()

        for key in self.keys:
            px0, py0 = int(key.x0 * w), int(key.y0 * h)
            px1, py1 = int(key.x1 * w), int(key.y1 * h)

            if flash_key is key:
                color = (0, 200, 0)       # green flash on click
            elif hovered_key is key:
                color = (0, 165, 255)     # orange while hovered
            else:
                color = (80, 80, 80)      # neutral resting color

            cv2.rectangle(overlay, (px0, py0), (px1, py1), color, -1)
            cv2.rectangle(overlay, (px0, py0), (px1, py1), (200, 200, 200), 1)

            font_scale = 0.45 if len(key.label) <= 2 else 0.35
            text_size = cv2.getTextSize(key.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            tx = px0 + (px1 - px0 - text_size[0]) // 2
            ty = py0 + (py1 - py0 + text_size[1]) // 2
            cv2.putText(overlay, key.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Semi-transparent blend so the user's own hand stays visible through the keys.
        alpha = 0.55
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
        return frame
