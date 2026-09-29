"""
Maps a tap's (x, y) position to a QWERTY character, using a per-user
calibration grid instead of any visual projection.

Calibration flow (see calibration.py / main.py --calibrate):
  1. User is prompted, one key at a time, to tap each key in QWERTY_ROWS
     order on their printed/imagined layout.
  2. We record the (x, y) of each confirmed tap.
  3. We fit a simple grid: average row-height and per-row column spacing,
     anchored at the recorded tap positions. Saved to data/calibration.json.

At runtime, an incoming tap's (x, y) is matched to the nearest calibrated
key center (nearest-neighbor in normalized coordinate space). This is the
simplest possible approach -- it doesn't account for perspective distortion
or hand-size variation across rows, which is a known limitation worth
revisiting once basic tap detection is validated.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import config


@dataclass
class KeyCenter:
    char: str
    x: float
    y: float


class KeyMapper:
    def __init__(self):
        self.key_centers: List[KeyCenter] = []

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def build_from_calibration_taps(self, taps: Dict[str, Tuple[float, float]], is_laptop: bool = False):
        """
        taps: mapping of character -> (x, y) recorded during guided calibration.
        If is_laptop is True, taps must contain the 4 corners in LAPTOP_CALIBRATION_KEYS
        and we build the layout via perspective transform.
        Otherwise, any keys not present fall back to an extrapolated position.
        """
        self.key_centers = []
        
        if is_laptop:
            self._build_laptop_perspective(taps)
            return

        for row_idx, row in enumerate(config.QWERTY_ROWS):
            for col_idx, char in enumerate(row):
                if char in taps:
                    x, y = taps[char]
                else:
                    x, y = self._extrapolate(row_idx, col_idx, taps)
                self.key_centers.append(KeyCenter(char=char, x=x, y=y))

    def _get_logical_pos(self, char: str) -> Optional[Tuple[float, float]]:
        for row_idx, row in enumerate(config.QWERTY_ROWS):
            if char in row:
                col_idx = row.index(char)
                offset_x, offset_y = config.QWERTY_LOGICAL_LAYOUT[row_idx]
                return (offset_x + col_idx, offset_y)
        return None

    def _build_laptop_perspective(self, taps: Dict[str, Tuple[float, float]]):
        """Builds all keys based on the 4 corner calibration taps using homography."""
        req_keys = config.LAPTOP_CALIBRATION_KEYS
        if not all(k in taps for k in req_keys):
            print("Missing some corner keys for laptop perspective calibration!")
            return

        src_pts = []
        dst_pts = []
        for k in req_keys:
            lx, ly = self._get_logical_pos(k)
            src_pts.append([lx, ly])
            dst_pts.append([taps[k][0], taps[k][1]])
            
        src_pts = np.array(src_pts, dtype=np.float32)
        dst_pts = np.array(dst_pts, dtype=np.float32)

        H = cv2.getPerspectiveTransform(src_pts, dst_pts)

        for row_idx, row in enumerate(config.QWERTY_ROWS):
            for col_idx, char in enumerate(row):
                lx, ly = self._get_logical_pos(char)
                pt = np.array([[[lx, ly]]], dtype=np.float32)
                transformed_pt = cv2.perspectiveTransform(pt, H)
                x, y = transformed_pt[0][0]
                self.key_centers.append(KeyCenter(char=char, x=float(x), y=float(y)))


    def _extrapolate(
        self, row_idx: int, col_idx: int, taps: Dict[str, Tuple[float, float]]
    ) -> Tuple[float, float]:
        """Fallback for any key the user didn't explicitly tap during
        calibration (e.g. they skipped a key). Rough grid estimate only."""
        row = config.QWERTY_ROWS[row_idx]
        calibrated_in_row = [
            (i, taps[c]) for i, c in enumerate(row) if c in taps
        ]
        if calibrated_in_row:
            ref_idx, (ref_x, ref_y) = calibrated_in_row[0]
            x = ref_x + (col_idx - ref_idx) * config.DEFAULT_KEY_PITCH_X
            y = ref_y
            return x, y

        # No reference in this row at all -- fall back to a global default
        # grid anchored at frame center. Very rough; recalibrate properly.
        x = 0.5 + (col_idx - len(row) / 2) * config.DEFAULT_KEY_PITCH_X
        y = 0.5 + (row_idx - len(config.QWERTY_ROWS) / 2) * config.DEFAULT_KEY_PITCH_Y
        return x, y

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Optional[str] = None):
        path = path or config.CALIBRATION_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = [
            {"char": kc.char, "x": kc.x, "y": kc.y} for kc in self.key_centers
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: Optional[str] = None) -> bool:
        path = path or config.CALIBRATION_PATH
        if not os.path.exists(path):
            return False
        with open(path) as f:
            data = json.load(f)
        self.key_centers = [KeyCenter(**entry) for entry in data]
        return True

    # ------------------------------------------------------------------
    # Runtime lookup
    # ------------------------------------------------------------------
    def nearest_key(self, x: float, y: float) -> Optional[Tuple[str, float]]:
        """Returns (char, distance) for the closest calibrated key, or None
        if no calibration has been loaded/built yet."""
        if not self.key_centers:
            return None

        best_char = None
        best_dist = float("inf")
        for kc in self.key_centers:
            d = ((kc.x - x) ** 2 + (kc.y - y) ** 2) ** 0.5
            if d < best_dist:
                best_dist = d
                best_char = kc.char
        return best_char, best_dist
