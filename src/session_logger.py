"""
Lightweight session logger.

The README asks you to track false-positive/false-negative/adjacent-key-
confusion rates while testing -- this module makes that possible by writing
every detected tap to a timestamped CSV, so you can review a session after
the fact (e.g. compare against a known ground-truth string you were trying
to type) instead of relying on memory or console scrollback.

Usage is just:
    logger = SessionLogger()
    logger.log_tap(tap_event, matched_char, distance)
    ...
    logger.close()   # or use as a context manager
"""

import csv
import os
import time
from typing import Optional

from . import config


class SessionLogger:
    def __init__(self, out_dir: Optional[str] = None):
        out_dir = out_dir or os.path.join(config.PROJECT_ROOT, "data", "sessions")
        os.makedirs(out_dir, exist_ok=True)

        filename = f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.path = os.path.join(out_dir, filename)

        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            [
                "timestamp",
                "hand",
                "finger",
                "x",
                "y",
                "matched_char",
                "match_distance",
                "fusion_mode",
                "event_type",
                "decoded_text",
            ]
        )

    def log_tap(
        self,
        hand_label: str,
        finger_name: str,
        x: float,
        y: float,
        matched_char: Optional[str],
        match_distance: Optional[float],
        fusion_mode: str = "",
        event_type: str = "tap",
        decoded_text: str = "",
    ):
        self._writer.writerow([
            f"{time.time():.3f}",
            hand_label,
            finger_name,
            f"{x:.4f}",
            f"{y:.4f}",
            matched_char if matched_char is not None else "",
            f"{match_distance:.4f}" if match_distance is not None else "",
            fusion_mode,
            event_type,
            decoded_text,
        ])
        self._file.flush()  # so a crash mid-session doesn't lose data

    def close(self):
        self._file.close()
        print(f"Session log saved to {self.path}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
