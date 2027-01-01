"""
Camera source abstraction for AirKeys.

Wraps OpenCV VideoCapture so built-in webcams, external USB cameras, or
network camera streams can be configured uniformly via int index or stream URL.
"""

from typing import Optional, Tuple, Union

import cv2

from . import config


def parse_camera_source(raw: Union[int, str]) -> Union[int, str]:
    """Convert numeric CLI strings like '0' or '1' to int camera indices."""
    if isinstance(raw, int):
        return raw
    stripped = str(raw).strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


class CameraSource:
    """Context-managed video capture with resolution and orientation handling."""

    def __init__(
        self,
        source: Union[int, str] = config.CAMERA_SOURCE,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        fps: int = config.TARGET_FPS,
        flip_mode: str = "mirror",
    ):
        self.source = parse_camera_source(source)
        self.flip_mode = flip_mode
        self._cap = cv2.VideoCapture(self.source)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_FPS, fps)

    def is_opened(self) -> bool:
        return bool(self._cap.isOpened())

    def read(self) -> Tuple[bool, Optional[object]]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        if self.flip_mode == "mirror":
            frame = cv2.flip(frame, 1)
        elif self.flip_mode == "flip_both":
            frame = cv2.flip(frame, -1)
        return True, frame

    def release(self):
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
