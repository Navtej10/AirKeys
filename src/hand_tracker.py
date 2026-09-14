"""
Thin wrapper around MediaPipe's HandLandmarker (Tasks API).

Note: newer mediapipe releases (0.10+) dropped the old `mp.solutions.hands`
convenience API in favor of the Tasks API used here. If you're following an
older tutorial that uses `mp.solutions.hands`, it will not work with
requirements.txt's pinned mediapipe version -- this file is the replacement.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from . import config


@dataclass
class Fingertip:
    """A single fingertip's position in one frame."""
    hand_label: str      # "Left" or "Right" (as reported by the model)
    finger_name: str      # "thumb", "index", "middle", "ring", "pinky"
    x: float              # normalized [0, 1], left->right
    y: float              # normalized [0, 1], top->bottom
    z: float              # relative depth, roughly camera-distance scaled
    timestamp: float      # time.time() when this frame was captured


@dataclass
class FrameResult:
    fingertips: List[Fingertip] = field(default_factory=list)
    num_hands_detected: int = 0


class HandTracker:
    """
    Wraps MediaPipe HandLandmarker in VIDEO mode and extracts fingertip
    landmarks per frame. Call `process(frame_bgr, timestamp_ms)` per frame.
    """

    def __init__(self, model_path: Optional[str] = None):
        model_path = model_path or config.MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Hand landmark model not found at {model_path}.\n"
                f"Run `python setup_model.py` first to download it."
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=config.NUM_HANDS,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time = time.time()

    def process(self, frame_bgr, timestamp_ms: int) -> FrameResult:
        """
        frame_bgr: a single OpenCV BGR frame (numpy array).
        timestamp_ms: monotonically increasing timestamp in ms (required by
            MediaPipe's VIDEO running mode -- must strictly increase between
            calls or the model will raise).
        """
        import cv2  # local import keeps this module importable without cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        fingertips: List[Fingertip] = []
        now = time.time()

        if result.hand_landmarks:
            for hand_idx, landmarks in enumerate(result.hand_landmarks):
                hand_label = "Unknown"
                if result.handedness and len(result.handedness) > hand_idx:
                    hand_label = result.handedness[hand_idx][0].category_name

                for finger_name, tip_id in config.FINGERTIP_IDS.items():
                    lm = landmarks[tip_id]
                    fingertips.append(
                        Fingertip(
                            hand_label=hand_label,
                            finger_name=finger_name,
                            x=lm.x,
                            y=lm.y,
                            z=lm.z,
                            timestamp=now,
                        )
                    )

        return FrameResult(
            fingertips=fingertips,
            num_hands_detected=len(result.hand_landmarks) if result.hand_landmarks else 0,
        )

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
