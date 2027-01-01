"""
Thin re-export of the tracker factory so existing imports keep working.
"""

from . import config
from .trackers import (
    BaseHandTracker,
    Fingertip,
    FrameResult,
    HandSkeleton,
    Landmark,
    get_tracker,
)


def HandTracker(model_path: str = None) -> BaseHandTracker:
    return get_tracker(config.TRACKER_BACKEND, model_path)
