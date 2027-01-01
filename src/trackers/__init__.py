from .base import (
    BaseHandTracker,
    Fingertip,
    FrameResult,
    HandSkeleton,
    Landmark,
    build_hand_outputs,
)


def get_tracker(backend: str, model_path: str = None) -> BaseHandTracker:
    if backend == "rtmpose":
        from .rtmpose_tracker import RTMPoseTracker
        return RTMPoseTracker(model_path=model_path)
    elif backend == "mediapipe":
        from .mediapipe_tracker import MediaPipeTracker
        return MediaPipeTracker(model_path=model_path)
    else:
        raise ValueError(f"Unknown tracker backend: {backend}")
