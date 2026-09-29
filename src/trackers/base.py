from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class Fingertip:
    hand_label: str
    finger_name: str
    x: float
    y: float
    z: float
    timestamp: float
    score: float = 1.0


@dataclass
class FrameResult:
    fingertips: List[Fingertip] = field(default_factory=list)
    num_hands_detected: int = 0


class BaseHandTracker(ABC):
    @abstractmethod
    def __init__(self, model_path: Optional[str] = None):
        pass

    @abstractmethod
    def process(self, frame_bgr: Any, timestamp_ms: int) -> FrameResult:
        pass

    @abstractmethod
    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
