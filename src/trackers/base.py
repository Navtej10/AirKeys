from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, List, Optional, Sequence, Tuple

from .. import config


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0
    score: float = 1.0


@dataclass
class Fingertip:
    hand_label: str
    finger_name: str
    x: float
    y: float
    z: float
    timestamp: float
    score: float = 1.0
    mcp_x: Optional[float] = None
    mcp_y: Optional[float] = None
    mcp_z: Optional[float] = None
    pip_x: Optional[float] = None
    pip_y: Optional[float] = None
    pip_z: Optional[float] = None
    wrist_x: Optional[float] = None
    wrist_y: Optional[float] = None
    wrist_z: Optional[float] = None
    hand_scale: Optional[float] = None


@dataclass
class HandSkeleton:
    hand_label: str
    landmarks: List[Landmark]
    wrist: Landmark
    hand_scale: float
    timestamp: float

    def fingertip(self, finger_name: str) -> Landmark:
        return self.landmarks[config.FINGERTIP_IDS[finger_name]]

    def pip(self, finger_name: str) -> Landmark:
        return self.landmarks[config.FINGER_PIP_IDS[finger_name]]

    def mcp(self, finger_name: str) -> Landmark:
        return self.landmarks[config.FINGER_MCP_IDS[finger_name]]


@dataclass
class FrameResult:
    fingertips: List[Fingertip] = field(default_factory=list)
    hands: List[HandSkeleton] = field(default_factory=list)
    num_hands_detected: int = 0


def build_hand_outputs(
    hand_label: str,
    landmarks: Sequence[Landmark],
    timestamp: float,
) -> Tuple[HandSkeleton, List[Fingertip]]:
    """Build a HandSkeleton and enriched Fingertip list from 21 hand landmarks."""
    lm_list = list(landmarks)
    wrist = lm_list[config.WRIST_LANDMARK_ID]
    middle_mcp = lm_list[config.FINGER_MCP_IDS["middle"]]
    raw_scale = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    hand_scale = max(raw_scale, config.MIN_HAND_SCALE)

    skeleton = HandSkeleton(
        hand_label=hand_label,
        landmarks=lm_list,
        wrist=wrist,
        hand_scale=hand_scale,
        timestamp=timestamp,
    )

    fingertips: List[Fingertip] = []
    for finger_name, tip_id in config.FINGERTIP_IDS.items():
        tip = lm_list[tip_id]
        mcp = lm_list[config.FINGER_MCP_IDS[finger_name]]
        pip = lm_list[config.FINGER_PIP_IDS[finger_name]]
        fingertips.append(
            Fingertip(
                hand_label=hand_label,
                finger_name=finger_name,
                x=tip.x,
                y=tip.y,
                z=tip.z,
                timestamp=timestamp,
                score=min(tip.score, mcp.score, wrist.score),
                mcp_x=mcp.x,
                mcp_y=mcp.y,
                mcp_z=mcp.z,
                pip_x=pip.x,
                pip_y=pip.y,
                pip_z=pip.z,
                wrist_x=wrist.x,
                wrist_y=wrist.y,
                wrist_z=wrist.z,
                hand_scale=hand_scale,
            )
        )

    return skeleton, fingertips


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
