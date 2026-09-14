"""
Click-gesture detection for the on-screen overlay mode.

This is the Mode-2 equivalent of tap_detector.py -- but the underlying
gesture is completely different, so it's a separate module rather than a
new branch bolted onto TapDetector's surface-tap state machine.

Two interchangeable strategies (config.CLICK_MODE selects one):

  "pinch" -- bring your pointer finger (default: index) and pinch finger
             (default: thumb) together, like a real pinch-to-select gesture
             (the same basic gesture Apple Vision Pro and similar systems
             use). Uses hysteresis (separate close/open thresholds) so a
             single pinch doesn't fire multiple times while fingers hover
             near the boundary distance.

  "dwell" -- hold your pointer finger still over a key for DWELL_TIME_S.
             No pinch needed, but slower and more prone to accidental
             clicks while passing over a key en route to another.
"""

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional

from . import config
from .hand_tracker import Fingertip


class ClickEvent:
    def __init__(self, hand_label: str, x: float, y: float, timestamp: float):
        self.hand_label = hand_label
        self.x = x  # pointer fingertip position at moment of click
        self.y = y
        self.timestamp = timestamp


class _PinchState(Enum):
    OPEN = auto()      # fingers apart, armed and ready to detect a pinch
    CLOSED = auto()     # fingers together, click already fired, waiting to re-arm


class PinchClickDetector:
    def __init__(self):
        self._state: Dict[str, _PinchState] = {}
        self._last_click_time: Dict[str, float] = {}

    def update(self, fingertips_by_hand: Dict[str, Dict[str, Fingertip]]) -> List[ClickEvent]:
        events = []
        now = time.time()

        for hand_label, tips in fingertips_by_hand.items():
            pointer = tips.get(config.POINTER_FINGER)
            pinch = tips.get(config.PINCH_FINGER)
            if pointer is None or pinch is None:
                continue

            dist = ((pointer.x - pinch.x) ** 2 + (pointer.y - pinch.y) ** 2) ** 0.5
            state = self._state.get(hand_label, _PinchState.OPEN)

            if state == _PinchState.OPEN and dist < config.PINCH_CLOSE_DIST:
                last = self._last_click_time.get(hand_label, 0.0)
                if now - last >= config.CLICK_REFRACTORY_S:
                    events.append(ClickEvent(hand_label, pointer.x, pointer.y, now))
                    self._last_click_time[hand_label] = now
                self._state[hand_label] = _PinchState.CLOSED

            elif state == _PinchState.CLOSED and dist > config.PINCH_OPEN_DIST:
                self._state[hand_label] = _PinchState.OPEN

        return events


@dataclass
class _DwellTracker:
    key_char: Optional[str] = None
    entered_at: float = 0.0
    fired: bool = False


class DwellClickDetector:
    def __init__(self):
        self._trackers: Dict[str, _DwellTracker] = {}

    def update(self, fingertips_by_hand: Dict[str, Dict[str, Fingertip]],
                hovered_char_by_hand: Dict[str, Optional[str]]) -> List[ClickEvent]:
        events = []
        now = time.time()

        for hand_label, tips in fingertips_by_hand.items():
            pointer = tips.get(config.POINTER_FINGER)
            if pointer is None:
                continue

            hovered_char = hovered_char_by_hand.get(hand_label)
            tracker = self._trackers.setdefault(hand_label, _DwellTracker())

            if hovered_char != tracker.key_char:
                tracker.key_char = hovered_char
                tracker.entered_at = now
                tracker.fired = False
                continue

            if hovered_char is None or tracker.fired:
                continue

            if now - tracker.entered_at >= config.DWELL_TIME_S:
                events.append(ClickEvent(hand_label, pointer.x, pointer.y, now))
                tracker.fired = True

        return events


def group_fingertips_by_hand(fingertips: List[Fingertip]) -> Dict[str, Dict[str, Fingertip]]:
    """Reshapes the flat per-frame fingertip list into {hand_label: {finger_name: tip}}."""
    grouped: Dict[str, Dict[str, Fingertip]] = {}
    for tip in fingertips:
        grouped.setdefault(tip.hand_label, {})[tip.finger_name] = tip
    return grouped


def make_click_detector():
    if config.CLICK_MODE == "dwell":
        return DwellClickDetector()
    return PinchClickDetector()
