"""
Velocity-signature tap detector.

Core idea (see project notes): a real "tap" on a surface with no physical
key has a characteristic 3-phase vertical-velocity signature:

    1. DOWN SPIKE   - y-velocity increases sharply (finger descending fast)
    2. STOP         - velocity magnitude collapses near zero (hits surface)
    3. REBOUND      - y-velocity goes negative (finger lifts back up)

We track this as a small per-fingertip state machine. A tap fires only when
all three phases are observed within TAP_MAX_DURATION_S of each other.

This is a *heuristic* first pass, not a robust final design -- expect a lot
of false positives/negatives until tuned to your camera + lighting + surface.
The whole point of the webcam-only prototype is to find out how bad that
is in practice before investing in additional sensors (piezo/IR).
"""

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

from . import config
from .hand_tracker import Fingertip


class _Phase(Enum):
    IDLE = auto()
    DOWN_SPIKE_SEEN = auto()
    STOP_SEEN = auto()


@dataclass
class TapEvent:
    hand_label: str
    finger_name: str
    x: float
    y: float
    timestamp: float


class _FingertipState:
    """Per-fingertip rolling history + tap state machine."""

    def __init__(self):
        self.history = deque(maxlen=max(config.VELOCITY_SMOOTHING_WINDOW, 2))
        self.phase = _Phase.IDLE
        self.phase_entered_at = 0.0
        self.last_tap_time = 0.0

    def push(self, x: float, y: float, t: float) -> Optional[float]:
        """Add a sample, return smoothed y-velocity (units/sec) or None."""
        self.history.append((x, y, t))
        if len(self.history) < 2:
            return None

        # Simple smoothed velocity: compare oldest vs newest sample in window.
        x0, y0, t0 = self.history[0]
        x1, y1, t1 = self.history[-1]
        dt = t1 - t0
        if dt <= 0:
            return None
        return (y1 - y0) / dt


class TapDetector:
    def __init__(self):
        self._states: Dict[Tuple[str, str], _FingertipState] = {}

    def _get_state(self, key: Tuple[str, str]) -> _FingertipState:
        if key not in self._states:
            self._states[key] = _FingertipState()
        return self._states[key]

    def update(self, fingertips: List[Fingertip]) -> List[TapEvent]:
        """
        Feed one frame's worth of fingertips in. Returns any tap events
        that fired as a result of this frame.
        """
        events: List[TapEvent] = []
        now = time.time()

        for tip in fingertips:
            key = (tip.hand_label, tip.finger_name)
            state = self._get_state(key)
            vy = state.push(tip.x, tip.y, tip.timestamp)
            if vy is None:
                continue

            event = self._advance_state_machine(state, key, tip, vy, now)
            if event is not None:
                events.append(event)

        return events

    def _advance_state_machine(
        self,
        state: _FingertipState,
        key: Tuple[str, str],
        tip: Fingertip,
        vy: float,
        now: float,
    ) -> Optional[TapEvent]:
        hand_label, finger_name = key

        # Refractory period: ignore everything for a bit after a fired tap.
        if now - state.last_tap_time < config.TAP_REFRACTORY_PERIOD_S:
            return None

        if state.phase == _Phase.IDLE:
            if vy > config.TAP_DOWN_VELOCITY_THRESHOLD:
                state.phase = _Phase.DOWN_SPIKE_SEEN
                state.phase_entered_at = now

        elif state.phase == _Phase.DOWN_SPIKE_SEEN:
            if now - state.phase_entered_at > config.TAP_MAX_DURATION_S:
                state.phase = _Phase.IDLE
            elif abs(vy) < config.TAP_STOP_VELOCITY_THRESHOLD:
                state.phase = _Phase.STOP_SEEN
                state.phase_entered_at = now

        elif state.phase == _Phase.STOP_SEEN:
            if now - state.phase_entered_at > config.TAP_MAX_DURATION_S:
                state.phase = _Phase.IDLE
            elif vy < config.TAP_REBOUND_VELOCITY_THRESHOLD:
                state.phase = _Phase.IDLE
                state.last_tap_time = now
                return TapEvent(
                    hand_label=hand_label,
                    finger_name=finger_name,
                    x=tip.x,
                    y=tip.y,
                    timestamp=tip.timestamp,
                )

        return None
