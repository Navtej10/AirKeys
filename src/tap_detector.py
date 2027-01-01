"""
Finger-relative velocity-signature tap detector with optional Vision-Audio fusion.

A real tap on a flat surface has a characteristic 3-phase vertical-velocity
signature:

    1. DOWN SPIKE   - fingertip moves sharply downward relative to its knuckle
    2. STOP         - relative velocity collapses near zero (surface contact)
    3. REBOUND      - fingertip lifts back upward

To eliminate whole-hand translation false positives and multi-finger bursts:
  - Velocity is measured on (tip.y - mcp.y) / hand_scale when skeleton context
    is available, canceling rigid hand motion and normalizing across camera
    distances (falling back to frame tip.y if only bare Fingertips are given).
  - A wrist-stability gate suppresses tap detection while the hand itself is
    translating rapidly across the desk.
  - Same-hand cross-finger suppression picks at most one winning finger per
    hand within HAND_TAP_SUPPRESSION_S, preventing sympathetic neighbor bursts.
  - When an AudioTapMonitor is active and usable, surface contact timestamps
    are corroborated against acoustic desk-tap transients (with automatic
    vision-only fallback when audio is disabled, unavailable, or noisy, plus a
    high-impulse vision override for silent soft-surface taps).
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import config
from .audio_tap import AudioTapMonitor
from .trackers.base import Fingertip, FrameResult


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
    strength: float = 0.0
    contact_timestamp: Optional[float] = None
    audio_confirmed: bool = False
    fusion_mode: str = "vision_only"


class _WristState:
    """Tracks per-hand wrist speed in hand-scales/second."""

    def __init__(self):
        self.history: deque = deque(maxlen=max(config.VELOCITY_SMOOTHING_WINDOW, 2))

    def update(self, wx: float, wy: float, scale: float, t: float) -> float:
        self.history.append((wx, wy, scale, t))
        if len(self.history) < 2:
            return 0.0
        x0, y0, _, t0 = self.history[0]
        x1, y1, s1, t1 = self.history[-1]
        dt = t1 - t0
        if dt <= 1e-6:
            return 0.0
        dist = math.hypot(x1 - x0, y1 - y0)
        return dist / dt / max(s1, config.MIN_HAND_SCALE)


class _FingertipState:
    """Per-fingertip rolling history and tap state machine."""

    def __init__(self):
        self.history: deque = deque(maxlen=max(config.VELOCITY_SMOOTHING_WINDOW, 2))
        self.phase = _Phase.IDLE
        self.phase_entered_at = -float("inf")
        self.last_tap_time = -float("inf")
        self.peak_down_vy = 0.0
        self.stop_x: Optional[float] = None
        self.stop_y: Optional[float] = None
        self.stop_timestamp: Optional[float] = None
        self.is_relative: Optional[bool] = None

    def reset_phase(self):
        self.phase = _Phase.IDLE
        self.peak_down_vy = 0.0
        self.stop_x = None
        self.stop_y = None
        self.stop_timestamp = None

    def push(self, signal_y: float, t: float, is_relative: bool) -> Optional[float]:
        """Record a sample and return smoothed velocity (units/sec) or None."""
        if self.is_relative is not None and self.is_relative != is_relative:
            self.history.clear()
            self.reset_phase()
        self.is_relative = is_relative

        self.history.append((signal_y, t))
        if len(self.history) < 2:
            return None

        y0, t0 = self.history[0]
        y1, t1 = self.history[-1]
        dt = t1 - t0
        if dt <= 1e-6:
            return None
        return (y1 - y0) / dt


class TapDetector:
    def __init__(self, audio_monitor: Optional[AudioTapMonitor] = None):
        self.audio_monitor = audio_monitor
        self._states: Dict[Tuple[str, str], _FingertipState] = {}
        self._wrist_states: Dict[str, _WristState] = {}
        self._last_hand_tap_time: Dict[str, float] = {}

    def _get_state(self, key: Tuple[str, str]) -> _FingertipState:
        if key not in self._states:
            self._states[key] = _FingertipState()
        return self._states[key]

    def _compute_wrist_motion(self, fingertips: Sequence[Fingertip]) -> Dict[str, bool]:
        """Compute per-hand wrist translation gate once per hand per frame."""
        moving_by_hand: Dict[str, bool] = {}
        seen_hands = set()
        for tip in fingertips:
            if tip.hand_label in seen_hands:
                continue
            if tip.wrist_x is None or tip.wrist_y is None:
                continue
            seen_hands.add(tip.hand_label)
            wrist_state = self._wrist_states.setdefault(tip.hand_label, _WristState())
            scale = tip.hand_scale if tip.hand_scale is not None else config.MIN_HAND_SCALE
            speed = wrist_state.update(tip.wrist_x, tip.wrist_y, scale, tip.timestamp)
            moving_by_hand[tip.hand_label] = speed > config.WRIST_MAX_SPEED_FOR_TAP
        return moving_by_hand

    def update(self, source: Union[FrameResult, Sequence[Fingertip]]) -> List[TapEvent]:
        """
        Feed one frame's worth of FrameResult or Fingertips. Returns confirmed
        TapEvents for this frame after wrist gating, burst suppression, and
        optional acoustic fusion.
        """
        fingertips: Sequence[Fingertip] = (
            source.fingertips if isinstance(source, FrameResult) else source
        )
        audio_usable = self.audio_monitor is not None and self.audio_monitor.is_usable()
        wrist_moving = self._compute_wrist_motion(fingertips)
        candidates_by_hand: Dict[str, List[Tuple[TapEvent, float]]] = {}

        for tip in fingertips:
            key = (tip.hand_label, tip.finger_name)
            state = self._get_state(key)

            if tip.score < config.MIN_LANDMARK_SCORE:
                state.history.clear()
                state.reset_phase()
                continue

            has_skeleton = tip.mcp_y is not None and tip.hand_scale is not None
            if has_skeleton:
                scale = max(tip.hand_scale, config.MIN_HAND_SCALE)
                signal_y = (tip.y - tip.mcp_y) / scale
                down_thresh = (
                    config.TAP_FUSION_REL_DOWN_VELOCITY_THRESHOLD
                    if audio_usable
                    else config.TAP_REL_DOWN_VELOCITY_THRESHOLD
                )
                stop_thresh = config.TAP_REL_STOP_VELOCITY_THRESHOLD
                rebound_thresh = config.TAP_REL_REBOUND_VELOCITY_THRESHOLD
            else:
                signal_y = tip.y
                down_thresh = config.TAP_DOWN_VELOCITY_THRESHOLD
                stop_thresh = config.TAP_STOP_VELOCITY_THRESHOLD
                rebound_thresh = config.TAP_REBOUND_VELOCITY_THRESHOLD

            vy = state.push(signal_y, tip.timestamp, is_relative=has_skeleton)

            if wrist_moving.get(tip.hand_label, False):
                state.reset_phase()
                continue

            if vy is None:
                continue

            event = self._advance_state_machine(
                state=state,
                key=key,
                tip=tip,
                vy=vy,
                down_thresh=down_thresh,
                stop_thresh=stop_thresh,
                rebound_thresh=rebound_thresh,
            )
            if event is not None:
                override_thresh = down_thresh * config.TAP_VISION_OVERRIDE_MULTIPLIER
                candidates_by_hand.setdefault(tip.hand_label, []).append(
                    (event, override_thresh)
                )

        return self._resolve_candidates(candidates_by_hand, audio_usable=audio_usable)

    def _resolve_candidates(
        self,
        candidates_by_hand: Dict[str, List[Tuple[TapEvent, float]]],
        audio_usable: bool,
    ) -> List[TapEvent]:
        """Suppress same-hand bursts and corroborate winning candidates with audio."""
        accepted: List[TapEvent] = []
        for hand_label, hand_entries in candidates_by_hand.items():
            winner, override_thresh = max(hand_entries, key=lambda item: item[0].strength)
            last_t = self._last_hand_tap_time.get(hand_label, -float("inf"))
            if winner.timestamp - last_t < config.HAND_TAP_SUPPRESSION_S:
                continue

            if not audio_usable:
                winner.audio_confirmed = False
                winner.fusion_mode = "vision_only"
                self._last_hand_tap_time[hand_label] = winner.timestamp
                accepted.append(winner)
                continue

            match_time = (
                winner.contact_timestamp
                if winner.contact_timestamp is not None
                else winner.timestamp
            )
            transient = self.audio_monitor.consume_matching_transient(match_time)
            if transient is not None:
                winner.audio_confirmed = True
                winner.fusion_mode = "vision+audio"
                self._last_hand_tap_time[hand_label] = winner.timestamp
                accepted.append(winner)
            elif winner.strength >= override_thresh:
                winner.audio_confirmed = False
                winner.fusion_mode = "vision_override"
                self._last_hand_tap_time[hand_label] = winner.timestamp
                accepted.append(winner)

        return accepted

    def _advance_state_machine(
        self,
        state: _FingertipState,
        key: Tuple[str, str],
        tip: Fingertip,
        vy: float,
        down_thresh: float,
        stop_thresh: float,
        rebound_thresh: float,
    ) -> Optional[TapEvent]:
        hand_label, finger_name = key
        now = tip.timestamp

        if now - state.last_tap_time < config.TAP_REFRACTORY_PERIOD_S:
            return None

        if state.phase == _Phase.IDLE:
            if vy > down_thresh:
                state.phase = _Phase.DOWN_SPIKE_SEEN
                state.phase_entered_at = now
                state.peak_down_vy = vy

        elif state.phase == _Phase.DOWN_SPIKE_SEEN:
            state.peak_down_vy = max(state.peak_down_vy, vy)
            if now - state.phase_entered_at > config.TAP_MAX_DURATION_S:
                state.reset_phase()
            elif abs(vy) < stop_thresh:
                state.phase = _Phase.STOP_SEEN
                state.phase_entered_at = now
                state.stop_x = tip.x
                state.stop_y = tip.y
                state.stop_timestamp = now

        elif state.phase == _Phase.STOP_SEEN:
            if now - state.phase_entered_at > config.TAP_MAX_DURATION_S:
                state.reset_phase()
            elif vy < rebound_thresh:
                strength = state.peak_down_vy
                contact_x = state.stop_x if state.stop_x is not None else tip.x
                contact_y = state.stop_y if state.stop_y is not None else tip.y
                contact_t = state.stop_timestamp if state.stop_timestamp is not None else now
                state.reset_phase()
                state.last_tap_time = now
                return TapEvent(
                    hand_label=hand_label,
                    finger_name=finger_name,
                    x=contact_x,
                    y=contact_y,
                    timestamp=now,
                    strength=strength,
                    contact_timestamp=contact_t,
                )

        return None
