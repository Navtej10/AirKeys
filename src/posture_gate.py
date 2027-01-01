"""
Two-hand typing-posture safety gate and optional global pause hotkey.

Prevents accidental OS keystroke injection when the user removes a hand from
the desk zone (e.g., reaching for a mouse or mug) or pauses AirKeys manually.
"""

from typing import Optional

from . import config
from .key_mapper import KeyMapper
from .trackers.base import FrameResult, HandSkeleton


class PostureGate:
    """Tracks whether hands are in an active typing posture inside the key zone."""

    def __init__(
        self,
        enabled: bool = config.POSTURE_GATE_ENABLED,
        margin_pitches: float = config.POSTURE_ZONE_MARGIN_PITCHES,
        activate_frames: int = config.POSTURE_ACTIVATE_FRAMES,
        grace_seconds: float = config.POSTURE_GRACE_S,
    ):
        self.enabled = enabled
        self.margin_pitches = margin_pitches
        self.activate_frames = activate_frames
        self.grace_seconds = grace_seconds

        self.manual_paused = False
        self._active = False
        self._valid_streak = 0
        self._last_valid_time: float = -float("inf")
        self._reason = "need 2 hands"

    @property
    def is_active(self) -> bool:
        if self.manual_paused:
            return False
        if not self.enabled:
            return True
        return self._active

    def toggle_manual_pause(self) -> bool:
        self.manual_paused = not self.manual_paused
        if self.manual_paused:
            self._active = False
            self._valid_streak = 0
        return self.manual_paused

    def status_label(self) -> str:
        if self.manual_paused:
            return "PAUSED (manual)"
        if not self.enabled:
            return "ACTIVE (gate off)"
        if self._active:
            return "ACTIVE"
        return f"PAUSED ({self._reason})"

    def _hand_in_typing_zone(self, hand: HandSkeleton, mapper: KeyMapper) -> bool:
        if not mapper.key_centers:
            return True

        xs = [kc.x for kc in mapper.key_centers]
        ys = [kc.y for kc in mapper.key_centers]
        margin = self.margin_pitches * max(mapper.key_pitch, 0.02)
        min_x, max_x = min(xs) - margin, max(xs) + margin
        min_y, max_y = min(ys) - margin, max(ys) + margin

        if hand.wrist.score < config.MIN_LANDMARK_SCORE:
            return False

        in_box = 0
        valid_tips = 0
        avg_tip_y = 0.0
        for finger_name in config.FINGERTIP_IDS:
            tip = hand.fingertip(finger_name)
            if tip.score < config.MIN_LANDMARK_SCORE:
                continue
            valid_tips += 1
            avg_tip_y += tip.y
            if min_x <= tip.x <= max_x and min_y <= tip.y <= max_y:
                in_box += 1

        if valid_tips < 3 or in_box < 3:
            return False

        avg_tip_y /= valid_tips
        # Guard against upside-down/away-pointing hand gestures.
        if avg_tip_y > hand.wrist.y + 0.45 * hand.hand_scale:
            return False
        return True

    def update(self, result: FrameResult, mapper: KeyMapper, timestamp: float) -> bool:
        """Update gate state for one frame; returns True if injection is active."""
        if self.manual_paused:
            self._active = False
            self._valid_streak = 0
            self._reason = "manual"
            return False

        if not self.enabled:
            self._active = True
            return True

        by_hand = {
            h.hand_label: h for h in result.hands if h.hand_label in {"Left", "Right"}
        }
        if "Left" not in by_hand or "Right" not in by_hand:
            self._valid_streak = 0
            if self._active and (timestamp - self._last_valid_time) <= self.grace_seconds:
                return True
            self._active = False
            self._reason = "need 2 hands"
            return False

        left = by_hand["Left"]
        right = by_hand["Right"]

        if left.wrist.x >= right.wrist.x:
            self._valid_streak = 0
            self._active = False
            self._reason = "hands crossed"
            return False

        if not (
            self._hand_in_typing_zone(left, mapper)
            and self._hand_in_typing_zone(right, mapper)
        ):
            self._valid_streak = 0
            self._active = False
            self._reason = "out of zone"
            return False

        self._last_valid_time = timestamp
        self._valid_streak += 1
        if self._valid_streak >= self.activate_frames:
            self._active = True
            self._reason = "ok"
        return self._active


class GlobalPauseHotkey:
    """Optional global hotkey listener to toggle PostureGate pause from any window."""

    def __init__(self, hotkey: str, on_toggle):
        self.hotkey = hotkey
        self.on_toggle = on_toggle
        self._listener = None

    def start(self) -> bool:
        try:
            from pynput import keyboard

            self._listener = keyboard.GlobalHotKeys({self.hotkey: self.on_toggle})
            self._listener.start()
            return True
        except Exception:
            self._listener = None
            return False

    def stop(self):
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            finally:
                self._listener = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
