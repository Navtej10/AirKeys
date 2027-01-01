import math
from typing import Dict, List

import numpy as np

from src import config
from src.audio_tap import AudioBlockProcessor, AudioTapMonitor
from src.tap_detector import TapDetector
from src.trackers import FrameResult, Landmark, build_hand_outputs


FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]


def _quiet_block(n: int = 512, amp: float = 0.001, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, amp, size=n)).astype(np.float32)


def _tap_impulse_block(n: int = 512, peak: float = 0.25) -> np.ndarray:
    block = _quiet_block(n=n, amp=0.001, seed=42)
    # Sharp 2ms desk click envelope near center of the block.
    t = np.arange(40, dtype=np.float32)
    impulse = peak * np.exp(-t / 8.0) * np.sin(2.0 * np.pi * t / 4.0)
    block[200:240] += impulse
    return block


def _make_hand_frame(t: float, dy_index: float) -> FrameResult:
    hand_scale = 0.16
    wrist_xy = (0.5, 0.8)
    lms = [Landmark(x=wrist_xy[0], y=wrist_xy[1], z=0.0, score=0.95) for _ in range(21)]
    base_offsets = {
        "thumb": (-0.06, -0.05),
        "index": (-0.03, -hand_scale),
        "middle": (0.0, -hand_scale),
        "ring": (0.03, -hand_scale),
        "pinky": (0.06, -hand_scale * 0.9),
    }
    for finger in FINGER_ORDER:
        dx, dy = base_offsets[finger]
        mx, my = wrist_xy[0] + dx, wrist_xy[1] + dy
        offset = dy_index if finger == "index" else 0.0
        lms[config.FINGER_MCP_IDS[finger]] = Landmark(x=mx, y=my, z=0.0, score=0.95)
        lms[config.FINGER_PIP_IDS[finger]] = Landmark(x=mx, y=my - hand_scale * 0.3, z=0.0, score=0.95)
        lms[config.FINGERTIP_IDS[finger]] = Landmark(x=mx, y=my - hand_scale * 0.6 + offset, z=0.0, score=0.95)

    skeleton, fingertips = build_hand_outputs("Right", lms, timestamp=t)
    return FrameResult(fingertips=fingertips, hands=[skeleton], num_hands_detected=1)


def test_audio_processor_ignores_low_freq_hum_and_detects_sharp_impulse():
    proc = AudioBlockProcessor(warmup_blocks=5)
    for i in range(5):
        assert proc.process_block(_quiet_block(seed=i), timestamp=i * 0.012) is None

    # Steady 60 Hz hum has high-pass attenuation and low crest factor -> no trigger.
    t = np.arange(512, dtype=np.float32) / 44100.0
    hum = 0.04 * np.sin(2.0 * np.pi * 60.0 * t)
    assert proc.process_block(hum, timestamp=0.10) is None

    # Sharp broadband impulse triggers a transient.
    tr = proc.process_block(_tap_impulse_block(), timestamp=0.20)
    assert tr is not None
    assert tr.snr > config.AUDIO_SNR_THRESHOLD
    assert tr.crest_factor >= config.AUDIO_MIN_CREST_FACTOR

    # Ringing within refractory window does not double-trigger.
    assert proc.process_block(_tap_impulse_block(peak=0.18), timestamp=0.22) is None


def test_audio_monitor_consumes_transient_once_and_falls_back_when_noisy():
    monitor = AudioTapMonitor(enabled=True, max_noise_floor=0.02)
    monitor.available = True  # simulate open stream for synthetic injection

    for i in range(6):
        monitor.push_pcm_block(_quiet_block(seed=i), timestamp=i * 0.012)
    assert monitor.is_usable()

    tr = monitor.push_pcm_block(_tap_impulse_block(), timestamp=1.00)
    assert tr is not None

    matched = monitor.consume_matching_transient(target_time=1.02)
    assert matched is tr
    # Already consumed -> cannot confirm a second tap.
    assert monitor.consume_matching_transient(target_time=1.02) is None

    # Sustained loud broadband noise pushes noise_floor above max_noise_floor -> fallback.
    rng = np.random.default_rng(99)
    for i in range(60):
        loud = rng.normal(0.0, 0.04, size=512).astype(np.float32)
        monitor.push_pcm_block(loud, timestamp=2.0 + i * 0.02)
    assert not monitor.is_usable()
    assert "noisy" in monitor.status_label()


def test_audio_monitor_graceful_fallback_when_disabled():
    monitor = AudioTapMonitor(enabled=False)
    assert monitor.start() is False
    assert not monitor.is_usable()
    assert monitor.status_label() == "OFF (vision-only)"


def test_tap_detector_fusion_confirms_with_audio_and_rejects_hover_without_audio():
    # Moderate relative tap: peak_down_vy ~ 1.65 (above fusion thresh 1.35, below override 2.43).
    dys = [0.00, 0.00, 0.009, 0.018, 0.018, 0.018, 0.008, 0.00]
    times = [1.00 + i * 0.033 for i in range(len(dys))]

    # Case A: Hover dip with NO audio transient -> rejected.
    monitor_quiet = AudioTapMonitor(enabled=True)
    monitor_quiet.available = True
    for i in range(6):
        monitor_quiet.push_pcm_block(_quiet_block(seed=i), timestamp=0.1 * i)

    detector_no_click = TapDetector(audio_monitor=monitor_quiet)
    events_hover = []
    for t, dy in zip(times, dys):
        events_hover.extend(detector_no_click.update(_make_hand_frame(t, dy)))
    assert events_hover == []

    # Case B: Same moderate motion WITH matching acoustic transient near contact (t=1.132) -> confirmed!
    monitor_click = AudioTapMonitor(enabled=True)
    monitor_click.available = True
    for i in range(6):
        monitor_click.push_pcm_block(_quiet_block(seed=i), timestamp=0.1 * i)
    assert monitor_click.push_pcm_block(_tap_impulse_block(), timestamp=1.13) is not None

    detector_fused = TapDetector(audio_monitor=monitor_click)
    events_fused = []
    for t, dy in zip(times, dys):
        events_fused.extend(detector_fused.update(_make_hand_frame(t, dy)))

    assert len(events_fused) == 1
    assert events_fused[0].audio_confirmed is True
    assert events_fused[0].fusion_mode == "vision+audio"


def test_tap_detector_strong_silent_tap_uses_vision_override():
    monitor = AudioTapMonitor(enabled=True)
    monitor.available = True
    for i in range(6):
        monitor.push_pcm_block(_quiet_block(seed=i), timestamp=0.1 * i)

    detector = TapDetector(audio_monitor=monitor)
    # Strong downward spike (~4.5 hand-scales/s) triggers vision_override even without audio.
    dys = [0.00, 0.00, 0.03, 0.06, 0.06, 0.06, 0.025, 0.00]
    events = []
    for i, dy in enumerate(dys):
        events.extend(detector.update(_make_hand_frame(1.0 + i * 0.033, dy)))

    assert len(events) == 1
    assert events[0].audio_confirmed is False
    assert events[0].fusion_mode == "vision_override"
