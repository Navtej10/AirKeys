"""
Acoustic tap transient detector using the system microphone.

Detects sharp broadband surface-tap impulses on a bare desk using a lightweight
high-pass pre-emphasis filter, adaptive ambient noise-floor tracking, and
crest-factor gating. Degrades gracefully to unavailable (vision-only fallback)
if sounddevice or an input microphone is missing or if background noise exceeds
AUDIO_MAX_NOISE_FLOOR.
"""

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Deque, Optional

import numpy as np

from . import config


@dataclass
class AudioTransient:
    timestamp: float
    rms: float
    snr: float
    crest_factor: float
    consumed: bool = False


class AudioBlockProcessor:
    """Pure-NumPy block analyzer for detecting sharp desk-tap transients."""

    def __init__(
        self,
        preemphasis: float = config.AUDIO_PREEMPHASIS,
        snr_threshold: float = config.AUDIO_SNR_THRESHOLD,
        min_abs_rms: float = config.AUDIO_MIN_ABS_RMS,
        min_crest_factor: float = config.AUDIO_MIN_CREST_FACTOR,
        refractory_s: float = config.AUDIO_REFRACTORY_S,
        warmup_blocks: int = 5,
    ):
        self.preemphasis = preemphasis
        self.snr_threshold = snr_threshold
        self.min_abs_rms = min_abs_rms
        self.min_crest_factor = min_crest_factor
        self.refractory_s = refractory_s
        self.warmup_blocks = warmup_blocks

        self.noise_floor: Optional[float] = None
        self._blocks_seen = 0
        self._prev_sample = 0.0
        self._last_trigger_time = -float("inf")

    def process_block(
        self, samples: np.ndarray, timestamp: float
    ) -> Optional[AudioTransient]:
        """Analyze one mono float32/float64 PCM block; return AudioTransient on onset."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return None

        hp = np.empty_like(x)
        hp[0] = x[0] - self.preemphasis * self._prev_sample
        if x.size > 1:
            hp[1:] = x[1:] - self.preemphasis * x[:-1]
        self._prev_sample = float(x[-1])

        rms_hp = float(np.sqrt(np.mean(hp * hp)))
        peak_hp = float(np.max(np.abs(hp)))
        crest = peak_hp / max(rms_hp, 1e-9)

        if self.noise_floor is None:
            self.noise_floor = rms_hp
        self._blocks_seen += 1

        if self._blocks_seen <= self.warmup_blocks:
            self.noise_floor = 0.7 * self.noise_floor + 0.3 * rms_hp
            return None

        threshold = max(self.min_abs_rms, self.noise_floor * self.snr_threshold)
        is_transient = (
            rms_hp > threshold
            and crest >= self.min_crest_factor
            and (timestamp - self._last_trigger_time) >= self.refractory_s
        )

        if is_transient:
            snr = rms_hp / max(self.noise_floor, 1e-9)
            self._last_trigger_time = timestamp
            return AudioTransient(
                timestamp=timestamp,
                rms=rms_hp,
                snr=snr,
                crest_factor=crest,
            )

        # Adapt ambient floor on non-transient blocks so sustained room noise
        # lifts the floor (and triggers noisy fallback) without letting
        # isolated tap transients corrupt it.
        alpha = 0.08 if rms_hp <= self.noise_floor * 2.5 else 0.05
        self.noise_floor = (1.0 - alpha) * self.noise_floor + alpha * rms_hp

        return None


class AudioTapMonitor:
    """
    Thread-safe live microphone monitor buffering recent AudioTransients.

    Supports synthetic injection via `push_pcm_block()` for deterministic tests.
    """

    def __init__(
        self,
        enabled: bool = config.AUDIO_ENABLED,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        block_size: int = config.AUDIO_BLOCK_SIZE,
        max_noise_floor: float = config.AUDIO_MAX_NOISE_FLOOR,
        processor: Optional[AudioBlockProcessor] = None,
    ):
        self.enabled = enabled
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.max_noise_floor = max_noise_floor
        self._processor = processor or AudioBlockProcessor()

        self._lock = threading.Lock()
        self._transients: Deque[AudioTransient] = deque(maxlen=256)
        self._stream = None
        self.available = False
        self.status_reason = "disabled" if not enabled else "not started"

    def start(self) -> bool:
        """Attempt to open the default microphone stream. Returns True if active."""
        if not self.enabled:
            self.available = False
            self.status_reason = "disabled"
            return False

        try:
            import sounddevice as sd
        except ImportError:
            self.available = False
            self.status_reason = "sounddevice not installed"
            return False

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            self.available = True
            self.status_reason = "active"
            return True
        except Exception as exc:
            self._stream = None
            self.available = False
            self.status_reason = f"mic unavailable ({exc})"
            return False

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None
        self.available = False

    def _audio_callback(self, indata, frames, time_info, status):
        now = time.time()
        self.push_pcm_block(indata[:, 0], timestamp=now)

    def push_pcm_block(
        self, samples: np.ndarray, timestamp: Optional[float] = None
    ) -> Optional[AudioTransient]:
        """Process a PCM block and store any detected transient."""
        ts = time.time() if timestamp is None else timestamp
        with self._lock:
            transient = self._processor.process_block(samples, ts)
            if transient is not None:
                self._transients.append(transient)
            return transient

    def is_usable(self) -> bool:
        """True when mic stream (or test monitor) is active and noise floor is low."""
        if not self.enabled or not self.available:
            return False
        with self._lock:
            floor = self._processor.noise_floor
            if floor is not None and floor > self.max_noise_floor:
                return False
        return True

    def status_label(self) -> str:
        if not self.enabled:
            return "OFF (vision-only)"
        if not self.available:
            return f"FALLBACK ({self.status_reason})"
        if not self.is_usable():
            return "FALLBACK (noisy environment)"
        return "ON (Vision+Audio)"

    def consume_matching_transient(
        self,
        target_time: float,
        window_before_s: float = config.AUDIO_MATCH_WINDOW_BEFORE_S,
        window_after_s: float = config.AUDIO_MATCH_WINDOW_AFTER_S,
    ) -> Optional[AudioTransient]:
        """
        Find and consume the strongest unconsumed transient inside
        [target_time - window_before_s, target_time + window_after_s].
        """
        t_min = target_time - window_before_s
        t_max = target_time + window_after_s

        with self._lock:
            matches = [
                tr
                for tr in self._transients
                if not tr.consumed and t_min <= tr.timestamp <= t_max
            ]
            if not matches:
                return None
            best = max(matches, key=lambda tr: (tr.snr, -abs(tr.timestamp - target_time)))
            best.consumed = True
            return best

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
