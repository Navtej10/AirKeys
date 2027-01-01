"""
Central place for every tunable constant in the prototype.

Nothing here is "correct" out of the box -- tap-detection thresholds in
particular are camera/lighting/surface dependent and are the first things
you should tweak while testing. See README.md for a tuning walkthrough.
"""

import os
from typing import Union

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "hand_landmarker.task")
CALIBRATION_PATH = os.path.join(PROJECT_ROOT, "data", "calibration.json")

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_SOURCE: Union[int, str] = CAMERA_INDEX
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

# ---------------------------------------------------------------------------
# Hand tracking (MediaPipe HandLandmarker / RTMPose)
# ---------------------------------------------------------------------------
NUM_HANDS = 2
TRACKER_BACKEND = "mediapipe"  # "mediapipe" | "rtmpose"
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
MIN_LANDMARK_SCORE = 0.3

# Landmark indices for the 21-point hand skeleton (shared by MediaPipe & RTMPose)
WRIST_LANDMARK_ID = 0
FINGERTIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}
FINGER_PIP_IDS = {
    "thumb": 3,
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18,
}
# The knuckle just below each tip -- used to estimate finger "extension"
# and as a secondary reference point for depth-independent measurements.
FINGER_MCP_IDS = {
    "thumb": 2,
    "index": 5,
    "middle": 9,
    "ring": 13,
    "pinky": 17,
}

# ---------------------------------------------------------------------------
# Tap detection
# ---------------------------------------------------------------------------
# Legacy frame-space thresholds (fallback when MCP/wrist landmarks are absent).
TAP_DOWN_VELOCITY_THRESHOLD = 1.2
TAP_STOP_VELOCITY_THRESHOLD = 0.35
TAP_REBOUND_VELOCITY_THRESHOLD = -0.5

# Hand-scale-normalized MCP-relative velocity thresholds (hand-scales/second).
# Computing (tip.y - mcp.y) / hand_scale removes rigid whole-hand motion and
# normalizes across camera distances.
TAP_REL_DOWN_VELOCITY_THRESHOLD = 1.8
TAP_REL_STOP_VELOCITY_THRESHOLD = 0.65
TAP_REL_REBOUND_VELOCITY_THRESHOLD = -0.9

# Suppress tap initiation while the wrist itself is moving fast across the desk
# (hand-scales/second).
WRIST_MAX_SPEED_FOR_TAP = 2.5

# Minimum hand scale in normalized frame coordinates to guard division.
MIN_HAND_SCALE = 0.03

# Max time (seconds) allowed per phase transition in the tap state machine.
TAP_MAX_DURATION_S = 0.35

# Minimum time (seconds) between two taps from the SAME fingertip.
TAP_REFRACTORY_PERIOD_S = 0.12

# Minimum time (seconds) between confirmed taps on the SAME hand across
# different fingers, suppressing sympathetic multi-finger bursts.
HAND_TAP_SUPPRESSION_S = 0.065

# Rolling window size (frames) used to compute smoothed velocity.
VELOCITY_SMOOTHING_WINDOW = 3

# ---------------------------------------------------------------------------
# Acoustic tap detection & Vision-Audio fusion
# ---------------------------------------------------------------------------
AUDIO_ENABLED = True
AUDIO_SAMPLE_RATE = 44100
AUDIO_BLOCK_SIZE = 512  # ~11.6 ms per block at 44.1 kHz
AUDIO_PREEMPHASIS = 0.92
AUDIO_SNR_THRESHOLD = 4.0
AUDIO_MIN_ABS_RMS = 0.008
AUDIO_MIN_CREST_FACTOR = 2.0
AUDIO_REFRACTORY_S = 0.045
AUDIO_MAX_NOISE_FLOOR = 0.05  # Above this, treat mic as too noisy -> vision-only
AUDIO_MATCH_WINDOW_BEFORE_S = 0.075
AUDIO_MATCH_WINDOW_AFTER_S = 0.065

# When audio fusion is active, allow slightly lower vision downward velocity
# if corroborated by a matching acoustic transient; require a stronger
# vision-only spike to override when no acoustic transient is matched.
TAP_FUSION_REL_DOWN_VELOCITY_THRESHOLD = 1.35
TAP_VISION_OVERRIDE_MULTIPLIER = 1.8

# ---------------------------------------------------------------------------
# Layout / calibration
# ---------------------------------------------------------------------------
# Standard QWERTY rows used to drive the guided calibration sequence.
# This is the "reference template" the user prints out or memorizes --
# no visual projection is shown by this software.
QWERTY_ROWS = [
    list("1234567890"),
    list("qwertyuiop"),
    list("asdfghjkl;"),
    list("zxcvbnm,./"),
]

# Physical key pitch used only to seed an initial calibration grid guess
# before the user's own calibration taps override it (arbitrary units,
# consistent with normalized camera coordinates after calibration fit).
DEFAULT_KEY_PITCH_X = 0.06
DEFAULT_KEY_PITCH_Y = 0.09

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
# In this validation-phase prototype we do NOT inject real OS keystrokes by
# default -- we just log detected (key, confidence) pairs and show them
# on-screen. Flip this once you trust the tap detector.
INJECT_KEYSTROKES = False

# ---------------------------------------------------------------------------
# Laptop Mode Calibration (Perspective)
# ---------------------------------------------------------------------------
# When using laptop mode, we only calibrate the 4 corners to establish a perspective transform.
LAPTOP_CALIBRATION_KEYS = ['1', '0', 'z', '/']

# Logical coordinates for each row (row_offset_x, row_offset_y). 
# Keys in each row are spaced by 1.0 unit horizontally.
QWERTY_LOGICAL_LAYOUT = {
    0: (0.0, 0.0),      # 1234567890
    1: (0.5, 1.0),      # qwertyuiop
    2: (0.75, 2.0),     # asdfghjkl;
    3: (1.25, 3.0),     # zxcvbnm,./
}

# Spatial positions (lx, ly) for non-alphanumeric essential keys in the same
# logical key-unit coordinate system.
SPECIAL_KEYS_LOGICAL = {
    "BACKSPACE": (11.1, 0.0),
    "ENTER": (11.0, 2.0),
    "SPACE": (5.25, 4.0),
}
SPACEBAR_LOGICAL_SPAN = ((3.5, 4.0), (7.0, 4.0))

# Home-row fingers used for natural 2-hand calibration and re-anchoring.
HOME_ROW_LEFT_FINGERS = {
    "pinky": "a",
    "ring": "s",
    "middle": "d",
    "index": "f",
}
HOME_ROW_RIGHT_FINGERS = {
    "index": "j",
    "middle": "k",
    "ring": "l",
    "pinky": ";",
}

DEFAULT_ROW_ASPECT_RATIO = 1.05
HOME_ROW_CALIBRATION_HOLD_S = 1.0
HOME_ROW_STILLNESS_MAX_DELTA = 0.025

# Probabilistic key lookup & out-of-bounds rejection
MAX_KEY_DISTANCE_PITCHES = 1.35
KEY_SPATIAL_SIGMA_PITCHES = 0.55

# Automatic rest-pose drift re-anchoring
REANCHOR_HOLD_S = 0.8
REANCHOR_COOLDOWN_S = 2.0
REANCHOR_MIN_SHIFT_PITCHES = 0.25
REANCHOR_STILLNESS_MAX_DELTA = 0.015
REANCHOR_MAX_TILT_DEG = 35.0

# ---------------------------------------------------------------------------
# Posture safety gate & global pause hotkey
# ---------------------------------------------------------------------------
POSTURE_GATE_ENABLED = True
POSTURE_ZONE_MARGIN_PITCHES = 2.5
POSTURE_ACTIVATE_FRAMES = 2
POSTURE_GRACE_S = 0.20
PAUSE_HOTKEY = "<ctrl>+<alt>+k"

# ---------------------------------------------------------------------------
# Probabilistic word decoder
# ---------------------------------------------------------------------------
AUTOCORRECT_ENABLED = True
DECODER_BEAM_WIDTH = 32
DECODER_TOP_K_CANDIDATES = 6
DECODER_FREQ_WEIGHT = 0.45
DECODER_MIN_REWRITE_MARGIN = 1.1
DECODER_EDIT_PENALTY = -3.0
DECODER_OOV_PENALTY = -2.5

