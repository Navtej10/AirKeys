"""
Central place for every tunable constant in the prototype.

Nothing here is "correct" out of the box -- tap-detection thresholds in
particular are camera/lighting/surface dependent and are the first things
you should tweak while testing. See README.md for a tuning walkthrough.
"""

import os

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
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

# ---------------------------------------------------------------------------
# Hand tracking (MediaPipe HandLandmarker)
# ---------------------------------------------------------------------------
NUM_HANDS = 2
TRACKER_BACKEND = "rtmpose" # "rtmpose" | "mediapipe"
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Landmark indices for fingertips (MediaPipe's 21-point hand model)
FINGERTIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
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
# All of these operate on normalized landmark.y (0=top of frame, 1=bottom),
# NOT pixels, so they're somewhat resolution independent but still depend on
# camera distance/angle. Expect to retune per physical setup.

# A tap candidate starts when downward velocity (y increasing) exceeds this,
# in normalized-units/second.
TAP_DOWN_VELOCITY_THRESHOLD = 1.2

# After the downward spike, the fingertip must nearly stop (simulate hitting
# the surface) -- velocity magnitude must drop below this within the window.
TAP_STOP_VELOCITY_THRESHOLD = 0.35

# Then it must rebound upward (negative velocity) past this to confirm a
# deliberate tap-and-lift, rather than the finger just resting down.
TAP_REBOUND_VELOCITY_THRESHOLD = -0.5

# Max time (seconds) allowed from the initial downward spike to confirmed
# rebound. Real taps are fast; slow presses are more likely to be resting.
TAP_MAX_DURATION_S = 0.35

# Minimum time (seconds) between two taps from the SAME fingertip, to
# suppress rapid double-fires from sensor noise.
TAP_REFRACTORY_PERIOD_S = 0.12

# Rolling window size (frames) used to compute smoothed velocity.
VELOCITY_SMOOTHING_WINDOW = 3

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

