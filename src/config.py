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
# On-screen overlay mode (Mode 2: watch the screen, hover + pinch-click)
# ---------------------------------------------------------------------------
# Unlike the desk-tap mode above, this mode needs NO calibration -- the
# keyboard is drawn at fixed positions on screen, and you interact with it
# by moving your hand in front of a normal, forward-facing webcam (i.e. your
# laptop's built-in camera in its normal upright position).

# Which fingertip acts as the on-screen pointer/cursor.
POINTER_FINGER = "index"
# Which fingertip pinches against the pointer finger to register a "click".
PINCH_FINGER = "thumb"

# Click trigger mode: "pinch" (bring pointer+pinch fingers together) or
# "dwell" (hold the pointer over a key for DWELL_TIME_S without pinching).
CLICK_MODE = "pinch"

# Pinch-click thresholds, in normalized landmark-distance units (same scale
# as x/y, i.e. roughly fraction-of-frame-width). Hysteresis (two separate
# thresholds) avoids rapid double-fires right at the boundary.
PINCH_CLOSE_DIST = 0.045   # fingers closer than this = "pinched"
PINCH_OPEN_DIST = 0.09     # fingers must separate past this to re-arm

# Dwell-click settings (only used if CLICK_MODE == "dwell").
DWELL_TIME_S = 0.6

# Minimum time between two clicks from the same hand, regardless of mode.
CLICK_REFRACTORY_S = 0.25

# Overlay keyboard layout, in NORMALIZED frame coordinates (0-1), matching
# the coordinate space MediaPipe landmarks already use -- avoids pixel/
# normalized unit-mixing bugs. Keys are laid out as an even grid within
# this bounding box; tweak these margins to reposition/resize the keyboard
# on screen without touching drawing code.
OVERLAY_LEFT = 0.05
OVERLAY_RIGHT = 0.95
OVERLAY_TOP = 0.45
OVERLAY_BOTTOM = 0.95
OVERLAY_KEY_GAP = 0.004  # normalized gap between key rectangles

# Extra non-character keys appended as a final row (space bar is wide,
# backspace is normal width). Handled specially by keystroke_output.py.
OVERLAY_EXTRA_ROW = ["BACKSPACE", "SPACE", "SPACE", "SPACE", "ENTER"]

