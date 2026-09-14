# AirKeys — Webcam Prototype (Validation Phase)

Goal of this stage: figure out, cheaply and quickly, whether a single
webcam + MediaPipe hand tracking can detect "taps" on a bare surface
reliably enough to be worth building further (adding piezo sensors, an
IR tap-plane, custom firmware, etc.).

This is **not** meant to feel good to use yet. It's meant to answer:
*"does the tap-detection signal exist at all in plain RGB video, and how
noisy is it?"*

## What's here

```
airkeys/
├── requirements.txt        # opencv, mediapipe, numpy, pynput
├── setup_model.py          # downloads the MediaPipe hand landmark model
├── models/                 # (created by setup_model.py)
├── evaluate_session.py     # scores a logged session against ground truth
├── data/
│   ├── calibration.json    # (created by --calibrate, Mode 1 only)
│   └── sessions/           # (created by --run / overlay_main) per-session logs (CSV)
└── src/
    ├── config.py           # ALL tunable thresholds live here
    ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper (shared by both modes)
    ├── keystroke_output.py   # optional OS keystroke injection (pynput, shared)
    ├── session_logger.py      # CSV logging of every detected tap/click (shared)
    ├── main.py                 # Mode 1 entry point (--calibrate / --run)
    ├── tap_detector.py          # Mode 1: velocity-signature tap state machine
    ├── key_mapper.py             # Mode 1: (x,y) -> QWERTY char via calibration
    ├── visualizer.py               # Mode 1: debug overlay (dev aid)
    ├── overlay_main.py              # Mode 2 entry point
    ├── overlay_keyboard.py           # Mode 2: fixed on-screen keyboard layout + drawing
    └── gesture_detector.py            # Mode 2: pinch/dwell click detection
```

## Two modes

This repo now has two independent typing modes, sharing the same hand-
tracking, keystroke-output, and logging code underneath:

| | Mode 1: Desk-tap (original) | Mode 2: On-screen overlay |
|---|---|---|
| Camera position | Downward-facing, watching a bare desk | Normal, forward-facing (your laptop's built-in webcam works as-is) |
| Calibration | Required (`--calibrate`) | None — keys are at fixed screen positions |
| Interaction | Tap an invisible surface | Hover pointer finger over an on-screen key, pinch (or dwell) to click |
| Visual guide while typing | None (muscle memory / printed reference) | Yes — you watch the keyboard drawn on screen |
| Entry point | `python -m src.main` | `python -m src.overlay_main` |

Pick Mode 2 if you don't have a way to angle a camera down at a desk
surface. It trades away the "no visual guide" goal in exchange for working
with hardware you already have in its normal position.

## Mode 1: Desk-tap setup


```bash
cd airkeys
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python setup_model.py           # downloads models/hand_landmarker.task (~10MB)
```

You need a real webcam attached and a permissive-enough environment to
open an OpenCV window (this won't run headless in a container — it needs
an actual display and camera).

## Usage

### 1. Calibrate

```bash
python -m src.main --calibrate
```

This is your "no visual projection" substitute: instead of a laser-drawn
keyboard, you tap out each key of a standard QWERTY layout in sequence on
your (empty) desk, following the on-screen prompt for which key to tap
next. Use a printed QWERTY reference sheet under your hands if you don't
already touch-type. Press SPACE to skip a key, `q` to abort.

Saves to `data/calibration.json`.

### 2. Run live

```bash
python -m src.main --run              # logs detected keys to console only
python -m src.main --run --inject     # ALSO sends them as real OS keystrokes
```

Start without `--inject` first. Watch the console output and the debug
overlay (red flash circles = detected taps) to sanity-check accuracy before
letting it type into a real text field.

## Mode 2: On-screen overlay usage

No calibration step. From the same setup as above:

```bash
python -m src.overlay_main              # logs detected clicks, doesn't type
python -m src.overlay_main --inject     # also sends real OS keystrokes
```

A semi-transparent QWERTY keyboard is drawn over your live webcam feed.
Move your hand so your **index fingertip** (the pointer) hovers over the
key you want — it highlights orange — then **pinch your thumb and index
finger together** to click it. It flashes green and registers.

- Bottom row has `BACKSPACE`, a wide `SPACE`, and `ENTER`.
- Session CSVs are written to `data/sessions/` exactly like Mode 1, so
  `evaluate_session.py` works unchanged on Mode 2 sessions too.
- If pinching feels unreliable, try dwell mode instead — hold your pointer
  finger still over a key for a moment instead of pinching. Set
  `config.CLICK_MODE = "dwell"` (and tune `config.DWELL_TIME_S`).

### Tuning Mode 2

- `PINCH_CLOSE_DIST` / `PINCH_OPEN_DIST` in `config.py` — if clicks fire
  too easily (fingers don't need to fully touch), lower `PINCH_CLOSE_DIST`.
  If pinches aren't registering at all, raise it. The gap between the two
  thresholds (hysteresis) prevents one pinch from firing multiple clicks;
  don't set them equal.
- `OVERLAY_TOP` / `OVERLAY_BOTTOM` / `OVERLAY_LEFT` / `OVERLAY_RIGHT` —
  reposition/resize the keyboard on screen if it's overlapping your hand's
  natural resting position awkwardly.
- `CLICK_REFRACTORY_S` — raise if a single click is registering twice.

## Measuring accuracy objectively

Every `--run` session automatically writes a CSV to `data/sessions/` logging
every detected tap (timestamp, hand, finger, position, matched character,
match distance). Rather than eyeballing the console, type a fixed known
phrase during a session, then score it:

```bash
python evaluate_session.py data/sessions/session_20260913_101500.csv "the quick brown fox"
```

This reports character accuracy plus a breakdown of:
- **substitutions** — wrong-key / adjacent-key confusion
- **insertions** — false-positive taps (registered a tap that wasn't real)
- **deletions** — false-negative taps (a real tap you made wasn't detected)

Run this after every threshold change in `config.py` so tuning is driven by
numbers instead of impressions — the three error types call for different
fixes (see the Tuning section below).

## Tuning (you will need to do this)

Everything worth adjusting is in `src/config.py`, especially:

- `TAP_DOWN_VELOCITY_THRESHOLD` / `TAP_STOP_VELOCITY_THRESHOLD` /
  `TAP_REBOUND_VELOCITY_THRESHOLD` — the 3-phase tap signature thresholds.
  If you get **missed taps**, lower `TAP_DOWN_VELOCITY_THRESHOLD` or
  raise `TAP_MAX_DURATION_S`. If you get **false positives** (taps firing
  on hover/resting), do the opposite, and/or raise `TAP_STOP_VELOCITY_THRESHOLD`.
- `TAP_REFRACTORY_PERIOD_S` — raise this if the same tap fires twice.
- Camera angle/height matters a lot. A steep, close, downward angle over
  the hands tends to give a cleaner vertical-velocity signal than a
  shallow/far one.

## What to actually evaluate before building further

This prototype exists to answer specific questions, not to be a finished
product. Worth explicitly tracking as you test:

1. **False positive rate** — taps registering with no real tap (resting,
   hovering, typing-adjacent motion).
2. **False negative rate** — real taps that don't register.
3. **Adjacent-key confusion** — nearest-key lookup picking the wrong
   neighboring character.
4. **Effective typing speed** you can personally sustain with acceptable
   error rate, vs. your normal keyboard WPM.
5. **Latency** from physical tap to detected event (eyeball it via the
   debug overlay's red flash delay).

If (1)/(2)/(3) are bad even after threshold tuning, that's the expected
result — it's the reason commercial laser keyboards struggle too — and is
the signal to move to the hybrid approach (camera for x,y position + a
piezo/contact-mic layer for tap timing) rather than trying to solve tap
detection from RGB video alone.

## Known limitations of this prototype (by design, not bugs)

- Monocular depth from MediaPipe is inferred, not measured — z-values are
  relative/unreliable for absolute height above the surface.
- `key_mapper.py` uses flat nearest-neighbor lookup with no perspective
  correction — accuracy will degrade toward the edges of your typing area.
- No debouncing across multiple fingers tapping the same frame region.
- `--inject` uses `pynput`, which is fine for validation but is not the
  lowest-latency option; a direct `uinput` (Linux) or platform HID driver
  is worth swapping in later if the concept proves out.
