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
│   ├── calibration.json    # (created by --calibrate)
│   └── sessions/           # (created by --run) per-session logs (CSV)
└── src/
    ├── config.py           # ALL tunable thresholds live here
    ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper (shared by both modes)
    ├── keystroke_output.py   # optional OS keystroke injection (pynput, shared)
    ├── session_logger.py      # CSV logging of every detected tap/click (shared)
    ├── main.py                 # Entry point (--calibrate / --run)
    ├── tap_detector.py          # Velocity-signature tap state machine
    ├── key_mapper.py             # (x,y) -> QWERTY char via calibration
    └── visualizer.py               # Debug overlay (dev aid)
```

## Setup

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
