# AirKeys

AirKeys is a webcam-based virtual keyboard that turns any flat surface into a typing area. Using just a standard webcam, it tracks your hands, detects finger taps on a bare desk, and translates them into keystrokes—no physical keyboard or specialized projection hardware required.

## What It Is

Instead of carrying a physical keyboard or relying on dedicated laser-projection devices, AirKeys uses computer vision to understand where and when your fingers tap on a surface. After a quick calibration of your typing area, it maps your finger taps to a
 standard QWERTY layout and can output real keystrokes to your computer.

## How It Helps

- **No Extra Hardware Needed:** Works with a standard webcam on any flat surface, such as a desk or table.
- **Portable & Clutter-Free:** Eliminates the need for a physical keyboard in minimal, mobile, or space-constrained setups.
- **Flexible Typing Area:** Adapts to your natural hand placement and desk space through a simple calibration step.
- **Live Keystroke Input:** Can log detected keys or send real keystrokes directly to your operating system so you can type in any application.

## Tech Stack

- **Python** — Core application language
- **OpenCV** — Webcam video capture and visual feedback
- **MediaPipe** — Real-time hand and finger landmark tracking
- **NumPy** — Numerical and spatial calculations
- **pynput** — Operating system keystroke injection
