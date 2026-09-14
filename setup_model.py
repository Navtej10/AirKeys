"""
One-time setup: downloads the MediaPipe hand-landmark model file used by
src/hand_tracker.py.

Run this once, locally, with a normal internet connection:

    python setup_model.py

It saves the model to models/hand_landmarker.task. If you'd rather fetch it
manually (e.g. you're behind a restrictive proxy), grab it from:

    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

and place it at models/hand_landmarker.task yourself.
"""

import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        print(f"Model already present at {MODEL_PATH}, skipping download.")
        return

    print(f"Downloading hand landmark model from:\n  {MODEL_URL}")
    print(f"Saving to:\n  {MODEL_PATH}\n")

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        print(f"Download failed: {exc}")
        print(
            "Try downloading the URL above manually in a browser and saving "
            "it to the 'models/' folder as 'hand_landmarker.task'."
        )
        raise SystemExit(1)

    size_kb = os.path.getsize(MODEL_PATH) / 1024
    print(f"Done. Downloaded {size_kb:.0f} KB.")


if __name__ == "__main__":
    main()
