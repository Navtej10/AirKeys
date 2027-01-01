"""
OS-level keystroke injection.

Kept deliberately optional and off by default (config.INJECT_KEYSTROKES)
during the validation phase -- you want to trust the tap detector's
precision/recall before letting it type into real applications.

Uses pynput, which works cross-platform (Windows/macOS/X11 Linux) without
extra setup. If you later want lower latency or Wayland support on Linux,
swap this for a direct uinput virtual device -- that's a natural next step
once this prototype proves the concept out.
"""

from typing import Optional

from . import config

_controller = None


def _get_controller():
    global _controller
    if _controller is None:
        from pynput.keyboard import Controller
        _controller = Controller()
    return _controller


_SPECIAL_KEYS = {"SPACE", "BACKSPACE", "ENTER"}


def type_character(char: str):
    """Sends a single character as a real keystroke to the OS, if enabled.

    Also accepts the special tokens "SPACE", "BACKSPACE", "ENTER" (as
    produced by the overlay keyboard's non-character keys) and maps them
    to the corresponding pynput special key presses.
    """
    if not config.INJECT_KEYSTROKES:
        return
    controller = _get_controller()

    if char in _SPECIAL_KEYS:
        from pynput.keyboard import Key
        key_map = {"SPACE": Key.space, "BACKSPACE": Key.backspace, "ENTER": Key.enter}
        controller.tap(key_map[char])
        return

    controller.type(char)


def send_backspaces(count: int):
    """Send `count` backspace key presses to the OS, if enabled."""
    if not config.INJECT_KEYSTROKES or count <= 0:
        return
    from pynput.keyboard import Key

    controller = _get_controller()
    for _ in range(count):
        controller.tap(Key.backspace)


def type_text(text: str):
    """Send a multi-character string to the OS, if enabled."""
    if not config.INJECT_KEYSTROKES or not text:
        return
    controller = _get_controller()
    controller.type(text)


def replace_word(backspace_count: int, replacement: str):
    """Replace a previously typed provisional word with its decoded correction."""
    if not config.INJECT_KEYSTROKES:
        return
    send_backspaces(backspace_count)
    type_text(replacement)
