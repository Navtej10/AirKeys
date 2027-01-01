"""
Maps a tap's (x, y) position to QWERTY + special keys (SPACE, BACKSPACE, ENTER),
calibrated via natural 2-hand home-row placement (or optional 4-corner homography)
and kept aligned on a bare surface via automatic/manual drift re-anchoring.
"""

from dataclasses import dataclass
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import config
from .trackers.base import FrameResult, HandSkeleton


# Soft touch-typing priors: (hand_label, finger_name) -> primary & secondary keys.
_PRIMARY_FINGER_KEYS: Dict[Tuple[str, str], set] = {
    ("Left", "pinky"): {"1", "q", "a", "z"},
    ("Left", "ring"): {"2", "w", "s", "x"},
    ("Left", "middle"): {"3", "e", "d", "c"},
    ("Left", "index"): {"4", "5", "r", "t", "f", "g", "v", "b"},
    ("Left", "thumb"): {"SPACE"},
    ("Right", "thumb"): {"SPACE"},
    ("Right", "index"): {"6", "7", "y", "u", "h", "j", "n", "m"},
    ("Right", "middle"): {"8", "i", "k", ","},
    ("Right", "ring"): {"9", "o", "l", "."},
    ("Right", "pinky"): {"0", "p", ";", "/", "BACKSPACE", "ENTER"},
}

_SECONDARY_FINGER_KEYS: Dict[Tuple[str, str], set] = {
    ("Left", "pinky"): {"2", "w", "s", "x"},
    ("Left", "ring"): {"1", "q", "a", "z", "3", "e", "d", "c"},
    ("Left", "middle"): {"2", "w", "s", "x", "4", "r", "f", "v"},
    ("Left", "index"): {"3", "e", "d", "c", "6", "y", "h", "n"},
    ("Left", "thumb"): {"c", "v", "b"},
    ("Right", "thumb"): {"b", "n", "m"},
    ("Right", "index"): {"5", "t", "g", "b", "8", "i", "k", ","},
    ("Right", "middle"): {"7", "u", "j", "m", "9", "o", "l", "."},
    ("Right", "ring"): {"8", "i", "k", ",", "0", "p", ";", "/"},
    ("Right", "pinky"): {"9", "o", "l", "."},
}

_HOME_ROW_ORDER = ["a", "s", "d", "f", "j", "k", "l", ";"]


@dataclass
class KeyCenter:
    char: str
    x: float
    y: float
    radius_scale: float = 1.0


@dataclass
class KeyCandidate:
    char: str
    distance: float
    probability: float
    log_prob: float


def _point_to_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _all_logical_keys() -> List[Tuple[str, float, float, float]]:
    """Return (char, lx, ly, radius_scale) for all QWERTY and special keys."""
    items: List[Tuple[str, float, float, float]] = []
    for row_idx, row in enumerate(config.QWERTY_ROWS):
        offset_x, offset_y = config.QWERTY_LOGICAL_LAYOUT[row_idx]
        for col_idx, char in enumerate(row):
            items.append((char, offset_x + col_idx, offset_y, 1.0))

    for char, (lx, ly) in config.SPECIAL_KEYS_LOGICAL.items():
        r_scale = 1.35 if char in {"BACKSPACE", "ENTER", "SPACE"} else 1.0
        items.append((char, lx, ly, r_scale))
    return items


class KeyMapper:
    def __init__(self):
        self.key_centers: List[KeyCenter] = []
        self.key_pitch_x: float = config.DEFAULT_KEY_PITCH_X
        self.key_pitch_y: float = config.DEFAULT_KEY_PITCH_Y
        self.space_segment: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None

    @property
    def key_pitch(self) -> float:
        return 0.5 * (self.key_pitch_x + self.key_pitch_y)

    # ------------------------------------------------------------------
    # Calibration builders
    # ------------------------------------------------------------------
    def _get_logical_pos(self, char: str) -> Optional[Tuple[float, float]]:
        for c, lx, ly, _ in _all_logical_keys():
            if c == char:
                return (lx, ly)
        return None

    def build_from_home_row(
        self,
        anchors: Dict[str, Tuple[float, float]],
        space_point: Optional[Tuple[float, float]] = None,
    ):
        """
        Build the full keyboard layout from resting home-row anchors
        (subset/all of 'a','s','d','f','j','k','l',';') and an optional
        thumb SPACE position.
        """
        pts = []
        for ch in _HOME_ROW_ORDER:
            if ch in anchors:
                pos = self._get_logical_pos(ch)
                if pos is not None:
                    pts.append((pos[0], anchors[ch][0], anchors[ch][1]))

        if len(pts) < 2:
            raise ValueError("Need at least 2 home-row anchor keys to fit keyboard layout.")

        lxs = np.array([p[0] for p in pts], dtype=np.float64)
        cxs = np.array([p[1] for p in pts], dtype=np.float64)
        cys = np.array([p[2] for p in pts], dtype=np.float64)

        mean_lx = float(lxs.mean())
        mean_cx = float(cxs.mean())
        mean_cy = float(cys.mean())

        dlx = lxs - mean_lx
        denom = float(np.dot(dlx, dlx))
        if denom <= 1e-9:
            raise ValueError("Home-row anchors are degenerate along logical x.")

        vx_x = float(np.dot(dlx, cxs - mean_cx) / denom)
        vx_y = float(np.dot(dlx, cys - mean_cy) / denom)
        pitch_x = max(math.hypot(vx_x, vx_y), 0.015)
        ux = (vx_x / pitch_x, vx_y / pitch_x)
        if ux[0] < 0:
            ux = (-ux[0], -ux[1])

        # Perpendicular downward axis in screen coordinates (y increases down).
        uy = (-ux[1], ux[0])

        if space_point is not None:
            dx_s = space_point[0] - mean_cx
            dy_s = space_point[1] - mean_cy
            proj_y = dx_s * uy[0] + dy_s * uy[1]
            # SPACE sits at logical y=4.0 while home row is y=2.0.
            raw_pitch_y = proj_y / 2.0
            pitch_y = max(0.65 * pitch_x, min(1.45 * pitch_x, raw_pitch_y))
        else:
            pitch_y = pitch_x * config.DEFAULT_ROW_ASPECT_RATIO

        def to_cam(lx: float, ly: float) -> Tuple[float, float]:
            dlx_i = lx - mean_lx
            dly_i = ly - 2.0
            x = mean_cx + dlx_i * pitch_x * ux[0] + dly_i * pitch_y * uy[0]
            y = mean_cy + dlx_i * pitch_x * ux[1] + dly_i * pitch_y * uy[1]
            return float(x), float(y)

        self.key_pitch_x = float(pitch_x)
        self.key_pitch_y = float(pitch_y)
        self.key_centers = []
        for char, lx, ly, r_scale in _all_logical_keys():
            cx, cy = to_cam(lx, ly)
            self.key_centers.append(KeyCenter(char=char, x=cx, y=cy, radius_scale=r_scale))

        (s0_lx, s0_ly), (s1_lx, s1_ly) = config.SPACEBAR_LOGICAL_SPAN
        self.space_segment = (to_cam(s0_lx, s0_ly), to_cam(s1_lx, s1_ly))

    def build_from_calibration_taps(
        self, taps: Dict[str, Tuple[float, float]], is_laptop: bool = False
    ):
        """
        Legacy calibration builder from per-key taps or 4-corner laptop taps.
        Includes special keys (SPACE, BACKSPACE, ENTER) via perspective/extrapolation.
        """
        self.key_centers = []
        self.space_segment = None

        if is_laptop:
            self._build_laptop_perspective(taps)
            return

        for row_idx, row in enumerate(config.QWERTY_ROWS):
            for col_idx, char in enumerate(row):
                if char in taps:
                    x, y = taps[char]
                else:
                    x, y = self._extrapolate(row_idx, col_idx, taps)
                self.key_centers.append(KeyCenter(char=char, x=x, y=y))

        # Anchor special keys relative to calibrated row endpoints when available.
        self._estimate_pitch_from_centers()
        by_char = {kc.char: kc for kc in self.key_centers}
        if "0" in by_char:
            k0 = by_char["0"]
            self.key_centers.append(
                KeyCenter("BACKSPACE", k0.x + 1.5 * self.key_pitch_x, k0.y, radius_scale=1.35)
            )
        if ";" in by_char:
            ksemi = by_char[";"]
            self.key_centers.append(
                KeyCenter("ENTER", ksemi.x + 1.25 * self.key_pitch_x, ksemi.y, radius_scale=1.35)
            )
        if "v" in by_char and "n" in by_char:
            kv, kn = by_char["v"], by_char["n"]
            sx = 0.5 * (kv.x + kn.x)
            sy = 0.5 * (kv.y + kn.y) + self.key_pitch_y
            self.key_centers.append(KeyCenter("SPACE", sx, sy, radius_scale=1.35))
            self.space_segment = (
                (kv.x - 0.5 * self.key_pitch_x, sy),
                (kn.x + 0.5 * self.key_pitch_x, sy),
            )

    def _build_laptop_perspective(self, taps: Dict[str, Tuple[float, float]]):
        """Builds all keys based on the 4 corner calibration taps using homography."""
        req_keys = config.LAPTOP_CALIBRATION_KEYS
        if not all(k in taps for k in req_keys):
            print("Missing some corner keys for laptop perspective calibration!")
            return

        src_pts = []
        dst_pts = []
        for k in req_keys:
            lx, ly = self._get_logical_pos(k)
            src_pts.append([lx, ly])
            dst_pts.append([taps[k][0], taps[k][1]])

        H = cv2.getPerspectiveTransform(
            np.array(src_pts, dtype=np.float32),
            np.array(dst_pts, dtype=np.float32),
        )

        for char, lx, ly, r_scale in _all_logical_keys():
            pt = np.array([[[lx, ly]]], dtype=np.float32)
            transformed_pt = cv2.perspectiveTransform(pt, H)
            x, y = transformed_pt[0][0]
            self.key_centers.append(
                KeyCenter(char=char, x=float(x), y=float(y), radius_scale=r_scale)
            )

        (s0_lx, s0_ly), (s1_lx, s1_ly) = config.SPACEBAR_LOGICAL_SPAN
        span_pts = np.array([[[s0_lx, s0_ly]], [[s1_lx, s1_ly]]], dtype=np.float32)
        transformed_span = cv2.perspectiveTransform(span_pts, H)
        self.space_segment = (
            (float(transformed_span[0][0][0]), float(transformed_span[0][0][1])),
            (float(transformed_span[1][0][0]), float(transformed_span[1][0][1])),
        )
        self._estimate_pitch_from_centers()

    def _estimate_pitch_from_centers(self):
        by_char = {kc.char: kc for kc in self.key_centers}
        if "a" in by_char and ";" in by_char:
            self.key_pitch_x = max(
                math.hypot(by_char[";"].x - by_char["a"].x, by_char[";"].y - by_char["a"].y) / 9.0,
                0.015,
            )
        else:
            self.key_pitch_x = config.DEFAULT_KEY_PITCH_X
        if "q" in by_char and "z" in by_char:
            self.key_pitch_y = max(
                math.hypot(by_char["z"].x - by_char["q"].x, by_char["z"].y - by_char["q"].y) / 2.0,
                0.015,
            )
        else:
            self.key_pitch_y = self.key_pitch_x * config.DEFAULT_ROW_ASPECT_RATIO

    def _extrapolate(
        self, row_idx: int, col_idx: int, taps: Dict[str, Tuple[float, float]]
    ) -> Tuple[float, float]:
        row = config.QWERTY_ROWS[row_idx]
        calibrated_in_row = [(i, taps[c]) for i, c in enumerate(row) if c in taps]
        if calibrated_in_row:
            ref_idx, (ref_x, ref_y) = calibrated_in_row[0]
            x = ref_x + (col_idx - ref_idx) * config.DEFAULT_KEY_PITCH_X
            y = ref_y
            return x, y

        x = 0.5 + (col_idx - len(row) / 2) * config.DEFAULT_KEY_PITCH_X
        y = 0.5 + (row_idx - len(config.QWERTY_ROWS) / 2) * config.DEFAULT_KEY_PITCH_Y
        return x, y

    # ------------------------------------------------------------------
    # Drift shifting
    # ------------------------------------------------------------------
    def shift_layout(self, dx: float, dy: float):
        """Translate the entire calibrated keyboard layout by (dx, dy)."""
        for kc in self.key_centers:
            kc.x += dx
            kc.y += dy
        if self.space_segment is not None:
            (x0, y0), (x1, y1) = self.space_segment
            self.space_segment = ((x0 + dx, y0 + dy), (x1 + dx, y1 + dy))

    def home_row_centroid(self) -> Optional[Tuple[float, float]]:
        home_pts = [kc for kc in self.key_centers if kc.char in _HOME_ROW_ORDER]
        if len(home_pts) < len(_HOME_ROW_ORDER):
            return None
        cx = sum(kc.x for kc in home_pts) / len(home_pts)
        cy = sum(kc.y for kc in home_pts) / len(home_pts)
        return (cx, cy)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Optional[str] = None):
        path = path or config.CALIBRATION_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "version": 2,
            "key_pitch_x": self.key_pitch_x,
            "key_pitch_y": self.key_pitch_y,
            "space_segment": (
                [list(self.space_segment[0]), list(self.space_segment[1])]
                if self.space_segment is not None
                else None
            ),
            "keys": [
                {
                    "char": kc.char,
                    "x": kc.x,
                    "y": kc.y,
                    "radius_scale": kc.radius_scale,
                }
                for kc in self.key_centers
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: Optional[str] = None) -> bool:
        path = path or config.CALIBRATION_PATH
        if not os.path.exists(path):
            return False
        with open(path) as f:
            data = json.load(f)

        if isinstance(data, list):
            # Backward compatibility with v1 calibration lists.
            self.key_centers = [KeyCenter(**entry) for entry in data]
            self.space_segment = None
            self._estimate_pitch_from_centers()
            return True

        self.key_pitch_x = float(data.get("key_pitch_x", config.DEFAULT_KEY_PITCH_X))
        self.key_pitch_y = float(data.get("key_pitch_y", config.DEFAULT_KEY_PITCH_Y))
        seg = data.get("space_segment")
        if seg and len(seg) == 2:
            self.space_segment = (
                (float(seg[0][0]), float(seg[0][1])),
                (float(seg[1][0]), float(seg[1][1])),
            )
        else:
            self.space_segment = None
        self.key_centers = [KeyCenter(**entry) for entry in data.get("keys", [])]
        return len(self.key_centers) > 0

    # ------------------------------------------------------------------
    # Runtime probabilistic lookup
    # ------------------------------------------------------------------
    def _distance_to_key(self, kc: KeyCenter, x: float, y: float) -> float:
        if kc.char == "SPACE" and self.space_segment is not None:
            (ax, ay), (bx, by) = self.space_segment
            return _point_to_segment_distance(x, y, ax, ay, bx, by)
        return math.hypot(kc.x - x, kc.y - y)

    def candidates(
        self,
        x: float,
        y: float,
        finger_name: Optional[str] = None,
        hand_label: Optional[str] = None,
        top_k: int = 5,
    ) -> List[KeyCandidate]:
        """
        Return top-k candidate keys sorted by descending posterior probability,
        or [] if the tap falls outside MAX_KEY_DISTANCE_PITCHES of every key.
        """
        if not self.key_centers:
            return []

        pitch = max(self.key_pitch, 1e-4)
        sigma = config.KEY_SPATIAL_SIGMA_PITCHES
        finger_key = (hand_label, finger_name) if (hand_label and finger_name) else None
        primary_set = _PRIMARY_FINGER_KEYS.get(finger_key, set())
        secondary_set = _SECONDARY_FINGER_KEYS.get(finger_key, set())

        scored: List[Tuple[str, float, float]] = []
        min_norm_dist = float("inf")

        for kc in self.key_centers:
            dist = self._distance_to_key(kc, x, y)
            norm_dist = dist / (pitch * max(kc.radius_scale, 1.0))
            if norm_dist < min_norm_dist:
                min_norm_dist = norm_dist

            if norm_dist > config.MAX_KEY_DISTANCE_PITCHES * 1.5:
                continue

            log_prob = -0.5 * (norm_dist / sigma) ** 2
            if finger_key is not None:
                if kc.char in primary_set:
                    log_prob += 1.6 if (finger_name == "thumb" and kc.char == "SPACE") else 0.8
                elif kc.char in secondary_set:
                    log_prob += 0.3

            scored.append((kc.char, dist, log_prob))

        if not scored or min_norm_dist > config.MAX_KEY_DISTANCE_PITCHES:
            return []

        max_lp = max(item[2] for item in scored)
        exps = [math.exp(item[2] - max_lp) for item in scored]
        total_exp = sum(exps) or 1.0

        results = [
            KeyCandidate(
                char=char,
                distance=dist,
                probability=exp_val / total_exp,
                log_prob=math.log(max(exp_val / total_exp, 1e-12)),
            )
            for (char, dist, _), exp_val in zip(scored, exps)
        ]
        results.sort(key=lambda c: c.probability, reverse=True)
        return results[:top_k]

    def nearest_key(
        self,
        x: float,
        y: float,
        finger_name: Optional[str] = None,
        hand_label: Optional[str] = None,
    ) -> Optional[Tuple[str, float]]:
        """
        Return (char, distance) for the best matching key within bounds, or None
        if no key is calibrated or the tap is out of bounds.
        """
        cands = self.candidates(
            x, y, finger_name=finger_name, hand_label=hand_label, top_k=1
        )
        if not cands:
            return None
        return cands[0].char, cands[0].distance


# ----------------------------------------------------------------------
# Home-row extraction & drift re-anchoring monitor
# ----------------------------------------------------------------------
def _extract_home_row_pose_with_reason(
    result: FrameResult,
) -> Tuple[Optional[Tuple[Dict[str, Tuple[float, float]], Tuple[float, float]]], str]:
    """
    Validate that 2 hands are in a clean home-row typing pose.

    Hands are paired spatially (smaller wrist.x = keyboard-left, larger wrist.x
    = keyboard-right) so mirrored/unmirrored webcam handedness labels never
    block calibration or re-anchoring.
    """
    if len(result.hands) < 2:
        return None, f"Need 2 hands (seeing {len(result.hands)})"

    ordered_hands = sorted(result.hands, key=lambda h: h.wrist.x)
    left, right = ordered_hands[0], ordered_hands[-1]
    if right.wrist.x - left.wrist.x < 0.05:
        return None, "Separate left and right hands"

    anchors: Dict[str, Tuple[float, float]] = {}
    for finger_name, char in config.HOME_ROW_LEFT_FINGERS.items():
        tip = left.fingertip(finger_name)
        if tip.score < config.MIN_LANDMARK_SCORE:
            return None, "Left hand confidence too low"
        anchors[char] = (tip.x, tip.y)

    for finger_name, char in config.HOME_ROW_RIGHT_FINGERS.items():
        tip = right.fingertip(finger_name)
        if tip.score < config.MIN_LANDMARK_SCORE:
            return None, "Right hand confidence too low"
        anchors[char] = (tip.x, tip.y)

    # Validate macro left-to-right hand span without failing on tiny adjacent-finger x overlap.
    if anchors["a"][0] >= anchors["f"][0]:
        return None, "Spread left fingers (pinky left of index)"
    if anchors["j"][0] >= anchors[";"][0]:
        return None, "Spread right fingers (index left of pinky)"
    if anchors["f"][0] >= anchors["j"][0]:
        return None, "Keep left hand to the left of right hand"

    # Check row tilt stays within REANCHOR_MAX_TILT_DEG.
    dx = anchors[";"][0] - anchors["a"][0]
    dy = anchors[";"][1] - anchors["a"][1]
    angle_deg = abs(math.degrees(math.atan2(dy, max(dx, 1e-6))))
    if angle_deg > config.REANCHOR_MAX_TILT_DEG:
        return None, f"Level hands (tilt {angle_deg:.0f} deg)"

    l_thumb = left.fingertip("thumb")
    r_thumb = right.fingertip("thumb")
    thumb_mid = (0.5 * (l_thumb.x + r_thumb.x), 0.5 * (l_thumb.y + r_thumb.y))
    return (anchors, thumb_mid), "ok"


def extract_home_row_pose(
    result: FrameResult,
) -> Optional[Tuple[Dict[str, Tuple[float, float]], Tuple[float, float]]]:
    """Return (anchors_by_char, thumb_midpoint) or None if pose is invalid."""
    pose, _ = _extract_home_row_pose_with_reason(result)
    return pose


class HomeRowMonitor:
    """
    Tracks resting 2-hand home-row stillness for initial calibration and
    live automatic drift re-anchoring.
    """

    def __init__(
        self,
        hold_seconds: float = config.REANCHOR_HOLD_S,
        stillness_max_delta: float = config.REANCHOR_STILLNESS_MAX_DELTA,
        cooldown_seconds: float = config.REANCHOR_COOLDOWN_S,
    ):
        self.hold_seconds = hold_seconds
        self.stillness_max_delta = stillness_max_delta
        self.cooldown_seconds = cooldown_seconds

        self._dwell_start: Optional[float] = None
        self._last_anchors: Optional[Dict[str, Tuple[float, float]]] = None
        self._accum_anchors: Dict[str, List[Tuple[float, float]]] = {}
        self._accum_thumbs: List[Tuple[float, float]] = []
        self._last_reanchor_time: float = -float("inf")
        self.status_reason: str = "Need 2 hands"

    def reset_dwell(self):
        self._dwell_start = None
        self._last_anchors = None
        self._accum_anchors.clear()
        self._accum_thumbs.clear()

    def update_dwell(
        self,
        result: FrameResult,
        timestamp: float,
        had_taps: bool = False,
    ) -> Optional[Tuple[Dict[str, Tuple[float, float]], Tuple[float, float]]]:
        """
        Feed one frame. Returns averaged (anchors, thumb_mid) once both hands
        have held a clean, still home-row pose for `hold_seconds`, else None.
        """
        if had_taps:
            self.reset_dwell()
            self.status_reason = "Hold still (tap detected)"
            return None

        pose, reason = _extract_home_row_pose_with_reason(result)
        if pose is None:
            self.reset_dwell()
            self.status_reason = reason
            return None

        anchors, thumb_mid = pose
        if self._last_anchors is not None:
            max_move = max(
                math.hypot(
                    anchors[ch][0] - self._last_anchors[ch][0],
                    anchors[ch][1] - self._last_anchors[ch][1],
                )
                for ch in _HOME_ROW_ORDER
            )
            if max_move > self.stillness_max_delta:
                self.reset_dwell()
                self.status_reason = "Hold hands steady"

        if self._dwell_start is None:
            self._dwell_start = timestamp

        self._last_anchors = anchors
        for ch, pt in anchors.items():
            self._accum_anchors.setdefault(ch, []).append(pt)
        self._accum_thumbs.append(thumb_mid)

        if (timestamp - self._dwell_start) < self.hold_seconds:
            self.status_reason = "Hold steady..."
            return None

        self.status_reason = "Captured!"

        averaged_anchors = {
            ch: (
                sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts),
            )
            for ch, pts in self._accum_anchors.items()
        }
        avg_thumb = (
            sum(p[0] for p in self._accum_thumbs) / len(self._accum_thumbs),
            sum(p[1] for p in self._accum_thumbs) / len(self._accum_thumbs),
        )
        return averaged_anchors, avg_thumb

    def dwell_progress(self, timestamp: float) -> float:
        if self._dwell_start is None or self.hold_seconds <= 0:
            return 0.0
        return max(0.0, min(1.0, (timestamp - self._dwell_start) / self.hold_seconds))

    def try_auto_reanchor(
        self,
        mapper: KeyMapper,
        result: FrameResult,
        timestamp: float,
        had_taps: bool = False,
    ) -> Optional[Tuple[float, float]]:
        """
        Check if hands have settled at a shifted home-row position and shift
        `mapper` accordingly. Returns (dx, dy) if re-anchored, else None.
        """
        if (timestamp - self._last_reanchor_time) < self.cooldown_seconds:
            self.reset_dwell()
            return None

        settled = self.update_dwell(result, timestamp=timestamp, had_taps=had_taps)
        if settled is None:
            return None

        anchors, _ = settled
        shift = self._compute_validated_shift(mapper, anchors)
        self.reset_dwell()
        if shift is None:
            return None

        dx, dy = shift
        min_shift = config.REANCHOR_MIN_SHIFT_PITCHES * mapper.key_pitch
        if math.hypot(dx, dy) < min_shift:
            return None

        mapper.shift_layout(dx, dy)
        self._last_reanchor_time = timestamp
        return (dx, dy)

    def force_reanchor(
        self, mapper: KeyMapper, result: FrameResult, timestamp: float
    ) -> Optional[Tuple[float, float]]:
        """Immediately shift `mapper` to the current 2-hand home-row pose."""
        pose = extract_home_row_pose(result)
        if pose is None:
            return None
        anchors, _ = pose
        shift = self._compute_validated_shift(mapper, anchors)
        if shift is None:
            return None
        dx, dy = shift
        mapper.shift_layout(dx, dy)
        self._last_reanchor_time = timestamp
        self.reset_dwell()
        return (dx, dy)

    @staticmethod
    def _compute_validated_shift(
        mapper: KeyMapper, anchors: Dict[str, Tuple[float, float]]
    ) -> Optional[Tuple[float, float]]:
        target_centroid = mapper.home_row_centroid()
        if target_centroid is None:
            return None

        # Verify current span matches calibrated scale before shifting.
        observed_span = math.hypot(
            anchors[";"][0] - anchors["a"][0],
            anchors[";"][1] - anchors["a"][1],
        )
        observed_pitch = observed_span / 9.0
        cal_pitch = max(mapper.key_pitch_x, 1e-4)
        if not (0.65 * cal_pitch <= observed_pitch <= 1.45 * cal_pitch):
            return None

        obs_cx = sum(anchors[ch][0] for ch in _HOME_ROW_ORDER) / len(_HOME_ROW_ORDER)
        obs_cy = sum(anchors[ch][1] for ch in _HOME_ROW_ORDER) / len(_HOME_ROW_ORDER)
        return (obs_cx - target_centroid[0], obs_cy - target_centroid[1])
