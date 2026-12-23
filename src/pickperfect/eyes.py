"""Shut, looking down, or open? A learned check for the eyes of each main face.

MediaPipe's blink score alone cannot tell a blink from a person looking down at
their hands, or from a big laugh: all three lower the lids. Here DINOv2 (already
in the app) looks at a straightened cut-out of both eyes, and a small set of
weights, trained on about 600 real eye pairs judged by eye, combines that with
the MediaPipe scores into two numbers: "shut" and "open", above 0 meaning yes.
Runs on this PC.
"""

from __future__ import annotations

import cv2
import numpy as np

CROP = 224
SPAN = 2.1              # the cut-out is this many eye distances wide
MIN_EYE_DISTANCE = 12   # pixels between the eyes; below this the lids cannot be read


def straightened(img: np.ndarray, eye_a: np.ndarray, eye_b: np.ndarray) -> np.ndarray | None:
    """Both eyes, level and centred, as a 224 px square."""
    left, right = sorted((eye_a.mean(0), eye_b.mean(0)), key=lambda p: p[0])
    (cx, cy), d = (left + right) / 2, right - left
    dist = float(np.hypot(*d))
    if dist < MIN_EYE_DISTANCE:
        return None
    r = dist * SPAN      # enough to turn the square without empty corners
    x0, y0 = max(int(cx - r), 0), max(int(cy - r), 0)
    part = img[y0:int(cy + r) + 1, x0:int(cx + r) + 1]
    s = CROP / (dist * SPAN)
    if s < 0.7:          # shrink first: warpAffine alone would skip pixels on large files
        part = cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cx, cy, x0, y0, s = cx * s, cy * s, x0 * s, y0 * s, 1.0
    cx, cy = cx - x0, cy - y0
    cos, sin = d / dist * s
    m = np.array([[cos, sin, CROP / 2 - cos * cx - sin * cy], [-sin, cos, CROP / 2 + sin * cx - cos * cy]], np.float32)
    return cv2.warpAffine(part, m, (CROP, CROP), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def read(img: np.ndarray, eye_a: np.ndarray, eye_b: np.ndarray, expression: dict[str, float]) -> tuple[float, float] | None:
    """(shut, open) for one face, or None when the eyes are too small to read.
    `expression` holds MediaPipe's scores by name."""
    from . import clarity

    crop = straightened(img, eye_a, eye_b)
    if crop is None:
        return None
    e = lambda name: float(expression.get(name, 0.0))
    pair = lambda name: (e(name + "Left") + e(name + "Right")) / 2
    x = np.concatenate([clarity._features([crop])[0], np.array(
        [*sorted((e("eyeBlinkLeft"), e("eyeBlinkRight"))), pair("eyeLookDown"), pair("eyeSquint"), pair("mouthSmile")],
        np.float32)])
    w = clarity._load()
    return round(float(x @ w["shut_w"] + w["shut_b"]), 2), round(float(x @ w["open_w"] + w["open_b"]), 2)
