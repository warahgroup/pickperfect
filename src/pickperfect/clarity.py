"""Is this photo visibly blurred? A learned check for missed focus and shake.

The older measure (checks.py) counts fine detail and compares it with the rest
of the shoot. That fails on smooth things (veils, make-up, plain walls) and on
photos full of texture, where a shaken frame still has plenty of edges.

Here DINOv2 (already in the app for finding duplicates) looks at small cut-outs
at normal viewing size: each main face, and the sharpest patch of the frame. A
small set of weights, trained on about 1,800 photos that were blurred and shaken
on purpose and about 590 real ones judged by eye, turns that into one number:
below 0 clear, above 0 blurred. It does not depend on the other photos of the
shoot. Runs on this PC.

The same file also spots over-bright photos: `burnt_out` compares the light and
the clipped colours of the frame and faces with photos brightened on purpose.
Counting pure white alone misses burnt skin, where only the red channel clips.

clarity_weights.npz also holds the small weights of eyes.py (shut_*, open_*) and
judge.py (moment_*, look_*).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import checks

VIEW_LONG_SIDE = 1024      # the size the weights were trained at: a photo filling a laptop screen
CROP = 224
MAX_FACES = 4
MIN_FACE_PX = 30           # at viewing size

_weights: dict[str, np.ndarray] | None = None


def _load() -> dict[str, np.ndarray]:
    global _weights
    if _weights is None:
        with np.load(Path(__file__).with_name("clarity_weights.npz")) as z:
            _weights = {k: z[k] for k in z.files}
    return _weights


def _crop(bgr: np.ndarray, cx: float, cy: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    if min(h, w) < CROP:
        bgr = cv2.copyMakeBorder(bgr, 0, max(CROP - h, 0), 0, max(CROP - w, 0), cv2.BORDER_REFLECT)
        h, w = bgr.shape[:2]
    x = int(min(max(cx - CROP / 2, 0), w - CROP))
    y = int(min(max(cy - CROP / 2, 0), h - CROP))
    return bgr[y:y + CROP, x:x + CROP]


def _features(crops: list[np.ndarray]) -> np.ndarray:
    from .embeddings import _MEAN, _STD, _session

    out = []
    for c in crops:      # one at a time: the same input shape every time keeps DirectML fast
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = _session().run(None, {"pixel_values": ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]})[0][0]
        out.append(np.concatenate([t[0], t[1:].mean(0), t[1:].std(0)]))
    return np.stack(out).astype(np.float32)


def _sharpest_patch(view: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    scores, stds, boxes = checks._tile_scores(gray, checks.estimate_noise(gray))
    s = np.where(stds >= checks.MIN_TILE_STD, scores, 0.0)
    x, y, w, h = boxes[int(np.argmax(s if s.any() else stds))]
    return x + w / 2, y + h / 2


def measure(bgr: np.ndarray, faces: list[dict]) -> float:
    """Returns the blur score of the sharpest patch, and writes "blur" into each main face."""
    w = _load()
    s = min(1.0, VIEW_LONG_SIDE / max(bgr.shape[:2]))
    view = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    H, W = view.shape[:2]
    main = [f for f in faces if f["relative_size"] >= 0.3 and f["box"][2] * W >= MIN_FACE_PX]
    main = sorted(main, key=lambda f: f["size_rank"])[:MAX_FACES]
    crops = [_crop(view, *_sharpest_patch(view))]
    crops += [_crop(view, (f["box"][0] + f["box"][2] / 2) * W, (f["box"][1] + f["box"][3] * 0.42) * H) for f in main]
    x = _features(crops)
    for f, v in zip(main, x[1:]):
        f["blur"] = round(float(v @ w["face_w"] + w["face_b"]), 2)
    return round(float(x[0] @ w["tile_w"] + w["tile_b"]), 2)


def _light_stats(view: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> tuple[list[float], list[float] | None]:
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    levels = np.percentile(gray[::2, ::2], (5, 25, 50, 75, 95)) / 255
    frame = [float((view.min(2) >= 248).mean()), float((view.max(2) >= 252).mean()), *map(float, levels)]
    faces = []
    for x, y, w, h in boxes[:MAX_FACES]:
        skin = view[int(max(y + h * 0.2, 0)):int(y + h * 0.8), int(max(x + w * 0.2, 0)):int(x + w * 0.8)]
        if skin.size < 30:
            continue
        g = cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY).astype(np.float32)
        faces.append([g.mean() / 255, (skin.min(2) >= 248).mean(), (skin.max(2) >= 252).mean(),
                      np.percentile(g, 25) / 255, g.std() / 255])
    return frame, ([float(v) for v in np.mean(faces, 0)] if faces else None)


def burnt_out(bgr: np.ndarray, faces: list[dict]) -> dict[str, float]:
    """How much this looks like a photo shot too bright. "score" above 0 means over-bright.
    With faces, "skin" and "skin_clipped" say how bright they are and how much colour is lost there."""
    w = _load()
    s = min(1.0, VIEW_LONG_SIDE / max(bgr.shape[:2]))
    view = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    H, W = view.shape[:2]
    main = sorted((f for f in faces if f["relative_size"] >= 0.3 and f["box"][2] >= 0.04), key=lambda f: f["size_rank"])
    frame, skin = _light_stats(view, [(f["box"][0] * W, f["box"][1] * H, f["box"][2] * W, f["box"][3] * H) for f in main])
    x = np.array(frame + (skin or []), np.float32)
    x = np.concatenate([x, x ** 2, np.sqrt(x)])
    kind = "bright_face" if skin else "bright_frame"
    out = {"score": round(float(x @ w[kind + "_w"] + w[kind + "_b"]), 2), "middle": round(frame[4], 3)}
    if skin:
        out.update(skin=round(skin[0], 3), skin_clipped=round(skin[2], 3))
    return out
