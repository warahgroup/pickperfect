"""One check that weighs everything together: is this a photo worth keeping?

The other checks look at one thing at a time: light, focus, eyes, who is in the
frame. Each has to be careful, so a photo that is a little dark, a little soft
and shows mostly backs passes all of them. And one check that is wrong on its
own (dark skin read as "too dark", a guest read as "a stranger") used to be
enough to lose a good photo.

This one reads what the scan already measured, runs no model of its own and
gives one number: below 0 the photo is more likely good, above 0 more likely
bad. Two small sets of weights read the picture itself (the SigLIP 2 and DINOv2
embeddings). Their answers go, together with the light, focus, eye and people
measurements, into a set of small decision trees and one linear model. It was
trained on about 1,370 real event photos judged by eye and about 560 spoiled on
purpose (blur, shake, too bright, too dark). It does not depend on the other
photos of the shoot, so it works the same on ten photos and on ten thousand.

decide.py uses it to confirm or soften the other checks and to catch what they
miss. It never overrules a blink, a very important moment, the photographer's
own style or the "straighten instead of reject" rule.
"""

from __future__ import annotations

import numpy as np

NAMES = ("blur_frame", "blur_best", "blur_main", "burnt", "skin_clipped", "middle", "white_point", "mean", "shadows",
         "highlights", "contrast", "colour", "face_dark", "face_bright", "shut", "open", "main_faces", "all_faces",
         "smiles", "widest_face", "who0", "who1", "who2", "who3", "who4", "who5", "who6", "who7", "nobody_found")
_UNKNOWN_BLUR = -3.0       # no patch could be judged


def numbers(m: dict) -> list[float]:
    """What the scan measured on one photo, in the order of NAMES."""
    from .decide import _clarity, _main_faces, people_summary
    from .judge import _who_is_seen

    main = [f for _, f in _main_faces(m)]
    faces = m.get("faces") or []
    burnt = m.get("burnt") or {}
    who = _who_is_seen(m)
    luma = [f["luma"] for f in main if f.get("luma") is not None]
    opened = [f["open"] for f in main if f.get("open") is not None]
    frame = m["blur"] if m.get("blur") is not None else _UNKNOWN_BLUR
    best = _clarity(m)
    return [float(x) for x in (
        frame,
        best if best is not None else _UNKNOWN_BLUR,
        main[0]["blur"] if main and main[0].get("blur") is not None else frame,
        burnt.get("score", -3.0), burnt.get("skin_clipped", 0.0), burnt.get("middle", 0.4),
        m.get("luma_p99", 255.0) / 255, m["mean_luma"] / 255, m["shadows_clipped"], m["highlights_clipped"],
        m.get("contrast", 0.5), m.get("saturation", 0.3),
        min(luma) / 255 if luma else 0.45, max(luma) / 255 if luma else 0.45,
        main[0]["shut"] if main and main[0].get("shut") is not None else -2.0,
        min(opened) if opened else 1.0,
        min(len(main), 6) / 6, min(len(faces), 12) / 12, min(people_summary(m)[1], 4) / 4,
        max((f["box"][2] for f in faces), default=0.0),
        *(who or [0.0] * 8), who is None)]


def _trees(x: np.ndarray, w: dict) -> np.ndarray:
    """Sum of the leaves each row lands in. all_feature is -1 on a leaf."""
    feature, limit, left, right, value = (w[k] for k in ("all_feature", "all_limit", "all_left", "all_right", "all_value"))
    row, tree = np.arange(len(x))[:, None], np.arange(len(feature))[None, :]
    at = np.zeros((len(x), len(feature)), np.int64)
    for _ in range(feature.shape[1]):
        f = feature[tree, at]
        if (f < 0).all():
            break
        step = np.where(x[row, np.maximum(f, 0)] <= limit[tree, at], left[tree, at], right[tree, at])
        at = np.where(f < 0, at, step)
    return value[tree, at].sum(axis=1)


def combine(table: np.ndarray, picture: np.ndarray, w: dict) -> np.ndarray:
    """table: rows of numbers(). picture: the SigLIP 2 and DINOv2 embeddings side by side."""
    x = np.concatenate([table, picture @ w["all_head_w"].T + w["all_head_b"]], axis=1).astype(np.float32)
    squares = np.clip(x, -6, 6) ** 2
    line = np.concatenate([x, squares], axis=1) @ w["all_line_w"] + w["all_line_b"]
    return (2 * (_trees(x.astype(np.float64), w) + w["all_tree_b"]) + line) / 3


def score(measurements: dict[str, dict]) -> dict[str, float]:
    """path -> the overall number. Photos without both embeddings are left out."""
    from . import clarity
    from .embeddings import unpack

    paths = [p for p, m in measurements.items() if m.get("siglip") and m.get("embedding")]
    w = clarity._load()
    if not paths or "all_head_w" not in w:
        return {}
    out: dict[str, float] = {}
    for i in range(0, len(paths), 512):      # a few hundred at a time: 20,000 photos stay small in memory
        part = paths[i:i + 512]
        table = np.array([numbers(measurements[p]) for p in part], np.float32)
        picture = np.stack([np.concatenate([unpack(measurements[p]["siglip"]), unpack(measurements[p]["embedding"])])
                            for p in part])
        out.update({p: round(float(s), 2) for p, s in zip(part, combine(table, picture, w))})
    return out
