"""The part that judges how good a *moment* is (not focus or exposure).

Kept behind one small interface so a stronger model can replace it later
without touching the rest of the app:

    judge = get_judge()                       # the default
    scores = judge.score(measurements)        # path -> MomentScore

A judge only reads what the scan already measured (the SigLIP 2 image
embedding today). Every score is turned into a z-score inside the shoot, so
"weak" always means weak *compared with the rest of this wedding*, never
against some fixed number that suits one camera and not another.

Everything runs on this PC. No cloud calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Protocol

import numpy as np


@dataclass
class MomentScore:
    raw: float                 # the judge's own number, higher = better photo
    z: float                   # compared with this shoot: 0 = typical, -2 = clearly weaker than most
    looks_like: str | None     # the judge's best guess at what is wrong, in words ("strangers walking past")
    nobody: float | None = None    # learned: above 0 there is likely nobody to look at (backs, hidden faces, a
    #                                loose crowd). Judged on the photo alone, so it also works on small shoots


class Judge(Protocol):
    name: str

    def score(self, measurements: dict[str, dict]) -> dict[str, MomentScore]: ...


# ----------------------------------------------------------------- SigLIP 2 zero-shot (default)

GOOD = [
    "a beautiful professional wedding photograph",
    "a happy smiling couple",
    "a sharp well-lit portrait of a person looking at the camera",
    "an emotional candid moment between family members",
    "a well-composed group photo of a family at a ceremony",
    "a bride in traditional jewellery and saree",
    "a close-up of a wedding ritual with hands and flowers",
]
BAD = {
    "strangers walking past": "random strangers walking past, nobody posing",
    "backs of people's heads": "the backs of people's heads",
    "someone blocking the view": "a person blocking the camera's view",
    "dark, dull frame": "a dark dull murky photo",
    "washed-out frame": "an overexposed washed out photo",
    "accidental shot": "an accidental photo of the floor or the ceiling",
    "empty scene": "an empty room with no people",
}


THINGS = ["a wedding cake", "flowers and wedding decoration", "a decorated table with flowers and candles",
          "food on a table", "a close-up of jewellery or rings", "a wedding venue with chairs",
          "a wedding invitation card", "shoes or a dress hanging", "a building or a room"]
PEOPLE = ["a portrait of a person", "a bride and groom", "a group of people", "people talking", "guests at a wedding",
          "a person's face", "people dancing", "people sitting at tables eating"]
THINGS_MARGIN = 0.01
_things_text: tuple[np.ndarray, np.ndarray] | None = None


def about_things(measurements: dict[str, dict]) -> set[str]:
    """Photos of decor, rings, cake, food or the venue. Guests in the background of these are not
    the subject, so their focus and their eyes do not decide the photo."""
    global _things_text
    from .embeddings import siglip_text_embed, unpack

    paths = [p for p, m in measurements.items() if m.get("siglip")]
    if not paths:
        return set()
    if _things_text is None:
        _things_text = siglip_text_embed(THINGS), siglip_text_embed(PEOPLE)
    x = np.stack([unpack(measurements[p]["siglip"]) for p in paths])
    margin = (x @ _things_text[0].T).max(axis=1) - (x @ _things_text[1].T).max(axis=1)
    return {p for p, d in zip(paths, margin) if d >= THINGS_MARGIN}


def _who_is_seen(m: dict) -> list[float] | None:
    """Do the biggest people in the frame show their faces, or their backs? None when nobody was found."""
    people = [b for b in m.get("people") or [] if b[2] * b[3] >= 0.01][:8]
    if not people:
        return None
    faces = m.get("faces") or []

    def face_of(b):
        inside = [f for f in faces
                  if b[0] - 0.02 <= f["box"][0] + f["box"][2] / 2 <= b[0] + b[2] + 0.02
                  and b[1] - 0.03 <= f["box"][1] + f["box"][3] / 2 <= b[1] + 0.6 * b[3]
                  and f["box"][2] >= 0.12 * b[2]]
        return max(inside, key=lambda f: f["box"][2] * f["box"][3], default=None)

    area = np.array([b[2] * b[3] for b in people])
    own = [face_of(b) for b in people]
    seen = np.array([f is not None for f in own], np.float32)
    looks = np.array([f is not None and f.get("blink_left") is not None for f in own], np.float32)   # eyes readable
    widest = max((f["box"][2] for f in faces if f.get("blink_left") is not None), default=0.0)
    return [area[0], seen[0], looks[0], float((area * seen).sum() / area.sum()),
            float((area * looks).sum() / area.sum()), len(people) / 8, widest, area[0] * (1 - looks[0])]


MIN_PHOTOS = 30     # fewer photos than this: too few to say what is typical for the shoot


def _robust_z(values: dict[str, float]) -> dict[str, float]:
    if len(values) < MIN_PHOTOS:
        return {k: 0.0 for k in values}
    med = median(values.values())
    mad = median(abs(v - med) for v in values.values()) * 1.4826 or 1e-6
    return {k: (v - med) / mad for k, v in values.items()}


class SiglipJudge:
    name = "siglip2-zero-shot"

    def __init__(self):
        self._text: tuple[np.ndarray, np.ndarray] | None = None

    def _prompts(self) -> tuple[np.ndarray, np.ndarray]:
        if self._text is None:
            from .embeddings import siglip_text_embed

            self._text = (siglip_text_embed(GOOD), siglip_text_embed(list(BAD.values())))
        return self._text

    def score(self, measurements: dict[str, dict]) -> dict[str, MomentScore]:
        from .embeddings import unpack

        paths = [p for p, m in measurements.items() if m.get("siglip")]
        if not paths:
            return {}
        try:
            good, bad = self._prompts()
        except Exception:
            return {}      # text model missing: judge nothing rather than judge wrong
        x = np.stack([unpack(measurements[p]["siglip"]) for p in paths])
        g, b = x @ good.T, x @ bad.T
        # the best two "good" matches against the best two "bad" ones
        raw = np.sort(g, axis=1)[:, -2:].mean(1) - np.sort(b, axis=1)[:, -2:].mean(1)
        # which "bad" description stands out for this photo compared with the shoot
        b_z = (b - np.median(b, axis=0)) / (np.median(np.abs(b - np.median(b, axis=0)), axis=0) * 1.4826 + 1e-6)
        names = list(BAD)
        from . import clarity

        w = clarity._load()
        nobody = x @ w["moment_w"] + w["moment_b"]
        for i, p in enumerate(paths):      # what the picture shows, then who shows their face in it
            who = _who_is_seen(measurements[p])
            if who is not None:
                nobody[i] = np.array([nobody[i], *who], np.float32) @ w["look_w"] + w["look_b"]
        z = _robust_z({p: float(r) for p, r in zip(paths, raw)})
        out = {}
        for i, p in enumerate(paths):
            k = int(np.argmax(b_z[i]))
            out[p] = MomentScore(round(float(raw[i]), 4), round(z[p], 2), names[k] if b_z[i, k] >= 2.0 else None,
                                 round(float(nobody[i]), 2))
        return out


_JUDGES = {"siglip": SiglipJudge}
_current: Judge | None = None


def get_judge(name: str = "siglip") -> Judge:
    """The moment judge. Add a new model to _JUDGES and pass its name to switch."""
    global _current
    if _current is None or getattr(_current, "_key", None) != name:
        _current = _JUDGES[name]()
        _current._key = name     # type: ignore[attr-defined]
    return _current
