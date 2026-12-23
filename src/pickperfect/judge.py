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
        z = _robust_z({p: float(r) for p, r in zip(paths, raw)})
        out = {}
        for i, p in enumerate(paths):
            k = int(np.argmax(b_z[i]))
            out[p] = MomentScore(round(float(raw[i]), 4), round(z[p], 2), names[k] if b_z[i, k] >= 2.0 else None)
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
