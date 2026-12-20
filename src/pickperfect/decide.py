"""Turn measurements into Keep / Review / Reject, with plain-language reasons."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from .presets import Preset

KEEP, REVIEW, REJECT = "keep", "review", "reject"
_ORDER = {KEEP: 0, REVIEW: 1, REJECT: 2}

# What each verdict becomes in Lightroom / Capture One / darktable
RATING = {KEEP: 3, REVIEW: 2, REJECT: -1}   # -1 = "Rejected" flag in Lightroom and darktable
LABEL = {KEEP: "Green", REVIEW: "Yellow", REJECT: "Red"}


@dataclass
class Verdict:
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def worsen(self, to: str, reason: str) -> None:
        if _ORDER[to] > _ORDER[self.verdict]:
            self.verdict = to
        self.reasons.append(reason)


def _sharp(m: dict, preset: Preset) -> float:
    return m["sharpness_global"] * 2.0 if preset.judge_whole_frame else m["sharpness"]


def _blur_kind(m: dict) -> str:
    return "motion blur / camera shake" if m["blur_anisotropy"] >= 0.7 else "out of focus"


def decide_all(measurements: dict[str, dict], preset: Preset) -> dict[str, Verdict]:
    """measurements: path -> TechnicalResult.as_dict(). Judged as one shoot."""
    if not measurements:
        return {}
    shoot_median = median(_sharp(m, preset) for m in measurements.values()) or 1e-6
    out: dict[str, Verdict] = {}
    for path, m in measurements.items():
        v = Verdict(KEEP)
        s = _sharp(m, preset)
        rel = s / shoot_median
        if s < preset.reject_below:
            v.worsen(REJECT, f"blurry: {_blur_kind(m)}")
        elif rel < preset.rel_reject_below:
            v.worsen(REJECT, f"much softer than the rest of the shoot ({rel:.0%}): {_blur_kind(m)}")
        elif s < preset.review_below or rel < preset.rel_review_below:
            v.worsen(REVIEW, f"slightly soft ({rel:.0%} of shoot average)")

        if m["highlights_clipped"] > preset.highlight_review:
            v.worsen(REVIEW, f"overexposed: {m['highlights_clipped']:.0%} of the frame is blown out")
        if m["mean_luma"] < preset.dark_luma_review and m["shadows_clipped"] > 0.3:
            v.worsen(REVIEW, "very dark: check if it can be rescued")
        out[path] = v
    return out
