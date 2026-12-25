"""Settings the photographer picks in the app: shoot type and strictness.

Sharpness thresholds are in the units of checks.TechnicalResult.sharpness.
Each photo is judged two ways: against a fixed floor (is it usable at all?)
and against the rest of the same shoot (is it much softer than its siblings?).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    # absolute sharpness floors
    reject_below: float
    review_below: float
    # fraction of the shoot's median sharpness
    rel_reject_below: float
    rel_review_below: float
    # exposure: fraction of blown highlights that sends a photo to review
    highlight_review: float      # share of the frame pure white, judged only when there is no face
    # very dark frames go to review (RAW can often rescue them)
    dark_luma_review: float
    # phase 2: are closed eyes a reason to reject?
    eyes_matter: bool
    # landscapes judge the whole frame, not only the sharpest part
    judge_whole_frame: bool
    # check faces at all (focus on faces, closed eyes)
    judge_faces: bool = True
    # which rituals are the ⭐ very important moments
    wedding_style: str = "Tamil Hindu"
    # 0.8 gentle, 1.0 normal, 1.2 strict: already in the limits above, also shifts the overall check
    strictness: float = 1.0


PRESETS: dict[str, Preset] = {
    p.key: p
    for p in [
        Preset("wedding", "Wedding / portrait", 0.15, 0.24, 0.45, 0.65, 0.15, 22, True, False),
        Preset("event", "Event / party", 0.14, 0.22, 0.42, 0.62, 0.15, 20, True, False),
        Preset("sports", "Sports / action", 0.15, 0.24, 0.45, 0.65, 0.12, 22, False, False),
        Preset("wildlife", "Wildlife / birds", 0.17, 0.26, 0.50, 0.70, 0.10, 20, False, False),
        Preset("landscape", "Landscape / architecture", 0.17, 0.26, 0.50, 0.70, 0.08, 18, False, True, False),
        Preset("general", "General", 0.15, 0.23, 0.45, 0.65, 0.12, 20, True, False),
    ]
}

STRICTNESS = {"gentle": 0.8, "normal": 1.0, "strict": 1.2}


def get_preset(shoot: str = "general", strictness: str = "normal", wedding_style: str = "Tamil Hindu") -> Preset:
    if shoot not in PRESETS:
        raise ValueError(f"unknown shoot type {shoot!r}; choose from {', '.join(PRESETS)}")
    if strictness not in STRICTNESS:
        raise ValueError(f"unknown strictness {strictness!r}; choose from {', '.join(STRICTNESS)}")
    f = STRICTNESS[strictness]
    p = PRESETS[shoot]
    return replace(
        p,
        reject_below=p.reject_below * f,
        review_below=p.review_below * f,
        rel_reject_below=min(p.rel_reject_below * f, 0.9),
        rel_review_below=min(p.rel_review_below * f, 0.95),
        highlight_review=p.highlight_review / f,
        wedding_style=wedding_style,
        strictness=f,
    )
