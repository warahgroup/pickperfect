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
    group: int | None = None       # burst / duplicate group number
    group_size: int = 1
    best_in_group: bool = False
    score: float = 0.0
    taste: float | None = None     # 0..1, from the "learn my style" model

    def worsen(self, to: str, reason: str) -> None:
        if _ORDER[to] > _ORDER[self.verdict]:
            self.verdict = to
        self.reasons.append(reason)


def _sharp(m: dict, preset: Preset) -> float:
    return m["sharpness_global"] * 2.0 if preset.judge_whole_frame else m["sharpness"]


def _blur_kind(m: dict) -> str:
    return "motion blur / camera shake" if m["blur_anisotropy"] >= 0.7 else "out of focus"


MAIN_FACE_MIN_WIDTH = 0.04   # face at least 4% of the frame width
MAIN_FACE_MIN_REL = 0.30     # and at least 30% of the largest face's area
FACE_ABS_REJECT = 0.10
FACE_ABS_REVIEW = 0.15


SMILING = 0.35     # MediaPipe smile score above which a face counts as smiling


def people_summary(m: dict) -> tuple[int, int, int]:
    """(faces found, faces smiling, faces whose smile could be read)."""
    faces = m.get("faces") or []
    read = [f for f in faces if f.get("smile") is not None]
    return len(faces), sum(1 for f in read if f["smile"] >= SMILING), len(read)


def _main_faces(m: dict) -> list[tuple[int, dict]]:
    return [(i, f) for i, f in enumerate(m.get("faces") or [])
            if f["box"][2] >= MAIN_FACE_MIN_WIDTH and f["relative_size"] >= MAIN_FACE_MIN_REL]


def _face_focus(f: dict) -> float:
    return f["eye_sharpness"] if f.get("eye_sharpness") is not None else f["face_sharpness"]


def _faces_verdict(v: "Verdict", m: dict, preset: Preset, face_median: float | None) -> None:
    faces = m.get("faces") or []
    if not faces:
        return
    main = _main_faces(m)
    main_ids = {i for i, _ in main}
    n = len(faces)
    for i, f in enumerate(faces):
        who = "the main face" if n == 1 else f"face {i + 1} of {n}"
        if f.get("eyes_closed"):
            if i in main_ids and preset.eyes_matter:
                v.worsen(REJECT, f"eyes closed on {who}")
            else:
                v.worsen(REVIEW, f"eyes closed on {who}")
        elif f.get("one_eye_closed") and i in main_ids:
            v.worsen(REVIEW, f"one eye closed or half-blink on {who}")
    for i, f in main:
        who = "the main face" if n == 1 else f"face {i + 1} of {n}"
        s = _face_focus(f)
        rel = s / face_median if face_median else 1.0
        if s < FACE_ABS_REJECT or rel < preset.rel_reject_below:
            v.worsen(REJECT, f"{who} is out of focus")
        elif s < FACE_ABS_REVIEW or rel < preset.rel_review_below:
            v.worsen(REVIEW, f"{who} is slightly soft")


FACE_BLOWN_REVIEW = 0.20      # a fifth of the skin pure white
FACE_BRIGHT_REVIEW = 225      # mean face brightness (0-255)
FACE_DARK_REVIEW = 35
WHOLE_FRAME_WASHED = 0.45     # even with good faces, a frame this white is worth a look


def _exposure_verdict(v: "Verdict", m: dict, preset: Preset) -> None:
    """With people, exposure is judged on their faces: a bright white backdrop,
    window or stage light behind them is not a mistake. Without people, on the
    whole frame."""
    lit = [f for _, f in _main_faces(m) if f.get("luma") is not None]
    if lit:
        blown = max(f.get("blown") or 0.0 for f in lit)
        bright = max(f["luma"] for f in lit)
        dark = min(f["luma"] for f in lit)
        if blown > FACE_BLOWN_REVIEW or bright > FACE_BRIGHT_REVIEW:
            v.worsen(REVIEW, "overexposed faces: bright skin has lost detail")
        elif dark < FACE_DARK_REVIEW:
            v.worsen(REVIEW, "faces are very dark: check if they can be brightened")
        if m["highlights_clipped"] > WHOLE_FRAME_WASHED:
            v.worsen(REVIEW, f"very bright: {m['highlights_clipped']:.0%} of the frame is pure white")
        return
    if m["highlights_clipped"] > preset.highlight_review:
        v.worsen(REVIEW, f"overexposed: {m['highlights_clipped']:.0%} of the frame is pure white with no detail")
    if m["mean_luma"] < preset.dark_luma_review and m["shadows_clipped"] > 0.3:
        v.worsen(REVIEW, "very dark: check if it can be rescued")


TASTE_REVIEW_BELOW = 0.15
SUBJECT_ABS_REJECT = 0.10


def _subject_verdict(v: "Verdict", m: dict, preset: Preset, subj_median: float | None) -> None:
    """No clear face: judge focus on the main subject (bird, dog, car, person from behind)."""
    subj = m.get("subject")
    if not subj or _main_faces(m):
        return
    s = subj["sharpness"]
    rel = s / subj_median if subj_median else 1.0
    what = subj["label"]
    if s < SUBJECT_ABS_REJECT or rel < preset.rel_reject_below:
        v.worsen(REJECT, f"the main subject ({what}) is out of focus")
    elif rel < preset.rel_review_below:
        v.worsen(REVIEW, f"the main subject ({what}) is slightly soft")


def _reasons_verdict(v: "Verdict", m: dict, reason_model) -> None:
    """Your own reasons, learned during Teach me."""
    from .reasons import CLASSIFIER_REJECT, MIN_FOR_REJECT, reason_label

    for key, strength, how in reason_model.explain(m):
        label = reason_label(key).lower()
        check = next((c for c in reason_model.checks if c.key == key), None)
        sure = how == "classifier" and strength >= CLASSIFIER_REJECT and check is not None and check.examples >= MIN_FOR_REJECT
        v.worsen(REJECT if sure else REVIEW, f"looks like photos you rejected for: {label}")


def decide_all(measurements: dict[str, dict], preset: Preset, style_model=None, reason_model=None) -> dict[str, Verdict]:
    """measurements: path -> TechnicalResult.as_dict(). Judged as one shoot."""
    if not measurements:
        return {}
    shoot_median = median(_sharp(m, preset) for m in measurements.values()) or 1e-6
    face_scores = [_face_focus(f) for m in measurements.values() for _, f in _main_faces(m)]
    face_median = median(face_scores) if len(face_scores) >= 3 else None
    subj_scores = [m["subject"]["sharpness"] for m in measurements.values() if m.get("subject") and not _main_faces(m)]
    subj_median = median(subj_scores) if len(subj_scores) >= 3 else None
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

        _exposure_verdict(v, m, preset)
        if preset.judge_faces:
            _faces_verdict(v, m, preset, face_median)
        if not preset.judge_whole_frame:
            _subject_verdict(v, m, preset, subj_median)
        if style_model is not None:
            from .style import features

            f = features(m)
            if f is not None:
                v.taste = round(float(style_model.p_keep(f[None])[0]), 3)
                if v.verdict == KEEP and v.taste < TASTE_REVIEW_BELOW:
                    v.worsen(REVIEW, f"not your usual style (taste match {v.taste:.0%})")
        if reason_model is not None:
            _reasons_verdict(v, m, reason_model)
        out[path] = v
    _apply_groups(out, measurements)
    return out


def _closed(m: dict) -> int:
    return sum(1 for f in (m.get("faces") or []) if f.get("eyes_closed"))


def _why_best(best: str, members: list[str], measurements: dict[str, dict]) -> str:
    """Why this one won, in words: eyes, smiles, sharpness."""
    mb = measurements[best]
    others = [measurements[p] for p in members if p != best]
    why = []
    n, smiling, read = people_summary(mb)
    if n:
        if _closed(mb) == 0 and any(_closed(o) for o in others):
            why.append("all eyes open (others have a blink)")
        elif _closed(mb) == 0 and n > 1:
            why.append("all eyes open")
        if read and smiling and smiling >= max(people_summary(o)[1] for o in others):
            why.append("everyone smiling" if smiling == read and read > 1 else
                       ("smiling" if read == 1 else f"most smiles ({smiling} of {read})"))
    if mb.get("sharpness", 0) >= max(o.get("sharpness", 0) for o in others):
        why.append("sharpest")
    return (": " + ", ".join(why)) if why else ""


def _apply_groups(out: dict[str, Verdict], measurements: dict[str, dict]) -> None:
    from .groups import CLOSE_CALL, find_groups, name, rank_group

    for gi, members in enumerate(find_groups(measurements)):
        tiers = {p: _ORDER[out[p].verdict] for p in members}
        g = rank_group(members, measurements, tiers, {p: out[p].taste for p in members})
        for p in members:
            v = out[p]
            v.group, v.group_size, v.score = gi, len(members), round(g.scores[p], 3)
            v.best_in_group = p == g.best
        if len(members) == 1:
            continue
        best_v = out[g.best]
        best_v.reasons.append(f"best of {len(members)} similar photos" + _why_best(g.best, members, measurements))
        for p in members:
            if p == g.best or out[p].verdict == REJECT:
                continue
            gap = (g.scores[g.best] - g.scores[p]) / max(abs(g.scores[g.best]), 1e-6)
            if gap <= CLOSE_CALL and out[p].verdict == best_v.verdict:
                out[p].worsen(REVIEW, f"almost as good as {name(g.best)}: you choose")
            else:
                out[p].worsen(REJECT, f"weaker duplicate of {name(g.best)}")


def cull_to_target(verdicts: dict[str, Verdict], target: int, manual: dict[str, str] | None = None) -> dict[str, str]:
    """"Keep only the best N": returns new verdicts for photos that change.

    Your own decisions are never changed and count toward N. Rejects stay
    rejected. The rest are ranked by score (best-of-burst first, then the
    frame score, then your style), the top ones are kept and the other keeps
    move to Review, so nothing good is thrown away.
    """
    manual = manual or {}
    fixed_keeps = sum(1 for v in manual.values() if v == KEEP)
    slots = max(target - fixed_keeps, 0)
    pool = [p for p, v in verdicts.items() if p not in manual and v.verdict != REJECT]
    pool.sort(key=lambda p: (verdicts[p].best_in_group, verdicts[p].verdict == KEEP,
                             verdicts[p].score + (verdicts[p].taste or 0.0)), reverse=True)
    chosen = set(pool[:slots])
    changes: dict[str, str] = {}
    for p in pool:
        new = KEEP if p in chosen else (REVIEW if verdicts[p].verdict == KEEP else verdicts[p].verdict)
        if new != verdicts[p].verdict:
            changes[p] = new
    return changes
