"""Turn measurements into Keep / Review / Reject.

Every reason is written the way a photographer would explain it: what went
wrong (missed focus, camera shake, blink, clipped highlights...), where in the
frame, and the shooting settings that explain it (shutter speed against the
focal length, ISO in a dark venue, flash that did not fire).
"""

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
    star: str | None = None        # ⭐ very important moment (never rejected automatically)
    notes: list[str] = field(default_factory=list)   # what was checked and is fine, in photographer terms

    def worsen(self, to: str, reason: str) -> None:
        if _ORDER[to] > _ORDER[self.verdict]:
            self.verdict = to
        self.reasons.append(reason)


def _sharp(m: dict, preset: Preset) -> float:
    return m["sharpness_global"] * 2.0 if preset.judge_whole_frame else m["sharpness"]


MAIN_FACE_MIN_WIDTH = 0.04   # face at least 4% of the frame width
MAIN_FACE_MIN_REL = 0.30     # and at least 30% of the largest face's area
FACE_ABS_REJECT = 0.10
FACE_ABS_REVIEW = 0.15
SMILING = 0.35               # MediaPipe smile score above which a face counts as smiling

# ----------------------------------------------------------------- words


def shutter_text(t: float | None) -> str:
    if not t:
        return ""
    return f"1/{round(1 / t)} s" if t < 0.5 else f"{t:.1f} s".replace(".0 s", " s")


def settings_text(m: dict) -> str:
    """'1/250 s · f/2.8 · ISO 800 · 85 mm', from the file's EXIF."""
    sh = m.get("shot") or {}
    parts = []
    if sh.get("shutter_s"):
        parts.append(shutter_text(sh["shutter_s"]))
    if sh.get("aperture"):
        parts.append(f"f/{sh['aperture']:g}")
    if sh.get("iso"):
        parts.append(f"ISO {int(sh['iso'])}")
    if sh.get("focal_mm"):
        parts.append(f"{int(round(sh['focal_mm']))} mm")
    return " · ".join(parts)


def _handheld_limit(m: dict) -> float | None:
    """Slowest safe handheld shutter (1 / 35 mm-equivalent focal length)."""
    sh = m.get("shot") or {}
    f = sh.get("focal_35mm") or (sh.get("focal_mm") * 1.5 if sh.get("focal_mm") else None)
    return 1.0 / f if f else None


def _slow_shutter(m: dict) -> str:
    sh = m.get("shot") or {}
    t, limit = sh.get("shutter_s"), _handheld_limit(m)
    if t and limit and t > limit * 1.5:
        return f" at {shutter_text(t)}, slower than the ~{shutter_text(limit)} handheld limit for this lens"
    if t and t >= 1 / 60:
        return f" at {shutter_text(t)}"
    return ""


def _where(f: dict) -> str:
    x = f["box"][0] + f["box"][2] / 2
    return "left" if x < 0.3 else ("right" if x > 0.7 else "centre")


def _who(i: int, n: int, f: dict) -> str:
    return "the subject" if n == 1 else f"the person on the {_where(f)}" if _where(f) != "centre" else "the person in the centre"


def _ev(luma: float, target: float = 118.0) -> float:
    import math

    return math.log2(target / max(luma, 1.0))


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


# ----------------------------------------------------------------- checks


def _focus_verdict(v: "Verdict", m: dict, preset: Preset, shoot_median: float, gentle: float) -> None:
    s = _sharp(m, preset)
    rel = s / shoot_median
    shake = m["blur_anisotropy"] >= 0.7
    if shake:
        what = f"Camera shake: directional motion blur{_slow_shutter(m)}"
    else:
        what = "Missed focus: nothing in the frame is critically sharp" + _slow_shutter(m)
    if s < preset.reject_below * gentle:
        v.worsen(REJECT, what)
    elif rel < preset.rel_reject_below * gentle:
        v.worsen(REJECT, f"{what} (detail {rel:.0%} of this shoot's sharp frames)")
    elif s < preset.review_below * gentle or rel < preset.rel_review_below * gentle:
        v.worsen(REVIEW, f"Slightly soft: fine detail {rel:.0%} of this shoot's sharp frames"
                 + (" (slight shake)" if shake else ""))


def _faces_verdict(v: "Verdict", m: dict, preset: Preset, face_median: float | None, gentle: float) -> None:
    faces = m.get("faces") or []
    if not faces:
        return
    main = _main_faces(m)
    main_ids = {i for i, _ in main}
    n = len(faces)
    for i, f in enumerate(faces):
        who = _who(i, n, f)
        if f.get("eyes_closed"):
            if i in main_ids and preset.eyes_matter:
                v.worsen(REJECT, f"Blink: eyes closed on {who}")
            else:
                v.worsen(REVIEW, f"Blink: eyes closed on {who} (small in the frame)")
        elif f.get("one_eye_closed") and i in main_ids:
            v.worsen(REVIEW, f"Half-blink on {who}")
    frame_sharp = m.get("sharpness", 0)
    for i, f in main:
        who = _who(i, n, f)
        s = _face_focus(f)
        rel = s / face_median if face_median else 1.0
        if s < FACE_ABS_REJECT * gentle or rel < preset.rel_reject_below * gentle:
            if frame_sharp > 2.5 * s:
                v.worsen(REJECT, f"Missed focus on the eyes of {who}: focus landed on something else in the frame")
            else:
                v.worsen(REJECT, f"Eyes not sharp on {who}" + (_slow_shutter(m) or " (missed focus)"))
        elif s < FACE_ABS_REVIEW * gentle or rel < preset.rel_review_below * gentle:
            v.worsen(REVIEW, f"Eyes slightly soft on {who} ({rel:.0%} of this shoot's sharp faces)")
    # composition: the main face cut by the frame edge
    for i, f in main:
        x, y, w, h = f["box"]
        if f.get("size_rank", 1) == 0 and (x <= 0.004 or x + w >= 0.996 or y <= 0.004):
            v.worsen(REVIEW, f"Composition: {_who(i, n, f)}'s face is cut by the frame edge")


FACE_BLOWN_REVIEW = 0.20      # a fifth of the skin pure white
FACE_BRIGHT_REVIEW = 225      # mean face brightness (0-255)
FACE_DARK_REVIEW = 35
WHOLE_FRAME_WASHED = 0.45


def _exposure_verdict(v: "Verdict", m: dict, preset: Preset) -> None:
    """With people, exposure is judged on their faces (a white backdrop or stage
    light behind them is not a mistake). Without people, on the whole frame."""
    lit = [f for _, f in _main_faces(m) if f.get("luma") is not None]
    iso = (m.get("shot") or {}).get("iso")
    if lit:
        blown = max(f.get("blown") or 0.0 for f in lit)
        bright = max(f["luma"] for f in lit)
        dark = min(f["luma"] for f in lit)
        if blown > FACE_BLOWN_REVIEW or bright > FACE_BRIGHT_REVIEW:
            v.worsen(REVIEW, f"Overexposed skin: {blown:.0%} of the face is clipped to pure white "
                             f"(about {_ev(bright):+.1f} EV needed; clipped skin cannot be recovered)")
        elif dark < FACE_DARK_REVIEW:
            v.worsen(REVIEW, f"Underexposed faces: skin at {dark / 255:.0%} brightness, needs about {_ev(dark):+.1f} EV"
                     + (f"; pushing ISO {int(iso)} that far adds noise" if iso and iso >= 1600 else ""))
        if m["highlights_clipped"] > WHOLE_FRAME_WASHED:
            v.worsen(REVIEW, f"Very bright frame: {m['highlights_clipped']:.0%} clipped to pure white")
        return
    if m["highlights_clipped"] > preset.highlight_review:
        v.worsen(REVIEW, f"Highlights clipped: {m['highlights_clipped']:.0%} of the frame is pure white with no detail")
    if m["mean_luma"] < preset.dark_luma_review and m["shadows_clipped"] > 0.3:
        v.worsen(REVIEW, f"Severely underexposed: about {_ev(m['mean_luma']):+.1f} EV needed, "
                         f"{m['shadows_clipped']:.0%} of the frame crushed to black")


TILT_MIN, TILT_MAX, TILT_STRENGTH = 1.5, 10.0, 0.8
NOISY_ABS = 9.0              # noise level (0-255 scale) that shows as visible grain


def _frame_verdict(v: "Verdict", m: dict, noise_median: float) -> None:
    tilt, strength = abs(m.get("tilt_deg", 0.0)), m.get("tilt_strength", 0.0)
    if TILT_MIN <= tilt <= TILT_MAX and strength >= TILT_STRENGTH:
        v.worsen(REVIEW, f"Tilted frame: horizon / verticals {tilt:.1f}° off level (straighten in editing)")
    noise = m.get("noise", 0.0)
    iso = (m.get("shot") or {}).get("iso")
    if noise >= NOISY_ABS and noise >= 2.0 * max(noise_median, 1e-6):
        v.worsen(REVIEW, "Heavy noise: visible grain" + (f" at ISO {int(iso)}" if iso else "")
                 + ", much more than the rest of this shoot")


TASTE_REVIEW_BELOW = 0.15
SUBJECT_ABS_REJECT = 0.10


def _subject_verdict(v: "Verdict", m: dict, preset: Preset, subj_median: float | None, gentle: float) -> None:
    """No clear face: judge focus on the main subject (bird, dog, car, person from behind)."""
    subj = m.get("subject")
    if not subj or _main_faces(m):
        return
    s = subj["sharpness"]
    rel = s / subj_median if subj_median else 1.0
    what = subj["label"]
    if s < SUBJECT_ABS_REJECT * gentle or rel < preset.rel_reject_below * gentle:
        v.worsen(REJECT, f"Missed focus on the main subject ({what})" + _slow_shutter(m))
    elif rel < preset.rel_review_below * gentle:
        v.worsen(REVIEW, f"Main subject ({what}) slightly soft")


def _reasons_verdict(v: "Verdict", m: dict, reason_model) -> None:
    """Your own reasons, learned during Teach me."""
    from .reasons import CLASSIFIER_REJECT, MIN_FOR_REJECT, reason_label

    for key, strength, how in reason_model.explain(m):
        label = reason_label(key).lower()
        check = next((c for c in reason_model.checks if c.key == key), None)
        sure = how == "classifier" and strength >= CLASSIFIER_REJECT and check is not None and check.examples >= MIN_FOR_REJECT
        v.worsen(REJECT if sure else REVIEW, f"looks like photos you rejected for: {label}")


DARK_VENUE_ISO = 3200          # at or above this, sharpness is judged more gently
DARK_VENUE_GENTLE = 0.8


def _gentle(m: dict, noise_median: float) -> float:
    iso = (m.get("shot") or {}).get("iso") or 0
    noisy = m.get("noise", 0) >= max(6.0, 1.5 * noise_median)
    return DARK_VENUE_GENTLE if iso >= DARK_VENUE_ISO or noisy else 1.0


def good_notes(m: dict) -> list[str]:
    """What is right about a photo, in photographer terms (shown when nothing is wrong)."""
    notes = []
    main = _main_faces(m)
    n, smiling, read = people_summary(m)
    if main:
        k = len(main)
        notes.append("Eyes sharp and open" + ("" if k == 1 else f" on all {k} main faces"))
        lit = [f["luma"] for _, f in main if f.get("luma") is not None]
        if lit:
            notes.append(f"skin well exposed ({sum(lit) / len(lit) / 255:.0%})")
    elif m.get("subject"):
        notes.append(f"Main subject ({m['subject']['label']}) in focus")
    else:
        notes.append("Sharp, no faces in the frame")
    if not main or not any(f.get("luma") for _, f in main):
        notes.append("exposure good")
    if n:
        notes.append(f"{n} {'person' if n == 1 else 'people'}" + (f", {smiling} of {read} smiling" if read > 1 else
                                                                    (", smiling" if smiling else "")))
    st = settings_text(m)
    return [", ".join(notes) + "."] + ([st] if st else [])


def _missed_flash(out: dict[str, "Verdict"], measurements: dict[str, dict], times: dict[str, float]) -> None:
    """A dark frame between flash frames: the flash did not fire or recycle in time."""
    order = sorted(times, key=times.get)
    for i, p in enumerate(order):
        sh = measurements[p].get("shot") or {}
        if sh.get("flash_fired") is not False:
            continue
        near = [q for q in order[max(0, i - 4):i + 5] if q != p and abs(times[q] - times[p]) <= 30
                and (measurements[q].get("shot") or {}).get("flash_fired")]
        if len(near) >= 2:
            lum = sum(measurements[q]["mean_luma"] for q in near) / len(near)
            if measurements[p]["mean_luma"] * 1.8 < lum:
                stops = _ev(measurements[p]["mean_luma"], lum)
                out[p].worsen(REVIEW, f"Flash did not fire: {stops:.1f} stops darker than the flash frames around it")


def decide_all(measurements: dict[str, dict], preset: Preset, style_model=None, reason_model=None) -> dict[str, Verdict]:
    """measurements: path -> TechnicalResult.as_dict(). Judged as one shoot."""
    if not measurements:
        return {}
    shoot_median = median(_sharp(m, preset) for m in measurements.values()) or 1e-6
    face_scores = [_face_focus(f) for m in measurements.values() for _, f in _main_faces(m)]
    face_median = median(face_scores) if len(face_scores) >= 3 else None
    subj_scores = [m["subject"]["sharpness"] for m in measurements.values() if m.get("subject") and not _main_faces(m)]
    subj_median = median(subj_scores) if len(subj_scores) >= 3 else None
    noise_median = median(m.get("noise", 0.0) for m in measurements.values())
    out: dict[str, Verdict] = {}
    for path, m in measurements.items():
        v = Verdict(KEEP)
        gentle = _gentle(m, noise_median)
        _focus_verdict(v, m, preset, shoot_median, gentle)
        _exposure_verdict(v, m, preset)
        if preset.judge_faces:
            _faces_verdict(v, m, preset, face_median, gentle)
        if not preset.judge_whole_frame:
            _subject_verdict(v, m, preset, subj_median, gentle)
        _frame_verdict(v, m, noise_median)
        if style_model is not None:
            from .style import features

            f = features(m)
            if f is not None:
                v.taste = round(float(style_model.p_keep(f[None])[0]), 3)
                if v.verdict == KEEP and v.taste < TASTE_REVIEW_BELOW:
                    v.worsen(REVIEW, f"Not your usual style (matches your taste {v.taste:.0%})")
        if reason_model is not None:
            _reasons_verdict(v, m, reason_model)
        v.notes = good_notes(m)
        out[path] = v
    view, times = _clock_fixed(measurements)
    _missed_flash(out, measurements, times)
    _apply_groups(out, view)
    _apply_stars(out, view, preset, times)
    return out


def _clock_fixed(measurements: dict[str, dict]) -> tuple[dict[str, dict], dict[str, float]]:
    """Several cameras: line their clocks up, so the same moment from two
    cameras is judged as one burst (the best frame of either camera wins)."""
    import datetime as _dt

    view, times = measurements, {}
    cams = {m.get("camera") for m in measurements.values() if m.get("capture_time")}
    offsets: dict = {}
    if len(cams) > 1:
        try:
            from .arrange import camera_clocks

            offsets = {c.camera: c.offset_s for c in camera_clocks(measurements) if c.sure}
        except Exception:
            offsets = {}
    if any(offsets.values()):
        view = {}
        for p, m in measurements.items():
            off = offsets.get(m.get("camera") or "Unknown camera", 0.0)
            if off and m.get("capture_time"):
                t = _dt.datetime.fromisoformat(m["capture_time"]) + _dt.timedelta(seconds=off)
                view[p] = {**m, "capture_time": t.isoformat()}
            else:
                view[p] = m
    for p, m in view.items():
        if m.get("capture_time"):
            try:
                times[p] = _dt.datetime.fromisoformat(m["capture_time"]).timestamp()
            except ValueError:
                pass
    return view, times


_NOT_TECHNICAL = ("weaker duplicate", "almost as good", "⭐", "Best of")


def _apply_stars(out: dict[str, Verdict], measurements: dict[str, dict], preset: Preset,
                 times: dict[str, float]) -> None:
    """⭐ moments are never rejected automatically, and their best 2-3 frames are kept."""
    from .important import KEEP_PER_MOMENT, find_important

    try:
        stars = find_important(measurements, {p: v.score for p, v in out.items()}, preset.key, times)
    except Exception:
        return    # a missing model must never stop a cull
    by_group: dict = {}
    for p, star in stars.items():
        v = out[p]
        v.star = star.why
        if v.verdict == REJECT:
            v.verdict = REVIEW
            v.reasons.append(f"⭐ {star.why}: never rejected automatically, please check")
        else:
            v.reasons.insert(0, f"⭐ {star.why}")
        if v.group is not None:
            by_group.setdefault(v.group, []).append(p)
    # inside a ⭐ burst, frames that were only "weaker duplicates" come back: keep the best 2-3
    for g, ps in by_group.items():
        members = sorted((p for p in out if out[p].group == g), key=lambda p: -out[p].score)
        kept = 0
        for p in members:
            v = out[p]
            if kept >= KEEP_PER_MOMENT:
                break
            technical = [r for r in v.reasons if not r.startswith(_NOT_TECHNICAL)]
            if v.verdict == KEEP and not technical:
                kept += 1
            elif v.verdict in (REVIEW, REJECT) and not technical and any(
                    r.startswith("weaker duplicate") or r.startswith("almost as good") for r in v.reasons):
                v.verdict = KEEP
                v.reasons = [r for r in v.reasons if not r.startswith("weaker duplicate")
                             and not r.startswith("almost as good")] + ["⭐ also kept: one of the best frames of this moment"]
                kept += 1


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
        best_v.reasons.append(f"Best of {len(members)} similar frames" + _why_best(g.best, members, measurements))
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


# ----------------------------------------------------------------- summaries

_CATEGORIES = [
    ("Camera shake", "Camera shake"), ("Missed focus on the eyes", "Missed focus on eyes"),
    ("Eyes not sharp", "Missed focus on eyes"), ("Eyes slightly soft", "Soft eyes"),
    ("Missed focus on the main subject", "Missed focus"), ("Missed focus", "Missed focus"),
    ("Main subject", "Soft subject"), ("Slightly soft", "Slightly soft"), ("Blink", "Blink"),
    ("Half-blink", "Half-blink"), ("Composition", "Face cut at the edge"), ("Overexposed", "Overexposed"),
    ("Very bright", "Overexposed"), ("Highlights clipped", "Clipped highlights"),
    ("Underexposed", "Underexposed"), ("Severely underexposed", "Underexposed"), ("Tilted", "Tilted"),
    ("Heavy noise", "Noise"), ("Flash did not fire", "Missed flash"), ("Not your usual style", "Not your style"),
    ("weaker duplicate", "Weaker duplicate"), ("almost as good", "Similar frame"),
]


def reason_category(reason: str) -> str | None:
    """Short name of the problem a reason describes, for the 'why rejected' summary."""
    for prefix, name in _CATEGORIES:
        if reason.startswith(prefix):
            return name
    return None


def why_summary(verdicts: dict[str, "Verdict"], final: dict[str, str] | None = None,
                which: str = REJECT) -> list[tuple[str, int]]:
    """[('Camera shake', 42), ('Blink', 30), ...] for the photos that ended up in `which`."""
    final = final or {}
    counts: dict[str, int] = {}
    for p, v in verdicts.items():
        if final.get(p, v.verdict) != which:
            continue
        cats = {reason_category(r) for r in v.reasons} - {None}
        if not cats and p in final:
            cats = {"Your choice"}
        for c in cats:
            counts[c] = counts.get(c, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def rescue_candidates(verdicts: dict[str, "Verdict"], final: dict[str, str] | None = None) -> list[str]:
    """When every frame of a burst ended up rejected, its best frame: so no moment is lost.
    Also any single rejected photo of a ⭐ moment (should not happen, but never lose one)."""
    final = final or {}
    eff = {p: final.get(p, v.verdict) for p, v in verdicts.items()}
    groups: dict[int, list[str]] = {}
    out = []
    for p, v in verdicts.items():
        if v.group is not None:
            groups.setdefault(v.group, []).append(p)
        elif v.star and eff[p] == REJECT and p not in final:
            out.append(p)
    for members in groups.values():
        if all(eff[p] == REJECT for p in members) and not any(p in final for p in members):
            out.append(max(members, key=lambda p: verdicts[p].score))
    return sorted(out)
