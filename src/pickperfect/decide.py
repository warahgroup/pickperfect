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

KEEP, REVIEW, DUPLICATE, REJECT = "keep", "review", "duplicate", "reject"
VERDICTS = (KEEP, REVIEW, DUPLICATE, REJECT)
_ORDER = {KEEP: 0, REVIEW: 1, DUPLICATE: 2, REJECT: 3}
_TIER = {KEEP: 0, REVIEW: 1, DUPLICATE: 1, REJECT: 2}     # for ranking frames inside a group

# What each verdict becomes in Lightroom / Capture One / darktable
RATING = {KEEP: 3, REVIEW: 2, DUPLICATE: 1, REJECT: -1}   # -1 = "Rejected" flag in Lightroom and darktable
LABEL = {KEEP: "Green", REVIEW: "Yellow", DUPLICATE: "Blue", REJECT: "Red"}

# The order photos are judged in. A photo is removed at the first stage it fails,
# and the app shows which stage that was.
STAGES = ("Exposure", "Focus", "Eyes and faces", "Moment", "Overall", "Similar frames")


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
    tags: list = field(default_factory=list)   # Detail shot, Candid, Posed, Kids, Elders
    notes: list[str] = field(default_factory=list)   # what was checked and is fine, in photographer terms
    stage: str | None = None       # the stage that removed or flagged it (see STAGES)
    group_rank: int = 0            # 1 = best of its group of similar frames
    moment: float | None = None    # the moment judge's z-score in this shoot (0 = typical)
    doubts: list[str] = field(default_factory=list)   # why the app is not sure: these need a second look
    confidence: float = 1.0        # 0..1; Review shows the least sure first
    fix: dict = field(default_factory=dict)   # suggested one-tap fixes: {"exposure": +1.3} or {"straighten": -2.1}
    second_look: str | None = None  # the second AI's answer, when it ran
    strong_reject: bool = False    # at least one reject reason is clearly past its pass mark
    faults: list[tuple] = field(default_factory=list)   # (kind, verdict, reason, strong) of every fault found
    nobody: float | None = None    # judge.py: above 0 = nobody to look at
    overall: float | None = None   # overall.py: everything weighed together, above 0 = more likely a bad photo

    def doubt(self, why: str) -> None:
        if why not in self.doubts:
            self.doubts.append(why)

    def worsen(self, to: str, reason: str, strong: bool = True, kind: str = "") -> None:
        """kind: what sort of fault it is. The kinds in WEIGHED can be outweighed by the overall check."""
        self.faults.append((kind, to, reason, strong))
        if to == REJECT and strong:
            self.strong_reject = True
        if _ORDER[to] > _ORDER[self.verdict]:
            self.verdict = to
        self.reasons.append(reason)

    def outweigh(self, kinds: tuple) -> None:
        """The photo is clearly good overall: faults of these kinds become notes and no longer decide."""
        gone = [f for f in self.faults if f[0] in kinds]
        self.faults = [f for f in self.faults if f[0] not in kinds]
        for _, _, reason, _ in gone:
            if reason in self.reasons:
                self.reasons.remove(reason)
            self.notes.append(f"{reason} (fine overall)")
        self.verdict = max((f[1] for f in self.faults), key=_ORDER.get, default=KEEP)
        self.strong_reject = any(f[1] == REJECT and f[3] for f in self.faults)
        if self.verdict == KEEP:
            self.stage = None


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


@dataclass
class Ctx:
    """What the whole shoot looks like, so each photo is judged against its own wedding."""
    shoot_median: float = 1.0
    eye_median: float | None = None      # eyes: eyelashes are fine detail, so eyes are compared with eyes
    face_median: float | None = None     # whole faces (used only when the eyes could not be measured)
    subj_median: float | None = None
    noise_median: float = 0.0
    face_luma_median: float | None = None
    person_luma: dict = field(default_factory=dict)    # photo path -> typical face brightness of its main person
    key: set | None = None                # photos with one of the main people; None = faces not recognised
    people: list = field(default_factory=list)
    eye_fit: tuple | None = None          # expected eye sharpness by face size: log s = a + b log px
    face_fit: tuple | None = None
    things: set = field(default_factory=set)    # photos of decor, rings, food or the venue, not of people

    def expected(self, f: dict, part: str) -> float | None:
        """What a sharp eye / face of this size scores in this shoot. Small faces score higher
        than big close-ups for the same focus, so each face is compared with faces of its own size."""
        fit = self.eye_fit if part == "eyes" else self.face_fit
        px = f.get("face_px") or 0
        if fit is None or px <= 0:
            return self.eye_median if part == "eyes" else self.face_median
        import math

        return math.exp(fit[0] + fit[1] * math.log(px))


def _size_fit(pairs: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Robust line through log(sharpness) against log(face width): the typical sharp face of each
    size in this shoot. The upper part of the cloud is used, because most faces in a shoot are in
    focus and the soft ones should not pull the line down."""
    import numpy as np

    pts = [(px, s) for px, s in pairs if px and px > 8 and s and s > 0]
    if len(pts) < 8:
        return None
    x = np.log([p[0] for p in pts])
    y = np.log([p[1] for p in pts])
    if np.ptp(x) < 0.4:                       # all faces about the same size: a plain median is enough
        return (float(np.median(y)), 0.0)
    b, a = np.polyfit(x, y, 1)
    for _ in range(3):                         # refit on the points not far below the line
        r = y - (a + b * x)
        keep = r > np.percentile(r, 25)
        if keep.sum() < 6:
            break
        b, a = np.polyfit(x[keep], y[keep], 1)
    b = float(min(max(b, -1.0), 0.2))
    a = float(np.median(y - b * x))
    return (a, b)


def _near(value: float, limit: float, band: float = 0.12) -> bool:
    """Within band (12%) of a pass mark: a close call worth a second look."""
    return limit > 0 and abs(value - limit) <= band * limit


def make_ctx(measurements: dict[str, dict], preset: Preset, people: bool = True,
             key_identities: list[str] | None = None) -> "Ctx":
    c = Ctx()
    c.shoot_median = median(_sharp(m, preset) for m in measurements.values()) or 1e-6
    eyes = [f["eye_sharpness"] for m in measurements.values() for _, f in _main_faces(m)
            if f.get("eye_sharpness") is not None]
    faces = [f["face_sharpness"] for m in measurements.values() for _, f in _main_faces(m)]
    c.eye_median = median(eyes) if len(eyes) >= 3 else None
    c.eye_fit = _size_fit([(f.get("face_px", 0), f["eye_sharpness"]) for m in measurements.values()
                           for _, f in _main_faces(m) if f.get("eye_sharpness")])
    c.face_fit = _size_fit([(f.get("face_px", 0), f["face_sharpness"]) for m in measurements.values()
                            for _, f in _main_faces(m) if f.get("face_sharpness")])
    c.face_median = median(faces) if len(faces) >= 3 else None
    subj = [m["subject"]["sharpness"] for m in measurements.values() if m.get("subject") and not _main_faces(m)]
    c.subj_median = median(subj) if len(subj) >= 3 else None
    c.noise_median = median(m.get("noise", 0.0) for m in measurements.values())
    lum = [f["luma"] for m in measurements.values() for _, f in _main_faces(m) if f.get("luma") is not None]
    c.face_luma_median = median(lum) if len(lum) >= 5 else None
    if preset.judge_faces:
        try:
            from .judge import about_things

            c.things = about_things(measurements)
        except Exception:
            c.things = set()    # a missing model must never stop a cull
    if preset.judge_faces and people:
        try:
            from .arrange import find_people

            c.people = find_people(measurements, list(measurements))
        except Exception:
            c.people = []
        if key_identities:
            # the photographer tapped the main people: their photos are the key photos
            import numpy as np

            from .arrange import SAME_PERSON
            from .embeddings import unpack

            chosen = np.stack([unpack(k) for k in key_identities])
            c.key = {p for p, m in measurements.items()
                     if any(f.get("identity") and float((chosen @ unpack(f["identity"])).max()) >= SAME_PERSON
                            for f in m.get("faces") or [])}
        elif c.people:
            need = max(5, int(0.02 * len(measurements)))
            # nobody seen often enough to be a main person: then nobody can be called a stranger either
            c.key = {p for pr in c.people if pr.key and len(pr.photos) >= need for p in pr.photos} or None
            # fair to every skin tone: each person's own usual face brightness
            for pr in c.people:
                vals = [f["luma"] for q in pr.photos for _, f in _main_faces(measurements[q]) if f.get("luma")]
                if len(vals) >= 3:
                    typical = median(vals)
                    for q in pr.photos:
                        c.person_luma.setdefault(q, typical)
    return c


# ----------------------------------------------------------------- checks


def _eyes_fine(m: dict, preset: Preset, ctx: "Ctx", gentle: float) -> bool:
    """The main faces' eyes are sharp: then the frame is in focus, whatever the smooth
    make-up, smoke or soft background measure (sharp lace or jewellery elsewhere does not matter)."""
    main = _main_faces(m)
    if not main or not preset.judge_faces:
        return False
    for _, f in main:
        part = "eyes" if f.get("eye_sharpness") is not None else "face"
        base = ctx.expected(f, part)
        if not base:
            return False
        s = f["eye_sharpness"] if part == "eyes" else f["face_sharpness"]
        if s < preset.rel_review_below * gentle * base:
            return False
    return True


BLINK_FACE_MIN = 0.06    # share of the frame width
LOWERED = 0.45       # average of both eyes' blink scores: looking down or half closed
BLURRED, SOFT, SHARP_FACE = 0.0, -1.0, -2.0    # clarity.py scores: above 0 blurred, below -1 clear


def _touching(main: list[dict]) -> bool:
    """A kiss, a hug, a forehead against a cheek: two main faces touch, one has its eyes closed and
    the other has too, or is pressed so close that its eyes cannot be read."""
    for f in main:
        if not f.get("eyes_closed"):
            continue
        ax, ay, aw, ah = f["box"]
        for g in main:
            hidden = g.get("blink_left") is None
            if g is f or not (g.get("eyes_closed") or hidden):
                continue
            bx, by, bw, bh = g["box"]
            if min(ax + aw, bx + bw) - max(ax, bx) > -0.15 * min(aw, bw) and \
                    min(ay + ah, by + bh) - max(ay, by) > 0.3 * min(ah, bh) and \
                    0.5 <= ah / max(bh, 1e-6) <= 2:       # a small face behind is not part of the embrace
                return True
    return False


def _lowered(f: dict) -> bool:
    if f.get("open") is not None:
        return f["open"] < 0
    return f.get("blink_left") is not None and f.get("blink_right") is not None \
        and (f["blink_left"] + f["blink_right"]) / 2 >= LOWERED


def _clarity(m: dict, things: bool = False) -> float | None:
    """The learned blur score that speaks for the photo: its clearest main face, or the sharpest
    patch when there is no face. One face in focus is enough (someone close to the lens may be soft).
    A photo of things (decor, rings, food) is judged on its sharpest patch, not on guests behind it."""
    if things and m.get("blur") is not None:
        return m["blur"]
    faces = [f["blur"] for f in m.get("faces") or [] if f.get("blur") is not None]
    return min(faces) if faces else m.get("blur")


def _clarity_verdict(v: "Verdict", m: dict, b: float, things: bool = False) -> None:
    on_face = not things and any(f.get("blur") is not None for f in m.get("faces") or [])
    if b >= BLURRED:
        if m["blur_anisotropy"] >= 0.7:
            v.worsen(REJECT, f"Camera shake: directional motion blur{_slow_shutter(m)}", kind="focus")
        elif on_face and (m.get("blur") is not None and m["blur"] < SOFT):
            v.worsen(REJECT, "Missed focus: no main face is sharp; the sharpest part of the frame is somewhere else"
                     + _slow_shutter(m), kind="focus")
        else:
            v.worsen(REJECT, "Missed focus or movement: nothing in the frame is sharp" + _slow_shutter(m), kind="focus")
    elif b >= SOFT:
        v.worsen(REVIEW, "Slightly soft: " + ("the main faces are" if on_face else "the frame is") + " not fully sharp",
                 kind="focus")


def _focus_verdict(v: "Verdict", m: dict, preset: Preset, shoot_median: float, gentle: float,
                   ctx: "Ctx | None" = None, path: str = "") -> None:
    things = ctx is not None and path in ctx.things
    b = _clarity(m, things)
    if b is not None:
        _clarity_verdict(v, m, b, things)
        s = _sharp(m, preset)
        on_face = not things and any(f.get("blur") is not None for f in m.get("faces") or [])
        if b >= BLURRED or on_face or s >= preset.rel_reject_below * gentle * shoot_median:
            return
        # no face to go by (decor, rings, food): far less detail than the rest of the shoot still counts
    # no learned score (the model could not run): compare fine detail with the rest of the shoot
    if ctx is not None and _eyes_fine(m, preset, ctx, gentle):
        return
    s = _sharp(m, preset)
    rel = s / shoot_median
    shake = m["blur_anisotropy"] >= 0.7
    if shake:
        what = f"Camera shake: directional motion blur{_slow_shutter(m)}"
    else:
        what = "Missed focus: nothing in the frame is critically sharp" + _slow_shutter(m)
    near = _near(rel, preset.rel_reject_below * gentle)
    if s < preset.reject_below * gentle:
        v.worsen(REJECT, what, kind="focus")
    elif rel < preset.rel_reject_below * gentle:
        v.worsen(REJECT, f"{what} (detail {rel:.0%} of this shoot's sharp frames)", strong=not near, kind="focus")
    elif s < preset.review_below * gentle or rel < preset.rel_review_below * gentle:
        v.worsen(REVIEW, f"Slightly soft: fine detail {rel:.0%} of this shoot's sharp frames"
                 + (" (slight shake)" if shake else ""), kind="focus")
    if _near(rel, preset.rel_reject_below * gentle):
        v.doubt("focus close to the pass mark")


def _faces_verdict(v: "Verdict", m: dict, preset: Preset, face_median: float | None, gentle: float,
                   ctx: "Ctx | None" = None) -> None:
    faces = m.get("faces") or []
    if not faces:
        return
    main = _main_faces(m)
    main_ids = {i for i, _ in main}
    n = len(faces)
    shut = [f for _, f in main if f.get("eyes_closed")]
    kiss = _touching([f for _, f in main])
    # one guest blinking in a group does not spoil the photo (a better frame of the same burst still
    # wins, see groups.frame_score); the person it is about, or half of the people, does
    spoiled = bool(shut) and not kiss and (2 * len(shut) >= len(main) or any(f.get("size_rank") == 0 for f in shut))
    # bride and groom both look down at the cake, the rings or the fire: that is not a blink
    together = any(not f.get("eyes_closed") and _lowered(f) for _, f in main)
    # faces this small: the photo is about the scene, nobody sees the eyes at normal size
    small = all(f["box"][2] < BLINK_FACE_MIN for f in shut)
    if kiss:
        v.notes.append("Eyes closed in a kiss or an embrace: part of the moment")
    elif spoiled and (together or small):
        spoiled = False
        if together:
            v.notes.append("They look down together: not a blink")
    for i, f in enumerate(faces):
        who = _who(i, n, f)
        if f.get("eyes_closed"):
            if i in main_ids and spoiled:
                v.worsen(REJECT if preset.eyes_matter else REVIEW, f"Blink: eyes closed on {who}", kind="blink")
            elif i in main_ids and not kiss:
                v.notes.append(f"Eyes closed on {who}")
            elif not kiss:
                v.notes.append(f"Blink on {who}, small in the frame")
        elif i not in main_ids:
            continue
        elif len(main) == 1 and f.get("shut") is not None and f["shut"] >= 0 and f["open"] < 0:
            v.worsen(REVIEW, f"Eyes look shut or nearly shut on {who}", kind="eyes")     # one person's portrait: ask
        elif f.get("one_eye_closed") or _lowered(f):
            # looking down at the hands or laughing is a normal wedding photo. In a burst the frame with
            # open eyes still wins (see groups.frame_score); alone, it is a note, not a reason to hold it back.
            v.notes.append(f"Eyes lowered or half closed on {who}")
    frame_sharp = m.get("sharpness", 0)
    clearest = _clarity(m)
    for i, f in main:
        who = _who(i, n, f)
        if f.get("blur") is not None:
            # visible blur was already judged. What is left is a small focus error on the most
            # important face that only shows at full size: worth a look, never a reject by itself.
            if f["blur"] >= BLURRED and clearest is not None and clearest < SOFT:
                v.notes.append(f"{who[0].upper() + who[1:]} is out of focus, another main face is sharp")
            elif f.get("size_rank", 1) == 0 and f.get("eye_sharpness") is not None and ctx:
                base = ctx.expected(f, "eyes")
                rel = f["eye_sharpness"] / base if base else 1.0
                limit = preset.rel_reject_below * gentle * (1.0 if f["blur"] > SHARP_FACE else 0.5)
                if rel < limit and clearest is not None and clearest < SOFT:
                    v.worsen(REVIEW, f"Eyes slightly soft at full size on {who} ({rel:.0%} of this shoot's sharp eyes)",
                             kind="focus")
            continue
        if clearest is not None:
            continue    # the learned check already judged the clearer main faces; one face in focus is enough
        if f.get("eye_sharpness") is not None:
            s, part = f["eye_sharpness"], "eyes"
        else:
            s, part = f["face_sharpness"], "face"
        base = ctx.expected(f, part) if ctx else face_median
        rel = s / base if base else 1.0
        # both must agree: soft against this shoot's own sharp faces AND soft in absolute terms
        soft = rel < preset.rel_reject_below * gentle
        near = bool(base) and _near(rel, preset.rel_reject_below * gentle)
        if base is None:
            soft = s < FACE_ABS_REJECT * gentle
        if soft and part == "eyes":
            if ctx is not None and frame_sharp >= 0.8 * ctx.shoot_median:
                v.worsen(REJECT, f"Missed focus: {who}'s eyes are soft ({rel:.0%} of this shoot's sharp eyes); "
                                 "the sharpest part of the frame is somewhere else", strong=not near, kind="focus")
            else:
                v.worsen(REJECT, f"Eyes not sharp on {who} ({rel:.0%} of this shoot's sharp eyes)"
                         + (_slow_shutter(m) or ""), strong=not near, kind="focus")
        elif soft and base and rel < 0.5 * preset.rel_reject_below * gentle and frame_sharp > 2.5 * s:
            # eyes not measurable, but the whole face is far softer than the background: focus went behind
            v.worsen(REJECT, f"Missed focus: {who}'s face is soft ({rel:.0%} of this shoot's sharp faces) while "
                             "the background is sharp", kind="focus")
        elif soft:
            # eyes could not be measured (glasses, turned head): never reject on skin texture alone
            v.worsen(REVIEW, f"Face looks soft on {who}; the eyes could not be measured, please check", kind="focus")
        elif rel < preset.rel_review_below * gentle:
            v.worsen(REVIEW, f"{'Eyes' if part == 'eyes' else 'Face'} slightly soft on {who} "
                             f"({rel:.0%} of this shoot's sharp {part})", kind="focus")
        if base and _near(rel, preset.rel_reject_below * gentle):
            v.doubt(f"{who}'s {part} close to the focus pass mark")
    # composition is the photographer's choice (tight crops are often on purpose): a note, never a verdict
    for i, f in main:
        x, y, w, h = f["box"]
        if f.get("size_rank", 1) == 0 and (x <= 0.004 or x + w >= 0.996 or y <= 0.004):
            v.notes.append(f"Composition: {_who(i, n, f)}'s face touches the frame edge")


FACE_BLOWN_REVIEW = 0.20      # a fifth of the skin pure white
FACE_BLOWN_REJECT = 0.35
FACE_BRIGHT_REVIEW = 225      # mean face brightness (0-255)
FACE_BRIGHT_REJECT = 240
FACE_DARK_REVIEW = 40
FACE_DARK_REJECT = 25
WHOLE_FRAME_WASHED = 0.45
FLAT_REJECT, FLAT_REVIEW = 0.22, 0.32      # tonal range (95th - 5th percentile)
MUTED = 0.12                               # colour saturation that reads as grey
UNLIT_P99 = 150                            # brightest 1% below this: nothing in the frame is properly lit
UNLIT_REJECT_P99 = 110                     # about 2.6 stops under or worse: beyond a clean Brightness fix


def _under_stops(p99: float) -> float:
    """How many stops the brightest part sits below a normal white (245), in linear light."""
    import math

    return 2.2 * math.log2(245.0 / max(p99, 1.0))


# Learned over-bright score (clarity.burnt_out). The skin or the frame must also be bright in
# itself, so people standing dark against a white window are not called over-bright.
BURNT_REJECT, BURNT_REVIEW = 1.5, 0.0
BURNT_FRAME_REJECT, BURNT_FRAME_REVIEW = 4.0, 2.5
BURNT_SKIN, BURNT_SKIN_CLIPPED, BURNT_MIDDLE = 0.62, 0.15, 0.60


def _burnt_verdict(v: "Verdict", m: dict) -> None:
    b = m.get("burnt")
    if not b:
        return
    if "skin" in b:
        if b["skin"] < BURNT_SKIN or b["skin_clipped"] < BURNT_SKIN_CLIPPED:
            return
        if b["score"] >= BURNT_REJECT:
            v.worsen(REJECT, f"Overexposed skin: {b['skin_clipped']:.0%} of the face has lost its colour detail; "
                             "it cannot be recovered in editing", kind="light")
        elif b["score"] >= BURNT_REVIEW:
            v.worsen(REVIEW, f"Overexposed skin: {b['skin_clipped']:.0%} of the face is close to burnt out",
                     kind="light")
    elif b["middle"] >= BURNT_MIDDLE:
        if b["score"] >= BURNT_FRAME_REJECT:
            v.worsen(REJECT, "Overexposed: the whole frame is washed out, no detail to recover", kind="light")
        elif b["score"] >= BURNT_FRAME_REVIEW:
            v.worsen(REVIEW, "Very bright frame: looks overexposed", kind="light")


FIXABLE_EV = 2.0          # faces this many stops dark or less can be brightened cleanly (1.3 at ISO 6400+)


def _exposure_verdict(v: "Verdict", m: dict, preset: Preset, ctx: "Ctx | None" = None,
                      path: str | None = None) -> None:
    """Stage 1. With people, exposure is judged on their faces (a white backdrop or stage
    light behind them is not a mistake). Without people, on the whole frame."""
    lit = [f for _, f in _main_faces(m) if f.get("luma") is not None]
    iso = (m.get("shot") or {}).get("iso")
    contrast, sat = m.get("contrast", 0.5), m.get("saturation", 0.3)
    p99 = m.get("luma_p99", 255.0)
    if p99 < UNLIT_REJECT_P99:
        # even the brightest 1% (white dress, lamps) is dark. A low-key photo still has a properly lit part.
        stops = _under_stops(p99)
        v.worsen(REJECT, f"Severely underexposed: the whole frame is about {stops:.1f} stops too dark, nothing in "
                         "it is properly lit; brightening that much leaves heavy grain", kind="unlit")
        return
    _burnt_verdict(v, m)
    if lit:
        blown = max(f.get("blown") or 0.0 for f in lit)
        bright = max(f["luma"] for f in lit)
        dark = min(f["luma"] for f in lit)
        # fair to every skin tone: darker skin is not "underexposed"; compare with this person's other photos
        typical = (ctx.person_luma.get(path) if ctx and path else None) or (ctx.face_luma_median if ctx else None)
        dark_review, dark_reject = FACE_DARK_REVIEW, FACE_DARK_REJECT
        if typical:
            dark_review = min(FACE_DARK_REVIEW, 0.6 * typical) if typical < 90 else FACE_DARK_REVIEW
            dark_reject = min(FACE_DARK_REJECT, 0.4 * typical) if typical < 90 else FACE_DARK_REJECT
        ev = _ev(dark, max(typical or 118.0, 80.0))
        noise_ok = (iso or 0) < 6400 and m.get("noise", 0) < NOISY_ABS
        fixable = ev <= (FIXABLE_EV if noise_ok else 1.3)
        if blown > FACE_BLOWN_REJECT or bright > FACE_BRIGHT_REJECT:
            v.worsen(REJECT, f"Overexposed skin: {blown:.0%} of the face is clipped to pure white "
                             f"(about {_ev(bright):+.1f} EV off; clipped skin cannot be recovered in editing)",
                             kind="light")
        elif blown > FACE_BLOWN_REVIEW or bright > FACE_BRIGHT_REVIEW:
            v.worsen(REVIEW, f"Overexposed skin: {blown:.0%} of the face is clipped to pure white "
                             f"(about {_ev(bright):+.1f} EV needed)", kind="light")
        elif dark < dark_review and not fixable:
            v.worsen(REJECT, f"Underexposed faces: about {ev:.1f} stops too dark"
                             + (f" at ISO {int(iso)}" if iso else "") + "; brightening that much leaves heavy grain "
                             "and muddy skin", kind="light")
        elif dark < dark_reject:
            v.worsen(REVIEW, f"Underexposed faces: about {ev:.1f} stops too dark, can be saved with the "
                             f"Brightness fix (+{ev:.1f} EV)", kind="dim")
            v.fix["exposure"] = round(ev, 1)
        elif dark < dark_review:
            v.worsen(REVIEW, f"Faces a little dark: Brightness fix +{ev:.1f} EV brings the skin back", kind="dim")
            v.fix["exposure"] = round(ev, 1)
        if _near(dark, dark_review, 0.15) or _near(bright, FACE_BRIGHT_REVIEW, 0.04):
            v.doubt("face brightness close to the limit")
        faces_fine = blown <= FACE_BLOWN_REVIEW and bright <= FACE_BRIGHT_REVIEW and dark >= dark_review
        if m["highlights_clipped"] > WHOLE_FRAME_WASHED:
            if blown > FACE_BLOWN_REVIEW:
                v.worsen(REJECT, f"Overexposed: {m['highlights_clipped']:.0%} of the frame and {blown:.0%} of a face "
                                 "are clipped to pure white, no detail to recover", kind="light")
            elif faces_fine:
                v.notes.append(f"Stage lights / bright backdrop ({m['highlights_clipped']:.0%} of the frame white): "
                               "faces are well exposed, so it is fine")
            else:
                v.worsen(REVIEW, f"Very bright frame: {m['highlights_clipped']:.0%} clipped to pure white",
                         kind="light")
        # homam smoke, haze and stage LEDs: with well-lit faces a flat frame is the mood, not a fault
        if contrast < FLAT_REJECT and sat < MUTED and dark < 70:
            v.worsen(REVIEW, f"Flat, dull frame: tonal range only {contrast:.0%} and muted colour", kind="light")
        elif contrast < FLAT_REVIEW and faces_fine:
            v.notes.append("Smoke or haze (homam): soft, low-contrast light kept as the mood; faces are clearly lit")
        elif sat > STAGE_COLOUR and faces_fine:
            v.notes.append("Coloured stage light: faces judged on brightness, not on the colour cast")
        return
    hi = m["highlights_clipped"]
    if hi > max(0.35, 2.5 * preset.highlight_review):
        v.worsen(REJECT, f"Overexposed: {hi:.0%} of the frame is blown to pure white, no detail to recover",
                 kind="light")
    elif hi > preset.highlight_review:
        v.worsen(REVIEW, f"Highlights clipped: {hi:.0%} of the frame is pure white with no detail", kind="light")
    luma, p99 = m["mean_luma"], m.get("luma_p99", 255.0)
    if luma < preset.dark_luma_review and p99 >= 200 and m["highlights_clipped"] < 0.2 and contrast > 0.45:
        v.notes.append("Low-key / silhouette: dark on purpose, with a clear bright area")
    elif luma < preset.dark_luma_review and p99 < UNLIT_P99:
        v.worsen(REJECT, f"Severely underexposed: about {_ev(luma):+.1f} EV under and nothing in the frame is "
                         "properly lit (no subject to bring back)", kind="light")
    elif luma < preset.dark_luma_review and m["shadows_clipped"] > 0.3:
        v.worsen(REVIEW, f"Severely underexposed: about {_ev(luma):+.1f} EV needed, "
                         f"{m['shadows_clipped']:.0%} of the frame crushed to black", kind="light")
    if contrast < FLAT_REJECT and sat < MUTED:
        v.worsen(REJECT, f"Flat, dull frame: tonal range only {contrast:.0%} and almost no colour; "
                         "nothing in it stands out", kind="light")
    elif contrast < FLAT_REVIEW and luma < 90:
        v.worsen(REVIEW, f"Dull, murky frame: tonal range {contrast:.0%} and dark ({_ev(luma):+.1f} EV)", kind="light")


STAGE_COLOUR = 0.55          # mean saturation of a frame washed in coloured stage light
TILT_MIN, TILT_MAX, TILT_STRENGTH = 1.5, 10.0, 0.8
NOISY_ABS = 9.0              # noise level (0-255 scale) that shows as visible grain


def _frame_verdict(v: "Verdict", m: dict, noise_median: float) -> None:
    tilt, strength = abs(m.get("tilt_deg", 0.0)), m.get("tilt_strength", 0.0)
    if TILT_MIN <= tilt <= TILT_MAX and strength >= TILT_STRENGTH:
        v.worsen(REVIEW, f"Tilted {tilt:.1f}°: horizon or verticals off level. Straighten fixes it in one tap",
                 kind="tilt")
        v.fix["straighten"] = round(-float(m.get("tilt_deg", 0.0)), 2)
    noise = m.get("noise", 0.0)
    iso = (m.get("shot") or {}).get("iso")
    if noise >= NOISY_ABS and noise >= 2.0 * max(noise_median, 1e-6):
        v.worsen(REVIEW, "Heavy noise: visible grain" + (f" at ISO {int(iso)}" if iso else "")
                 + ", much more than the rest of this shoot", kind="noise")


TASTE_REVIEW_BELOW = 0.15
SUBJECT_ABS_REJECT = 0.10


def _subject_verdict(v: "Verdict", m: dict, preset: Preset, subj_median: float | None, gentle: float) -> None:
    """No clear face: judge focus on the main subject (bird, dog, car, person from behind)."""
    subj = m.get("subject")
    if not subj or _main_faces(m) or _clarity(m) is not None:
        return
    s = subj["sharpness"]
    rel = s / subj_median if subj_median else 1.0
    what = subj["label"]
    if s < SUBJECT_ABS_REJECT * gentle or rel < preset.rel_reject_below * gentle:
        v.worsen(REJECT, f"Missed focus on the main subject ({what})" + _slow_shutter(m), kind="focus")
    elif rel < preset.rel_review_below * gentle:
        v.worsen(REVIEW, f"Main subject ({what}) slightly soft", kind="focus")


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


def good_notes(m: dict, ctx: "Ctx | None" = None, preset: Preset | None = None) -> list[str]:
    """What is right about a photo, in photographer terms. Says only what was really
    measured on this photo: no "eyes open" when the eyes could not be read."""
    notes = []
    main = _main_faces(m)
    n, smiling, read = people_summary(m)
    if main:
        k = len(main)
        read_eyes = [f for _, f in main if f.get("blink_left") is not None]
        open_all = read_eyes and len(read_eyes) == k and not any(f.get("eyes_closed") for f in read_eyes)
        eye_vals = [f["eye_sharpness"] for _, f in main if f.get("eye_sharpness") is not None]
        sharp = bool(eye_vals) and ctx is not None and preset is not None and all(
            ctx.expected(f, "eyes") and f["eye_sharpness"] >= preset.rel_review_below * ctx.expected(f, "eyes")
            for _, f in main if f.get("eye_sharpness") is not None)
        bits = []
        if sharp:
            bits.append("sharp")
        if open_all:
            bits.append("open")
        if bits:
            notes.append("Eyes " + " and ".join(bits) + ("" if k == 1 else f" on all {k} main faces"))
        lit = [f["luma"] for _, f in main if f.get("luma") is not None]
        if lit and FACE_DARK_REVIEW <= min(lit) and max(lit) <= FACE_BRIGHT_REVIEW:
            notes.append("skin well exposed")
    elif m.get("subject") and m["subject"].get("sharpness", 0) >= SUBJECT_ABS_REJECT:
        notes.append(f"Main subject ({m['subject']['label']}) in focus")
    if n:
        notes.append(f"{n} {'person' if n == 1 else 'people'}" + (f", {smiling} of {read} smiling" if read > 1 else
                                                                    (", smiling" if smiling else "")))
    st = settings_text(m)
    return ([", ".join(notes) + "."] if notes else []) + ([st] if st else [])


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


def quick_verdict(m: dict, preset: Preset, ctx: "Ctx", path: str = "") -> "Verdict":
    """A first look at one photo while the shoot is still being read (for the live strip):
    stages 1-3 against the photos read so far. The final answer comes after all photos
    are read, when similar frames and the moments are compared."""
    v = Verdict(KEEP)
    gentle = _gentle(m, ctx.noise_median)
    _staged(v, "Exposure", lambda: _exposure_verdict(v, m, preset, ctx, path))
    _staged(v, "Focus", lambda: (_focus_verdict(v, m, preset, ctx.shoot_median, gentle, ctx, path),
                                 _frame_verdict(v, m, ctx.noise_median)))
    if preset.judge_faces and path not in ctx.things:
        _staged(v, "Eyes and faces", lambda: _faces_verdict(v, m, preset, ctx.face_median, gentle, ctx))
    try:
        from . import overall

        score = overall.score({path: m}).get(path)
    except Exception:
        score = None
    _staged(v, "Overall", lambda: _overall_verdict(v, m, preset, score))
    return v


def decide_all(measurements: dict[str, dict], preset: Preset, style_model=None, reason_model=None,
               on_stage=None, key_identities: list[str] | None = None) -> dict[str, Verdict]:
    """measurements: path -> TechnicalResult.as_dict(). Judged as one shoot."""
    if not measurements:
        return {}
    say = on_stage or (lambda _s: None)
    say("Stages 1-3: light, focus and blinks")
    ctx = make_ctx(measurements, preset, key_identities=key_identities)
    shoot_median, face_median, subj_median, noise_median = ctx.shoot_median, ctx.face_median, ctx.subj_median, \
        ctx.noise_median
    out: dict[str, Verdict] = {}
    for path, m in measurements.items():
        v = Verdict(KEEP)
        gentle = _gentle(m, noise_median)
        # stage by stage: the first stage that removes or flags a photo is the one shown
        _staged(v, "Exposure", lambda: _exposure_verdict(v, m, preset, ctx, path))
        _staged(v, "Focus", lambda: (_focus_verdict(v, m, preset, shoot_median, gentle, ctx, path),
                                     None if preset.judge_whole_frame else
                                     _subject_verdict(v, m, preset, subj_median, gentle),
                                     _frame_verdict(v, m, noise_median)))
        if preset.judge_faces and path not in ctx.things:
            _staged(v, "Eyes and faces", lambda: _faces_verdict(v, m, preset, face_median, gentle, ctx))
        if style_model is not None:
            from .style import features

            f = features(m)
            if f is not None:
                v.taste = round(float(style_model.p_keep(f[None])[0]), 3)
                if v.verdict == KEEP and v.taste < TASTE_REVIEW_BELOW:
                    _staged(v, "Moment", lambda: v.worsen(REVIEW, f"Not your usual style (matches your taste "
                                                                  f"{v.taste:.0%})"))
        if reason_model is not None:
            _staged(v, "Moment", lambda: _reasons_verdict(v, m, reason_model))
        v.notes = v.notes + good_notes(m, ctx, preset)
        out[path] = v
    view, times = _clock_fixed(measurements)
    _staged_all(out, "Exposure", lambda: _missed_flash(out, measurements, times))
    say("Stage 3: expressions and strangers")
    _staged_all(out, "Moment", lambda: _moment_stage(out, measurements, preset, ctx))
    _staged_all(out, "Overall", lambda: _overall_stage(out, measurements, preset, ctx))
    say("Stage 4: grouping similar frames and picking the best")
    _apply_groups(out, view)
    say("Stage 5-6: second look at doubtful photos and safety checks")
    _apply_stars(out, view, preset, times)
    if preset.judge_faces:
        try:
            from .extras import apply_tags, photobomb_hint, photo_tags

            apply_tags(out, measurements, photo_tags(measurements))
            for p, v in out.items():
                hint = photobomb_hint(measurements[p])
                if hint and v.verdict != "reject":
                    v.notes.append(hint)
        except Exception:
            pass
    _finish(out)
    return out


def _finish(out: dict[str, "Verdict"]) -> None:
    """Stage 6, safety: every doubtful photo gets a confidence number and a "Needs AI check"
    mark. Without a second AI, a doubtful Keep or Reject waits in Review instead of guessing."""
    for v in out.values():
        if v.verdict == REJECT and v.strong_reject:
            v.doubts = []      # a clear fault: a near miss on another check does not make it doubtful
        v.confidence = round(max(0.05, 1.0 - 0.25 * len(v.doubts)), 2)
        if v.doubts and v.verdict in (KEEP, REJECT) and not v.star:
            v.reasons.append("Needs AI check: " + "; ".join(v.doubts))
            if (v.verdict == REJECT and not v.strong_reject) or (
                    v.verdict == KEEP and any("people" in d for d in v.doubts)):
                v.verdict = REVIEW
                v.stage = v.stage or "Second look"


def _staged(v: "Verdict", stage: str, run) -> None:
    before = _ORDER[v.verdict]
    run()
    if _ORDER[v.verdict] > before and (v.stage is None or before == _ORDER[KEEP]):
        v.stage = stage


def _staged_all(out: dict[str, "Verdict"], stage: str, run) -> None:
    before = {p: _ORDER[v.verdict] for p, v in out.items()}
    run()
    for p, v in out.items():
        if _ORDER[v.verdict] > before[p] and (v.stage is None or before[p] == 0):
            v.stage = stage


# ----------------------------------------------------------------- stage 4: the moment

PASSERBY_FACE_MAX = 0.10      # largest face narrower than this share of the frame
WEAK_MOMENT_Z = -2.0          # clearly weaker than most of this shoot
VERY_WEAK_MOMENT_Z = -3.0
NOBODY_REJECT, NOBODY_REVIEW = 1.0, 0.3     # judge.py's learned "nobody to look at" score
PASSING_NOBODY = -1.0         # below this somebody is clearly worth looking at, known or not


def key_people_photos(measurements: dict[str, dict]) -> set[str] | None:
    """Photos with one of the shoot's main people in them (the people photographed most:
    the couple, close family). None when faces could not be recognised."""
    try:
        from .arrange import find_people

        people = find_people(measurements, list(measurements))
    except Exception:
        return None
    if not people:
        return None
    need = max(5, int(0.02 * len(measurements)))
    return {p for pr in people if pr.key and len(pr.photos) >= need for p in pr.photos} or None


def _moment_stage(out: dict[str, "Verdict"], measurements: dict[str, dict], preset: Preset,
                  ctx: "Ctx | None" = None) -> None:
    """Stage 4: is there a moment worth keeping? Unknown people walking past with no
    expression, the backs of heads, a blocked view, or a frame that is clearly the
    weakest of the shoot."""
    from .judge import get_judge

    try:
        scores = get_judge().score(measurements)
    except Exception:
        scores = {}
    key = (ctx.key if ctx is not None else key_people_photos(measurements)) if preset.judge_faces else None
    for p, v in out.items():
        if v.verdict == REJECT:
            continue
        m = measurements[p]
        things = ctx is not None and p in ctx.things
        ms = scores.get(p)
        if ms is not None:
            v.moment, v.nobody = ms.z, ms.nobody
        z = ms.z if ms else 0.0
        faces = m.get("faces") or []
        n, smiling, _ = people_summary(m)
        if preset.judge_faces and faces and key is not None and not things:
            biggest = max(f["box"][2] for f in faces)
            looking = any(f.get("blink_left") is not None for f in faces)   # eyes readable = facing the camera
            # a guest can be the subject too: only a photo that shows nobody properly is "just passing"
            empty = ms is None or ms.nobody is None or ms.nobody >= PASSING_NOBODY
            if empty and p not in key and smiling == 0 and biggest < PASSERBY_FACE_MAX and (
                    z <= -0.5 or (ms and ms.looks_like in ("strangers walking past", "backs of people's heads"))):
                v.worsen(REJECT, f"No moment: {'a guest' if n == 1 else f'{n} guests'} passing through the frame. "
                                 "None of the main people, nobody smiling"
                                 + (" or looking at the camera" if not looking else ""), kind="moment")
                continue
            if empty and p not in key and smiling == 0 and biggest < 2 * PASSERBY_FACE_MAX and z < 0:
                v.doubt("unknown people, no expression: who is this photo about?")
        if ms is None:
            continue
        if (preset.judge_faces and not things and ms.nobody is not None and ms.nobody >= NOBODY_REVIEW
                and (key is None or p not in key)):
            sure = ms.nobody >= NOBODY_REJECT
            v.worsen(REJECT if sure else REVIEW,
                     "No moment: backs, hidden faces or a loose crowd, nobody to look at" if sure else
                     "Weak moment: hardly anyone to look at in this frame", kind="moment")
            continue
        if ms.looks_like == "someone blocking the view" and z < -1.0 and not _main_faces(m):
            v.worsen(REVIEW, "Blocked view: someone stands between the camera and the subject", kind="moment")
        elif z <= VERY_WEAK_MOMENT_Z and ms.looks_like and (key is None or p not in key) and not _main_faces(m):
            v.worsen(REJECT, f"Weak frame: {ms.looks_like}; one of the weakest frames of this shoot", kind="moment")
        elif z <= WEAK_MOMENT_Z and ms.looks_like and not _main_faces(m):
            # only with a nameable fault: a low score alone also marks unusual but good photos
            v.worsen(REVIEW, f"Weak frame: {ms.looks_like}; scores lower than most frames of this shoot", kind="moment")


# ----------------------------------------------------------------- everything weighed together

WEIGHED = ("light", "dim", "focus", "eyes", "noise", "moment")   # faults a clearly good photo can outweigh
OVERALL_GOOD, OVERALL_FINE = -1.0, -0.5       # overall.py: a reject reason is only a note below GOOD, a doubt below FINE
OVERALL_WEAK, OVERALL_BAD = 1.0, 1.5          # no other check found a fault: ask above WEAK, reject above BAD
OVERALL_AGREES = 0.5                          # another check already had a doubt: this much settles it
OVERALL_PRESETS = ("wedding", "event", "general")     # trained on photos of people at events


def _what_is_weak(m: dict, nobody: float | None) -> str:
    """The measurements that pull a weak photo down, in words."""
    lit = [f["luma"] for _, f in _main_faces(m) if f.get("luma") is not None]
    clarity = _clarity(m)
    burnt = (m.get("burnt") or {}).get("score", -9.0)
    parts = []
    if clarity is not None and clarity >= -1.5:
        parts.append("focus is soft")
    if burnt >= -0.5:
        parts.append("the light is too bright")
    elif (min(lit) if lit else m["mean_luma"]) < 60:
        parts.append("the light is dull" if lit else "the frame is dark")
    if (nobody is not None and nobody >= -1.0) or not (m.get("faces") or []):
        parts.append("no clear face or subject to look at")
    return " and ".join(parts) if parts else "light, focus and faces together score low"


def _overall_verdict(v: "Verdict", m: dict, preset: Preset, score: float | None, nobody: float | None = None,
                     known: bool = False) -> None:
    """The last word on one photo, with everything weighed together (overall.py). It outweighs a single
    fault on a clearly good photo and catches photos that are a little weak in every way."""
    v.overall = score
    if score is None or preset.key not in OVERALL_PRESETS:
        return
    if preset.key == "general" and not (m.get("faces") or m.get("people")):
        return
    kinds = {f[0] for f in v.faults if f[1] != KEEP}
    if score < (OVERALL_GOOD if v.verdict == REJECT else OVERALL_FINE):
        v.outweigh(WEIGHED)
        v.doubts = []
        return
    if v.verdict == REJECT:
        if score < 0 and kinds <= set(WEIGHED):
            v.verdict, v.strong_reject = REVIEW, False
            v.doubt("the checks disagree: one found a fault, the photo looks fine overall")
        return
    if known:
        score -= 0.5                       # one of the main people is in it: needs clearer evidence
    score += 2.5 * (preset.strictness - 1.0)     # gentle / strict, picked by the photographer
    doubted = bool(kinds & {"light", "focus", "eyes", "moment", "noise"})
    if score >= (OVERALL_AGREES if doubted else OVERALL_BAD):
        v.worsen(REJECT, f"Weak photo overall: {_what_is_weak(m, nobody)}", kind="overall")
    elif score >= OVERALL_WEAK and not doubted:
        v.worsen(REVIEW, f"Weak photo overall: {_what_is_weak(m, nobody)}", kind="overall")
        v.doubt("a little weak in several ways, no clear fault")


def _overall_stage(out: dict[str, "Verdict"], measurements: dict[str, dict], preset: Preset, ctx: "Ctx") -> None:
    if preset.key not in OVERALL_PRESETS:
        return
    try:
        from . import overall

        scores = overall.score(measurements)
    except Exception:
        return    # a missing model must never stop a cull: the single checks decide as before
    for p, v in out.items():
        _overall_verdict(v, measurements[p], preset, scores.get(p), v.nobody, bool(ctx.key and p in ctx.key))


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


_NOT_TECHNICAL = ("Duplicate:", "⭐", "Best of", "Also kept")


def _apply_stars(out: dict[str, Verdict], measurements: dict[str, dict], preset: Preset,
                 times: dict[str, float]) -> None:
    """⭐ moments are never rejected automatically, and their best 2-3 frames are kept."""
    from .important import KEEP_PER_MOMENT, find_important

    try:
        stars = find_important(measurements, {p: v.score for p, v in out.items()}, preset.key,
                               getattr(preset, "wedding_style", "Tamil Hindu"), times)
    except Exception:
        return    # a missing model must never stop a cull
    by_group: dict = {}
    for p, star in stars.items():
        v = out[p]
        v.star = star.why
        if v.verdict == REJECT:
            v.verdict = REVIEW
            v.stage = None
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
            elif v.verdict == DUPLICATE and not technical and _as_crisp(measurements, members[0], p):
                v.verdict = KEEP
                v.stage = None
                v.best_in_group = True
                v.reasons = [r for r in v.reasons if not r.startswith("Duplicate:")] + [
                    "⭐ also kept: one of the best frames of this moment"]
                kept += 1


def _as_crisp(measurements: dict[str, dict], best: str, p: str) -> bool:
    """Extra picks of a group must be as sharp as the best frame, not a softer copy of it."""
    d0, d1 = measurements[best].get("detail", 0.0), measurements[p].get("detail", 0.0)
    return not d0 or d1 >= 0.85 * d0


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


def why_not(best: str, other: str, measurements: dict[str, dict]) -> list[str]:
    """ "Why not this one?": how a frame compares with the chosen best, measured, in words."""
    mb, mo = measurements.get(best, {}), measurements.get(other, {})
    out = []
    cb, co = _closed(mb), _closed(mo)
    if co > cb:
        out.append(f"{co} closed or half-closed eye{'s' if co > 1 else ''} (best frame: {cb or 'none'})")
    nb, sb, rb = people_summary(mb)
    no, so, ro = people_summary(mo)
    if ro and rb and so < sb:
        out.append(f"fewer smiles: {so} of {ro} (best frame: {sb} of {rb})")

    def eyes(m):
        vals = [f.get("eye_sharpness") for _, f in _main_faces(m) if f.get("eye_sharpness")]
        return min(vals) if vals else None
    eb, eo = eyes(mb), eyes(mo)
    if eb and eo and eo < 0.85 * eb:
        out.append(f"eyes softer: {eo / eb:.0%} of the best frame's sharpness")
    db, do = mb.get("detail", 0.0), mo.get("detail", 0.0)
    if db and do and do < 0.95 * db:
        out.append(f"less fine detail (softer file or slight blur): {do / db:.0%} of the best frame")
    sb_, so_ = mb.get("sharpness", 0.0), mo.get("sharpness", 0.0)
    if sb_ and so_ and so_ < 0.85 * sb_ and not out:
        out.append(f"less sharp: {so_ / sb_:.0%} of the best frame")
    lb = [f.get("luma") for _, f in _main_faces(mb) if f.get("luma")]
    lo = [f.get("luma") for _, f in _main_faces(mo) if f.get("luma")]
    if lb and lo:
        d = _ev(median(lo)) - _ev(median(lb))
        if abs(d) >= 0.5:
            out.append(f"faces {abs(d):.1f} stops {'darker' if d > 0 else 'brighter'} than the best frame")
    return out or ["very close to the best frame: either is fine, the best scored a little higher overall"]


PICK_CLOSE = 0.15          # 2nd / 3rd picks must score within 15% of the best frame


def picks_for(size: int) -> int:
    """How many frames of a group of similar photos are kept."""
    return 1 if size <= 2 else (2 if size <= 5 else 3)


def _apply_groups(out: dict[str, Verdict], measurements: dict[str, dict]) -> None:
    """Stage 5: similar frames. The best 2-3 of each group are kept; the other good
    ones go to Duplicate review (nothing good is thrown away)."""
    from .groups import find_groups, name, rank_group

    for gi, members in enumerate(find_groups(measurements)):
        tiers = {p: _TIER[out[p].verdict] for p in members}
        g = rank_group(members, measurements, tiers, {p: out[p].taste for p in members})
        ranked = sorted(members, key=lambda p: -g.scores[p])
        for r, p in enumerate(ranked, 1):
            v = out[p]
            v.group, v.group_size, v.score, v.group_rank = gi, len(members), round(g.scores[p], 3), r
            v.best_in_group = False
        if len(members) == 1:
            out[members[0]].best_in_group = True
            continue
        alive = [p for p in ranked if out[p].verdict != REJECT]
        top = g.scores[ranked[0]]
        def as_crisp(p: str) -> bool:
            return out[p].verdict == KEEP and _as_crisp(measurements, alive[0], p)

        picks = alive[:1] + [p for p in alive[1:picks_for(len(members))]
                             if (top - g.scores[p]) / max(abs(top), 1e-6) <= PICK_CLOSE
                             and out[p].verdict == out[alive[0]].verdict and as_crisp(p)]
        if not picks:
            continue
        best = picks[0]
        for k, p in enumerate(picks):
            out[p].best_in_group = True
            out[p].reasons.append((f"Best of {len(members)} similar frames" + _why_best(best, members, measurements))
                                  if k == 0 else f"Also kept: #{k + 1} of {len(members)} similar frames")
        try:
            from .extras import face_swap_hints

            out[best].notes.extend(face_swap_hints(best, members, measurements))
        except Exception:
            pass
        for p in alive:
            if p in picks:
                continue
            v = out[p]
            if (top - g.scores[p]) / max(abs(top), 1e-6) <= 0.04:
                v.doubt("almost as good as the kept frame")
            if v.verdict in (KEEP, REVIEW):
                v.verdict = DUPLICATE
                v.stage = v.stage or "Similar frames"
                v.reasons.append(f"Duplicate: similar to {name(best)}, which is sharper / better (kept)")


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
        v = verdicts[p]
        new = KEEP if p in chosen else (DUPLICATE if v.verdict == KEEP and v.group_size > 1 and not v.best_in_group
                                        else REVIEW if v.verdict == KEEP else v.verdict)
        if new != verdicts[p].verdict:
            changes[p] = new
    return changes


# ----------------------------------------------------------------- summaries

_CATEGORIES = [
    ("Camera shake", "Camera shake"), ("Missed focus on the eyes", "Missed focus on eyes"),
    ("Eyes not sharp", "Missed focus on eyes"), ("Eyes slightly soft", "Soft eyes"),
    ("Missed focus on the main subject", "Missed focus"), ("Missed focus", "Missed focus"),
    ("Main subject", "Soft subject"), ("Slightly soft", "Slightly soft"), ("Blink", "Blink"),
    ("Half-blink", "Half-blink"), ("Eyes look shut", "Blink"), ("Composition", "Face cut at the edge"), ("Overexposed", "Overexposed"),
    ("Very bright", "Overexposed"), ("Highlights clipped", "Clipped highlights"),
    ("Underexposed", "Underexposed"), ("Severely underexposed", "Underexposed"), ("Tilted", "Tilted"),
    ("Heavy noise", "Noise"), ("Flash did not fire", "Missed flash"), ("Not your usual style", "Not your style"),
    ("Duplicate:", "Similar frame"), ("No moment", "No moment"),
    ("Weak moment", "No moment"), ("Weak frame", "Weak frame"),
    ("Weak photo overall", "Weak overall"),
    ("Blocked view", "Blocked view"), ("Flat, dull", "Dull / flat"), ("Dull, murky", "Dull / flat"),
    ("Overexposed:", "Overexposed"),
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
