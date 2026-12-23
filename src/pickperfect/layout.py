"""Arrange a shoot the way the photographer asked:

    <shoot>/2026-12-14/Day/Keep, Day/Review, Day/Duplicates, Day/Reject, Night/...
    <shoot>/Important/...   the ⭐ very important photos again, as hard links (no extra space)
    <shoot>/Videos/...      every video of the shoot in one folder

Day or night comes from the time the camera wrote into the photo (EXIF),
corrected for cameras whose clock was off, never from how bright the photo
looks. Photos taken after midnight and before DAY_STARTS belong to the night
of the date before (a reception that runs past midnight stays together).

Nothing is copied and nothing is deleted: photos are moved (a rename on the
same drive), every step is written to the undo log first.
"""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from pathlib import Path

from .decide import DUPLICATE, KEEP, REJECT, REVIEW

DAY_STARTS = 5           # hour; before this a photo belongs to the night before
IMPORTANT_DIR = "Important"
VIDEOS_DIR = "Videos"
NO_DATE_DIR = "No date"
PART_NAMES = ("Day", "Night")
VERDICT_DIRS = {KEEP: "Keep", REVIEW: "Review", DUPLICATE: "Duplicates", REJECT: "Reject"}
LINK_MARK = ".pickperfect-links"


@dataclass
class LayoutOptions:
    night_from: int = 18                      # hour the night starts
    rename: bool = False                      # Photo_0001... in time order
    prefix: str = "Photo"
    videos: bool = True
    important: bool = True
    clock_offsets: dict[str, float] = field(default_factory=dict)


@dataclass
class Section:
    date: str                                  # 2026-12-14, or "" when the photo has no time
    part: str                                  # Day | Night | ""
    keep: int = 0
    review: int = 0
    reject: int = 0
    duplicates: int = 0
    important: int = 0
    couple: int = 0                            # kept photos with both the bride and groom

    @property
    def title(self) -> str:
        if not self.date:
            return NO_DATE_DIR
        d = _dt.date.fromisoformat(self.date)
        return f"{d.strftime('%a %d %b %Y')} · {self.part}"


@dataclass
class LayoutPlan:
    folder: Path
    dest: dict[str, Path]                      # photo -> folder it goes to
    names: dict[str, str]                      # photo -> new file stem
    sections: list[Section]
    important: list[str]
    videos: list[Path]
    warnings: list[str]
    couple_found: bool


def section_of(t: _dt.datetime | None, night_from: int = 18) -> tuple[str, str]:
    if t is None:
        return "", ""
    if t.hour < DAY_STARTS:
        return (t.date() - _dt.timedelta(days=1)).isoformat(), "Night"
    return t.date().isoformat(), ("Night" if t.hour >= night_from else "Day")


def find_videos(folder: Path) -> list[Path]:
    from .imageio import VIDEO_EXTENSIONS
    from .scan import LINKS_DIR, SKIP_MARKERS, WORK_DIR

    out = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in {WORK_DIR, LINKS_DIR, IMPORTANT_DIR}
                   and not any((Path(root) / d / mk).exists() for mk in SKIP_MARKERS)]
        if Path(root) == folder / VIDEOS_DIR:
            continue
        out += [Path(root) / n for n in names if Path(n).suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(out)



def make_layout(folder: Path, measurements: dict[str, dict], verdicts: dict, final: dict[str, str],
                opts: LayoutOptions, people=None, clocks=None) -> LayoutPlan:
    """Work out where every photo goes, without touching any file."""
    from .arrange import camera_clocks, corrected_times, find_people
    from .important import pick_couple

    folder = Path(folder)
    if clocks is None:
        clocks = camera_clocks(measurements)
    offsets = {c.camera: c.offset_s for c in clocks}
    offsets.update(opts.clock_offsets)
    times = corrected_times(measurements, offsets)

    if people is None:
        try:
            people = find_people(measurements, list(verdicts), verdicts)
        except Exception:
            people = []
    pair = pick_couple(people) if people else None
    both = set(pair[0].photos) & set(pair[1].photos) if pair else set()

    paths = sorted(verdicts, key=lambda p: (times.get(p) or _dt.datetime.max, Path(p).name.lower()))
    dest: dict[str, Path] = {}
    sections: dict[tuple[str, str], Section] = {}
    important = []
    for p in paths:
        v = final.get(p) or verdicts[p].verdict
        date, part = section_of(times.get(p), opts.night_from)
        sec = sections.setdefault((date, part), Section(date, part))
        where = folder / date / part if date else folder / NO_DATE_DIR
        dest[p] = where / VERDICT_DIRS.get(v, "Keep")
        if VERDICT_DIRS.get(v) == "Reject":
            sec.reject += 1
        elif v == DUPLICATE:
            sec.duplicates += 1
        elif v == REVIEW:
            sec.review += 1
        else:
            sec.keep += 1
            if p in both:
                sec.couple += 1
        if getattr(verdicts[p], "star", None) and VERDICT_DIRS.get(v) in ("Keep", "Review"):
            important.append(p)
            sec.important += 1

    names: dict[str, str] = {}
    if opts.rename:
        from .arrange import _safe

        prefix = _safe(opts.prefix) or "Photo"
        width = max(4, len(str(len(paths))))
        for i, p in enumerate(paths, 1):
            names[p] = f"{prefix}_{i:0{width}d}"
    else:
        names = {p: Path(p).stem for p in paths}

    warnings = []
    for c in clocks:
        if not c.reference and not c.sure and c.camera not in opts.clock_offsets:
            warnings.append(f"Could not line up the clock of {c.camera} ({c.photos} photos): its photos are "
                            "placed by their own time.")
    order = sorted(sections.values(), key=lambda s: (s.date or "9999", s.part))
    if pair:
        for s in order:
            if s.date and s.keep >= 20 and s.couple == 0:
                warnings.append(f"Couple check: no kept photo of the bride and groom together on {s.title}. "
                                "Look in Reject or Review for one to rescue.")
    no_time = sections.get(("", ""))
    if no_time:
        warnings.append(f"{no_time.keep + no_time.reject:,} photos have no capture time in their EXIF, so they go "
                        f"into a \"{NO_DATE_DIR}\" folder.")
    return LayoutPlan(folder, dest, names, order, important,
                      find_videos(folder) if opts.videos else [], warnings, bool(pair))


@dataclass
class LayoutDone:
    moved: int
    videos: int
    linked: int
    link_error: str | None
    mapping: dict[str, str]


def apply_layout(plan: LayoutPlan, opts: LayoutOptions, progress=None) -> LayoutDone:
    """Move every photo into its Date / Day-Night / Keep-Reject folder."""
    from .scan import MoveLog, move_with_sidecars, remap_paths

    folder = plan.folder
    log = MoveLog(folder)
    moved = vids = 0
    total = len(plan.dest) + len(plan.videos)
    try:
        items = list(plan.dest.items())
        # two steps when renaming, so new names never collide with old ones (arranging twice)
        temp: list[tuple[str, Path]] = []
        for n, (p, d) in enumerate(items):
            src = Path(p)
            if not src.exists():
                continue
            if src.parent == d and not opts.rename:
                continue                     # already in place (arranged before)
            log.mkdir(d)
            stem = f"~pp{n:06d}" if opts.rename else plan.names[p]
            temp.append((p, move_with_sidecars(log, src, d, stem)))
            moved += 1
            if progress and n % 20 == 0:
                progress(n, total)
        if opts.rename:
            for p, t in temp:
                move_with_sidecars(log, t, t.parent, plan.names[p])
        if plan.videos:
            vd = folder / VIDEOS_DIR
            log.mkdir(vd)
            for v in plan.videos:
                if v.exists() and v.parent != vd:
                    move_with_sidecars(log, v, vd, v.stem)
                    vids += 1
        mapping = dict(log.mapping)
        linked, err = (0, None)
        if opts.important and plan.important:
            linked, err = _link_important(plan, log, mapping)
    finally:
        log.close()
        remap_paths(folder, log.mapping)
    if progress:
        progress(total, total)
    return LayoutDone(moved, vids, linked, err, log.mapping)


def _link_important(plan: LayoutPlan, log, mapping: dict[str, str]) -> tuple[int, str | None]:
    root = plan.folder / IMPORTANT_DIR
    made: list[Path] = []
    try:
        log.mkdir(root)
        mark = root / LINK_MARK
        if not mark.exists():
            mark.write_text("The very important photos again, as hard links made by PickPerfect.\n"
                            "They take no extra space: deleting one here does not delete the photo.\n")
        for p in plan.important:
            src = Path(mapping.get(p, p))
            date = src.parent.parent.parent.name if src.parent.name in ("Keep", "Review", "Duplicates", "Reject") else ""
            d = root / date if date and date != plan.folder.name else root
            log.mkdir(d)
            dest = d / src.name
            if dest.exists() or not src.exists():
                continue
            os.link(src, dest)
            log.link(dest)
            made.append(dest)
    except OSError as e:
        # FAT/exFAT cards and some network drives cannot hold hard links: a list instead, nothing copied
        from .scan import drop_link

        for f in made:
            drop_link(Path(f))
        from .scan import WORK_DIR

        lst = plan.folder / WORK_DIR / "important_photos.txt"
        lst.write_text("\n".join(str(Path(mapping.get(p, p))) for p in plan.important) + "\n", encoding="utf-8")
        return 0, (f"This drive cannot make linked folders ({e.strerror or e}), so no Important folder was made. "
                   f"The list of very important photos is in {lst}.")
    return len(made), None


def gallery_order(paths: list[str], measurements: dict[str, dict], verdicts: dict,
                  night_from: int = 18) -> tuple[list[str], list[str]]:
    """Photos for the client gallery: the ⭐ highlights first, then by date and day / night,
    in the order they were taken (all cameras lined up). Returns (paths, section headings)."""
    from .arrange import camera_clocks, corrected_times

    try:
        times = corrected_times(measurements, {c.camera: c.offset_s for c in camera_clocks(measurements)})
    except Exception:
        times = {}
    key = lambda p: (times.get(p) or _dt.datetime.max, Path(p).name.lower())   # noqa: E731
    stars = sorted([p for p in paths if getattr(verdicts.get(p), "star", None)], key=key)
    rest = sorted([p for p in paths if p not in set(stars)], key=key)
    out, heads = list(stars), ["Highlights"] * len(stars)
    for p in rest:
        date, part = section_of(times.get(p), night_from)
        out.append(p)
        heads.append(Section(date, part).title if date else "More photos")
    return out, heads
