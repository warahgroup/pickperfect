"""Arrange a culled shoot: camera clocks, moments, people, order, album picks.

Nothing here copies a full-size photo. Files are renamed in place or moved
into folders on the same drive (instant, no extra space). Album and people
folders are hard links: a second name for the same file, which also takes no
space. Every step is written to the shoot's undo log.

Steps
1. Camera clocks: when several cameras shot the same event, photos of the same
   moment are matched across cameras and the time difference between their
   clocks is measured, so the order is right across all cameras.
2. Moments: the shoot is split where time jumps or the scene changes, and each
   moment gets a name guessed from what the photos show (haldi, ceremony,
   reception...). The photographer can rename any of them.
3. People: faces are grouped by person (SFace identity codes). The most
   photographed people are the key people; the photographer names them.
4. Order: by time, in story order, or best first inside each moment.
5. Album picks: the best N, spread over every moment and every key person.
6. Coverage: warns when a key person has no photo in the final set.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .decide import KEEP, REJECT, REVIEW
from .embeddings import unpack
from .scan import LINKS_DIR


# ----------------------------------------------------------------- moment names

# key -> (folder name, what it looks like, for SigLIP 2)
WEDDING_MOMENTS: dict[str, tuple[str, list[str]]] = {
    "details": ("Details and decor", ["a close-up of wedding rings and jewellery", "flower decoration at a wedding venue",
                                      "an empty decorated wedding hall"]),
    "getting_ready": ("Getting ready", ["a bride getting her makeup done", "a groom getting dressed before the wedding"]),
    "haldi": ("Haldi", ["a haldi ceremony with yellow turmeric paste on faces", "people in yellow clothes applying turmeric"]),
    "mehendi": ("Mehendi", ["henna mehndi designs on a bride's hands", "women applying mehndi at a mehendi ceremony"]),
    "sangeet": ("Sangeet", ["people dancing on a stage at a sangeet night", "a dance performance at a wedding party"]),
    "baraat": ("Baraat", ["a groom arriving on a horse in a baraat procession", "a wedding procession dancing in the street"]),
    "ceremony": ("Ceremony", ["a wedding ceremony with the couple at the altar or mandap",
                              "a hindu wedding ritual around the sacred fire", "a priest performing a wedding ritual"]),
    "couple": ("Couple portraits", ["a romantic portrait of the bride and groom", "a couple posing together outdoors"]),
    "family": ("Family photos", ["a posed group photo of a family", "a large group of people posing in rows"]),
    "reception": ("Reception", ["a wedding reception with guests and a decorated stage", "guests eating dinner at a party"]),
    "cake": ("Cake and first dance", ["the couple cutting the wedding cake", "the bride and groom's first dance"]),
}
EVENT_MOMENTS: dict[str, tuple[str, list[str]]] = {
    "arrivals": ("Arrivals", ["guests arriving at an event entrance", "people greeting each other at the entrance"]),
    "details": ("Details and decor", ["a close-up of event decoration", "an empty decorated hall"]),
    "stage": ("Stage and speeches", ["a person giving a speech on stage", "a presenter with a microphone"]),
    "performance": ("Performances", ["a dance or music performance on stage", "a band playing music"]),
    "crowd": ("Guests", ["guests talking and laughing at a party", "a crowd of people at an event"]),
    "food": ("Food", ["food served on a buffet table", "people eating dinner"]),
    "group": ("Group photos", ["a posed group photo", "people posing in rows for a photo"]),
}
STORY = {
    "wedding": ["details", "getting_ready", "haldi", "mehendi", "sangeet", "baraat", "ceremony", "family", "couple",
                "reception", "cake"],
    "event": ["details", "arrivals", "stage", "performance", "crowd", "food", "group"],
}
MOMENT_SETS = {"wedding": WEDDING_MOMENTS, "event": EVENT_MOMENTS}

GAP_NEW_MOMENT = 30 * 60        # a pause this long always starts a new moment (seconds)
GAP_MAYBE = 5 * 60              # a shorter pause starts one only if the scene changes too
SCENE_CHANGE = 0.78             # mean-embedding similarity below this = different scene
MIN_MOMENT = 8                  # smaller moments are joined to their nearest neighbour
LABEL_SHARE = 0.35              # a name needs this share of the moment's votes

# ----------------------------------------------------------------- people

SAME_PERSON = 0.42              # SFace cosine; OpenCV's own threshold is 0.363
MERGE_PEOPLE = 0.50             # two groups whose centres are this close are one person
MIN_PERSON_PHOTOS = 3
KEY_PEOPLE = 12

# ----------------------------------------------------------------- clocks

CLOCK_MATCH = 0.85              # DINOv2 similarity for "the same moment from two cameras"
CLOCK_WINDOW = 120              # seconds; the most common difference inside this window wins
CLOCK_MIN_MATCHES = 5


@dataclass
class CameraClock:
    camera: str
    photos: int
    offset_s: float = 0.0        # add this to the camera's times
    matches: int = 0
    sure: bool = False
    reference: bool = False


@dataclass
class Person:
    id: int
    name: str
    photos: list[str]                         # paths, best first
    face: tuple[str, tuple[float, float, float, float]] | None = None   # (path, box) of a good face
    key: bool = False


@dataclass
class Moment:
    index: int
    key: str | None                           # guessed kind of moment, e.g. "haldi"
    name: str
    paths: list[str]
    start: _dt.datetime | None = None
    end: _dt.datetime | None = None


@dataclass
class Options:
    which: str = "keep"                       # keep | keep_review | all
    order: str = "time"                       # time | story | best
    mode: str = "rename"                      # rename (in place) | folders (move into moment folders)
    prefix: str = "Photo"
    keep_original_name: bool = False
    album: int = 0                            # 0 = no album picks
    people_folders: bool = False
    clock_offsets: dict[str, float] = field(default_factory=dict)    # camera -> seconds (photographer's fix)
    moment_names: dict[int, str] = field(default_factory=dict)      # moment index -> name
    person_names: dict[int, str] = field(default_factory=dict)      # person id -> name


@dataclass
class Plan:
    folder: Path
    clocks: list[CameraClock]
    moments: list[Moment]
    people: list[Person]
    order: list[str]                          # chosen photos in final order
    moment_of: dict[str, int]
    album: list[str]
    warnings: list[str]
    names: dict[str, str]                     # path -> new file stem


# ================================================================= analysis


def _time(m: dict) -> _dt.datetime | None:
    t = m.get("capture_time")
    if not t:
        return None
    try:
        return _dt.datetime.fromisoformat(t)
    except ValueError:
        return None


def _vec(m: dict, key: str) -> np.ndarray | None:
    v = m.get(key)
    return unpack(v) if v else None


def camera_clocks(measurements: dict[str, dict]) -> list[CameraClock]:
    """Measure how far each camera's clock is from the main camera's."""
    by_cam: dict[str, list[str]] = {}
    for p, m in measurements.items():
        if _time(m) is not None:
            by_cam.setdefault(m.get("camera") or "Unknown camera", []).append(p)
    if not by_cam:
        return []
    cams = sorted(by_cam, key=lambda c: -len(by_cam[c]))
    ref = cams[0]
    out = [CameraClock(ref, len(by_cam[ref]), reference=True, sure=True)]

    def mat(paths):
        rows, keep = [], []
        for p in paths:
            v = _vec(measurements[p], "embedding")
            if v is not None:
                rows.append(v)
                keep.append(p)
        return (np.stack(rows) if rows else np.zeros((0, 1), np.float32)), keep

    ref_mat, ref_paths = mat(by_cam[ref])
    ref_t = np.array([_time(measurements[p]).timestamp() for p in ref_paths])
    for cam in cams[1:]:
        c = CameraClock(cam, len(by_cam[cam]))
        out.append(c)
        cm, cpaths = mat(by_cam[cam])
        if not len(cpaths) or not len(ref_paths) or cm.shape[1] != ref_mat.shape[1]:
            continue
        diffs = []
        best_ref_for_cam = np.empty(len(cpaths), int)
        best_sim = np.empty(len(cpaths), np.float32)
        best_cam_for_ref = np.full(len(ref_paths), -1)
        best_ref_sim = np.full(len(ref_paths), -1.0, np.float32)
        for i in range(0, len(cpaths), 512):        # chunks keep memory small for 20k-photo shoots
            s = cm[i:i + 512] @ ref_mat.T
            best_ref_for_cam[i:i + 512] = s.argmax(axis=1)
            best_sim[i:i + 512] = s.max(axis=1)
            col_best = s.max(axis=0)
            better = col_best > best_ref_sim
            best_ref_sim[better] = col_best[better]
            best_cam_for_ref[better] = s.argmax(axis=0)[better] + i
        for i, j in enumerate(best_ref_for_cam):
            if best_sim[i] >= CLOCK_MATCH and best_cam_for_ref[j] == i:    # each other's best match
                diffs.append(ref_t[j] - _time(measurements[cpaths[i]]).timestamp())
        c.matches = len(diffs)
        if len(diffs) < CLOCK_MIN_MATCHES:
            continue
        d = np.sort(np.array(diffs))
        # the densest window of differences: robust to a few wrong matches
        hi = np.searchsorted(d, d + CLOCK_WINDOW, side="right")
        k = int(np.argmax(hi - np.arange(len(d))))
        inside = d[k:hi[k]]
        if len(inside) >= CLOCK_MIN_MATCHES and len(inside) >= 0.3 * len(d):
            c.offset_s = float(np.median(inside))
            c.sure = True
    return out


def corrected_times(measurements: dict[str, dict], offsets: dict[str, float]) -> dict[str, _dt.datetime | None]:
    out = {}
    for p, m in measurements.items():
        t = _time(m)
        if t is not None:
            t = t + _dt.timedelta(seconds=offsets.get(m.get("camera") or "Unknown camera", 0.0))
        out[p] = t
    return out


def find_moments(paths: list[str], measurements: dict[str, dict], times: dict[str, _dt.datetime | None],
                 kind: str = "wedding") -> list[Moment]:
    """Split the shoot into moments (time order) and guess a name for each."""
    timed = sorted((p for p in paths if times.get(p)), key=lambda p: (times[p], p))
    untimed = sorted(p for p in paths if not times.get(p))
    if not timed:
        return [Moment(0, None, "All photos", untimed)] if untimed else []
    embs = [_vec(measurements[p], "siglip") for p in timed]
    cuts = [0]
    for i in range(1, len(timed)):
        gap = (times[timed[i]] - times[timed[i - 1]]).total_seconds()
        if gap >= GAP_NEW_MOMENT:
            cuts.append(i)
        elif gap >= GAP_MAYBE:
            a = [e for e in embs[max(cuts[-1], i - 15):i] if e is not None]
            b = [e for e in embs[i:i + 15] if e is not None]
            if a and b:
                ma, mb = np.mean(a, axis=0), np.mean(b, axis=0)
                sim = float(ma @ mb / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-8))
                if sim < SCENE_CHANGE:
                    cuts.append(i)
            else:
                cuts.append(i)
    groups = [timed[a:b] for a, b in zip(cuts, cuts[1:] + [len(timed)])]
    # join tiny moments to the closer neighbour in time
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for gi, g in enumerate(groups):
            if len(g) >= MIN_MOMENT:
                continue
            before = (times[g[0]] - times[groups[gi - 1][-1]]).total_seconds() if gi > 0 else float("inf")
            after = (times[groups[gi + 1][0]] - times[g[-1]]).total_seconds() if gi + 1 < len(groups) else float("inf")
            if before <= after:
                groups[gi - 1] = groups[gi - 1] + g
            else:
                groups[gi + 1] = g + groups[gi + 1]
            del groups[gi]
            changed = True
            break
    labels = _guess_labels(groups, measurements, kind)
    moments = []
    for i, (g, key) in enumerate(zip(groups, labels)):
        name = MOMENT_SETS[kind][key][0] if key else f"Moment {i + 1}"
        moments.append(Moment(i, key, name, g, times[g[0]], times[g[-1]]))
    if untimed:
        moments.append(Moment(len(moments), None, "No date", untimed))
    _unique_names(moments)
    return moments


_PROTOS: dict[str, np.ndarray] = {}


def _guess_labels(groups: list[list[str]], measurements: dict[str, dict], kind: str) -> list[str | None]:
    labels = MOMENT_SETS.get(kind)
    if not labels:
        return [None] * len(groups)
    keys = list(labels)
    try:
        if kind not in _PROTOS:
            from .embeddings import siglip_text_embed

            protos = []
            for k in keys:
                t = siglip_text_embed(labels[k][1]).mean(axis=0)
                protos.append(t / (np.linalg.norm(t) + 1e-8))
            _PROTOS[kind] = np.stack(protos)
        protos = _PROTOS[kind]
    except Exception:
        return [None] * len(groups)    # text model missing: moments are simply numbered
    out = []
    for g in groups:
        votes: dict[str, int] = {}
        n = 0
        for p in g:
            e = _vec(measurements[p], "siglip")
            if e is None:
                continue
            n += 1
            k = keys[int(np.argmax(protos @ e))]
            votes[k] = votes.get(k, 0) + 1
        best = max(votes.items(), key=lambda kv: kv[1]) if votes else None
        out.append(best[0] if best and best[1] >= LABEL_SHARE * n else None)
    return out


def _unique_names(moments: list[Moment]) -> None:
    seen: dict[str, int] = {}
    for m in moments:
        seen[m.name] = seen.get(m.name, 0) + 1
        if seen[m.name] > 1:
            m.name = f"{m.name} {seen[m.name]}"


def find_people(measurements: dict[str, dict], paths: list[str], verdicts: dict | None = None) -> list[Person]:
    """Group faces by person. Most photographed first."""
    codes, owners, boxes, sizes = [], [], [], []
    for p in paths:
        for f in measurements[p].get("faces") or []:
            if f.get("identity"):
                codes.append(unpack(f["identity"]))
                owners.append(p)
                boxes.append(tuple(f["box"]))
                sizes.append(f["box"][2] * f["box"][3] * (1.0 if not f.get("eyes_closed") else 0.3))
    if not codes:
        return []
    x = np.stack(codes)
    order = np.argsort(sizes)[::-1]          # big, clear faces start the groups
    centres: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    member: list[list[int]] = []
    for i in order:
        if centres:
            sims = np.stack(centres) @ x[i]
            j = int(np.argmax(sims))
            if sims[j] >= SAME_PERSON:
                member[j].append(i)
                sums[j] = sums[j] + x[i]
                centres[j] = sums[j] / (np.linalg.norm(sums[j]) + 1e-8)
                continue
        centres.append(x[i].copy())
        sums.append(x[i].copy())
        member.append([i])
    # merge groups that turned out to be the same person
    merged = True
    while merged and len(centres) > 1:
        merged = False
        c = np.stack(centres)
        s = c @ c.T
        np.fill_diagonal(s, -1)
        a, b = np.unravel_index(int(np.argmax(s)), s.shape)
        if s[a, b] >= MERGE_PEOPLE:
            a, b = min(a, b), max(a, b)
            member[a] += member.pop(b)
            sums[a] = sums[a] + sums.pop(b)
            centres.pop(b)
            centres[a] = sums[a] / (np.linalg.norm(sums[a]) + 1e-8)
            merged = True
    score = {p: (verdicts[p].score if verdicts and p in verdicts else 0.0) for p in paths}
    people = []
    for idxs in member:
        photos = sorted({owners[i] for i in idxs}, key=lambda p: -score[p])
        if len(photos) < MIN_PERSON_PHOTOS:
            continue
        best = max(idxs, key=lambda i: sizes[i])
        people.append(Person(0, "", photos, (owners[best], boxes[best])))
    people.sort(key=lambda pr: -len(pr.photos))
    for i, pr in enumerate(people):
        pr.id = i + 1
        pr.name = f"Person {i + 1}"
        pr.key = i < KEY_PEOPLE
    return people


# ================================================================= planning


def _chosen(verdicts: dict, final: dict[str, str], which: str) -> list[str]:
    ok = {"keep": {KEEP}, "keep_review": {KEEP, REVIEW}, "all": {KEEP, REVIEW, REJECT}}[which]
    return [p for p in verdicts if final.get(p, verdicts[p].verdict) in ok]


def _rank(p: str, verdicts: dict, final: dict[str, str]) -> tuple:
    v = verdicts[p]
    return (final.get(p, v.verdict) == KEEP, v.best_in_group, v.score + (v.taste or 0.0))


def album_picks(n: int, moments: list[Moment], people: list[Person], verdicts: dict, final: dict[str, str],
                measurements: dict[str, dict]) -> list[str]:
    """The best n photos for an album: every moment gets a share, no two
    near-copies, and every key person appears at least once."""
    if n <= 0:
        return []
    pool_of = {m.index: [p for p in m.paths if final.get(p, verdicts[p].verdict) == KEEP] for m in moments}
    pool_of = {k: sorted(v, key=lambda p: _rank(p, verdicts, final), reverse=True) for k, v in pool_of.items() if v}
    if not pool_of:
        return []
    total = sum(np.sqrt(len(v)) for v in pool_of.values())
    quota = {k: max(1, round(n * np.sqrt(len(v)) / total)) for k, v in pool_of.items()}
    picks: list[str] = []
    picked_embs: list[np.ndarray] = []
    used_groups: set = set()

    def try_add(p: str) -> bool:
        v = verdicts[p]
        if p in picks or (v.group is not None and v.group_size > 1 and v.group in used_groups):
            return False
        e = _vec(measurements[p], "siglip")
        if e is not None and picked_embs and float((np.stack(picked_embs) @ e).max()) >= 0.92:
            return False
        picks.append(p)
        if e is not None:
            picked_embs.append(e)
        if v.group is not None and v.group_size > 1:
            used_groups.add(v.group)
        return True

    for k, pool in pool_of.items():
        got = 0
        for p in pool:
            if got >= quota[k]:
                break
            got += try_add(p)
    # fill up (or trim) to exactly n, best first
    rest = sorted((p for pool in pool_of.values() for p in pool if p not in picks),
                  key=lambda p: _rank(p, verdicts, final), reverse=True)
    for p in rest:
        if len(picks) >= n:
            break
        try_add(p)
    if len(picks) > n:
        picks.sort(key=lambda p: _rank(p, verdicts, final), reverse=True)
        picks = picks[:n]
    # every key person at least once
    for person in (pr for pr in people if pr.key):
        if any(p in picks for p in person.photos):
            continue
        theirs = [p for p in person.photos if final.get(p, verdicts[p].verdict) == KEEP]
        if not theirs:
            continue
        add = theirs[0]
        g = verdicts[add].group
        same = next((p for p in picks if g is not None and verdicts[add].group_size > 1 and verdicts[p].group == g), None)
        covered = {q for pr in people if pr.key for q in pr.photos}
        drop = same or next((p for p in sorted(picks, key=lambda p: _rank(p, verdicts, final)) if p not in covered), None)
        if drop is None and len(picks) >= n:
            continue
        if drop is None:
            picks.append(add)
        else:
            picks[picks.index(drop)] = add
    return picks


def coverage_warnings(people: list[Person], chosen: list[str], album: list[str]) -> list[str]:
    out = []
    chosen_s, album_s = set(chosen), set(album)
    for pr in people:
        if not pr.key:
            continue
        n = sum(p in chosen_s for p in pr.photos)
        if n == 0:
            out.append(f"{pr.name} is in {len(pr.photos)} photos of the shoot but in none of the ones you are keeping.")
        elif album and not any(p in album_s for p in pr.photos):
            out.append(f"{pr.name} has no photo in the album picks.")
    return out


def _safe(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".")
    return name[:60] or "Photos"


def make_plan(folder: Path, measurements: dict[str, dict], verdicts: dict, final: dict[str, str],
              opts: Options, kind: str = "wedding", clocks: list[CameraClock] | None = None,
              moments: list[Moment] | None = None, people: list[Person] | None = None) -> Plan:
    """Work out the whole arrangement without touching any file."""
    chosen = _chosen(verdicts, final, opts.which)
    if clocks is None:
        clocks = camera_clocks(measurements)
    offsets = {c.camera: c.offset_s for c in clocks}
    offsets.update(opts.clock_offsets)
    times = corrected_times(measurements, offsets)
    if moments is None:
        moments = find_moments(list(verdicts), measurements, times, kind)
    for m in moments:
        if m.index in opts.moment_names and opts.moment_names[m.index].strip():
            m.name = opts.moment_names[m.index].strip()
    if people is None:
        people = find_people(measurements, list(verdicts), verdicts)
    for pr in people:
        if pr.id in opts.person_names and opts.person_names[pr.id].strip():
            pr.name = opts.person_names[pr.id].strip()

    seq = list(moments)
    if opts.order == "story" and kind in STORY:
        rank = {k: i for i, k in enumerate(STORY[kind])}
        last, keyed = -1, []
        for m in moments:        # unknown moments keep their place after the one before them
            last = rank.get(m.key, last) if m.key else last
            keyed.append((last, m.start or _dt.datetime.max, m.index))
        seq = [moments[i] for *_, i in sorted(keyed)]
    chosen_s = set(chosen)
    order: list[str] = []
    moment_of: dict[str, int] = {}
    for m in seq:
        ps = [p for p in m.paths if p in chosen_s]
        if opts.order == "best":
            ps.sort(key=lambda p: _rank(p, verdicts, final), reverse=True)
        else:
            ps.sort(key=lambda p: (times.get(p) or _dt.datetime.max, p))
        order += ps
        for p in ps:
            moment_of[p] = m.index
    album = album_picks(opts.album, moments, people, verdicts, final, measurements)
    warnings = coverage_warnings(people, chosen, album)
    for c in clocks:
        if not c.reference and not c.sure and c.camera not in opts.clock_offsets:
            warnings.append(f"Could not line up the clock of {c.camera} ({c.photos} photos): its photos are "
                            "placed by their own time. You can enter the difference yourself.")
    prefix = _safe(opts.prefix) or "Photo"
    width = max(4, len(str(len(order))))
    names = {}
    for i, p in enumerate(order, 1):
        stem = f"{prefix}_{i:0{width}d}"
        if opts.keep_original_name:
            stem += "_" + Path(p).stem
        names[p] = stem
    return Plan(Path(folder), clocks, moments, people, order, moment_of, album, warnings, names)


# ================================================================= doing it


@dataclass
class Done:
    moved: int
    linked: int
    link_error: str | None
    mapping: dict[str, str]        # old path -> new path, for every photo that moved
    names_file: Path | None


def apply_plan(plan: Plan, opts: Options, progress=None) -> Done:
    """Rename or move the chosen photos; make album / people link folders."""
    from .scan import MoveLog, move_with_sidecars, remap_paths

    folder = plan.folder
    log = MoveLog(folder)
    moved = 0
    total = len(plan.order)
    try:
        if opts.mode == "folders":
            dirs = {}
            for k, m in enumerate([m for m in _moment_sequence(plan) if any(plan.moment_of.get(p) == m.index for p in plan.order)], 1):
                dirs[m.index] = folder / f"{k:02d} {_safe(m.name)}"
            for d in dirs.values():
                log.mkdir(d)
            for n, p in enumerate(plan.order):
                src = Path(p)
                if not src.exists():
                    continue
                move_with_sidecars(log, src, dirs[plan.moment_of[p]], plan.names[p])
                moved += 1
                if progress and n % 20 == 0:
                    progress(n, total)
        else:
            # two steps, so new names never collide with old ones (re-arranging a shoot twice)
            temp: list[tuple[str, Path]] = []
            for n, p in enumerate(plan.order):
                src = Path(p)
                if not src.exists():
                    continue
                temp.append((p, move_with_sidecars(log, src, src.parent, f"~pp{n:06d}")))
                if progress and n % 20 == 0:
                    progress(n // 2, total)
            for n, (p, tsrc) in enumerate(temp):
                move_with_sidecars(log, tsrc, tsrc.parent, plan.names[p])
                moved += 1
                if progress and n % 20 == 0:
                    progress((total + n) // 2, total)
        mapping = dict(log.mapping)
        current = lambda p: Path(_follow(mapping, p))   # noqa: E731
        linked, link_error = 0, None
        if plan.album or (opts.people_folders and plan.people):
            linked, link_error = _make_links(plan, opts, log, current)
        names_file = _write_names(plan, mapping, folder)
    finally:
        log.close()
        remap_paths(folder, log.mapping)
    return Done(moved, linked, link_error, log.mapping, names_file)


def _follow(mapping: dict[str, str], p: str) -> str:
    return mapping.get(p, p)


def _moment_sequence(plan: Plan) -> list[Moment]:
    seen, out = set(), []
    for p in plan.order:
        i = plan.moment_of[p]
        if i not in seen:
            seen.add(i)
            out.append(next(m for m in plan.moments if m.index == i))
    return out


def _make_links(plan: Plan, opts: Options, log, current) -> tuple[int, str | None]:
    root = plan.folder / LINKS_DIR
    jobs: list[tuple[Path, Path]] = []
    if plan.album:
        d = root / "Album picks"
        for i, p in enumerate(sorted(plan.album, key=lambda q: plan.order.index(q) if q in plan.order else 1e9), 1):
            src = current(p)
            jobs.append((src, d / f"{i:03d}_{src.name}"))
    if opts.people_folders:
        chosen = set(plan.order)
        for pr in plan.people:
            if not pr.key:
                continue
            d = root / "People" / _safe(pr.name)
            for p in pr.photos:
                if p in chosen:
                    src = current(p)
                    jobs.append((src, d / src.name))
    n = 0
    try:
        log.mkdir(root)
        (root / ".pickperfect-links").write_text("Folders of hard links made by PickPerfect. They take no extra space.\n")
        for src, dest in jobs:
            log.mkdir(dest.parent)
            if dest.exists() or not src.exists():
                continue
            os.link(src, dest)
            log.link(dest)
            n += 1
    except OSError as e:
        # FAT/exFAT cards and some network drives cannot hold hard links: write lists instead
        from .scan import drop_link

        for f in log._links:
            drop_link(Path(f))
        _write_lists(plan, opts, current)
        return 0, (f"This drive cannot make linked folders ({e.strerror or e}). "
                   "The album picks and people are saved as lists in the .pickperfect folder instead.")
    return n, None


def _write_lists(plan: Plan, opts: Options, current) -> None:
    from .scan import WORK_DIR

    d = plan.folder / WORK_DIR
    if plan.album:
        (d / "album_picks.txt").write_text("\n".join(current(p).name for p in plan.album) + "\n", encoding="utf-8")
    if opts.people_folders:
        with open(d / "people.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["person", "file"])
            for pr in plan.people:
                if pr.key:
                    for p in pr.photos:
                        w.writerow([pr.name, current(p).name])


def _write_names(plan: Plan, mapping: dict[str, str], folder: Path) -> Path | None:
    from .scan import WORK_DIR

    if not mapping:
        return None
    f = folder / WORK_DIR / "arranged_names.csv"
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["new name", "original name", "moment", "folder"])
        names = {m.index: m.name for m in plan.moments}
        for p in plan.order:
            new = Path(mapping.get(p, p))
            w.writerow([new.name, Path(p).name, names.get(plan.moment_of.get(p), ""), str(new.parent)])
    return f
