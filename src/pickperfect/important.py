"""⭐ Very important photos: the moments a wedding album cannot miss.

These photos are never rejected automatically (at worst they go to Review),
and for each ⭐ moment the best 2-3 frames are kept, not only one.

How they are found, all offline:
1. Rituals (Tamil / South Indian weddings): what the photo shows is compared
   with descriptions of each ritual (SigLIP 2 reads images and words in the
   same space). Only photos that stand out for a ritual compared with the rest
   of the same shoot, and match it better than everyday wedding subjects,
   count, so a normal stage photo or portrait is not a "thali" photo.
2. Peak moments: when the photographers suddenly fire many frames within a
   few seconds (often from several cameras), something important is happening.
3. The couple: the two most photographed people who appear together. Their
   best portraits and best photos together are marked.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

from .embeddings import unpack

RITUALS: dict[str, tuple[str, list[str]]] = {
    "thali": ("Thali tying (muhurtham)", [
        "a groom tying a sacred thread necklace around the bride's neck at a hindu wedding",
        "the thali or mangalsutra tying moment at a south indian wedding"]),
    "maalai": ("Garland exchange (maalai maatral)", [
        "a bride and groom exchanging flower garlands", "the couple putting flower garlands on each other"]),
    "kanyadaan": ("Kanyadaanam", [
        "a father placing the bride's hand in the groom's hand", "parents giving away the bride in a hindu ritual"]),
    "saptapadi": ("Saptapadi / metti", [
        "the bride and groom walking around the sacred fire", "a toe ring being put on the bride's foot"]),
    "oonjal": ("Oonjal (swing)", [
        "a bride and groom sitting on a decorated swing", "women circling a couple on a swing"]),
    "rings": ("Ring exchange", ["a close-up of a couple exchanging wedding rings", "putting a ring on a finger"]),
    "akshathai": ("Akshathai blessing", [
        "guests showering rice and flowers on the bride and groom", "elders blessing the bride and groom"]),
    "stage": ("Stage photo with family", [
        "a family posing with the bride and groom on a decorated wedding stage",
        "a group photo with the couple on a wedding reception stage"]),
    "emotion": ("Emotional moment", [
        "a person crying with emotion at a wedding", "an emotional hug between the bride and her parents"]),
}
_COMMON = {k: RITUALS[k] for k in ("rings", "stage", "emotion")}
WEDDING_STYLES: dict[str, dict[str, tuple[str, list[str]]]] = {
    "Tamil Hindu": RITUALS,
    "Other Hindu": {
        "varmala": ("Varmala (garland exchange)", [
            "a bride and groom exchanging flower garlands on a stage", "the varmala ceremony at a north indian wedding"]),
        "pheras": ("Pheras around the sacred fire", [
            "the bride and groom walking around the sacred fire", "a couple taking seven rounds around a fire"]),
        "sindoor": ("Sindoor", ["a groom applying red sindoor powder to the bride's hair parting"]),
        "kanyadaan": RITUALS["kanyadaan"],
        "haldi": ("Haldi", ["people applying yellow turmeric paste to the bride or groom"]),
        "mehendi": ("Mehendi", ["close-up of henna designs on a bride's hands"]),
        **_COMMON},
    "Muslim": {
        "nikah": ("Nikah", ["a bride or groom signing the nikah marriage contract", "a qazi reading the nikah"]),
        "mehendi": ("Mehendi", ["close-up of henna designs on a bride's hands"]),
        "rukhsati": ("Rukhsati (farewell)", ["an emotional farewell of the bride with her family"]),
        "mirror": ("Aarsi mushaf", ["a bride and groom looking at each other in a mirror"]),
        **_COMMON},
    "Christian": {
        "aisle": ("Walking down the aisle", ["a bride walking down the church aisle with her father"]),
        "vows": ("Vows", ["a bride and groom holding hands saying vows at the church altar"]),
        "kiss": ("First kiss", ["a bride and groom kissing at the altar"]),
        "thali": ("Thali / minnu tying", ["a groom tying a small pendant necklace on the bride in a church"]),
        "cake": ("Cake cutting", ["a bride and groom cutting a wedding cake together"]),
        **_COMMON},
    "Sikh": {
        "laavan": ("Laavan", ["a bride and groom walking around the guru granth sahib in a gurdwara"]),
        "anand": ("Anand Karaj", ["a sikh couple sitting in front of the guru granth sahib"]),
        "varmala": ("Varmala (garland exchange)", ["a bride and groom exchanging flower garlands"]),
        "chooda": ("Chooda / kaleere", ["a bride wearing red bangles with golden kaleere hanging"]),
        **_COMMON},
}
BASELINE = ["a photo at an indian wedding", "guests at a wedding", "a wedding venue with people"]
# Everything else a wedding shoot is full of. A photo that matches one of these better than any
# ritual is not that ritual, however much it stands out from the rest of the shoot. Nothing here
# describes a fault (blurred, dark, from behind): a bad frame of a real ritual must keep its star.
EVERYDAY = [
    "a portrait of a bride", "a portrait of a woman", "a portrait of a man", "a woman in a saree", "a man in a suit",
    "a bride and groom posing for a photo", "a couple smiling at the camera", "a couple kissing",
    "a group of friends posing for a photo", "a child at a wedding", "a baby", "a bride walking",
    "guests at a wedding reception", "people dancing at a party", "a crowd of people",
    "people sitting at tables eating", "people standing and talking", "a musician playing on a stage",
    "a traditional dance performance", "a person holding a glass and giving a speech",
    "a woman getting her make-up or hair done", "a bride's dress", "a close-up of jewellery", "a wedding cake",
    "flowers and wedding decoration", "a wedding venue with chairs", "food on a table", "a car", "a street scene",
    "a temple or church building", "a dog or other animal"]

RITUAL_Z = 2.2              # stands out this far from the rest of the shoot
RITUAL_TOP = 0.04           # and is in the top 4% of the shoot for that ritual
EVERYDAY_MARGIN = 0.01      # and matches the ritual better than any everyday subject by this much
PEAK_WINDOW_S = 5.0         # frames within +-5 s
PEAK_MIN_FRAMES = 10
PEAK_FACTOR = 4.0           # times the shoot's usual pace
KEEP_PER_MOMENT = 3


@dataclass
class Star:
    why: str                 # e.g. "Thali tying (muhurtham)"
    moment: str              # photos of one moment share this id


_PROTOS: dict[str, np.ndarray] = {}


def _beats_everyday(x: np.ndarray, style: str) -> np.ndarray:
    """For each photo and ritual: does it match the ritual clearly better than any everyday subject?"""
    from .embeddings import siglip_text_embed

    if "everyday" not in _PROTOS:
        _PROTOS["everyday"] = siglip_text_embed(EVERYDAY)
    if f"{style}:words" not in _PROTOS:
        rituals = WEDDING_STYLES.get(style, RITUALS)
        texts = [siglip_text_embed(rituals[k][1]) for k in rituals]
        _PROTOS[f"{style}:words"] = np.concatenate(texts)
        _PROTOS[f"{style}:owner"] = np.repeat(np.arange(len(texts)), [len(t) for t in texts])
    match, owner = x @ _PROTOS[f"{style}:words"].T, _PROTOS[f"{style}:owner"]
    best = np.stack([match[:, owner == j].max(axis=1) for j in range(owner.max() + 1)], axis=1)
    return best >= (x @ _PROTOS["everyday"].T).max(axis=1)[:, None] + EVERYDAY_MARGIN


def _protos(style: str = "Tamil Hindu") -> tuple[list[str], np.ndarray, np.ndarray] | None:
    rituals = WEDDING_STYLES.get(style, RITUALS)
    try:
        if style not in _PROTOS:
            from .embeddings import siglip_text_embed

            rows = []
            for k in rituals:
                t = siglip_text_embed(rituals[k][1]).mean(axis=0)
                rows.append(t / (np.linalg.norm(t) + 1e-8))
            _PROTOS[style] = np.stack(rows)
        if "baseline" not in _PROTOS:
            from .embeddings import siglip_text_embed

            b = siglip_text_embed(BASELINE).mean(axis=0)
            _PROTOS["baseline"] = b / (np.linalg.norm(b) + 1e-8)
        return list(rituals), _PROTOS[style], _PROTOS["baseline"]
    except Exception:
        return None   # text model missing: rituals are skipped, peaks and couple still work


def _time(m: dict) -> float | None:
    t = m.get("capture_time")
    try:
        return _dt.datetime.fromisoformat(t).timestamp() if t else None
    except ValueError:
        return None


def find_rituals(measurements: dict[str, dict], style: str = "Tamil Hindu") -> dict[str, Star]:
    rituals = WEDDING_STYLES.get(style, RITUALS)
    p = _protos(style)
    paths = [k for k, m in measurements.items() if m.get("siglip")]
    if p is None or len(paths) < 30:
        return {}
    keys, protos, base = p
    x = np.stack([unpack(measurements[k]["siglip"]) for k in paths])
    s = x @ protos.T - (x @ base)[:, None]          # how much more "ritual" than "any wedding photo"
    z = (s - s.mean(axis=0)) / (s.std(axis=0) + 1e-6)
    top = np.quantile(s, 1 - RITUAL_TOP, axis=0)
    real = _beats_everyday(x, style)
    out: dict[str, Star] = {}
    for i, path in enumerate(paths):
        j = int(np.argmax(z[i]))
        if z[i, j] >= RITUAL_Z and s[i, j] >= top[j] and s[i, j] > 0 and real[i, j]:
            out[path] = Star(rituals[keys[j]][0], f"ritual:{keys[j]}")
    return out


def find_peaks(measurements: dict[str, dict], times: dict[str, float] | None = None) -> dict[str, Star]:
    """Bursts of shooting far faster than usual. Returns every frame in a peak;
    the caller keeps the best few."""
    times = times or {k: t for k, m in measurements.items() if (t := _time(m)) is not None}
    if len(times) < 30:
        return {}
    paths = sorted(times, key=times.get)
    t = np.array([times[p] for p in paths])
    lo = np.searchsorted(t, t - PEAK_WINDOW_S, side="left")
    hi = np.searchsorted(t, t + PEAK_WINDOW_S, side="right")
    density = hi - lo
    usual = max(float(np.median(density)), 1.0)
    hot = (density >= PEAK_MIN_FRAMES) & (density >= PEAK_FACTOR * usual)
    out: dict[str, Star] = {}
    peak_id, prev = -1, None
    for i, p in enumerate(paths):
        if not hot[i]:
            continue
        if prev is None or t[i] - prev > 2 * PEAK_WINDOW_S:
            peak_id += 1
        prev = t[i]
        out[p] = Star(f"Peak moment: {int(density[i])} frames in {int(2 * PEAK_WINDOW_S)} s", f"peak:{peak_id}")
    return out


def pick_couple(people) -> tuple | None:
    """Of the most photographed people, the two seen together most often."""
    top = people[:6]
    best_pair, best_n = None, 0
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            n = len(set(top[a].photos) & set(top[b].photos))
            if n > best_n:
                best_pair, best_n = (top[a], top[b]), n
    return best_pair if best_pair and best_n >= 5 else None


def find_couple(measurements: dict[str, dict], scores: dict[str, float]) -> tuple[dict[str, Star], tuple | None]:
    """The two most photographed people who are often together: very likely
    the bride and groom. Marks their best portraits and best photos together."""
    from .arrange import find_people

    pair = pick_couple(find_people(measurements, list(measurements)))
    if not pair:
        return {}, None
    a, b = pair
    out: dict[str, Star] = {}
    together = sorted(set(a.photos) & set(b.photos), key=lambda p: -scores.get(p, 0))
    for p in together[:KEEP_PER_MOMENT * 4]:
        out[p] = Star("The couple together", "couple:together")
    for who, person in (("first", a), ("second", b)):
        solo = [p for p in person.photos if p not in together
                and len([f for f in measurements[p].get("faces") or [] if f["relative_size"] >= 0.3]) == 1]
        for p in sorted(solo, key=lambda q: -scores.get(q, 0))[:KEEP_PER_MOMENT]:
            out.setdefault(p, Star("Portrait of the bride or groom", f"couple:{who}"))
    return out, (a.photos, b.photos)


def find_important(measurements: dict[str, dict], scores: dict[str, float], kind: str = "wedding",
                   style: str = "Tamil Hindu",
                   times: dict[str, float] | None = None) -> dict[str, Star]:
    stars: dict[str, Star] = {}
    if kind in ("wedding", "event"):
        stars.update(find_rituals(measurements, style) if kind == "wedding" else {})
        try:
            couple, _ = find_couple(measurements, scores) if kind == "wedding" else ({}, None)
        except Exception:
            couple = {}
        for p, s in couple.items():
            stars.setdefault(p, s)
    peaks = find_peaks(measurements, times)
    # in a peak, only the best few frames are the moment; the rest are ordinary burst frames
    by_peak: dict[str, list[str]] = {}
    for p, s in peaks.items():
        by_peak.setdefault(s.moment, []).append(p)
    for moment, ps in by_peak.items():
        for p in sorted(ps, key=lambda q: -scores.get(q, 0))[:KEEP_PER_MOMENT]:
            stars.setdefault(p, peaks[p])
    return stars
