"""Smaller helpers from the photographer's wish list, all offline:

* photo tags from the picture itself (SigLIP 2, compared within the shoot):
  detail shots (jewellery, saree, mehendi, decor), candid or posed, kids, elders;
* kids and elders blink more: a blink on them goes to Review, not Reject;
* detail shots are judged on focus and light only (no faces needed);
* group photo helper: when the best frame has a blink, say which frame has that
  person's eyes open (for a face swap in Photoshop);
* family coverage and the reception stage line: who is missing from the keeps;
* photobomb hint: an extra face looking into the camera behind the main people.
"""

from __future__ import annotations

from statistics import median

import numpy as np

TAG_PROMPTS = {
    "detail": ["a close-up detail photo of gold jewellery", "a close-up of a silk saree border and fabric",
               "close-up of henna mehendi on hands", "a detail photo of wedding decoration and flowers",
               "a close-up of wedding rings on a tray"],
    "candid": ["a candid unposed moment, people not looking at the camera", "people laughing naturally"],
    "posed": ["people posing and looking at the camera for a formal photo", "a posed group photo"],
    "child": ["a small child", "a little girl or boy at a wedding"],
    "elder": ["an elderly grandmother or grandfather", "an old man or old woman"],
}
TAG_Z = 2.0
TAG_NAMES = {"detail": "Detail shot", "candid": "Candid", "posed": "Posed", "child": "Kids", "elder": "Elders"}

_TEXT: dict[str, np.ndarray] = {}


def _text() -> dict[str, np.ndarray] | None:
    try:
        if not _TEXT:
            from .embeddings import siglip_text_embed

            for k, prompts in TAG_PROMPTS.items():
                t = siglip_text_embed(prompts).mean(axis=0)
                _TEXT[k] = t / (np.linalg.norm(t) + 1e-8)
        return _TEXT
    except Exception:
        return None


def photo_tags(measurements: dict[str, dict]) -> dict[str, list[str]]:
    """path -> tags. A tag counts when the photo stands out for it within this shoot."""
    from .embeddings import unpack

    paths = [p for p, m in measurements.items() if m.get("siglip")]
    t = _text()
    if not paths or t is None or len(paths) < 30:
        return {}
    x = np.stack([unpack(measurements[p]["siglip"]) for p in paths])
    out: dict[str, list[str]] = {p: [] for p in paths}
    sims = {k: x @ v for k, v in t.items()}
    for k, s in sims.items():
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) * 1.4826 or 1e-6
        z = (s - med) / mad
        for i, p in enumerate(paths):
            if z[i] >= TAG_Z:
                out[p].append(k)
    # candid vs posed: whichever is stronger, only one
    for i, p in enumerate(paths):
        if "candid" in out[p] and "posed" in out[p]:
            out[p].remove("posed" if sims["candid"][i] >= sims["posed"][i] else "candid")
        if "detail" in out[p] and (measurements[p].get("faces") or []):
            big = max(f.get("relative_size", 0) for f in measurements[p]["faces"])
            if big >= 0.5:
                out[p].remove("detail")      # a portrait wearing jewellery, not a detail shot
    return {p: v for p, v in out.items() if v}


def apply_tags(out: dict, measurements: dict[str, dict], tags: dict[str, list[str]]) -> None:
    from .decide import KEEP, REJECT, REVIEW

    for p, tg in tags.items():
        v = out.get(p)
        if v is None:
            continue
        v.tags = [TAG_NAMES[t] for t in tg]
        if "detail" in tg:
            # judged on focus and light only: undo verdicts that were about people or the moment
            people = ("No moment", "Weak moment", "Weak frame", "Strangers", "Not about", "Blocked view")
            if v.verdict in (REVIEW, REJECT) and v.reasons and all(r.startswith(people) or r.startswith("Needs AI")
                                                                     for r in v.reasons):
                v.verdict, v.reasons, v.doubts, v.stage = KEEP, [], [], None
            v.notes.append("Detail shot (jewellery, saree, mehendi or decor): judged on focus and light only")
        if ("child" in tg or "elder" in tg) and v.verdict == REJECT and v.reasons and \
                v.reasons[0].startswith(("Blink", "Half-blink")):
            v.verdict = REVIEW
            v.strong_reject = False
            v.reasons.append("Kids and elders blink more often: kept for your eye instead of rejected")


# ----------------------------------------------------------------- group photo helper


def _centre(f: dict) -> tuple[float, float]:
    x, y, w, h = f["box"]
    return x + w / 2, y + h / 2


def face_swap_hints(best: str, members: list[str], measurements: dict[str, dict]) -> list[str]:
    """For each closed-eye face in the best frame, a frame where that person has eyes open."""
    from pathlib import Path

    mb = measurements.get(best, {})
    out = []
    for f in mb.get("faces") or []:
        if not (f.get("eyes_closed") or f.get("one_eye_closed")):
            continue
        cx, cy = _centre(f)
        for o in members:
            if o == best:
                continue
            for g in measurements.get(o, {}).get("faces") or []:
                gx, gy = _centre(g)
                if abs(gx - cx) < 0.05 and abs(gy - cy) < 0.05 and g.get("blink_left") is not None \
                        and not (g.get("eyes_closed") or g.get("one_eye_closed")):
                    where = "left" if cx < 0.33 else "right" if cx > 0.66 else "centre"
                    out.append(f"Group photo: the person on the {where} blinked here; {Path(o).name} has their "
                               "eyes open (swap the face in Photoshop)")
                    break
            else:
                continue
            break
    return out


# ----------------------------------------------------------------- coverage


def coverage_warnings(measurements: dict[str, dict], verdicts: dict, final: dict[str, str] | None = None) -> list[str]:
    """Key people (family) with few or no kept photos, and stage-line groups with no keeper."""
    from .decide import KEEP, REVIEW

    final = final or {}
    eff = {p: final.get(p, v.verdict) for p, v in verdicts.items()}
    out = []
    try:
        from .arrange import find_people

        people = find_people(measurements, list(verdicts), verdicts)
    except Exception:
        people = []
    for pr in people:
        if not pr.key and len(pr.photos) < max(10, 0.02 * len(verdicts)):
            continue
        kept = sum(1 for p in pr.photos if eff.get(p) in (KEEP, REVIEW))
        if kept == 0:
            out.append(f"{pr.name}: in {len(pr.photos):,} photos but none kept")
        elif kept <= 2 and len(pr.photos) >= 8:
            out.append(f"{pr.name}: in {len(pr.photos):,} photos, only {kept} kept")
    groups: dict[str, list[str]] = {}
    for p, v in verdicts.items():
        if v.star and "Stage" in v.star:
            groups.setdefault(str(v.group if v.group is not None else p), []).append(p)
    missing = sum(1 for ps in groups.values() if not any(eff.get(p) in (KEEP, REVIEW) for p in ps))
    if missing:
        out.append(f"Reception stage line: {missing} family group{'s' if missing > 1 else ''} on stage with no kept photo")
    return out


def photobomb_hint(m: dict) -> str | None:
    """An extra, smaller face looking straight at the camera behind the main people."""
    from .decide import _main_faces

    main = _main_faces(m)
    faces = m.get("faces") or []
    if len(main) < 1 or len(faces) < 2:
        return None
    if len(main) > 2:
        return None          # a group photo: everyone is meant to look into the camera
    main_ids = {i for i, _ in main}
    xs = [_centre(f)[0] for _, f in main]
    lo, hi = min(xs) - 0.1, max(xs) + 0.1
    big = max(f.get("relative_size", 0) for f in faces)
    for i, f in enumerate(faces):
        if i in main_ids or lo <= _centre(f)[0] <= hi:
            continue
        if 0.25 <= f.get("relative_size", 0) / max(big, 1e-6) <= 0.6 and f.get("detect_score", 0) >= 0.9 \
                and f.get("blink_left") is not None and (f.get("smile") or 0) > 0.5:
            return "Check the background: someone behind the main people is looking into the camera (photobomb?)"
    return None
