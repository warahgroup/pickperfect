"""Bursts and duplicates: group frames of the same moment, pick the best one.

Photos are walked in capture order. A photo joins the current group when it
was taken soon after the previous one and DINOv2 says it shows the same
scene; otherwise it starts a new group. Inside each group the frames are
ranked, the best keeps its verdict, and clearly weaker ones are marked as
duplicates with the reason "weaker duplicate of IMG_0042".
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import hamming, unpack

SAME_MOMENT_SIM = 0.86     # DINOv2 cosine similarity for "same scene"
NO_TIME_SIM = 0.90         # stricter when the camera wrote no time
MAX_GAP_S = 10.0           # longer pauses start a new moment
EXACT_PHASH = 4            # bits; practically identical frames
CLOSE_CALL = 0.04          # within 4% of the best score -> let the person choose


@dataclass
class Group:
    members: list[str]
    best: str
    scores: dict[str, float]


def _time(m: dict) -> _dt.datetime | None:
    t = m.get("capture_time")
    return _dt.datetime.fromisoformat(t) if t else None


def _order(measurements: dict[str, dict]) -> list[str]:
    def key(p: str):
        t = _time(measurements[p])
        return (0, t, p) if t else (1, _dt.datetime.min, p)

    return sorted(measurements, key=key)


def find_groups(measurements: dict[str, dict]) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    prev = None
    for p in _order(measurements):
        m = measurements[p]
        if prev is None or not m.get("embedding") or not measurements[prev].get("embedding"):
            joined = False
        else:
            pm = measurements[prev]
            sim = float(unpack(m["embedding"]) @ unpack(pm["embedding"]))
            exact = m.get("phash") and pm.get("phash") and hamming(m["phash"], pm["phash"]) <= EXACT_PHASH
            t, pt = _time(m), _time(pm)
            if t and pt:
                gap = abs((t - pt).total_seconds())
                joined = exact or (gap <= MAX_GAP_S and sim >= SAME_MOMENT_SIM)
            else:
                joined = exact or sim >= NO_TIME_SIM
        if joined:
            current.append(p)
        else:
            if current:
                groups.append(current)
            current = [p]
        prev = p
    if current:
        groups.append(current)
    return groups


def frame_score(m: dict, tier: int, group_sharp_max: float, group_face_max: float,
                group_detail_max: float = 0.0) -> float:
    """Higher is better. tier: 0 keep, 1 review, 2 reject (dominates the score)."""
    s = 3.0 - tier
    s += 0.3 * (m["sharpness"] / group_sharp_max if group_sharp_max else 0)
    # near-identical frames: plain detail energy shows a slightly softer or re-saved copy best
    s += 0.6 * (m.get("detail", 0.0) / group_detail_max if group_detail_max else 0)
    faces = m.get("faces") or []
    if faces:
        main = [f for f in faces if f["relative_size"] >= 0.3]
        if main:
            focus = np.mean([(f.get("eye_sharpness") or f["face_sharpness"]) for f in main])
            s += 0.8 * (focus / group_face_max if group_face_max else 0)
            open_share = np.mean([0.0 if f.get("eyes_closed") else (0.5 if f.get("one_eye_closed") else 1.0) for f in main])
            s += 1.0 * open_share
        # everyone counts for blinks, not only the main faces: the frame where all eyes are open wins
        read = [f for f in faces if f.get("blink_left") is not None or f.get("eyes_closed")]
        if read:
            s += 0.6 * np.mean([0.0 if f.get("eyes_closed") else (0.5 if f.get("one_eye_closed") else 1.0) for f in read])
            # share of people smiling: in a burst, the frame where most people smile wins
            s += 0.5 * np.mean([1.0 if (f.get("smile") or 0.0) >= 0.35 else 0.0 for f in main])
    s -= 0.5 * min(m.get("highlights_clipped", 0) * 5, 1)
    return float(s)


def rank_group(members: list[str], measurements: dict[str, dict], tiers: dict[str, int],
               taste: dict[str, float | None] | None = None) -> Group:
    sharp_max = max(measurements[p]["sharpness"] for p in members) or 1e-6
    face_vals = [(f.get("eye_sharpness") or f["face_sharpness"]) for p in members
                 for f in (measurements[p].get("faces") or []) if f["relative_size"] >= 0.3]
    face_max = max(face_vals) if face_vals else 0.0
    detail_max = max(measurements[p].get("detail", 0.0) for p in members)
    scores = {p: frame_score(measurements[p], tiers[p], sharp_max, face_max, detail_max) for p in members}
    if taste:
        for p in members:
            if taste.get(p) is not None:
                scores[p] += 1.0 * taste[p]   # your own taste breaks near-ties
    best = max(members, key=lambda p: scores[p])
    return Group(members, best, scores)


def name(p: str) -> str:
    return Path(p).name
