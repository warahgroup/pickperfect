"""The rules around the learned blur and over-bright checks (the weights themselves are measured on photos)."""
from __future__ import annotations

import numpy as np

from pickperfect import clarity
from pickperfect.decide import KEEP, REJECT, REVIEW, decide_all
from pickperfect.presets import get_preset


def _face(**kw):
    f = {"box": [0.4, 0.2, 0.2, 0.3], "relative_size": 1.0, "size_rank": 0, "luma": 130.0, "blown": 0.0,
         "blur": -3.0, "face_sharpness": 0.5, "eye_sharpness": 0.5,
         "blink_left": 0.1, "blink_right": 0.1}
    return {**f, **kw}


def _photo(faces=(), **kw):
    m = {"sharpness": 0.5, "sharpness_global": 0.4, "blur_anisotropy": 0.05, "highlights_clipped": 0.0,
         "shadows_clipped": 0.0, "mean_luma": 120.0, "luma_p99": 245.0, "contrast": 0.7, "saturation": 0.4,
         "noise": 2.0, "faces": list(faces), "blur": -3.0}
    return {**m, **kw}


def _verdict(photo):
    return decide_all({"a.jpg": photo}, get_preset("wedding"))["a.jpg"].verdict


def test_blur_score_decides_on_the_face_not_the_background():
    assert _verdict(_photo([_face()])) == KEEP
    assert _verdict(_photo([_face(blur=3.0)])) == REJECT
    assert _verdict(_photo([_face(blur=-0.5)])) == REVIEW


def test_whole_frame_dark_is_rejected():
    assert _verdict(_photo([_face(luma=30.0)], luma_p99=80.0, mean_luma=20.0)) == REJECT


def test_burnt_skin_is_rejected_but_people_against_a_window_are_not():
    burnt = {"score": 4.0, "middle": 0.8, "skin": 0.9, "skin_clipped": 0.6}
    assert _verdict(_photo([_face()], burnt=burnt)) == REJECT
    assert _verdict(_photo([_face()], burnt={**burnt, "score": 0.5})) == REVIEW
    assert _verdict(_photo([_face()], burnt={**burnt, "skin": 0.3, "skin_clipped": 0.0})) == KEEP


def test_burnt_out_measures_brighter_as_worse():
    rng = np.random.default_rng(1)
    normal = rng.integers(40, 180, (600, 800, 3), dtype=np.uint8)
    bright = np.clip(normal.astype(int) * 2 + 60, 0, 255).astype(np.uint8)
    a, b = clarity.burnt_out(normal, []), clarity.burnt_out(bright, [])
    assert a["score"] < 0 < b["score"]
    assert "skin" not in a


def test_lowered_eyes_on_a_portrait_go_to_review():
    assert _verdict(_photo([_face(blink_left=0.5, blink_right=0.5)])) == REVIEW
