"""The rules around the learned blur and over-bright checks (the weights themselves are measured on photos)."""
from __future__ import annotations

import numpy as np

from pickperfect import clarity, eyes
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


def test_shut_eyes_are_told_from_looking_down():
    assert _verdict(_photo([_face(shut=0.3, open=-2.0)])) == REVIEW                       # nearly sure: ask
    assert _verdict(_photo([_face(shut=2.0, open=-3.0, eyes_closed=True)])) == REJECT
    looking_down = _face(shut=-1.0, open=-1.0, blink_left=0.6, blink_right=0.6)
    v = decide_all({"a.jpg": _photo([looking_down])}, get_preset("wedding"))["a.jpg"]
    assert v.verdict == KEEP and any("lowered" in n for n in v.notes)


def test_one_blink_in_a_group_does_not_reject_but_the_main_person_does():
    row = [_face(box=[0.1 + 0.2 * i, 0.2, 0.1, 0.15], size_rank=i) for i in range(4)]
    guest = [*row[:3], {**row[3], "eyes_closed": True}]
    main = [{**row[0], "eyes_closed": True}, *row[1:]]
    assert _verdict(_photo(guest)) == KEEP
    assert _verdict(_photo(main)) == REJECT


def test_a_kiss_is_not_a_blink():
    a = _face(box=[0.40, 0.3, 0.15, 0.2], eyes_closed=True)
    b = _face(box=[0.53, 0.32, 0.15, 0.2], eyes_closed=True, size_rank=1)
    assert _verdict(_photo([a, b])) == KEEP
    assert _verdict(_photo([a, {**b, "box": [0.75, 0.32, 0.15, 0.2]}])) == REJECT


def test_face_at_the_frame_edge_is_only_a_note():
    assert _verdict(_photo([_face(box=[0.0, 0.2, 0.2, 0.3])])) == KEEP


def test_eye_cut_out_is_level_and_centred():
    img = np.zeros((600, 800, 3), np.uint8)
    left, right = np.array([[300.0, 320.0]]), np.array([[400.0, 260.0]])      # a tilted head
    for (x, y), colour in ((left[0], (0, 0, 255)), (right[0], (0, 255, 0))):
        img[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7] = colour
    for scale in (1, 4):      # the same face from a small and a large file
        big = np.kron(img, np.ones((scale, scale, 1), np.uint8))
        crop = eyes.straightened(big, right * scale, left * scale)
        assert crop.shape == (224, 224, 3)
        ys, xs = np.nonzero(crop[..., 2] > 128)
        yg, xg = np.nonzero(crop[..., 1] > 128)
        assert abs(ys.mean() - yg.mean()) < 4 and abs(ys.mean() - 112) < 4
        assert abs((xs.mean() + xg.mean()) / 2 - 112) < 4 and xs.mean() < xg.mean()
    assert eyes.straightened(img, left, left + 5) is None
