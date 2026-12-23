from pathlib import Path

import cv2
import pytest

from pickperfect.decide import KEEP, REJECT, REVIEW, decide_all
from pickperfect.models import verify_all
from pickperfect.presets import get_preset

DATA = Path(__file__).parent / "data"
models_ok = all(v == "ok" for v in verify_all().values())
needs_models = pytest.mark.skipif(not models_ok, reason="run python tools/fetch_models.py first")


def _m(faces, sharp=0.8):
    return {"sharpness": sharp, "sharpness_global": 0.4, "blur_anisotropy": 0.05,
            "highlights_clipped": 0.0, "shadows_clipped": 0.0, "mean_luma": 120, "faces": faces}


def _face(closed=False, one=False, sharp=0.6, w=0.2, rel=1.0, eye=None):
    return {"box": [0.4, 0.3, w, w * 1.3], "relative_size": rel, "face_sharpness": sharp,
            "eye_sharpness": eye, "eyes_closed": closed, "one_eye_closed": one}


def test_closed_eyes_rejected_for_weddings_review_for_sports():
    ms = {f"p{i}": _m([_face()]) for i in range(5)}
    ms["blink"] = _m([_face(closed=True)])
    assert decide_all(ms, get_preset("wedding"))["blink"].verdict == REJECT
    assert decide_all(ms, get_preset("sports"))["blink"].verdict == REVIEW
    assert "eyes closed" in decide_all(ms, get_preset("wedding"))["blink"].reasons[0]


def test_small_background_face_with_closed_eyes_is_only_a_note():
    ms = {f"p{i}": _m([_face(), _face(w=0.02, rel=0.05)]) for i in range(5)}
    ms["bg"] = _m([_face(), _face(closed=True, w=0.02, rel=0.05)])
    v = decide_all(ms, get_preset("wedding"))["bg"]
    assert v.verdict == KEEP
    assert any("small in the frame" in n for n in v.notes)


def test_soft_face_on_sharp_background_is_rejected():
    ms = {f"p{i}": _m([_face(sharp=0.6)]) for i in range(5)}
    ms["missed"] = _m([_face(sharp=0.12)], sharp=0.9)
    assert decide_all(ms, get_preset("wedding"))["missed"].verdict == REJECT
    assert decide_all(ms, get_preset("wedding"))["p0"].verdict == KEEP


def test_landscape_ignores_faces():
    ms = {f"p{i}": _m([_face()]) for i in range(5)}
    ms["blink"] = _m([_face(closed=True)])
    assert decide_all(ms, get_preset("landscape"))["blink"].verdict == KEEP


@needs_models
def test_portrait_face_found_with_open_eyes():
    from pickperfect.faces import analyze_faces
    from pickperfect.imageio import load_for_analysis

    im = load_for_analysis(DATA / "portrait.jpg")
    r = analyze_faces(im.bgr, im.detail)
    assert len(r.faces) == 1
    f = r.faces[0]
    assert f.landmarks_found and not f.eyes_closed
    assert f.eye_sharpness is not None and f.eye_sharpness > 0.3

    soft = analyze_faces(cv2.GaussianBlur(im.bgr, (0, 0), 3), cv2.GaussianBlur(im.detail, (0, 0), 3)).faces[0]
    assert soft.face_sharpness < f.face_sharpness * 0.5


@needs_models
def test_retinaface_finds_small_faces_in_a_group():
    import numpy as np

    from pickperfect.faces import detect_faces_retina

    face = cv2.resize(cv2.imread(str(DATA / "portrait.jpg")), (90, 90))
    canvas = np.full((1365, 2048, 3), 90, np.uint8)
    for i in range(12):
        y, x = 100 + (i // 6) * 500, 100 + (i % 6) * 320
        canvas[y:y + 90, x:x + 90] = face
    assert len(detect_faces_retina(canvas)) == 12


def test_cull_to_target_keeps_best_and_respects_manual():
    from pickperfect.decide import Verdict, cull_to_target

    vs = {f"p{i}": Verdict(KEEP, score=3.0 + i / 10) for i in range(10)}
    vs["bad"] = Verdict(REJECT, score=9.0)
    ch = cull_to_target(vs, 4, manual={"p0": KEEP})
    final = {p: ch.get(p, v.verdict) for p, v in vs.items()}
    assert sum(1 for p, v in final.items() if v == KEEP and p != "p0") == 3
    assert final["p9"] == KEEP and final["p8"] == KEEP and final["p7"] == KEEP
    assert final["p1"] == REVIEW and final["bad"] == REJECT and "p0" not in ch


def test_soft_subject_without_face_is_rejected():
    def m(sharp_subject):
        return {**_m([]), "subject": {"label": "bird", "score": 0.9, "box": [0.3, 0.3, 0.3, 0.3], "sharpness": sharp_subject}}

    ms = {f"p{i}": m(0.5) for i in range(5)}
    ms["soft"] = m(0.12)
    v = decide_all(ms, get_preset("wildlife"))
    assert v["soft"].verdict == REJECT and "bird" in v["soft"].reasons[0]
    assert v["p0"].verdict == KEEP


def test_people_count_and_smiles():
    from pickperfect.app.main import checked_text, people_text

    m = {"faces": [_face() | {"smile": s} for s in (0.8, 0.6, 0.05)] + [_face(w=0.01, rel=0.05)]}
    assert people_text(m) == "4 people  ·  2 of 3 smiling"
    assert people_text({"faces": []}) == ""
    assert "eyes open" not in checked_text({"faces": [], "subject": None})


def test_bright_backdrop_is_fine_when_faces_are_well_exposed():
    def m(face_luma, face_blown, white):
        return {"sharpness": 0.8, "sharpness_global": 0.4, "blur_anisotropy": 0.1, "highlights_clipped": white,
                "shadows_clipped": 0.0, "mean_luma": 150,
                "faces": [_face() | {"luma": face_luma, "blown": face_blown}]}

    ms = {"/a.jpg": m(140, 0.0, 0.25), "/b.jpg": m(240, 0.4, 0.25), "/c.jpg": m(20, 0.0, 0.0)}
    for i, k in enumerate(ms):
        ms[k]["capture_time"] = f"2026-01-01T10:0{i}:00"
    v = decide_all(ms, get_preset("wedding"))
    assert v["/a.jpg"].verdict == KEEP
    assert v["/b.jpg"].verdict == REJECT and "Overexposed skin" in v["/b.jpg"].reasons[0]
    # 2.6 stops too dark: brightening that far leaves grain, so it is rejected (with the reason)
    assert v["/c.jpg"].verdict == REJECT and "Underexposed" in v["/c.jpg"].reasons[0]
