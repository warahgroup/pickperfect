"""The overall check: everything weighed together, and what it may and may not overrule."""
from __future__ import annotations

import numpy as np
import pytest

from pickperfect import clarity, judge, overall
from pickperfect.decide import KEEP, REJECT, REVIEW, Ctx, Verdict, _moment_stage, _overall_verdict, decide_all
from pickperfect.embeddings import pack
from pickperfect.presets import get_preset
from test_clarity import _face, _photo

WEDDING = get_preset("wedding")


def _after(score, *faults, preset=WEDDING, known=False, photo=None):
    """The verdict after the overall check, for a photo with these (kind, verdict) faults."""
    v = Verdict(KEEP)
    for kind, verdict in faults:
        v.worsen(verdict, f"fault: {kind}", kind=kind)
    _overall_verdict(v, photo or _photo([_face()]), preset, score, known=known)
    return v


def test_a_clearly_good_photo_outweighs_one_fault():
    for kind in ("light", "focus", "eyes", "moment", "noise"):
        v = _after(-3.0, (kind, REJECT))
        assert v.verdict == KEEP and not v.reasons and not v.strong_reject
        assert any(kind in n for n in v.notes)              # still told, as a note
    assert _after(-0.7, ("focus", REVIEW)).verdict == KEEP
    assert _after(-0.7, ("focus", REJECT)).verdict == REVIEW          # the checks disagree: ask
    assert _after(0.3, ("focus", REJECT)).verdict == REJECT


@pytest.mark.parametrize("kind,verdict", [("blink", REJECT), ("tilt", REVIEW), ("unlit", REJECT), ("", REVIEW)])
def test_what_the_overall_check_never_overrules(kind, verdict):
    """Closed eyes, "straighten instead of reject", a black frame, the photographer's own style."""
    assert _after(-4.0, (kind, verdict)).verdict == verdict


def test_tilt_and_brightness_fix_are_not_a_reason_to_reject():
    assert _after(1.2, ("tilt", REVIEW)).verdict == REVIEW
    assert _after(0.8, ("dim", REVIEW)).verdict == REVIEW
    v = Verdict(KEEP)
    v.worsen(REVIEW, "Faces a little dark", kind="dim")
    v.fix["exposure"] = 1.4
    _overall_verdict(v, _photo([_face()]), WEDDING, -3.0)
    assert v.verdict == KEEP and v.fix == {"exposure": 1.4}      # kept, the Brightness fix is still offered


def test_a_photo_weak_in_every_way_is_caught():
    assert _after(0.9).verdict == KEEP
    v = _after(1.2)
    assert v.verdict == REVIEW and v.doubts
    v = _after(2.0, photo=_photo([], blur=-1.2, mean_luma=45.0))
    assert v.verdict == REJECT
    assert v.reasons == ["Weak photo overall: focus is soft and the frame is dark and no clear face or subject to look at"]
    assert _after(0.6, ("moment", REVIEW)).verdict == REJECT     # two checks agree
    assert _after(1.8, known=True).verdict == REVIEW             # one of the main people: needs clearer evidence


def test_strictness_and_shoot_type():
    assert _after(1.2, preset=get_preset("wedding", "gentle")).verdict == KEEP
    assert _after(1.2, preset=get_preset("wedding", "strict")).verdict == REJECT
    assert _after(5.0, preset=get_preset("wildlife")).verdict == KEEP          # trained on people only
    assert _after(5.0, preset=get_preset("general"), photo=_photo([])).verdict == KEEP


def test_without_the_models_the_single_checks_decide():
    assert overall.score({"a": _photo([_face()])}) == {}
    assert _after(None, ("focus", REJECT)).verdict == REJECT


def _random_photos(n):
    rng = np.random.default_rng(3)

    def unit(k):
        x = rng.normal(size=k)
        return pack((x / np.linalg.norm(x)).astype(np.float32))
    return {f"{i}.jpg": _photo([_face(luma=float(rng.uniform(20, 220)))] if i % 2 else [], siglip=unit(768),
                               embedding=unit(768), people=[[0.3, 0.1, 0.4, 0.8]] if i % 3 else []) for i in range(n)}


def test_score_is_the_same_alone_and_in_a_big_shoot():
    photos = _random_photos(530)               # more than one block of 512
    together = overall.score(photos)
    assert len(together) == 530
    for p in ("0.jpg", "7.jpg", "529.jpg"):
        assert overall.score({p: photos[p]})[p] == pytest.approx(together[p], abs=0.011)


def test_weights_fit_the_measurements():
    w = clarity._load()
    n = len(overall.NAMES) + 2                 # the measurements and the two answers about the picture
    assert len(overall.numbers(_photo([_face()]))) == len(overall.NAMES)
    assert w["all_head_w"].shape == (2, 768 + 768) and w["all_line_w"].shape == (2 * n,)
    assert w["all_feature"].max() < n
    x = np.zeros((1, n))
    by_hand = 0.0
    for t in range(len(w["all_feature"])):     # walk every tree the slow way
        i = 0
        while w["all_feature"][t, i] >= 0:
            i = w["all_left"][t, i] if x[0, w["all_feature"][t, i]] <= w["all_limit"][t, i] else w["all_right"][t, i]
        by_hand += w["all_value"][t, i]
    assert overall._trees(x, w)[0] == pytest.approx(by_hand, abs=1e-4)


# ----------------------------------------------------------------- the rules fixed together with it


def _guest(nobody, monkeypatch):
    """An unknown guest, not smiling, small in the frame, in a shoot whose main people are known."""
    class Fake:
        def score(self, ms):
            return {p: judge.MomentScore(0.0, -1.0, None, nobody) for p in ms}

    monkeypatch.setattr(judge, "get_judge", lambda *a: Fake())
    out = {"a": Verdict(KEEP)}
    face = _face(box=[0.4, 0.2, 0.08, 0.1], smile=0.0)
    _moment_stage(out, {"a": _photo([face])}, WEDDING, Ctx(key={"someone else"}))
    return out["a"]


def test_a_guest_worth_looking_at_is_not_a_stranger(monkeypatch):
    v = _guest(-3.0, monkeypatch)
    assert v.verdict == KEEP and not v.doubts
    assert _guest(0.0, monkeypatch).verdict == REJECT


def _pair(**other):
    shut = _face(box=[0.40, 0.3, 0.15, 0.2], eyes_closed=True)
    g = _face(**{"box": [0.545, 0.32, 0.15, 0.2], "size_rank": 1, **other})
    return decide_all({"a.jpg": _photo([shut, g])}, WEDDING)["a.jpg"].verdict


def test_a_kiss_with_one_face_hidden():
    hidden = {"blink_left": None, "blink_right": None}
    assert _pair(**hidden) == KEEP
    assert _pair() == REJECT                                                   # next to someone looking up: a blink
    assert _pair(**hidden, box=[0.75, 0.32, 0.15, 0.2]) == REJECT              # not touching


def test_looking_down_together_is_not_a_blink():
    assert _pair(box=[0.75, 0.32, 0.15, 0.2], shut=-0.5, open=-1.0) == KEEP    # the cake, the rings, the fire


def test_eyes_too_small_to_see():
    row = [_face(box=[0.1 + 0.2 * i, 0.2, 0.04, 0.06], size_rank=i, eyes_closed=i == 0) for i in range(4)]
    assert decide_all({"a.jpg": _photo(row)}, WEDDING)["a.jpg"].verdict == KEEP
