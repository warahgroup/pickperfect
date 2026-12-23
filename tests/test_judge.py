"""Who can be seen in the frame, and which photos earn a star."""
from __future__ import annotations

import numpy as np

from pickperfect import important, judge
from pickperfect.decide import KEEP, REJECT, REVIEW, Ctx, Verdict, _moment_stage
from pickperfect.presets import get_preset

FACE = {"box": [0.45, 0.15, 0.10, 0.15], "blink_left": 0.1, "smile": 0.0}


def test_a_back_is_told_from_a_face():
    person = [0.3, 0.1, 0.4, 0.8]
    facing = judge._who_is_seen({"people": [person], "faces": [FACE]})
    back = judge._who_is_seen({"people": [person], "faces": []})
    assert facing[1:5] == [1, 1, 1, 1] and back[1:5] == [0, 0, 0, 0]
    turned = judge._who_is_seen({"people": [person], "faces": [{**FACE, "blink_left": None}]})
    assert turned[1] == 1 and turned[2] == 0                      # a face, but not towards the camera
    assert judge._who_is_seen({"people": [], "faces": [FACE]}) is None


def _stage(nobody, ctx, monkeypatch):
    class Fake:
        def score(self, ms):
            return {p: judge.MomentScore(0.0, 0.0, None, nobody) for p in ms}

    monkeypatch.setattr(judge, "get_judge", lambda *a: Fake())
    out = {"a": Verdict(KEEP)}
    _moment_stage(out, {"a": {"faces": []}}, get_preset("wedding"), ctx)
    return out["a"].verdict


def test_nobody_to_look_at(monkeypatch):
    assert _stage(-1.0, Ctx(), monkeypatch) == KEEP
    assert _stage(0.5, Ctx(), monkeypatch) == REVIEW
    assert _stage(3.0, Ctx(), monkeypatch) == REJECT
    assert _stage(3.0, Ctx(things={"a"}), monkeypatch) == KEEP    # decor and rings need nobody in the frame
    assert _stage(3.0, Ctx(key={"a"}), monkeypatch) == KEEP       # one of the main people is in it


def test_a_star_needs_a_clear_match(monkeypatch):
    dim = 60
    axis = {t: i for i, t in enumerate(
        [t for _, texts in important.RITUALS.values() for t in texts] + important.BASELINE + important.EVERYDAY)}
    monkeypatch.setattr("pickperfect.embeddings.siglip_text_embed",
                        lambda texts: np.eye(dim, dtype=np.float32)[[axis[t] for t in texts]])
    monkeypatch.setattr(important, "_PROTOS", {})
    rng = np.random.default_rng(0)
    seen = {f"p{i}": 0.01 * rng.random(dim).astype(np.float32) for i in range(60)}
    monkeypatch.setattr(important, "unpack", seen.get)
    ring, portrait = axis["putting a ring on a finger"], axis["a portrait of a bride"]
    real, portrait_like = np.zeros(dim, np.float32), np.zeros(dim, np.float32)
    real[ring], portrait_like[ring], portrait_like[portrait] = 0.5, 0.5, 0.6
    seen["ring"], seen["bride"] = real, portrait_like
    stars = important.find_rituals({p: {"siglip": p} for p in seen})
    assert "ring" in stars and "bride" not in stars
