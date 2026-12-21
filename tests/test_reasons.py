"""Teach me: asking why, and learning the photographer's own reasons."""

import numpy as np
import pytest

from pickperfect import embeddings, reasons, style
from pickperfect.decide import KEEP, REJECT, REVIEW, decide_all
from pickperfect.embeddings import pack
from pickperfect.models import model_path
from pickperfect.presets import get_preset

D = 768


@pytest.fixture(autouse=True)
def _fake_text(monkeypatch):
    """Text embeddings are random here, so these tests need no model files."""
    rng = np.random.default_rng(99)

    def fake(texts):
        v = rng.normal(size=(len(texts), D)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    monkeypatch.setattr(embeddings, "siglip_text_embed", fake)


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def _m(vec, sharp=0.6, dino=None, **kw):
    m = {"siglip": pack(_unit(vec)), "embedding": pack(_unit(dino if dino is not None else vec)),
         "sharpness": sharp, "sharpness_global": 0.3, "blur_anisotropy": 0.1, "highlights_clipped": 0.0,
         "shadows_clipped": 0.0, "mean_luma": 120, "faces": [], "phash": None, "capture_time": None}
    m.update(kw)
    return m


def _sets(rng, n_keep=200, n_pos=40, strength=1.6):
    direction = _unit(rng.normal(size=D))
    keeps = {f"k{i}": _m(rng.normal(size=D)) for i in range(n_keep)}
    rejects = {f"r{i}": _m(_unit(rng.normal(size=D)) + strength * direction) for i in range(n_pos)}
    return direction, keeps, rejects


def test_questions_skip_what_the_app_can_explain():
    rng = np.random.default_rng(0)
    keep_vec = rng.normal(size=D)
    keeps = {"k": _m(keep_vec)}
    rejects = {
        "blurry": _m(rng.normal(size=D), sharp=0.05),
        "closed": _m(rng.normal(size=D), faces=[{"box": [0.4, 0.3, 0.2, 0.3], "relative_size": 1.0,
                                                  "eyes_closed": True, "face_sharpness": 0.6}]),
        "copy_of_keep": _m(rng.normal(size=D), dino=keep_vec),
        "puzzling": _m(rng.normal(size=D)),
    }
    assert reasons.pick_questions(rejects, keeps) == ["puzzling"]


def test_many_examples_train_a_classifier():
    rng = np.random.default_rng(1)
    direction, keeps, rejects = _sets(rng)
    rm = reasons.train_reasons({"expression": list(rejects)}, rejects, keeps)
    [c] = rm.checks
    assert c.w is not None and c.examples == 40
    new_bad = [_m(_unit(rng.normal(size=D)) + 1.6 * direction) for _ in range(50)]
    new_good = [_m(rng.normal(size=D)) for _ in range(200)]
    caught = sum(bool(rm.explain(m)) for m in new_bad) / len(new_bad)
    false = sum(bool(rm.explain(m)) for m in new_good) / len(new_good)
    assert caught > 0.8 and false < 0.05


def test_few_examples_catch_near_copies_only():
    rng = np.random.default_rng(2)
    keeps = {f"k{i}": _m(rng.normal(size=D)) for i in range(100)}
    pos = [rng.normal(size=D) for _ in range(3)]
    rejects = {f"r{i}": _m(v) for i, v in enumerate(pos)}
    rm = reasons.train_reasons({reasons.custom_key("bride not in the photo"): list(rejects)}, rejects, keeps)
    [c] = rm.checks
    assert c.w is None and c.ex is not None
    similar = _m(_unit(pos[0]) + 0.3 * _unit(rng.normal(size=D)))
    assert rm.explain(similar) and rm.explain(similar)[0][2] == "examples"
    assert sum(bool(rm.explain(_m(rng.normal(size=D)))) for _ in range(200)) <= 4


def test_save_load_and_use_in_cull():
    rng = np.random.default_rng(3)
    direction, keeps, rejects = _sets(rng)
    rm = reasons.train_reasons({"looking_away": list(rejects)}, rejects, keeps)
    rm.save()
    again = reasons.ReasonModel.load()
    assert again and again.summary() == {"looking_away": 40}
    shoot = {f"/s/{i}.jpg": _m(rng.normal(size=D), capture_time=f"2026-01-01T10:{i:02d}:00") for i in range(20)}
    bad = _m(_unit(rng.normal(size=D)) + 3.0 * direction, capture_time="2026-01-01T11:00:00")
    shoot["/s/bad.jpg"] = bad
    v = decide_all(shoot, get_preset("wedding", "normal"), reason_model=again)
    assert v["/s/bad.jpg"].verdict in (REVIEW, REJECT)
    assert any("looking away" in r for r in v["/s/bad.jpg"].reasons)
    assert sum(x.verdict == KEEP for p, x in v.items() if p != "/s/bad.jpg") >= 18


def test_full_teach_flow_with_answers(tmp_path):
    rng = np.random.default_rng(4)
    direction, keeps, rejects = _sets(rng, n_keep=60, n_pos=40)
    rejects["blurry"] = _m(rng.normal(size=D), sharp=0.05)
    store = style.TeachStore()
    files = {}
    for label, group in ((1, keeps), (0, rejects)):
        for name, m in group.items():
            f = tmp_path / f"{name}.jpg"
            f.write_bytes(b"x")
            files[name] = str(f)
            store.put(f, label, m)
    store.close()
    style.train_from_store()
    qs = style.questions(limit=100)
    assert files["blurry"] not in qs and len(qs) == 40
    for p in qs[:-1]:
        style.save_answer(p, "pose")
    style.save_answer(qs[-1], "skip")
    assert len(style.questions(limit=100)) == 0
    model, rm = style.train_all()
    assert model.info["reasons"] == {"pose": 39}
    assert reasons.ReasonModel.load().summary() == {"pose": 39}


@pytest.mark.skipif(not model_path("siglip2_text_int8.onnx").exists(), reason="run python tools/fetch_models.py first")
def test_real_text_embeddings(monkeypatch):
    monkeypatch.undo()
    e = embeddings.siglip_text_embed(["a person with closed eyes", "a blurry photo"])
    assert e.shape == (2, D)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-3)
