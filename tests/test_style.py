import numpy as np
import pytest

from pickperfect import style
from pickperfect.embeddings import pack


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("PICKPERFECT_DATA", str(tmp_path))


def _m(vec, sharp=0.6):
    return {"siglip": pack(vec / np.linalg.norm(vec)), "sharpness": sharp, "sharpness_global": 0.3,
            "blur_anisotropy": 0.1, "highlights_clipped": 0.0, "shadows_clipped": 0.0, "mean_luma": 120, "faces": []}


def test_learns_a_taste_and_reports_holdout():
    rng = np.random.default_rng(0)
    taste = rng.normal(size=768)
    xs, ys = [], []
    for i in range(3000):
        v = rng.normal(size=768)
        label = int(v @ taste > 0)
        xs.append(style.features(_m(v)))
        ys.append(label)
    model = style.train(np.stack(xs), np.asarray(ys, float))
    assert model.info["holdout_balanced_accuracy"] > 0.8
    model.save()
    again = style.StyleModel.load()
    v = rng.normal(size=768)
    assert abs(float(again.p_keep(style.features(_m(v))[None])[0]) - float(model.p_keep(style.features(_m(v))[None])[0])) < 1e-6


def test_refuses_too_few_examples():
    rng = np.random.default_rng(1)
    xs = np.stack([style.features(_m(rng.normal(size=768))) for _ in range(20)])
    with pytest.raises(ValueError):
        style.train(xs, np.array([1, 0] * 10, float))
