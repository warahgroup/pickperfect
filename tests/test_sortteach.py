import numpy as np

from pickperfect import sortteach
from pickperfect.embeddings import pack


def test_learns_live_and_guesses(tmp_path, monkeypatch):
    monkeypatch.setenv("PICKPERFECT_DATA", str(tmp_path))
    rng = np.random.default_rng(0)
    d = 768
    good = rng.normal(size=d)
    m = {}
    for i in range(240):
        keep = i % 2 == 0
        e = rng.normal(size=d) + (2.5 if keep else -2.5) * good / np.linalg.norm(good)
        e /= np.linalg.norm(e)
        m[str(tmp_path / f"{i}.jpg")] = {"siglip": pack(e), "sharpness": 1.0, "sharpness_global": 1.0,
                                         "blur_anisotropy": 0.1, "highlights_clipped": 0, "shadows_clipped": 0,
                                         "faces": []}
        (tmp_path / f"{i}.jpg").write_bytes(b"x")
    s = sortteach.SortSession(m)
    paths = list(m)
    for i, p in enumerate(paths):
        if i == sortteach.GUESS_AFTER:
            assert s.ready_to_guess()
        s.answer(p, i % 2 == 0, None if i % 2 == 0 else "no_moment")
    assert s.match_rate() is not None and s.match_rate() > 0.8
    assert sortteach.accuracy_summary()["guessed"] == len(paths) - sortteach.GUESS_AFTER
    s.close()
