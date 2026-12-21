"""History log, ⭐ keyword, why-rejected summary, Rescue, gallery order, shoot report."""

import datetime as dt
from pathlib import Path

from pickperfect import history, layout, xmp
from pickperfect.decide import KEEP, REJECT, REVIEW, Verdict, reason_category, rescue_candidates, why_summary


def test_history_written_to_shoot_and_app(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_global_file", lambda: tmp_path / "app" / "history.jsonl")
    shoot = tmp_path / "Wedding"
    shoot.mkdir()
    history.log_event(shoot, "cull", photos=10, keep=6, review=2, reject=2, important=3,
                      photos_from="2026-02-14", photos_to="2026-02-15")
    history.log_event(shoot, "undo", files=4)
    mine, all_ = history.read_history(shoot), history.read_history()
    assert [e["action"] for e in mine] == ["cull", "undo"] == [e["action"] for e in all_]
    text = history.describe(mine[0])
    assert "6 keep" in text and "⭐ 3" in text and "2026-02-14 to 2026-02-15" in text
    assert history.describe(mine[1]) == "Put 4 files back where they were"


def test_important_keyword_kept_with_other_keywords(tmp_path):
    raw = tmp_path / "a.cr3"
    raw.write_bytes(b"raw")
    xmp.write_rating(raw, 3, "Green", important=True)
    sc = raw.with_suffix(".xmp")
    text = sc.read_text(encoding="utf-8")
    assert xmp.read_keywords(text) == ["⭐ Important"]
    sc.write_text(xmp.set_keyword(text, "Bride", True), encoding="utf-8")
    xmp.write_rating(raw, 0, "Red", important=False)
    text = sc.read_text(encoding="utf-8")
    assert xmp.read_keywords(text) == ["Bride"] and xmp.read_rating(sc) == (0, "Red")


def test_why_summary_and_rescue():
    vs = {
        "a": Verdict(REJECT, ["Camera shake: directional motion blur at 1/30 s"], group=1, group_size=2, score=0.4),
        "b": Verdict(REJECT, ["Blink: eyes closed on the person on the left"], group=1, group_size=2, score=0.6),
        "c": Verdict(REJECT, ["Blink: eyes closed on the bride"]),
        "d": Verdict(KEEP, []),
        "e": Verdict(REVIEW, ["Tilted frame: horizon 3° off"]),
    }
    assert dict(why_summary(vs)) == {"Blink": 2, "Camera shake": 1}
    assert reason_category("weaker duplicate of IMG_1.jpg") == "Weaker duplicate"
    assert rescue_candidates(vs) == ["b"]                   # best frame of a fully rejected burst
    assert rescue_candidates(vs, {"a": KEEP}) == []         # the photographer already chose


def test_gallery_highlights_first_then_by_date():
    ms = {"n": {"capture_time": "2026-02-14T20:00:00", "camera": "A"},
          "d": {"capture_time": "2026-02-14T10:00:00", "camera": "A"},
          "s": {"capture_time": "2026-02-14T12:00:00", "camera": "A"}}
    vs = {"n": Verdict(KEEP), "d": Verdict(KEEP), "s": Verdict(KEEP, star="Thali")}
    order, heads = layout.gallery_order(list(ms), ms, vs)
    assert order == ["s", "d", "n"]
    assert heads == ["Highlights", "Sat 14 Feb 2026 · Day", "Sat 14 Feb 2026 · Night"]


def test_shoot_report(tmp_path):
    from types import SimpleNamespace

    from pickperfect.report import write_shoot_report

    (tmp_path / ".pickperfect").mkdir()
    res = SimpleNamespace(folder=tmp_path, errors={}, measurements={
        "x": {"capture_time": "2026-02-14T10:00:00", "camera": "Canon EOS R5", "faces": []}},
        verdicts={"x": Verdict(REJECT, ["Camera shake: directional motion blur"], star=None)})
    out = write_shoot_report(res)
    page = out.read_text(encoding="utf-8")
    assert "Camera shake" in page and "Canon EOS R5" in page


def test_important_keyword_inside_jpg(tmp_path):
    import cv2
    import numpy as np

    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), np.full((40, 60, 3), 128, np.uint8))
    pixels = cv2.imread(str(p))
    xmp.write_jpeg_rating(p, 3, "Green", important=True)
    data = p.read_bytes().decode("latin-1")
    assert "⭐ Important".encode("utf-8").decode("latin-1") in data
    assert xmp.read_jpeg_rating(p) == (3, "Green")
    assert (cv2.imread(str(p)) == pixels).all()
