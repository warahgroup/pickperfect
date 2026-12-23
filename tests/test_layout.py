"""Arranging into Date > Day / Night > Keep / Reject, with ⭐ Important links and one Videos folder."""

import datetime as dt
import os

from pickperfect import layout
from pickperfect.decide import KEEP, REJECT, REVIEW, Verdict
from pickperfect.scan import find_images, undo_folders


def test_night_after_midnight_belongs_to_the_day_before():
    f = layout.section_of
    assert f(dt.datetime(2026, 2, 14, 10, 0)) == ("2026-02-14", "Day")
    assert f(dt.datetime(2026, 2, 14, 19, 30)) == ("2026-02-14", "Night")
    assert f(dt.datetime(2026, 2, 15, 1, 15)) == ("2026-02-14", "Night")
    assert f(dt.datetime(2026, 2, 15, 6, 0)) == ("2026-02-15", "Day")
    assert f(dt.datetime(2026, 2, 14, 17, 0), night_from=16) == ("2026-02-14", "Night")
    assert f(None) == ("", "")


def test_layout_moves_links_and_undoes(tmp_path):
    shoot = tmp_path / "Wedding"
    shoot.mkdir()
    times = {"a.jpg": "2026-02-14T10:00:00", "b.jpg": "2026-02-14T11:00:00", "c.jpg": "2026-02-14T20:00:00",
             "d.jpg": "2026-02-15T02:00:00", "e.jpg": "2026-02-15T09:00:00", "f.jpg": None}
    verdict = {"a.jpg": KEEP, "b.jpg": REJECT, "c.jpg": REVIEW, "d.jpg": KEEP, "e.jpg": KEEP, "f.jpg": REJECT}
    ms, vs = {}, {}
    for name, t in times.items():
        p = shoot / name
        p.write_bytes(b"\xff\xd8" + name.encode() + b"\xff\xd9")
        ms[str(p)] = {"capture_time": t, "camera": "Cam A"}
        vs[str(p)] = Verdict(verdict[name], star="Thali" if name == "a.jpg" else None)
    (shoot / "clip.mp4").write_bytes(b"video")
    (shoot / "a.xmp").write_text("<x/>")
    before = sorted(os.listdir(shoot))

    opts = layout.LayoutOptions()
    plan = layout.make_layout(shoot, ms, vs, {}, opts, people=[])
    assert [(s.date, s.part, s.keep, s.reject) for s in plan.sections] == [
        ("2026-02-14", "Day", 1, 1), ("2026-02-14", "Night", 1, 0), ("2026-02-15", "Day", 1, 0), ("", "", 0, 1)]
    done = layout.apply_layout(plan, opts)
    assert (shoot / "2026-02-14/Day/Keep/a.jpg").exists()
    assert (shoot / "2026-02-14/Day/Keep/a.xmp").exists()          # sidecar travels with it
    assert (shoot / "2026-02-14/Day/Reject/b.jpg").exists()
    assert (shoot / "2026-02-14/Night/Review/c.jpg").exists()      # Review has its own folder
    assert (shoot / "2026-02-14/Night/Keep/d.jpg").exists()        # 2 AM = night before
    assert (shoot / "No date/Reject/f.jpg").exists()
    assert (shoot / "Videos/clip.mp4").exists() and done.videos == 1
    imp = shoot / "Important/2026-02-14/a.jpg"
    assert imp.exists() and os.path.samefile(imp, shoot / "2026-02-14/Day/Keep/a.jpg")
    # the Important links are never counted as more photos
    assert len(find_images(shoot, recursive=True)) == 6

    assert undo_folders(shoot) >= 8
    assert sorted(x for x in os.listdir(shoot) if x != ".pickperfect") == before


def test_rename_in_time_order(tmp_path):
    ms, vs = {}, {}
    for i, h in enumerate([15, 9, 12]):
        p = tmp_path / f"IMG_{i}.jpg"
        p.write_bytes(b"x")
        ms[str(p)] = {"capture_time": f"2026-02-14T{h:02d}:00:00", "camera": "C"}
        vs[str(p)] = Verdict(KEEP)
    opts = layout.LayoutOptions(rename=True, prefix="Wedding", videos=False)
    plan = layout.make_layout(tmp_path, ms, vs, {}, opts, people=[])
    layout.apply_layout(plan, opts)
    keep = tmp_path / "2026-02-14/Day/Keep"
    assert sorted(os.listdir(keep)) == ["Wedding_0001.jpg", "Wedding_0002.jpg", "Wedding_0003.jpg"]
    assert (keep / "Wedding_0001.jpg").read_bytes() == b"x"


def test_undo_never_removes_the_last_copy(tmp_path):
    from pickperfect.scan import MoveLog, undo_folders

    photo = tmp_path / "a.jpg"
    photo.write_bytes(b"x")
    log = MoveLog(tmp_path)
    link = tmp_path / "Important" / "a.jpg"
    log.mkdir(link.parent)
    os.link(photo, link)
    log.link(link)
    log.close()
    photo.unlink()            # the photographer deleted the original by hand
    undo_folders(tmp_path)
    assert link.read_bytes() == b"x"     # the only copy left is kept
