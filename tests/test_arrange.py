"""Arranging a shoot: clocks, moments, people, album picks, renaming and undo."""

import datetime as dt
import json

import numpy as np

from pickperfect import arrange
from pickperfect.decide import KEEP, REJECT, Verdict
from pickperfect.embeddings import pack
from pickperfect.scan import Cache, find_images, thumb_path, undo_folders

T0 = dt.datetime(2026, 2, 14, 10, 0, 0)


def _u(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def _m(t, emb, camera="Cam A", faces=()):
    return {"capture_time": t.isoformat() if t else None, "camera": camera, "embedding": pack(emb),
            "siglip": pack(emb), "faces": list(faces)}


def test_clock_offset_between_two_cameras():
    rng = np.random.default_rng(0)
    ms = {}
    for i in range(60):
        scene = _u(rng.normal(size=384))
        t = T0 + dt.timedelta(minutes=3 * i)
        ms[f"a{i}"] = _m(t, scene)
        # the second camera's clock is 1 hour and 7 seconds behind
        ms[f"b{i}"] = _m(t - dt.timedelta(seconds=3607) + dt.timedelta(seconds=float(rng.normal(0, 5))),
                         _u(scene + 0.15 * _u(rng.normal(size=384))), camera="Cam B")
    for i in range(30):   # extra photos only camera A has
        ms[f"x{i}"] = _m(T0 + dt.timedelta(minutes=7 * i), _u(rng.normal(size=384)))
    clocks = {c.camera: c for c in arrange.camera_clocks(ms)}
    assert clocks["Cam A"].reference
    b = clocks["Cam B"]
    assert b.sure and abs(b.offset_s - 3607) < 20, b


def test_moments_split_on_time_and_join_tiny_ones():
    rng = np.random.default_rng(1)
    ms, t = {}, T0
    for scene in range(3):
        e = _u(rng.normal(size=384))
        for i in range(20):
            ms[f"s{scene}_{i}"] = _m(t, _u(e + 0.1 * _u(rng.normal(size=384))))
            t += dt.timedelta(seconds=30)
        t += dt.timedelta(hours=1)
    ms["lonely"] = _m(t, _u(rng.normal(size=384)))           # one photo after a long pause
    ms["undated"] = _m(None, _u(rng.normal(size=384)))
    times = arrange.corrected_times(ms, {})
    moments = arrange.find_moments(list(ms), ms, times, kind="general")
    assert [len(m.paths) for m in moments] == [20, 20, 21, 1]
    assert moments[-1].name == "No date"


def _faces(code):
    return [{"box": [0.4, 0.3, 0.1, 0.15], "identity": pack(code), "eyes_closed": False}]


def test_people_grouped_and_sorted_by_photo_count():
    rng = np.random.default_rng(2)
    people = [_u(rng.normal(size=128)) for _ in range(3)]
    ms, counts = {}, [30, 12, 5]
    for k, (p, n) in enumerate(zip(people, counts)):
        for i in range(n):
            ms[f"p{k}_{i}"] = _m(T0, _u(rng.normal(size=8)), faces=_faces(_u(p + 0.5 * _u(rng.normal(size=128)))))
    ms["stranger"] = _m(T0, _u(rng.normal(size=8)), faces=_faces(_u(rng.normal(size=128))))
    found = arrange.find_people(ms, list(ms))
    assert [len(p.photos) for p in found] == counts
    assert all(ph.startswith("p0_") for ph in found[0].photos)


def _shoot(rng, n_moments=4, per=25):
    ms, vs, t = {}, {}, T0
    for k in range(n_moments):
        e = _u(rng.normal(size=384))
        for i in range(per):
            p = f"/s/m{k}_{i:02d}.cr3"
            ms[p] = _m(t, _u(e + 0.6 * _u(rng.normal(size=384))))
            vs[p] = Verdict(KEEP if i % 5 else REJECT, group=k * 100 + i // 2, group_size=2,
                            best_in_group=i % 2 == 0, score=float(rng.random()))
            t += dt.timedelta(seconds=40)
        t += dt.timedelta(hours=2)
    return ms, vs


def test_album_spreads_over_moments_and_covers_key_people():
    rng = np.random.default_rng(3)
    ms, vs = _shoot(rng)
    shy = _u(rng.normal(size=128))
    for p in ["/s/m3_01.cr3", "/s/m3_03.cr3", "/s/m3_07.cr3"]:     # someone in only three weak photos
        ms[p]["faces"] = _faces(_u(shy + 0.3 * _u(rng.normal(size=128))))
        vs[p].score = 0.0
    plan = arrange.make_plan("/s", ms, vs, {}, arrange.Options(album=12), kind="general")
    assert len(plan.album) == 12
    assert {plan.moment_of[p] for p in plan.album} == {0, 1, 2, 3}
    assert all(vs[p].verdict == KEEP for p in plan.album)
    groups = [vs[p].group for p in plan.album]
    assert len(groups) == len(set(groups))
    assert any(p in plan.album for p in plan.people[0].photos)
    assert plan.order == sorted(plan.order, key=lambda p: (ms[p]["capture_time"], p))
    assert all(vs[p].verdict == KEEP for p in plan.order)


def _real_shoot(tmp_path, rng):
    ms, vs = {}, {}
    for i in range(6):
        f = tmp_path / f"IMG_{9 - i:04d}.CR3"        # file names in the opposite order to time
        f.write_bytes(b"raw" + bytes([i]))
        (tmp_path / f"IMG_{9 - i:04d}.xmp").write_text("x")
        p = str(f)
        ms[p] = _m(T0 + dt.timedelta(minutes=i if i < 3 else 120 + i), _u(rng.normal(size=384)))
        vs[p] = Verdict(KEEP, score=float(i))
    return ms, vs


def test_rename_in_place_then_undo(tmp_path):
    rng = np.random.default_rng(4)
    ms, vs = _real_shoot(tmp_path, rng)
    first = sorted(ms, key=lambda p: ms[p]["capture_time"])[0]
    c = Cache(tmp_path)
    c.put(tmp_path / first.split("/")[-1], {"x": 1})
    c.close()
    thumb_path(tmp_path, first).parent.mkdir(parents=True, exist_ok=True)
    thumb_path(tmp_path, first).write_bytes(b"t")
    opts = arrange.Options(prefix="Wedding", mode="rename")
    plan = arrange.make_plan(tmp_path, ms, vs, {}, opts, kind="general")
    done = arrange.apply_plan(plan, opts)
    names = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert names == [f"Wedding_{i:04d}.{ext}" for i in range(1, 7) for ext in ("CR3", "xmp")]
    assert done.mapping[first].endswith("Wedding_0001.CR3")
    # the analysis and thumbnail follow the photo, so nothing is analysed again
    c = Cache(tmp_path)
    assert c.get(tmp_path / "Wedding_0001.CR3") == {"x": 1}
    c.close()
    assert thumb_path(tmp_path, done.mapping[first]).exists()
    # arranging again in another order must not collide with the names already there
    ms2 = {done.mapping[p]: m for p, m in ms.items()}
    vs2 = {done.mapping[p]: v for p, v in vs.items()}
    plan2 = arrange.make_plan(tmp_path, ms2, vs2, {}, arrange.Options(prefix="Wedding", order="best"), kind="general")
    arrange.apply_plan(plan2, arrange.Options(prefix="Wedding", order="best"))
    assert len([p for p in tmp_path.iterdir() if p.suffix == ".CR3"]) == 6
    undo_folders(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".CR3") == [f"IMG_{i:04d}.CR3" for i in range(4, 10)]
    assert (tmp_path / "IMG_0009.xmp").exists()


def test_folders_with_album_links_then_undo(tmp_path, monkeypatch):
    monkeypatch.setattr(arrange, "MIN_MOMENT", 1)
    rng = np.random.default_rng(5)
    ms, vs = _real_shoot(tmp_path, rng)
    opts = arrange.Options(prefix="Event", mode="folders", album=2, keep_original_name=True)
    plan = arrange.make_plan(tmp_path, ms, vs, {}, opts, kind="general")
    plan.moments[0].name = "Haldi: day 1?"          # unsafe characters are removed from folder names
    done = arrange.apply_plan(plan, opts)
    dirs = sorted(d.name for d in tmp_path.iterdir() if d.is_dir() and not d.name.startswith("."))
    assert dirs == ["01 Haldi day 1", "02 Moment 2", "PickPerfect links"]
    assert sorted(p.name for p in (tmp_path / "01 Haldi day 1").glob("*.CR3")) == [
        "Event_0001_IMG_0009.CR3", "Event_0002_IMG_0008.CR3", "Event_0003_IMG_0007.CR3"]
    album = list((tmp_path / "PickPerfect links" / "Album picks").iterdir())
    assert done.linked == 2 and len(album) == 2
    assert album[0].stat().st_nlink == 2           # a hard link: the same file, no extra space
    # a later scan with sub-folders sees each photo once
    assert len(find_images(tmp_path, recursive=True)) == 6
    assert (tmp_path / ".pickperfect" / "moves.jsonl").read_text().strip()
    undo_folders(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [".pickperfect"] + [f"IMG_{i:04d}.{e}" for i in range(4, 10) for e in ("CR3", "xmp")])
