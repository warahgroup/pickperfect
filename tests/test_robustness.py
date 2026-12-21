"""Bad files must never stop a scan."""

import shutil
from pathlib import Path

import cv2
import numpy as np

from pickperfect.presets import get_preset
from pickperfect.scan import scan

DATA = Path(__file__).parent / "data"


def test_broken_files_are_reported_not_fatal(tmp_path: Path):
    good = tmp_path / "good.jpg"
    cv2.imwrite(str(good), (np.random.default_rng(0).random((800, 1200, 3)) * 255).astype(np.uint8))
    (tmp_path / "empty.NEF").write_bytes(b"")
    (tmp_path / "garbage.CR3").write_bytes(b"not a raw file" * 100)
    data = good.read_bytes()
    (tmp_path / "truncated.jpg").write_bytes(data[: len(data) // 3])
    (tmp_path / "text.jpg").write_text("hello")

    res = scan(tmp_path, get_preset("general"), workers=1)
    assert str(good.resolve()) in res.measurements
    assert {Path(p).name for p in res.errors} >= {"empty.NEF", "garbage.CR3", "text.jpg"}


def test_unicode_and_space_paths(tmp_path: Path):
    d = tmp_path / "திருமணம் shoot 2026"
    d.mkdir()
    shutil.copy(DATA / "portrait.jpg", d / "மணமகள் 01.jpg")
    res = scan(d, get_preset("wedding"), workers=1)
    assert not res.errors, res.errors
    assert len(res.verdicts) == 1


def test_parallel_workers_match_single(tmp_path: Path):
    for i in range(4):
        shutil.copy(DATA / "portrait.jpg", tmp_path / f"p{i}.jpg")
    a = scan(tmp_path, get_preset("wedding"), workers=1)
    shutil.rmtree(tmp_path / ".pickperfect")
    b = scan(tmp_path, get_preset("wedding"), workers=2)
    assert {k: v.verdict for k, v in a.verdicts.items()} == {k: v.verdict for k, v in b.verdicts.items()}


def test_folders_mode_moves_and_never_skips_same_names(tmp_path):
    """Sorting moves files (no copies) and handles a name already in the folder."""
    import cv2
    import numpy as np

    from pickperfect.decide import Verdict
    from pickperfect.scan import ScanResult, apply_folders, undo_folders

    img = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype("uint8")
    a = tmp_path / "IMG_0001.jpg"
    cv2.imwrite(str(a), img)
    (tmp_path / "IMG_0001.xmp").write_text("x")
    (tmp_path / "1_Keep").mkdir()
    (tmp_path / "1_Keep" / "IMG_0001.jpg").write_bytes(b"other card")
    res = ScanResult(tmp_path, {str(a): {}}, {str(a): Verdict("keep")}, {}, 0.0, 1)
    apply_folders(res)
    assert not a.exists()
    assert (tmp_path / "1_Keep" / "IMG_0001_1.jpg").exists() and (tmp_path / "1_Keep" / "IMG_0001_1.xmp").exists()
    assert (tmp_path / "1_Keep" / "IMG_0001.jpg").read_bytes() == b"other card"
    undo_folders(tmp_path)
    assert a.exists() and (tmp_path / "IMG_0001.xmp").exists()


def test_a_frozen_file_does_not_stop_the_shoot(tmp_path, monkeypatch):
    """A file that freezes the reader is given up on; every other photo is analysed."""
    import time

    import cv2
    import numpy as np

    from pickperfect import scan as scan_mod
    from pickperfect.presets import get_preset

    rng = np.random.default_rng(0)
    for i in range(4):
        cv2.imwrite(str(tmp_path / f"p{i}.jpg"), (rng.random((300, 400, 3)) * 255).astype("uint8"))
    monkeypatch.setenv("PICKPERFECT_TEST_FREEZE", "p2.jpg")
    monkeypatch.setattr(scan_mod, "STALL_SECONDS", 20)
    monkeypatch.setattr(scan_mod, "ISOLATED_SECONDS", 20)
    t = time.monotonic()
    res = scan_mod.scan(tmp_path, get_preset("general"), workers=2)
    assert time.monotonic() - t < 200
    assert len(res.measurements) == 3
    assert "too long" in res.errors[str(tmp_path / "p2.jpg")]


def test_stop_works_while_a_file_is_frozen(tmp_path, monkeypatch):
    import time

    import cv2
    import numpy as np

    from pickperfect import scan as scan_mod
    from pickperfect.presets import get_preset

    cv2.imwrite(str(tmp_path / "p0.jpg"), np.zeros((100, 100, 3), "uint8"))
    monkeypatch.setenv("PICKPERFECT_TEST_FREEZE", "p0.jpg")
    t = time.monotonic()
    scan_mod.scan(tmp_path, get_preset("general"), workers=2, cancel=lambda: time.monotonic() - t > 5)
    assert time.monotonic() - t < 30


def test_low_memory_failures_are_retried_not_marked_unreadable(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from pickperfect import scan as scan_mod
    from pickperfect.presets import get_preset

    shoot, marks = tmp_path / "shoot", tmp_path / "marks"
    shoot.mkdir()
    marks.mkdir()
    rng = np.random.default_rng(1)
    for i in range(3):
        cv2.imwrite(str(shoot / f"p{i}.jpg"), (rng.random((200, 300, 3)) * 255).astype("uint8"))
    monkeypatch.setenv("PICKPERFECT_TEST_OOM_DIR", str(marks))
    res = scan_mod.scan(shoot, get_preset("general"), workers=2)
    assert not res.errors and len(res.measurements) == 3


def test_helpers_limited_by_free_memory(monkeypatch):
    from pickperfect import scan as scan_mod

    monkeypatch.setattr(scan_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(scan_mod, "available_memory_gb", lambda: 7.5)
    assert scan_mod.default_workers() == 2
    monkeypatch.setattr(scan_mod, "available_memory_gb", lambda: 1.0)
    assert scan_mod.default_workers() == 1
    monkeypatch.setattr(scan_mod, "available_memory_gb", lambda: 64.0)
    assert scan_mod.default_workers() == scan_mod.MAX_WORKERS


def test_jpg_rating_written_inside_file_picture_unchanged(tmp_path):
    from PIL import Image
    import numpy as np

    from pickperfect import xmp

    rng = np.random.default_rng(3)
    p = tmp_path / "DSC_0001.JPG"
    ex = Image.Exif()
    ex[0x0110] = "NIKON Z 6"
    Image.fromarray((rng.random((120, 160, 3)) * 255).astype("uint8")).save(p, quality=90, exif=ex.tobytes())
    before = np.asarray(Image.open(p))
    xmp.write_jpeg_rating(p, 3, "Green")
    assert xmp.read_jpeg_rating(p) == (3, "Green")
    xmp.write_jpeg_rating(p, -1, "Red")          # changing it again replaces, never adds a second block
    assert xmp.read_jpeg_rating(p) == (-1, "Red")
    assert open(p, "rb").read().count(b"http://ns.adobe.com/xap/1.0/\x00") == 1
    im = Image.open(p)
    assert np.array_equal(np.asarray(im), before)  # picture data untouched
    assert im.getexif()[0x0110] == "NIKON Z 6"     # camera info kept
    assert 'xmp:Rating="-1"' in im.info.get("xmp", b"").decode()
