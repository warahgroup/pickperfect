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
