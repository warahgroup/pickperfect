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
