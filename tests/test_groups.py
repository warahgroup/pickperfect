from pathlib import Path

import cv2
import numpy as np
import pytest

from pickperfect.decide import KEEP, REJECT, REVIEW
from pickperfect.models import verify_all
from pickperfect.presets import get_preset
from pickperfect.scan import scan

from test_phase1 import save_jpg

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.skipif(any(v != "ok" for v in verify_all().values()), reason="models missing")


def _shift(img, dx, dy):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)


def _save_at(path: Path, bgr, second: int):
    from PIL import Image

    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = f"2026:12:20 11:00:{second:02d}"
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path, quality=93, exif=exif.tobytes())


def test_burst_keeps_sharpest_and_rejects_weaker(tmp_path: Path):
    portrait = cv2.imread(str(DATA / "portrait.jpg"))
    portrait = cv2.resize(portrait, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    _save_at(tmp_path / "b1.jpg", cv2.GaussianBlur(_shift(portrait, 6, 0), (0, 0), 2.0), 1)
    _save_at(tmp_path / "b2.jpg", portrait, 2)                         # sharpest
    _save_at(tmp_path / "b3.jpg", cv2.GaussianBlur(_shift(portrait, -6, 3), (0, 0), 1.2), 3)
    other = cv2.imread(str(DATA / "portrait.jpg"))[::-1].copy()      # upside down: a different picture
    _save_at(tmp_path / "other.jpg", other, 50)

    res = scan(tmp_path, get_preset("wedding"), workers=1)
    v = {Path(k).name: r for k, r in res.verdicts.items()}
    assert v["b2.jpg"].best_in_group and v["b2.jpg"].group_size == 3
    assert v["b2.jpg"].verdict == KEEP
    assert v["b1.jpg"].verdict == REJECT
    assert v["b3.jpg"].verdict in (REVIEW, REJECT)
    assert any("b2.jpg" in r for r in v["b3.jpg"].reasons)
    assert v["other.jpg"].group_size == 1


def test_exact_copies_group_even_without_time(tmp_path: Path):
    img = cv2.imread(str(DATA / "portrait.jpg"))
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "a_copy.jpg"), img)
    res = scan(tmp_path, get_preset("general"), workers=1)
    sizes = {Path(k).name: r.group_size for k, r in res.verdicts.items()}
    assert sizes == {"a.jpg": 2, "a_copy.jpg": 2}
