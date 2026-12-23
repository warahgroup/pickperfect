from pathlib import Path

import cv2
import numpy as np
import pytest

from pickperfect.decide import DUPLICATE, KEEP, REJECT, REVIEW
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
    assert v["b1.jpg"].verdict in (REJECT, DUPLICATE)
    assert v["b3.jpg"].verdict in (REVIEW, DUPLICATE, REJECT)
    assert any("b2.jpg" in r for r in v["b3.jpg"].reasons)
    assert v["other.jpg"].group_size == 1


def test_exact_copies_group_even_without_time(tmp_path: Path):
    img = cv2.imread(str(DATA / "portrait.jpg"))
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "a_copy.jpg"), img)
    res = scan(tmp_path, get_preset("general"), workers=1)
    sizes = {Path(k).name: r.group_size for k, r in res.verdicts.items()}
    assert sizes == {"a.jpg": 2, "a_copy.jpg": 2}


def test_burst_picks_frame_where_everyone_has_eyes_open_and_says_why():
    from pickperfect.decide import decide_all
    from pickperfect.embeddings import pack
    from pickperfect.presets import get_preset
    import numpy as np

    e = np.ones(384, np.float32)

    def face(closed, rel, smile):
        return {"box": [0.4, 0.3, 0.1, 0.13], "relative_size": rel, "face_sharpness": 0.6, "eye_sharpness": 0.6,
                "eyes_closed": closed, "one_eye_closed": False, "blink_left": 0.9 if closed else 0.1, "smile": smile}

    def shot(sec, back_closed, sharp):
        return {"sharpness": sharp, "sharpness_global": 0.4, "blur_anisotropy": 0.1, "highlights_clipped": 0,
                "shadows_clipped": 0, "mean_luma": 120, "capture_time": f"2026-01-01T10:00:0{sec}",
                "embedding": pack(e), "phash": None,
                "faces": [face(False, 1.0, 0.8), face(back_closed, 0.2, 0.7)]}

    ms = {"/a.jpg": shot(0, True, 0.82), "/b.jpg": shot(1, False, 0.80)}
    v = decide_all(ms, get_preset("wedding"))
    assert v["/b.jpg"].best_in_group
    assert any("all eyes open (others have a blink)" in r for r in v["/b.jpg"].reasons)
