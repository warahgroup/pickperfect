import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from pickperfect import checks, xmp
from pickperfect.decide import KEEP, REJECT, REVIEW
from pickperfect.presets import get_preset
from pickperfect.scan import apply_folders, apply_xmp, find_images, scan, undo_folders

SAMPLE_NEF = os.environ.get("PICKPERFECT_SAMPLE_RAW")


def scene(seed: int = 0, w: int = 2400, h: int = 1600) -> np.ndarray:
    """A synthetic, detailed photo: shapes, lines and text on a gradient."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    grad = np.linspace(60, 190, w, dtype=np.float32)
    img[:] = grad[None, :, None].astype(np.uint8)
    for _ in range(120):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(10, 120))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), r, c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + r, y + r // 2), c, -1)
    for i in range(30):
        cv2.putText(img, "SHARP TEXT 0123", (int(rng.integers(0, w - 400)), int(rng.integers(30, h))),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    noise = rng.normal(0, 2, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def motion(img: np.ndarray, n: int = 21, angle: float = 20) -> np.ndarray:
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), angle, 1), (n, n))
    return cv2.filter2D(img, -1, k / k.sum())


def add_noise(img: np.ndarray, sigma: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def save_jpg(path: Path, bgr: np.ndarray, minute: int) -> None:
    """JPEG with an EXIF capture time, like a camera writes. Frames a minute
    apart are separate moments, so burst grouping leaves them alone."""
    from PIL import Image

    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = f"2026:12:20 10:{minute:02d}:00"
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path, quality=92, exif=exif.tobytes())


@pytest.fixture
def shoot(tmp_path: Path) -> Path:
    for i in range(6):
        save_jpg(tmp_path / f"sharp_{i}.jpg", scene(i), i)
    base = scene(10)
    save_jpg(tmp_path / "focus_miss.jpg", cv2.GaussianBlur(base, (0, 0), 3), 10)
    save_jpg(tmp_path / "shake.jpg", motion(base), 11)
    save_jpg(tmp_path / "noisy_blur.jpg", add_noise(cv2.GaussianBlur(base, (0, 0), 3), 8), 12)
    save_jpg(tmp_path / "noisy_sharp.jpg", add_noise(scene(11), 8), 13)
    save_jpg(tmp_path / "overexposed.jpg", cv2.convertScaleAbs(scene(12), alpha=1.8, beta=90), 14)
    return tmp_path


def test_sharp_beats_blurred_even_with_noise():
    s = scene(3)
    sharp = checks.analyze(s).sharpness
    assert checks.analyze(cv2.GaussianBlur(s, (0, 0), 2)).sharpness < sharp * 0.5
    assert checks.analyze(motion(s)).sharpness < sharp * 0.5
    noisy_blur = checks.analyze(add_noise(cv2.GaussianBlur(s, (0, 0), 3), 8)).sharpness
    noisy_sharp = checks.analyze(add_noise(s, 8)).sharpness
    assert noisy_blur < noisy_sharp * 0.5


def test_shake_looks_directional():
    s = scene(4)
    assert checks.analyze(motion(s, 31)).blur_anisotropy > checks.analyze(cv2.GaussianBlur(s, (0, 0), 3)).blur_anisotropy


def test_noise_estimate_is_close():
    est = checks.analyze(add_noise(scene(5), 6)).noise
    assert 4.0 < est < 8.5


def test_scan_verdicts(shoot: Path):
    res = scan(shoot, get_preset("general"), workers=1)
    v = {Path(k).name: r.verdict for k, r in res.verdicts.items()}
    for i in range(6):
        assert v[f"sharp_{i}.jpg"] == KEEP, res.verdicts
    assert v["noisy_sharp.jpg"] == KEEP
    assert v["focus_miss.jpg"] == REJECT
    assert v["shake.jpg"] == REJECT
    assert v["noisy_blur.jpg"] in (REVIEW, REJECT)   # close to the pass mark: a second look
    assert v["overexposed.jpg"] in (REVIEW, REJECT)
    assert not res.errors


def test_cache_reused(shoot: Path):
    scan(shoot, get_preset("general"), workers=1)
    res = scan(shoot, get_preset("general"), workers=1)
    assert len(res.measurements) == len(find_images(shoot))


def test_xmp_written_and_existing_sidecar_preserved(shoot: Path):
    keep = shoot / "sharp_0.xmp"
    keep.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.50"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    res = scan(shoot, get_preset("general"), workers=1)
    apply_xmp(res)
    assert xmp.read_rating(keep) == (3, "Green")
    assert 'crs:Exposure2012="+0.50"' in keep.read_text()
    # JPGs: the rating goes inside the file (Lightroom ignores sidecars for JPGs); no new sidecar
    assert xmp.read_jpeg_rating(shoot / "shake.jpg") == (-1, "Red")
    assert not (shoot / "shake.xmp").exists()


def test_folders_and_undo(shoot: Path):
    before = sorted(p.name for p in shoot.iterdir() if p.is_file())
    res = scan(shoot, get_preset("general"), workers=1)
    apply_folders(res)
    assert (shoot / "4_Reject" / "shake.jpg").exists()
    assert (shoot / "1_Keep" / "sharp_0.jpg").exists()
    undo_folders(shoot)
    after = sorted(p.name for p in shoot.iterdir() if p.is_file())
    assert before == after
    assert not (shoot / "4_Reject").exists()


def test_raw_plus_jpeg_judges_raw_only(tmp_path: Path):
    (tmp_path / "IMG_1.NEF").write_bytes(b"x")
    (tmp_path / "IMG_1.JPG").write_bytes(b"x")
    (tmp_path / "IMG_2.JPG").write_bytes(b"x")
    assert [p.name for p in find_images(tmp_path)] == ["IMG_1.NEF", "IMG_2.JPG"]


@pytest.mark.skipif(not SAMPLE_NEF, reason="set PICKPERFECT_SAMPLE_RAW to a real RAW file")
def test_real_raw_uses_embedded_preview():
    from pickperfect.imageio import load_for_analysis

    img = load_for_analysis(SAMPLE_NEF)
    assert img.source == "embedded-jpeg"
    assert max(img.bgr.shape[:2]) <= 2048
    assert img.capture_time is not None
