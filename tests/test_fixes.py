import numpy as np
from pathlib import Path
from PIL import Image

from pickperfect import fixes, xmp


def _jpg(p: Path):
    Image.fromarray(np.full((60, 90, 3), 80, np.uint8)).save(p, quality=90)


def test_fix_writes_lightroom_settings_and_undo_restores(tmp_path):
    p = tmp_path / "a.jpg"
    _jpg(p)
    pixels = p.read_bytes()[-200:]
    xmp.write_jpeg_rating(p, 3, "Green")
    fixes.apply(tmp_path, str(p), exposure=1.8)
    fixes.apply(tmp_path, str(p), straighten=-2.5)
    d = xmp.read_develop(p)
    assert d["Exposure2012"] == "+1.80" and d["CropAngle"] == "-2.50" and d["HasCrop"] == "True"
    assert float(d["CropLeft"]) > 0 and float(d["CropRight"]) < 1
    assert xmp.read_jpeg_rating(p) == (3, "Green")           # rating kept
    assert p.read_bytes()[-200:] == pixels                    # picture untouched
    assert fixes.undo(tmp_path, str(p))
    d = xmp.read_develop(p)
    assert d["Exposure2012"] is None and d["CropAngle"] is None
    assert xmp.read_jpeg_rating(p) == (3, "Green")


def test_raw_gets_sidecar_and_big_angles_are_left_alone(tmp_path):
    raw = tmp_path / "b.cr3"
    raw.write_bytes(b"not really a raw")
    fixes.apply(tmp_path, str(raw), exposure=-0.7)
    assert 'crs:Exposure2012="-0.70"' in raw.with_suffix(".xmp").read_text()
    assert raw.read_bytes() == b"not really a raw"
    try:
        fixes.apply(tmp_path, str(raw), straighten=14)
        assert False
    except ValueError:
        pass
    fixes.undo_all(tmp_path)
    assert "Exposure2012" not in raw.with_suffix(".xmp").read_text()


def test_render_brightens_and_rotates():
    img = np.full((40, 60, 3), 60, np.uint8)
    out = fixes.render(img, {"exposure": 1.0, "straighten": 3})
    assert out.shape == img.shape and out.mean() > img.mean() + 15
