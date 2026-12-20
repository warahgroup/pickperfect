import json
import re
import shutil
from pathlib import Path

import pytest

from pickperfect.gallery import export_gallery

DATA = Path(__file__).parent / "data"


def test_gallery_export(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(3):
        shutil.copy(DATA / "portrait.jpg", src / f"IMG_{i}.jpg")
    (src / "bad.jpg").write_text("nope")
    out = tmp_path / "gallery"
    index = export_gallery(sorted(src.iterdir()), out, "Anna & Ravi <Wedding>")
    page = index.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA=(\[.*?\]);", page).group(1))
    assert [d["name"] for d in data] == ["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"]
    assert "Anna &amp; Ravi &lt;Wedding&gt;" in page
    for d in data:
        assert (out / "photos" / f"{d['id']}.jpg").stat().st_size > 1000
        assert (out / "thumbs" / f"{d['id']}.jpg").exists()


def test_refuses_non_empty_folder(tmp_path: Path):
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(FileExistsError):
        export_gallery([], tmp_path, "t")
