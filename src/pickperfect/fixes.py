"""One-tap fixes: Brightness fix and Straighten.

The photo itself is never changed. Each fix is a Lightroom develop setting written
next to the photo (the RAW's .xmp sidecar, or the JPG's own XMP block), exactly
where Lightroom keeps its own edits. Before a fix is written, the settings it
replaces are saved in <shoot>/.pickperfect/fixes.json, so Undo puts them back.
The client gallery shows each photo with its fixes applied.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

from . import xmp

WORK_DIR = ".pickperfect"
LOG_NAME = "fixes.json"
STRAIGHTEN_MAX = 10.0         # more than this is a creative angle: left alone


def _log_path(folder: Path) -> Path:
    return Path(folder) / WORK_DIR / LOG_NAME


def load(folder: Path) -> dict[str, dict]:
    """path -> {"exposure": 1.8, "straighten": -2.1, "before": {field: old value}}"""
    try:
        return json.loads(_log_path(folder).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(folder: Path, data: dict) -> None:
    p = _log_path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".fixes-", dir=p.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, p)


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:
        pass
    try:
        import rawpy

        with rawpy.imread(str(path)) as r:
            s = r.sizes
            return (s.width, s.height) if s.flip in (0, 3) else (s.height, s.width)
    except Exception:
        return (3, 2)


def apply(folder: Path, path: str, exposure: float | None = None, straighten: float | None = None) -> dict:
    """Write one photo's fix. Returns its entry in the fixes log."""
    folder = Path(folder)
    data = load(folder)
    entry = data.get(path) or {}
    p = Path(path)
    if "before" not in entry:
        entry["before"] = xmp.read_develop(p)      # what Lightroom had before any fix of ours
    values: dict[str, str | None] = {}
    if exposure is not None:
        exposure = max(-5.0, min(5.0, float(exposure)))
        values["Exposure2012"] = f"{exposure:+.2f}"
        values["HasSettings"] = "True"
        entry["exposure"] = round(exposure, 2)
    if straighten is not None:
        if abs(straighten) > STRAIGHTEN_MAX:
            raise ValueError(f"{abs(straighten):.1f}° is more than {STRAIGHTEN_MAX:.0f}°: left as the photographer framed it")
        w, h = _image_size(p)
        values.update(xmp.straighten_crop(float(straighten), w, h))
        entry["straighten"] = round(float(straighten), 2)
    if not values:
        return entry
    xmp.write_develop(p, values)
    data[path] = entry
    _save(folder, data)
    return entry


def undo(folder: Path, path: str) -> bool:
    """Put back the Lightroom settings the photo had before our fixes."""
    folder = Path(folder)
    data = load(folder)
    entry = data.pop(path, None)
    if not entry:
        return False
    if Path(path).exists():
        xmp.write_develop(Path(path), {k: v for k, v in entry.get("before", {}).items()})
    _save(folder, data)
    return True


def undo_all(folder: Path, kind: str | None = None) -> int:
    n = 0
    for path, entry in list(load(folder).items()):
        if kind is None or kind in entry:
            n += undo(folder, path)
    return n


def render(bgr, entry: dict | None):
    """The photo with its fixes, for the client gallery (the original is not touched)."""
    if not entry:
        return bgr
    import cv2
    import numpy as np

    out = bgr
    ev = entry.get("exposure")
    if ev:
        lut = np.clip(((np.arange(256) / 255.0) ** 2.2 * (2.0 ** ev)) ** (1 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    ang = entry.get("straighten")
    if ang:
        h, w = out.shape[:2]
        a = math.radians(abs(ang))
        k = min(w / (w * math.cos(a) + h * math.sin(a)), h / (w * math.sin(a) + h * math.cos(a)))
        # Lightroom's angle turns the picture clockwise for positive values; image rows run downwards
        m = cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1.0 / k)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def moved(folder: Path, mapping: dict[str, str]) -> None:
    """Photos were moved (Arrange / sort into folders, or put back): follow them."""
    data = load(folder)
    if not data:
        return
    new = {mapping.get(k, k): v for k, v in data.items()}
    if new != data:
        _save(folder, new)
