"""The photographer's own decisions, which always win over the app's.

Saved per shoot in .pickperfect/overrides.json, and later used to learn the
photographer's taste ("learn from overrides").
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .scan import WORK_DIR


def _file(folder: Path) -> Path:
    return Path(folder) / WORK_DIR / "overrides.json"


def load(folder: Path | str) -> dict[str, str]:
    f = _file(Path(folder))
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if v in ("keep", "review", "reject")}
    except (ValueError, OSError):
        return {}


def save(folder: Path | str, overrides: dict[str, str]) -> None:
    f = _file(Path(folder))
    f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=f.parent, suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(overrides, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, f)
