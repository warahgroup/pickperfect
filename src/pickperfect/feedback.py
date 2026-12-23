"""What the photographer says about the app's reasons (thumbs up / down).

Saved per shoot in <shoot>/.pickperfect/reason_ratings.jsonl and also in one
file for all shoots, so wrong reasons can be counted, shown on the accuracy
page and used when the app is tuned or taught.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

WORK_DIR = ".pickperfect"
NAME = "reason_ratings.jsonl"


def _shoot_file(folder: Path) -> Path:
    return Path(folder) / WORK_DIR / NAME


def _all_file() -> Path:
    from .style import data_dir

    return data_dir() / NAME


def save_rating(folder: Path, path: str, verdict: str, reasons: list[str], good: bool | None) -> None:
    from .decide import reason_category

    row = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "photo": path, "verdict": verdict,
           "reasons": list(reasons), "categories": [reason_category(r) for r in reasons], "good": good}
    for f in (_shoot_file(folder), _all_file()):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass


def _rows(f: Path) -> list[dict]:
    out = []
    try:
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def load_ratings(folder: Path) -> dict[str, bool]:
    """photo -> the latest thumbs up (True) / down (False) for this shoot."""
    out: dict[str, bool] = {}
    for r in _rows(_shoot_file(folder)):
        if r.get("good") is None:
            out.pop(r.get("photo"), None)
        else:
            out[r["photo"]] = bool(r["good"])
    return out


def reason_scores() -> dict[str, tuple[int, int]]:
    """For every reason type: (thumbs up, thumbs down) over all shoots (latest per photo)."""
    latest: dict[str, dict] = {}
    for r in _rows(_all_file()):
        latest[r.get("photo", "")] = r
    out: dict[str, list[int]] = {}
    for r in latest.values():
        if r.get("good") is None:
            continue
        for c in r.get("categories") or []:
            if c:
                s = out.setdefault(c, [0, 0])
                s[0 if r["good"] else 1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}
