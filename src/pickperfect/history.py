"""History of everything PickPerfect did, for every shoot.

Two copies of each entry: one in the shoot's own .pickperfect folder (travels
with the shoot) and one in the app's data folder (the History window lists
all shoots). One JSON line per event, written and flushed at once.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path


def _global_file() -> Path:
    from .style import data_dir

    return data_dir() / "history.jsonl"


def photo_dates(measurements: dict[str, dict]) -> tuple[str | None, str | None]:
    ts = sorted(m["capture_time"] for m in measurements.values() if m.get("capture_time"))
    return (ts[0][:10], ts[-1][:10]) if ts else (None, None)


def log_event(folder: Path | str, action: str, **details) -> dict:
    from .scan import WORK_DIR

    entry = {"when": _dt.datetime.now().isoformat(timespec="seconds"), "shoot": str(folder),
             "shoot_name": Path(folder).name, "action": action, **details}
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    for f in (Path(folder) / WORK_DIR / "history.jsonl", _global_file()):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass   # a read-only card must not stop the work
    return entry


def read_history(folder: Path | str | None = None) -> list[dict]:
    from .scan import WORK_DIR

    f = Path(folder) / WORK_DIR / "history.jsonl" if folder else _global_file()
    out = []
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def describe(e: dict) -> str:
    """One line for the History window."""
    a = e.get("action")
    if a == "cull":
        d = (f"{e.get('keep', 0):,} keep · {e.get('review', 0):,} review"
             + (f" · {e['duplicate']:,} duplicates" if e.get("duplicate") else "")
             + f" · {e.get('reject', 0):,} reject")
        if e.get("important"):
            d += f" · ⭐ {e['important']:,}"
        if e.get("unreadable"):
            d += f" · {e['unreadable']:,} unreadable"
        span = e.get("photos_from")
        if span:
            d += f"  (photos from {span}" + (f" to {e['photos_to']}" if e.get("photos_to") != span else "") + ")"
        return f"Culled {e.get('photos', 0):,} photos: {d}"
    return {
        "sort": lambda: f"Sorted {e.get('moved', 0):,} photos into Keep / Review / Reject folders",
        "arrange": lambda: f"Arranged {e.get('moved', 0):,} photos by date and day / night"
                           + (f", {e.get('videos', 0):,} videos moved" if e.get("videos") else ""),
        "ratings": lambda: f"Saved Lightroom ratings for {e.get('photos', 0):,} photos",
        "gallery": lambda: f"Made a client gallery of {e.get('photos', 0):,} photos",
        "undo": lambda: f"Put {e.get('files', 0):,} files back where they were",
        "learn": lambda: f"Learned from {e.get('changes', 0):,} of your changes",
        "teach": lambda: "Learned your style (Teach me)",
    }.get(a, lambda: a or "")()
