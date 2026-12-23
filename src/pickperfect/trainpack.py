"""Training pack: a photographer's sorted wedding, made small enough to send.

For each photo: one small JPG (1024 px, about 150-250 KB), a sheet of its main
faces, every measurement the app took, and the photographer's Keep / Reject
(plus the app's own answer, to see where they differ). The original photos are
only read, never changed or copied at full size.

    <out>/<shoot> training pack/
        photos/000001.jpg       the whole photo, small
        faces/000001.jpg        the main faces side by side (if any)
        labels.csv              id, file, photographer, app, changed, reasons, star, tags
        measurements.jsonl      one line per photo: id + everything measured
        README.txt
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
from pathlib import Path
from typing import Callable

from .decide import KEEP, REJECT


def make_pack(result, final: dict[str, str] | None, out: Path,
              progress: Callable[[int, int], None] | None = None,
              cancel: Callable[[], bool] | None = None,
              labels: dict[str, str] | None = None) -> Path:
    """final: the photographer's changes in the app; labels: decisions taken from sorted folders
    (these win). Returns the pack folder."""
    from .second_ai import small_copies

    final, labels = final or {}, labels or {}
    root = Path(out) / f"{result.folder.name} training pack"
    (root / "photos").mkdir(parents=True, exist_ok=True)
    (root / "faces").mkdir(parents=True, exist_ok=True)
    paths = sorted(result.verdicts, key=lambda p: ((result.measurements.get(p) or {}).get("capture_time") or "", p))
    with (root / "labels.csv").open("w", newline="", encoding="utf-8") as fl, \
            (root / "measurements.jsonl").open("w", encoding="utf-8") as fm:
        w = csv.writer(fl)
        w.writerow(["id", "file", "photographer", "app", "changed", "app_reasons", "star", "tags"])
        for i, p in enumerate(paths, 1):
            if cancel and cancel():
                break
            v = result.verdicts[p]
            pid = f"{i:06d}"
            m = result.measurements.get(p) or {}
            who = labels.get(p) or final.get(p) or v.verdict
            try:
                imgs = small_copies(p, m)
                (root / "photos" / f"{pid}.jpg").write_bytes(imgs[0])
                if len(imgs) > 1:
                    (root / "faces" / f"{pid}.jpg").write_bytes(imgs[1])
            except Exception:
                continue          # unreadable: left out
            w.writerow([pid, Path(p).name, who, v.verdict, "yes" if who != v.verdict else "",
                        " | ".join(v.reasons), v.star or "", " | ".join(getattr(v, "tags", []) or [])])
            fm.write(json.dumps({"id": pid, "file": Path(p).name, **m}) + "\n")
            if progress:
                progress(i, len(paths))
    (root / "README.txt").write_text(
        f"PickPerfect training pack for {result.folder.name}\n"
        f"Made {_dt.datetime.now():%d %b %Y %H:%M}. {len(paths):,} photos.\n\n"
        "photographer = the photographer's own decision; app = what PickPerfect decided.\n"
        "Only small copies are here. The client's permission is needed before sharing.\n", encoding="utf-8")
    return root


def pack_from_sorted(kept: list[Path], rejected: list[Path], out: Path, name: str = "Sorted wedding",
                     progress: Callable[[int, int, str], None] | None = None) -> Path:
    """Folders the photographer already sorted: scan each and label by folder."""
    from .presets import get_preset
    from .scan import ScanResult, scan

    measurements, verdicts, errors, labels = {}, {}, {}, {}
    for folders, label in ((kept, KEEP), (rejected, REJECT)):
        for f in folders:
            r = scan(Path(f), get_preset("wedding"), recursive=True, progress=progress, use_style=False)
            measurements.update(r.measurements)
            errors.update(r.errors)
            for p, v in r.verdicts.items():
                verdicts[p] = v
                labels[p] = label
    res = ScanResult(Path(out) / name, measurements, verdicts, errors, 0.0, len(measurements))
    # verdicts above were judged folder by folder; judge again as one shoot, like a real cull
    from .decide import decide_all

    res.verdicts = decide_all(measurements, get_preset("wedding"))
    root = make_pack(res, None, Path(out), labels=labels)
    stats = benchmark(labels, res.verdicts)
    (root / "accuracy.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return root


def benchmark(pack_or_labels: dict[str, str], verdicts: dict) -> dict:
    """How often the app matched the photographer: match (Review counts as wrong),
    safe (Review counts as fine), and good photos the app rejected."""
    n = match = safe = lost = 0
    for p, who in pack_or_labels.items():
        v = verdicts.get(p)
        if v is None:
            continue
        n += 1
        app = v.verdict
        want_keep = who == KEEP
        app_keep = app == KEEP
        match += app_keep == want_keep and app != "review"
        safe += (app == "review") or (app_keep == want_keep)
        lost += want_keep and app == REJECT
    return {"photos": n, "match": match / max(n, 1), "safe": safe / max(n, 1), "good_rejected": lost}
