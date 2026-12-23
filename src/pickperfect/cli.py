"""Command line: pickperfect scan <folder> [options]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .presets import PRESETS, STRICTNESS, get_preset
from .scan import apply_folders, apply_xmp, scan, undo_folders, write_report


def _progress(done: int, total: int, name: str) -> None:
    if total:
        sys.stderr.write(f"\r  {done}/{total} photos analysed")
        sys.stderr.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pickperfect", description="Offline photo culling: finds blurry, shaky and badly exposed shots.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="analyse a folder of photos")
    s.add_argument("folder", type=Path)
    s.add_argument("--shoot", choices=list(PRESETS), default="general", help="type of shoot")
    s.add_argument("--strictness", choices=list(STRICTNESS), default="normal")
    s.add_argument("--output", choices=["xmp", "folders", "report"], default="xmp",
                   help="xmp: star ratings + colour labels in sidecars (default); folders: move into 1_Keep/2_Review/3_Reject; report: only write the CSV")
    s.add_argument("--xmp-style", choices=["lightroom", "darktable", "both"], default="lightroom")
    s.add_argument("--recursive", action="store_true", help="include sub-folders")
    s.add_argument("--workers", type=int, default=None)

    u = sub.add_parser("undo", help="move photos back after --output folders")
    u.add_argument("folder", type=Path)

    t = sub.add_parser("trainpack", help="turn a photographer's sorted wedding into a small training pack")
    t.add_argument("--kept", type=Path, nargs="+", required=True, help="folder(s) of photos the photographer kept")
    t.add_argument("--rejected", type=Path, nargs="+", required=True, help="folder(s) they rejected")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--name", default="Sorted wedding")

    a = ap.parse_args(argv)
    if a.cmd == "trainpack":
        from .trainpack import pack_from_sorted

        root = pack_from_sorted(a.kept, a.rejected, a.out, a.name, progress=_progress)
        sys.stderr.write("\n")
        print(f"Training pack: {root}")
        import json as _json

        st = _json.loads((root / "accuracy.json").read_text())
        print(f"Matched the photographer: {st['match']:.0%}   safe (Review counted as fine): {st['safe']:.0%}   "
              f"good photos rejected: {st['good_rejected']} of {st['photos']} photos")
        return 0
    if a.cmd == "undo":
        n = undo_folders(a.folder)
        print(f"Moved {n} files back.")
        return 0

    if not a.folder.is_dir():
        ap.error(f"not a folder: {a.folder}")
    preset = get_preset(a.shoot, a.strictness)
    print(f"Scanning {a.folder}  (shoot: {preset.label}, strictness: {a.strictness})")
    res = scan(a.folder, preset, recursive=a.recursive, workers=a.workers, progress=_progress)
    sys.stderr.write("\n")
    report = write_report(res)
    if a.output == "xmp":
        apply_xmp(res, a.xmp_style)
    elif a.output == "folders":
        apply_folders(res)

    c = res.counts()
    total = sum(c.values())
    print(f"Done in {res.seconds:.1f} s: {total} photos")
    print(f"  Keep:   {c['keep']}")
    print(f"  Review: {c['review']}")
    print(f"  Reject: {c['reject']}")
    if res.errors:
        print(f"  Could not read: {len(res.errors)} (see report)")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
