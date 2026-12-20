"""Scan a folder: load previews, measure, cache, decide, write results."""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import shutil
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from . import checks, embeddings, faces, xmp
from .decide import LABEL, RATING, REJECT, REVIEW, KEEP, Verdict, decide_all
from .imageio import is_supported, load_for_analysis
from .presets import Preset

ANALYSIS_VERSION = 6           # bump when measurements change, to refresh caches
WORK_DIR = ".pickperfect"           # per-shoot folder for cache, report and undo log
FOLDER_NAMES = {KEEP: "1_Keep", REVIEW: "2_Review", REJECT: "3_Reject"}


def find_images(folder: Path, recursive: bool = False) -> list[Path]:
    it: Iterable[Path] = folder.rglob("*") if recursive else folder.iterdir()
    skip = {FOLDER_NAMES[k] for k in FOLDER_NAMES} | {WORK_DIR}
    files = [p for p in it if p.is_file() and is_supported(p) and not (set(p.relative_to(folder).parts[:-1]) & skip)]
    # When a RAW and a JPEG share a name (RAW+JPEG shooting), judge the RAW.
    raw_stems = {(p.parent, p.stem.lower()) for p in files if not p.suffix.lower() in {".jpg", ".jpeg"}}
    files = [p for p in files if not (p.suffix.lower() in {".jpg", ".jpeg"} and (p.parent, p.stem.lower()) in raw_stems)]
    return sorted(files)


class Cache:
    def __init__(self, folder: Path):
        d = folder / WORK_DIR
        d.mkdir(exist_ok=True)
        self.db = sqlite3.connect(d / "cache.db")
        self.db.execute("PRAGMA journal_mode=WAL")
        self._pending = 0
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS m (path TEXT PRIMARY KEY, size INT, mtime REAL, ver INT, data TEXT)"
        )

    def get(self, p: Path) -> dict | None:
        st = p.stat()
        row = self.db.execute("SELECT size, mtime, ver, data FROM m WHERE path=?", (str(p),)).fetchone()
        if row and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-3 and row[2] == ANALYSIS_VERSION:
            return json.loads(row[3])
        return None

    def put(self, p: Path, data: dict) -> None:
        st = p.stat()
        self.db.execute(
            "INSERT OR REPLACE INTO m VALUES (?,?,?,?,?)",
            (str(p), st.st_size, st.st_mtime, ANALYSIS_VERSION, json.dumps(data)),
        )
        self._pending += 1
        if self._pending >= 25:  # save often so a stopped run resumes where it left off
            self.db.commit()
            self._pending = 0

    def close(self) -> None:
        self.db.commit()
        self.db.close()


def measure_one(path: str) -> dict:
    """Runs in a worker process. Returns a plain dict so it pickles cheaply."""
    t0 = time.perf_counter()
    img = load_for_analysis(path)
    t1 = time.perf_counter()
    res = checks.analyze(img.bgr).as_dict()
    t2 = time.perf_counter()
    try:
        res.update(faces.analyze_faces(img.bgr, img.detail).as_dict())
        res["faces_error"] = None
    except faces_errors() as e:  # face step failing must not lose the photo
        res["faces"] = []
        res["faces_error"] = f"{type(e).__name__}: {e}"
    res["faces_s"] = round(time.perf_counter() - t2, 3)
    t3 = time.perf_counter()
    res["phash"] = embeddings.phash(img.bgr)
    try:
        res["embedding"] = embeddings.pack(embeddings.embed(img.bgr))
        res["embedding_error"] = None
    except faces_errors() as e:
        res["embedding"] = None
        res["embedding_error"] = f"{type(e).__name__}: {e}"
    res["embed_s"] = round(time.perf_counter() - t3, 3)
    res["preview_source"] = img.source
    res["capture_time"] = img.capture_time.isoformat() if img.capture_time else None
    res["load_s"] = round(t1 - t0, 3)
    res["analyze_s"] = round(t2 - t1, 3)
    return res


def faces_errors() -> tuple[type[BaseException], ...]:
    from .models import ModelMissing

    errs: list[type[BaseException]] = [ModelMissing, RuntimeError, ValueError, OSError, cv2_error()]
    try:
        from onnxruntime.capi.onnxruntime_pybind11_state import Fail, InvalidArgument

        errs += [Fail, InvalidArgument]
    except ImportError:
        pass
    return tuple(errs)


def cv2_error() -> type[BaseException]:
    import cv2

    return cv2.error


@dataclass
class ScanResult:
    folder: Path
    measurements: dict[str, dict]
    verdicts: dict[str, Verdict]
    errors: dict[str, str]
    seconds: float

    def counts(self) -> dict[str, int]:
        c = {KEEP: 0, REVIEW: 0, REJECT: 0}
        for v in self.verdicts.values():
            c[v.verdict] += 1
        return c


def scan(
    folder: Path | str,
    preset: Preset,
    recursive: bool = False,
    workers: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> ScanResult:
    folder = Path(folder).resolve()
    t0 = time.perf_counter()
    files = find_images(folder, recursive)
    cache = Cache(folder)
    measurements: dict[str, dict] = {}
    errors: dict[str, str] = {}
    todo = []
    for p in files:
        hit = cache.get(p)
        if hit is not None:
            measurements[str(p)] = hit
        else:
            todo.append(p)
    done = len(measurements)
    if progress:
        progress(done, len(files), "cached")

    if todo:
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        if workers == 1:
            results = ((str(p), _safe(measure_one, str(p))) for p in todo)
            for key, (data, err) in results:
                done += 1
                _store(key, data, err, measurements, errors, cache)
                if progress:
                    progress(done, len(files), key)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                futs = {ex.submit(measure_one, str(p)): str(p) for p in todo}
                for f in as_completed(futs):
                    key = futs[f]
                    try:
                        data, err = f.result(), None
                    except Exception as e:  # a broken file must not stop the shoot
                        data, err = None, f"{type(e).__name__}: {e}"
                    done += 1
                    _store(key, data, err, measurements, errors, cache)
                    if progress:
                        progress(done, len(files), key)
    cache.close()

    verdicts = decide_all(measurements, preset)
    return ScanResult(folder, measurements, verdicts, errors, time.perf_counter() - t0)


def _safe(fn, arg):
    try:
        return fn(arg), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _store(key, data, err, measurements, errors, cache):
    if err:
        errors[key] = err
    else:
        measurements[key] = data
        cache.put(Path(key), data)


def write_report(result: ScanResult) -> Path:
    out = result.folder / WORK_DIR / "report.csv"
    cols = ["file", "verdict", "reasons", "group", "group_size", "best_in_group", "score", "sharpness", "sharpness_global", "blur_anisotropy",
            "highlights_clipped", "shadows_clipped", "mean_luma", "noise", "preview_source", "capture_time"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for path in sorted(result.verdicts):
            m, v = result.measurements[path], result.verdicts[path]
            w.writerow([Path(path).name, v.verdict, "; ".join(v.reasons), v.group, v.group_size,
                        v.best_in_group, v.score] + [m.get(c) for c in cols[7:]])
        for path, err in sorted(result.errors.items()):
            w.writerow([Path(path).name, "error", err] + [""] * (len(cols) - 3))
    return out


def apply_xmp(result: ScanResult, style: str = "lightroom") -> int:
    n = 0
    for path, v in result.verdicts.items():
        xmp.write_rating(Path(path), RATING[v.verdict], LABEL[v.verdict], style)
        n += 1
    return n


def _companions(p: Path) -> list[Path]:
    """Sidecars and the JPEG twin that travel with a photo when it is moved."""
    out = []
    for c in [p.with_suffix(".xmp"), p.with_name(p.name + ".xmp"),
              p.with_suffix(".jpg"), p.with_suffix(".JPG"), p.with_suffix(".jpeg")]:
        if c != p and c.exists() and c not in out:
            out.append(c)
    return out


def apply_folders(result: ScanResult) -> Path:
    """Move photos into 1_Keep / 2_Review / 3_Reject. Nothing is deleted.

    Every move is logged so `undo` can put everything back.
    """
    log = result.folder / WORK_DIR / "moves.json"
    moves: list[list[str]] = json.loads(log.read_text()) if log.exists() else []
    for path, v in sorted(result.verdicts.items()):
        src = Path(path)
        dest_dir = src.parent / FOLDER_NAMES[v.verdict]
        dest_dir.mkdir(exist_ok=True)
        for f in [src] + _companions(src):
            dest = dest_dir / f.name
            if dest.exists():
                continue
            shutil.move(str(f), str(dest))
            moves.append([str(f), str(dest)])
    log.write_text(json.dumps(moves, indent=0))
    return log


def undo_folders(folder: Path | str) -> int:
    folder = Path(folder).resolve()
    log = folder / WORK_DIR / "moves.json"
    if not log.exists():
        return 0
    moves = json.loads(log.read_text())
    n = 0
    for src, dest in reversed(moves):
        if Path(dest).exists() and not Path(src).exists():
            shutil.move(dest, src)
            n += 1
    for name in FOLDER_NAMES.values():
        for d in folder.rglob(name):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    log.unlink()
    return n
