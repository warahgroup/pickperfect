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
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from . import checks, embeddings, faces, subjects, xmp
from .decide import LABEL, RATING, REJECT, REVIEW, KEEP, Verdict, decide_all
from .imageio import is_supported, load_for_analysis
from .presets import Preset

ANALYSIS_VERSION = 9           # bump when measurements change, to refresh caches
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


THUMB_SIZE = 640


def thumb_path(folder: Path, image: Path | str) -> Path:
    import hashlib

    return Path(folder) / WORK_DIR / "thumbs" / (hashlib.sha1(str(image).encode("utf-8")).hexdigest() + ".jpg")


def _save_thumb(bgr, dest: Path) -> None:
    import cv2

    h, w = bgr.shape[:2]
    s = THUMB_SIZE / max(h, w)
    small = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(buf.tobytes())


def _worker_streams() -> None:
    # Worker processes of a windowed .exe have no console either.
    import sys

    if sys.stdout is None or sys.stderr is None:
        f = open(os.devnull, "w")
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f


def measure_one(path: str, thumb: str | None = None) -> dict:
    """Runs in a worker process. Returns a plain dict so it pickles cheaply."""
    _worker_streams()
    t0 = time.perf_counter()
    img = load_for_analysis(path)
    if thumb:
        _save_thumb(img.bgr, Path(thumb))
    t1 = time.perf_counter()
    res = checks.analyze(img.bgr).as_dict()
    t2 = time.perf_counter()
    try:
        res.update(faces.analyze_faces(img.bgr, img.detail).as_dict())
        res["faces_error"] = None
    except faces_errors() as e:  # face step failing must not lose the photo
        res["faces"] = []
        res["faces_error"] = f"{type(e).__name__}: {e}"
    try:
        res["subject"] = subjects.main_subject(img.bgr, img.detail)
    except faces_errors() as e:
        res["subject"] = None
        res["faces_error"] = res.get("faces_error") or f"{type(e).__name__}: {e}"
    res["faces_s"] = round(time.perf_counter() - t2, 3)
    t3 = time.perf_counter()
    res["phash"] = embeddings.phash(img.bgr)
    try:
        res["embedding"] = embeddings.pack(embeddings.embed(img.bgr))
        res["siglip"] = embeddings.pack(embeddings.siglip_embed(img.bgr))
        res["embedding_error"] = None
    except faces_errors() as e:
        res["embedding"] = res.get("embedding")
        res["siglip"] = None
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
    total: int = 0

    @property
    def complete(self) -> bool:
        return len(self.measurements) + len(self.errors) >= self.total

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
    cancel: Callable[[], bool] | None = None,
    thumbnails: bool = False,
    use_style: bool = True,
) -> ScanResult:
    """Analyse every photo in a folder. Results are cached as they arrive, so a
    cancelled or crashed run continues where it stopped next time."""
    folder = Path(folder).resolve()
    t0 = time.perf_counter()
    files = find_images(folder, recursive)
    cache = Cache(folder)
    measurements: dict[str, dict] = {}
    errors: dict[str, str] = {}
    todo = []
    for p in files:
        hit = cache.get(p)
        if hit is not None and thumbnails and not thumb_path(folder, p).exists():
            hit = None
        if hit is not None:
            measurements[str(p)] = hit
        else:
            todo.append(p)
    done = len(measurements)
    if progress:
        progress(done, len(files), "cached")

    if todo:
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        tp = (lambda p: str(thumb_path(folder, p))) if thumbnails else (lambda p: None)
        retry: list[str] = []
        if workers == 1:
            for p in todo:
                if cancel and cancel():
                    break
                key = str(p)
                data, err = _safe(measure_one, key, tp(p))
                done += 1
                _store(key, data, err, measurements, errors, cache)
                if progress:
                    progress(done, len(files), key)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                futs = {ex.submit(measure_one, str(p), tp(p)): str(p) for p in todo}
                for f in as_completed(futs):
                    if cancel and cancel():
                        for other in futs:
                            other.cancel()
                        break
                    key = futs[f]
                    try:
                        data, err = f.result(), None
                    except BrokenProcessPool:
                        # A file crashed a worker (rare, inside LibRaw). Every
                        # pending job fails with it; retry them one by one below.
                        retry.append(key)
                        continue
                    except Exception as e:  # a broken file must not stop the shoot
                        data, err = None, f"{type(e).__name__}: {e}"
                    done += 1
                    _store(key, data, err, measurements, errors, cache)
                    if progress:
                        progress(done, len(files), key)
            for key in retry:
                if cancel and cancel():
                    break
                data, err = _isolated(key, tp(Path(key)))
                done += 1
                _store(key, data, err, measurements, errors, cache)
                if progress:
                    progress(done, len(files), key)
    cache.close()

    style_model = reason_model = None
    if use_style:
        from .reasons import ReasonModel
        from .style import StyleModel

        style_model = StyleModel.load()
        reason_model = ReasonModel.load()
    verdicts = decide_all(measurements, preset, style_model, reason_model)
    return ScanResult(folder, measurements, verdicts, errors, time.perf_counter() - t0, len(files))


def _isolated(path: str, thumb: str | None):
    """Measure one file in its own process so a crash only loses that file."""
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as ex:
            return ex.submit(measure_one, path, thumb).result(timeout=300), None
    except BrokenProcessPool:
        return None, "This file crashed the RAW reader; it may be damaged."
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _safe(fn, *args):
    try:
        return fn(*args), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def friendly_error(err: str) -> str:
    """Plain words for the photographer; the technical text stays in the report."""
    e = err.lower()
    if "libraw" in e and ("unsupported" in e or "file format" in e):
        return "This file could not be opened: it may be damaged, or made by a camera that is not supported yet."
    if "libraw" in e or "input/output" in e or "data error" in e or "truncat" in e or "cannot identify" in e:
        return "The file is damaged or incomplete (for example an interrupted copy from the card)."
    if "permission" in e or "access is denied" in e:
        return "Windows did not allow reading this file (permission denied)."
    if "no such file" in e or "filenotfound" in e:
        return "The file was moved or deleted during the scan."
    if "memory" in e:
        return "The PC ran out of memory on this file."
    return "This file could not be read."


def _store(key, data, err, measurements, errors, cache):
    if err:
        errors[key] = f"{friendly_error(err)} [{err}]"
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


def final_verdict(result: ScanResult, path: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and path in overrides:
        return overrides[path]
    return result.verdicts[path].verdict


def apply_xmp(result: ScanResult, style: str = "lightroom", overrides: dict[str, str] | None = None) -> int:
    n = 0
    for path in result.verdicts:
        v = final_verdict(result, path, overrides)
        xmp.write_rating(Path(path), RATING[v], LABEL[v], style)
        n += 1
    return n


def _companions(p: Path) -> list[Path]:
    """Sidecars and the JPEG twin that travel with a photo when it is moved."""
    out = []
    for c in [p.with_suffix(".xmp"), p.with_name(p.name + ".xmp"),
              p.with_suffix(".jpg"), p.with_suffix(".JPG"), p.with_suffix(".jpeg")]:
        if c == p or not c.exists():
            continue
        # Windows ignores case, so IMG.jpg and IMG.JPG can be the same file: list it once
        if any(os.path.samefile(c, o) for o in out + [p]):
            continue
        out.append(c)
    return out


def apply_folders(result: ScanResult, overrides: dict[str, str] | None = None) -> Path:
    """Move photos into 1_Keep / 2_Review / 3_Reject. Nothing is deleted.

    Every move is logged so `undo` can put everything back.
    """
    log = result.folder / WORK_DIR / "moves.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    moves: list[list[str]] = json.loads(log.read_text()) if log.exists() else []

    def save_log():   # written as it goes, so undo works even if the PC stops half way
        tmp = log.with_suffix(".tmp")
        tmp.write_text(json.dumps(moves, indent=0))
        os.replace(tmp, log)

    try:
        for n, path in enumerate(sorted(result.verdicts)):
            src = Path(path)
            if not src.exists():
                continue
            dest_dir = src.parent / FOLDER_NAMES[final_verdict(result, path, overrides)]
            dest_dir.mkdir(exist_ok=True)
            group = [src] + _companions(src)
            # same name already in the folder (e.g. two cards both had IMG_0001): give this photo
            # and its sidecars a new name together, never skip it and never overwrite
            stem, k = src.stem, 1
            while any((dest_dir / (stem + f.name[len(src.stem):])).exists() for f in group):
                stem, k = f"{src.stem}_{k}", k + 1
            for f in group:
                dest = dest_dir / (stem + f.name[len(src.stem):])
                shutil.move(str(f), str(dest))   # a rename on the same drive: no copy, no extra space
                moves.append([str(f), str(dest)])
            if n % 50 == 0:
                save_log()
    finally:
        save_log()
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
