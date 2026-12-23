"""Scan a folder: load previews, measure, cache, decide, write results."""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import shutil
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import checks, clarity, embeddings, faces, subjects, xmp
from .decide import DUPLICATE, LABEL, RATING, REJECT, REVIEW, KEEP, Verdict, decide_all
from .imageio import is_supported, load_for_analysis
from .presets import Preset

ANALYSIS_VERSION = 18          # bump when measurements change, to refresh caches
WORK_DIR = ".pickperfect"           # per-shoot folder for cache, report and undo log
FOLDER_NAMES = {KEEP: "1_Keep", REVIEW: "2_Review", DUPLICATE: "3_Duplicates", REJECT: "4_Reject"}
OLD_FOLDER_NAMES = ("3_Reject",)      # earlier versions: still skipped and cleaned up


LINKS_DIR = "PickPerfect links"       # album / people folders of hard links (same files again)
SKIP_MARKERS = (".pickperfect-links", ".pickperfect-gallery")


def find_images(folder: Path, recursive: bool = False) -> list[Path]:
    skip = {FOLDER_NAMES[k] for k in FOLDER_NAMES} | set(OLD_FOLDER_NAMES) | {WORK_DIR, LINKS_DIR}
    if recursive:
        found: list[Path] = []
        for root, dirs, names in os.walk(folder):
            # never count the same photo twice: skip link folders and exported galleries
            dirs[:] = [d for d in dirs if d not in skip
                       and not any((Path(root) / d / mk).exists() for mk in SKIP_MARKERS)]
            found += [Path(root) / n for n in names]
        it: Iterable[Path] = found
    else:
        it = folder.iterdir()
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

    def refresh(self, p: Path) -> None:
        """The file changed only in its metadata: keep the analysis, update size and time."""
        st = p.stat()
        self.db.execute("UPDATE m SET size=?, mtime=? WHERE path=?", (st.st_size, st.st_mtime, str(p)))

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
    hang = os.environ.get("PICKPERFECT_TEST_FREEZE")   # tests only: pretend this file freezes the reader
    if hang and Path(path).name == hang:
        time.sleep(3600)
    oom = os.environ.get("PICKPERFECT_TEST_OOM_DIR")    # tests only: first try of each file runs out of memory
    if oom and not (Path(oom) / Path(path).name).exists():
        (Path(oom) / Path(path).name).write_text("x")
        raise MemoryError("bad allocation")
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
        res["blur"] = clarity.measure(img.bgr, res["faces"])     # also writes "blur" into each main face
        res["burnt"] = clarity.burnt_out(img.bgr, res["faces"])
    except faces_errors() as e:
        res["blur"] = None
        res["faces_error"] = res.get("faces_error") or f"{type(e).__name__}: {e}"
    try:
        found = subjects.detect(img.bgr)
        res["people"] = subjects.people_boxes(found)
        res["subject"] = subjects.main_subject(found, img.detail)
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
    from .imageio import read_camera

    res["camera"] = read_camera(Path(path))
    from .imageio import read_shooting_info

    res["shot"] = read_shooting_info(Path(path))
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
    warnings: list = field(default_factory=list)   # family coverage, stage line

    @property
    def complete(self) -> bool:
        return len(self.measurements) + len(self.errors) >= self.total

    def counts(self) -> dict[str, int]:
        c = {KEEP: 0, REVIEW: 0, DUPLICATE: 0, REJECT: 0}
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
    on_photo: Callable[[str, dict | None], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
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
        workers = workers or default_workers()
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
                if on_photo:
                    on_photo(key, measurements.get(key))
        else:
            ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            futs = {ex.submit(measure_one, str(p), tp(p)): str(p) for p in todo}
            pending = set(futs)
            last = time.monotonic()
            stopped = False
            low_mem: list[str] = []
            try:
                while pending:
                    if cancel and cancel():
                        stopped = True
                        break
                    finished, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    if not finished:
                        if time.monotonic() - last > STALL_SECONDS:
                            # nothing finished for minutes: a file froze a helper. Stop the
                            # helpers and do what is left one by one, each with a time limit.
                            retry += [futs[f] for f in pending]
                            pending = set()
                        continue
                    last = time.monotonic()
                    for f in finished:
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
                        if err and _low_memory(err):
                            low_mem.append(key)     # not the file's fault: try again with fewer helpers
                            continue
                        done += 1
                        _store(key, data, err, measurements, errors, cache)
                        if progress:
                            progress(done, len(files), key)
                        if on_photo:
                            on_photo(key, measurements.get(key))
            finally:
                _kill_pool(ex)   # never wait for a frozen helper, and Stop works at once
            if low_mem and not stopped:
                # one helper, loaded once, does these one after the other
                ex = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
                try:
                    futs1 = {ex.submit(measure_one, k, tp(Path(k))): k for k in low_mem}
                    pending1, last = set(futs1), time.monotonic()
                    while pending1:
                        if cancel and cancel():
                            stopped = True
                            break
                        fin, pending1 = wait(pending1, timeout=1.0, return_when=FIRST_COMPLETED)
                        if not fin:
                            if time.monotonic() - last > STALL_SECONDS:
                                retry += [futs1[f] for f in pending1]
                                pending1 = set()
                            continue
                        last = time.monotonic()
                        for f in fin:
                            key = futs1[f]
                            try:
                                data, err = f.result(), None
                            except BrokenProcessPool:
                                retry.append(key)
                                continue
                            except Exception as e:
                                data, err = None, f"{type(e).__name__}: {e}"
                            done += 1
                            _store(key, data, err, measurements, errors, cache)
                            if progress:
                                progress(done, len(files), key)
                            if on_photo:
                                on_photo(key, measurements.get(key))
                finally:
                    _kill_pool(ex)
            for key in ([] if stopped else retry):
                if cancel and cancel():
                    break
                data, err = _isolated(key, tp(Path(key)), cancel=cancel)
                done += 1
                _store(key, data, err, measurements, errors, cache)
                if progress:
                    progress(done, len(files), key)
                if on_photo:
                    on_photo(key, measurements.get(key))
    cache.close()

    style_model = reason_model = None
    if use_style:
        from .reasons import ReasonModel
        from .style import StyleModel

        style_model = StyleModel.load()
        reason_model = ReasonModel.load()
    verdicts = decide_all(measurements, preset, style_model, reason_model, on_stage=on_stage,
                          key_identities=load_key_people(folder))
    warnings: list[str] = []
    if preset.key == "wedding":
        try:
            from .extras import coverage_warnings

            warnings = coverage_warnings(measurements, verdicts)
        except Exception:
            warnings = []
    return ScanResult(folder, measurements, verdicts, errors, time.perf_counter() - t0, len(files), warnings)


KEY_PEOPLE = "key_people.json"


def load_key_people(folder: Path) -> list[str]:
    """Faces the photographer tapped as the main people (bride, groom, family)."""
    try:
        import json as _json

        return list(_json.loads((Path(folder) / WORK_DIR / KEY_PEOPLE).read_text(encoding="utf-8")).get("faces", []))
    except (OSError, ValueError):
        return []


def save_key_people(folder: Path, identities: list[str], names: list[str] | None = None) -> None:
    import json as _json

    d = Path(folder) / WORK_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / KEY_PEOPLE).write_text(_json.dumps({"faces": identities, "names": names or []}), encoding="utf-8")


WORKER_GB = 2.0              # memory one helper needs with all the AI models loaded (measured ~1.8 GB)
KEEP_FREE_GB = 2.0           # left for Windows and other apps
MAX_WORKERS = 6              # more helpers only fight over the same GPU and disk


def available_memory_gb() -> float | None:
    """Free memory right now (RAM the system can give us), or None if unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 2**30
            return None
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        return None
    return None


def default_workers() -> int:
    """How many helpers to run: limited by free memory first, then CPU cores.
    Each helper loads its own copy of the AI models."""
    by_cpu = max(1, (os.cpu_count() or 2) - 1)
    mem = available_memory_gb()
    by_mem = max(1, int((mem - KEEP_FREE_GB) // WORKER_GB)) if mem is not None else 2
    return max(1, min(by_cpu, by_mem, MAX_WORKERS))


def _low_memory(err: str | None) -> bool:
    e = (err or "").lower()
    return "memory" in e or "bad_alloc" in e or "bad allocation" in e


STALL_SECONDS = 300          # no photo finished for this long: a helper is frozen
ISOLATED_SECONDS = 300       # time limit for one photo retried on its own (includes loading the AI)


def _kill_pool(ex: ProcessPoolExecutor) -> None:
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.join(5)
        except Exception:
            pass


def _isolated_main(q, path: str, thumb: str | None) -> None:
    try:
        q.put(("ok", measure_one(path, thumb)))
    except Exception as e:
        q.put(("err", f"{type(e).__name__}: {e}"))


def _isolated(path: str, thumb: str | None, timeout: float | None = None,
              cancel: Callable[[], bool] | None = None):
    """Measure one file in its own process, with a time limit, so a file that
    crashes or freezes the RAW reader only loses that file."""
    import queue as _queue

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_isolated_main, args=(q, path, thumb), daemon=True)
    proc.start()
    deadline = time.monotonic() + (timeout or ISOLATED_SECONDS)
    try:
        while True:
            try:
                kind, value = q.get(timeout=1.0)
                return (value, None) if kind == "ok" else (None, value)
            except _queue.Empty:
                pass
            if cancel and cancel():
                return None, "Stopped."
            if not proc.is_alive():
                return None, "This file crashed the RAW reader; it may be damaged."
            if time.monotonic() > deadline:
                return None, "This file took too long to read; it may be damaged."
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(5)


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
    """RAW: a small .xmp sidecar next to the photo (the RAW is never touched).
    JPG: inside the file's own XMP block, because Lightroom ignores sidecars
    for JPGs (the picture data is copied unchanged)."""
    n = 0
    cache = Cache(result.folder)
    try:
        for path in result.verdicts:
            v = final_verdict(result, path, overrides)
            star = bool(getattr(result.verdicts[path], "star", None)) and v != REJECT
            p = Path(path)
            if p.suffix.lower() in xmp.JPEG_EXTS:
                xmp.write_jpeg_rating(p, RATING[v], LABEL[v], star)
                cache.refresh(p)   # same picture: keep its analysis
                for sc in xmp.sidecar_paths(p, "both"):
                    if sc.exists():   # a sidecar someone already made stays in step
                        xmp.write_rating(p, RATING[v], LABEL[v], "lightroom" if sc == p.with_suffix(".xmp") else "darktable",
                                         star)
            else:
                xmp.write_rating(p, RATING[v], LABEL[v], style, star)
            n += 1
    finally:
        cache.close()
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


class MoveLog:
    """Undo log for every file PickPerfect moves, renames or links.

    One line per step, written and flushed before the next step, so undo still
    works if the PC stops half way. (Older versions wrote moves.json.)
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.file = self.folder / WORK_DIR / "moves.jsonl"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.file, "a", encoding="utf-8")
        self._start: dict[str, str] = {}     # where a file is now -> where it was before this run
        self._links: list[str] = []
        self._n = 0

    def _write(self, item: list[str]) -> None:
        self._fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._n += 1
        if self._n % 50 == 0:
            os.fsync(self._fh.fileno())

    def move(self, src: Path, dest: Path) -> None:
        self._write([str(src), str(dest)])        # logged first: a crash mid-move is still undoable
        shutil.move(str(src), str(dest))          # same drive: a rename, no copy, no extra space
        self._start[str(dest)] = self._start.pop(str(src), str(src))

    def link(self, dest: Path) -> None:
        self._write(["link", str(dest)])
        self._links.append(str(dest))

    def mkdir(self, d: Path) -> None:
        missing = []
        while not d.exists():
            missing.append(d)
            d = d.parent
        for m in reversed(missing):     # each new folder logged, so undo removes them all
            m.mkdir()
            self._write(["dir", str(m)])

    @property
    def mapping(self) -> dict[str, str]:
        """old path -> new path for every file moved in this run."""
        return {start: now for now, start in self._start.items() if start != now}

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()


def read_log(folder: Path) -> list[list[str]]:
    work = Path(folder) / WORK_DIR
    items: list[list[str]] = []
    old = work / "moves.json"
    if old.exists():
        try:
            items += json.loads(old.read_text())
        except ValueError:
            pass
    new = work / "moves.jsonl"
    if new.exists():
        for line in new.read_text(encoding="utf-8").splitlines():
            try:
                items.append(json.loads(line))
            except ValueError:
                pass   # a line cut short by a crash
    return items


def has_moves(folder: Path | str) -> bool:
    return bool(read_log(Path(folder)))


def free_stem(dest_dir: Path, src: Path, stem: str) -> str:
    """stem, or stem_1, stem_2... so no file already there is ever overwritten.
    The photo and its sidecars always get the same new name."""
    group = [src] + _companions(src)
    cand, k = stem, 1
    while any((dest_dir / (cand + f.name[len(src.stem):])).exists()
              and (dest_dir / (cand + f.name[len(src.stem):])) != f for f in group):
        cand, k = f"{stem}_{k}", k + 1
    return cand


def move_with_sidecars(log: MoveLog, src: Path, dest_dir: Path, stem: str) -> Path:
    group = [src] + _companions(src)
    stem = free_stem(dest_dir, src, stem)
    for f in group:
        log.move(f, dest_dir / (stem + f.name[len(src.stem):]))
    return dest_dir / (stem + src.suffix)


def apply_folders(result: ScanResult, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Move photos into 1_Keep / 2_Review / 3_Reject. Nothing is deleted.

    Every move is logged so `undo` can put everything back. Returns old path ->
    new path, and points `result` at the new paths.
    """
    log = MoveLog(result.folder)
    try:
        for path in sorted(result.verdicts):
            src = Path(path)
            if not src.exists():
                continue
            dest_dir = src.parent / FOLDER_NAMES[final_verdict(result, path, overrides)]
            log.mkdir(dest_dir)
            # same name already there (two cards both had IMG_0001): a new name, never skipped or overwritten
            move_with_sidecars(log, src, dest_dir, src.stem)
    finally:
        log.close()
        mapping = log.mapping
        remap_paths(result.folder, mapping)
        remap_result(result, mapping)
    return mapping


def drop_link(p: Path) -> bool:
    """Remove a hard link PickPerfect made, but only while the photo still has
    another name on disk: the last copy of a photo is never removed."""
    try:
        if p.is_file() and not p.is_symlink() and p.stat().st_nlink > 1:
            p.unlink()
            return True
    except OSError:
        pass
    return False


def undo_folders(folder: Path | str) -> int:
    """Put every photo back where it was before sorting and arranging, and
    remove the link folders. Works through the log newest first."""
    folder = Path(folder).resolve()
    items = read_log(folder)
    if not items:
        return 0
    n = 0
    back: list[tuple[str, str]] = []
    for it in reversed(items):
        if it[0] == "link":
            drop_link(Path(it[1]))
        elif it[0] == "dir":
            d = Path(it[1])
            (d / ".pickperfect-links").unlink(missing_ok=True)
            try:
                d.rmdir()   # only if empty: never removes anything the photographer added
            except OSError:
                pass
        else:
            src, dest = it
            if Path(dest).exists() and not Path(src).exists():
                Path(src).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(dest, src)
                back.append((dest, src))
                n += 1
    for name in list(FOLDER_NAMES.values()) + list(OLD_FOLDER_NAMES):
        for d in folder.rglob(name):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    for f in ("moves.json", "moves.jsonl"):
        (folder / WORK_DIR / f).unlink(missing_ok=True)
    remap_paths(folder, compose_moves(back))
    return n


def compose_moves(pairs) -> dict[str, str]:
    """A list of moves (a->b, then b->c...) as one mapping first -> last."""
    start: dict[str, str] = {}
    for a, b in pairs:
        start[b] = start.pop(a, a)
    return {s: now for now, s in start.items() if s != now}


def remap_paths(folder: Path | str, mapping: dict[str, str]) -> None:
    """Photos were renamed or moved: carry their analysis, thumbnails and the
    photographer's own decisions over to the new paths, so nothing is analysed
    twice and no decision is lost."""
    if not mapping:
        return
    folder = Path(folder)
    db_file = folder / WORK_DIR / "cache.db"
    if db_file.exists():
        db = sqlite3.connect(db_file)
        try:
            for old, new in mapping.items():
                db.execute("DELETE FROM m WHERE path=?", (new,))
                db.execute("UPDATE m SET path=? WHERE path=?", (new, old))
            db.commit()
        finally:
            db.close()
    for old, new in mapping.items():
        t_old, t_new = thumb_path(folder, old), thumb_path(folder, new)
        if t_old.exists() and not t_new.exists():
            try:
                os.replace(t_old, t_new)
            except OSError:
                pass
    from . import overrides

    ov = overrides.load(folder)
    if any(k in mapping for k in ov):
        overrides.save(folder, {mapping.get(k, k): v for k, v in ov.items()})


def remap_result(result: "ScanResult", mapping: dict[str, str]) -> None:
    """Point an open result at the photos' new paths (after sorting or arranging)."""
    if not mapping:
        return
    for d in (result.measurements, result.verdicts, result.errors):
        moved = {k: d.pop(k) for k in [k for k in d if k in mapping]}
        for k, v in moved.items():
            d[mapping[k]] = v
