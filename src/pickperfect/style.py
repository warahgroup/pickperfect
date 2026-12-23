"""Learn the photographer's taste ("Teach me") from photos they kept and rejected.

Each photo becomes a feature vector: its SigLIP 2 embedding plus the
technical measurements (sharpness, faces, eyes, exposure). A small logistic
regression, written in NumPy so nothing extra ships, learns keep vs reject.
20% of the photos are held back to report honestly how often it agrees.

Everything stays on the PC: training data and the model live in
%LOCALAPPDATA%\\PickPerfect (or ~/.pickperfect elsewhere).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .embeddings import unpack
from .imageio import is_supported

MIN_PER_SIDE = 30           # below this the app refuses to train
GOOD_PER_SIDE = 500


def data_dir() -> Path:
    """The active photographer's folder (see profiles.py), or the shared one before any profile exists."""
    try:
        from .profiles import active_dir

        d = active_dir()
        if d is not None:
            return d
    except Exception:
        pass
    base = os.environ.get("PICKPERFECT_DATA")
    if base:
        d = Path(base)
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PickPerfect"
    else:
        d = Path.home() / ".pickperfect"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_file() -> Path:
    return data_dir() / "style_model.npz"


# ----------------------------------------------------------------- features


TECH_KEYS = ["sharpness", "sharpness_global", "blur_anisotropy", "highlights_clipped", "shadows_clipped"]


def features(m: dict) -> np.ndarray | None:
    if not m.get("siglip"):
        return None
    emb = unpack(m["siglip"])
    faces = m.get("faces") or []
    main = [f for f in faces if f.get("relative_size", 0) >= 0.3]
    tech = [float(m.get(k) or 0.0) for k in TECH_KEYS]
    tech += [
        float(m.get("mean_luma", 128)) / 255.0,
        float(len(faces) > 0),
        float(any(f.get("eyes_closed") for f in main)),
        float(any(f.get("one_eye_closed") for f in main)),
        float(np.mean([f.get("smile") or 0 for f in main])) if main else 0.0,
        float(np.mean([(f.get("eye_sharpness") or f.get("face_sharpness") or 0) for f in main])) if main else 0.0,
    ]
    return np.concatenate([emb, np.asarray(tech, np.float32)])


# ----------------------------------------------------------------- model


@dataclass
class StyleModel:
    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray
    info: dict

    def p_keep(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path: Path | None = None) -> Path:
        path = path or model_file()
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, w=self.w, b=self.b, mean=self.mean, std=self.std, info=json.dumps(self.info))
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "StyleModel | None":
        path = path or model_file()
        if not path.exists():
            return None
        try:
            d = np.load(path, allow_pickle=False)
            return cls(d["w"], float(d["b"]), d["mean"], d["std"], json.loads(str(d["info"])))
        except (OSError, ValueError, KeyError):
            return None


def _fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 400) -> tuple[np.ndarray, float]:
    """Class-balanced L2 logistic regression by gradient descent with momentum."""
    n, d = x.shape
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
    w = np.zeros(d, np.float64)
    b = 0.0
    vw, vb = np.zeros_like(w), 0.0
    lr = 0.5
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30, 30)))
        g = (p - y) * sw
        gw = x.T @ g / n + l2 * w / n
        gb = g.mean()
        vw = 0.9 * vw + gw
        vb = 0.9 * vb + gb
        w -= lr * vw
        b -= lr * vb
    return w.astype(np.float32), float(b)


def train(x: np.ndarray, y: np.ndarray, seed: int = 0) -> StyleModel:
    if (y == 1).sum() < MIN_PER_SIDE or (y == 0).sum() < MIN_PER_SIDE:
        raise ValueError(f"Need at least {MIN_PER_SIDE} kept and {MIN_PER_SIDE} rejected photos to learn your style.")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(len(y) * 0.8)
    tr, te = idx[:cut], idx[cut:]
    mean = x[tr].mean(axis=0)
    std = x[tr].std(axis=0) + 1e-6
    xs = (x - mean) / std
    # pick the regularisation on the held-back part, then refit on everything
    best = None
    for l2 in (0.3, 1.0, 3.0, 10.0, 30.0):
        w, b = _fit(xs[tr], y[tr], l2)
        p = 1.0 / (1.0 + np.exp(-(xs[te] @ w + b)))
        acc = float(((p >= 0.5) == (y[te] == 1)).mean())
        bal = float(np.mean([((p >= 0.5) == (y[te] == 1))[y[te] == c].mean() for c in (0, 1) if (y[te] == c).any()]))
        if best is None or bal > best[0]:
            best = (bal, acc, l2)
    bal, acc, l2 = best
    full_mean, full_std = x.mean(axis=0), x.std(axis=0) + 1e-6
    w, b = _fit((x - full_mean) / full_std, y, l2)
    info = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "kept": int((y == 1).sum()),
        "rejected": int((y == 0).sum()),
        "holdout": int(len(te)),
        "holdout_accuracy": round(acc, 3),
        "holdout_balanced_accuracy": round(bal, 3),
        "l2": l2,
    }
    return StyleModel(w, b, full_mean.astype(np.float32), full_std.astype(np.float32), info)


# ----------------------------------------------------------------- teach me


class TeachStore:
    """Features of every photo used for teaching, keyed by path, so adding a
    folder later does not re-analyse what is already known."""

    def __init__(self):
        self.db = sqlite3.connect(data_dir() / "teach.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS t (path TEXT PRIMARY KEY, label INT, size INT, mtime REAL, m TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (path TEXT PRIMARY KEY, reason TEXT)")

    def set_answer(self, path: str, reason: str | None) -> None:
        if reason:
            self.db.execute("INSERT OR REPLACE INTO answers VALUES (?,?)", (path, reason))
        else:
            self.db.execute("DELETE FROM answers WHERE path=?", (path,))

    def answers(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT path, reason FROM answers"))

    def split(self) -> tuple[dict[str, dict], dict[str, dict]]:
        keeps, rejects = {}, {}
        for path, label, m in self.all():
            (keeps if label == 1 else rejects)[path] = m
        return keeps, rejects

    def known(self, p: Path) -> bool:
        st = p.stat()
        row = self.db.execute("SELECT size, mtime FROM t WHERE path=?", (str(p),)).fetchone()
        return bool(row and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-3)

    def put(self, p: Path, label: int, m: dict) -> None:
        st = p.stat()
        self.db.execute("INSERT OR REPLACE INTO t VALUES (?,?,?,?,?)", (str(p), label, st.st_size, st.st_mtime, json.dumps(m)))

    def relabel(self, p: Path, label: int) -> None:
        self.db.execute("UPDATE t SET label=? WHERE path=?", (label, str(p)))

    def all(self) -> Iterable[tuple[str, int, dict]]:
        for path, label, m in self.db.execute("SELECT path, label, m FROM t"):
            yield path, label, json.loads(m)

    def counts(self) -> tuple[int, int]:
        k = self.db.execute("SELECT COUNT(*) FROM t WHERE label=1").fetchone()[0]
        r = self.db.execute("SELECT COUNT(*) FROM t WHERE label=0").fetchone()[0]
        return k, r

    def reset(self) -> None:
        self.db.execute("DELETE FROM t")
        self.db.execute("DELETE FROM answers")
        self.db.commit()

    def commit(self) -> None:
        self.db.commit()

    def close(self) -> None:
        self.db.commit()
        self.db.close()


def _files(folders: list[Path]) -> list[Path]:
    out = []
    for f in folders:
        out += [p for p in Path(f).rglob("*") if p.is_file() and is_supported(p) and ".pickperfect" not in p.parts]
    return sorted(set(out))


def teach(
    kept: list[Path],
    rejected: list[Path],
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    workers: int | None = None,
) -> StyleModel:
    """Analyse the example folders, then train and save the style model."""
    analyse_examples(kept, rejected, progress, cancel, workers)
    return train_from_store()


def analyse_examples(
    kept: list[Path],
    rejected: list[Path],
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    workers: int | None = None,
) -> tuple[int, int]:
    """Step 1 of Teach me: measure every example photo (cached between runs)."""
    import multiprocessing

    from .scan import measure_one

    store = TeachStore()
    jobs = [(p, 1) for p in _files(kept)] + [(p, 0) for p in _files(rejected)]
    todo = []
    for p, label in jobs:
        if store.known(p):
            store.relabel(p, label)
        else:
            todo.append((p, label))
    done = len(jobs) - len(todo)
    if progress:
        progress(done, len(jobs))
    from .scan import default_workers

    workers = workers or default_workers()   # by free memory: each helper loads the AI models
    labels = {str(p): label for p, label in todo}
    if todo:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {ex.submit(measure_one, str(p)): str(p) for p, _ in todo}
            for f in as_completed(futs):
                if cancel and cancel():
                    for o in futs:
                        o.cancel()
                    break
                key = futs[f]
                try:
                    m = f.result()
                    store.put(Path(key), labels[key], m)
                except Exception:
                    pass  # unreadable examples are simply skipped
                done += 1
                if done % 25 == 0:
                    store.commit()
                if progress:
                    progress(done, len(jobs))
    counts = store.counts()
    store.close()
    return counts


def questions(limit: int = 40) -> list[str]:
    """Step 2: rejected examples the app cannot explain by itself."""
    from .reasons import pick_questions

    store = TeachStore()
    keeps, rejects = store.split()
    answered = store.answers()
    store.close()
    todo = {p: m for p, m in rejects.items() if p not in answered}
    return pick_questions(todo, keeps, StyleModel.load(), limit)


def save_answer(path: str, reason: str | None) -> None:
    store = TeachStore()
    store.set_answer(path, reason)
    store.close()


def train_all() -> tuple[StyleModel, "object"]:
    """Step 3: train the style model and the per-reason checks."""
    from .reasons import auto_reason, train_reasons

    model = train_from_store()
    store = TeachStore()
    keeps, rejects = store.split()
    by_reason: dict[str, list[str]] = {}
    for path, reason in store.answers().items():
        if reason and reason != "skip":
            by_reason.setdefault(reason, []).append(path)
    for path, m in rejects.items():   # what the app explained itself also teaches the reason checks
        r = auto_reason(m)
        if r and path not in store.answers():
            by_reason.setdefault(r, []).append(path)
    store.close()
    # technical reasons are already checked precisely; only learn the "taste" reasons
    taste = {k: v for k, v in by_reason.items() if k not in ("blur", "eyes", "exposure", "duplicate")}
    rm = train_reasons(taste, rejects, keeps)
    rm.save()
    model.info["reasons"] = {c.key: c.examples for c in rm.checks}
    model.save()
    return model, rm


def train_from_store(store: TeachStore | None = None) -> StyleModel:
    own = store is None
    store = store or TeachStore()
    xs, ys = [], []
    for _, label, m in store.all():
        f = features(m)
        if f is not None:
            xs.append(f)
            ys.append(label)
    if own:
        store.close()
    if not xs:
        raise ValueError("No usable example photos were found in those folders.")
    model = train(np.stack(xs), np.asarray(ys, np.float64))
    model.save()
    return model


def learn_from_overrides(folder: Path, measurements: dict[str, dict], overrides: dict[str, str]) -> int:
    """Add the photographer's own decisions from a shoot as teaching examples."""
    store = TeachStore()
    n = 0
    for path, verdict in overrides.items():
        if verdict == "review" or path not in measurements or not Path(path).exists():
            continue
        store.put(Path(path), 1 if verdict == "keep" else 0, measurements[path])
        n += 1
    store.close()
    return n
