"""Teach me by sorting: the photographer sorts a bulk, unsorted folder inside the
app (Keep, or Reject with a quick reason) and the app learns while they work.

After about 100 photos the app starts guessing first and shows how often its
guess matches the photographer ("matches you 84% of the last 50"). Every answer
is saved at once in the Teach me store, so nothing is lost if the app closes.
"""

from __future__ import annotations

import datetime as _dt
import json
from collections import deque
from pathlib import Path

import numpy as np

from .decide import KEEP, REJECT
from .style import MIN_PER_SIDE as _STYLE_MIN, StyleModel, TeachStore, data_dir, features, train

GUESS_AFTER = 100           # answers before the app starts guessing
RETRAIN_EVERY = 20
MIN_PER_SIDE = 10
WINDOW = 50                 # match % over the last 50 guesses


class SortSession:
    def __init__(self, measurements: dict[str, dict], verdicts: dict | None = None):
        self.m = measurements
        self.verdicts = verdicts or {}
        self.store = TeachStore()
        self.model: StyleModel | None = None
        self.answers = 0
        self.since_train = 0
        self.recent: deque[bool] = deque(maxlen=WINDOW)
        self.matched = self.guessed = 0

    # --------------------------------------------------------------- guessing

    def ready_to_guess(self) -> bool:
        return self.answers >= GUESS_AFTER and self.model is not None

    def guess(self, path: str) -> tuple[str, float] | None:
        """(keep | reject, how sure) or None before enough answers."""
        if not self.ready_to_guess():
            return None
        v = self.verdicts.get(path)
        if v is not None and v.verdict == REJECT and getattr(v, "strong_reject", False):
            return REJECT, 0.9               # a clear technical fault
        f = features(self.m.get(path, {}))
        if f is None:
            return None
        p = float(self.model.p_keep(f[None])[0])
        return (KEEP, p) if p >= 0.5 else (REJECT, 1 - p)

    def match_rate(self) -> float | None:
        return (sum(self.recent) / len(self.recent)) if len(self.recent) >= 10 else None

    # --------------------------------------------------------------- answers

    def answer(self, path: str, keep: bool, reason: str | None = None) -> None:
        g = self.guess(path)
        if g is not None:
            hit = (g[0] == KEEP) == keep
            self.recent.append(hit)
            self.guessed += 1
            self.matched += hit
        m = self.m.get(path)
        if m is None:
            return
        self.store.put(Path(path), 1 if keep else 0, m)
        self.store.set_answer(path, None if keep else (reason or None))
        self.store.commit()
        self.answers += 1
        self.since_train += 1
        if self.since_train >= RETRAIN_EVERY or (self.model is None and self.answers >= GUESS_AFTER):
            self.retrain()
        self._log(path, keep, reason, g)

    def retrain(self) -> bool:
        xs, ys = [], []
        for _, label, m in self.store.all():
            f = features(m)
            if f is not None:
                xs.append(f)
                ys.append(label)
        self.since_train = 0
        need = max(MIN_PER_SIDE, _STYLE_MIN)
        if sum(ys) < need or len(ys) - sum(ys) < need:
            return False
        self.model = train(np.stack(xs), np.asarray(ys, np.float64))
        return True

    def _log(self, path, keep, reason, guess) -> None:
        row = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "photo": path, "keep": keep,
               "reason": reason, "guess": guess[0] if guess else None}
        try:
            with (data_dir() / "accuracy.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def close(self) -> None:
        self.store.close()


def accuracy_summary() -> dict:
    """For the accuracy page: how often the app's first guess matched the photographer."""
    rows = []
    try:
        for line in (data_dir() / "accuracy.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    g = [r for r in rows if r.get("guess")]
    hits = [(r["guess"] == KEEP) == bool(r["keep"]) for r in g]
    last = hits[-200:]
    return {"answers": len(rows), "guessed": len(g), "match": (sum(hits) / len(hits)) if hits else None,
            "match_recent": (sum(last) / len(last)) if last else None}
