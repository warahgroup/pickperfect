"""Your reasons for rejecting photos, learned during Teach me.

During Teach me, PickPerfect explains each rejected example itself when it can
(blur, closed eyes, soft face, exposure, duplicate). When it cannot, it asks
the photographer why, with quick answers or their own words. Each reason then
becomes a check used in normal culls, with no questions asked:

- With enough examples, a small classifier per reason (SigLIP 2 features).
- With only a few, the reason's words are compared with the photo (SigLIP 2
  understands text and images in the same space), with a threshold set so
  that the photographer's kept photos rarely trigger it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .embeddings import unpack

# Quick answers shown as buttons. The prompts describe the reason to SigLIP 2.
QUICK_REASONS: dict[str, tuple[str, list[str]]] = {
    "expression": ("Bad expression", ["a person with an awkward facial expression",
                                       "a person caught mid-blink or mid-word with a strange face"]),
    "looking_away": ("Looking away", ["a person looking away from the camera", "a person turned away"]),
    "pose": ("Bad pose", ["a person in an awkward unflattering pose", "awkward body posture"]),
    "blocking": ("Something blocking", ["a person or object blocking the view in front of the camera",
                                        "a guest's head blocking the subject"]),
    "framing": ("Bad framing / cut off", ["a badly framed photo with the head or feet cut off",
                                          "a tilted crooked badly composed photo"]),
    "background": ("Distracting background", ["a messy distracting background", "clutter behind the subject"]),
    "no_moment": ("Boring / no moment", ["a boring photo where nothing is happening", "an empty plain scene"]),
    "blur": ("Blurry / shaky", ["a blurry out of focus photo", "a photo with motion blur from camera shake"]),
    "eyes": ("Eyes closed", ["a person with closed eyes", "a person blinking"]),
    "exposure": ("Too dark / too bright", ["a very dark underexposed photo", "an overexposed washed out photo"]),
    "duplicate": ("Duplicate", []),
}

MIN_FOR_CLASSIFIER = 12
CLASSIFIER_HIT = 0.85          # flag for review
CLASSIFIER_REJECT = 0.95       # sure enough to reject (with enough examples)
MIN_FOR_REJECT = 30
ZERO_SHOT_KEEP_PERCENTILE = 97.0   # threshold above 97% of kept photos


def reason_label(key: str) -> str:
    if key in QUICK_REASONS:
        return QUICK_REASONS[key][0]
    return key.split(":", 1)[1] if key.startswith("custom:") else key


def custom_key(text: str) -> str:
    return "custom:" + " ".join(text.strip().split())[:80]


# ----------------------------------------------------------------- explaining examples


def auto_reason(m: dict) -> str | None:
    """What the app can already see in a rejected example, if anything."""
    from .decide import FACE_ABS_REJECT, _face_focus, _main_faces

    if m.get("sharpness", 1) < 0.15 or m.get("blur_anisotropy", 0) >= 0.7:
        return "blur"
    main = [f for _, f in _main_faces(m)]
    if any(f.get("eyes_closed") for f in main):
        return "eyes"
    if any(_face_focus(f) < FACE_ABS_REJECT for f in main):
        return "blur"
    subj = m.get("subject")
    if subj and not main and subj.get("sharpness", 1) < 0.10:
        return "blur"
    if m.get("highlights_clipped", 0) > 0.08 or (m.get("mean_luma", 128) < 22 and m.get("shadows_clipped", 0) > 0.3):
        return "exposure"
    return None


def pick_questions(rejects: dict[str, dict], keeps: dict[str, dict], style_model=None, limit: int = 40) -> list[str]:
    """Rejected examples the app cannot explain, most puzzling first (the ones
    that look most like your keeps). Duplicates of a kept photo are explained
    as duplicates and not asked about."""
    from .embeddings import hamming
    from .style import features

    keep_embs = [unpack(m["embedding"]) for m in keeps.values() if m.get("embedding")]
    keep_mat = np.stack(keep_embs) if keep_embs else None
    unexplained = []
    for path, m in rejects.items():
        if auto_reason(m):
            continue
        if keep_mat is not None and m.get("embedding"):
            if float((keep_mat @ unpack(m["embedding"])).max()) >= 0.90:
                continue  # a near-copy of a kept photo: a duplicate
        unexplained.append(path)
    if style_model is not None:
        def puzzle(p):
            f = features(rejects[p])
            return float(style_model.p_keep(f[None])[0]) if f is not None else 0.5
        unexplained.sort(key=puzzle, reverse=True)
    return unexplained[:limit]


# ----------------------------------------------------------------- models


@dataclass
class ReasonCheck:
    key: str
    prototype: np.ndarray                 # text embedding of the reason's words
    threshold: float                      # zero-shot cosine threshold
    w: np.ndarray | None = None           # classifier, when there are enough examples
    b: float = 0.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    examples: int = 0
    ex: np.ndarray | None = None          # the example photos themselves, when few
    ex_threshold: float = 1.0

    def score(self, emb: np.ndarray) -> tuple[float, str]:
        """(strength 0..1, how) for one photo's SigLIP embedding."""
        if self.w is not None:
            z = float(((emb - self.mean) / self.std) @ self.w + self.b)
            return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), "classifier"
        if self.ex is not None and len(self.ex) and float((self.ex @ emb).max()) >= self.ex_threshold:
            return 1.0, "examples"
        if self.threshold < 1.0 and float(self.prototype @ emb) >= self.threshold:
            return 1.0, "words"
        return 0.0, "words"


@dataclass
class ReasonModel:
    checks: list[ReasonCheck] = field(default_factory=list)

    def explain(self, m: dict) -> list[tuple[str, float, str]]:
        if not m.get("siglip") or not self.checks:
            return []
        emb = unpack(m["siglip"])
        out = []
        for c in self.checks:
            s, how = c.score(emb)
            if s >= (CLASSIFIER_HIT if how == "classifier" else 1.0):
                out.append((c.key, s, how))
        return out

    def summary(self) -> dict[str, int]:
        return {c.key: c.examples for c in self.checks}

    def save(self, path=None):
        from .style import data_dir

        path = path or data_dir() / "reasons.npz"
        arrays, meta = {}, []
        for i, c in enumerate(self.checks):
            arrays[f"p{i}"] = c.prototype
            if c.w is not None:
                arrays[f"w{i}"], arrays[f"m{i}"], arrays[f"s{i}"] = c.w, c.mean, c.std
            if c.ex is not None:
                arrays[f"e{i}"] = c.ex
            meta.append({"key": c.key, "threshold": c.threshold, "b": c.b, "examples": c.examples,
                         "classifier": c.w is not None, "ex_threshold": c.ex_threshold,
                         "has_ex": c.ex is not None})
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, meta=json.dumps(meta), **arrays)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path=None) -> "ReasonModel | None":
        from .style import data_dir

        path = path or data_dir() / "reasons.npz"
        if not path.exists():
            return None
        try:
            d = np.load(path, allow_pickle=False)
            checks = []
            for i, mt in enumerate(json.loads(str(d["meta"]))):
                c = ReasonCheck(mt["key"], d[f"p{i}"], mt["threshold"], examples=mt["examples"], b=mt["b"])
                if mt["classifier"]:
                    c.w, c.mean, c.std = d[f"w{i}"], d[f"m{i}"], d[f"s{i}"]
                if mt.get("has_ex"):
                    c.ex, c.ex_threshold = d[f"e{i}"], mt["ex_threshold"]
                checks.append(c)
            return cls(checks)
        except (OSError, ValueError, KeyError):
            return None


def train_reasons(answers: dict[str, list[str]], rejects: dict[str, dict], keeps: dict[str, dict]) -> ReasonModel:
    """answers: reason key -> rejected photo paths given that reason.

    Every threshold is set from your kept photos, so a reason rarely fires on
    the kind of photo you keep. A check that would not catch even one of its
    own examples is dropped.
    """
    from .embeddings import siglip_text_embed
    from .style import _fit

    keep_list = [unpack(m["siglip"]) for m in keeps.values() if m.get("siglip")]
    keep_embs = np.stack(keep_list) if keep_list else None
    checks = []
    for key, paths in answers.items():
        if key == "duplicate" or not paths:
            continue
        pos_list = [unpack(rejects[p]["siglip"]) for p in paths if rejects.get(p, {}).get("siglip")]
        pos = np.stack(pos_list) if pos_list else None
        if key in QUICK_REASONS:
            prompts = QUICK_REASONS[key][1]
        else:
            prompts = [reason_label(key), "a photo where " + reason_label(key)]
        proto = siglip_text_embed(prompts).mean(axis=0)
        proto = (proto / (np.linalg.norm(proto) + 1e-8)).astype(np.float32)
        c = ReasonCheck(key, proto, 1.0, examples=len(paths))
        if keep_embs is None or len(keep_embs) < 5:
            checks.append(c)   # nothing to calibrate against: kept but inactive
            continue
        thr = float(np.percentile(keep_embs @ proto, ZERO_SHOT_KEEP_PERCENTILE))
        if pos is None or float((pos @ proto).max()) >= thr:
            c.threshold = thr
        if pos is not None and len(pos) >= MIN_FOR_CLASSIFIER and len(keep_embs) >= MIN_FOR_CLASSIFIER:
            x = np.concatenate([pos, keep_embs])
            y = np.concatenate([np.ones(len(pos)), np.zeros(len(keep_embs))])
            mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
            w, b = _fit((x - mean) / std, y, l2=10.0)
            c.w, c.b, c.mean, c.std = w, b, mean.astype(np.float32), std.astype(np.float32)
        elif pos is not None:
            # few examples: a photo very like one of them counts
            nearest_keep = (keep_embs @ pos.T).max(axis=1)
            c.ex = pos.astype(np.float32)
            c.ex_threshold = max(float(np.percentile(nearest_keep, 99.0)), 0.80)
        checks.append(c)
    return ReasonModel(checks)
