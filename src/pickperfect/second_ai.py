"""Second look by a bigger AI, for doubtful photos only.

Off by default. The photographer (or whoever sets up the laptop) adds a server
that speaks the common OpenAI-style chat API, for example Qwen running on a GPU
rented by the hour in India. Only small JPG copies leave the laptop: the whole
photo at 1024 px and one sheet of the main faces. Nothing else is sent.

Rules when answers come back:
  * focus and blinks are measured on the laptop at full size, where small JPGs
    hide blur: there the laptop's answer stands;
  * when the second AI agrees with the laptop's leaning, that answer is used;
  * any other disagreement goes to Review for the photographer.

The cost is shown before a run, and the run stops at the spending limit.
"""

from __future__ import annotations

import base64
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .decide import KEEP, REJECT, REVIEW, Verdict

SETTINGS_NAME = "second_ai.json"
SEND_LONG_SIDE = 1024
FACE_TILE = 256
MAX_FACES = 6

# the only answers the server may give: a photographer's reasons, fixed words
REASONS = {
    "good_moment": "Good moment: expressions and composition work",
    "eyes_closed": "Eyes closed or half closed",
    "bad_expression": "Awkward expression (mid-word, grimace)",
    "looking_away": "Main people looking away at the wrong moment",
    "stranger": "Not about the couple or family: passers-by or guests in transit",
    "blocked": "View blocked (a head, hand or object in front)",
    "dark": "Too dark to use",
    "overexposed": "Overexposed: skin or dress has no detail",
    "soft": "Soft or out of focus",
    "duplicate_weaker": "A weaker copy of a similar frame",
    "composition": "Bad framing: limbs or heads cut awkwardly",
    "other_reject": "Not a keeper",
}

PROMPT = (
    "You are a senior Indian wedding photographer culling a client's photos. Look at the photo "
    "(first image) and the sheet of its main faces (second image, if given). Decide if a professional "
    "would deliver it to the couple. Indian wedding context: rituals, family groups, stage photos and "
    "candid emotion matter; smoke from the homam and coloured stage lights are normal. "
    "Answer with JSON only: {\"keep\": true or false, \"reason\": one of [" + ", ".join(REASONS) +
    "], \"confidence\": a number 0 to 1}."
)


# ----------------------------------------------------------------- settings (the key is stored encrypted)


def _dir() -> Path:
    from .style import data_dir

    return data_dir()


@dataclass
class Settings:
    enabled: bool = False
    url: str = ""                     # e.g. https://my-server:8000/v1
    model: str = "Qwen3.8-27B"
    price_per_hour: float = 39.0      # rupees for the rented GPU
    photos_per_hour: int = 1800       # measured speed of that server
    limit: float = 500.0              # rupees per shoot: the run stops here
    key_blob: str = ""                # encrypted API key

    @property
    def ready(self) -> bool:
        return self.enabled and bool(self.url.strip())

    def cost(self, n: int) -> float:
        return round(n / max(self.photos_per_hour, 1) * self.price_per_hour, 2)

    def max_photos(self) -> int:
        return int(self.limit / max(self.price_per_hour, 1e-6) * self.photos_per_hour)


def _protect(data: bytes) -> str:
    if sys.platform == "win32":
        try:
            return "dpapi:" + base64.b64encode(_dpapi(data, True)).decode()
        except Exception:
            pass
    return "plain:" + base64.b64encode(data).decode()


def _unprotect(blob: str) -> bytes:
    kind, _, b = blob.partition(":")
    raw = base64.b64decode(b or "")
    return _dpapi(raw, False) if kind == "dpapi" else raw


def _dpapi(data: bytes, encrypt: bool) -> bytes:
    """Windows Data Protection: only this Windows user on this PC can read the key."""
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    src = BLOB(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char)))
    dst = BLOB()
    fn = ctypes.windll.crypt32.CryptProtectData if encrypt else ctypes.windll.crypt32.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, 0, ctypes.byref(dst)):
        raise OSError("Windows could not protect the key")
    try:
        return ctypes.string_at(dst.pbData, dst.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(dst.pbData)


def load_settings() -> Settings:
    try:
        d = json.loads((_dir() / SETTINGS_NAME).read_text(encoding="utf-8"))
        return Settings(**{k: v for k, v in d.items() if k in Settings.__dataclass_fields__})
    except (OSError, ValueError, TypeError):
        return Settings()


def save_settings(s: Settings, key: str | None = None) -> None:
    if key is not None:
        s.key_blob = _protect(key.encode()) if key else ""
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / SETTINGS_NAME).write_text(json.dumps(asdict(s), indent=1), encoding="utf-8")


def api_key(s: Settings) -> str:
    try:
        return _unprotect(s.key_blob).decode() if s.key_blob else ""
    except Exception:
        return ""


# ----------------------------------------------------------------- what is sent


def _jpeg(bgr, quality: int = 85) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("could not make the small JPG")
    return buf.tobytes()


def small_copies(path: str, m: dict) -> list[bytes]:
    """The whole photo at 1024 px and a sheet of up to 6 main faces."""
    import cv2
    import numpy as np

    from .imageio import load_for_analysis

    img = load_for_analysis(path).detail
    h, w = img.shape[:2]
    s = SEND_LONG_SIDE / max(h, w)
    whole = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    out = [_jpeg(whole)]
    faces = sorted(m.get("faces") or [], key=lambda f: -f.get("relative_size", 0))[:MAX_FACES]
    tiles = []
    for f in faces:
        x, y, fw, fh = f["box"]
        cx, cy, side = (x + fw / 2) * w, (y + fh / 2) * h, max(fw * w, fh * h) * 1.6
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        crop = img[y0:int(min(h, cy + side / 2)), x0:int(min(w, cx + side / 2))]
        if crop.size:
            tiles.append(cv2.resize(crop, (FACE_TILE, FACE_TILE), interpolation=cv2.INTER_AREA))
    if tiles:
        out.append(_jpeg(np.hstack(tiles), 88))
    return out


# ----------------------------------------------------------------- asking the server


@dataclass
class Answer:
    keep: bool
    reason: str
    confidence: float = 0.5
    raw: str = ""


def parse_answer(text: str) -> Answer:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("the second AI did not answer in the agreed form")
    d = json.loads(text[start:end + 1])
    reason = str(d.get("reason", "")).strip()
    if reason not in REASONS:
        reason = "good_moment" if d.get("keep") else "other_reject"
    return Answer(bool(d.get("keep")), reason, float(d.get("confidence", 0.5) or 0.5), text)


def ask(s: Settings, images: list[bytes], timeout: float = 90.0) -> Answer:
    content = [{"type": "text", "text": PROMPT}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
        for b in images]
    body = json.dumps({"model": s.model, "temperature": 0, "max_tokens": 120,
                       "messages": [{"role": "user", "content": content}]}).encode()
    url = s.url.rstrip("/") + ("/chat/completions" if not s.url.rstrip("/").endswith("/chat/completions") else "")
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    key = api_key(s)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
        d = json.loads(r.read().decode("utf-8"))
    return parse_answer(d["choices"][0]["message"]["content"] or "")


def test_connection(s: Settings) -> str:
    """A tiny request: says what is wrong in plain words, or "" when it works."""
    import numpy as np

    try:
        ask(s, [_jpeg(np.full((64, 64, 3), 128, np.uint8))], timeout=60)
        return ""
    except urllib.error.HTTPError as e:
        return {401: "The key was refused.", 403: "The key was refused.", 404: "The server address is wrong."}.get(
            e.code, f"The server answered with error {e.code}.")
    except urllib.error.URLError as e:
        return f"Could not reach the server ({e.reason})."
    except ValueError:
        return ""          # it answered: the format is checked on real photos
    except Exception as e:
        return f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------- merging the answer


LAPTOP_WINS = ("Missed focus", "Camera shake", "Soft", "Eyes closed", "Half-blink", "Blink")


def merge(v: Verdict, a: Answer) -> Verdict:
    """Apply the second AI's answer to a doubtful photo, by the rules above."""
    v.second_look = f"{'Keep' if a.keep else 'Reject'}: {REASONS[a.reason]} ({a.confidence:.0%} sure)"
    v.reasons = [r for r in v.reasons if not r.startswith("Needs AI check")]
    laptop_measured = any(r.startswith(LAPTOP_WINS) for r in v.reasons)
    if laptop_measured and v.verdict in (REJECT, REVIEW) and not a.keep:
        v.verdict = REJECT
    elif laptop_measured:
        v.verdict = REVIEW if a.keep else v.verdict   # laptop's measurement stands; a clash waits for the photographer
    else:
        leaning_keep = v.verdict == KEEP or (v.verdict == REVIEW and not v.reasons)
        if a.keep == leaning_keep or v.verdict == REVIEW:
            v.verdict = KEEP if a.keep else REJECT
        else:
            v.verdict = REVIEW
    v.reasons.append("Second AI: " + v.second_look)
    v.doubts = []
    v.confidence = round(max(v.confidence, min(0.95, a.confidence)), 2)
    v.stage = "Second look"
    return v


def needs_check(verdicts: dict[str, Verdict]) -> list[str]:
    return [p for p, v in verdicts.items() if v.doubts and not v.second_look]


def run(result, s: Settings, progress=None, cancel=None) -> tuple[int, float, list[str]]:
    """Ask about every doubtful photo, least sure first, up to the spending limit.
    Returns (photos checked, rupees spent (estimate), problems)."""
    todo = sorted(needs_check(result.verdicts), key=lambda p: result.verdicts[p].confidence)
    todo = todo[:s.max_photos()]
    problems, done, t0 = [], 0, time.monotonic()
    for i, p in enumerate(todo):
        if cancel and cancel():
            break
        try:
            a = ask(s, small_copies(p, result.measurements.get(p, {})))
            merge(result.verdicts[p], a)
            done += 1
        except Exception as e:
            problems.append(f"{Path(p).name}: {e}")
            if len(problems) >= 5 and done == 0:
                break               # the server is not working: stop instead of trying every photo
        if progress:
            progress(i + 1, len(todo))
    return done, s.cost(done), problems
