"""Image fingerprints for finding duplicates and bursts.

- pHash: 64-bit perceptual hash, catches exact and near-exact copies.
- DINOv2-small: a 384-number description of what is in the picture. Two
  frames of the same moment score close to 1.0, different scenes far lower.

ONNX Runtime uses the graphics card through DirectML on Windows when there
is one, and the processor otherwise.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from .models import model_path

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
SHORT_SIDE = 224            # multiple of the 14 px patch size
MAX_LONG_SIDE = 336


def phash(bgr: np.ndarray) -> str:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    bits = (d > np.median(d[1:].ravel() if d.size > 1 else d)).ravel()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


class _Session:
    sess = None
    provider = None
    siglip = None


def providers() -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    order = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in available] or ["CPUExecutionProvider"]


def _open(name: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    path = str(model_path(name))
    for prov in (providers(), ["CPUExecutionProvider"]):
        try:
            return ort.InferenceSession(path, opts, providers=prov)
        except Exception:
            if prov == ["CPUExecutionProvider"]:
                raise


def _session():
    if _Session.sess is None:
        _Session.sess = _open("dinov2_small.onnx")
        _Session.provider = _Session.sess.get_providers()[0]
    return _Session.sess


def siglip_embed(bgr: np.ndarray) -> np.ndarray:
    """SigLIP 2 image embedding (768 numbers): what the photo looks like and
    feels like. Feeds the "learn my style" model."""
    if _Session.siglip is None:
        _Session.siglip = _open("siglip2_vision.onnx")
    rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    out = _Session.siglip.run(["pooler_output"], {"pixel_values": x})[0][0].astype(np.float32)
    return out / (np.linalg.norm(out) + 1e-8)


def _prep(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = SHORT_SIDE / min(h, w)
    nh, nw = round(h * s / 14) * 14, round(w * s / 14) * 14
    nh, nw = min(max(nh, 14), MAX_LONG_SIDE), min(max(nw, 14), MAX_LONG_SIDE)
    rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None]


def embed(bgr: np.ndarray) -> np.ndarray:
    """L2-normalised DINOv2 descriptor (CLS token + mean of patch tokens)."""
    out = _session().run(None, {"pixel_values": _prep(bgr)})[0][0]
    v = np.concatenate([out[0], out[1:].mean(axis=0)]).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def pack(v: np.ndarray) -> str:
    return base64.b64encode(v.astype(np.float16).tobytes()).decode("ascii")


def unpack(s: str) -> np.ndarray:
    v = np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


class _Text:
    sess = None
    tok = None


def siglip_text_embed(texts: list[str]) -> np.ndarray:
    """SigLIP 2 text embeddings, in the same space as siglip_embed, so a
    photographer's own words ("groom looking away") can be compared with
    photos. Only needed while teaching."""
    if not texts:
        return np.zeros((0, 768), np.float32)
    if _Text.sess is None:
        from tokenizers import Tokenizer

        _Text.tok = Tokenizer.from_file(str(model_path("siglip2_tokenizer.json")))
        _Text.sess = _open("siglip2_text_int8.onnx")
    tok = _Text.tok
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    rows = []
    for t in texts:
        ids = [i for i in tok.encode(t.lower().strip(), add_special_tokens=True).ids if i != pad]
        if not ids or ids[-1] != eos:
            ids.append(eos)
        ids = ids[:64]
        rows.append(ids + [pad] * (64 - len(ids)))
    out = _Text.sess.run(["pooler_output"], {"input_ids": np.array(rows, np.int64)})[0].astype(np.float32)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
