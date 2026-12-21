"""Where the AI model files live, and how they are checked.

Models are not stored in git. `python tools/fetch_models.py` downloads them
once (developers, CI, the installer build); the installed app ships them inside
its folder and never goes online.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    licence: str


MODELS: dict[str, ModelFile] = {
    m.name: m
    for m in [
        ModelFile(
            "yunet.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            "MIT (OpenCV Zoo)",
        ),
        ModelFile(
            "face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            "Apache 2.0 (Google MediaPipe)",
        ),
        ModelFile(
            "dinov2_small.onnx",
            "https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx",
            "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
            "Apache 2.0 (Meta DINOv2, ONNX export by onnx-community)",
        ),
        ModelFile(
            "siglip2_vision.onnx",
            "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/vision_model.onnx",
            "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad",
            "Apache 2.0 (Google SigLIP 2, ONNX export by onnx-community)",
        ),
        ModelFile(
            "retinaface_r50.onnx",
            "https://huggingface.co/nakamura196/retinaface-r50-onnx/resolve/b4181a5aca26d7ccf0e236c7c6d9acf5d9c78f2b/retinaface_r50.onnx",
            "ea3f7d12894980d52d3fd7f3f5cab463d48e9cfbcc06f40616bdeeab3e3f31d1",
            "MIT (biubug6/Pytorch_Retinaface ResNet-50, ONNX export by nakamura196)",
        ),
        ModelFile(
            "rfdetr_base.onnx",
            "https://huggingface.co/onnx-community/rfdetr_base-ONNX/resolve/7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f/onnx/model.onnx",
            "48b9502c04be895713efc0579c8904e69a97b3e03413a2f5aab1bdecda7e36ff",
            "Apache 2.0 (Roboflow RF-DETR base, ONNX export by onnx-community)",
        ),
        ModelFile(
            "siglip2_text_int8.onnx",
            "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/text_model_int8.onnx",
            "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
            "Apache 2.0 (Google SigLIP 2 text encoder, ONNX export by onnx-community)",
        ),
        ModelFile(
            "siglip2_tokenizer.json",
            "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/tokenizer.json",
            "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
            "Apache 2.0 (Gemma tokenizer as used by SigLIP 2)",
        ),
        ModelFile(
            "sface.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
            "Apache 2.0 (OpenCV Zoo SFace face recognition)",
        ),
    ]
}


class ModelMissing(RuntimeError):
    pass


def models_dir() -> Path:
    env = os.environ.get("PICKPERFECT_MODELS")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):  # PyInstaller build
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "models"
    return Path(__file__).resolve().parents[2] / "models"


def model_path(name: str) -> Path:
    p = models_dir() / name
    if not p.is_file():
        raise ModelMissing(f"Model file {name} is missing from {p.parent}. Run: python tools/fetch_models.py")
    return p


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all() -> dict[str, str]:
    """name -> 'ok' | 'missing' | 'corrupt'"""
    out = {}
    for name, m in MODELS.items():
        p = models_dir() / name
        if not p.is_file():
            out[name] = "missing"
        else:
            out[name] = "ok" if sha256_of(p) == m.sha256 else "corrupt"
    return out
