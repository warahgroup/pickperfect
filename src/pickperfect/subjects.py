"""Main subject when there is no clear face: a bird, a dog, a car, a person
seen from behind. RF-DETR finds it; we judge focus on it, not on the frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from .checks import sharpness_in_region

INPUT = 560
MIN_SCORE = 0.5
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

COCO = {
    1: 'person',
    2: 'bicycle',
    3: 'car',
    4: 'motorcycle',
    5: 'airplane',
    6: 'bus',
    7: 'train',
    8: 'truck',
    9: 'boat',
    10: 'traffic light',
    11: 'fire hydrant',
    13: 'stop sign',
    14: 'parking meter',
    15: 'bench',
    16: 'bird',
    17: 'cat',
    18: 'dog',
    19: 'horse',
    20: 'sheep',
    21: 'cow',
    22: 'elephant',
    23: 'bear',
    24: 'zebra',
    25: 'giraffe',
    27: 'backpack',
    28: 'umbrella',
    31: 'handbag',
    32: 'tie',
    33: 'suitcase',
    34: 'frisbee',
    35: 'skis',
    36: 'snowboard',
    37: 'sports ball',
    38: 'kite',
    39: 'baseball bat',
    40: 'baseball glove',
    41: 'skateboard',
    42: 'surfboard',
    43: 'tennis racket',
    44: 'bottle',
    46: 'wine glass',
    47: 'cup',
    48: 'fork',
    49: 'knife',
    50: 'spoon',
    51: 'bowl',
    52: 'banana',
    53: 'apple',
    54: 'sandwich',
    55: 'orange',
    56: 'broccoli',
    57: 'carrot',
    58: 'hot dog',
    59: 'pizza',
    60: 'donut',
    61: 'cake',
    62: 'chair',
    63: 'couch',
    64: 'potted plant',
    65: 'bed',
    67: 'dining table',
    70: 'toilet',
    72: 'tv',
    73: 'laptop',
    74: 'mouse',
    75: 'remote',
    76: 'keyboard',
    77: 'cell phone',
    78: 'microwave',
    79: 'oven',
    80: 'toaster',
    81: 'sink',
    82: 'refrigerator',
    84: 'book',
    85: 'clock',
    86: 'vase',
    87: 'scissors',
    88: 'teddy bear',
    89: 'hair drier',
    90: 'toothbrush'
}

# What can be "the subject" of a photo
SUBJECT_CLASSES = {
    "person", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "car", "motorcycle", "bicycle", "airplane", "bus", "train", "truck", "boat", "sports ball",
}


class _M:
    sess = None


def detect(bgr: np.ndarray) -> list[dict]:
    from .embeddings import _open

    if _M.sess is None:
        _M.sess = _open("rfdetr_base.onnx")
    rgb = cv2.cvtColor(cv2.resize(bgr, (INPUT, INPUT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
    boxes, logits = _M.sess.run(None, {"pixel_values": x})
    p = 1.0 / (1.0 + np.exp(-logits[0]))
    score, cls = p.max(axis=1), p.argmax(axis=1)
    out = []
    for i in np.argsort(score)[::-1]:
        if score[i] < MIN_SCORE:
            break
        label = COCO.get(int(cls[i]))
        if label not in SUBJECT_CLASSES:
            continue
        cx, cy, w, h = (float(v) for v in boxes[0][i])
        out.append({"label": label, "score": round(float(score[i]), 3),
                    "box": [max(cx - w / 2, 0.0), max(cy - h / 2, 0.0), min(w, 1.0), min(h, 1.0)]})
    return out


def people_boxes(found: list[dict]) -> list[list[float]]:
    """Where the people are, faces seen or not, largest first."""
    boxes = [[round(v, 3) for v in d["box"]] for d in found if d["label"] == "person"]
    return sorted(boxes, key=lambda b: -b[2] * b[3])[:20]


def main_subject(found: list[dict], detail: np.ndarray) -> dict | None:
    """The most prominent of the subjects found (size x confidence, favouring the centre)."""
    if not found:
        return None

    def weight(d):
        x, y, w, h = d["box"]
        centre = 1.0 - min(abs(x + w / 2 - 0.5) + abs(y + h / 2 - 0.5), 1.0) * 0.5
        return d["score"] * (w * h) ** 0.5 * centre

    best = max(found, key=weight)
    H, W = detail.shape[:2]
    x, y, w, h = best["box"]
    box = (int(x * W), int(y * H), max(int(w * W), 1), max(int(h * H), 1))
    best["sharpness"] = round(sharpness_in_region(detail, box), 4)
    best["count"] = len(found)
    return best
