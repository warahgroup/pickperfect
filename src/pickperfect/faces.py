"""Faces: where they are, whether eyes are open, whether the face is in focus.

Pipeline per photo
1. YuNet finds faces on the 2048 px analysis image (fast mode; RetinaFace R50
   plugs in behind the same FaceDetector interface for "Maximum" mode).
2. Each face is cut out of the 4096 px detail image with a margin.
3. MediaPipe Face Landmarker reads that crop and gives blink and smile scores
   (blendshapes) plus eye landmarks. For the larger faces eyes.py then looks at
   both eyes to tell a blink from looking down or laughing.
4. Sharpness is measured on the face and on each eye in the detail image.
5. Faces big enough get an identity code (SFace), used to group photos by
   person when arranging a shoot. It never leaves the PC.

Both models are loaded once per worker process and reused.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import eyes
from .checks import sharpness_in_region
from .models import model_path

MIN_FACE_PX = 24            # faces smaller than this on the analysis image are ignored
DETECT_SCORE = 0.75
CROP_MARGIN = 0.45          # extra space around a face box for the landmarker
LANDMARK_SIZE = 384         # face crops are resized to this for MediaPipe
BLINK_CLOSED = 0.55         # blendshape score above which an eye counts as closed (faces too small for eyes.py)
EYES_SHUT = 0.75            # eyes.py score above which both eyes are surely shut (0 to this: probably)
EYES_MAX_FACES = 6          # the largest faces get the learned eye check

IDENTITY_MIN_PX = 40        # faces narrower than this in the detail image get no identity code
# 5-point template SFace was trained with (eyes, nose tip, mouth corners), 112 x 112
_ID_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

# MediaPipe face-mesh landmark indices around each eye
_EYE_A = [33, 160, 158, 133, 153, 144, 163, 7, 246, 161, 159, 157, 173, 155, 154, 145]
_EYE_B = [362, 385, 387, 263, 373, 380, 390, 249, 466, 388, 386, 384, 398, 382, 381, 374]


@dataclass
class Face:
    box: tuple[float, float, float, float]   # x, y, w, h as fractions of the image
    detect_score: float
    size_rank: int = 0                       # 0 = largest face in the photo
    relative_size: float = 1.0               # area / largest face area
    landmarks_found: bool = False
    blink_left: float | None = None          # 0 open .. 1 closed (image left)
    blink_right: float | None = None
    shut: float | None = None                # learned (eyes.py): above 0 both eyes look shut
    open: float | None = None                # learned (eyes.py): above 0 the eyes look open
    smile: float | None = None
    face_sharpness: float = 0.0
    face_px: float = 0.0                     # face width in pixels of the detail image (sharpness depends on it)
    eye_sharpness: float | None = None       # the sharper of the two eyes
    identity: str | None = None              # SFace code (packed), for grouping by person
    luma: float | None = None                # mean brightness of the face (0-255)
    blown: float | None = None               # share of the face that is pure white (no skin detail)

    @property
    def eyes_closed(self) -> bool:
        if self.shut is not None:
            return self.shut >= EYES_SHUT and self.open < 0
        return (self.landmarks_found and self.blink_left is not None and self.blink_right is not None
                and min(self.blink_left, self.blink_right) >= BLINK_CLOSED)

    @property
    def one_eye_closed(self) -> bool:
        if self.open is not None and self.open >= 0:
            return False
        return (self.landmarks_found and self.blink_left is not None and self.blink_right is not None
                and max(self.blink_left, self.blink_right) >= BLINK_CLOSED and not self.eyes_closed)


@dataclass
class FaceResult:
    faces: list[Face] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"faces": [asdict(f) | {"eyes_closed": f.eyes_closed, "one_eye_closed": f.one_eye_closed}
                          for f in self.faces]}


class _Models:
    detector = None
    landmarker = None
    retina = None
    recognizer = None


def identity_code(detail: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """128-number identity code of one face from its MediaPipe landmarks
    (detail-image pixels). Same person -> cosine similarity above ~0.36."""
    if _Models.recognizer is None:
        _Models.recognizer = cv2.FaceRecognizerSF.create(str(model_path("sface.onnx")), "")
    eyes = sorted([pts[468], pts[473]], key=lambda p: p[0])       # iris centres, image-left first
    mouth = sorted([pts[61], pts[291]], key=lambda p: p[0])
    src = np.array([eyes[0], eyes[1], pts[1], mouth[0], mouth[1]], np.float32)
    m, _ = cv2.estimateAffinePartial2D(src, _ID_TEMPLATE, method=cv2.LMEDS)
    if m is None:
        raise ValueError("face could not be aligned")
    aligned = cv2.warpAffine(detail, m, (112, 112), flags=cv2.INTER_AREA if m[0, 0] < 1 else cv2.INTER_LINEAR)
    v = _Models.recognizer.feature(aligned).ravel().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


RETINA_LONG_SIDE = 1600     # RetinaFace input size; finds faces down to ~12 px at this scale
RETINA_SCORE = 0.8


def _retina_priors(h: int, w: int) -> np.ndarray:
    out = []
    for step, sizes in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
        fh, fw = int(np.ceil(h / step)), int(np.ceil(w / step))
        ys, xs = np.meshgrid(np.arange(fh), np.arange(fw), indexing="ij")
        cx = ((xs + 0.5) * step / w).ravel()
        cy = ((ys + 0.5) * step / h).ravel()
        for size in sizes:
            out.append(np.stack([cx, cy, np.full_like(cx, size / w), np.full_like(cy, size / h)], axis=1))
    # biubug6 order: per location, both sizes -> interleave
    per_level = []
    i = 0
    for step, sizes in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
        a, b = out[i], out[i + 1]
        per_level.append(np.stack([a, b], axis=1).reshape(-1, 4))
        i += 2
    return np.concatenate(per_level).astype(np.float32)


def detect_faces_retina(bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """RetinaFace ResNet-50: slower than YuNet, finds far more small faces
    (group photos, guests in the background)."""
    from .embeddings import _open

    if _Models.retina is None:
        _Models.retina = _open("retinaface_r50.onnx")
    H, W = bgr.shape[:2]
    s = min(1.0, RETINA_LONG_SIDE / max(H, W))
    img = cv2.resize(bgr, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    h, w = img.shape[:2]
    x = (img.astype(np.float32) - np.array([104, 117, 123], np.float32)).transpose(2, 0, 1)[None]
    loc, conf, _ = _Models.retina.run(None, {"input": x})
    pri = _retina_priors(h, w)
    loc, conf = loc[0], conf[0][:, 1]
    keep = conf >= RETINA_SCORE
    if not keep.any():
        return []
    loc, conf, pri = loc[keep], conf[keep], pri[keep]
    cxcy = pri[:, :2] + loc[:, :2] * 0.1 * pri[:, 2:]
    wh = pri[:, 2:] * np.exp(loc[:, 2:] * 0.2)
    boxes = np.concatenate([cxcy - wh / 2, wh], axis=1) * np.array([w, h, w, h], np.float32) / s
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), RETINA_SCORE, 0.4)
    out = []
    for i in np.array(idx).ravel():
        b = boxes[i]
        if min(b[2], b[3]) >= MIN_FACE_PX * 0.6:
            out.append((b.astype(np.float32), float(conf[i])))
    return out


def _detector(w: int, h: int):
    if _Models.detector is None:
        _Models.detector = cv2.FaceDetectorYN.create(str(model_path("yunet.onnx")), "", (w, h),
                                                     DETECT_SCORE, 0.3, 5000)
    _Models.detector.setInputSize((w, h))
    return _Models.detector


def _landmarker():
    if _Models.landmarker is None:
        from mediapipe.tasks.python import BaseOptions, vision

        # Load from bytes, not a path: MediaPipe cannot open paths with
        # non-ASCII characters on Windows (e.g. a Tamil user name).
        data = model_path("face_landmarker.task").read_bytes()
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=data),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_face_blendshapes=True,
        )
        _Models.landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _Models.landmarker


def detect_faces(bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Face boxes (x, y, w, h in pixels of bgr) with detection scores."""
    h, w = bgr.shape[:2]
    _, found = _detector(w, h).detect(bgr)
    if found is None:
        return []
    out = []
    for row in found:
        x, y, bw, bh = row[:4]
        if min(bw, bh) < MIN_FACE_PX:
            continue
        out.append((np.array([x, y, bw, bh], np.float32), float(row[-1])))
    return out


def _square_crop(img: np.ndarray, box: np.ndarray, margin: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    H, W = img.shape[:2]
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
    return img[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def _eye_box(points: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = w * 0.35, max(h, w * 0.4) * 0.8
    return int(x0 - pad_x), int(y0 - pad_y), int(w + 2 * pad_x), int(h + 2 * pad_y)


def analyze_faces(bgr: np.ndarray, detail: np.ndarray, accurate: bool = True) -> FaceResult:
    import mediapipe as mp

    H, W = bgr.shape[:2]
    scale = detail.shape[1] / W
    found = None
    if accurate:
        try:
            found = detect_faces_retina(bgr)
        except Exception:
            found = None   # fall back to YuNet if the big model cannot run
    if found is None:
        found = detect_faces(bgr)
    if not found:
        return FaceResult()
    areas = [b[2] * b[3] for b, _ in found]
    largest = max(areas)
    order = np.argsort(areas)[::-1]

    faces: list[Face] = []
    for rank, idx in enumerate(order):
        box, score = found[idx]
        f = Face(
            box=(float(box[0] / W), float(box[1] / H), float(box[2] / W), float(box[3] / H)),
            detect_score=round(score, 3),
            size_rank=rank,
            relative_size=round(float(areas[idx] / largest), 3),
        )
        dbox = box * scale
        f.face_sharpness = round(sharpness_in_region(detail, tuple(int(v) for v in dbox)), 4)
        f.face_px = round(float(dbox[2]), 1)
        # exposure of the face itself (inner part, so hair and background do not count)
        x0, y0 = int(dbox[0] + dbox[2] * 0.2), int(dbox[1] + dbox[3] * 0.2)
        x1, y1 = int(dbox[0] + dbox[2] * 0.8), int(dbox[1] + dbox[3] * 0.8)
        skin = detail[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        if skin.size:
            f.luma = round(float(cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY).mean()), 1)
            f.blown = round(float((skin.min(axis=2) >= 248).mean()), 4)

        crop, (cx, cy, cw, ch) = _square_crop(detail, dbox, CROP_MARGIN)
        if crop.size and min(crop.shape[:2]) >= 32:
            small = cv2.resize(crop, (LANDMARK_SIZE, LANDMARK_SIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            res = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if res.face_landmarks:
                f.landmarks_found = True
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
                # MediaPipe names are from the subject's point of view
                f.blink_left = round(float(bs.get("eyeBlinkRight", 0.0)), 3)
                f.blink_right = round(float(bs.get("eyeBlinkLeft", 0.0)), 3)
                f.smile = round(float((bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2), 3)
                lm = res.face_landmarks[0]
                pts = np.array([[p.x * cw + cx, p.y * ch + cy] for p in lm], np.float32)
                if f.relative_size >= 0.3 and rank < EYES_MAX_FACES:
                    seen = eyes.read(detail, pts[_EYE_A], pts[_EYE_B], bs)
                    if seen is not None:
                        f.shut, f.open = seen
                eye_scores = []
                for ids in (_EYE_A, _EYE_B):
                    eb = _eye_box(pts[ids])
                    if eb[2] >= 8 and eb[3] >= 6:
                        eye_scores.append(sharpness_in_region(detail, eb))
                if eye_scores:
                    f.eye_sharpness = round(float(max(eye_scores)), 4)
                if dbox[2] >= IDENTITY_MIN_PX and len(pts) >= 478:
                    try:
                        from .embeddings import pack

                        f.identity = pack(identity_code(detail, pts))
                    except (cv2.error, ValueError, OSError, RuntimeError):
                        f.identity = None   # grouping by person is a bonus; never lose the photo
        faces.append(f)
    return FaceResult(faces)
