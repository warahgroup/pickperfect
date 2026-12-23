"""Technical checks that need no AI model: focus, shake, exposure.

All measures work on the 8-bit preview from imageio.load_for_analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

GRID = 12               # image is split into GRID x GRID tiles
MIN_TILE_STD = 6.0      # tiles flatter than this (sky, walls) say nothing about focus
TOP_FRACTION = 0.10     # the sharpest 10% of tiles stand for the subject


@dataclass
class TechnicalResult:
    sharpness: float          # subject sharpness, higher is sharper (0..~1.5); lowered for directional blur
    sharpness_isotropic: float  # same before the shake penalty
    sharpness_global: float   # median over textured tiles
    blur_anisotropy: float    # 0 = blur equal in all directions, 1 = one direction (shake/motion)
    blur_angle_deg: float     # direction of the strongest remaining edges
    highlights_clipped: float # fraction of pixels blown out
    shadows_clipped: float    # fraction of pixels crushed to black
    mean_luma: float          # 0..255
    noise: float              # estimated sensor noise, 8-bit levels
    sharp_region: tuple[float, float, float, float]  # x, y, w, h (0..1) of the sharpest tiles' box

    tilt_deg: float = 0.0     # how far strong straight lines are from level / upright
    tilt_strength: float = 0.0  # how much of the frame those lines cover (0 = no clear lines)
    contrast: float = 0.5     # tonal range: 95th minus 5th brightness percentile (0..1); low = flat, dull
    saturation: float = 0.3   # mean colour saturation (0..1); low = muted, grey
    luma_p99: float = 255.0   # brightest 1%: low means nothing in the frame is properly lit
    detail: float = 0.0       # raw fine-detail energy; only compared between near-identical frames of a burst

    def as_dict(self) -> dict:
        return asdict(self)


def measure_tilt(gray: np.ndarray) -> tuple[float, float]:
    """Tilt of the frame from its long straight lines (horizon, walls, door
    frames, stage edges). Returns (degrees, strength)."""
    h, w = gray.shape
    s = 1024 / max(h, w)
    small = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
    edges = cv2.Canny(cv2.GaussianBlur(small, (0, 0), 1.5), 60, 160)
    sh, sw = small.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=80, minLineLength=int(0.25 * max(sh, sw)), maxLineGap=6)
    if lines is None:
        return 0.0, 0.0
    devs, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        ang = (ang + 90) % 180 - 90                 # -90..90
        dev = ang if abs(ang) <= 45 else (ang - 90 if ang > 0 else ang + 90)   # from level or upright
        if abs(dev) <= 12:
            devs.append(dev)
            weights.append(np.hypot(x2 - x1, y2 - y1))
    if not devs:
        return 0.0, 0.0
    devs, weights = np.array(devs), np.array(weights)
    order = np.argsort(devs)
    cum = np.cumsum(weights[order])
    median = float(devs[order][np.searchsorted(cum, cum[-1] / 2)])
    agree = weights[np.abs(devs - median) <= 1.0].sum()
    return round(median, 2), round(float(agree / max(sh, sw)), 3)


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
PRE_SMOOTH_SIGMA = 1.15  # smoothing so sensor noise does not look like detail


def _op_noise_gain() -> float:
    """How much unit white noise survives smoothing + Laplacian (variance gain)."""
    imp = np.zeros((41, 41), np.float32)
    imp[20, 20] = 1.0
    k = cv2.Laplacian(cv2.GaussianBlur(imp, (0, 0), PRE_SMOOTH_SIGMA), cv2.CV_32F, ksize=3)
    return float((k * k).sum())


def _smooth_gain() -> float:
    imp = np.zeros((41, 41), np.float32)
    imp[20, 20] = 1.0
    k = cv2.GaussianBlur(imp, (0, 0), PRE_SMOOTH_SIGMA)
    return float((k * k).sum())


_LAP_GAIN = _op_noise_gain()
_SMOOTH_GAIN = _smooth_gain()


def estimate_noise(gray: np.ndarray) -> float:
    """Sensor noise sigma (8-bit levels), Immerkaer's method on the flattest tiles."""
    g = gray.astype(np.float32)
    resp = np.abs(cv2.filter2D(g, cv2.CV_32F, _IMMERKAER))[1:-1, 1:-1]
    H, W = resp.shape
    th, tw = max(H // 16, 8), max(W // 16, 8)
    inner = g[1:-1, 1:-1]
    ests, fallback = [], []
    for ty in range(0, H - th + 1, th):
        for tx in range(0, W - tw + 1, tw):
            e = float(resp[ty:ty + th, tx:tx + tw].mean())
            fallback.append(e)
            m = float(inner[ty:ty + th, tx:tx + tw].mean())
            # near-black or near-white tiles are clipped and hide the noise
            if 20.0 <= m <= 235.0:
                ests.append(e)
    if len(ests) < 8:
        ests = fallback
    if not ests:
        return 0.0
    # flat tiles show noise only; structure only adds to the estimate
    base = float(np.percentile(ests, 10))
    return base * np.sqrt(np.pi / 2) / 6.0


def _tile_scores(gray: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Noise-corrected, contrast-normalised Laplacian energy per tile.

    sqrt(var(Laplacian)) / std(intensity) depends on how crisp edges are, not
    on how much contrast the tile has. The expected share of sensor noise is
    removed from both, so a noisy high-ISO frame that is out of focus does not
    look sharp.
    """
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), PRE_SMOOTH_SIGMA)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    noise_lap = noise * noise * _LAP_GAIN
    noise_int = noise * noise * _SMOOTH_GAIN
    H, W = g.shape
    th, tw = max(H // GRID, 8), max(W // GRID, 8)
    scores, stds, boxes = [], [], []
    for ty in range(0, H - th + 1, th):
        for tx in range(0, W - tw + 1, tw):
            tile = g[ty:ty + th, tx:tx + tw]
            var_i = max(float(tile.var()) - noise_int, 0.0)
            sd = np.sqrt(var_i)
            stds.append(sd)
            boxes.append((tx, ty, tw, th))
            if sd < 1e-3:
                scores.append(0.0)
                continue
            lv = max(float(lap[ty:ty + th, tx:tx + tw].var()) - noise_lap, 0.0)
            scores.append(np.sqrt(lv) / sd)
    return np.asarray(scores), np.asarray(stds), boxes


def sharpness_in_region(bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Sharpness of one region, e.g. a face or an eye, for later phases."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x, y, w, h = box
    crop = cv2.GaussianBlur(gray[max(y, 0):y + h, max(x, 0):x + w].astype(np.float32), (0, 0), PRE_SMOOTH_SIGMA)
    if crop.size < 64:
        return 0.0
    sd = float(crop.std())
    if sd < 1e-3:
        return 0.0
    return float(np.sqrt(cv2.Laplacian(crop, cv2.CV_32F, ksize=3).var()) / sd)


def _anisotropy(gray: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Structure-tensor coherence over the given tiles.

    Camera shake and subject motion smear edges in one direction, so the
    gradients left over point mostly one way. Missed focus blurs evenly.
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = jyy = jxy = 0.0
    for x, y, w, h in boxes:
        sx, sy = gx[y:y + h, x:x + w], gy[y:y + h, x:x + w]
        jxx += float((sx * sx).sum())
        jyy += float((sy * sy).sum())
        jxy += float((sx * sy).sum())
    tr = jxx + jyy
    if tr <= 0:
        return 0.0, 0.0
    diff = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    coherence = float(diff / tr)
    angle = float(np.degrees(0.5 * np.arctan2(2 * jxy, jxx - jyy)))
    return coherence, angle


SHAKE_COHERENCE = 0.35


def shake_factor(coherence: float) -> float:
    if coherence <= SHAKE_COHERENCE:
        return 1.0
    return float(np.sqrt(max(1.0 - coherence, 0.02) / (1.0 - SHAKE_COHERENCE)))


def analyze(bgr: np.ndarray) -> TechnicalResult:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    noise = estimate_noise(gray)
    scores, stds, boxes = _tile_scores(gray, noise)
    textured = stds >= MIN_TILE_STD
    if textured.sum() < 3:
        textured = stds >= np.percentile(stds, 50)
    ts = scores[textured]
    tboxes = [b for b, keep in zip(boxes, textured) if keep]

    k = max(3, int(np.ceil(len(ts) * TOP_FRACTION)))
    order = np.argsort(ts)[::-1][:k]
    subject = float(ts[order].mean()) if len(ts) else 0.0
    global_ = float(np.median(ts)) if len(ts) else 0.0

    top_boxes = [tboxes[i] for i in order]
    coherence, angle = _anisotropy(gray, top_boxes)
    # Shake leaves edges sharp along the motion and smears them across it, so
    # the plain measure overrates a shaken frame. Natural scenes rarely exceed
    # SHAKE_COHERENCE; past it, sharpness is scaled down.
    penalised = subject * shake_factor(coherence)

    xs = [b[0] for b in top_boxes] + [b[0] + b[2] for b in top_boxes]
    ys = [b[1] for b in top_boxes] + [b[1] + b[3] for b in top_boxes]
    region = (min(xs) / W, min(ys) / H, (max(xs) - min(xs)) / W, (max(ys) - min(ys)) / H) if top_boxes else (0, 0, 1, 1)

    # Blown highlights = pure white with no detail left (all three channels clipped).
    # One clipped channel is only a strong colour (red saree, yellow flowers), not overexposure.
    hi = float((bgr.min(axis=2) >= 248).mean())
    tilt = measure_tilt(gray)
    lo = float((gray <= 4).mean())
    p5, p95, p99 = np.percentile(gray[::2, ::2], (5, 95, 99))
    sat = float(cv2.cvtColor(bgr[::2, ::2], cv2.COLOR_BGR2HSV)[..., 1].mean()) / 255.0

    return TechnicalResult(
        sharpness=round(penalised, 4),
        sharpness_isotropic=round(subject, 4),
        sharpness_global=round(global_, 4),
        blur_anisotropy=round(coherence, 4),
        blur_angle_deg=round(angle, 1),
        highlights_clipped=round(hi, 4),
        shadows_clipped=round(lo, 4),
        mean_luma=round(float(gray.mean()), 1),
        tilt_deg=tilt[0],
        tilt_strength=tilt[1],
        contrast=round(float(p95 - p5) / 255.0, 4),
        saturation=round(sat, 4),
        luma_p99=round(float(p99), 1),
        detail=round(float(np.sqrt(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3).var())), 3),
        noise=round(noise, 2),
        sharp_region=tuple(round(v, 3) for v in region),
    )
