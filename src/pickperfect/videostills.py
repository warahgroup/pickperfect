"""Video stills: the sharpest, best-lit frames from the shoot's videos, saved as
JPGs in "<shoot>/Video stills". The videos themselves are not touched; only new
small files are added (one JPG per chosen frame)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

OUT_DIR = "Video stills"
MARKER = ".pickperfect-gallery"     # a folder with this file is skipped when culling
STEP_S = 0.5            # look at two frames a second
SEGMENT_S = 6.0         # at most one still from every 6 seconds
MAX_PER_VIDEO = 40


def _score(frame) -> float:
    import cv2
    import numpy as np

    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = 720 / max(h, w)
    if s < 1:
        g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(g, cv2.CV_32F).var()) ** 0.5
    luma = float(g.mean())
    exposure = 1.0 - min(abs(luma - 118) / 118, 1.0)
    contrast = float(np.percentile(g, 95) - np.percentile(g, 5)) / 255
    return sharp * (0.5 + exposure) * (0.5 + contrast)


def stills_from_video(video: Path, out: Path, cancel: Callable[[], bool] | None = None) -> list[Path]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * STEP_S)))
    best: dict[int, tuple[float, float, object]] = {}     # segment -> (score, time, frame)
    i = 0
    while True:
        if cancel and cancel():
            break
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                t = i / fps
                seg = int(t // SEGMENT_S)
                sc = _score(frame)
                if seg not in best or sc > best[seg][0]:
                    best[seg] = (sc, t, frame.copy())
        i += 1
    cap.release()
    if not best:
        return []
    # drop the weakest segments (shaky pans, dark moments): keep those above the video's median
    scores = sorted(v[0] for v in best.values())
    floor = scores[len(scores) // 2] * 0.8
    chosen = sorted((v for v in best.values() if v[0] >= floor), key=lambda v: -v[0])[:MAX_PER_VIDEO]
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for sc, t, frame in sorted(chosen, key=lambda v: v[1]):
        dest = out / f"{video.stem}_{int(t // 60):02d}m{t % 60:04.1f}s.jpg"
        if dest.exists():
            saved.append(dest)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            dest.write_bytes(buf.tobytes())
            saved.append(dest)
    return saved


def make_stills(folder: Path, progress: Callable[[int, int], None] | None = None,
                cancel: Callable[[], bool] | None = None) -> tuple[int, int]:
    """Returns (videos read, stills saved)."""
    from .imageio import VIDEO_EXTENSIONS
    from .layout import VIDEOS_DIR, find_videos

    folder = Path(folder)
    videos = [v for v in find_videos(folder) if OUT_DIR not in v.parts]
    vdir = folder / VIDEOS_DIR
    if vdir.is_dir():     # after Arrange, the videos live in one Videos folder
        videos += sorted(p for p in vdir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS and p not in videos)
    out = folder / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("Stills made from the videos by PickPerfect. Not culled as photos.\n")
    n = 0
    for k, v in enumerate(videos):
        if cancel and cancel():
            break
        n += len(stills_from_video(v, out, cancel))
        if progress:
            progress(k + 1, len(videos))
    return len(videos), n
