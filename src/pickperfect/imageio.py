"""Fast image loading for culling.

RAW files (often 30 MB+) are never fully decoded here. Every camera RAW
carries an embedded JPEG preview, usually full size; we decode only that.
If a file has no usable preview, we fall back to a fast half-size demosaic.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw",          # Canon
    ".nef", ".nrw",                  # Nikon
    ".arw", ".srf", ".sr2",          # Sony
    ".raf",                          # Fujifilm
    ".orf",                          # Olympus / OM System
    ".rw2", ".raw",                  # Panasonic / Leica
    ".pef", ".ptx",                  # Pentax
    ".dng",                          # Adobe DNG, Leica, phones
    ".rwl",                          # Leica
    ".srw",                          # Samsung
    ".x3f",                          # Sigma
    ".3fr", ".fff",                  # Hasselblad
    ".iiq",                          # Phase One
    ".mef", ".mos", ".erf", ".kdc", ".dcr",
}
RASTER_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".tif", ".tiff", ".png", ".heic", ".heif", ".hif", ".avif", ".webp",
                     ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mts", ".m2ts", ".mkv", ".wmv", ".3gp", ".mpg", ".mpeg", ".mxf"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | RASTER_EXTENSIONS

# Long side, in pixels, that analysis works at. Big enough to judge focus on
# a face, small enough to be fast.
ANALYSIS_LONG_SIDE = 2048
# Faces and eyes are judged on a larger copy so small eyes keep their detail.
DETAIL_LONG_SIDE = 4096
# Previews smaller than this are not trusted for focus checks.
MIN_PREVIEW_LONG_SIDE = 1000


@dataclass
class LoadedImage:
    path: Path
    bgr: np.ndarray            # 8-bit BGR, long side <= ANALYSIS_LONG_SIDE
    detail: np.ndarray         # same picture, long side <= DETAIL_LONG_SIDE
    source: str                # "embedded-jpeg", "raw-halfsize", "raster"
    capture_time: _dt.datetime | None
    original_size: tuple[int, int] | None  # (width, height) of the full image


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def is_raw(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTENSIONS


def _resize_long_side(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _apply_flip(img: np.ndarray, flip: int) -> np.ndarray:
    # LibRaw flip codes: 0 none, 3 = 180, 5 = 90 CCW, 6 = 90 CW
    if flip == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if flip == 5:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def _jpeg_orientation(data: bytes) -> int:
    """Read the EXIF orientation tag from JPEG bytes (1 if absent)."""
    try:
        from PIL import Image
        import io

        with Image.open(io.BytesIO(data)) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


_EXIF_ORIENT_TO_FLIP = {3: 3, 6: 6, 8: 5}


def read_capture_time(path: Path) -> _dt.datetime | None:
    """DateTimeOriginal (+ sub-seconds when present), used to group bursts."""
    try:
        import exifread

        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False, stop_tag="SubSecTimeOriginal")
        raw = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if raw is None:
            return None
        t = _dt.datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
        sub = tags.get("EXIF SubSecTimeOriginal")
        if sub is not None:
            digits = "".join(c for c in str(sub) if c.isdigit())[:6]
            if digits:
                t = t.replace(microsecond=int(digits.ljust(6, "0")))
        return t
    except Exception:
        return None


def read_shooting_info(path: Path) -> dict:
    """Shutter speed, aperture, ISO, focal length and flash, as the camera wrote
    them. Used to explain decisions the way a photographer would."""
    out: dict = {}
    try:
        import exifread

        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False)

        def num(tag):
            v = tags.get(tag)
            if v is None:
                return None
            r = v.values[0] if hasattr(v, "values") and v.values else v
            try:
                return float(r.num) / float(r.den) if hasattr(r, "num") else float(r)
            except (ValueError, ZeroDivisionError, TypeError):
                return None

        out["shutter_s"] = num("EXIF ExposureTime")
        out["aperture"] = num("EXIF FNumber")
        out["iso"] = num("EXIF ISOSpeedRatings") or num("EXIF PhotographicSensitivity")
        out["focal_mm"] = num("EXIF FocalLength")
        out["focal_35mm"] = num("EXIF FocalLengthIn35mmFilm")
        flash = num("EXIF Flash")
        out["flash_fired"] = None if flash is None else bool(int(flash) & 1)
    except Exception:
        pass
    return {k: v for k, v in out.items() if v is not None}


def read_camera(path: Path) -> str | None:
    """Which camera body took the photo: make, model and serial number when
    the file has it. Used to line up the clocks of several cameras."""
    try:
        import exifread

        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False, stop_tag="BodySerialNumber")
        model = str(tags.get("Image Model") or "").strip()
        make = str(tags.get("Image Make") or "").strip()
        serial = str(tags.get("EXIF BodySerialNumber") or "").strip()
        if not model and not make:
            return None
        name = model if model.lower().startswith(make.lower().split(" ")[0]) or not make else f"{make} {model}"
        return f"{name} #{serial}" if serial else name
    except Exception:
        return None


def _load_raw(path: Path) -> tuple[np.ndarray, str, tuple[int, int] | None]:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        full = (raw.sizes.width, raw.sizes.height)
        flip = raw.sizes.flip
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None

        if thumb is not None:
            if thumb.format == rawpy.ThumbFormat.JPEG:
                buf = np.frombuffer(thumb.data, dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is not None and max(img.shape[:2]) >= MIN_PREVIEW_LONG_SIDE:
                    orient = _jpeg_orientation(thumb.data)
                    if orient != 1:
                        img = _apply_flip(img, _EXIF_ORIENT_TO_FLIP.get(orient, 0))
                    else:
                        img = _apply_flip(img, flip)
                    return img, "embedded-jpeg", full
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                img = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                if max(img.shape[:2]) >= MIN_PREVIEW_LONG_SIDE:
                    return _apply_flip(img, flip), "embedded-bitmap", full

        rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False, output_bps=8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "raw-halfsize", full


def _load_raster(path: Path) -> tuple[np.ndarray, str, tuple[int, int] | None]:
    from PIL import Image, ImageOps

    suffix = path.suffix.lower()
    if suffix in {".heic", ".heif", ".hif"}:
        try:
            import pi_heif  # decode-only libheif (no encoders bundled)

            pi_heif.register_heif_opener()
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("HEIC support needs the pi-heif package") from exc
    with Image.open(path) as im:
        size = im.size
        im.draft("RGB", (DETAIL_LONG_SIDE, DETAIL_LONG_SIDE))  # fast JPEG downscale
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), "raster", size


def load_for_analysis(path: Path | str) -> LoadedImage:
    path = Path(path)
    if is_raw(path):
        img, source, full = _load_raw(path)
    else:
        img, source, full = _load_raster(path)
    detail = np.ascontiguousarray(_resize_long_side(img, DETAIL_LONG_SIDE))
    small = np.ascontiguousarray(_resize_long_side(detail, ANALYSIS_LONG_SIDE))
    return LoadedImage(path, small, detail, source, read_capture_time(path), full)
