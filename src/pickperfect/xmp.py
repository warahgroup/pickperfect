"""Write star ratings and colour labels into XMP sidecar files.

Lightroom Classic, Capture One, Bridge, darktable and digiKam all read
xmp:Rating and xmp:Label from a sidecar next to the RAW file. The RAW file
itself is never touched. An existing sidecar keeps everything else in it
(edits, keywords); only Rating and Label are changed.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

TEMPLATE = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="pickperfect">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmp:Rating="{rating}"
    xmp:Label="{label}"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def sidecar_paths(image: Path, style: str = "lightroom") -> list[Path]:
    """lightroom: IMG_0001.xmp   darktable: IMG_0001.CR3.xmp   both: the two."""
    lr = image.with_suffix(".xmp")
    dt = image.with_name(image.name + ".xmp")
    return {"lightroom": [lr], "darktable": [dt], "both": [lr, dt]}[style]


def _set_field(text: str, name: str, value: str) -> str:
    v = escape(value, {'"': "&quot;"})
    # attribute form: xmp:Rating="3"
    attr = re.compile(rf'(xmp:{name}\s*=\s*")[^"]*(")')
    if attr.search(text):
        return attr.sub(lambda m: m.group(1) + v + m.group(2), text, count=1)
    # element form: <xmp:Rating>3</xmp:Rating>
    elem = re.compile(rf"(<xmp:{name}>)[^<]*(</xmp:{name}>)")
    if elem.search(text):
        return elem.sub(lambda m: m.group(1) + v + m.group(2), text, count=1)
    # not present: add as attribute on the first rdf:Description
    desc = re.compile(r"<rdf:Description\b")
    m = desc.search(text)
    if not m:
        raise ValueError("no rdf:Description in sidecar")
    insert = f' xmp:{name}="{v}"'
    out = text[: m.end()] + insert + text[m.end():]
    if 'xmlns:xmp="' not in out:
        out = out[: m.end()] + ' xmlns:xmp="http://ns.adobe.com/xap/1.0/"' + out[m.end():]
    return out


IMPORTANT_KEYWORD = "⭐ Important"
_DC = "http://purl.org/dc/elements/1.1/"


def set_keyword(text: str, keyword: str, on: bool) -> str:
    """Add or remove one keyword (dc:subject) and leave every other keyword alone."""
    kw = escape(keyword)
    li = re.compile(rf"\s*<rdf:li>{re.escape(kw)}</rdf:li>")
    present = bool(li.search(text))
    if on == present:
        return text
    if not on:
        text = li.sub("", text, count=1)
        return re.sub(r"\s*<dc:subject>\s*<rdf:Bag>\s*</rdf:Bag>\s*</dc:subject>", "", text)
    bag = re.search(r"<dc:subject>\s*<rdf:Bag>", text)
    if bag:
        return text[:bag.end()] + f"\n      <rdf:li>{kw}</rdf:li>" + text[bag.end():]
    m = re.search(r"<rdf:Description\b[^>]*?(/?)>", text, re.S)
    if not m:
        raise ValueError("no rdf:Description in XMP")
    head = text[m.start():m.end() - (2 if m.group(1) else 1)]
    if "xmlns:dc=" not in text:
        head += f' xmlns:dc="{_DC}"'
    block = f"\n    <dc:subject>\n     <rdf:Bag>\n      <rdf:li>{kw}</rdf:li>\n     </rdf:Bag>\n    </dc:subject>"
    tail = "\n   </rdf:Description>" if m.group(1) else ""
    return text[:m.start()] + head + ">" + block + tail + text[m.end():]


def read_keywords(text: str) -> list[str]:
    bag = re.search(r"<dc:subject>\s*<rdf:Bag>(.*?)</rdf:Bag>", text, re.S)
    return re.findall(r"<rdf:li>([^<]*)</rdf:li>", bag.group(1)) if bag else []


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".pickperfect-", suffix=".xmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_rating(image: Path, rating: int, label: str, style: str = "lightroom",
                 important: bool | None = None) -> list[Path]:
    written = []
    for sc in sidecar_paths(image, style):
        if sc.exists():
            text = sc.read_text(encoding="utf-8", errors="replace")
            text = _set_field(text, "Rating", str(rating))
            text = _set_field(text, "Label", label)
        else:
            text = TEMPLATE.format(rating=rating, label=escape(label))
        if important is not None:
            text = set_keyword(text, IMPORTANT_KEYWORD, important)
        _atomic_write(sc, text)
        written.append(sc)
    return written


def read_rating(sidecar: Path) -> tuple[int | None, str | None]:
    text = sidecar.read_text(encoding="utf-8", errors="replace")
    r = re.search(r'xmp:Rating\s*=\s*"(-?\d+)"', text) or re.search(r"<xmp:Rating>(-?\d+)</xmp:Rating>", text)
    lab = re.search(r'xmp:Label\s*=\s*"([^"]*)"', text) or re.search(r"<xmp:Label>([^<]*)</xmp:Label>", text)
    return (int(r.group(1)) if r else None, lab.group(1) if lab else None)


# ----------------------------------------------------------------- inside JPGs
#
# Lightroom reads sidecars only for RAW files. For a JPG it reads the XMP block
# inside the file, so the rating goes there. Only that metadata block is added
# or changed: the picture data is copied byte for byte, never re-encoded.

_XMP_SIG = b"http://ns.adobe.com/xap/1.0/\x00"
JPEG_EXTS = {".jpg", ".jpeg"}


def _segments(data: bytes) -> tuple[list[tuple[int, int, int]], int]:
    """(marker, start, end) of each header segment before the image data, and
    where the image data begins."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG file")
    i, segs = 2, []
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            raise ValueError("damaged JPEG header")
        marker = data[i + 1]
        if marker == 0xFF:          # padding
            i += 1
            continue
        if marker == 0xDA:          # start of scan: picture data follows
            return segs, i
        length = int.from_bytes(data[i + 2:i + 4], "big")
        end = i + 2 + length
        if length < 2 or end > len(data):
            raise ValueError("damaged JPEG header")
        segs.append((marker, i, end))
        i = end
    raise ValueError("damaged JPEG: no picture data")


def write_jpeg_rating(image: Path, rating: int, label: str, important: bool | None = None) -> None:
    data = image.read_bytes()
    segs, _ = _segments(data)
    xmp_seg = next(((s, e) for m, s, e in segs if m == 0xE1 and data[s + 4:s + 4 + len(_XMP_SIG)] == _XMP_SIG), None)
    if xmp_seg:
        old = data[xmp_seg[0] + 4 + len(_XMP_SIG):xmp_seg[1]].decode("utf-8", errors="replace")
        text = _set_field(_set_field(old, "Rating", str(rating)), "Label", label)
        if important is not None:
            text = set_keyword(text, IMPORTANT_KEYWORD, important)
        start, end = xmp_seg
    else:
        text = TEMPLATE.format(rating=rating, label=escape(label))
        if important is not None:
            text = set_keyword(text, IMPORTANT_KEYWORD, important)
        # after the APP0 (JFIF) and APP1 (Exif) blocks at the top, where readers expect it
        start = 2
        for m, s, e in segs:
            if m in (0xE0, 0xE1):
                start = e
            else:
                break
        end = start
    payload = _XMP_SIG + text.encode("utf-8")
    if len(payload) + 2 > 0xFFFF:
        raise ValueError("the XMP block in this JPG is too large to update")
    seg = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    out = data[:start] + seg + data[end:]
    _segments(out)   # still a valid header
    fd, tmp = tempfile.mkstemp(prefix=".pickperfect-", suffix=image.suffix, dir=image.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(out)
        os.replace(tmp, image)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_jpeg_rating(image: Path) -> tuple[int | None, str | None]:
    data = image.read_bytes()
    segs, _ = _segments(data)
    for m, s, e in segs:
        if m == 0xE1 and data[s + 4:s + 4 + len(_XMP_SIG)] == _XMP_SIG:
            text = data[s + 4 + len(_XMP_SIG):e].decode("utf-8", errors="replace")
            r = re.search(r'xmp:Rating\s*=\s*"(-?\d+)"', text) or re.search(r"<xmp:Rating>(-?\d+)</xmp:Rating>", text)
            lab = re.search(r'xmp:Label\s*=\s*"([^"]*)"', text) or re.search(r"<xmp:Label>([^<]*)</xmp:Label>", text)
            return (int(r.group(1)) if r else None, lab.group(1) if lab else None)
    return None, None
