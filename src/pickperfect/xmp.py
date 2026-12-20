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


def write_rating(image: Path, rating: int, label: str, style: str = "lightroom") -> list[Path]:
    written = []
    for sc in sidecar_paths(image, style):
        if sc.exists():
            text = sc.read_text(encoding="utf-8", errors="replace")
            text = _set_field(text, "Rating", str(rating))
            text = _set_field(text, "Label", label)
        else:
            text = TEMPLATE.format(rating=rating, label=escape(label))
        _atomic_write(sc, text)
        written.append(sc)
    return written


def read_rating(sidecar: Path) -> tuple[int | None, str | None]:
    text = sidecar.read_text(encoding="utf-8", errors="replace")
    r = re.search(r'xmp:Rating\s*=\s*"(-?\d+)"', text) or re.search(r"<xmp:Rating>(-?\d+)</xmp:Rating>", text)
    lab = re.search(r'xmp:Label\s*=\s*"([^"]*)"', text) or re.search(r"<xmp:Label>([^<]*)</xmp:Label>", text)
    return (int(r.group(1)) if r else None, lab.group(1) if lab else None)
