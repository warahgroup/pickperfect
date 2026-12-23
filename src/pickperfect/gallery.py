"""Offline gallery export: a folder that opens in any browser, no server, no internet.

The client double-clicks index.html (from a folder, USB stick or ZIP). They can
browse, view full screen, mark favourites (saved in their browser) and copy
the list of favourite file names to send back to the photographer.
"""

from __future__ import annotations

import html
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2

from .imageio import load_for_analysis

FULL_SIZE = 2048
THUMB_SIZE = 480


def _resize(bgr, long_side):
    h, w = bgr.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _write_jpg(path: Path, bgr, quality: int) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    if not ok:
        raise OSError(f"could not encode {path.name}")
    path.write_bytes(buf.tobytes())


def _export_one(src: Path, idx: int, out: Path, fix: dict | None = None) -> dict:
    from .fixes import render

    img = load_for_analysis(src)
    base = f"{idx:05d}"
    full = render(_resize(img.detail, FULL_SIZE), fix)      # Brightness fix / Straighten, if the photographer used them
    _write_jpg(out / "photos" / f"{base}.jpg", full, 90)
    _write_jpg(out / "thumbs" / f"{base}.jpg", _resize(full, THUMB_SIZE), 82)
    h, w = full.shape[:2]
    return {"id": base, "name": src.name, "w": w, "h": h}


def export_gallery(
    photos: list[Path],
    out: Path,
    title: str,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 4,
    sections: list[str] | None = None,
    fixes: dict[str, dict] | None = None,
) -> Path:
    """sections: a heading for each photo (e.g. "Highlights", "Sat 14 Feb · Day"), shown in order."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose an empty folder")
    (out / "photos").mkdir(parents=True, exist_ok=True)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    # so a later scan with sub-folders never mistakes the gallery copies for photos of the shoot
    (out / ".pickperfect-gallery").write_text("Client gallery made by PickPerfect.\n")
    items: list[dict | None] = [None] * len(photos)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_export_one, p, i, out, (fixes or {}).get(str(p))): i for i, p in enumerate(photos)}
        for f in futs:
            i = futs[f]
            try:
                items[i] = f.result()
            except Exception:
                items[i] = None   # an unreadable photo is left out of the gallery
            done += 1
            if progress:
                progress(done, len(photos))
    for i, it in enumerate(items):
        if it and sections:
            it["s"] = sections[i]
    data = [it for it in items if it]
    page = TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", json.dumps(data))
    (out / "index.html").write_text(page, encoding="utf-8")
    return out / "index.html"


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#0f1115;--card:#1a1d24;--text:#eceef3;--muted:#9aa1b2;--accent:#ffc531;--fav:#ff5c8a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.4 "Segoe UI",system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;display:flex;gap:16px;align-items:center;padding:18px 28px;background:rgba(15,17,21,.92);backdrop-filter:blur(8px)}
h1{font-size:22px;font-weight:600;margin:0;flex:1}
button{background:var(--card);color:var(--text);border:1px solid #2a2f3a;border-radius:8px;padding:8px 14px;font:inherit;cursor:pointer}
button.on{background:var(--accent);border-color:var(--accent);color:#1a1500}
h2{font-size:17px;font-weight:600;margin:22px 28px 4px;color:var(--accent)}
.count{color:var(--muted)}
.sec{columns:300px;column-gap:10px;padding:10px 28px 10px}main{padding-bottom:30px}
figure{margin:0 0 10px;break-inside:avoid;position:relative;border-radius:8px;overflow:hidden;background:var(--card);cursor:zoom-in}
figure img{display:block;width:100%;height:auto}
.heart{position:absolute;right:8px;top:8px;width:34px;height:34px;border-radius:50%;border:none;background:rgba(0,0,0,.45);font-size:18px;line-height:34px;padding:0;color:#fff}
.heart.on{background:var(--fav)}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.96);display:none;align-items:center;justify-content:center;z-index:10}
#lb.open{display:flex}#lb img{max-width:94vw;max-height:88vh}
#lb .bar{position:fixed;bottom:16px;left:0;right:0;display:flex;justify-content:center;gap:10px}
#lb .nav{position:fixed;top:50%;transform:translateY(-50%);font-size:28px;background:transparent;border:none}
#lb .prev{left:10px}#lb .next{right:10px}
#toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:var(--accent);color:#1a1500;padding:10px 18px;border-radius:8px;display:none}
footer{color:var(--muted);text-align:center;padding:0 0 30px;font-size:13px}
</style></head><body>
<header><h1>__TITLE__</h1><span class="count" id="count"></span>
<button id="all" class="on">All</button><button id="favs">Favourites</button><button id="copy">Copy favourite list</button></header>
<main id="grid"></main>
<div id="lb"><button class="nav prev" id="prev">&#8249;</button><img id="big" alt=""><button class="nav next" id="next">&#8250;</button>
<div class="bar"><button id="lbfav">&#9829; Favourite</button><button id="close">Close (Esc)</button></div></div>
<div id="toast"></div>
<footer>Made with PickPerfect. Works offline: open index.html in any browser.</footer>
<script>
const DATA=__DATA__;const KEY="pp-favs:"+document.title;
let favs=new Set(JSON.parse(localStorage.getItem(KEY)||"[]"));let onlyFavs=false;let shown=[];let cur=-1;
const save=()=>localStorage.setItem(KEY,JSON.stringify([...favs]));
function render(){const main=document.getElementById("grid");main.innerHTML="";shown=DATA.filter(d=>!onlyFavs||favs.has(d.name));
let g=null,last=null;
shown.forEach((d,i)=>{if(!g||d.s!==last){last=d.s;if(d.s){const h=document.createElement("h2");h.textContent=d.s;main.appendChild(h)}
g=document.createElement("div");g.className="sec";main.appendChild(g)}const f=document.createElement("figure");const im=document.createElement("img");im.loading="lazy";im.src="thumbs/"+d.id+".jpg";
im.width=d.w;im.height=d.h;im.alt=d.name;f.appendChild(im);const h=document.createElement("button");h.className="heart"+(favs.has(d.name)?" on":"");h.innerHTML="&#9829;";
h.title="Favourite";h.onclick=e=>{e.stopPropagation();toggle(d.name);h.classList.toggle("on",favs.has(d.name))};f.appendChild(h);f.onclick=()=>open(i);g.appendChild(f)});
document.getElementById("count").textContent=DATA.length+" photos \u00b7 "+favs.size+" favourites"}
function toggle(n){favs.has(n)?favs.delete(n):favs.add(n);save();document.getElementById("count").textContent=DATA.length+" photos \u00b7 "+favs.size+" favourites"}
function open(i){cur=i;const d=shown[i];document.getElementById("big").src="photos/"+d.id+".jpg";document.getElementById("lb").classList.add("open");
document.getElementById("lbfav").classList.toggle("on",favs.has(d.name))}
function close(){document.getElementById("lb").classList.remove("open");render()}
function step(k){if(cur<0)return;open((cur+k+shown.length)%shown.length)}
document.getElementById("close").onclick=close;document.getElementById("prev").onclick=()=>step(-1);document.getElementById("next").onclick=()=>step(1);
document.getElementById("lbfav").onclick=()=>{toggle(shown[cur].name);document.getElementById("lbfav").classList.toggle("on",favs.has(shown[cur].name))};
document.addEventListener("keydown",e=>{if(!document.getElementById("lb").classList.contains("open"))return;if(e.key==="Escape")close();if(e.key==="ArrowLeft")step(-1);if(e.key==="ArrowRight")step(1);if(e.key==="f")document.getElementById("lbfav").click()});
document.getElementById("all").onclick=()=>{onlyFavs=false;document.getElementById("all").classList.add("on");document.getElementById("favs").classList.remove("on");render()};
document.getElementById("favs").onclick=()=>{onlyFavs=true;document.getElementById("favs").classList.add("on");document.getElementById("all").classList.remove("on");render()};
document.getElementById("copy").onclick=()=>{const t=[...favs].sort().join("\n");const done=()=>{const el=document.getElementById("toast");el.textContent=favs.size+" file names copied: paste them in a message to your photographer";el.style.display="block";setTimeout(()=>el.style.display="none",3500)};
if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).then(done)}else{const ta=document.createElement("textarea");ta.value=t;document.body.appendChild(ta);ta.select();document.execCommand("copy");ta.remove();done()}};
render();
</script></body></html>
"""
