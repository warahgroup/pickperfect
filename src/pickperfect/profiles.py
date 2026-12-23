"""Photographer profiles, taste packs and the setup checklist.

Each photographer (or studio) on a laptop gets a profile: their own taste
(Teach me), reasons, second-AI server and history. The camera brand is asked
when a profile is made, so RAW handling and advice fit their camera.

A taste pack is one small .ppk file (a zip) with a profile's learning in it,
to copy a photographer's taste from one laptop to another. Server keys are
never put in a taste pack: they are typed again on the new laptop.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

CAMERA_BRANDS = ["Canon", "Nikon", "Sony", "Fujifilm", "Panasonic", "Olympus / OM System", "Leica", "Other"]
PACK_SUFFIX = ".ppk"
PACK_FILES = ("style_model.npz", "reasons.npz", "reason_ratings.jsonl", "second_ai.json", "teach.db",
              "profile.json", "accuracy.jsonl")
STORE = "profiles.json"


def base_dir() -> Path:
    base = os.environ.get("PICKPERFECT_DATA")
    if base:
        d = Path(base)
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PickPerfect"
    else:
        d = Path.home() / ".pickperfect"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Profile:
    name: str
    camera_brand: str = "Other"
    studio: str = ""
    created: str = field(default_factory=lambda: _dt.date.today().isoformat())
    wedding_style: str = "Tamil Hindu"

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", self.name.strip()).strip("_") or "profile"


def _store() -> dict:
    try:
        return json.loads((base_dir() / STORE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active": None, "profiles": {}}


def _save_store(d: dict) -> None:
    p = base_dir() / STORE
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".profiles-")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, p)


def all_profiles() -> list[Profile]:
    return [Profile(**v) for v in _store()["profiles"].values()]


def active() -> Profile | None:
    d = _store()
    v = d["profiles"].get(d.get("active") or "")
    return Profile(**v) if v else None


def profile_dir(p: Profile) -> Path:
    d = base_dir() / "profiles" / p.slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def active_dir() -> Path | None:
    """Where the active photographer's learning lives (None: no profiles yet, the shared folder is used)."""
    p = active()
    return profile_dir(p) if p else None


def create(name: str, camera_brand: str, studio: str = "", wedding_style: str = "Tamil Hindu",
           make_active: bool = True) -> Profile:
    name = name.strip()
    if not name:
        raise ValueError("Give the profile a name")
    d = _store()
    p = Profile(name, camera_brand if camera_brand in CAMERA_BRANDS else "Other", studio.strip(), wedding_style=wedding_style)
    if p.slug in d["profiles"]:
        raise ValueError(f"A profile called {name} already exists")
    first = not d["profiles"]
    d["profiles"][p.slug] = asdict(p)
    if make_active:
        d["active"] = p.slug
    _save_store(d)
    pd = profile_dir(p)
    if first:
        # the first profile takes over what was learned before profiles existed
        for f in PACK_FILES + ("history.jsonl",):
            src = base_dir() / f
            if src.exists() and not (pd / f).exists():
                shutil.copy2(src, pd / f)
    (pd / "profile.json").write_text(json.dumps(asdict(p), indent=1), encoding="utf-8")
    return p


def update(p: Profile) -> None:
    d = _store()
    d["profiles"][p.slug] = asdict(p)
    _save_store(d)
    (profile_dir(p) / "profile.json").write_text(json.dumps(asdict(p), indent=1), encoding="utf-8")


def set_active(slug: str | None) -> None:
    d = _store()
    if slug is not None and slug not in d["profiles"]:
        raise ValueError("no such profile")
    d["active"] = slug
    _save_store(d)


# ----------------------------------------------------------------- taste packs


def export_pack(p: Profile, out: Path) -> Path:
    out = Path(out)
    if out.suffix.lower() != PACK_SUFFIX:
        out = out.with_suffix(PACK_SUFFIX)
    src = profile_dir(p)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in PACK_FILES:
            fp = src / f
            if not fp.exists():
                continue
            if f == "second_ai.json":
                d = json.loads(fp.read_text(encoding="utf-8"))
                d["key_blob"] = ""          # keys never leave this laptop
                z.writestr(f, json.dumps(d, indent=1))
            else:
                z.write(fp, f)
        z.writestr("pack.json", json.dumps({"made": _dt.datetime.now().isoformat(timespec="seconds"),
                                            "profile": asdict(p), "format": 1}))
    return out


def import_pack(pack: Path, name: str | None = None) -> Profile:
    with zipfile.ZipFile(pack) as z:
        names = set(z.namelist())
        if "pack.json" not in names:
            raise ValueError("This is not a PickPerfect taste pack")
        meta = json.loads(z.read("pack.json"))
        info = meta.get("profile") or {}
        want = (name or info.get("name") or Path(pack).stem).strip()
        existing = {q.slug for q in all_profiles()}
        candidate, i = want, 2
        while Profile(candidate).slug in existing:
            candidate, i = f"{want} ({i})", i + 1
        p = create(candidate, info.get("camera_brand", "Other"), info.get("studio", ""),
                   info.get("wedding_style", "Tamil Hindu"))
        dest = profile_dir(p)
        for f in PACK_FILES:
            if f in names and f != "profile.json" and "/" not in f and ".." not in f:
                (dest / f).write_bytes(z.read(f))
    return p


# ----------------------------------------------------------------- setup checklist


def setup_checklist() -> list[tuple[str, bool, str]]:
    """(step, done, how) for setting up a new customer's laptop."""
    p = active()
    d = active_dir() or base_dir()
    hist = d / "history.jsonl"
    culled = False
    try:
        culled = any('"cull"' in line for line in hist.read_text(encoding="utf-8").splitlines())
    except OSError:
        pass
    ai = {}
    try:
        ai = json.loads((d / "second_ai.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return [
        ("Photographer profile with camera brand", p is not None and p.camera_brand != "",
         "Profile › New profile"),
        ("Teach me: their own keeps and rejects", (d / "style_model.npz").exists(),
         "Teach me on the home screen (a sorted wedding, or sort 100+ photos)"),
        ("Their reject reasons learned", (d / "reasons.npz").exists(), "Teach me › answer the \"why\" questions"),
        ("Second AI server (optional)", bool(ai.get("enabled") and ai.get("url")),
         "Results › More › Second AI settings, then Test connection"),
        ("A test run on one of their shoots", culled, "Cull a small folder and check the results together"),
        ("Taste pack saved as a backup", any(base_dir().glob(f"*{PACK_SUFFIX}")) or any(d.glob(f"*{PACK_SUFFIX}")),
         "Profile › Save taste pack"),
    ]
