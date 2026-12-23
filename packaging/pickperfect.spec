# PyInstaller spec for PickPerfect (Windows, one-folder build).
# Build:  pyinstaller packaging/pickperfect.spec --noconfirm
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
datas, binaries, hidden = [], [], []
for pkg in ("mediapipe", "onnxruntime", "rawpy", "cv2", "tokenizers", "pi_heif"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h

# licence texts of every bundled package, for the installer's licenses folder
from importlib import metadata as _md

for _dist in ("mediapipe", "onnxruntime-directml", "onnxruntime", "rawpy", "opencv-python-headless", "tokenizers",
              "pi-heif", "PySide6", "PySide6-Essentials", "shiboken6", "numpy", "pillow", "exifread"):
    try:
        for _f in _md.distribution(_dist).files or []:
            if any(k in _f.name.upper() for k in ("LICENSE", "LICENCE", "COPYING", "NOTICE")):
                datas.append((str(_f.locate()), f"licenses/{_dist}/{Path(str(_f)).parent.as_posix()}"))
    except _md.PackageNotFoundError:
        pass

datas += [
    (str(ROOT / "models"), "models"),
    (str(ROOT / "src" / "pickperfect" / "app" / "assets"), "assets"),
    (str(ROOT / "src" / "pickperfect" / "clarity_weights.npz"), "pickperfect"),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."),
    (str(ROOT / "LICENSE"), "."),
]

a = Analysis(
    [str(ROOT / "packaging" / "pickperfect_app.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden + ["exifread", "PIL.Image"],
    excludes=["tkinter", "IPython", "pytest", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PickPerfect",
    icon=str(ROOT / "src" / "pickperfect" / "app" / "assets" / "icon.ico"),
    console=False,
    version=str(ROOT / "packaging" / "version_info.txt"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="PickPerfect")
