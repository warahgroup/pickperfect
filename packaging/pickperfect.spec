# PyInstaller spec for PickPerfect (Windows, one-folder build).
# Build:  pyinstaller packaging/pickperfect.spec --noconfirm
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
datas, binaries, hidden = [], [], []
for pkg in ("mediapipe", "onnxruntime", "rawpy", "cv2"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h

datas += [
    (str(ROOT / "models"), "models"),
    (str(ROOT / "src" / "pickperfect" / "app" / "assets"), "assets"),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."),
    (str(ROOT / "LICENSE"), "."),
]

a = Analysis(
    [str(ROOT / "packaging" / "pickperfect_app.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden + ["exifread", "PIL.Image"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore"],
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
