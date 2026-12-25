"""PickPerfect desktop app (Windows first)."""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import (QAbstractListModel, QModelIndex, QObject, QRect, QRunnable, QSettings, QSize, Qt,
                            QThread, QThreadPool, QTimer, Signal)
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem, QInputDialog, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QProgressDialog, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
                               QMenu, QStackedWidget, QStyle, QToolButton, QStyledItemDelegate, QTabBar, QVBoxLayout, QWidget)

from .. import __version__, overrides
from ..decide import DUPLICATE, KEEP, REJECT, REVIEW
from ..presets import PRESETS, get_preset
from ..scan import (ScanResult, apply_folders, apply_xmp, final_verdict, find_images, has_moves, scan, thumb_path,
                    undo_folders, write_report)
from . import theme

APP_NAME = "PickPerfect"
ORG = "PickPerfect"


def resource(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    p = base / "assets" / name
    return p if p.exists() else Path(__file__).resolve().parent / "assets" / name


# ----------------------------------------------------------------- scanning


class ScanWorker(QObject):
    progress = Signal(int, int)
    photo = Signal(str, str, str, str)    # path, first-look verdict, stage, reason (for the live strip)
    stage = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, folder: Path, shoot: str, strictness: str, recursive: bool):
        super().__init__()
        self.folder, self.shoot, self.strictness, self.recursive = folder, shoot, strictness, recursive
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _on_photo(self, path: str, m: dict | None) -> None:
        """First look at each photo as it is read: light, focus and eyes against the photos read so far."""
        from ..decide import make_ctx, quick_verdict

        if m is None:
            self.photo.emit(path, "error", "", "Can't read this file")
            return
        self._seen[path] = m
        n = len(self._seen)
        if self._ctx is None or n in (5, 10, 20) or n % 40 == 0:
            try:
                self._ctx = make_ctx(self._seen, self._preset, people=False)
            except Exception:
                return
        try:
            v = quick_verdict(m, self._preset, self._ctx, path)
        except Exception:
            return
        self.photo.emit(path, v.verdict, v.stage or "", v.reasons[0] if v.reasons else "")

    def run(self) -> None:
        try:
            style = QSettings(ORG, APP_NAME).value("wedding_style", "Tamil Hindu")
            self._preset = get_preset(self.shoot, self.strictness, style)
            self._seen: dict[str, dict] = {}
            self._ctx = None
            self.stage.emit("Stages 1-3: reading every photo for light, focus and eyes")
            res = scan(self.folder, self._preset, recursive=self.recursive,
                       progress=lambda d, t, _n: self.progress.emit(d, t), cancel=lambda: self._stop,
                       thumbnails=True, on_photo=self._on_photo, on_stage=self.stage.emit)
            write_report(res)
            self.finished.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ----------------------------------------------------------------- results model


class Item:
    __slots__ = ("path", "name", "verdict", "reasons", "group", "group_size", "best", "error", "taste", "checked",
                 "people", "star", "settings", "rank", "confidence", "doubts", "fix", "stage", "gpos", "tags")

    def __init__(self, path, name, verdict, reasons, group=None, group_size=1, best=False, error=None, taste=None,
                 checked="", people="", star=None, settings=""):
        self.path, self.name, self.verdict, self.reasons = path, name, verdict, reasons
        self.group, self.group_size, self.best, self.error = group, group_size, best, error
        self.taste = taste
        self.checked = checked    # what was checked and found fine, in words
        self.people = people      # e.g. "12 people · 9 smiling"
        self.star = star          # ⭐ very important moment, e.g. "Thali (mangalsutra) tying"
        self.settings = settings  # "1/250 s · f/2.8 · ISO 800 · 85 mm"
        self.rank = 0             # place in its similar group, 1 = best
        self.confidence = 1.0     # how sure the app is (1 = sure)
        self.doubts: list[str] = []
        self.fix: dict = {}       # {"exposure": +1.8} or {"straighten": -2.1}
        self.stage = ""           # the stage that flagged it
        self.gpos = ""            # "first" / "middle" / "last" / "only" inside a similar group, in view order
        self.tags: list[str] = []   # Detail shot, Candid, Posed, Kids, Elders


def people_text(m: dict) -> str:
    from ..decide import people_summary

    n, smiling, read = people_summary(m)
    if not n:
        return ""
    text = "1 person" if n == 1 else f"{n} people"
    if read:
        text += f"  ·  {smiling} of {read} smiling" if read > 1 else ("  ·  smiling" if smiling else "  ·  not smiling")
    return text


def _settings(m: dict) -> str:
    from ..decide import settings_text

    try:
        return settings_text(m)
    except Exception:
        return ""


def checked_text(m: dict) -> str:
    """Say only what was really checked: never "eyes open" on a photo with no people."""
    from ..decide import _main_faces

    faces = _main_faces(m)
    if faces:
        n = len(faces)
        return f"Sharp, well exposed, eyes open on {'the face' if n == 1 else f'all {n} main faces'}."
    subj = m.get("subject")
    if subj and subj.get("label"):
        return f"Sharp and well exposed. No faces; the main subject ({subj['label']}) is in focus."
    return "Sharp and well exposed. No faces in this photo."


class ThumbLoader(QRunnable):
    def __init__(self, key: str, file: Path, sink: "ThumbSink"):
        super().__init__()
        self.key, self.file, self.sink = key, file, sink

    def run(self) -> None:
        img = QImage(str(self.file))
        self.sink.loaded.emit(self.key, img)


class ThumbSink(QObject):
    loaded = Signal(str, QImage)


class ResultsModel(QAbstractListModel):
    def __init__(self, folder: Path):
        super().__init__()
        self.folder = folder
        self.all: list[Item] = []
        self.rows: list[Item] = []
        self._row_of: dict[str, int] = {}
        self.filter = "all"
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._pending: set[str] = set()
        self._sink = ThumbSink()
        self._sink.loaded.connect(self._on_loaded)
        self._pool = QThreadPool.globalInstance()

    def set_items(self, items: list[Item]) -> None:
        self.beginResetModel()
        self.all = items
        self._apply()
        self.endResetModel()

    def set_filter(self, f: str) -> None:
        self.beginResetModel()
        self.filter = f
        self._apply()
        self.endResetModel()

    def _apply(self) -> None:
        self.rows = self.all if self.filter == "all" else [i for i in self.all if i.verdict == self.filter]
        if self.filter == REVIEW:
            # least sure first: the photos that most need the photographer's eye
            self.rows = sorted(self.rows, key=lambda i: (i.confidence, i.name.lower()))
        self._row_of = {it.path: r for r, it in enumerate(self.rows)}
        # which tiles share a green box: neighbours from the same similar group
        for r, it in enumerate(self.rows):
            if it.group is None or it.group_size < 2:
                it.gpos = ""
                continue
            prev_same = r > 0 and self.rows[r - 1].group == it.group
            next_same = r + 1 < len(self.rows) and self.rows[r + 1].group == it.group
            it.gpos = {(False, False): "only", (False, True): "first", (True, True): "middle",
                       (True, False): "last"}[(prev_same, next_same)]

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        it = self.rows[index.row()]
        if role == Qt.UserRole:
            return it
        if role == Qt.DisplayRole:
            return it.name
        if role == Qt.DecorationRole:
            return self.pixmap(it.path)
        return None

    def pixmap(self, path: str) -> QPixmap | None:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        if path not in self._pending:
            f = thumb_path(self.folder, path)
            if f.exists():
                self._pending.add(path)
                self._pool.start(ThumbLoader(path, f, self._sink))
        return None

    def _on_loaded(self, key: str, img: QImage) -> None:
        self._pending.discard(key)
        if img.isNull():
            return
        self._cache[key] = QPixmap.fromImage(img)
        while len(self._cache) > 800:
            self._cache.popitem(last=False)
        r = self._row_of.get(key)
        if r is not None:
            ix = self.index(r)
            self.dataChanged.emit(ix, ix, [Qt.DecorationRole])

    def refresh(self, item: Item) -> None:
        r = self._row_of.get(item.path)
        if r is not None:
            ix = self.index(r)
            self.dataChanged.emit(ix, ix)


class TileDelegate(QStyledItemDelegate):
    W, H = 220, 206

    def sizeHint(self, option, index):
        return QSize(self.W, self.H)

    def paint(self, p: QPainter, option, index):
        it: Item = index.data(Qt.UserRole)
        r = option.rect.adjusted(6, 6, -6, -6)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if it.gpos:
            # one green box around each group of similar frames
            g = QColor(theme.GROUP)
            band = option.rect.adjusted(0 if it.gpos in ("middle", "last") else 2, 1,
                                        0 if it.gpos in ("first", "middle") else -2, -1)
            tint = QColor(g)
            tint.setAlpha(34)
            p.fillRect(band, tint)
            p.setPen(g)
            p.drawLine(band.topLeft(), band.topRight())
            p.drawLine(band.bottomLeft(), band.bottomRight())
            if it.gpos in ("first", "only"):
                p.drawLine(band.topLeft(), band.bottomLeft())
            if it.gpos in ("last", "only"):
                p.drawLine(band.topRight(), band.bottomRight())
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        p.fillPath(path, QColor(theme.CARD))
        if it.gpos and it.best and it.verdict == KEEP:
            pen = p.pen()
            pick = QColor(theme.PICK)
            from PySide6.QtGui import QPen

            p.setPen(QPen(pick, 3))
            p.drawPath(path)
            p.setPen(pen)
        if selected:
            p.setPen(QColor(theme.ACCENT))
            p.drawPath(path)
        img_r = QRect(r.x() + 8, r.y() + 8, r.width() - 16, r.height() - 62)
        pm: QPixmap | None = index.data(Qt.DecorationRole)
        if pm is not None:
            scaled = pm.scaled(img_r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = img_r.x() + (img_r.width() - scaled.width()) // 2
            y = img_r.y() + (img_r.height() - scaled.height()) // 2
            p.drawPixmap(x, y, scaled)
        else:
            p.fillRect(img_r, QColor(theme.PANEL))
            if it.verdict == "error":
                p.setPen(QColor(theme.MUTED))
                p.drawText(img_r, Qt.AlignCenter, "Can't read this file")
        if it.doubts and it.verdict in (REVIEW, KEEP, REJECT):
            # how sure the app is, on doubtful photos only
            cb = QRect(img_r.right() - 50, img_r.y() + 6, 44, 20)
            cp = QPainterPath()
            cp.addRoundedRect(cb, 10, 10)
            p.fillPath(cp, QColor(0, 0, 0, 160))
            p.setPen(QColor("#FFFFFF"))
            cf = QFont(p.font())
            cf.setPointSizeF(8)
            p.setFont(cf)
            p.drawText(cb, Qt.AlignCenter, f"{it.confidence:.0%}")
        if it.star:
            badge = QRect(img_r.x() + 6, img_r.y() + 6, 26, 26)
            bp = QPainterPath()
            bp.addEllipse(badge)
            p.fillPath(bp, QColor(theme.STAR or theme.ACCENT))
            p.setPen(QColor(theme.ON_ACCENT))
            bf = QFont(p.font())
            bf.setBold(True)
            bf.setPointSizeF(11)
            p.setFont(bf)
            p.drawText(badge, Qt.AlignCenter, "★")
        # verdict pill
        col = QColor(theme.VERDICT_COLOR.get(it.verdict, theme.ERROR))
        pill = QRect(r.x() + 8, r.bottom() - 48, 76, 22)
        pp = QPainterPath()
        pp.addRoundedRect(pill, 11, 11)
        p.fillPath(pp, col)
        p.setPen(QColor("#0B0C10"))
        f = QFont(p.font())
        f.setBold(True)
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.drawText(pill, Qt.AlignCenter, theme.VERDICT_LABEL.get(it.verdict, it.verdict))
        # name and burst badge
        p.setPen(QColor(theme.MUTED))
        f.setBold(False)
        p.setFont(f)
        name_r = QRect(pill.right() + 8, pill.y(), r.right() - pill.right() - 12, 22)
        p.setPen(QColor(theme.TEXT))
        p.drawText(name_r, Qt.AlignVCenter | Qt.AlignLeft, p.fontMetrics().elidedText(it.name, Qt.ElideMiddle, name_r.width()))
        if it.group_size > 1:
            sub_r = QRect(r.x() + 10, pill.bottom() + 2, r.width() - 20, 20)
            if it.best and it.rank > 1:
                p.setPen(QColor(theme.PICK))
                p.drawText(sub_r, Qt.AlignVCenter | Qt.AlignLeft, f"★ Pick {it.rank} of {it.group_size} similar")
            elif it.best:
                p.setPen(QColor(theme.PICK))
                p.drawText(sub_r, Qt.AlignVCenter | Qt.AlignLeft, f"★ Best of {it.group_size} similar")
            else:
                p.setPen(QColor(theme.MUTED))
                p.drawText(sub_r, Qt.AlignVCenter | Qt.AlignLeft, f"One of {it.group_size} similar")
        p.restore()


# ----------------------------------------------------------------- pages


def _label(text: str, obj: str | None = None, wrap: bool = False) -> QLabel:
    l = QLabel(text)
    if obj:
        l.setObjectName(obj)
    l.setWordWrap(wrap)
    return l


class DropZone(QFrame):
    folder_chosen = Signal(Path)

    def __init__(self):
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)
        self.setMinimumHeight(170)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        self.title = _label("Drop a shoot folder here", "h2")
        self.title.setAlignment(Qt.AlignCenter)
        self.sub = _label("RAW (CR3, NEF, ARW, RAF, ORF, RW2, DNG…), JPEG, HEIC / HIF, TIFF, PNG and more", "muted")
        self.sub.setAlignment(Qt.AlignCenter)
        btn = QPushButton("Choose folder…")
        btn.clicked.connect(self._browse)
        lay.addWidget(self.title)
        lay.addWidget(self.sub)
        lay.addSpacing(8)
        lay.addWidget(btn, alignment=Qt.AlignCenter)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose the shoot folder")
        if d:
            self.folder_chosen.emit(Path(d))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            self.setProperty("hover", True)
            self.style().polish(self)
            e.acceptProposedAction()

    def dragLeaveEvent(self, e):
        self.setProperty("hover", False)
        self.style().polish(self)

    def dropEvent(self, e):
        self.setProperty("hover", False)
        self.style().polish(self)
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.folder_chosen.emit(p)
                return


class GalleryWorker(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, photos: list[Path], out: Path, title: str, sections: list[str] | None = None,
                 fixes: dict | None = None):
        super().__init__()
        self.photos, self.out, self.title, self.sections, self.fixes = photos, out, title, sections, fixes

    def run(self):
        from ..gallery import export_gallery

        try:
            self.finished.emit(export_gallery(self.photos, self.out, self.title,
                                              progress=lambda d, t: self.progress.emit(d, t),
                                              sections=self.sections, fixes=self.fixes))
        except Exception as e:
            self.failed.emit(str(e))


class _FnWorker(QObject):
    """Runs one function on a worker thread; the function gets a progress(done, total) callback."""
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.finished.emit(self.fn(lambda d, t: self.progress.emit(d, t)))
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class SecondAIDialog(QDialog):
    """Second AI server: address, key (stored encrypted), model, price and spending limit."""

    def __init__(self, parent=None):
        from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QSpinBox

        from .. import second_ai as sa

        super().__init__(parent)
        self.sa = sa
        self.setWindowTitle(f"{APP_NAME} · Second AI")
        self.resize(560, 420)
        st = sa.load_settings()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.addWidget(_label("Second AI for doubtful photos", "h2"))
        lay.addWidget(_label("Off by default. When on, only photos the app is unsure about are sent, as small JPG "
                             "copies. Use a server you trust, for example Qwen on a GPU rented by the hour in India.",
                             "muted", wrap=True))
        form = QFormLayout()
        self.enabled = QCheckBox("Use the second AI")
        self.enabled.setChecked(st.enabled)
        self.url = QLineEdit(st.url)
        self.url.setPlaceholderText("https://your-server:8000/v1")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setPlaceholderText("saved (hidden)" if st.key_blob else "API key, if the server needs one")
        self.model = QLineEdit(st.model)
        self.price = QDoubleSpinBox()
        self.price.setRange(0, 100000)
        self.price.setPrefix("₹ ")
        self.price.setValue(st.price_per_hour)
        self.speed = QSpinBox()
        self.speed.setRange(1, 100000)
        self.speed.setValue(st.photos_per_hour)
        self.limit = QDoubleSpinBox()
        self.limit.setRange(0, 1000000)
        self.limit.setPrefix("₹ ")
        self.limit.setValue(st.limit)
        form.addRow("", self.enabled)
        form.addRow("Server address", self.url)
        form.addRow("Key", self.key)
        form.addRow("Model", self.model)
        form.addRow("Server price per hour", self.price)
        form.addRow("Photos per hour", self.speed)
        form.addRow("Spending limit per shoot", self.limit)
        lay.addLayout(form)
        self.status = _label("", "muted", wrap=True)
        lay.addWidget(self.status)
        btns = QHBoxLayout()
        test = QPushButton("Test connection")
        test.clicked.connect(self._test)
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addWidget(test)
        btns.addStretch()
        btns.addWidget(cancel)
        btns.addWidget(save)
        lay.addLayout(btns)

    def _settings(self):
        st = self.sa.load_settings()
        st.enabled, st.url, st.model = self.enabled.isChecked(), self.url.text().strip(), self.model.text().strip()
        st.price_per_hour, st.photos_per_hour, st.limit = self.price.value(), self.speed.value(), self.limit.value()
        return st

    def _save(self):
        self.sa.save_settings(self._settings(), self.key.text() if self.key.text() else None)
        self.accept()

    def _test(self):
        st = self._settings()
        if self.key.text():
            st.key_blob = self.sa._protect(self.key.text().encode())
        self.status.setText("Testing…")
        QApplication.processEvents()
        err = self.sa.test_connection(st)
        self.status.setText("✓ The server answered." if not err else f"✗ {err}")


class SortTeachDialog(QDialog):
    """Teach me by sorting: Keep or Reject (with a quick reason) on a bulk unsorted folder.
    The app learns live, guesses first after about 100 photos and shows how often it matches."""

    def __init__(self, parent=None):
        from ..reasons import QUICK_REASONS

        super().__init__(parent)
        self.setWindowTitle("Teach me by sorting")
        self.setMinimumSize(1040, 780)
        self.setStyleSheet(f"QDialog {{ background: {theme.BG}; }}")
        self.session = None
        self.paths: list[str] = []
        self.i = 0
        self.images: dict[str, QImage] = {}
        self.sink = ThumbSink()
        self.sink.loaded.connect(self._loaded, Qt.QueuedConnection)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 18)
        top = QHBoxLayout()
        self.head = _label("Teach me by sorting", "h2")
        top.addWidget(self.head)
        top.addStretch()
        self.score = _label("", None)
        self.score.setStyleSheet(f"color: {theme.ACCENT}; font-weight: 600;")
        top.addWidget(self.score)
        lay.addLayout(top)
        self.info = _label("Choose a folder of photos that are not sorted yet. Press Keep or Reject for each, like "
                           "you normally cull. PickPerfect learns while you work; after about 100 photos it starts "
                           "guessing first and shows how often it matches you.", "muted", wrap=True)
        lay.addWidget(self.info)
        self.photo = QLabel()
        self.photo.setAlignment(Qt.AlignCenter)
        self.photo.setMinimumHeight(420)
        self.photo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.photo, 1)
        self.guess_lbl = _label("", None)
        self.guess_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.guess_lbl)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.hide()
        lay.addWidget(self.bar)
        main = QHBoxLayout()
        self.keep_btn = QPushButton("Keep  (P)")
        self.keep_btn.setObjectName("keep")
        self.keep_btn.clicked.connect(lambda: self._answer(True, None))
        main.addWidget(self.keep_btn)
        self.back_btn = QPushButton("← Back")
        self.back_btn.clicked.connect(self._back)
        main.addWidget(self.back_btn)
        main.addStretch()
        main.addWidget(_label("Reject because:", "muted"))
        lay.addLayout(main)
        grid = QGridLayout()
        self.reason_btns = []
        for n, key in enumerate(QUICK_REASONS):
            b = QPushButton(f"{n + 1 if n < 9 else ''}  {QUICK_REASONS[key][0]}".strip())
            b.setObjectName("reject")
            b.clicked.connect(lambda _=False, k=key: self._answer(False, k))
            if n < 9:
                b.setShortcut(str(n + 1))
            grid.addWidget(b, n // 4, n % 4)
            self.reason_btns.append(b)
        rej = QPushButton("Reject  (X)")
        rej.setObjectName("reject")
        rej.clicked.connect(lambda: self._answer(False, None))
        grid.addWidget(rej, (len(QUICK_REASONS)) // 4, len(QUICK_REASONS) % 4)
        self.reason_btns.append(rej)
        lay.addLayout(grid)
        bottom = QHBoxLayout()
        choose = QPushButton("Choose folder…")
        choose.clicked.connect(self._choose)
        bottom.addWidget(choose)
        bottom.addStretch()
        self.done_btn = QPushButton("Finish and learn")
        self.done_btn.setObjectName("primary")
        self.done_btn.clicked.connect(self._finish)
        bottom.addWidget(self.done_btn)
        lay.addLayout(bottom)
        self.keep_btn.setShortcut("P")
        rej.setShortcut("X")
        self._enable(False)

    def _enable(self, on: bool):
        for b in [self.keep_btn, self.back_btn] + self.reason_btns:
            b.setEnabled(on)

    def _choose(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of unsorted photos")
        if not d:
            return
        self.bar.show()
        self.bar.setRange(0, 0)
        self.info.setText("Reading the photos (the first time takes a while; it is saved for next time)…")
        folder = Path(d)
        self._thread = QThread()
        self._worker = _FnWorker(lambda prog: scan(folder, get_preset("wedding"), progress=lambda a, b, _k: prog(a, b),
                                                   use_style=False))
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(lambda a, b: (self.bar.setRange(0, max(b, 1)), self.bar.setValue(a)),
                                      Qt.QueuedConnection)
        self._worker.finished.connect(self._scanned, Qt.QueuedConnection)
        self._worker.failed.connect(lambda e: self.info.setText(f"Could not read the folder: {e}"), Qt.QueuedConnection)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _scanned(self, res):
        from ..sortteach import SortSession
        from ..style import TeachStore

        self.bar.hide()
        st = TeachStore()
        known = {p for p, _l, _m in st.all()}
        st.close()
        times = {p: (m.get("capture_time") or "") for p, m in res.measurements.items()}
        self.paths = sorted((p for p in res.measurements if p not in known), key=lambda p: (times[p], p))
        if self.session:
            self.session.close()
        self.session = SortSession(res.measurements, res.verdicts)
        self.session.retrain()
        self.i = 0
        if not self.paths:
            self.info.setText("Every photo in this folder is already sorted. Choose another folder.")
            return
        self.info.setText(f"{len(self.paths):,} photos to sort. Keep (P), or a reason button (1-9) to reject.")
        self._enable(True)
        self._show()

    def _show(self):
        if self.i >= len(self.paths):
            self.photo.setText("All done. Press \"Finish and learn\".")
            self._enable(False)
            self.back_btn.setEnabled(True)
            return
        p = self.paths[self.i]
        self.head.setText(f"Photo {self.i + 1:,} of {len(self.paths):,}")
        for q in self.paths[self.i:self.i + 3]:
            if q not in self.images:
                self.images[q] = QImage()
                QThreadPool.globalInstance().start(DetailLoader(q, self.sink))
        self._paint()
        g = self.session.guess(p) if self.session else None
        if g:
            col = theme.KEEP if g[0] == KEEP else theme.REJECT
            self.guess_lbl.setText(f'My guess: <b style="color:{col}">{"Keep" if g[0] == KEEP else "Reject"}</b> '
                                   f'({g[1]:.0%} sure)')
        else:
            left = max(0, 100 - (self.session.answers if self.session else 0))
            self.guess_lbl.setText(f"Learning… I start guessing after {left} more photos." if left else
                                   "Learning… I need at least 30 kept and 30 rejected photos to start guessing.")
        r = self.session.match_rate() if self.session else None
        self.score.setText(f"Matches you {r:.0%} of the last {len(self.session.recent)}" if r is not None else
                           (f"{self.session.answers:,} sorted" if self.session else ""))

    def _paint(self):
        if self.i >= len(self.paths):
            return
        img = self.images.get(self.paths[self.i])
        if img is None or img.isNull():
            self.photo.setText("Loading…")
        else:
            self.photo.setPixmap(QPixmap.fromImage(img).scaled(self.photo.size(), Qt.KeepAspectRatio,
                                                               Qt.SmoothTransformation))

    def _loaded(self, path: str, img: QImage):
        self.images[path] = img
        if len(self.images) > 12:
            for k in list(self.images)[:4]:
                if k not in self.paths[self.i:self.i + 3]:
                    self.images.pop(k, None)
        if self.i < len(self.paths) and path == self.paths[self.i]:
            self._paint()

    def _answer(self, keep: bool, reason: str | None):
        if not self.session or self.i >= len(self.paths):
            return
        self.session.answer(self.paths[self.i], keep, reason)
        self.i += 1
        self._show()

    def _back(self):
        if self.i > 0:
            self.i -= 1
            self._show()

    def _finish(self):
        from .. import style

        if self.session:
            self.session.close()
            self.session = None
        try:
            style.train_all()
            QMessageBox.information(self, APP_NAME, "Learned your style. The next cull uses it.")
        except Exception as e:
            QMessageBox.information(self, APP_NAME, f"Saved your answers. To learn, it still needs more: {e}")
        self.accept()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._paint()

    def reject(self):
        if self.session:
            self.session.close()
            self.session = None
        super().reject()


class TeachWorker(QObject):
    """Step 1 (analyse the examples and find the puzzling rejects) or step 3 (train)."""

    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, kept: list[Path] | None = None, rejected: list[Path] | None = None, step: str = "analyse"):
        super().__init__()
        self.kept, self.rejected, self.step = kept or [], rejected or [], step
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        from .. import style

        try:
            if self.step == "analyse":
                style.analyse_examples(self.kept, self.rejected, progress=lambda d, t: self.progress.emit(d, t),
                                       cancel=lambda: self._stop)
                if self._stop:
                    self.finished.emit([])
                    return
                style.train_from_store()   # a first guess, used to order the questions
                self.finished.emit(style.questions())
            else:
                model, _ = style.train_all()
                self.finished.emit(model)
        except ValueError as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit("Something went wrong while learning.\n\n" + traceback.format_exc(limit=3))


def _preview_image(path: str, long_side: int = 1400) -> QImage:
    """A photo's preview as a QImage (works for RAW files too)."""
    import cv2

    from ..imageio import load_for_analysis

    bgr = load_for_analysis(path).bgr
    h, w = bgr.shape[:2]
    k = long_side / max(h, w)
    if k < 1:
        bgr = cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class PreviewLoader(QRunnable):
    def __init__(self, path: str, sink: "ThumbSink"):
        super().__init__()
        self.path, self.sink = path, sink

    def run(self) -> None:
        try:
            img = _preview_image(self.path)
        except Exception:
            img = QImage()
        self.sink.loaded.emit(self.path, img)


class DetailLoader(QRunnable):
    """The larger analysis image, for zooming into faces."""

    def __init__(self, path: str, sink: "ThumbSink"):
        super().__init__()
        self.path, self.sink = path, sink

    def run(self) -> None:
        try:
            import cv2

            from ..imageio import load_for_analysis

            bgr = load_for_analysis(self.path).detail
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        except Exception:
            img = QImage()
        self.sink.loaded.emit(self.path, img)


def face_crops(img: QImage, faces: list[dict], limit: int = 6) -> list[tuple[QPixmap, str]]:
    """Each main face cut out of the photo with room around it, biggest first."""
    out = []
    if img.isNull():
        return out
    W, H = img.width(), img.height()
    for f in sorted(faces, key=lambda f: -f["box"][2])[:limit]:
        x, y, w, h = f["box"]
        cx, cy, side = (x + w / 2) * W, (y + h / 2) * H, max(w * W, h * H) * 1.5
        r = QRect(int(cx - side / 2), int(cy - side / 2), int(side), int(side)).intersected(QRect(0, 0, W, H))
        if r.width() < 8:
            continue
        pm = QPixmap.fromImage(img.copy(r)).scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if f.get("eyes_closed"):
            note = "eyes closed"
        elif f.get("one_eye_closed"):
            note = "one eye closed"
        elif (f.get("open") or 0.0) < 0:
            note = "looking down or half closed"
        elif f.get("blink_left") is not None:
            note = "eyes open"
        else:
            note = ""
        if f.get("smile") is not None:
            note += (" · " if note else "") + ("smiling" if f["smile"] >= 0.35 else "not smiling")
        out.append((pm, note))
    return out


class CloserDialog(QDialog):
    """Look closer: similar frames side by side, with every face zoomed in."""

    decided = Signal(str, str)     # path, verdict

    def __init__(self, items: list["Item"], measurements: dict[str, dict], parent=None):
        super().__init__(parent)
        self.items = items[:6]
        self.measurements = measurements
        self.setWindowTitle(f"{APP_NAME} · " + ("Compare similar frames" if len(items) > 1 else "Look closer"))
        self.resize(min(1500, 260 + 330 * len(self.items)), 820)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        head = ("Similar frames side by side. Faces are zoomed in below each photo, so you can check eyes and "
                "expressions." if len(self.items) > 1 else "Every face zoomed in, so you can check eyes and focus.")
        if len(items) > 6:
            head += f" Showing 6 of {len(items)}."
        lay.addWidget(_label(head, "muted", wrap=True))
        row = QHBoxLayout()
        self.cols: dict[str, tuple[QLabel, QHBoxLayout, QLabel]] = {}
        for it in self.items:
            card = QFrame()
            card.setObjectName("card")
            col = QVBoxLayout(card)
            col.setContentsMargins(10, 10, 10, 10)
            pic = QLabel("Loading…")
            pic.setAlignment(Qt.AlignCenter)
            pic.setMinimumSize(280, 220)
            pic.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            col.addWidget(pic, 1)
            col.addWidget(_label(it.name + ("   ★ best" if it.best else ""), "h3"))
            verdict = _label("", None)
            col.addWidget(verdict)
            text = "<br>".join(it.reasons[:3]) or it.checked
            if len(self.items) > 1 and it is not self.items[0]:
                from ..decide import why_not

                lines = why_not(self.items[0].path, it.path, measurements)
                text += (f'<br><b style="color:{theme.TEXT}">Why not this one?</b><br>' +
                         "<br>".join(f"• {l}" for l in lines))
            why = _label(text, "muted", wrap=True)
            why.setTextFormat(Qt.RichText)
            col.addWidget(why)
            faces = QHBoxLayout()
            col.addLayout(faces)
            btns = QHBoxLayout()
            for key, text, obj in [(KEEP, "Keep", "keep"), (REJECT, "Reject", "reject")]:
                b = QPushButton(text)
                b.setObjectName(obj)
                b.clicked.connect(lambda _=False, p=it.path, k=key: self._decide(p, k))
                btns.addWidget(b)
            col.addLayout(btns)
            row.addWidget(card)
            self.cols[it.path] = (pic, faces, verdict)
            self._show_verdict(it)
        lay.addLayout(row, 1)
        close = QPushButton("Done")
        close.clicked.connect(self.accept)
        lay.addWidget(close, alignment=Qt.AlignRight)
        self.sink = ThumbSink()
        self.sink.loaded.connect(self._loaded, Qt.QueuedConnection)
        self.images: dict[str, QImage] = {}
        for it in self.items:
            QThreadPool.globalInstance().start(DetailLoader(it.path, self.sink))

    def _show_verdict(self, it: "Item"):
        col = theme.VERDICT_COLOR.get(it.verdict, theme.ERROR)
        self.cols[it.path][2].setText(f'<span style="color:{col}; font-weight:600">'
                                      f'{theme.VERDICT_LABEL.get(it.verdict, it.verdict)}</span>')

    def _decide(self, path: str, verdict: str):
        self.decided.emit(path, verdict)
        for it in self.items:
            if it.path == path:
                self._show_verdict(it)

    def _loaded(self, path: str, img: QImage):
        if path not in self.cols:
            return
        self.images[path] = img
        pic, faces, _ = self.cols[path]
        if img.isNull():
            pic.setText("No preview")
            return
        self._fit(path)
        for pm, note in face_crops(img, self.measurements.get(path, {}).get("faces") or []):
            box = QVBoxLayout()
            lab = QLabel()
            lab.setPixmap(pm)
            box.addWidget(lab)
            box.addWidget(_label(note, "muted"))
            faces.addLayout(box)
        faces.addStretch()

    def _fit(self, path: str):
        pic = self.cols[path][0]
        img = self.images.get(path)
        if img is not None and not img.isNull():
            pic.setPixmap(QPixmap.fromImage(img).scaled(pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        for p in self.images:
            self._fit(p)


class QuestionDialog(QDialog):
    """Teach me, step 2: "Why did you reject this one?" for photos the app
    could not explain by itself. Only asked while learning, never during a cull."""

    def __init__(self, paths: list[str], parent=None):
        super().__init__(parent)
        from .. import style
        from ..reasons import QUICK_REASONS, reason_label

        self.style, self.paths, self.i = style, paths, 0
        self.answers: dict[str, str] = {}
        self.images: dict[str, QImage] = {}
        self.unreadable: set[str] = set()
        self.setWindowTitle("Why did you reject these?")
        self.setMinimumSize(980, 760)
        self.setStyleSheet(f"QDialog {{ background: {theme.BG}; }} QLineEdit {{ background: {theme.CARD}; "
                           f"color: {theme.TEXT}; border: 1px solid {theme.BORDER}; border-radius: 8px; "
                           f"padding: 8px 10px; }} QLineEdit:focus {{ border-color: {theme.ACCENT}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(10)
        self.head = _label("", "h2")
        lay.addWidget(self.head)
        lay.addWidget(_label("PickPerfect could not tell by itself why you rejected this photo. Tell it once, "
                             "and it will look for the same thing in your future shoots. These questions only "
                             "come up while it is learning, never when you cull a shoot.", "muted", wrap=True))
        self.photo = QLabel()
        self.photo.setAlignment(Qt.AlignCenter)
        self.photo.setMinimumHeight(380)
        self.photo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.photo, 1)
        self.name = _label("", "muted")
        self.name.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.name)

        quick = QGridLayout()
        quick.setSpacing(8)
        keys = list(QUICK_REASONS)
        for n, key in enumerate(keys):
            b = QPushButton(f"{n + 1 if n < 9 else ''}  {QUICK_REASONS[key][0]}".strip())
            b.clicked.connect(lambda _=False, k=key: self._answer(k))
            if n < 9:
                b.setShortcut(QKeySequence(str(n + 1)))
            quick.addWidget(b, n // 4, n % 4)
        lay.addLayout(quick)

        # the photographer's own reasons from earlier answers, ready to reuse
        own = sorted({r for r in style_answers() if r.startswith("custom:")})[:8]
        self.own_row = QHBoxLayout()
        self.own_keys: set[str] = set()
        self.own_title = _label("Your own reasons:", "muted")
        self.own_title.hide()
        self.own_row.addWidget(self.own_title)
        self.own_row.addStretch()
        for key in own:
            self._add_own(key)
        lay.addLayout(self.own_row)

        typed = QHBoxLayout()
        self.text = QLineEdit()
        self.text.setPlaceholderText("Or type your own reason, e.g. \"bride not in the photo\" or \"flash did not fire\"")
        self.text.returnPressed.connect(self._typed)
        use = QPushButton("Use my words")
        use.clicked.connect(self._typed)
        typed.addWidget(self.text, 1)
        typed.addWidget(use)
        lay.addLayout(typed)

        nav = QHBoxLayout()
        self.back = QPushButton("← Back")
        self.back.clicked.connect(self._back)
        skip = QPushButton("Not sure / skip")
        skip.setShortcut(QKeySequence("S"))
        skip.clicked.connect(lambda: self._answer("skip"))
        done = QPushButton("Finish and learn")
        done.setObjectName("primary")
        done.clicked.connect(self.accept)
        nav.addWidget(self.back)
        nav.addStretch()
        nav.addWidget(skip)
        nav.addWidget(done)
        lay.addLayout(nav)

        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.sink = ThumbSink()
        self.sink.loaded.connect(self._loaded)
        self._show()

    def _add_own(self, key: str):
        from ..reasons import reason_label

        if key in self.own_keys:
            return
        self.own_keys.add(key)
        b = QPushButton(reason_label(key))
        b.clicked.connect(lambda _=False, k=key: self._answer(k))
        self.own_title.show()
        self.own_row.insertWidget(self.own_row.count() - 1, b)   # before the stretch

    def _request(self, i: int):
        if 0 <= i < len(self.paths) and self.paths[i] not in self.images:
            self.images[self.paths[i]] = QImage()   # mark as loading
            self.pool.start(PreviewLoader(self.paths[i], self.sink))

    def _loaded(self, path: str, img: QImage):
        self.images[path] = img
        if img.isNull():
            self.unreadable.add(path)
        if self.i < len(self.paths) and self.paths[self.i] == path:
            self._paint()

    def _paint(self):
        img = self.images.get(self.paths[self.i])
        if img is None or img.isNull():
            self.photo.setText("This photo could not be shown. Press Skip."
                               if self.paths[self.i] in self.unreadable else "Loading…")
            return
        pm = QPixmap.fromImage(img).scaled(self.photo.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.photo.setPixmap(pm)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.i < len(self.paths):
            self._paint()

    def _show(self):
        if self.i >= len(self.paths):
            self.accept()
            return
        path = self.paths[self.i]
        self.head.setText(f"Why did you reject this one?   {self.i + 1} of {len(self.paths)}")
        self.name.setText(Path(path).name)
        self.back.setEnabled(self.i > 0)
        self.text.clear()
        for j in (self.i, self.i + 1, self.i + 2):
            self._request(j)
        self._paint()

    def _answer(self, key: str):
        path = self.paths[self.i]
        self.style.save_answer(path, key)
        self.answers[path] = key
        if key.startswith("custom:"):
            self._add_own(key)
        self.i += 1
        self._show()

    def _typed(self):
        from ..reasons import custom_key

        t = self.text.text().strip()
        if len(t) >= 3:
            self._answer(custom_key(t))

    def _back(self):
        if self.i > 0:
            self.i -= 1
            self.style.save_answer(self.paths[self.i], None)
            self.answers.pop(self.paths[self.i], None)
            self._show()

    def done(self, r):
        self.pool.clear()
        super().done(r)


def style_answers() -> list[str]:
    from .. import style

    store = style.TeachStore()
    try:
        return list(store.answers().values())
    finally:
        store.close()


class TeachDialog(QDialog):
    """Teach me: learn the photographer's taste from photos they kept and rejected before."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from .. import style

        self.setWindowTitle("Teach PickPerfect your style")
        self.setMinimumSize(720, 560)
        self.setStyleSheet(f"QDialog {{ background: {theme.BG}; }} QListWidget {{ background: {theme.CARD}; "
                           f"border: 1px solid {theme.BORDER}; border-radius: 8px; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(_label("Teach me your style", "h2"))
        lay.addWidget(_label("Show PickPerfect photos you kept and photos you threw away in past shoots. "
                             "It learns what you like, on this PC only, and uses it to pick the best of every burst. "
                             "When it cannot tell why you rejected a photo, it asks you, so it can catch "
                             "the same thing in future shoots by itself. "
                             f"Aim for at least {style.GOOD_PER_SIDE} of each.", "muted", wrap=True))
        cols = QHBoxLayout()
        self.kept = self._column(cols, "Photos I kept", "Add a folder of kept photos")
        self.rejected = self._column(cols, "Photos I rejected / deleted", "Add a folder of rejected photos")
        lay.addLayout(cols, 1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.hide()
        self.status = _label("", "muted", wrap=True)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        btns = QHBoxLayout()
        self.reset_btn = QPushButton("Forget what it learned")
        self.reset_btn.clicked.connect(self._reset)
        btns.addWidget(self.reset_btn)
        self.ask_btn = QPushButton("Answer questions")
        self.ask_btn.setToolTip("Tell PickPerfect why you rejected the photos it could not explain")
        self.ask_btn.clicked.connect(self._ask)
        btns.addWidget(self.ask_btn)
        sort_btn = QPushButton("Teach me by sorting…")
        sort_btn.setToolTip("Sort an unsorted folder here (Keep / Reject with a reason); it learns while you work.")
        sort_btn.clicked.connect(lambda: (SortTeachDialog(self).exec(), self._show_current()))
        btns.addWidget(sort_btn)
        btns.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        self.train_btn = QPushButton("Learn my style")
        self.train_btn.setObjectName("primary")
        self.train_btn.clicked.connect(self._train)
        btns.addWidget(close)
        btns.addWidget(self.train_btn)
        lay.addLayout(btns)
        self.thread = None
        self.worker = None
        self._show_current()

    def _column(self, parent, title, add_text) -> QListWidget:
        box = QVBoxLayout()
        box.addWidget(_label(title))
        lst = QListWidget()
        box.addWidget(lst, 1)
        b = QPushButton(add_text)
        b.clicked.connect(lambda: self._add(lst))
        box.addWidget(b)
        parent.addLayout(box)
        return lst

    def _add(self, lst: QListWidget):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder")
        if d and not lst.findItems(d, Qt.MatchExactly):
            lst.addItem(d)

    def _show_current(self):
        from .. import style

        m = style.StyleModel.load()
        if m:
            i = m.info
            text = (f"Already learned from {i['kept']:,} kept and {i['rejected']:,} rejected photos "
                    f"({i['trained_at']}). On {i['holdout']:,} photos it had not seen, it agreed with you "
                    f"{i['holdout_balanced_accuracy']:.0%} of the time. Add more folders to improve it.")
            learned = i.get("reasons") or {}
            if learned:
                from ..reasons import reason_label

                text += "\n\nYour reasons it now looks for: " + ", ".join(
                    f"{reason_label(k).lower()} ({n})" for k, n in sorted(learned.items(), key=lambda kv: -kv[1]))
            self.status.setText(text)
        else:
            self.status.setText("Not trained yet.")
        self.reset_btn.setEnabled(m is not None)
        self.ask_btn.setEnabled(m is not None)

    def _paths(self, lst: QListWidget) -> list[Path]:
        return [Path(lst.item(i).text()) for i in range(lst.count())]

    def _train(self):
        kept, rejected = self._paths(self.kept), self._paths(self.rejected)
        if not kept or not rejected:
            QMessageBox.information(self, APP_NAME, "Add at least one folder of kept photos and one of rejected photos.")
            return
        self.status.setText("Looking at your photos… this can take a while for thousands of photos.")
        self._run(TeachWorker(kept, rejected, "analyse"), self._analysed)

    def _ask(self):
        from .. import style

        try:
            qs = style.questions()
        except Exception:
            qs = []
        if not qs:
            QMessageBox.information(self, APP_NAME, "No questions right now: PickPerfect can explain all your "
                                                    "rejected photos, or you answered them already.")
            return
        self._analysed(qs)

    def _run(self, worker: "TeachWorker", done):
        self.train_btn.setEnabled(False)
        self.ask_btn.setEnabled(False)
        self.bar.show()
        self.bar.setRange(0, 0)
        self.thread = QThread()
        self.worker = worker
        worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run)
        # queued: GUI updates must run on the window's thread, not the worker's
        worker.progress.connect(self._progress, Qt.QueuedConnection)
        worker.finished.connect(done, Qt.QueuedConnection)
        worker.failed.connect(self._failed, Qt.QueuedConnection)
        worker.finished.connect(self.thread.quit)
        worker.failed.connect(self.thread.quit)
        self.thread.start()

    def _progress(self, d: int, t: int):
        self.bar.setRange(0, max(t, 1))
        self.bar.setValue(d)
        self.status.setText(f"Looking at your photos: {d:,} of {t:,}")

    def _analysed(self, questions):
        self.bar.hide()
        if self.worker and self.worker._stop:
            return
        if questions:
            QuestionDialog(questions, self).exec()
        self.status.setText("Learning your style and your reasons…")
        self._run(TeachWorker(step="train"), self._done)

    def _done(self, _model):
        self.bar.hide()
        self.train_btn.setEnabled(True)
        self._show_current()

    def _failed(self, msg: str):
        self.bar.hide()
        self.train_btn.setEnabled(True)
        self.ask_btn.setEnabled(True)
        self.status.setText(msg)

    def _reset(self):
        from .. import style

        if QMessageBox.question(self, APP_NAME, "Forget everything PickPerfect learned about your style?") == QMessageBox.Yes:
            style.model_file().unlink(missing_ok=True)
            (style.data_dir() / "reasons.npz").unlink(missing_ok=True)
            store = style.TeachStore()
            store.reset()
            store.close()
            self._show_current()

    def reject(self):
        if self.worker:
            self.worker.stop()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(3000)
        super().reject()


def free_space_gb(folder: Path) -> float:
    import shutil

    try:
        return shutil.disk_usage(folder).free / 1e9
    except OSError:
        return 1e9


def space_needed_gb(n_photos: int) -> float:
    """Cache, thumbnails and logs: about 0.15 MB a photo plus room to work."""
    return n_photos * 0.15 / 1000 + 0.5


class BackupDialog(QDialog):
    """Asked before every run. The run starts only after the photographer ticks the box."""

    def __init__(self, folder: Path, n: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} · Before we start")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        lay.addWidget(_label("Do you have a backup of these photos?", "h2"))
        lay.setSizeConstraint(QVBoxLayout.SetFixedSize)
        lay.addWidget(_label(f"{folder}   ·   {n:,} photos", "muted"))
        text = _label(
            "PickPerfect never deletes a photo, even if the PC crashes: sorting and "
            "arranging only move files, and every move can be undone. Still, a memory card or hard drive can "
            "fail at any time, so keep a second copy of every shoot on another drive before you start.",
            None, wrap=True)
        text.setFixedWidth(520)
        lay.addWidget(text)
        self.ok = QCheckBox("Yes, I have a backup copy of these photos on another drive")
        lay.addWidget(self.ok)
        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.go = QPushButton("Start culling")
        self.go.setObjectName("primary")
        self.go.setEnabled(False)
        self.ok.toggled.connect(self.go.setEnabled)
        self.go.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(self.go)
        lay.addLayout(btns)


class HistoryDialog(QDialog):
    """Everything PickPerfect did, for every shoot, newest first."""

    def __init__(self, folder: Path | None = None, parent=None):
        super().__init__(parent)
        from ..history import describe, read_history

        self.setWindowTitle(f"{APP_NAME} · History")
        self.resize(860, 560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        entries = list(reversed(read_history(folder)))
        lay.addWidget(_label(f"History of {folder.name}" if folder else "History of all shoots", "h2"))
        if not entries:
            lay.addWidget(_label("Nothing yet. Every cull, sort, arrange, rating, gallery and undo is listed here.",
                                 "muted", wrap=True))
        table = QTableWidget(len(entries), 3)
        table.setHorizontalHeaderLabels(["When", "Shoot", "What happened"])
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setWordWrap(True)
        for r, e in enumerate(entries):
            when = e.get("when", "").replace("T", "  ")
            for c, val in enumerate([when, e.get("shoot_name", ""), describe(e)]):
                it = QTableWidgetItem(val)
                it.setToolTip(e.get("shoot", "") if c == 1 else val)
                table.setItem(r, c, it)
        table.resizeColumnsToContents()
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        lay.addWidget(table, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close, alignment=Qt.AlignRight)


def _profiles_active():
    try:
        from ..profiles import active

        return active()
    except Exception:
        return None


class ProfileDialog(QDialog):
    """Photographer profiles, taste packs and the setup checklist (for setting up each customer)."""

    def __init__(self, parent=None):
        from .. import profiles

        super().__init__(parent)
        self.pr = profiles
        self.setWindowTitle(f"{APP_NAME} · Photographer profiles")
        self.resize(640, 560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.addWidget(_label("Photographer profiles", "h2"))
        lay.addWidget(_label("Each photographer gets their own taste (Teach me), reasons, server and history. "
                             "Switch here before culling their shoot.", "muted", wrap=True))
        row = QHBoxLayout()
        self.pick = QComboBox()
        self.pick.activated.connect(self._switch)
        row.addWidget(self.pick, 1)
        new = QPushButton("New profile…")
        new.clicked.connect(self._new)
        row.addWidget(new)
        lay.addLayout(row)
        packs = QHBoxLayout()
        exp = QPushButton("Save taste pack…")
        exp.setToolTip("One small file with this photographer's learning, to copy to another laptop.\n"
                       "Server keys are never included.")
        exp.clicked.connect(self._export)
        imp = QPushButton("Load taste pack…")
        imp.clicked.connect(self._import)
        packs.addWidget(exp)
        packs.addWidget(imp)
        packs.addStretch()
        lay.addLayout(packs)
        lay.addWidget(_label("Setup checklist", "h3"))
        self.check = _label("", None, wrap=True)
        self.check.setTextFormat(Qt.RichText)
        lay.addWidget(self.check)
        lay.addStretch()
        close = QPushButton("Done")
        close.clicked.connect(self.accept)
        lay.addWidget(close, alignment=Qt.AlignRight)
        self._refresh()

    def _refresh(self):
        self.pick.clear()
        act = self.pr.active()
        for p in self.pr.all_profiles():
            self.pick.addItem(f"{p.name}  ·  {p.camera_brand}" + (f"  ·  {p.studio}" if p.studio else ""), p.slug)
        if act:
            self.pick.setCurrentIndex(max(0, self.pick.findData(act.slug)))
        lines = []
        for step, done, how in self.pr.setup_checklist():
            mark = f'<span style="color:{theme.KEEP}">✓</span>' if done else f'<span style="color:{theme.MUTED}">○</span>'
            lines.append(f"{mark}  {step}" + ("" if done else f'<br><span style="color:{theme.MUTED}">'
                                                              f'&nbsp;&nbsp;&nbsp;&nbsp;{how}</span>'))
        self.check.setText("<br>".join(lines))

    def _switch(self, i: int):
        self.pr.set_active(self.pick.itemData(i))
        self._refresh()

    def _new(self):
        from PySide6.QtWidgets import QFormLayout

        from ..important import WEDDING_STYLES

        d = QDialog(self)
        d.setWindowTitle("New photographer profile")
        f = QFormLayout(d)
        name, studio = QLineEdit(), QLineEdit()
        brand, wstyle = QComboBox(), QComboBox()
        brand.addItems(self.pr.CAMERA_BRANDS)
        wstyle.addItems(list(WEDDING_STYLES))
        f.addRow("Photographer name", name)
        f.addRow("Studio (optional)", studio)
        f.addRow("Camera brand", brand)
        f.addRow("Usual wedding style", wstyle)
        ok = QPushButton("Create")
        ok.setObjectName("primary")
        ok.clicked.connect(d.accept)
        f.addRow("", ok)
        if d.exec() != QDialog.Accepted:
            return
        try:
            self.pr.create(name.text(), brand.currentText(), studio.text(), wstyle.currentText())
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self._refresh()

    def _export(self):
        p = self.pr.active()
        if not p:
            QMessageBox.information(self, APP_NAME, "Make a profile first.")
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save taste pack", str(Path.home() / f"{p.slug}.ppk"),
                                             "Taste pack (*.ppk)")
        if out:
            try:
                path = self.pr.export_pack(p, Path(out))
                QMessageBox.information(self, APP_NAME, f"Saved {path.name}. Copy it to the other laptop and use "
                                        "Load taste pack there.")
            except Exception as e:
                QMessageBox.warning(self, APP_NAME, f"Could not save the taste pack:\n{e}")
        self._refresh()

    def _import(self):
        f, _ = QFileDialog.getOpenFileName(self, "Load taste pack", str(Path.home()), "Taste pack (*.ppk)")
        if f:
            try:
                p = self.pr.import_pack(Path(f))
                QMessageBox.information(self, APP_NAME, f"Loaded {p.name}'s taste. It is now the active profile.\n"
                                        "Type the second AI key again in Second AI settings if they use one.")
            except Exception as e:
                QMessageBox.warning(self, APP_NAME, f"Could not load the taste pack:\n{e}")
        self._refresh()


class HomePage(QWidget):
    start = Signal(Path, str, str, bool)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.setObjectName("page")
        self.settings = settings
        self.folder: Path | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(60, 40, 60, 40)
        outer.setSpacing(18)
        title = _label(APP_NAME, "title")
        teach = QPushButton("Teach me your style…")
        teach.clicked.connect(lambda: TeachDialog(self).exec())
        head = QHBoxLayout()
        head.addWidget(title)
        head.addStretch()
        hist = QPushButton("History")
        hist.setToolTip("Everything PickPerfect did: every shoot, date, Keep / Review / Reject counts and every move.")
        hist.clicked.connect(lambda: HistoryDialog(None, self).exec())
        head.addWidget(hist)
        self.profile_btn = QPushButton()
        self.profile_btn.setToolTip("Photographer profiles: each photographer's own taste, reasons and server.\n"
                                    "Save or load a taste pack, and the setup checklist.")
        self.profile_btn.clicked.connect(self._profiles)
        self._show_profile()
        head.addWidget(self.profile_btn)
        head.addWidget(teach)
        tag = _label("Finds blurry, shaky, closed-eye and duplicate photos, and picks the best of every burst. "
                     "Fully offline: your photos never leave this PC.", "muted", wrap=True)
        outer.addLayout(head)
        outer.addWidget(tag)
        self.notice = _label("", "muted", wrap=True)
        outer.addWidget(self.notice)

        self.drop = DropZone()
        self.drop.folder_chosen.connect(self.set_folder)
        outer.addWidget(self.drop)

        card = QFrame()
        card.setObjectName("card")
        grid = QVBoxLayout(card)
        grid.setContentsMargins(22, 18, 22, 18)
        grid.setSpacing(14)

        row1 = QHBoxLayout()
        row1.addWidget(_label("Type of shoot"))
        self.shoot = QComboBox()
        for key, p in PRESETS.items():
            self.shoot.addItem(p.label, key)
        last = settings.value("shoot", "wedding")
        self.shoot.setCurrentIndex(max(0, self.shoot.findData(last)))
        row1.addStretch()
        row1.addWidget(self.shoot)
        grid.addLayout(row1)

        from ..important import WEDDING_STYLES

        self.style_row = QWidget()
        rs = QHBoxLayout(self.style_row)
        rs.setContentsMargins(0, 0, 0, 0)
        rs.addWidget(_label("Wedding style"))
        rs.addStretch()
        self.wstyle = QComboBox()
        self.wstyle.setToolTip("Which rituals are the ⭐ very important moments (never rejected, best 2-3 kept).")
        for k in WEDDING_STYLES:
            self.wstyle.addItem(k, k)
        prof = _profiles_active()
        last_w = settings.value("wedding_style", prof.wedding_style if prof else "Tamil Hindu")
        self.wstyle.setCurrentIndex(max(0, self.wstyle.findData(last_w)))
        rs.addWidget(self.wstyle)
        grid.addWidget(self.style_row)
        self.shoot.currentIndexChanged.connect(lambda _i: self.style_row.setVisible(self.shoot.currentData() == "wedding"))
        self.style_row.setVisible(self.shoot.currentData() == "wedding")

        row2 = QHBoxLayout()
        row2.addWidget(_label("How strict"))
        row2.addStretch()
        self.strict_group = QButtonGroup(self)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        for i, (key, text) in enumerate([("gentle", "Gentle"), ("normal", "Normal"), ("strict", "Strict")]):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("seg", True)
            b.setProperty("key", key)
            self.strict_group.addButton(b, i)
            seg.addWidget(b)
        last_s = settings.value("strictness", "normal")
        for b in self.strict_group.buttons():
            b.setChecked(b.property("key") == last_s)
        row2.addLayout(seg)
        grid.addLayout(row2)

        self.recursive = QCheckBox("Include sub-folders")
        self.recursive.setChecked(settings.value("recursive", "false") == "true")
        grid.addWidget(self.recursive)
        self.overnight = QCheckBox("Overnight: keep the PC awake while it works, then put it to sleep when finished")
        self.overnight.setToolTip("For big shoots: start it before bed. Results are saved, and the PC sleeps when done.")
        grid.addWidget(self.overnight)
        outer.addWidget(card)

        bottom = QHBoxLayout()
        self.chosen = _label("No folder chosen yet", "muted")
        self.go = QPushButton("Start culling")
        self.go.setObjectName("primary")
        self.go.setEnabled(False)
        self.go.clicked.connect(self._go)
        bottom.addWidget(self.chosen, 1)
        self.undo_btn = QPushButton("Put photos back")
        self.undo_btn.setToolTip("Undo \"Sort into folders\" and \"Arrange\" for this shoot: every photo goes back "
                                 "to its old name and folder.")
        self.undo_btn.clicked.connect(self._undo)
        self.undo_btn.hide()
        bottom.addWidget(self.undo_btn)
        bottom.addWidget(self.go)
        outer.addLayout(bottom)
        outer.addStretch()
        foot = _label(f"Version {__version__}  ·  Nothing is ever deleted. Your RAW files are never changed.", "muted")
        outer.addWidget(foot)

    def set_folder(self, folder: Path) -> None:
        self.folder = folder
        n = len(find_images(folder, self.recursive.isChecked()))
        if n == 0 and not self.recursive.isChecked() and find_images(folder, True):
            self.recursive.setChecked(True)     # e.g. arranged into a folder per moment
            n = len(find_images(folder, True))
        self.undo_btn.setVisible(has_moves(folder))
        self.chosen.setText(f"{folder}   ·   {n:,} photos found")
        self.go.setEnabled(n > 0)
        if n == 0:
            self.chosen.setText(f"{folder}   ·   no photos found in this folder")

    def _undo(self):
        if not self.folder:
            return
        if QMessageBox.question(self, APP_NAME, "Put every photo of this shoot back to its old name and folder?\n\n"
                                "This undoes \"Sort into folders\" and \"Arrange\".") != QMessageBox.Yes:
            return
        try:
            n = undo_folders(self.folder)
            from ..history import log_event

            log_event(self.folder, "undo", files=n)
            QMessageBox.information(self, APP_NAME, f"Done. {n:,} files are back where they were.")
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Some files could not be moved back:\n{e}")
        self.set_folder(self.folder)

    def _show_profile(self):
        p = _profiles_active()
        self.profile_btn.setText(f"👤 {p.name}" if p else "👤 Set up a profile")

    def _profiles(self):
        ProfileDialog(self).exec()
        self._show_profile()
        p = _profiles_active()
        if p:
            self.wstyle.setCurrentIndex(max(0, self.wstyle.findData(p.wedding_style)))

    def _go(self):
        if not self.folder:
            return
        n = len(find_images(self.folder, self.recursive.isChecked()))
        need, free = space_needed_gb(n), free_space_gb(self.folder)
        if free < need:
            if QMessageBox.warning(
                    self, APP_NAME, f"The drive with this shoot is almost full: {free:.1f} GB free, and "
                    f"PickPerfect needs about {need:.1f} GB for its working files (previews and analysis).\n\n"
                    "Free some space first, or continue anyway?",
                    QMessageBox.Cancel | QMessageBox.Ignore, QMessageBox.Cancel) != QMessageBox.Ignore:
                return
        if BackupDialog(self.folder, n, self).exec() != QDialog.Accepted:
            return
        strict = self.strict_group.checkedButton().property("key") if self.strict_group.checkedButton() else "normal"
        shoot = self.shoot.currentData()
        self.settings.setValue("shoot", shoot)
        self.settings.setValue("strictness", strict)
        self.settings.setValue("recursive", "true" if self.recursive.isChecked() else "false")
        self.settings.setValue("wedding_style", self.wstyle.currentData())
        self.start.emit(self.folder, shoot, strict, self.recursive.isChecked())


class LiveStrip(QListWidget):
    """The folder going past while it is read: each photo with its first-look Keep / Review /
    Reject. Final answers come after similar frames and moments are compared."""
    MAX = 400
    TW, TH = 132, 96

    def __init__(self):
        super().__init__()
        self.setViewMode(QListView.IconMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListView.Static)
        self.setIconSize(QSize(self.TW, self.TH + 20))
        self.setFixedHeight(self.TH + 52)
        self.setSpacing(4)
        self.setHorizontalScrollMode(QListView.ScrollPerPixel)
        self.setSelectionMode(QListWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.folder: Path | None = None
        self.counts: dict[str, int] = {}

    def restart(self, folder: Path) -> None:
        self.clear()
        self.folder = folder
        self.counts = {}

    def add(self, path: str, verdict: str, stage: str, reason: str) -> None:
        self.counts[verdict] = self.counts.get(verdict, 0) + 1
        canvas = QPixmap(self.TW, self.TH + 20)
        canvas.fill(QColor(theme.PANEL))
        p = QPainter(canvas)
        p.setRenderHint(QPainter.Antialiasing)
        img = QImage(str(thumb_path(self.folder, path))) if self.folder else QImage()
        if not img.isNull():
            sc = img.scaled(self.TW, self.TH, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            p.drawImage((self.TW - sc.width()) // 2, (self.TH - sc.height()) // 2, sc)
        col = QColor(theme.VERDICT_COLOR.get(verdict, theme.ERROR))
        p.fillRect(0, self.TH, self.TW, 20, col)
        p.setPen(QColor("#0B0C10"))
        f = QFont(p.font())
        f.setBold(True)
        f.setPointSizeF(8)
        p.setFont(f)
        label = theme.VERDICT_LABEL.get(verdict, verdict)
        if stage and verdict != KEEP:
            label += f" · {stage}"
        p.drawText(QRect(4, self.TH, self.TW - 8, 20), Qt.AlignCenter,
                   p.fontMetrics().elidedText(label, Qt.ElideRight, self.TW - 8))
        p.end()
        it = QListWidgetItem(QIcon(canvas), "")
        it.setToolTip(f"{Path(path).name}\n{label}" + (f"\n{reason}" if reason else ""))
        it.setSizeHint(QSize(self.TW + 6, self.TH + 26))
        self.addItem(it)
        while self.count() > self.MAX:
            self.takeItem(0)
        self.scrollToBottom()


class ScanPage(QWidget):
    cancel = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        body = QWidget()
        outer.addWidget(body, 1)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(80, 60, 80, 20)
        lay.addStretch()
        self.title = _label("Analysing photos…", "h2")
        self.stage_lbl = _label("", None)
        self.stage_lbl.setStyleSheet(f"color: {theme.ACCENT}; font-weight: 600;")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.info = _label("", "muted")
        self.hint = _label("You can stop at any time. Progress is saved, and the next run continues where it left off.",
                           "muted", wrap=True)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._stop)
        lay.addWidget(self.title)
        lay.addWidget(self.stage_lbl)
        lay.addSpacing(10)
        lay.addWidget(self.bar)
        lay.addWidget(self.info)
        lay.addSpacing(20)
        lay.addWidget(self.hint)
        lay.addWidget(self.stop_btn, alignment=Qt.AlignLeft)
        lay.addStretch()
        strip_box = QFrame()
        strip_box.setObjectName("card")
        sb = QVBoxLayout(strip_box)
        sb.setContentsMargins(14, 8, 14, 8)
        self.strip_info = _label("Live: each photo's first look appears here as it is read. The final answer comes "
                                 "after similar frames and moments are compared.", "muted", wrap=True)
        sb.addWidget(self.strip_info)
        self.strip = LiveStrip()
        sb.addWidget(self.strip)
        outer.addWidget(strip_box)
        self._t0 = time.monotonic()
        self._first: int | None = None

    def add_photo(self, path: str, verdict: str, stage: str, reason: str) -> None:
        self.strip.add(path, verdict, stage, reason)
        c = self.strip.counts
        self.strip_info.setText("Live first look:  " + "   ·   ".join(
            f"{theme.VERDICT_LABEL.get(k, k)} {c.get(k, 0):,}" for k in (KEEP, REVIEW, REJECT) if c.get(k)) +
            "   (final answer after similar frames and moments are compared)")

    def set_stage(self, text: str) -> None:
        self.stage_lbl.setText(text)

    def begin(self, folder: Path):
        self.strip.restart(folder)
        self.stage_lbl.setText("")
        self.title.setText(f"Analysing {folder.name}…")
        self.bar.setRange(0, 0)
        self.info.setText("Getting ready…")
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("Stop")
        self._t0, self._first = time.monotonic(), None

    def update(self, done: int, total: int):
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        if self._first is None:
            # the first call reports photos already done; the AI loads before the next one
            self._first, self._t0 = done, None
            self.info.setText(f"{done:,} of {total:,} photos   ·   loading the AI models (about a minute)…")
            return
        if self._t0 is None:
            # time left is measured from the first new photo, after loading, so it is not wildly off
            self._first, self._t0 = done, time.monotonic()
            self.info.setText(f"{done:,} of {total:,} photos   ·   working out the time left…")
            return
        if done - self._first < 3:
            self.info.setText(f"{done:,} of {total:,} photos   ·   working out the time left…")
            return
        rate = (done - self._first) / max(time.monotonic() - self._t0, 1e-3)
        left = (total - done) / rate if rate > 0 else 0
        eta = f"about {int(left // 60)} min {int(left % 60)} s left" if left >= 60 else f"about {int(left)} s left"
        self.info.setText(f"{done:,} of {total:,} photos   ·   {eta}")

    def _stop(self):
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Stopping…")
        self.cancel.emit()


def _fixed_pixmap(pm: QPixmap, entry: dict) -> QPixmap:
    """The preview with Brightness fix / Straighten applied, so the photographer sees the result."""
    import numpy as np

    from ..fixes import render

    img = pm.toImage().convertToFormat(QImage.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    arr = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
    out = np.ascontiguousarray(render(arr[:, :, ::-1].copy(), entry)[:, :, ::-1])
    q = QImage(out.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class DetailPanel(QFrame):
    decide = Signal(str)
    jump = Signal(str)
    closer = Signal()
    fix = Signal(str)          # "exposure" | "straighten" | "undo"
    rate_reason = Signal(bool)  # the photographer agrees (True) or not with the reason shown

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setMinimumWidth(380)
        self.setMaximumWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(300)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.name = _label("", "h2")
        self.verdict = QLabel()
        self.reasons = _label("", None, wrap=True)
        self.reasons.setTextFormat(Qt.RichText)
        lay.addWidget(self.preview, 1)
        lay.addWidget(self.name)
        lay.addWidget(self.verdict)
        lay.addWidget(self.reasons)
        fixes = QHBoxLayout()
        self.bright_btn = QPushButton("☀ Brightness fix")
        self.bright_btn.setToolTip("Brightens the photo the way Lightroom would (Exposure).\n"
                                   "The photo itself is not changed: the setting is saved for Lightroom.")
        self.bright_btn.clicked.connect(lambda: self.fix.emit("exposure"))
        self.straight_btn = QPushButton("⟲ Straighten")
        self.straight_btn.setToolTip("Levels the horizon and crops the empty corners (Lightroom crop angle).\n"
                                     "The photo itself is not changed.")
        self.straight_btn.clicked.connect(lambda: self.fix.emit("straighten"))
        self.unfix_btn = QPushButton("Undo fix")
        self.unfix_btn.clicked.connect(lambda: self.fix.emit("undo"))
        for b in (self.bright_btn, self.straight_btn, self.unfix_btn):
            fixes.addWidget(b)
        lay.addLayout(fixes)
        rate = QHBoxLayout()
        self.rate_lbl = _label("Is the reason right?", "muted")
        self.up_btn = QPushButton("👍")
        self.down_btn = QPushButton("👎")
        for b, good in ((self.up_btn, True), (self.down_btn, False)):
            b.setFixedWidth(52)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, g=good: self.rate_reason.emit(g))
        rate.addWidget(self.rate_lbl)
        rate.addStretch()
        rate.addWidget(self.up_btn)
        rate.addWidget(self.down_btn)
        lay.addLayout(rate)
        btns = QHBoxLayout()
        for key, text, obj in [(KEEP, "Keep  (P)", "keep"), (REVIEW, "Review  (R)", "review"),
                               (DUPLICATE, "Duplicate  (D)", "duplicate"), (REJECT, "Reject  (X)", "reject")]:
            b = QPushButton(text)
            b.setObjectName(obj)
            b.clicked.connect(lambda _=False, k=key: self.decide.emit(k))
            btns.addWidget(b)
        lay.addLayout(btns)
        self.closer_btn = QPushButton("Look closer  (C)")
        self.closer_btn.setToolTip("Zoom into every face, and compare similar frames side by side.")
        self.closer_btn.clicked.connect(self.closer.emit)
        lay.addWidget(self.closer_btn)
        self.hint = _label("Arrow keys to move  ·  P / R / D / X to decide  ·  C to look closer", "muted")
        lay.addWidget(self.hint)

    def show_fixes(self, it: "Item | None", applied: dict | None, rated: bool | None) -> None:
        applied = applied or {}
        ok = bool(it and not it.error)
        ev = (it.fix.get("exposure") if it else None)
        ang = (it.fix.get("straighten") if it else None)
        self.bright_btn.setVisible(ok and (ev is not None or "exposure" in applied))
        self.straight_btn.setVisible(ok and (ang is not None or "straighten" in applied))
        if ev is not None:
            self.bright_btn.setText(f"☀ Brightness fix {ev:+.1f} EV" + ("  ✓" if "exposure" in applied else ""))
        if ang is not None:
            self.straight_btn.setText(f"⟲ Straighten {abs(ang):.1f}°" + ("  ✓" if "straighten" in applied else ""))
        self.unfix_btn.setVisible(ok and bool(applied))
        has_reason = ok and bool(it.reasons)
        for w in (self.rate_lbl, self.up_btn, self.down_btn):
            w.setVisible(has_reason)
        self.up_btn.setChecked(rated is True)
        self.down_btn.setChecked(rated is False)

    def show_item(self, it: "Item | None", pm: QPixmap | None, overridden: bool):
        if it is None:
            self.name.setText("")
            self.verdict.setText("")
            self.reasons.setText("")
            self.preview.clear()
            return
        self.name.setText(it.name)
        self.closer_btn.setText("Compare similar frames  (C)" if it.group_size > 1 else "Zoom into faces  (C)")
        col = theme.VERDICT_COLOR.get(it.verdict, theme.ERROR)
        label = theme.VERDICT_LABEL.get(it.verdict, it.verdict)
        extra = "  (your choice)" if overridden else ""
        star = (f'<br><span style="color:{theme.STAR or theme.ACCENT}; font-weight:600">★ Very important: {it.star}'
                '</span>') if it.star else ""
        settings = f'<br><span style="color:{theme.MUTED}">{it.settings}</span>' if it.settings else ""
        self.verdict.setText(f'<span style="color:{col}; font-weight:600; font-size:12pt">{label}</span>'
                             f'<span style="color:{theme.MUTED}">{extra}</span>{star}{settings}')
        if it.error:
            plain = it.error.split(" [", 1)[0]
            self.reasons.setText(f'<span style="color:{theme.MUTED}">{plain}</span>')
        elif it.reasons:
            self.reasons.setText("<br>".join(f"• {r}" for r in it.reasons))
        else:
            self.reasons.setText(f'<span style="color:{theme.MUTED}">{it.checked or "No problems found."}</span>')
        if it.people and not it.error:
            self.reasons.setText(self.reasons.text() + f'<br><span style="color:{theme.TEXT}">👥 {it.people}</span>')
        if it.tags and not it.error:
            self.reasons.setText(self.reasons.text() + f'<br><span style="color:{theme.MUTED}">🏷 '
                                 f'{" · ".join(it.tags)}</span>')
        if it.doubts and not it.error:
            self.reasons.setText(self.reasons.text() + f'<br><span style="color:{theme.MUTED}">How sure: '
                                 f'{it.confidence:.0%}  ·  needs a second look</span>')
        if it.stage and it.verdict != KEEP and not it.error:
            self.reasons.setText(self.reasons.text() + f'<br><span style="color:{theme.MUTED}">Found at stage: '
                                 f'{it.stage}</span>')
        if it.taste is not None and not it.error:
            self.reasons.setText(self.reasons.text() + f'<br><span style="color:{theme.MUTED}">Matches your style: '
                                 f'{it.taste:.0%}</span>')
        if pm is not None:
            self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.preview.setText("No preview" if it.error else "Preview loading…")


class ResultsPage(QWidget):
    back = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.result: ScanResult | None = None
        self.overrides: dict[str, str] = {}
        self.fixes: dict[str, dict] = {}
        self.ratings: dict[str, bool] = {}
        self.target: dict[str, str] = {}   # from "Keep best N"; not learned from
        self.kind = "wedding"              # type of shoot, for naming moments
        self.strictness = "normal"
        self._levels: dict[str, dict] = {}  # strictness -> verdicts, worked out in the background

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 14, 20, 14)
        top = QHBoxLayout()
        back = QPushButton("← New shoot")
        back.clicked.connect(self.back.emit)
        self.heading = _label("", "h2")
        top.addWidget(back)
        top.addSpacing(10)
        top.addWidget(self.heading, 1)
        self.save_xmp = QPushButton("Save ratings for Lightroom")
        self.save_xmp.setObjectName("primary")
        self.save_xmp.setToolTip("Writes star ratings and colour labels that Lightroom, Capture One, Bridge and darktable read.\n"
                                 "RAW: a small .xmp file next to the photo. JPG: inside the file's metadata (the picture is not changed).")
        self.save_xmp.clicked.connect(self._save_xmp)
        self.gallery_btn = QPushButton("Make client gallery")
        self.gallery_btn.setToolTip("Creates an offline gallery of your Keep photos that opens in any browser,\n"
                                    "⭐ highlights first, then by date, day and night. No internet needed.")
        self.gallery_btn.clicked.connect(self._gallery)
        self.arrange_btn = QPushButton("Arrange folders…")
        self.arrange_btn.setToolTip("Date › Day / Night › Keep / Reject, an Important folder and one Videos folder.\n"
                                    "Nothing is copied, and it can be undone.")
        self.arrange_btn.clicked.connect(self._arrange)
        more = QToolButton()
        more.setText("More  ▾")
        more.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(more)
        menu.addAction("Keep only the best N photos…", self._target)
        menu.addAction("Shoot report (opens in your browser)", self._report)
        menu.addAction("History of this shoot", lambda: self.result and HistoryDialog(self.result.folder, self).exec())
        menu.addSeparator()
        menu.addAction("Main people (bride, groom, family)…", self._key_people)
        menu.addAction("Second AI settings…", lambda: SecondAIDialog(self).exec())
        menu.addAction("Accuracy: how well it matches you", lambda: AccuracyDialog(
            self.result, len(self.overrides), self).exec())
        menu.addSeparator()
        menu.addAction("Video stills: best frames from the videos", self._video_stills)
        menu.addAction("Training pack: small copies + your decisions…", self._training_pack)
        menu.addSeparator()
        menu.addAction("Straighten all tilted photos", lambda: self._fix_all("straighten"))
        menu.addAction("Brightness fix on all dark photos", lambda: self._fix_all("exposure"))
        menu.addAction("Take all fixes off", self._unfix_all)
        menu.addSeparator()
        menu.addAction("Simple sort into Keep / Review / Duplicates / Reject folders", self._move)
        more.setMenu(menu)
        self.more_btn = more
        top.addWidget(more)
        top.addWidget(self.gallery_btn)
        top.addWidget(self.arrange_btn)
        top.addWidget(self.save_xmp)
        lay.addLayout(top)

        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self._tab_keys = ["all", KEEP, REVIEW, DUPLICATE, REJECT]
        for _ in self._tab_keys:
            self.tabs.addTab("")
        self.tabs.currentChanged.connect(lambda i: self._set_filter(self._tab_keys[i]))
        tabs_row = QHBoxLayout()
        tabs_row.addWidget(self.tabs)
        self.why = _label("", "muted")
        self.why.setToolTip("Why photos were rejected, most common first.")
        tabs_row.addSpacing(16)
        tabs_row.addWidget(self.why, 1)
        self.rescue_btn = QPushButton("Rescue")
        self.rescue_btn.setToolTip("When every frame of a burst was rejected, bring its best frame back to Keep,\n"
                                   "so no moment is lost.")
        self.rescue_btn.clicked.connect(self._rescue)
        tabs_row.addWidget(self.rescue_btn)
        self.strict_box = QComboBox()
        self.strict_box.setToolTip("How strict the cull is. Each choice shows how many photos it keeps;\n"
                                   "your own changes are kept when you switch.")
        self.strict_box.activated.connect(self._pick_strictness)
        tabs_row.addWidget(self.strict_box)
        self.ai_btn = QPushButton("AI check")
        self.ai_btn.setToolTip("Send only the doubtful photos (small JPG copies) to your second AI server.\n"
                               "The cost is shown first, and it stops at your spending limit.")
        self.ai_btn.clicked.connect(self._ai_check)
        tabs_row.addWidget(self.ai_btn)
        lay.addLayout(tabs_row)

        body = QHBoxLayout()
        self.view = QListView()
        self.view.setViewMode(QListView.IconMode)
        self.view.setResizeMode(QListView.Adjust)
        self.view.setMovement(QListView.Static)
        self.view.setUniformItemSizes(True)
        self.view.setSpacing(2)
        self.view.setItemDelegate(TileDelegate())
        self.view.setSelectionMode(QListView.SingleSelection)
        body.addWidget(self.view, 1)
        self.detail = DetailPanel()
        self.detail.decide.connect(self._decide)
        self.detail.closer.connect(self._closer)
        self.detail.fix.connect(self._fix)
        self.detail.rate_reason.connect(self._rate_reason)
        body.addWidget(self.detail)
        lay.addLayout(body, 1)

        a = QAction(self)
        a.setShortcut(QKeySequence("C"))
        a.triggered.connect(self._closer)
        self.addAction(a)
        for key, verdict in [("P", KEEP), ("1", KEEP), ("R", REVIEW), ("2", REVIEW), ("D", DUPLICATE), ("3", DUPLICATE),
                             ("X", REJECT), ("4", REJECT)]:
            a = QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda _=False, v=verdict: self._decide(v))
            self.addAction(a)
        self.model: ResultsModel | None = None

    def load(self, res: ScanResult, preview: bool = True):
        from .. import feedback, fixes as _fixes

        self.result = res
        self.overrides = overrides.load(res.folder)
        self.fixes = _fixes.load(res.folder)
        self.ratings = feedback.load_ratings(res.folder)
        self.target = {}
        self.model = ResultsModel(res.folder)
        items = []
        for path, v in res.verdicts.items():
            verdict = self.overrides.get(path, v.verdict)
            items.append(Item(path, Path(path).name, verdict, v.reasons, v.group, v.group_size, v.best_in_group,
                              checked=checked_text(res.measurements.get(path, {})),
                              people=people_text(res.measurements.get(path, {})),
                              taste=v.taste, star=v.star,
                              settings=_settings(res.measurements.get(path, {}))))
            if v.notes:
                items[-1].checked = " ".join(v.notes)
            it = items[-1]
            it.rank = getattr(v, "group_rank", 0) or 0
            it.confidence = getattr(v, "confidence", 1.0)
            it.doubts = list(getattr(v, "doubts", []) or [])
            it.fix = dict(getattr(v, "fix", {}) or {})
            it.stage = getattr(v, "stage", "") or ""
            it.tags = list(getattr(v, "tags", []) or [])
        for path, err in res.errors.items():
            items.append(Item(path, Path(path).name, "error", [], error=err))
        items.sort(key=lambda i: i.name.lower())
        # similar frames sit together (picks first) where the group's first photo is
        first: dict[int, str] = {}
        for i in items:
            if i.group is not None and i.group_size > 1:
                first.setdefault(i.group, i.name.lower())
        items.sort(key=lambda i: (first.get(i.group, i.name.lower()) if i.group_size > 1 else i.name.lower(),
                                  0 if i.group_size < 2 else (i.rank or 99), i.name.lower()))
        self.model.set_items(items)
        self.model._sink.loaded.connect(lambda k, _i: self._maybe_refresh_detail(k))
        self.view.setModel(self.model)
        self.view.selectionModel().currentChanged.connect(lambda cur, _prev: self._show(cur))
        self.heading.setText(res.folder.name + ("" if res.complete else "   (stopped early: run again to finish)"))
        self._update_counts()
        self.tabs.setCurrentIndex(0)
        if items:
            self.view.setCurrentIndex(self.model.index(0))
        self.view.setFocus()
        if preview:
            self._strict_preview()

    def _update_counts(self):
        items = self.model.all
        c = {k: sum(1 for i in items if i.verdict == k) for k in (KEEP, REVIEW, DUPLICATE, REJECT)}
        self.tabs.setTabText(0, f"All  {len(items):,}")
        self.tabs.setTabText(1, f"Keep  {c[KEEP]:,}")
        self.tabs.setTabText(2, f"Review  {c[REVIEW]:,}")
        self.tabs.setTabText(3, f"Duplicate review  {c[DUPLICATE]:,}")
        self.tabs.setTabText(4, f"Reject  {c[REJECT]:,}")
        if self.result:
            from ..decide import rescue_candidates, why_summary

            eff = {i.path: i.verdict for i in items if not i.error}
            top = why_summary(self.result.verdicts, eff)[:5]
            why = ("Rejected for: " + "  ·  ".join(f"{name} {n:,}" for name, n in top)) if top else ""
            need = sum(1 for i in items if i.doubts and not i.error)
            if need:
                why = (f"{need:,} of {len(items):,} need an AI check"
                       + ("   ·   " + why if why else ""))
            warn = getattr(self.result, "warnings", None) or []
            if warn:
                why = f"⚠ {len(warn)} coverage warning{'s' if len(warn) > 1 else ''}   ·   " + why
            self.why.setToolTip("\n".join(warn) + ("\n\n" if warn else "") + "Why photos were rejected, most common first.")
            self.why.setText(why)
            from ..second_ai import needs_check

            need_ai = len(needs_check(self.result.verdicts))
            self.ai_btn.setText(f"AI check {need_ai:,}" if need_ai else "AI check")
            self.ai_btn.setEnabled(need_ai > 0)
            n = len(rescue_candidates(self.result.verdicts, eff))
            self.rescue_btn.setText(f"Rescue {n:,}" if n else "Rescue")
            self.rescue_btn.setEnabled(n > 0)

    def _set_filter(self, key: str):
        if self.model:
            self.model.set_filter(key)
            if self.model.rowCount():
                self.view.setCurrentIndex(self.model.index(0))
            else:
                self.detail.show_item(None, None, False)

    def _current(self) -> Item | None:
        ix = self.view.currentIndex()
        return ix.data(Qt.UserRole) if ix.isValid() else None

    def _show(self, ix):
        it = ix.data(Qt.UserRole) if ix.isValid() else None
        pm = self.model.pixmap(it.path) if it else None
        applied = self.fixes.get(it.path) if it else None
        if pm is not None and applied:
            pm = _fixed_pixmap(pm, applied)
        self.detail.show_item(it, pm, bool(it and it.path in self.overrides))
        self.detail.show_fixes(it, applied, self.ratings.get(it.path) if it else None)

    def _fix(self, kind: str):
        from .. import fixes as _fixes

        it = self._current()
        if not it or it.error or not self.result:
            return
        try:
            if kind == "undo":
                _fixes.undo(self.result.folder, it.path)
            elif kind == "exposure":
                _fixes.apply(self.result.folder, it.path, exposure=it.fix.get("exposure"))
            elif kind == "straighten":
                _fixes.apply(self.result.folder, it.path, straighten=it.fix.get("straighten"))
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not save the fix for {it.name}:\n{e}")
        self.fixes = _fixes.load(self.result.folder)
        self._show(self.view.currentIndex())

    def _fix_all(self, kind: str):
        from .. import fixes as _fixes

        if not self.result:
            return
        todo = [i for i in self.model.all if not i.error and i.fix.get(kind) is not None
                and kind not in self.fixes.get(i.path, {}) and i.verdict != REJECT]
        if not todo:
            QMessageBox.information(self, APP_NAME, "No photos need this fix.")
            return
        failed = 0
        for i in todo:
            try:
                _fixes.apply(self.result.folder, i.path, **{kind: i.fix[kind]})
            except Exception:
                failed += 1
        self.fixes = _fixes.load(self.result.folder)
        what = "Straightened" if kind == "straighten" else "Brightened"
        QMessageBox.information(self, APP_NAME, f"{what} {len(todo) - failed:,} photos (saved for Lightroom; "
                                f"the photos themselves are not changed)." + (f"\n{failed} could not be saved." if failed else ""))
        self._show(self.view.currentIndex())

    def _unfix_all(self):
        from .. import fixes as _fixes

        if self.result:
            n = _fixes.undo_all(self.result.folder)
            self.fixes = {}
            QMessageBox.information(self, APP_NAME, f"Took the fixes off {n:,} photos.")
            self._show(self.view.currentIndex())

    STRICT_NAMES = {"gentle": "Gentle", "normal": "Normal", "strict": "Strict"}

    def _strict_preview(self):
        """Work out, in the background, how many photos each strictness keeps."""
        from ..decide import decide_all
        from ..reasons import ReasonModel
        from ..style import StyleModel

        res, kind = self.result, self.kind
        self._levels = {self.strictness: res.verdicts}
        self._fill_strict_box()

        def work(_prog):
            sm, rm = StyleModel.load(), ReasonModel.load()
            style = QSettings(ORG, APP_NAME).value("wedding_style", "Tamil Hindu")
            return {k: decide_all(res.measurements, get_preset(kind, k, style), sm, rm)
                    for k in self.STRICT_NAMES if k != self.strictness}

        self._sp_thread = QThread()
        self._sp_worker = _FnWorker(work)
        self._sp_worker.moveToThread(self._sp_thread)
        self._sp_thread.started.connect(self._sp_worker.run)

        def done(levels):
            if self.result is res:
                self._levels.update(levels)
                self._fill_strict_box()

        self._sp_worker.finished.connect(done, Qt.QueuedConnection)
        self._sp_worker.finished.connect(self._sp_thread.quit)
        self._sp_worker.failed.connect(self._sp_thread.quit)
        self._sp_thread.start()

    def _fill_strict_box(self):
        self.strict_box.blockSignals(True)
        self.strict_box.clear()
        for k, name in self.STRICT_NAMES.items():
            v = self._levels.get(k)
            if v is None:
                text = f"{name} · working out…"
            else:
                keeps = sum(1 for p, x in v.items() if self.overrides.get(p, x.verdict) == KEEP)
                text = f"{name} · keeps {keeps:,}"
            self.strict_box.addItem(text, k)
        self.strict_box.setCurrentIndex(list(self.STRICT_NAMES).index(self.strictness))
        self.strict_box.blockSignals(False)

    def _pick_strictness(self, i: int):
        k = self.strict_box.itemData(i)
        if k == self.strictness or k not in self._levels or not self.result:
            self._fill_strict_box()
            return
        self.strictness = k
        self.result.verdicts = self._levels[k]
        levels = self._levels
        self.load(self.result, preview=False)
        self._levels = levels
        self._fill_strict_box()

    def _key_people(self):
        if not self.result:
            return
        if KeyPeopleDialog(self.result, self).exec() != QDialog.Accepted:
            return
        from ..decide import decide_all
        from ..reasons import ReasonModel
        from ..scan import load_key_people
        from ..style import StyleModel

        style = QSettings(ORG, APP_NAME).value("wedding_style", "Tamil Hindu")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.result.verdicts = decide_all(self.result.measurements, get_preset(self.kind, self.strictness, style),
                                              StyleModel.load(), ReasonModel.load(),
                                              key_identities=load_key_people(self.result.folder))
            try:
                from ..extras import coverage_warnings

                self.result.warnings = coverage_warnings(self.result.measurements, self.result.verdicts)
            except Exception:
                pass
        finally:
            QApplication.restoreOverrideCursor()
        self.load(self.result)

    def _video_stills(self):
        from ..videostills import OUT_DIR, make_stills

        if not self.result:
            return
        folder = self.result.folder
        dlg = QProgressDialog("Finding the best frames in the videos…", "Stop", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        stop = {"v": False}
        dlg.canceled.connect(lambda: stop.update(v=True))
        self._vs_thread = QThread()
        self._vs_worker = _FnWorker(lambda prog: make_stills(folder, prog, lambda: stop["v"]))
        self._vs_worker.moveToThread(self._vs_thread)
        self._vs_thread.started.connect(self._vs_worker.run)
        self._vs_worker.progress.connect(lambda d, t: (dlg.setMaximum(t), dlg.setValue(d)), Qt.QueuedConnection)

        def done(out):
            dlg.close()
            nv, ns = out
            QMessageBox.information(self, APP_NAME, "No videos in this shoot." if not nv else
                                    f"Saved {ns:,} stills from {nv:,} videos in the \"{OUT_DIR}\" folder. "
                                    "The videos were not changed.")

        self._vs_worker.finished.connect(done, Qt.QueuedConnection)
        self._vs_worker.failed.connect(lambda e: (dlg.close(), QMessageBox.warning(self, APP_NAME, e)), Qt.QueuedConnection)
        self._vs_worker.finished.connect(self._vs_thread.quit)
        self._vs_worker.failed.connect(self._vs_thread.quit)
        self._vs_thread.start()

    def _training_pack(self):
        from ..trainpack import make_pack

        if not self.result:
            return
        out = QFileDialog.getExistingDirectory(self, "Where to save the training pack (an empty folder or a USB drive)")
        if not out:
            return
        final = self.effective()
        res = self.result
        dlg = QProgressDialog("Making the training pack…", "Stop", 0, len(res.verdicts), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        stop = {"v": False}
        dlg.canceled.connect(lambda: stop.update(v=True))
        self._tp_thread = QThread()
        self._tp_worker = _FnWorker(lambda prog: make_pack(res, final, Path(out), prog, lambda: stop["v"]))
        self._tp_worker.moveToThread(self._tp_thread)
        self._tp_thread.started.connect(self._tp_worker.run)
        self._tp_worker.progress.connect(lambda d, t: dlg.setValue(d), Qt.QueuedConnection)

        def done(path):
            dlg.close()
            QMessageBox.information(self, APP_NAME, f"Training pack saved:\n{path}\n\nIt has small JPG copies, the "
                                    "measurements and every Keep / Reject decision. The original photos were not touched.")

        self._tp_worker.finished.connect(done, Qt.QueuedConnection)
        self._tp_worker.failed.connect(lambda e: (dlg.close(), QMessageBox.warning(self, APP_NAME, e)), Qt.QueuedConnection)
        self._tp_worker.finished.connect(self._tp_thread.quit)
        self._tp_worker.failed.connect(self._tp_thread.quit)
        self._tp_thread.start()

    def _ai_check(self):
        from .. import second_ai as sa

        if not self.result:
            return
        todo = sa.needs_check(self.result.verdicts)
        st = sa.load_settings()
        if not st.ready:
            QMessageBox.information(self, APP_NAME, f"{len(todo):,} of {len(self.result.verdicts):,} photos need an AI "
                                    "check. They wait in Review for now.\n\nTo let a second AI look at them, add your "
                                    "server in More › Second AI settings.")
            return
        n = min(len(todo), st.max_photos())
        msg = (f"Send {n:,} doubtful photos to the second AI?\n\nOnly small JPG copies are sent (the whole photo at "
               f"{sa.SEND_LONG_SIDE} px and a sheet of the faces).\nEstimated cost: ₹{st.cost(n):,.0f}  "
               f"(your limit is ₹{st.limit:,.0f})")
        if n < len(todo):
            msg += f"\n\nThe limit covers {n:,} of {len(todo):,}; the least sure go first, the rest stay in Review."
        if QMessageBox.question(self, APP_NAME, msg) != QMessageBox.Yes:
            return
        dlg = QProgressDialog("Asking the second AI…", "Stop", 0, n, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        stop = {"v": False}
        dlg.canceled.connect(lambda: stop.update(v=True))
        self._ai_thread = QThread()
        self._ai_worker = _FnWorker(lambda prog: sa.run(self.result, st, progress=prog, cancel=lambda: stop["v"]))
        self._ai_worker.moveToThread(self._ai_thread)
        self._ai_thread.started.connect(self._ai_worker.run)
        self._ai_worker.progress.connect(lambda d, t: dlg.setValue(d), Qt.QueuedConnection)

        def done(out):
            dlg.close()
            checked, spent, problems = out
            for it in self.model.all:
                v = self.result.verdicts.get(it.path)
                if v is None or it.path in self.overrides:
                    continue
                it.verdict, it.reasons, it.doubts = v.verdict, v.reasons, list(v.doubts)
                it.confidence, it.stage = v.confidence, v.stage or ""
            self.model.set_filter(self.model.filter)
            self._update_counts()
            text = f"The second AI checked {checked:,} photos (about ₹{spent:,.0f})."
            if problems:
                text += "\n\nSome could not be checked:\n" + "\n".join(problems[:5])
            QMessageBox.information(self, APP_NAME, text)

        self._ai_worker.finished.connect(done, Qt.QueuedConnection)
        self._ai_worker.failed.connect(lambda e: (dlg.close(), QMessageBox.warning(self, APP_NAME, e)), Qt.QueuedConnection)
        self._ai_worker.finished.connect(self._ai_thread.quit)
        self._ai_worker.failed.connect(self._ai_thread.quit)
        self._ai_thread.start()

    def _rate_reason(self, good: bool):
        """Thumbs up / down on a reason: saved, and used to teach the app which reasons are wrong."""
        from .. import feedback

        it = self._current()
        if not it or not self.result:
            return
        if self.ratings.get(it.path) is good:
            self.ratings.pop(it.path)
            good = None
        else:
            self.ratings[it.path] = good
        feedback.save_rating(self.result.folder, it.path, it.verdict, it.reasons, good)
        self.detail.show_fixes(it, self.fixes.get(it.path), self.ratings.get(it.path))

    def _maybe_refresh_detail(self, key: str):
        it = self._current()
        if it and it.path == key:
            self._show(self.view.currentIndex())

    def _decide(self, verdict: str):
        it = self._current()
        if not it or it.error or not self.result:
            return
        self._set_verdict(it, verdict)
        row = self.view.currentIndex().row()
        if self.model.filter != "all":
            self.model.set_filter(self.model.filter)
            row = min(row, self.model.rowCount() - 1)
        else:
            self.model.refresh(it)
            row = min(row + 1, self.model.rowCount() - 1)
        self._update_counts()
        if row >= 0:
            self.view.setCurrentIndex(self.model.index(row))
        self._show(self.view.currentIndex())

    def _set_verdict(self, it: Item, verdict: str):
        """The photographer's own choice: saved at once, and learned from."""
        auto = self.result.verdicts[it.path].verdict
        if verdict == auto:
            self.overrides.pop(it.path, None)
        else:
            self.overrides[it.path] = verdict
        overrides.save(self.result.folder, self.overrides)
        self._learned_dirty = True
        self.target.pop(it.path, None)
        it.verdict = verdict

    def _closer(self):
        it = self._current()
        if not it or it.error or not self.result:
            return
        members = [it]
        if it.group is not None and it.group_size > 1:
            members = sorted([i for i in self.model.all if i.group == it.group and not i.error],
                             key=lambda i: (not i.best, -self.result.verdicts[i.path].score))
        d = CloserDialog(members, self.result.measurements, self)

        def decided(path, verdict):
            for i in members:
                if i.path == path:
                    self._set_verdict(i, verdict)
            self.model.set_filter(self.model.filter)
            self._update_counts()

        d.decided.connect(decided)
        d.exec()
        self._show(self.view.currentIndex())

    def _report(self):
        if not self.result:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from ..report import write_shoot_report

        try:
            out = write_shoot_report(self.result, self.effective(), self.kind)
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Could not write the report:\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def _rescue(self):
        if not self.result:
            return
        from ..decide import rescue_candidates

        eff = {i.path: i.verdict for i in self.model.all if not i.error}
        picks = rescue_candidates(self.result.verdicts, eff)
        if not picks:
            return
        for it in self.model.all:
            if it.path in picks:
                it.verdict = KEEP
                self.target[it.path] = KEEP      # not your choice, so not learned from
        self.model.set_filter(self.model.filter)
        self._update_counts()
        QMessageBox.information(self, APP_NAME, f"Brought back {len(picks):,} photos to Keep: the best frame of each "
                                "moment where every frame had been rejected. Check them in the Keep tab.")

    def learn_from_changes(self):
        """Your own changes become teaching examples; retrain when there are enough."""
        if not self.result or not getattr(self, "_learned_dirty", False):
            return 0
        from .. import style
        from ..history import log_event

        n = 0
        try:
            n = style.learn_from_overrides(self.result.folder, self.result.measurements, self.overrides)
            if n:
                style.train_from_store()
        except ValueError:
            pass  # not enough examples yet; they are kept for next time
        except Exception:
            traceback.print_exc()
        self._learned_dirty = False
        if n:
            log_event(self.result.folder, "learn", changes=n)
        return n

    def effective(self) -> dict[str, str]:
        return {**self.target, **self.overrides}

    def _target(self):
        if not self.result:
            return
        from ..decide import cull_to_target

        current = sum(1 for i in self.model.all if i.verdict == KEEP)
        n, ok = QInputDialog.getInt(self, APP_NAME, f"How many photos should be kept?\n(Now: {current:,} in Keep)",
                                    min(current, 500) or 1, 1, max(len(self.model.all), 1))
        if not ok:
            return
        self.target = cull_to_target(self.result.verdicts, n, self.overrides)
        eff = self.effective()
        for it in self.model.all:
            if not it.error:
                it.verdict = eff.get(it.path, self.result.verdicts[it.path].verdict)
        self.model.set_filter(self.model.filter)
        self._update_counts()
        if self.model.rowCount():
            self.view.setCurrentIndex(self.model.index(0))

    def _save_xmp(self):
        if not self.result:
            return
        try:
            n = apply_xmp(self.result, "lightroom", self.effective())   # one small .xmp per photo
            from ..history import log_event

            log_event(self.result.folder, "ratings", photos=n)
            QMessageBox.information(
                self, APP_NAME, f"Saved ratings for {n:,} photos: Keep = 3 stars green, Review = 2 stars yellow, Duplicate = 1 star blue, "
                "Reject = rejected flag, red.\n\nNew import: Lightroom shows them straight away.\n"
                "Already in Lightroom: select the photos, then Metadata › Read Metadata from Files.\n\n"
                "RAW photos get a small .xmp file next to them. For JPGs the rating is written inside the "
                "file, the way Lightroom does it; the picture itself is not changed.")
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Could not write the rating files:\n{e}\n\n"
                                "Check that the folder is not read-only (for example a memory card that is locked).")

    def _gallery(self):
        if not self.result:
            return
        keeps = [Path(p) for p in sorted(self.result.verdicts) if final_verdict(self.result, p, self.effective()) == KEEP]
        if not keeps:
            QMessageBox.information(self, APP_NAME, "There are no Keep photos to put in a gallery yet.")
            return
        title, ok = QInputDialog.getText(self, APP_NAME, "Gallery title (your client sees this):", text=self.result.folder.name)
        if not ok:
            return
        base = QFileDialog.getExistingDirectory(self, "Where should the gallery folder be created?")
        if not base:
            return
        out = Path(base) / (title.strip() or "Gallery")
        n = 2
        while out.exists() and any(out.iterdir()):
            out = Path(base) / f"{title.strip() or 'Gallery'} ({n})"
            n += 1
        dlg = QProgressDialog("Making the gallery…", None, 0, len(keeps), self)
        dlg.setWindowTitle(APP_NAME)
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModal)
        self._gthread = QThread()
        from ..layout import gallery_order

        night = int(QSettings(ORG, APP_NAME).value("arrange/night_from", 18))
        ordered, heads = gallery_order([str(p) for p in keeps], self.result.measurements, self.result.verdicts, night)
        keeps = [Path(p) for p in ordered]
        from .. import fixes as _fixes

        self._gworker = GalleryWorker(keeps, out, title.strip() or "Gallery", heads, _fixes.load(self.result.folder))
        self._gworker.moveToThread(self._gthread)
        self._gthread.started.connect(self._gworker.run)
        self._gworker.progress.connect(lambda d, t: dlg.setValue(d), Qt.QueuedConnection)

        def done(index):
            dlg.close()
            from ..history import log_event

            log_event(self.result.folder, "gallery", photos=len(keeps), where=str(out))
            QMessageBox.information(self, APP_NAME, f"Gallery ready with {len(keeps):,} photos:\n{out}\n\n"
                                    "Send the whole folder (for example as a ZIP or on a USB stick). "
                                    "Your client opens index.html.")

        def failed(msg):
            dlg.close()
            QMessageBox.warning(self, APP_NAME, f"Could not make the gallery:\n{msg}")

        self._gworker.finished.connect(done, Qt.QueuedConnection)
        self._gworker.failed.connect(failed, Qt.QueuedConnection)
        self._gworker.finished.connect(self._gthread.quit)
        self._gworker.failed.connect(self._gthread.quit)
        self._gthread.start()

    def _move(self):
        if not self.result:
            return
        if QMessageBox.question(self, APP_NAME, "Move the photos into 1_Keep, 2_Review, 3_Duplicates and 4_Reject folders?\n\n"
                                "Nothing is deleted. You can move everything back from the same folder later.") != QMessageBox.Yes:
            return
        mapping: dict[str, str] = {}
        try:
            mapping = apply_folders(self.result, self.effective())   # also points the result at the new paths
            from ..history import log_event

            log_event(self.result.folder, "sort", moved=len(mapping))
            QMessageBox.information(self, APP_NAME, "Done. Your photos are now sorted into folders.\n\n"
                                    "To undo, open this shoot again and press \"Put photos back\".")
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Could not move some files:\n{e}")
        self._reload(mapping)

    def _reload(self, mapping: dict[str, str]):
        """Photos moved: show them at their new paths, keeping "Keep best N" choices."""
        target = {mapping.get(p, p): v for p, v in self.target.items()}
        from .. import fixes as _fixes

        _fixes.moved(self.result.folder, mapping)
        self.load(self.result)
        self.target = target
        for it in self.model.all:
            if it.path in target and it.path not in self.overrides:
                it.verdict = target[it.path]
        self.model.set_filter(self.model.filter)
        self._update_counts()

    def _arrange(self):
        if not self.result:
            return
        from .arrange_dialog import ArrangeDialog

        missing = [p for p in self.result.verdicts if not Path(p).exists()]
        if missing:
            QMessageBox.warning(self, APP_NAME, f"{len(missing):,} photos are no longer where they were "
                                "(moved or renamed outside PickPerfect). Scan the shoot again first.")
            return
        d = ArrangeDialog(self.result, self.effective(), self.kind, self)
        d.arranged.connect(lambda done: self._reload(done.mapping))
        d.exec()


# ----------------------------------------------------------------- window


def _keep_awake(on: bool) -> None:
    """Stop Windows sleeping in the middle of a long cull."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


def _sleep_pc() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.powrprof.SetSuspendState(False, False, False)
    except Exception:
        pass


class KeyPeopleDialog(QDialog):
    """Tap the main people (bride, groom, close family). Their photos count as key photos:
    never called "strangers", and checked for coverage."""

    def __init__(self, result, parent=None):
        from ..arrange import find_people
        from ..scan import load_key_people

        super().__init__(parent)
        self.result = result
        self.setWindowTitle(f"{APP_NAME} · Main people")
        self.resize(900, 640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.addWidget(_label("Tap the main people", "h2"))
        lay.addWidget(_label("Bride, groom and close family. Photos with them are never called strangers, and you "
                             "are warned if one of them has few kept photos.", "muted", wrap=True))
        self.setStyleSheet(f"QToolButton {{ border: 2px solid {theme.BORDER}; border-radius: 10px; padding: 6px; }}"
                           f"QToolButton:checked {{ border: 3px solid {theme.ACCENT}; background: {theme.CARD}; }}")
        self.people = find_people(result.measurements, list(result.verdicts), result.verdicts)[:24]
        chosen = load_key_people(result.folder)
        grid = QGridLayout()
        self.buttons: list[tuple[QToolButton, str | None]] = []
        import numpy as np

        from ..embeddings import unpack

        for i, pr in enumerate(self.people):
            ident = self._identity(pr)
            b = QToolButton()
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setIconSize(QSize(110, 110))
            n = len(pr.photos)
            b.setText(f"{pr.name}\n{n:,} photo{'s' if n != 1 else ''}")
            if ident and chosen:
                b.setChecked(float((np.stack([unpack(c) for c in chosen]) @ unpack(ident)).max()) >= 0.6)
            elif not chosen:
                b.setChecked(pr.key)
            pm = self._face(pr)
            if pm is not None:
                b.setIcon(QIcon(pm))
            grid.addWidget(b, i // 6, i % 6)
            self.buttons.append((b, ident))
        lay.addLayout(grid)
        if not self.people:
            lay.addWidget(_label("No one appears in enough photos yet to tell who the main people are. "
                                 "PickPerfect will judge without them.", "muted", wrap=True))
        lay.addStretch()
        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Use these people")
        ok.setObjectName("primary")
        ok.clicked.connect(self._save)
        btns.addWidget(cancel)
        btns.addWidget(ok)
        lay.addLayout(btns)

    def _identity(self, pr) -> str | None:
        if not pr.face:
            return None
        path, box = pr.face
        for f in self.result.measurements.get(path, {}).get("faces") or []:
            if tuple(f["box"]) == tuple(box) and f.get("identity"):
                return f["identity"]
        return None

    def _face(self, pr) -> QPixmap | None:
        if not pr.face:
            return None
        path, box = pr.face
        f = thumb_path(self.result.folder, path)
        img = QImage(str(f))
        if img.isNull():
            return None
        x, y, w, h = box
        W, H = img.width(), img.height()
        cx, cy, side = (x + w / 2) * W, (y + h / 2) * H, max(w * W, h * H) * 1.6
        r = QRect(int(cx - side / 2), int(cy - side / 2), int(side), int(side)).intersected(QRect(0, 0, W, H))
        return QPixmap.fromImage(img.copy(r)).scaled(110, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)

    def _save(self):
        from ..scan import save_key_people

        ids = [ident for b, ident in self.buttons if b.isChecked() and ident]
        save_key_people(self.result.folder, ids)
        self.accept()


class AccuracyDialog(QDialog):
    """How well PickPerfect matches this photographer: Teach me guesses, reasons and this shoot."""

    def __init__(self, result=None, overrides_n: int = 0, parent=None):
        from ..feedback import reason_scores
        from ..sortteach import accuracy_summary

        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} · Accuracy")
        self.resize(620, 520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.addWidget(_label("How well it matches you", "h2"))
        a = accuracy_summary()
        lines = []
        if result is not None and result.verdicts:
            n = len(result.verdicts)
            lines.append(f"<b>This shoot:</b> you changed {overrides_n:,} of {n:,} decisions, so it matched you "
                         f"<b>{1 - overrides_n / n:.0%}</b>.")
        if a["match"] is not None:
            lines.append(f"<b>Teach me by sorting:</b> its first guess matched you <b>{a['match']:.0%}</b> of "
                         f"{a['guessed']:,} photos" + (f" ({a['match_recent']:.0%} on the latest 200)" if a['match_recent']
                                                         is not None else "") + ".")
        else:
            lines.append("<b>Teach me by sorting:</b> not used yet. Sort 100+ photos there to see how often it "
                         "guesses like you.")
        rs = reason_scores()
        if rs:
            rows = "".join(f"<tr><td>{html_escape(k)}</td><td align=right>{up / max(up + down, 1):.0%} right</td>"
                           f"<td align=right style='color:{theme.MUTED}'>👍 {up} · 👎 {down}</td></tr>"
                           for k, (up, down) in sorted(rs.items(), key=lambda kv: -(kv[1][0] + kv[1][1])))
            lines.append("<b>Reasons you rated:</b><table width=100%>" + rows + "</table>")
        else:
            lines.append("<b>Reasons:</b> rate reasons with 👍 / 👎 in the results to see which ones are right.")
        t = _label("<br><br>".join(lines), None, wrap=True)
        t.setTextFormat(Qt.RichText)
        lay.addWidget(t)
        lay.addStretch()
        ok = QPushButton("Done")
        ok.clicked.connect(self.accept)
        lay.addWidget(ok, alignment=Qt.AlignRight)


def html_escape(s: str) -> str:
    import html

    return html.escape(str(s))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        icon = resource("icon.png")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1360, 860)
        self.settings = QSettings(ORG, APP_NAME)
        self.stack = QStackedWidget()
        self.home = HomePage(self.settings)
        self.scan_page = ScanPage()
        self.results = ResultsPage()
        for w in (self.home, self.scan_page, self.results):
            self.stack.addWidget(w)
        self.setCentralWidget(self.stack)
        self.home.start.connect(self.start_scan)
        self.scan_page.cancel.connect(self._cancel)
        self.results.back.connect(self._back_home)
        self.thread: QThread | None = None
        self.worker: ScanWorker | None = None

    def start_scan(self, folder: Path, shoot: str, strictness: str, recursive: bool):
        self._t0 = time.monotonic()
        self._overnight = self.home.overnight.isChecked()
        _keep_awake(True)
        self.scan_page.begin(folder)
        self.stack.setCurrentWidget(self.scan_page)
        self.thread = QThread()
        self.worker = ScanWorker(folder, shoot, strictness, recursive)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.scan_page.update, Qt.QueuedConnection)
        self.worker.photo.connect(self.scan_page.add_photo, Qt.QueuedConnection)
        self.worker.stage.connect(self.scan_page.set_stage, Qt.QueuedConnection)
        self.worker.finished.connect(self._done, Qt.QueuedConnection)
        self.worker.failed.connect(self._failed, Qt.QueuedConnection)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def _back_home(self):
        n = self.results.learn_from_changes()
        self.home.notice.setText(f"✓ Learned from {n:,} of your changes: the next shoot will be culled more your way."
                                 if n else "")
        if self.home.folder:
            self.home.set_folder(self.home.folder)
        self.stack.setCurrentWidget(self.home)

    def _cancel(self):
        if self.worker:
            self.worker.stop()

    def _done(self, res: ScanResult):
        self.results.kind = self.worker.shoot if self.worker else "wedding"
        self.results.strictness = self.worker.strictness if self.worker else "normal"
        try:
            from ..history import log_event, photo_dates

            c = {k: sum(1 for v in res.verdicts.values() if v.verdict == k) for k in (KEEP, REVIEW, DUPLICATE, REJECT)}
            first, last = photo_dates(res.measurements)
            log_event(res.folder, "cull", photos=len(res.verdicts) + len(res.errors), keep=c[KEEP],
                      review=c[REVIEW], duplicate=c[DUPLICATE], reject=c[REJECT], unreadable=len(res.errors),
                      important=sum(1 for v in res.verdicts.values() if v.star),
                      photos_from=first, photos_to=last, complete=res.complete,
                      shoot_type=self.worker.shoot if self.worker else None,
                      strictness=self.worker.strictness if self.worker else None,
                      seconds=round(time.monotonic() - self._t0) if getattr(self, "_t0", None) else None)
        except Exception:
            traceback.print_exc()
        self.results.load(res)
        self.stack.setCurrentWidget(self.results)
        _keep_awake(False)
        if self.results.kind == "wedding" and res.complete and not getattr(self, "_overnight", False):
            from ..scan import load_key_people

            if not load_key_people(res.folder) and len(res.verdicts) >= 30:
                QTimer.singleShot(400, self.results._key_people)     # tap the bride, groom and family once
        if getattr(self, "_overnight", False) and res.complete:
            QTimer.singleShot(60_000, _sleep_pc)     # a minute for the results to be saved and seen

    def _failed(self, tb: str):
        log = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME / "error.log"
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(tb, encoding="utf-8")
        except OSError:
            pass
        QMessageBox.critical(self, APP_NAME, f"Something went wrong while analysing.\n\nDetails were saved to:\n{log}")
        self.stack.setCurrentWidget(self.home)

    def closeEvent(self, e):
        self.results.learn_from_changes()
        if self.worker:
            self.worker.stop()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(5000)
        # background jobs on the results page (strictness preview, AI check, stills, training pack)
        for name in ("_sp_thread", "_ai_thread", "_vs_thread", "_tp_thread"):
            t = getattr(self.results, name, None)
            try:
                if t is not None and t.isRunning():
                    t.quit()
                    t.wait()
            except RuntimeError:
                pass
        super().closeEvent(e)


def _excepthook(exc_type, exc, tb):
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    log = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME / "error.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    except OSError:
        pass
    sys.__stderr__ and sys.__stderr__.write(text)


def selftest(folder: Path, out: Path) -> int:
    """Headless check used by the installer build: scan a folder with two
    worker processes (proves the frozen app can start workers) and write a
    summary."""
    import json

    from ..models import verify_all

    res = scan(folder, get_preset("wedding"), workers=2, thumbnails=True)
    summary = {
        "models": verify_all(),
        "counts": res.counts(),
        "errors": {Path(k).name: v for k, v in res.errors.items()},
        "faces_errors": {Path(k).name: m.get("faces_error") for k, m in res.measurements.items() if m.get("faces_error")},
        "embedding_errors": {Path(k).name: m.get("embedding_error") for k, m in res.measurements.items() if m.get("embedding_error")},
        "providers": __import__("pickperfect.embeddings", fromlist=["providers"]).providers(),
        "seconds": round(res.seconds, 2),
    }
    try:   # the Teach me reasons need the text model and tokenizer inside the frozen app
        from ..embeddings import siglip_text_embed

        e = siglip_text_embed(["a person with closed eyes"])
        summary["text_model"] = "ok" if e.shape == (1, 768) else f"bad shape {e.shape}"
    except Exception as ex:
        summary["text_model"] = f"{type(ex).__name__}: {ex}"
    # the overall check stays quiet when its weights are missing, so ask for it here
    summary["overall"] = "ok" if any(v.overall is not None for v in res.verdicts.values()) else "no overall score"
    summary["identity_faces"] = sum(1 for m in res.measurements.values() for f in m.get("faces") or [] if f.get("identity"))
    try:   # arrange: Date > Day/Night > Keep/Reject with renaming, then put everything back
        from .. import layout
        from ..scan import undo_folders

        before = sorted(p.name for p in folder.iterdir())
        opts = layout.LayoutOptions(rename=True, prefix="Test")
        plan = layout.make_layout(folder, res.measurements, res.verdicts, {}, opts)
        done = layout.apply_layout(plan, opts)
        arranged = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()
                          and ".pickperfect" not in p.parts)
        undone = undo_folders(folder)
        after = sorted(p.name for p in folder.iterdir())
        summary["arrange"] = ("ok" if after == before and done.moved == len(plan.dest) and undone >= done.moved
                              else f"before={before} arranged={arranged} after={after} moved={done.moved} "
                              f"undone={undone}")
    except Exception as ex:
        summary["arrange"] = f"{type(ex).__name__}: {ex}"
    try:   # HEIC / HEIF from phones and Canon HIF need libheif inside the frozen app
        import pi_heif

        pi_heif.register_heif_opener()
        summary["heic"] = "ok" if pi_heif.libheif_version() else "no libheif"
    except Exception as ex:
        summary["heic"] = f"{type(ex).__name__}: {ex}"
    try:
        from ..report import write_shoot_report

        summary["report"] = "ok" if write_shoot_report(res).stat().st_size > 1000 else "empty"
    except Exception as ex:
        summary["report"] = f"{type(ex).__name__}: {ex}"
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="pp-selftest-"))
    try:   # Brightness fix / Straighten: Lightroom settings written and taken off again, picture untouched
        from .. import fixes, xmp

        src = next(p for p in folder.iterdir() if p.suffix.lower() == ".jpg")
        j = tmp / src.name
        shutil.copy2(src, j)
        tail = j.read_bytes()[-500:]
        fixes.apply(tmp, str(j), exposure=1.2, straighten=-2.0)
        d = xmp.read_develop(j)
        fixes.undo(tmp, str(j))
        summary["fixes"] = ("ok" if d["Exposure2012"] == "+1.20" and d["CropAngle"] == "-2.00"
                            and xmp.read_develop(j)["Exposure2012"] is None and j.read_bytes()[-500:] == tail
                            else f"bad: {d}")
    except Exception as ex:
        summary["fixes"] = f"{type(ex).__name__}: {ex}"
    try:   # the server key is protected by Windows and reads back
        from .. import second_ai as sa

        blob = sa._protect(b"selftest-key")
        summary["key_store"] = "ok" if sa._unprotect(blob) == b"selftest-key" and blob.startswith(
            "dpapi:" if sys.platform == "win32" else "plain:") else f"bad: {blob[:10]}"
    except Exception as ex:
        summary["key_store"] = f"{type(ex).__name__}: {ex}"
    try:   # video stills need OpenCV's video reader inside the frozen app
        import cv2
        import numpy as np

        from ..videostills import stills_from_video

        v = tmp / "clip.avi"
        w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        for i in range(40):
            w.write(np.full((120, 160, 3), (i * 6) % 255, np.uint8))
        w.release()
        summary["video_stills"] = "ok" if stills_from_video(v, tmp / "stills") else "no stills"
    except Exception as ex:
        summary["video_stills"] = f"{type(ex).__name__}: {ex}"
    try:   # training pack: small copies + decisions
        from ..trainpack import make_pack

        root = make_pack(res, {}, tmp)
        summary["training_pack"] = "ok" if (root / "labels.csv").stat().st_size > 50 and any(
            (root / "photos").iterdir()) else "empty"
    except Exception as ex:
        summary["training_pack"] = f"{type(ex).__name__}: {ex}"
    try:   # every window and dialog can be built inside the frozen app
        app = QApplication.instance() or QApplication(sys.argv[:1])
        theme.apply(app)
        win = MainWindow()
        win.results.load(res, preview=False)
        for dlg in (ProfileDialog(win), SecondAIDialog(win), SortTeachDialog(win), KeyPeopleDialog(res, win),
                    AccuracyDialog(res, 0, win), TeachDialog(win)):
            dlg.deleteLater()
        win.scan_page.strip.restart(folder)
        for p, v in list(res.verdicts.items())[:3]:
            win.scan_page.add_photo(p, v.verdict, v.stage or "", "")
        summary["windows"] = "ok"
    except Exception as ex:
        summary["windows"] = f"{type(ex).__name__}: {ex}"
    shutil.rmtree(tmp, ignore_errors=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    ok = (all(v == "ok" for v in summary["models"].values()) and not summary["faces_errors"]
          and all(summary[k] == "ok" for k in ("fixes", "key_store", "video_stills", "training_pack", "windows"))
          and not summary["embedding_errors"] and sum(summary["counts"].values()) > 0
          and summary["text_model"] == "ok" and summary["identity_faces"] > 0 and summary["arrange"] == "ok"
          and summary["heic"] == "ok" and summary["report"] == "ok" and summary["overall"] == "ok")
    return 0 if ok else 1


def _log_dir() -> Path:
    d = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_streams() -> None:
    """A windowed .exe has no console: sys.stdout/stderr are None and any
    library that prints would crash. Send them to a log file instead."""
    if sys.stdout is None or sys.stderr is None:
        try:
            f = open(_log_dir() / "output.log", "a", encoding="utf-8", buffering=1)
        except OSError:
            f = open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = f
        if sys.stderr is None:
            sys.stderr = f


def main() -> int:
    multiprocessing.freeze_support()
    _ensure_streams()
    if len(sys.argv) >= 4 and sys.argv[1] == "--selftest":
        out = Path(sys.argv[3])
        try:
            return selftest(Path(sys.argv[2]), out)
        except BaseException:
            out.write_text("SELFTEST CRASHED\n" + traceback.format_exc(), encoding="utf-8")
            return 2
    sys.excepthook = _excepthook
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG)
    app.setStyle("Fusion")
    theme.apply(app)   # light or dark, following Windows
    try:
        app.styleHints().colorSchemeChanged.connect(lambda _s: theme.apply(app))
    except Exception:
        pass
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        w.home.set_folder(Path(sys.argv[1]))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
