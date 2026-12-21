"""Arrange photos: the window that lines up cameras, names moments and people,
picks the order and the album, then renames or moves the files (no copies)."""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea,
                               QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import arrange
from ..scan import ScanResult, remap_result, thumb_path
from . import theme

APP_NAME = "PickPerfect"


def _label(text: str, obj: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    return lab


def _fmt_offset(s: float) -> str:
    sign = "+" if s >= 0 else "−"
    s = abs(int(round(s)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    parts = ([f"{h} h"] if h else []) + ([f"{m} min"] if m else []) + ([f"{sec} s"] if sec or not (h or m) else [])
    return sign + " ".join(parts)


class _Job(QObject):
    """Runs one function on a worker thread."""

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
            self.failed.emit(f"{type(e).__name__}: {e}\n\n" + traceback.format_exc(limit=4))


def _section(title: str, note: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 14, 18, 14)
    lay.setSpacing(8)
    lay.addWidget(_label(title, "h3"))
    if note:
        lay.addWidget(_label(note, "muted", wrap=True))
    return card, lay


class ArrangeDialog(QDialog):
    arranged = Signal(object)        # Done

    def __init__(self, result: ScanResult, final: dict[str, str], kind: str, parent=None):
        super().__init__(parent)
        self.result, self.final, self.kind = result, final, kind
        self.clocks: list[arrange.CameraClock] = []
        self.moments: list[arrange.Moment] = []
        self.people: list[arrange.Person] = []
        self.thread: QThread | None = None
        self.job: _Job | None = None
        self.setWindowTitle("Arrange photos")
        self.setMinimumSize(980, 780)
        self.setStyleSheet(
            f"QDialog {{ background: {theme.BG}; }} QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {theme.CARD}; "
            f"color: {theme.TEXT}; border: 1px solid {theme.BORDER}; border-radius: 6px; padding: 5px 8px; }} "
            f"QTableWidget, QListWidget {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER}; "
            f"border-radius: 8px; gridline-color: {theme.BORDER}; }} QHeaderView::section {{ background: {theme.CARD}; "
            f"color: {theme.MUTED}; border: none; padding: 6px; }} QLabel#h3 {{ font-size: 15px; font-weight: 600; }} "
            f"QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 8px; border: 2px solid {theme.MUTED}; "
            f"background: {theme.BG}; }} QRadioButton::indicator:checked {{ border: 2px solid {theme.ACCENT}; "
            f"background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {theme.ACCENT}, "
            f"stop:0.55 {theme.ACCENT}, stop:0.6 {theme.BG}); }}")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 16)
        outer.addWidget(_label("Arrange photos", "h2"))
        outer.addWidget(_label("Puts your photos in order: across all cameras, by moment, with names you can read. "
                               "No photo is copied: files are renamed or moved on the same drive, which is instant "
                               "and takes no extra space. Everything can be undone.", "muted", wrap=True))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("arrangeBody")
        body.setStyleSheet(f"QWidget#arrangeBody {{ background: {theme.BG}; }}")
        scroll.viewport().setStyleSheet(f"background: {theme.BG};")
        self.body = QVBoxLayout(body)
        self.body.setSpacing(12)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # 1. which photos
        card, lay = _section("Which photos")
        self.which = QComboBox()
        self.which.addItem("Keep photos only", "keep")
        self.which.addItem("Keep and Review photos", "keep_review")
        self.which.addItem("All photos", "all")
        self.which.currentIndexChanged.connect(self._refresh_warnings)
        lay.addWidget(self.which)
        self.body.addWidget(card)

        # 2. clocks
        card, lay = _section("Camera clocks", "When two or more cameras shot the same event, PickPerfect matches photos "
                                              "of the same moment and measures how far apart their clocks were. "
                                              "Change a number if you know better.")
        self.clock_table = QTableWidget(0, 4)
        self.clock_table.setHorizontalHeaderLabels(["Camera", "Photos", "Found", "Fix (minutes)"])
        self.clock_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3):
            self.clock_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.clock_table.verticalHeader().hide()
        self.clock_table.setMaximumHeight(150)
        self.clock_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.clock_table)
        self.redo_moments = QPushButton("Use these clock fixes")
        self.redo_moments.clicked.connect(self._recompute_moments)
        self.redo_moments.setEnabled(False)
        lay.addWidget(self.redo_moments, 0, Qt.AlignLeft)
        self.body.addWidget(card)

        # 3. moments
        card, lay = _section("Moments", "The shoot is split where time jumps or the scene changes. Names are a guess "
                                        "from what the photos show: click a name to change it.")
        self.moment_table = QTableWidget(0, 3)
        self.moment_table.setHorizontalHeaderLabels(["Name", "Photos", "Time"])
        self.moment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2):
            self.moment_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.moment_table.verticalHeader().hide()
        self.moment_table.setMinimumHeight(200)
        lay.addWidget(self.moment_table)
        self.body.addWidget(card)

        # 4. people
        card, lay = _section("People")
        self.people_note = _label("Faces grouped by person, most photographed first. Double-click a name to "
                                  "type who it is (Bride, Groom, Amma...).", "muted", wrap=True)
        lay.addWidget(self.people_note)
        self.people_list = QListWidget()
        self.people_list.setViewMode(QListView.IconMode)
        self.people_list.setIconSize(QSize(96, 96))
        self.people_list.setGridSize(QSize(132, 142))
        self.people_list.setMovement(QListView.Static)
        self.people_list.setResizeMode(QListView.Adjust)
        self.people_list.setWrapping(False)
        self.people_list.setFixedHeight(172)
        self.people_list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        lay.addWidget(self.people_list)
        self.body.addWidget(card)

        # 5. order and names
        card, lay = _section("Order and names")
        row = QHBoxLayout()
        self.order_group = QButtonGroup(self)
        for i, (key, text) in enumerate([("time", "By time"), ("story", "Story order"), ("best", "Best first in each moment")]):
            b = QRadioButton(text)
            b.setProperty("key", key)
            b.setChecked(i == 0)
            self.order_group.addButton(b, i)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(_label("New names"))
        self.prefix = QLineEdit(kind.capitalize() if kind != "general" else "Photo")
        self.prefix.setMaximumWidth(220)
        self.prefix.textChanged.connect(self._update_example)
        row.addWidget(self.prefix)
        self.keep_name = QCheckBox("Keep the camera's file name at the end")
        self.keep_name.toggled.connect(self._update_example)
        row.addWidget(self.keep_name)
        row.addStretch()
        lay.addLayout(row)
        self.example = _label("", "muted")
        lay.addWidget(self.example)
        self.body.addWidget(card)

        # 6. how
        card, lay = _section("How")
        self.mode_rename = QRadioButton("Rename in place: photos stay in their folder, in the new order")
        self.mode_folders = QRadioButton("Make a folder for each moment and move the photos into it")
        self.mode_rename.setChecked(True)
        lay.addWidget(self.mode_rename)
        lay.addWidget(self.mode_folders)
        row = QHBoxLayout()
        self.album_on = QCheckBox("Album picks: the best")
        self.album_on.setChecked(True)
        self.album_n = QSpinBox()
        self.album_n.setRange(10, 500)
        self.album_n.setValue(80)
        self.album_n.valueChanged.connect(self._refresh_warnings)
        self.album_on.toggled.connect(self._refresh_warnings)
        row.addWidget(self.album_on)
        row.addWidget(self.album_n)
        row.addWidget(_label("photos, every moment and every key person included", "muted"))
        row.addStretch()
        lay.addLayout(row)
        self.people_folders = QCheckBox("A folder for each key person")
        lay.addWidget(self.people_folders)
        lay.addWidget(_label(f"Album and people folders go in \"{arrange.LINKS_DIR}\". They are links to the same "
                             "files, so they take no extra space either.", "muted", wrap=True))
        self.body.addWidget(card)

        self.warn = _label("", wrap=True)
        self.warn.setStyleSheet(f"color: {theme.REVIEW};")
        self.body.addWidget(self.warn)
        self.body.addStretch()

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.status = _label("Looking at cameras, moments and faces…", "muted")
        outer.addWidget(self.bar)
        outer.addWidget(self.status)
        btns = QHBoxLayout()
        btns.addStretch()
        close = QPushButton("Cancel")
        close.clicked.connect(self.reject)
        self.go = QPushButton("Arrange")
        self.go.setObjectName("primary")
        self.go.setEnabled(False)
        self.go.clicked.connect(self._arrange)
        btns.addWidget(close)
        btns.addWidget(self.go)
        outer.addLayout(btns)
        self._update_example()
        self._run(self._analyse, self._analysed)

    # ------------------------------------------------------------ analysis

    def _run(self, fn, done):
        self.bar.setRange(0, 0)
        self.bar.show()
        self.thread = QThread()
        self.job = _Job(fn)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        # queued: these run on the window's thread, never on the worker's
        self.job.progress.connect(self._progress, Qt.QueuedConnection)
        self.job.finished.connect(done, Qt.QueuedConnection)
        self.job.failed.connect(self._failed, Qt.QueuedConnection)
        self.job.finished.connect(self.thread.quit)
        self.job.failed.connect(self.thread.quit)
        self.thread.start()

    def _progress(self, d: int, t: int):
        self.bar.setRange(0, max(t, 1))
        self.bar.setValue(d)

    def _analyse(self, _progress):
        ms = self.result.measurements
        clocks = arrange.camera_clocks(ms)
        times = arrange.corrected_times(ms, {c.camera: c.offset_s for c in clocks})
        moments = arrange.find_moments(list(self.result.verdicts), ms, times, self.kind)
        people = arrange.find_people(ms, list(self.result.verdicts), self.result.verdicts)
        return clocks, moments, people

    def _analysed(self, out):
        self.clocks, self.moments, self.people = out
        self.bar.hide()
        self._fill_clocks()
        self._fill_moments()
        self._fill_people()
        self.go.setEnabled(True)
        self._refresh_warnings()

    def _failed(self, msg: str):
        self.bar.hide()
        self.go.setEnabled(bool(self.moments))
        self.status.setText("Something went wrong.")
        QMessageBox.warning(self, APP_NAME, msg)

    def _fill_clocks(self):
        t = self.clock_table
        t.setRowCount(len(self.clocks))
        self.clock_spins = {}
        for r, c in enumerate(self.clocks):
            t.setItem(r, 0, QTableWidgetItem(c.camera + ("   (main camera)" if c.reference else "")))
            t.setItem(r, 1, QTableWidgetItem(f"{c.photos:,}"))
            found = ("reference" if c.reference else _fmt_offset(c.offset_s) + f"  ({c.matches} matching photos)"
                     if c.sure else "could not tell")
            t.setItem(r, 2, QTableWidgetItem(found))
            spin = QDoubleSpinBox()
            spin.setRange(-24 * 60 * 30, 24 * 60 * 30)   # up to a month off (wrong date)
            spin.setDecimals(1)
            spin.setValue(c.offset_s / 60)
            spin.setEnabled(not c.reference)
            spin.valueChanged.connect(lambda _v: self.redo_moments.setEnabled(True))
            t.setCellWidget(r, 3, spin)
            self.clock_spins[c.camera] = spin
        self.clock_table.parentWidget().setVisible(len(self.clocks) > 1)
        if len(self.clocks) <= 1:
            self.status.setText("One camera: no clock to line up.")

    def _offsets(self) -> dict[str, float]:
        return {cam: spin.value() * 60 for cam, spin in getattr(self, "clock_spins", {}).items()}

    def _recompute_moments(self):
        self.redo_moments.setEnabled(False)
        offsets = self._offsets()

        def work(_p):
            times = arrange.corrected_times(self.result.measurements, offsets)
            return arrange.find_moments(list(self.result.verdicts), self.result.measurements, times, self.kind)

        def done(moments):
            self.bar.hide()
            self.moments = moments
            self._fill_moments()
            self._refresh_warnings()

        self._run(work, done)

    def _fill_moments(self):
        t = self.moment_table
        t.setRowCount(len(self.moments))
        for r, m in enumerate(self.moments):
            name = QTableWidgetItem(m.name)
            name.setData(Qt.UserRole, m.index)
            t.setItem(r, 0, name)
            for col, text in ((1, f"{len(m.paths):,}"), (2, _time_range(m))):
                it = QTableWidgetItem(text)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                t.setItem(r, col, it)

    def _fill_people(self):
        self.people_list.clear()
        for pr in [p for p in self.people if p.key]:
            it = QListWidgetItem(_face_icon(self.result.folder, pr.face), pr.name)
            it.setData(Qt.UserRole, pr.id)
            it.setToolTip(f"In {len(pr.photos):,} photos")
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            self.people_list.addItem(it)
        if not self.people:
            self.people_list.hide()
            self.people_note.setText("No faces clear enough to group by person in this shoot.")
            self.people_folders.setEnabled(False)

    # ------------------------------------------------------------ options

    def _options(self) -> arrange.Options:
        names = {}
        for r in range(self.moment_table.rowCount()):
            it = self.moment_table.item(r, 0)
            names[it.data(Qt.UserRole)] = it.text()
        people = {}
        for i in range(self.people_list.count()):
            it = self.people_list.item(i)
            people[it.data(Qt.UserRole)] = it.text()
        return arrange.Options(
            which=self.which.currentData(),
            order=self.order_group.checkedButton().property("key"),
            mode="folders" if self.mode_folders.isChecked() else "rename",
            prefix=self.prefix.text().strip() or "Photo",
            keep_original_name=self.keep_name.isChecked(),
            album=self.album_n.value() if self.album_on.isChecked() else 0,
            people_folders=self.people_folders.isChecked(),
            clock_offsets=self._offsets(),
            moment_names=names,
            person_names=people,
        )

    def _update_example(self):
        p = arrange._safe(self.prefix.text().strip() or "Photo")
        tail = "_IMG_4021" if self.keep_name.isChecked() else ""
        self.example.setText(f"For example: {p}_0001{tail}.CR3, {p}_0002{tail}.CR3 … (the .xmp files follow)")

    def _plan(self) -> arrange.Plan:
        opts = self._options()
        return arrange.make_plan(self.result.folder, self.result.measurements, self.result.verdicts, self.final,
                                 opts, self.kind, self.clocks, self.moments, self.people)

    def _refresh_warnings(self, *_):
        if not self.moments and not self.people:
            return
        try:
            plan = self._plan()
        except Exception as e:
            self.warn.setText(f"{type(e).__name__}: {e}")
            return
        self.go.setText(f"Arrange {len(plan.order):,} photos")
        self.go.setEnabled(bool(plan.order))
        self.warn.setText("\n".join("⚠ " + w for w in plan.warnings))
        self.status.setText(f"{len(plan.moments)} moments, {sum(p.key for p in plan.people)} key people"
                            + (f", {len(plan.album)} album picks" if plan.album else ""))

    # ------------------------------------------------------------ doing it

    def _arrange(self):
        opts = self._options()
        plan = self._plan()
        how = "renamed in their folder" if opts.mode == "rename" else "moved into a folder for each moment"
        if QMessageBox.question(self, APP_NAME, f"{len(plan.order):,} photos will be {how}, together with their .xmp "
                                "files. Nothing is copied or deleted, and you can undo it with \"Put photos back\" when you open this shoot again."
                                ) != QMessageBox.Yes:
            return
        self.go.setEnabled(False)
        self.status.setText("Arranging…")
        self._run(lambda progress: arrange.apply_plan(plan, opts, progress), self._finished)

    def _finished(self, done: arrange.Done):
        self.bar.hide()
        remap_result(self.result, done.mapping)
        msg = [f"Done. {done.moved:,} photos are in order."]
        if done.linked:
            msg.append(f"Album and people folders are in \"{arrange.LINKS_DIR}\" ({done.linked:,} links, no extra space).")
        if done.link_error:
            msg.append(done.link_error)
        if done.names_file:
            msg.append(f"A list of old and new names is in {done.names_file.name} in the .pickperfect folder.")
        QMessageBox.information(self, APP_NAME, "\n\n".join(msg))
        self.arranged.emit(done)
        self.accept()

    def reject(self):
        if self.thread and self.thread.isRunning():
            return   # never stop half way through moving files
        super().reject()


def _time_range(m: arrange.Moment) -> str:
    if not m.start:
        return ""
    if m.end and m.end.date() != m.start.date():
        return f"{m.start:%d %b %H:%M} – {m.end:%d %b %H:%M}"
    return f"{m.start:%d %b  %H:%M} – {m.end:%H:%M}" if m.end else f"{m.start:%d %b %H:%M}"


def _face_icon(folder: Path, face) -> QIcon:
    if not face:
        return QIcon()
    path, (x, y, w, h) = face
    img = QImage(str(thumb_path(folder, path)))
    if img.isNull():
        return QIcon()
    W, H = img.width(), img.height()
    side = max(w * W, h * H) * 1.6
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    r = QRect(int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)), int(side), int(side)).intersected(img.rect())
    return QIcon(QPixmap.fromImage(img.copy(r)).scaled(96, 96, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
