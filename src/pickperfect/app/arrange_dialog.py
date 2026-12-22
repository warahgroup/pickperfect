"""Arrange the shoot: Date > Day / Night > Keep / Reject, a ⭐ Important folder
of hard links and one Videos folder. Photos are moved, never copied, and
everything can be put back with one button."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from .. import layout
from ..scan import ScanResult, remap_result
from . import theme

APP_NAME = "PickPerfect"
ORG = "PickPerfect"


def _label(text: str, obj: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    return lab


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


class ArrangeDialog(QDialog):
    arranged = Signal(object)        # layout.LayoutDone

    def __init__(self, result: ScanResult, final: dict[str, str], kind: str, parent=None):
        super().__init__(parent)
        self.result, self.final, self.kind = result, final, kind
        self.settings = QSettings(ORG, APP_NAME)
        self.people = None
        self.clocks = None
        self._closing = False
        self.plan: layout.LayoutPlan | None = None
        self.thread: QThread | None = None
        self.job: _Job | None = None
        self.setWindowTitle(f"{APP_NAME} · Arrange {result.folder.name}")
        self.resize(760, 680)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(_label("Arrange this shoot", "h2"))
        lay.addWidget(_label(
            "Photos are sorted into a folder for each date, then Day and Night (from the time in each photo, "
            "with all cameras' clocks lined up), then Keep, Duplicates and Reject. Review photos go into Keep, so nothing "
            "good is hidden. Photos are moved, not copied: no extra space is used, and \"Put photos back\" on "
            "the home screen undoes everything.", "muted", wrap=True))
        self.example_path = _label(f"{result.folder.name}  ›  date  ›  Day, Night  ›  Keep, Duplicates, Reject", "muted")
        lay.addWidget(self.example_path)

        card = QFrame()
        card.setObjectName("card")
        opts = QVBoxLayout(card)
        opts.setContentsMargins(18, 14, 18, 14)
        row = QHBoxLayout()
        row.addWidget(_label("Night starts at"))
        self.night = QComboBox()
        for h in range(15, 23):
            self.night.addItem(f"{h}:00  ({h - 12} PM)", h)
        self.night.setCurrentIndex(max(0, self.night.findData(int(self.settings.value("arrange/night_from", 18)))))
        self.night.setToolTip("Photos taken from this hour until 5 in the morning go into Night.\n"
                              "After midnight they stay with the night before, so a late reception stays together.")
        self.night.currentIndexChanged.connect(self._replan)
        row.addWidget(self.night)
        row.addStretch()
        opts.addLayout(row)
        self.important = QCheckBox("Also show the ⭐ very important photos together in an \"Important\" folder "
                                   "(no extra space)")
        self.important.setChecked(self.settings.value("arrange/important", "true") == "true")
        self.videos = QCheckBox("Move all videos into one \"Videos\" folder")
        self.videos.setChecked(self.settings.value("arrange/videos", "true") == "true")
        self.videos.toggled.connect(self._replan)
        opts.addWidget(self.important)
        opts.addWidget(self.videos)
        rrow = QHBoxLayout()
        self.rename = QCheckBox("Rename in time order:")
        self.rename.setChecked(self.settings.value("arrange/rename", "false") == "true")
        self.prefix = QLineEdit(self.settings.value("arrange/prefix", "Wedding" if kind == "wedding" else "Photo"))
        self.prefix.setMaximumWidth(180)
        self.example = _label("", "muted")
        self.rename.toggled.connect(self._example)
        self.prefix.textChanged.connect(self._example)
        rrow.addWidget(self.rename)
        rrow.addWidget(self.prefix)
        rrow.addWidget(self.example)
        rrow.addStretch()
        opts.addLayout(rrow)
        lay.addWidget(card)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Folder", "Keep", "Duplicates", "Reject", "⭐", "Couple"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        lay.addWidget(self.table, 1)
        self.warn = _label("", None, wrap=True)
        self.warn.setTextFormat(Qt.RichText)
        lay.addWidget(self.warn)

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.status = _label("Looking at the cameras' clocks and finding the bride and groom…", "muted")
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.go = QPushButton("Arrange")
        self.go.setObjectName("primary")
        self.go.setEnabled(False)
        self.go.clicked.connect(self._arrange)
        btns.addWidget(cancel)
        btns.addWidget(self.go)
        lay.addLayout(btns)
        self._example()
        self.bar.setRange(0, 0)
        self._run(lambda _p: self._make_plan(find_people=True), self._planned)

    # ------------------------------------------------------------ helpers

    def _options(self) -> layout.LayoutOptions:
        return layout.LayoutOptions(night_from=self.night.currentData(), rename=self.rename.isChecked(),
                                    prefix=self.prefix.text().strip() or "Photo", videos=self.videos.isChecked(),
                                    important=self.important.isChecked())

    def _make_plan(self, find_people: bool = False) -> layout.LayoutPlan:
        if find_people and self.people is None:
            from ..arrange import camera_clocks, find_people as fp

            self.clocks = camera_clocks(self.result.measurements)
            try:
                self.people = fp(self.result.measurements, list(self.result.verdicts), self.result.verdicts)
            except Exception:
                self.people = []
        return layout.make_layout(self.result.folder, self.result.measurements, self.result.verdicts,
                                  self.final, self._options(), people=self.people or [],
                                  clocks=self.clocks)

    def _example(self, *_):
        p = self.prefix.text().strip() or "Photo"
        self.example.setText(f"e.g. {p}_0001.CR3, {p}_0002.CR3" if self.rename.isChecked() else "(keep the camera's names)")
        self.prefix.setEnabled(self.rename.isChecked())

    def _run(self, fn, done):
        self.go.setEnabled(False)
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

    def _failed(self, msg: str):
        if self._closing:
            QDialog.reject(self)
            return
        self.bar.setRange(0, 1)
        self.status.setText("Something went wrong.")
        QMessageBox.warning(self, APP_NAME, f"Could not arrange the photos:\n\n{msg}")
        self.go.setEnabled(self.plan is not None)

    def _replan(self, *_):
        if self.people is None or (self.thread and self.thread.isRunning()):
            return
        try:
            self._planned(self._make_plan())
        except Exception as e:
            self._failed(str(e))

    def _planned(self, plan: layout.LayoutPlan):
        if self._closing:
            QDialog.reject(self)
            return
        self.plan = plan
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        first = next((s for s in plan.sections if s.date), None)
        if first:
            self.example_path.setText(f"{plan.folder.name}  ›  {first.date}  ›  Day, Night  ›  Keep, Duplicates, Reject"
                                      + ("   ·   Important   ·   Videos" if plan.important or plan.videos else ""))
        self.table.setRowCount(len(plan.sections))
        for r, s in enumerate(plan.sections):
            couple = "" if not plan.couple_found or not s.date else ("✓" if s.couple else "—")
            for c, val in enumerate([s.title, f"{s.keep:,}", f"{s.duplicates:,}", f"{s.reject:,}", f"{s.important:,}" if s.important else "",
                                     couple]):
                it = QTableWidgetItem(val)
                if c:
                    it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, it)
        lines = []
        if plan.couple_found:
            lines.append(f'<span style="color:{theme.MUTED}">Bride and groom found automatically '
                         "(the two people photographed together most).</span>")
        lines += [f'<span style="color:{theme.REVIEW}">⚠ {w}</span>' for w in plan.warnings]
        self.warn.setText("<br>".join(lines))
        n = len(plan.dest)
        v = (f" and {len(plan.videos):,} video" + ("s" if len(plan.videos) > 1 else "")) if plan.videos else ""
        self.status.setText(f"Ready: {n:,} photos{v} into {len(plan.sections)} folders.")
        self.go.setEnabled(n > 0)

    # ------------------------------------------------------------ doing it

    def _arrange(self):
        self._replan()
        if not self.plan:
            return
        for key, val in [("night_from", self.night.currentData()), ("important", self.important.isChecked()),
                         ("videos", self.videos.isChecked()), ("rename", self.rename.isChecked()),
                         ("prefix", self.prefix.text().strip())]:
            self.settings.setValue(f"arrange/{key}", ("true" if val else "false") if isinstance(val, bool) else val)
        if QMessageBox.question(self, APP_NAME, f"Move {len(self.plan.dest):,} photos into the new folders now?\n\n"
                                "Nothing is copied or deleted. \"Put photos back\" undoes it.") != QMessageBox.Yes:
            return
        plan, opts = self.plan, self._options()
        self.status.setText("Moving photos…")
        self._run(lambda p: layout.apply_layout(plan, opts, p), self._finished)

    def _finished(self, done: layout.LayoutDone):
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        remap_result(self.result, done.mapping)
        try:
            from ..history import log_event

            log_event(self.result.folder, "arrange", moved=done.moved, videos=done.videos, important=done.linked,
                      folders=len(self.plan.sections) if self.plan else 0, renamed=self.rename.isChecked())
        except Exception:
            pass
        msg = f"Done. {done.moved:,} photos are arranged by date, day and night."
        if done.videos:
            msg += f"\n{done.videos:,} video{'s are' if done.videos > 1 else ' is'} in the Videos folder."
        if done.linked:
            msg += f"\n{done.linked:,} very important photos are also in the Important folder (no extra space)."
        if done.link_error:
            msg += f"\n\n{done.link_error}"
        msg += "\n\nTo undo, press \"Put photos back\" on the home screen."
        QMessageBox.information(self, APP_NAME, msg)
        self.arranged.emit(done)
        self.accept()

    def reject(self):
        if self.thread and self.thread.isRunning():
            if self.status.text().startswith("Moving"):
                return        # never stop half way through moving files
            self._closing = True       # closes itself when the look-around finishes
            self.hide()
            return
        super().reject()
