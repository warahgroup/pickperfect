"""Colours and the Qt style sheet for PickPerfect."""

DARK = dict(BG="#121212", PANEL="#1A1A1A", CARD="#222222", BORDER="#333333", TEXT="#F2F2F0", MUTED="#A3A39C",
            ACCENT="#FFC531", ACCENT_HOVER="#FFD45C", ON_ACCENT="#1A1500",
            KEEP="#34C77B", REVIEW="#FF8A3D", DUPLICATE="#5B9BFF", GROUP="#34C77B", PICK="#FFC531", REJECT="#EF5350", ERROR="#8A8F9C", STAR="#FFC531")
LIGHT = dict(BG="#F5F5F2", PANEL="#FFFFFF", CARD="#FFFFFF", BORDER="#DDDDD6", TEXT="#1C1C1A", MUTED="#6B6B64",
             ACCENT="#F5B400", ACCENT_HOVER="#FFC531", ON_ACCENT="#1A1500",
             KEEP="#1E9E5A", REVIEW="#E8711F", DUPLICATE="#2F6FD6", GROUP="#1E9E5A", PICK="#D99A00", REJECT="#D93A37", ERROR="#80858F", STAR="#D99A00")

MODE = "dark"
BG = PANEL = CARD = BORDER = TEXT = MUTED = ACCENT = ACCENT_HOVER = ON_ACCENT = KEEP = REVIEW = DUPLICATE = GROUP = PICK = REJECT = ERROR = STAR = ""


def _set(palette: dict) -> None:
    globals().update(palette)


_set(DARK)

VERDICT_LABEL = {"keep": "Keep", "review": "Review", "duplicate": "Duplicate", "reject": "Reject", "error": "Unreadable"}
VERDICT_COLOR: dict[str, str] = {}


def _asset(name: str) -> str:
    import sys
    from pathlib import Path

    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    p = base / "assets" / name
    if not p.exists():
        p = Path(__file__).resolve().parent / "assets" / name
    return p.as_posix()


def stylesheet() -> str:
    check = _asset("check.svg")
    return f"""
* {{ font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#page {{ background: {BG}; }}
QLabel#title {{ font-size: 26pt; font-weight: 600; }}
QLabel#h2 {{ font-size: 14pt; font-weight: 600; }}
QLabel#muted, QLabel[muted="true"] {{ color: {MUTED}; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#drop {{ background: {PANEL}; border: 2px dashed {BORDER}; border-radius: 14px; }}
QFrame#drop[hover="true"] {{ border-color: {ACCENT}; }}
QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 16px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; }}
QPushButton#primary {{ background: {ACCENT}; color: {ON_ACCENT}; border: none; font-weight: 600; padding: 10px 26px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {BORDER}; }}
QPushButton[seg="true"] {{ border-radius: 0; padding: 8px 18px; }}
QPushButton[seg="true"]:checked {{ background: {ACCENT}; color: {ON_ACCENT}; border-color: {ACCENT}; }}
QPushButton#keep:hover {{ border-color: {KEEP}; }}
QPushButton#review:hover {{ border-color: {REVIEW}; }}
QPushButton#reject:hover {{ border-color: {REJECT}; }}
QPushButton#duplicate:hover {{ border-color: {DUPLICATE}; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 7px 10px; min-width: 220px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: {ACCENT}; selection-color: {ON_ACCENT}; border: 1px solid {BORDER}; }}
QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 8px; }}
QDialog {{ background: {BG}; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 8px; border: 2px solid {MUTED}; background: {BG}; }}
QRadioButton::indicator:checked {{ border: 2px solid {ACCENT}; background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {ACCENT}, stop:0.55 {ACCENT}, stop:0.6 {BG}); }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {BORDER}; border-radius: 4px; background: {CARD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{check}"); }}
QToolButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 16px; }}
QToolButton:hover {{ border-color: {ACCENT}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 7px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT}; color: {ON_ACCENT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QTableWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER}; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER}; padding: 6px; }}
QLabel#h3 {{ font-size: 11pt; font-weight: 600; }}
QProgressBar {{ background: {CARD}; border: none; border-radius: 6px; height: 12px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 6px; }}
QListView {{ background: {BG}; border: none; outline: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QTabBar::tab {{ background: transparent; padding: 8px 16px; color: {MUTED}; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; }}
QMessageBox {{ background: {PANEL}; }}
"""


def apply(app, mode: str | None = None) -> str:
    """Use the PC's light or dark mode (or the one given) and style the app.
    Returns the mode used."""
    global MODE
    if mode is None:
        mode = "dark"
        try:
            from PySide6.QtCore import Qt

            if app.styleHints().colorScheme() == Qt.ColorScheme.Light:
                mode = "light"
        except Exception:
            pass
    MODE = mode
    _set(LIGHT if mode == "light" else DARK)
    VERDICT_COLOR.clear()
    VERDICT_COLOR.update({"keep": KEEP, "review": REVIEW, "duplicate": DUPLICATE, "reject": REJECT, "error": ERROR})
    app.setStyleSheet(stylesheet())
    return mode


STYLE = stylesheet()
VERDICT_COLOR.update({"keep": KEEP, "review": REVIEW, "duplicate": DUPLICATE, "reject": REJECT, "error": ERROR})
