"""Colours and the Qt style sheet for PickPerfect."""

BG = "#111318"
PANEL = "#181B22"
CARD = "#1F232C"
BORDER = "#2A2F3A"
TEXT = "#E8EAF0"
MUTED = "#9AA1B2"
ACCENT = "#7C5CFF"
ACCENT_HOVER = "#8F74FF"
KEEP = "#2FBF71"
REVIEW = "#F2B233"
REJECT = "#EF5350"
ERROR = "#8A8F9C"

VERDICT_COLOR = {"keep": KEEP, "review": REVIEW, "reject": REJECT, "error": ERROR}
VERDICT_LABEL = {"keep": "Keep", "review": "Review", "reject": "Reject", "error": "Unreadable"}

STYLE = f"""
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
QPushButton#primary {{ background: {ACCENT}; border: none; font-weight: 600; padding: 10px 26px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {BORDER}; }}
QPushButton[seg="true"] {{ border-radius: 0; padding: 8px 18px; }}
QPushButton[seg="true"]:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QPushButton#keep:hover {{ border-color: {KEEP}; }}
QPushButton#review:hover {{ border-color: {REVIEW}; }}
QPushButton#reject:hover {{ border-color: {REJECT}; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 7px 10px; min-width: 220px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: {ACCENT}; border: 1px solid {BORDER}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {BORDER}; border-radius: 4px; background: {CARD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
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
