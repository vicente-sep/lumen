"""Tema visual: oscuro neutro (para no contaminar la percepción del color) con acento azul."""
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase

BG = "#141518"
PANEL = "#1c1d21"
PANEL_2 = "#232429"
LINE = "#2d2e34"
TEXT = "#e6e6ea"
TEXT_DIM = "#8b8d96"
ACCENT = "#4f8cff"
ACCENT_2 = "#7aa8ff"
DANGER = "#ff5d5d"
MASK_RED = QColor(255, 70, 90)

FONT_FAMILY = "Inter"


def load_fonts():
    global FONT_FAMILY
    d = Path(__file__).parent / "fonts"
    fam = None
    for f in sorted(d.glob("*.otf")):
        i = QFontDatabase.addApplicationFont(str(f))
        if i >= 0 and fam is None:
            fams = QFontDatabase.applicationFontFamilies(i)
            fam = fams[0] if fams else None
    FONT_FAMILY = fam or "Segoe UI"
    font = QFont(FONT_FAMILY, 10)
    font.setHintingPreference(QFont.PreferNoHinting)
    return font


QSS = f"""
* {{ color: {TEXT}; font-size: 12px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget#side {{ background: {PANEL}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a3c44; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #50535d; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #3a3c44; border-radius: 3px; min-width: 30px; }}
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#title {{ font-size: 15px; font-weight: 600; letter-spacing: 0.5px; }}
QLabel#section {{ color: {TEXT_DIM}; font-size: 10px; font-weight: 600; letter-spacing: 1.2px; }}
QPushButton {{ background: {PANEL_2}; border: 1px solid {LINE}; border-radius: 7px; padding: 6px 12px; }}
QPushButton:hover {{ background: #2b2c33; border-color: #3a3c45; }}
QPushButton:pressed {{ background: #202127; }}
QPushButton:checked {{ background: rgba(79,140,255,0.18); border-color: {ACCENT}; color: white; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_2}; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 8px; color: {TEXT_DIM}; }}
QPushButton#flat:hover {{ color: {TEXT}; background: rgba(255,255,255,0.05); }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 6px; }}
QToolButton:hover {{ background: rgba(255,255,255,0.06); }}
QToolButton:checked {{ background: rgba(79,140,255,0.20); border-color: rgba(79,140,255,0.6); }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 7px 8px; border-radius: 6px; margin: 1px 0; }}
QListWidget::item:hover {{ background: rgba(255,255,255,0.05); }}
QListWidget::item:selected {{ background: rgba(79,140,255,0.22); color: white; }}
QComboBox {{ background: {PANEL_2}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 8px; }}
QComboBox QAbstractItemView {{ background: {PANEL_2}; border: 1px solid {LINE}; selection-background-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QLineEdit, QSpinBox {{ background: {PANEL_2}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 8px; }}
QLineEdit:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border-radius: 4px; border: 1px solid #4a4c55; background: {PANEL_2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item {{ padding: 6px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: rgba(255,255,255,0.06); border-radius: 4px; }}
QMenu {{ background: {PANEL_2}; border: 1px solid {LINE}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 5px; }}
QMenu::item:selected {{ background: {ACCENT}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
QToolTip {{ background: #2a2b31; color: {TEXT}; border: 1px solid {LINE}; border-radius: 6px; padding: 5px 8px; }}
QDialog {{ background: {PANEL}; }}
QTabBar::tab {{ background: transparent; padding: 5px 10px; color: {TEXT_DIM}; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QSplitter::handle {{ background: {BG}; }}
"""
