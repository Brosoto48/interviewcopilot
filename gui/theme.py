"""
Dark theme for InterviewCopilot.

Qt stylesheets (QSS) look a lot like CSS. We set one global stylesheet on the
QApplication and then style individual widgets by ``objectName`` (for example
``QLabel#H1``) or by a custom property (``QPushButton[variant="primary"]``).

Keeping every colour in this one file means the whole app can be re-skinned by
editing a handful of values.
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

COLORS = {
    "bg": "#12141a",
    "surface": "#171a22",
    "surface_alt": "#1e232e",
    "border": "#262b36",
    "text": "#e6e8ee",
    "muted": "#8b93a3",
    "accent": "#4b74ff",
    "accent_hover": "#5f85ff",
    "danger": "#ff8b95",
    "success": "#6ee7b7",
}

# Plain string (not an f-string) so the many CSS braces do not need escaping.
APP_STYLESHEET = """
* {
    font-family: "Segoe UI", "Inter", "Noto Sans", "DejaVu Sans", sans-serif;
}

QMainWindow, QDialog, QWidget {
    background-color: #12141a;
    color: #e6e8ee;
    font-size: 14px;
}

/* ---------------------------------------------------------------- sidebar */
QWidget#Sidebar {
    background-color: #171a22;
    border-right: 1px solid #262b36;
}

QLabel#AppTitle {
    font-size: 18px;
    font-weight: 700;
    color: #ffffff;
}

QLabel#AppSubtitle {
    font-size: 12px;
    color: #8b93a3;
}

QLabel#SidebarFooter {
    font-size: 11px;
    color: #6b7385;
}

QPushButton#NavButton {
    text-align: left;
    padding: 9px 14px;
    border: 1px solid transparent;
    border-radius: 8px;
    background: transparent;
    color: #aab2c2;
    font-weight: 500;
}

QPushButton#NavButton:hover {
    background-color: #1e232e;
    color: #ffffff;
}

QPushButton#NavButton:checked {
    background-color: #232b3d;
    border-color: #33405a;
    color: #ffffff;
}

/* ---------------------------------------------------------------- labels */
QLabel#H1 {
    font-size: 22px;
    font-weight: 700;
    color: #ffffff;
}

QLabel#H2 {
    font-size: 15px;
    font-weight: 600;
    color: #f2f4f8;
}

QLabel#Muted {
    color: #8b93a3;
}

QLabel#StatValue {
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
}

QLabel#Chip {
    background-color: #232936;
    border: 1px solid #2f3747;
    border-radius: 9px;
    padding: 2px 9px;
    font-size: 12px;
    color: #cdd6f4;
}

QLabel#ChipActive {
    background-color: #1d3a2f;
    border: 1px solid #245c47;
    border-radius: 9px;
    padding: 2px 9px;
    font-size: 12px;
    color: #6ee7b7;
}

QLabel#Error {
    color: #ff8b95;
}

/* ----------------------------------------------------------------- cards */
QFrame#Card {
    background-color: #171a22;
    border: 1px solid #262b36;
    border-radius: 12px;
}

QFrame#Divider {
    background-color: #262b36;
    max-height: 1px;
    border: none;
}

/* --------------------------------------------------------------- buttons */
QPushButton {
    background-color: #222835;
    border: 1px solid #2f3747;
    border-radius: 8px;
    padding: 7px 14px;
    color: #e6e8ee;
}

QPushButton:hover {
    background-color: #2a3140;
}

QPushButton:pressed {
    background-color: #1d232e;
}

QPushButton:disabled {
    background-color: #1a1e27;
    border-color: #242a35;
    color: #5f6675;
}

QPushButton[variant="primary"] {
    background-color: #4b74ff;
    border-color: #5b82ff;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[variant="primary"]:hover {
    background-color: #5f85ff;
}

QPushButton[variant="primary"]:pressed {
    background-color: #3f63e0;
}

QPushButton[variant="danger"] {
    background-color: #2a1b1f;
    border-color: #5a2b33;
    color: #ff8b95;
}

QPushButton[variant="danger"]:hover {
    background-color: #3a2228;
}

/* ----------------------------------------------------------------- lists */
QListWidget {
    background-color: #171a22;
    border: 1px solid #262b36;
    border-radius: 10px;
    padding: 4px;
    outline: 0;
}

QListWidget::item {
    padding: 9px 10px;
    border-radius: 7px;
    color: #c8cfdb;
}

QListWidget::item:hover {
    background-color: #1e232e;
}

QListWidget::item:selected {
    background-color: #26314a;
    color: #ffffff;
}

QTreeWidget {
    background-color: #171a22;
    border: 1px solid #262b36;
    border-radius: 10px;
    outline: 0;
}

QTreeWidget::item {
    padding: 4px 6px;
}

QTreeWidget::item:selected {
    background-color: #26314a;
    color: #ffffff;
}

/* ---------------------------------------------------------------- inputs */
QPlainTextEdit, QTextEdit, QLineEdit, QComboBox {
    background-color: #12151c;
    border: 1px solid #2b3241;
    border-radius: 8px;
    padding: 7px 9px;
    color: #e6e8ee;
    selection-background-color: #3a4a72;
}

QPlainTextEdit:focus, QTextEdit:focus, QLineEdit:focus, QComboBox:focus {
    border-color: #4b74ff;
}

QComboBox QAbstractItemView {
    background-color: #171a22;
    border: 1px solid #2b3241;
    selection-background-color: #26314a;
}

/* ------------------------------------------------------------------ tabs */
QTabWidget::pane {
    border: 1px solid #262b36;
    border-radius: 10px;
    background-color: #171a22;
    top: -1px;
}

QTabBar::tab {
    background: transparent;
    color: #98a1b2;
    padding: 7px 14px;
    border: 1px solid transparent;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

QTabBar::tab:selected {
    background-color: #171a22;
    border-color: #262b36;
    border-bottom-color: #171a22;
    color: #ffffff;
}

/* ---------------------------------------------------------------- chrome */
QScrollArea {
    border: none;
    background: transparent;
}

QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background-color: #2f3747;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: #3c4559;
}

QScrollBar::add-line, QScrollBar::sub-line {
    height: 0;
    width: 0;
}

QSplitter::handle {
    background: transparent;
}

QStatusBar {
    background-color: #171a22;
    border-top: 1px solid #262b36;
    color: #8b93a3;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #3a4252;
    border-radius: 4px;
    background-color: #12151c;
}

QCheckBox::indicator:checked {
    background-color: #4b74ff;
    border-color: #5b82ff;
}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the dark theme to the whole application."""
    app.setStyle("Fusion")  # a consistent base look on Windows and Linux
    app.setStyleSheet(APP_STYLESHEET)
