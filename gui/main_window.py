"""
Main window: a sidebar with four pages and a status bar.

The window owns the two managers and passes them to the pages, so the pages
never create their own database connections. Pages ask for a refresh through
signals; the window decides what to refresh.
"""

from __future__ import annotations

import sys

import config
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.pages import (
    DashboardPage,
    HistoryPage,
    JobsPage,
    LivePage,
    PreparationPage,
    ResumesPage,
    SettingsPage,
)
from gui.theme import apply_theme
from modules.history_manager import HistoryManager
from modules.job_manager import JobManager
from modules.prep_manager import PrepManager
from modules.resume_manager import ResumeManager

NAV_ITEMS = (
    ("Dashboard", "\u25a0"),
    ("Resume profiles", "\u25a4"),
    ("Job descriptions", "\u2263"),
    ("Live interview", "\u25b6"),
    ("Interview prep", "\u270e"),
    ("Interview history", "\u21ba"),
    ("Settings", "\u2699"),
)


class MainWindow(QMainWindow):
    def __init__(self, resume_manager=None, job_manager=None, prep_manager=None, history_manager=None):
        super().__init__()
        config.ensure_directories()

        self.resume_manager = resume_manager or ResumeManager()
        self.job_manager = job_manager or JobManager()
        db_path = getattr(self.resume_manager, "db_path", None)
        self.prep_manager = prep_manager or PrepManager(db_path=db_path)
        self.history_manager = history_manager or HistoryManager(db_path=db_path)

        self.setWindowTitle(f"{config.APP_NAME} {config.APP_VERSION}")
        self.resize(1200, 800)
        self.setMinimumSize(1000, 660)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        notify = self._notify
        self.dashboard_page = DashboardPage(
            self.resume_manager,
            self.job_manager,
            self.prep_manager,
            self.history_manager,
            notify,
        )
        self.resumes_page = ResumesPage(self.resume_manager, notify)
        self.jobs_page = JobsPage(self.job_manager, self.resume_manager, notify)
        self.live_page = LivePage(self.resume_manager, self.job_manager, notify=notify)
        self.prep_page = PreparationPage(
            self.prep_manager, self.resume_manager, self.job_manager, notify
        )
        self.history_page = HistoryPage(
            self.history_manager, self.job_manager, self.resume_manager, notify
        )
        self.settings_page = SettingsPage(self.resume_manager.db_path, notify)

        for page in (
            self.dashboard_page,
            self.resumes_page,
            self.jobs_page,
            self.live_page,
            self.prep_page,
            self.history_page,
            self.settings_page,
        ):
            self.stack.addWidget(page)

        # Any data change updates the dashboard and the dependent lists.
        self.resumes_page.data_changed.connect(self._on_data_changed)
        self.jobs_page.data_changed.connect(self._on_data_changed)
        self.prep_page.data_changed.connect(self._on_data_changed)
        self.history_page.data_changed.connect(self._on_data_changed)

        self.statusBar().showMessage("Ready")
        self._navigate(0)

    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(228)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 20, 16, 16)
        layout.setSpacing(6)

        title = QLabel(config.APP_NAME)
        title.setObjectName("AppTitle")
        subtitle = QLabel("Local interview assistant")
        subtitle.setObjectName("AppSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(18)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QPushButton] = []

        for index, (name, symbol) in enumerate(NAV_ITEMS):
            button = QPushButton(f"  {symbol}    {name}")
            button.setObjectName("NavButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, i=index: self._navigate(i))
            self.nav_group.addButton(button, index)
            self.nav_buttons.append(button)
            layout.addWidget(button)

        layout.addStretch(1)

        footer = QLabel("Offline  \u00b7  no account  \u00b7  no cost")
        footer.setObjectName("SidebarFooter")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        return sidebar

    def _navigate(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)
        page = self.stack.currentWidget()
        refresh = getattr(page, "refresh", None)
        if callable(refresh):
            refresh()

    def _on_data_changed(self) -> None:
        self.dashboard_page.refresh()
        self.jobs_page.refresh()
        self.prep_page.refresh()
        self.live_page.refresh()

    def _notify(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:
        # Stop the audio thread and any generation before the window goes away.
        try:
            self.live_page.shutdown()
        except Exception:  # noqa: BLE001 - never block closing
            pass
        super().closeEvent(event)


def run_app(argv: list[str] | None = None) -> int:
    """Create the QApplication, show the window and enter the event loop."""
    from modules.logging_setup import install_excepthook, setup_logging

    setup_logging()
    install_excepthook()
    config.ensure_directories()
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)
    apply_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()
