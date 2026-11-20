"""One module per screen in the main window."""

from .dashboard import DashboardPage
from .history import HistoryPage
from .jobs import JobsPage
from .live import LivePage
from .preparation import PreparationPage
from .resumes import ResumesPage
from .settings import SettingsPage

__all__ = [
    "DashboardPage",
    "HistoryPage",
    "JobsPage",
    "LivePage",
    "PreparationPage",
    "ResumesPage",
    "SettingsPage",
]
