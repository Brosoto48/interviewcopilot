"""Desktop interface (PySide6) for InterviewCopilot.

The GUI is a thin layer on top of the Phase 1 modules:

    gui/theme.py        colours and the global stylesheet (dark theme)
    gui/workers.py      run slow work in a background thread (keeps UI responsive)
    gui/widgets.py      small reusable pieces (cards, chips, labels, dialogs)
    gui/main_window.py  sidebar + page stack, and run_app()
    gui/pages/          one file per screen
"""
