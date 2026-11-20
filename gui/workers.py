"""
Background work helper.

Reading a PDF or parsing a big document can take a moment. If we did that on
the UI thread the window would freeze ("Not responding"). Qt solves this with
QThread: the slow function runs on a worker thread and reports back through
signals, which Qt delivers safely on the UI thread.

Usage from a page:

    run_task(self, lambda: self.manager.add_resume(name, path),
             on_success=self._added, on_error=self._failed)

The helper keeps a reference to the thread (``owner._running_tasks``) so Python
does not garbage-collect it while it is still running.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class _Task(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self._fn = fn

    def run(self) -> None:  # executed on the worker thread
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 - every error becomes a message
            message = str(exc).strip() or exc.__class__.__name__
            self.failed.emit(message)
            return
        self.succeeded.emit(result)


def run_task(
    owner: Any,
    fn: Callable[[], Any],
    on_success: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> _Task:
    """Run ``fn`` on a background thread and call the callbacks afterwards."""
    task = _Task(fn)
    if on_success is not None:
        task.succeeded.connect(on_success)
    if on_error is not None:
        task.failed.connect(on_error)

    running: list[_Task] = getattr(owner, "_running_tasks", None)
    if running is None:
        running = []
        setattr(owner, "_running_tasks", running)
    running.append(task)

    def _cleanup() -> None:
        if task in running:
            running.remove(task)

    task.finished.connect(_cleanup)
    task.start()
    return task
