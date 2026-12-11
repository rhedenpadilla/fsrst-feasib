"""
Module: workers.py

Purpose:
    Provides PySide6 `QThread` background worker classes so long-running tasks
    (such as loading checkpoints, running FSRST inference, or running MediaPipe
    Face Landmarker) do not freeze the desktop GUI.

Main responsibilities:
    - Execute a callable with arguments on a background thread.
    - Emit `finished_with_result` when the task succeeds.
    - Emit `failed_with_error` with a readable error message if an exception occurs.

Important classes:
    - TaskWorker: Reusable `QThread` subclass wrapping any backend function.

Used by:
    - `src/ui/main_window.py`

Inputs / Outputs:
    - Input: A Python function (`fn`) plus positional and keyword arguments.
    - Output: Qt signals carrying either the return value or an error string.
"""

from typing import Any, Callable
from PySide6.QtCore import QThread, Signal


class TaskWorker(QThread):
    """
    Generic background worker thread for running backend operations safely.
    """

    finished_with_result = Signal(object)
    failed_with_error = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """
        Store the function and arguments to run in the background thread.

        Args:
            fn: Backend callable to execute.
            *args: Positional arguments forwarded to `fn`.
            **kwargs: Keyword arguments forwarded to `fn`.
        """
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        """Execute the target function and emit success or failure signals."""
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.finished_with_result.emit(result)
        except Exception as exc:
            self.failed_with_error.emit(str(exc))
