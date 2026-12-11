"""
Module: app.py

Purpose:
    Main entry point for launching the FSRST and MediaPipe Facial Enhancement
    Prototype desktop application.

Main responsibilities:
    - Configure centralized application logging.
    - Initialize the PySide6 `QApplication` event loop.
    - Instantiate `PipelineController` (which loads settings and probes hardware).
    - Create and show `MainWindow`.

Important functions:
    - main: Initializes logging, controller, and GUI, then enters `app.exec()`.

Used by:
    - Launched directly by the user via `python app.py`.

Inputs / Outputs:
    - Input: `config/settings.yaml` and interactive GUI events.
    - Output: Desktop application window and exit status code.
"""

import sys
from PySide6.QtWidgets import QApplication

from src.core.pipeline_controller import PipelineController
from src.ui.main_window import MainWindow
from src.utils.logging_config import setup_logging


def main() -> int:
    """
    Launch the PySide6 desktop application and start the Qt event loop.

    Returns:
        Integer exit code from `QApplication.exec()`.
    """
    setup_logging(level="INFO", log_dir="logs", log_file="app.log")
    app = QApplication(sys.argv)
    app.setApplicationName("FSRST & MediaPipe Facial Enhancement Prototype")

    controller = PipelineController(settings_path="config/settings.yaml")
    window = MainWindow(controller=controller)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
