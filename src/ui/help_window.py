"""
Module: help_window.py

Purpose:
    Provides Tab 5 (Help and Application Information) and a built-in document
    viewer dialog so users can read `docs/USER_MANUAL.md` and
    `docs/CODE_WALKTHROUGH.md` directly inside the application.

Main responsibilities:
    - Summarize the prototype's purpose, still-image-only scope, and tabs.
    - Display verified hardware info and official FSRST / MediaPipe links.
    - Provide buttons to open `USER_MANUAL.md` and `CODE_WALKTHROUGH.md`.

Important classes:
    - DocumentViewerDialog: Modal dialog displaying a Markdown documentation file.
    - HelpTabWidget: `QWidget` used as Tab 5 in `MainWindow`.

Used by:
    - `src/ui/main_window.py`

Inputs / Outputs:
    - Input: `PipelineController` diagnostics and local documentation files.
    - Output: Informational UI and readable documentation dialogs.
"""

from pathlib import Path
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.core.pipeline_controller import PipelineController


class DocumentViewerDialog(QDialog):
    """Simple dialog that renders a local Markdown file cleanly."""

    def __init__(self, title: str, file_path: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 620)
        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        content = file_path.read_text(encoding="utf-8")
        browser.setMarkdown(content)
        layout.addWidget(browser)


class HelpTabWidget(QWidget):
    """
    Tab 5 widget presenting workflow overview, hardware info, official links,
    and quick access to the User Manual and Code Walkthrough.
    """

    def __init__(self, controller: PipelineController, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        overview_group = QGroupBox("About This Research Prototype")
        overview_layout = QVBoxLayout(overview_group)
        overview_text = QLabel(
            "<b>FSRST &amp; MediaPipe Facial Enhancement Prototype (Still Images Only)</b><br><br>"
            "This desktop application tests two independent processing components of a "
            "dual-camera facial enhancement research framework using local still images:<br>"
            "1. <b>FSRST</b> (Face Super-Resolution Using the Spatial Transformer): "
            "Reference-based facial super-resolution (32x32 target &rarr; 128x128 output).<br>"
            "2. <b>MediaPipe Face Landmarker</b>: Facial landmark detection and "
            "landmark-derived geometric facial boundary mask generation.<br><br>"
            "<b>Workflow:</b><br>"
            "&bull; <b>Tab 1 (Image Input &amp; ROI):</b> Load Target Image &amp; Reference Image(s), "
            "manually draw facial ROIs, and confirm same-subject identity.<br>"
            "&bull; <b>Tab 2 (FSRST Processing):</b> Select checkpoint (.pth), reference mode, "
            "and CPU/CUDA device, then run FSRST.<br>"
            "&bull; <b>Tab 3 (MediaPipe &amp; Masks):</b> Load <code>face_landmarker.task</code>, "
            "detect landmarks, and tune binary/feathered facial masks.<br>"
            "&bull; <b>Tab 4 (Results &amp; Diagnostics):</b> Compare all outputs, inspect hardware "
            "diagnostics, and manually save selected results.<br>"
            "&bull; <b>Tab 5 (Help):</b> View documentation and official references."
        )
        overview_text.setWordWrap(True)
        overview_layout.addWidget(overview_text)
        layout.addWidget(overview_group)

        links_group = QGroupBox("Official Technology References")
        links_layout = QVBoxLayout(links_group)
        links_label = QLabel(
            "&bull; FSRST GitHub Repository: "
            "<a href='https://github.com/varun-jois/FSRST'>https://github.com/varun-jois/FSRST</a><br>"
            "&bull; FSRST ACCV 2024 Paper: "
            "<a href='https://openaccess.thecvf.com/content/ACCV2024/papers/Jois_Reference-Based_Face_Super-Resolution_Using_the_Spatial_Transformer_ACCV_2024_paper.pdf'>"
            "ACCV 2024 PDF</a><br>"
            "&bull; MediaPipe Face Landmarker: "
            "<a href='https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker'>"
            "Official Face Landmarker Guide</a><br>"
            "&bull; MediaPipe FaceLandmarksConnections: "
            "<a href='https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/FaceLandmarksConnections'>"
            "Official Python API Reference</a>"
        )
        links_label.setOpenExternalLinks(True)
        links_label.setWordWrap(True)
        links_layout.addWidget(links_label)
        layout.addWidget(links_group)

        docs_group = QGroupBox("Project Documentation")
        docs_layout = QHBoxLayout(docs_group)
        btn_manual = QPushButton("Open USER_MANUAL.md")
        btn_walkthrough = QPushButton("Open CODE_WALKTHROUGH.md")
        btn_manual.clicked.connect(
            lambda: self._open_doc("User Manual", Path("docs/USER_MANUAL.md"))
        )
        btn_walkthrough.clicked.connect(
            lambda: self._open_doc("Code Walkthrough", Path("docs/CODE_WALKTHROUGH.md"))
        )
        docs_layout.addWidget(btn_manual)
        docs_layout.addWidget(btn_walkthrough)
        layout.addWidget(docs_group)

        hw_group = QGroupBox("Detected Hardware Summary")
        hw_layout = QVBoxLayout(hw_group)
        self.hw_label = QLabel()
        self.hw_label.setWordWrap(True)
        hw_layout.addWidget(self.hw_label)
        layout.addWidget(hw_group)

        layout.addStretch()
        self.refresh_hardware_summary()

    def refresh_hardware_summary(self) -> None:
        """Update the hardware summary label from live diagnostics."""
        diag = self.controller.get_hardware_diagnostics()
        self.hw_label.setText(
            f"CPU: {diag.processor} | "
            f"PyTorch: {diag.pytorch_version} | "
            f"CUDA: {diag.cuda_status_message} | "
            f"MediaPipe: {diag.mediapipe_version} | "
            f"OpenCV: {diag.opencv_version}"
        )

    def _open_doc(self, title: str, path: Path) -> None:
        """Open a Markdown documentation file in a viewer dialog."""
        if not path.exists():
            QMessageBox.warning(
                self, "File Not Found", f"Documentation file not found:\n{path}"
            )
            return
        dlg = DocumentViewerDialog(title, path, self)
        dlg.exec()
