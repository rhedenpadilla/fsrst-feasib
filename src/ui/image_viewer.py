"""
Module: image_viewer.py

Purpose:
    Provides a reusable PySide6 widget for displaying NumPy RGB or grayscale
    images with automatic aspect-ratio-preserving scaling.

Main responsibilities:
    - Convert `uint8` NumPy arrays `(H, W, 3)` or `(H, W)` into `QPixmap`.
    - Scale the image smoothly to fit the available widget area without
      distorting facial proportions.
    - Display a clean placeholder message when no image is loaded.

Important classes and functions:
    - numpy_to_qimage: Converts an RGB or grayscale NumPy array to `QImage`.
    - ImageViewerWidget: `QLabel` subclass for displaying scaled images.

Used by:
    - `src/ui/main_window.py`
    - `src/ui/result_viewer.py`

Inputs / Outputs:
    - Input: NumPy `uint8` image array `(H, W, 3)` or `(H, W)`.
    - Output: Rendered image inside the Qt layout.
"""

from typing import Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import QLabel, QSizePolicy


def numpy_to_qimage(image: np.ndarray) -> QImage:
    """
    Convert a NumPy `uint8` RGB `(H, W, 3)` or grayscale `(H, W)` array to `QImage`.

    Creates a deep `.copy()` of the `QImage` so Qt does not hold a dangling
    pointer to temporary NumPy memory.
    """
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        height, width = arr.shape
        qimg = QImage(arr.data, width, height, width, QImage.Format.Format_Grayscale8)
        return qimg.copy()
    if arr.ndim == 3 and arr.shape[2] == 3:
        height, width, channels = arr.shape
        bytes_per_line = width * channels
        qimg = QImage(
            arr.data, width, height, bytes_per_line, QImage.Format.Format_RGB888
        )
        return qimg.copy()
    raise ValueError(f"Unsupported image array shape for display: {arr.shape}")


class ImageViewerWidget(QLabel):
    """
    Displays a still image scaled proportionally to fit its container.
    """

    def __init__(
        self,
        placeholder: str = "No image loaded",
        min_height: int = 160,
        parent=None,
    ) -> None:
        """
        Initialize the image viewer with centered alignment and a dark border.
        """
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap: Optional[QPixmap] = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setWordWrap(True)
        self.setStyleSheet(
            "QLabel { background-color: #1e2228; color: #9aa5b1; "
            "border: 1px solid #38414e; border-radius: 4px; padding: 4px; }"
        )
        self.setText(self._placeholder)

    def set_image(self, image: Optional[np.ndarray]) -> None:
        """Display a NumPy RGB/grayscale image, or reset to placeholder if None."""
        if image is None:
            self.clear_image()
            return
        qimg = numpy_to_qimage(image)
        self._pixmap = QPixmap.fromImage(qimg)
        self._update_scaled_pixmap()

    def clear_image(self) -> None:
        """Clear the displayed image and restore the placeholder text."""
        self._pixmap = None
        self.clear()
        self.setText(self._placeholder)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Re-scale the displayed pixmap whenever the widget is resized."""
        super().resizeEvent(event)
        if self._pixmap is not None:
            self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        """Scale the stored pixmap to fit inside the widget while keeping aspect ratio."""
        if self._pixmap is None:
            return
        target_size = self.contentsRect().size()
        if target_size.width() <= 0 or target_size.height() <= 0:
            return
        scaled = self._pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)
