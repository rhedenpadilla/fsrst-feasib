"""
Module: roi_selector.py

Purpose:
    Provides an interactive PySide6 widget where the user can click and drag
    a SQUARE Region of Interest (ROI) on a displayed still image.

Main responsibilities:
    - Render the image centered and proportionally scaled inside the widget.
    - Track mouse press, drag, and release events to draw a selection box.
    - Force the selection box to always have equal sides (a square), expanding
      from the press point in whichever direction the user drags and stopping
      at the edges of the displayed image.
    - Convert displayed widget coordinates into exact original image pixel
      coordinates `(x, y, width, height)` using `display_rect_to_image_roi`.
    - Draw the active confirmed ROI back onto the widget accurately even when
      the window is resized.

Important classes:
    - ROISelectorWidget: Interactive `QWidget` emitting `roi_selected(tuple)`
      and `roi_error(str)` signals.

Used by:
    - `src/ui/main_window.py` (Tab 1 Target & Reference ROI selection)

Inputs / Outputs:
    - Input: RGB `uint8` NumPy image array and mouse drag gestures.
    - Output: Validated square `(x, y, w, h)` ROI tuple (`w == h`) in original
      image coordinates.
"""

from typing import Optional, Tuple
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.core.roi_manager import display_rect_to_image_roi
from src.ui.image_viewer import numpy_to_qimage
from src.utils.exceptions import ROIValidationError


class ROISelectorWidget(QWidget):
    """
    Interactive canvas for manual SQUARE facial ROI selection.

    The selection box always has equal sides. Dragging in any direction grows
    the square from the press point, following whichever axis the cursor has
    moved furthest along, and the square is stopped at the image boundary.
    """

    roi_selected = Signal(tuple)
    roi_error = Signal(str)

    def __init__(self, placeholder: str = "Load an image to select ROI", parent=None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap: Optional[QPixmap] = None
        self._image_size: Optional[Tuple[int, int]] = None
        self._active_roi: Optional[Tuple[int, int, int, int]] = None

        self._dragging = False
        self._drag_start = QPoint()
        self._drag_end = QPoint()

        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    @staticmethod
    def _is_square_roi(roi: Optional[Tuple[int, int, int, int]]) -> bool:
        """Return True when the ROI tuple `(x, y, w, h)` has equal width and height."""
        return roi is not None and roi[2] == roi[3]

    def set_image(
        self,
        image_rgb: Optional[np.ndarray],
        existing_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Load an image into the selector and optionally restore an existing ROI."""
        if image_rgb is None:
            self._pixmap = None
            self._image_size = None
            self._active_roi = None
        else:
            qimg = numpy_to_qimage(image_rgb)
            self._pixmap = QPixmap.fromImage(qimg)
            h, w = image_rgb.shape[:2]
            self._image_size = (w, h)
            # A restored ROI (e.g. from saved state) must also obey the square rule;
            # anything that is not square is discarded rather than drawn.
            if existing_roi is not None and not self._is_square_roi(existing_roi):
                existing_roi = None
            self._active_roi = existing_roi
        self._dragging = False
        self.update()

    def set_roi(self, roi: Optional[Tuple[int, int, int, int]]) -> None:
        """Programmatically set or clear the displayed ROI rectangle (square only)."""
        if roi is not None and not self._is_square_roi(roi):
            self._active_roi = None
            self.roi_error.emit(f"ROI must be square, got {roi[2]}x{roi[3]}.")
        else:
            self._active_roi = roi
        self.update()

    def _compute_image_draw_rect(self) -> Tuple[QRect, float]:
        """Compute the centered target `QRect` and scale factor for the image."""
        if self._image_size is None:
            return QRect(), 1.0
        img_w, img_h = self._image_size
        canvas_w, canvas_h = self.width(), self.height()
        if canvas_w <= 0 or canvas_h <= 0:
            return QRect(), 1.0

        scale = min(canvas_w / img_w, canvas_h / img_h)
        scaled_w = int(round(img_w * scale))
        scaled_h = int(round(img_h * scale))
        offset_x = int(round((canvas_w - scaled_w) / 2.0))
        offset_y = int(round((canvas_h - scaled_h) / 2.0))
        return QRect(offset_x, offset_y, scaled_w, scaled_h), scale

    def _clamp_to_image_area(self, pt: QPoint) -> QPoint:
        """
        Clamp a widget point to the drawn image rectangle.

        This removes the letterbox margins from consideration so a press
        outside the image does not produce a selection that starts in the
        empty canvas area.
        """
        draw_rect, _ = self._compute_image_draw_rect()
        if draw_rect.isNull():
            return pt
        x = max(draw_rect.left(), min(pt.x(), draw_rect.right()))
        y = max(draw_rect.top(), min(pt.y(), draw_rect.bottom()))
        return QPoint(x, y)

    def _constrain_square(self, start: QPoint, pos: QPoint) -> QPoint:
        """
        Return a drag end point so that `(start, end)` forms a square.

        The side length follows whichever axis the cursor has moved furthest
        along (so the box feels natural to drag), and is limited by the room
        left between the press point and the image edge in the drag direction.
        The sign of each axis follows the cursor, so dragging up/left works too.
        """
        draw_rect, _ = self._compute_image_draw_rect()
        dx, dy = pos.x() - start.x(), pos.y() - start.y()
        sx = 1 if dx >= 0 else -1
        sy = 1 if dy >= 0 else -1

        # Maximum distance available toward the image edge in each drag direction.
        room_x = (draw_rect.right() + 1 - start.x()) if sx > 0 else (start.x() - draw_rect.left())
        room_y = (draw_rect.bottom() + 1 - start.y()) if sy > 0 else (start.y() - draw_rect.top())

        side = max(0, min(max(abs(dx), abs(dy)), room_x, room_y))
        return QPoint(start.x() + sx * side, start.y() + sy * side)

    @staticmethod
    def _selection_rect(start: QPoint, end: QPoint) -> QRect:
        """
        Build the exact selection `QRect` between two points.

        `QRect(QPoint, QPoint)` treats the second point as inclusive, which
        would add one extra pixel to each side. Building the rectangle from
        the absolute coordinate differences keeps width and height exactly
        equal to the constrained square side.
        """
        x = min(start.x(), end.x())
        y = min(start.y(), end.y())
        return QRect(x, y, abs(end.x() - start.x()), abs(end.y() - start.y()))

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw background, scaled image, and either the dragging box or active ROI."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e2228"))

        # Border around canvas
        painter.setPen(QPen(QColor("#38414e"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._pixmap is None or self._image_size is None:
            painter.setPen(QColor("#9aa5b1"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        draw_rect, scale = self._compute_image_draw_rect()
        painter.drawPixmap(draw_rect, self._pixmap)

        # Draw live drag rectangle or confirmed ROI rectangle.
        if self._dragging:
            sel_rect = self._selection_rect(self._drag_start, self._drag_end)
            pen = QPen(QColor("#00e5ff"), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.fillRect(sel_rect, QColor(0, 229, 255, 35))
            painter.drawRect(sel_rect)
        elif self._active_roi is not None:
            rx, ry, rw, rh = self._active_roi
            wx = int(round(draw_rect.x() + rx * scale))
            wy = int(round(draw_rect.y() + ry * scale))
            ww = int(round(rw * scale))
            wh = int(round(rh * scale))
            pen = QPen(QColor("#00e676"), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.fillRect(QRect(wx, wy, ww, wh), QColor(0, 230, 118, 35))
            painter.drawRect(wx, wy, ww, wh)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Start square ROI dragging on left mouse button press."""
        if self._pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = True
        # Anchor the square inside the image area, never in the letterbox margin.
        self._drag_start = self._clamp_to_image_area(event.position().toPoint())
        self._drag_end = self._drag_start
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update the live selection square while dragging."""
        if not self._dragging:
            return
        self._drag_end = self._constrain_square(self._drag_start, event.position().toPoint())
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finalize ROI selection and convert widget coords to original image coords."""
        if not self._dragging or event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = False
        self._drag_end = self._constrain_square(self._drag_start, event.position().toPoint())

        if self._image_size is None:
            self.update()
            return

        sel_rect = self._selection_rect(self._drag_start, self._drag_end)
        try:
            roi = display_rect_to_image_roi(
                display_rect=(
                    float(sel_rect.x()),
                    float(sel_rect.y()),
                    float(sel_rect.width()),
                    float(sel_rect.height()),
                ),
                display_area_size=(self.width(), self.height()),
                image_size=self._image_size,
                force_square=True,
            )
            self._active_roi = roi
            self.roi_selected.emit(roi)
        except ROIValidationError as exc:
            self.roi_error.emit(str(exc))

        self.update()
