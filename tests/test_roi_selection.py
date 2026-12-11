"""
Module: test_roi_selection.py

Purpose:
    Unit tests for `src/core/roi_manager.py` covering GUI-to-image coordinate
    conversion, ROI bounds validation, crop extraction, and ROI-to-original
    point transformation.

Main responsibilities:
    - Verify scaled and letterboxed display rectangles map accurately to
      original image pixel coordinates.
    - Verify cropped ROI extraction returns the exact sub-array.
    - Verify landmark points detected inside an ROI map back to the full image.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: Synthetic image dimensions, display canvas sizes, and ROI boxes.
    - Output: Pass/fail assertions.
"""

import numpy as np
import pytest

from src.core.roi_manager import (
    display_rect_to_image_roi,
    extract_roi,
    roi_points_to_original_image,
)
from src.utils.exceptions import ROIValidationError


def test_display_rect_to_image_roi_with_letterboxing() -> None:
    """
    A 400x200 image inside a 400x400 canvas is scaled by 1.0 and centered
    vertically with a 100px top margin. Verify offset removal.
    """
    roi = display_rect_to_image_roi(
        display_rect=(50.0, 120.0, 100.0, 80.0),
        display_area_size=(400, 400),
        image_size=(400, 200),
    )
    assert roi == (50, 20, 100, 80)


def test_display_rect_to_image_roi_scaled_down() -> None:
    """
    An 800x800 image inside a 400x400 canvas has scale=0.5.
    A 50x50 box at (100, 100) in widget space maps to (200, 200, 100, 100).
    """
    roi = display_rect_to_image_roi(
        display_rect=(100.0, 100.0, 50.0, 50.0),
        display_area_size=(400, 400),
        image_size=(800, 800),
    )
    assert roi == (200, 200, 100, 100)


def test_display_rect_rejects_tiny_roi() -> None:
    """Dragging a tiny 2x2 selection must raise ROIValidationError."""
    with pytest.raises(ROIValidationError, match="too small"):
        display_rect_to_image_roi(
            display_rect=(10.0, 10.0, 2.0, 2.0),
            display_area_size=(400, 400),
            image_size=(400, 400),
            min_roi_width=16,
            min_roi_height=16,
        )


def test_extract_roi_and_map_points_back() -> None:
    """Cropped ROI points map back to exact original Target Image coordinates."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[40:100, 50:130] = [10, 20, 30]
    roi = (50, 40, 80, 60)

    crop = extract_roi(image, roi)
    assert crop.shape == (60, 80, 3)
    assert np.all(crop == [10, 20, 30])

    roi_pts = np.array([[10.0, 15.0], [79.0, 59.0]], dtype=np.float32)
    orig_pts = roi_points_to_original_image(roi_pts, roi=roi, original_image_size=(300, 200))
    assert np.allclose(orig_pts, [[60.0, 55.0], [129.0, 99.0]])
