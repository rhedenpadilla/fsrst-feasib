"""
Module: roi_manager.py

Purpose:
    Manages manual Region of Interest (ROI) selection, coordinate translation
    between GUI display coordinates and original image pixel coordinates,
    facial crop extraction, and ROI-to-original coordinate mapping.

    All ROIs are SQUARE by default: the width and height of every ROI produced
    or accepted by this module are equal.

Main responsibilities:
    - Convert rectangular selections from scaled GUI widget coordinates into
      exact original image pixel coordinates `(x, y, width, height)`, forcing
      equal sides so the result is always a square.
    - Validate ROI bounds, minimum size, and (optionally) squareness.
    - Extract cropped facial regions from full images.
    - Transform landmark or polygon coordinates from a cropped ROI back into
      the original Target Image coordinate space.

Important functions:
    - display_rect_to_image_roi: Converts scaled/letterboxed display coordinates
      into original image coordinates and enforces a square ROI.
    - extract_roi: Validates and crops `(x, y, w, h)` from an image array,
      rejecting non-square ROIs unless explicitly allowed.
    - roi_points_to_original_image: Maps `(x, y)` points inside a crop back
      to the full original image.

Used by:
    - `src/ui/roi_selector.py`
    - `src/core/pipeline_controller.py`
    - `src/core/mediapipe/face_landmarker_service.py`
    - `tests/test_roi_selection.py`

Inputs / Outputs:
    - Input: Display rectangles, widget/image dimensions, NumPy image arrays,
      and `(x, y)` coordinates.
    - Output: Validated square `(x, y, w, h)` ROI tuples, cropped NumPy arrays,
      and mapped full-image coordinates.
"""

from typing import Tuple
import numpy as np

from src.utils.exceptions import ROIValidationError
from src.utils.validators import validate_roi_bounds


def display_rect_to_image_roi(
    display_rect: Tuple[float, float, float, float],
    display_area_size: Tuple[int, int],
    image_size: Tuple[int, int],
    min_roi_width: int = 16,
    min_roi_height: int = 16,
    force_square: bool = True,
) -> Tuple[int, int, int, int]:
    """
    Translate a rectangle drawn on a scaled GUI canvas into original image pixels.

    When an image is displayed inside a GUI widget, it is scaled proportionally
    to fit while preserving its aspect ratio, leaving centered margins (letterboxing)
    around the image. This function removes those margins and divides by the
    display scale factor so the resulting ROI matches the original image.

    The widget draws a square on screen, but converting each axis separately
    with `round()` and clamping to the image boundary can leave the width and
    height differing by a pixel or more. When `force_square` is True the final
    ROI is reduced to a true square (side = the smaller of the two), anchored
    at the top-left corner, so it never grows beyond what the user drew and
    always stays inside the image.

    Args:
        display_rect: `(rx, ry, rw, rh)` drawn by the user in widget coordinates.
        display_area_size: `(canvas_width, canvas_height)` of the widget.
        image_size: `(image_width, image_height)` of the original image.
        min_roi_width: Minimum allowed ROI width in original image pixels.
        min_roi_height: Minimum allowed ROI height in original image pixels.
        force_square: If True, force equal width and height on the final ROI.

    Returns:
        Validated `(x, y, width, height)` in original image pixel coordinates.
        When `force_square` is True, `width == height`.

    Raises:
        ROIValidationError: If the display size is invalid or the resulting ROI
            is smaller than the minimum allowed size.
    """
    canvas_w, canvas_h = display_area_size
    img_w, img_h = image_size

    if canvas_w <= 0 or canvas_h <= 0 or img_w <= 0 or img_h <= 0:
        raise ROIValidationError("Canvas and image dimensions must be positive.")

    # Compute the uniform scale factor used to fit the image inside the widget.
    scale = min(canvas_w / img_w, canvas_h / img_h)
    scaled_w = img_w * scale
    scaled_h = img_h * scale

    # Compute the centered offset (letterbox padding) inside the widget.
    offset_x = (canvas_w - scaled_w) / 2.0
    offset_y = (canvas_h - scaled_h) / 2.0

    rx, ry, rw, rh = display_rect
    # Normalize negative width/height if the user dragged right-to-left or bottom-to-top.
    if rw < 0:
        rx = rx + rw
        rw = -rw
    if rh < 0:
        ry = ry + rh
        rh = -rh

    # Convert top-left and bottom-right corners from widget space to image space.
    x1 = int(round((rx - offset_x) / scale))
    y1 = int(round((ry - offset_y) / scale))
    x2 = int(round((rx + rw - offset_x) / scale))
    y2 = int(round((ry + rh - offset_y) / scale))

    # Clamp coordinates to stay strictly inside the original image boundaries.
    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(x1, min(x2, img_w))
    y2 = max(y1, min(y2, img_h))

    roi_w = x2 - x1
    roi_h = y2 - y1

    # Enforce equal sides after rounding and clamping. Using the smaller side
    # guarantees the square still fits inside the image and inside the user's
    # drawn selection. The top-left corner stays fixed.
    if force_square:
        side = min(roi_w, roi_h)
        roi_w = side
        roi_h = side

    return validate_roi_bounds(
        (x1, y1, roi_w, roi_h),
        image_width=img_w,
        image_height=img_h,
        min_width=min_roi_width,
        min_height=min_roi_height,
    )


def extract_roi(
    image_rgb: np.ndarray,
    roi: Tuple[int, int, int, int],
    min_width: int = 16,
    min_height: int = 16,
    require_square: bool = True,
) -> np.ndarray:
    """
    Crop a validated rectangular ROI from an RGB image array.

    Args:
        image_rgb: Source image array of shape `(H, W, 3)`.
        roi: `(x, y, width, height)` in original image pixel coordinates.
        min_width: Minimum allowed crop width.
        min_height: Minimum allowed crop height.
        require_square: If True, reject any ROI whose width and height differ.
            This protects against non-square ROIs that did not come from the
            selector widget (for example, restored from saved state).

    Returns:
        A contiguous copy of the cropped region with shape `(height, width, 3)`.

    Raises:
        ROIValidationError: If the image is empty, the ROI is out of bounds,
            or `require_square` is True and the ROI is not square.
    """
    if image_rgb is None or image_rgb.ndim != 3:
        raise ROIValidationError("Cannot extract ROI from an invalid image.")

    if require_square and roi[2] != roi[3]:
        raise ROIValidationError(f"ROI must be square, got {roi[2]}x{roi[3]}.")

    img_h, img_w = image_rgb.shape[:2]
    x, y, w, h = validate_roi_bounds(
        roi,
        image_width=img_w,
        image_height=img_h,
        min_width=min_width,
        min_height=min_height,
    )

    # Return a .copy() so downstream edits never mutate the original image buffer.
    return image_rgb[y : y + h, x : x + w].copy()


def roi_points_to_original_image(
    points_xy: np.ndarray,
    roi: Tuple[int, int, int, int],
    original_image_size: Tuple[int, int],
) -> np.ndarray:
    """
    Transform `(x, y)` coordinates from a cropped ROI back to the original image.

    When MediaPipe Face Landmarker runs on a cropped Target ROI, the detected
    landmark pixel coordinates are relative to that crop. Adding the ROI's
    top-left offset `(roi_x, roi_y)` maps them back onto the full Target Image.

    Args:
        points_xy: NumPy array of shape `(N, 2)` with `(x, y)` pixel coordinates
            in the ROI coordinate system.
        roi: `(roi_x, roi_y, roi_w, roi_h)` used to create the crop.
        original_image_size: `(image_width, image_height)` of the full Target Image.

    Returns:
        NumPy array of shape `(N, 2)` in original Target Image pixel coordinates,
        clipped to `[0, image_width - 1]` and `[0, image_height - 1]`.
    """
    roi_x, roi_y, _, _ = roi
    img_w, img_h = original_image_size

    shifted = np.asarray(points_xy, dtype=np.float32).copy()
    shifted[:, 0] += float(roi_x)
    shifted[:, 1] += float(roi_y)

    # Clip to valid image pixel boundaries.
    shifted[:, 0] = np.clip(shifted[:, 0], 0, img_w - 1)
    shifted[:, 1] = np.clip(shifted[:, 1], 0, img_h - 1)
    return shifted
