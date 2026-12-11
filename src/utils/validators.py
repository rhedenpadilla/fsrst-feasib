"""
Module: validators.py

Purpose:
    Provides reusable validation functions for image paths, image dimensions,
    ROIs, reference counts, and PyTorch tensor shapes.

Main responsibilities:
    - Validate that image files exist and use supported still-image extensions.
    - Validate image array shapes and minimum dimensions.
    - Validate ROI coordinates against image boundaries.
    - Validate reference image counts for 3-reference and 1-reference modes.
    - Validate preprocessed tensor shapes before passing them to FSRST.

Important functions:
    - validate_image_file: Checks file existence and extension.
    - validate_image_array: Checks NumPy image array dimensions.
    - validate_roi_bounds: Checks that `(x, y, w, h)` fits inside image bounds.
    - validate_reference_count: Checks 3-ref vs 1-ref mode requirements.
    - validate_tensor_shape: Checks 4D PyTorch tensor `(B, C, H, W)` shape.

Used by:
    - `src/core/image_io.py`
    - `src/core/roi_manager.py`
    - `src/core/fsrst/preprocessing.py`
    - `src/core/pipeline_controller.py`

Inputs / Outputs:
    - Receives file paths, NumPy arrays, tuples, or PyTorch tensors.
    - Returns normalized values or raises `ImageValidationError` /
      `ROIValidationError` / `ModelInferenceError`.
"""

from pathlib import Path
from typing import Iterable, Tuple
import numpy as np

from src.utils.exceptions import (
    ImageValidationError,
    ModelInferenceError,
    ROIValidationError,
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_image_file(
    file_path: str | Path,
    supported_extensions: Iterable[str] = SUPPORTED_IMAGE_EXTENSIONS,
) -> Path:
    """
    Verify that a path points to an existing still image with a valid extension.

    Args:
        file_path: Path to the image file selected by the user.
        supported_extensions: Allowed lowercase extensions (e.g. '.jpg', '.png').

    Returns:
        A resolved `Path` object pointing to the existing file.

    Raises:
        ImageValidationError: If the path is empty, missing, a directory,
            or has an unsupported file extension.
    """
    if not file_path:
        raise ImageValidationError("No image file path was provided.")

    path = Path(file_path)
    if not path.exists():
        raise ImageValidationError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise ImageValidationError(f"Path is not a file: {path}")

    allowed = {ext.lower() for ext in supported_extensions}
    if path.suffix.lower() not in allowed:
        raise ImageValidationError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {', '.join(sorted(allowed))}"
        )
    return path


def validate_image_array(
    image: np.ndarray,
    min_width: int = 32,
    min_height: int = 32,
    label: str = "Image",
) -> None:
    """
    Verify that an image array is non-empty, 3-channel RGB/BGR, and large enough.

    Args:
        image: NumPy array representing the image.
        min_width: Minimum allowed width in pixels.
        min_height: Minimum allowed height in pixels.
        label: Descriptive label for clear error messages.

    Raises:
        ImageValidationError: If the array is None, has invalid dimensions,
            or is smaller than the minimum size.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ImageValidationError(f"{label} is empty or not a valid NumPy array.")

    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ImageValidationError(
            f"{label} must be a color image with 3 or 4 channels, "
            f"got shape {image.shape}."
        )

    height, width = image.shape[:2]
    if width < min_width or height < min_height:
        raise ImageValidationError(
            f"{label} dimensions ({width}x{height}) are smaller than the "
            f"minimum required size ({min_width}x{min_height})."
        )


def validate_roi_bounds(
    roi: Tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    min_width: int = 16,
    min_height: int = 16,
) -> Tuple[int, int, int, int]:
    """
    Validate and normalize a rectangular Region of Interest (x, y, w, h).

    Args:
        roi: Tuple `(x, y, width, height)` in original image pixel coordinates.
        image_width: Width of the source image in pixels.
        image_height: Height of the source image in pixels.
        min_width: Minimum allowed ROI width in pixels.
        min_height: Minimum allowed ROI height in pixels.

    Returns:
        Validated `(x, y, width, height)` integer tuple.

    Raises:
        ROIValidationError: If coordinates are negative, zero-sized, too small,
            or extend outside the image boundaries.
    """
    if roi is None or len(roi) != 4:
        raise ROIValidationError("ROI must be a 4-tuple of (x, y, width, height).")

    x, y, width, height = (int(v) for v in roi)

    if width < min_width or height < min_height:
        raise ROIValidationError(
            f"Selected ROI ({width}x{height}) is too small. "
            f"Minimum required size is {min_width}x{min_height} pixels."
        )

    if x < 0 or y < 0 or (x + width) > image_width or (y + height) > image_height:
        raise ROIValidationError(
            f"Selected ROI ({x}, {y}, {width}, {height}) exceeds image bounds "
            f"({image_width}x{image_height})."
        )

    return (x, y, width, height)


def validate_reference_count(reference_count: int, mode: str) -> None:
    """
    Verify that the number of provided reference images matches the active mode.

    Args:
        reference_count: Number of reference images/ROIs supplied.
        mode: Either `'three_ref'` (official 3-reference mode) or
            `'single_ref_experimental'` (1-reference experimental mode).

    Raises:
        ImageValidationError: If the count does not match the selected mode.
    """
    if mode == "three_ref":
        if reference_count != 3:
            raise ImageValidationError(
                f"Official Three-Reference mode requires exactly 3 distinct "
                f"reference images, but {reference_count} were provided."
            )
    elif mode == "single_ref_experimental":
        if reference_count != 1:
            raise ImageValidationError(
                f"Experimental Single-Reference mode requires exactly 1 "
                f"reference image, but {reference_count} were provided."
            )
    else:
        raise ImageValidationError(f"Unknown reference mode: '{mode}'.")


def validate_tensor_shape(
    tensor,
    expected_shape: Tuple[int, int, int, int],
    name: str = "Tensor",
) -> None:
    """
    Validate that a PyTorch tensor has the exact expected 4D shape (B, C, H, W).

    Args:
        tensor: PyTorch tensor to check.
        expected_shape: Tuple `(batch, channels, height, width)`.
        name: Human-readable tensor name for error messages.

    Raises:
        ModelInferenceError: If the tensor shape does not match.
    """
    actual_shape = tuple(tensor.shape)
    if actual_shape != expected_shape:
        raise ModelInferenceError(
            f"{name} has invalid shape {actual_shape}; expected {expected_shape}."
        )
