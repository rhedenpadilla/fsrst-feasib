"""
Module: image_io.py

Purpose:
    Handles loading, validating, inspecting, and manually saving still image
    files for the facial enhancement prototype.

Main responsibilities:
    - Load still images (JPG, JPEG, PNG, BMP) into RGB NumPy arrays.
    - Respect EXIF orientation metadata so upright photos stay upright.
    - Validate file existence, format, and minimum image dimensions.
    - Collect file metadata (dimensions, file size, format) for the GUI.
    - Save user-selected output images manually to disk.

Important classes and functions:
    - LoadedImage: Dataclass holding an RGB NumPy image and its file metadata.
    - load_image: Loads and validates a still image from disk.
    - save_image: Saves an RGB NumPy image to a user-chosen path.

Used by:
    - `src/core/pipeline_controller.py`
    - `src/ui/main_window.py`
    - `tests/test_image_io.py`

Inputs / Outputs:
    - Input: File paths (`str` or `Path`) to still image files.
    - Output: `LoadedImage` objects containing `uint8` RGB NumPy arrays `(H, W, 3)`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.utils.exceptions import ImageValidationError
from src.utils.logging_config import get_logger
from src.utils.validators import (
    SUPPORTED_IMAGE_EXTENSIONS,
    validate_image_array,
    validate_image_file,
)

logger = get_logger(__name__)


@dataclass
class LoadedImage:
    """
    Container for a loaded still image and its metadata.

    Attributes:
        file_path: Resolved path to the source image file.
        file_name: Base filename (e.g. 'target.png').
        image_rgb: NumPy array of shape `(height, width, 3)` in RGB uint8 format.
        width: Image width in pixels.
        height: Image height in pixels.
        file_size_bytes: Size of the source file on disk in bytes.
        image_format: Original image format string (e.g. 'PNG', 'JPEG').
    """

    file_path: Path
    file_name: str
    image_rgb: np.ndarray
    width: int
    height: int
    file_size_bytes: int
    image_format: str

    @property
    def dimensions_text(self) -> str:
        """Return a human-readable 'WIDTH x HEIGHT' string."""
        return f"{self.width} x {self.height} px"

    @property
    def file_size_text(self) -> str:
        """Return a human-readable file size string in KB or MB."""
        kb = self.file_size_bytes / 1024.0
        if kb < 1024.0:
            return f"{kb:.1f} KB"
        return f"{kb / 1024.0:.2f} MB"


def load_image(
    file_path: str | Path,
    min_width: int = 32,
    min_height: int = 32,
    label: str = "Image",
) -> LoadedImage:
    """
    Load a still image file from disk, validate it, and convert it to RGB.

    Args:
        file_path: Path to the image file (.jpg, .jpeg, .png, .bmp).
        min_width: Minimum required width in pixels.
        min_height: Minimum required height in pixels.
        label: Descriptive label (e.g. 'Target Image') for error messages.

    Returns:
        A `LoadedImage` containing the RGB uint8 array and file metadata.

    Raises:
        ImageValidationError: If the file is missing, unreadable, corrupted,
            in an unsupported format, or smaller than minimum dimensions.
    """
    # Step 1: Verify the file exists and has an allowed still-image extension.
    path = validate_image_file(file_path, SUPPORTED_IMAGE_EXTENSIONS)

    try:
        # Step 2: Open with Pillow (handles Unicode Windows paths reliably).
        with Image.open(path) as pil_img:
            original_format = pil_img.format or path.suffix.lstrip(".").upper()
            # Apply EXIF orientation if present so rotated smartphone photos display upright.
            pil_img = ImageOps.exif_transpose(pil_img)
            # Convert grayscale, palette, or RGBA images into standard 3-channel RGB.
            rgb_img = pil_img.convert("RGB")
            image_array = np.asarray(rgb_img, dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Failed to read {label} from '{path}': {exc}"
        ) from exc

    # Step 3: Validate the resulting NumPy array shape and minimum size.
    validate_image_array(
        image_array,
        min_width=min_width,
        min_height=min_height,
        label=label,
    )

    height, width = image_array.shape[:2]
    file_size = path.stat().st_size

    logger.info(
        "Loaded %s '%s' (%dx%d, %s).",
        label,
        path.name,
        width,
        height,
        original_format,
    )

    return LoadedImage(
        file_path=path,
        file_name=path.name,
        image_rgb=image_array,
        width=width,
        height=height,
        file_size_bytes=file_size,
        image_format=original_format,
    )


def save_image(image_rgb: np.ndarray, output_path: str | Path) -> Path:
    """
    Manually save an RGB NumPy image array to disk.

    This function is only called when the user explicitly clicks a Save button.
    The application never automatically saves or retains facial images.

    Args:
        image_rgb: NumPy array of shape `(H, W, 3)` (or `(H, W)` grayscale mask)
            with `uint8` pixel values in `[0, 255]`.
        output_path: Destination file path chosen by the user.

    Returns:
        The resolved `Path` where the image was saved.

    Raises:
        ImageValidationError: If the image array is invalid or saving fails.
    """
    if image_rgb is None or not isinstance(image_rgb, np.ndarray):
        raise ImageValidationError("Cannot save an empty or invalid image.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Ensure pixel values are uint8 in [0, 255] before passing to Pillow.
    if image_rgb.dtype != np.uint8:
        array_to_save = np.clip(image_rgb, 0, 255).astype(np.uint8)
    else:
        array_to_save = image_rgb

    try:
        pil_img = Image.fromarray(array_to_save)
        pil_img.save(dest)
    except (OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Failed to save image to '{dest}': {exc}"
        ) from exc

    logger.info("Saved output image to '%s'.", dest)
    return dest
