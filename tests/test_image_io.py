"""
Module: test_image_io.py

Purpose:
    Unit tests for `src/core/image_io.py` and `src/utils/validators.py` covering
    still-image loading, format validation, dimension checks, and manual saving.

Main responsibilities:
    - Verify loading of PNG, JPG, and BMP images into RGB uint8 arrays.
    - Verify rejection of missing files, unsupported extensions, and tiny images.
    - Verify manual saving writes valid images to disk.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: Temporary synthetic still images created in `tmp_path`.
    - Output: Pass/fail assertions.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.core.image_io import load_image, save_image
from src.utils.exceptions import ImageValidationError


@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp"])
def test_load_supported_image_formats(tmp_path: Path, ext: str) -> None:
    """Loading JPG, PNG, and BMP files returns RGB uint8 arrays with metadata."""
    img_path = tmp_path / f"sample{ext}"
    arr = np.full((64, 80, 3), 128, dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    loaded = load_image(img_path, label="Target Image")
    assert loaded.image_rgb.shape == (64, 80, 3)
    assert loaded.image_rgb.dtype == np.uint8
    assert loaded.width == 80
    assert loaded.height == 64
    assert loaded.file_name == f"sample{ext}"


def test_reject_missing_image_file(tmp_path: Path) -> None:
    """Missing image paths must raise ImageValidationError."""
    with pytest.raises(ImageValidationError, match="does not exist"):
        load_image(tmp_path / "nonexistent.png")


def test_reject_unsupported_extension(tmp_path: Path) -> None:
    """Unsupported file extensions (e.g. .txt) must raise ImageValidationError."""
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        load_image(bad_file)


def test_reject_too_small_image(tmp_path: Path) -> None:
    """Images smaller than the minimum dimensions must raise ImageValidationError."""
    tiny_path = tmp_path / "tiny.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(tiny_path)
    with pytest.raises(ImageValidationError, match="smaller than the minimum"):
        load_image(tiny_path, min_width=32, min_height=32)


def test_manual_save_image(tmp_path: Path) -> None:
    """Manual save_image writes an RGB image that can be reloaded cleanly."""
    out_path = tmp_path / "outputs" / "saved.png"
    arr = np.zeros((40, 50, 3), dtype=np.uint8)
    arr[:, :, 1] = 200
    saved = save_image(arr, out_path)
    assert saved.exists()
    reloaded = load_image(saved)
    assert reloaded.width == 50
    assert reloaded.height == 40
