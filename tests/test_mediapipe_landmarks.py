"""
Module: test_mediapipe_landmarks.py

Purpose:
    Integration and unit tests for `src/core/mediapipe/face_landmarker_service.py`.

Main responsibilities:
    - Verify missing model asset raises `MediaPipeError` with instructions.
    - Verify `order_face_oval_indices` produces an ordered closed loop.
    - Verify real MediaPipe Face Landmarker detection on a still facial sample
      (when `assets/models/face_landmarker.task` is present), both on full image
      and on a cropped ROI with coordinate transformation back to full image.
    - Verify graceful handling when no face is detected in a blank image.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: `assets/models/face_landmarker.task` and a sample face image.
    - Output: Pass/skip/fail test results.
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from src.core.image_io import load_image
from src.core.mediapipe.face_landmarker_service import (
    FaceLandmarkerService,
    order_face_oval_indices,
)
from src.utils.exceptions import MediaPipeError

MODEL_ASSET = Path("assets/models/face_landmarker.task")


def test_missing_mediapipe_asset_raises_error(tmp_path: Path) -> None:
    """Missing .task file must raise MediaPipeError."""
    service = FaceLandmarkerService()
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    with pytest.raises(MediaPipeError, match="not found"):
        service.detect_landmarks(blank, model_asset_path=tmp_path / "missing.task")


def test_order_face_oval_indices() -> None:
    """Unordered loop edges must be ordered into a continuous polygon sequence."""
    conns = [
        SimpleNamespace(start=10, end=20),
        SimpleNamespace(start=30, end=40),
        SimpleNamespace(start=20, end=30),
        SimpleNamespace(start=40, end=10),
    ]
    ordered = order_face_oval_indices(conns)
    assert ordered == [10, 20, 30, 40]


def test_mediapipe_real_face_and_no_face_handling() -> None:
    """Run real MediaPipe Face Landmarker on a sample face and a blank image."""
    if not MODEL_ASSET.exists():
        pytest.skip("Official face_landmarker.task not found in assets/models/.")

    sample_dir = Path("external/FSRST/sample_data/sr/valid/hr")
    sample_images = sorted(sample_dir.glob("*"))
    if not sample_images:
        pytest.skip("No sample face image found in external/FSRST/sample_data/sr/valid/hr.")

    loaded = load_image(sample_images[0], label="Sample Face")
    service = FaceLandmarkerService(min_face_detection_confidence=0.3)

    # 1. Full-image detection
    res_full = service.detect_landmarks(loaded.image_rgb, model_asset_path=MODEL_ASSET)
    assert res_full.face_detected is True
    assert len(res_full.landmarks_px) >= 468
    assert len(res_full.face_oval_polygon_px) >= 30

    # 2. ROI-based detection + coordinate mapping back to full image
    roi = (0, 0, loaded.width, loaded.height)
    res_roi = service.detect_landmarks(loaded.image_rgb, model_asset_path=MODEL_ASSET, roi=roi)
    assert res_roi.face_detected is True
    assert res_roi.used_roi == roi

    # 3. Blank image with no face
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    res_blank = service.detect_landmarks(blank, model_asset_path=MODEL_ASSET)
    assert res_blank.face_detected is False
    assert len(res_blank.landmarks_px) == 0
