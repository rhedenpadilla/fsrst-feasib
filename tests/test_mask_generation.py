"""
Module: test_mask_generation.py

Purpose:
    Unit tests for `src/core/mediapipe/mask_generator.py` and an offscreen
    PySide6 GUI smoke test verifying responsiveness and widget initialization.

Main responsibilities:
    - Verify binary mask contains only 0 and 255 values.
    - Verify expansion increases mask area and erosion decreases mask area.
    - Verify feathered mask is kept separate from the binary mask.
    - Verify `MainWindow` initializes cleanly with `PipelineController`.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: Synthetic `FaceLandmarkResult` polygons and `PipelineController`.
    - Output: Pass/fail assertions.
"""

import os
from pathlib import Path
import numpy as np
import pytest

from src.core.mediapipe.face_landmarker_service import FaceLandmarkResult
from src.core.mediapipe.mask_generator import generate_facial_masks
from src.core.pipeline_controller import PipelineController


def _make_dummy_landmark_result() -> FaceLandmarkResult:
    polygon = np.array(
        [[60, 40], [140, 40], [160, 100], [140, 160], [60, 160], [40, 100]],
        dtype=np.int32,
    )
    return FaceLandmarkResult(
        face_detected=True,
        landmarks_px=polygon.astype(np.float32),
        face_oval_polygon_px=polygon,
        image_size=(200, 200),
        used_roi=None,
        model_asset_path=Path("assets/models/face_landmarker.task"),
    )


def test_binary_and_feathered_mask_generation() -> None:
    """Binary mask must be strictly {0, 255} and independent from feathered mask."""
    img = np.full((200, 200, 3), 120, dtype=np.uint8)
    lm_res = _make_dummy_landmark_result()

    out_base = generate_facial_masks(
        img, lm_res, expansion_px=0, feather_radius=15, overlay_opacity=0.5
    )
    assert out_base.binary_mask.shape == (200, 200)
    assert set(np.unique(out_base.binary_mask).tolist()) == {0, 255}
    assert out_base.feathered_mask.shape == (200, 200)
    assert not np.array_equal(out_base.binary_mask, out_base.feathered_mask)
    assert out_base.mask_overlay_rgb.shape == (200, 200, 3)
    assert out_base.landmark_visualization_rgb.shape == (200, 200, 3)

    # Expansion increases white pixel count; erosion decreases it.
    out_dilated = generate_facial_masks(img, lm_res, expansion_px=8, feather_radius=0)
    out_eroded = generate_facial_masks(img, lm_res, expansion_px=-8, feather_radius=0)
    assert np.sum(out_dilated.binary_mask == 255) > np.sum(out_base.binary_mask == 255)
    assert np.sum(out_eroded.binary_mask == 255) < np.sum(out_base.binary_mask == 255)


def test_gui_main_window_smoke() -> None:
    """Verify MainWindow instantiates cleanly offscreen with 5 tabs and CPU default."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    controller = PipelineController(settings_path="config/settings.yaml")
    window = MainWindow(controller=controller)

    assert window.tabs.count() == 5
    assert controller.device_manager.selected_device_name == "cpu"
    assert window.btn_run_fsrst.isEnabled() is False  # Blocked until inputs + checkpoint
    window.close()
