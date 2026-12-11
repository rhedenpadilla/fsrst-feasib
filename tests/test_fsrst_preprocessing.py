"""
Module: test_fsrst_preprocessing.py

Purpose:
    Unit tests for `src/core/fsrst/preprocessing.py` verifying that target and
    reference ROIs are converted into the exact tensor shapes, channels, and
    value ranges expected by the official FSRST implementation.

Main responsibilities:
    - Verify Target ROI produces `(1, 3, 32, 32)` RGB float32 tensor in `[0, 1]`.
    - Verify Reference ROI produces `(1, 1, 128, 128)` Y-channel tensor in `[0, 1]`.
    - Verify `three_ref` requires 3 references and `single_ref_experimental`
      requires 1 reference.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: Synthetic RGB uint8 ROI NumPy arrays.
    - Output: Pass/fail assertions.
"""

import numpy as np
import pytest

from src.core.fsrst.preprocessing import (
    preprocess_fsrst_inputs,
    preprocess_reference_roi,
    preprocess_target_roi,
)
from src.utils.exceptions import ImageValidationError


def test_preprocess_target_roi_shape_and_range() -> None:
    """Target ROI must become a (1, 3, 32, 32) float32 tensor in [0, 1]."""
    roi = np.random.randint(0, 256, size=(96, 80, 3), dtype=np.uint8)
    tensor = preprocess_target_roi(roi, lr_size=32)
    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert tensor.min().item() >= 0.0
    assert tensor.max().item() <= 1.0


def test_preprocess_reference_roi_y_channel() -> None:
    """Reference ROI must become a 1-channel Y-luminance (1, 1, 128, 128) tensor."""
    roi = np.random.randint(0, 256, size=(150, 140, 3), dtype=np.uint8)
    tensor = preprocess_reference_roi(roi, hr_size=128)
    assert tuple(tensor.shape) == (1, 1, 128, 128)
    assert tensor.min().item() >= 0.0
    assert tensor.max().item() <= 1.0


def test_preprocess_three_ref_vs_single_ref_validation() -> None:
    """Reference count must strictly match the selected mode."""
    target = np.zeros((64, 64, 3), dtype=np.uint8)
    refs_3 = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in range(3)]
    refs_1 = [np.zeros((128, 128, 3), dtype=np.uint8)]

    res3 = preprocess_fsrst_inputs(target, refs_3, reference_mode="three_ref")
    assert len(res3.reference_y_tensors) == 3

    res1 = preprocess_fsrst_inputs(target, refs_1, reference_mode="single_ref_experimental")
    assert len(res1.reference_y_tensors) == 1

    with pytest.raises(ImageValidationError, match="requires exactly 3"):
        preprocess_fsrst_inputs(target, refs_1, reference_mode="three_ref")
