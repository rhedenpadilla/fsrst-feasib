"""
Module: preprocessing.py

Purpose:
    Implements the image preprocessing pipeline required by the official FSRST
    (Face Super-Resolution Using the Spatial Transformer) model.

Main responsibilities:
    - Resize the Target facial ROI to the model's low-resolution input size
      (default 32x32) using bicubic interpolation.
    - Resize Reference facial ROIs to the high-resolution size (default 128x128),
      convert them to YCbCr, and extract the Y (luminance) channel as required
      by `external/FSRST/data/RefDataset.py`.
    - Convert preprocessed PIL images into PyTorch tensors in [0.0, 1.0].
    - Validate all tensor shapes before model inference.

Important classes and functions:
    - PreprocessedFSRSTInputs: Dataclass holding target tensor, reference
      tensors, and preprocessing metadata.
    - preprocess_target_roi: Converts a Target ROI array to `(1, 3, lr, lr)`.
    - preprocess_reference_roi: Converts a Reference ROI array to `(1, 1, hr, hr)`.
    - preprocess_fsrst_inputs: Full preprocessing entry point for 3-ref or
      1-ref experimental mode.

Used by:
    - `src/core/pipeline_controller.py`
    - `tests/test_fsrst_preprocessing.py`

Inputs / Outputs:
    - Input: RGB `uint8` NumPy arrays for Target ROI and Reference ROI(s).
    - Output: `PreprocessedFSRSTInputs` with validated 4D PyTorch tensors.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from src.utils.validators import validate_reference_count, validate_tensor_shape

_TO_TENSOR = T.ToTensor()


@dataclass
class PreprocessedFSRSTInputs:
    """
    Container for preprocessed PyTorch tensors ready for FSRST inference.

    Attributes:
        target_lr_tensor: Float32 tensor of shape `(1, 3, lr_size, lr_size)` in `[0, 1]`.
        reference_y_tensors: List of 1 or 3 float32 tensors, each `(1, 1, hr_size, hr_size)`.
        target_roi_size: Original `(width, height)` of the target ROI before resizing.
        reference_roi_sizes: Original `(width, height)` of each reference ROI.
        reference_mode: `'three_ref'` or `'single_ref_experimental'`.
        preprocessing_summary: Human-readable summary of tensor shapes and transforms.
    """

    target_lr_tensor: torch.Tensor
    reference_y_tensors: List[torch.Tensor]
    target_roi_size: Tuple[int, int]
    reference_roi_sizes: List[Tuple[int, int]]
    reference_mode: str
    preprocessing_summary: str


def preprocess_target_roi(roi_rgb: np.ndarray, lr_size: int = 32) -> torch.Tensor:
    """
    Preprocess a Target facial ROI into the 3-channel RGB tensor expected by FSRST.

    Follows `external/FSRST/data/RefDataset.py`:
    1. Convert NumPy RGB array to a PIL Image.
    2. Resize to `(lr_size, lr_size)` using `Image.BICUBIC`.
    3. Convert to a PyTorch float32 tensor in `[0.0, 1.0]` with shape `(1, 3, lr, lr)`.

    Args:
        roi_rgb: Target facial crop of shape `(H, W, 3)` in RGB `uint8` format.
        lr_size: Low-resolution spatial size expected by FSRST (default 32).

    Returns:
        PyTorch tensor of shape `(1, 3, lr_size, lr_size)`.
    """
    pil_img = Image.fromarray(roi_rgb, mode="RGB")
    # FSRST expects a 32x32 bicubic-resized RGB input for the low-resolution branch.
    lr_img = pil_img.resize((lr_size, lr_size), resample=Image.BICUBIC)
    # ToTensor() scales uint8 [0, 255] to float32 [0.0, 1.0] and changes HWC -> CHW.
    tensor = _TO_TENSOR(lr_img).unsqueeze(0)
    validate_tensor_shape(tensor, (1, 3, lr_size, lr_size), name="Target LR tensor")
    return tensor


def preprocess_reference_roi(roi_rgb: np.ndarray, hr_size: int = 128) -> torch.Tensor:
    """
    Preprocess a Reference facial ROI into the 1-channel Y (luminance) tensor
    expected by FSRST.

    Follows `external/FSRST/data/RefDataset.py` lines 61-66:
    1. Convert NumPy RGB array to a PIL Image.
    2. Resize to `(hr_size, hr_size)` using `Image.BICUBIC`.
    3. Convert from RGB to `'YCbCr'` and extract the `'Y'` luminance channel.
    4. Convert to a PyTorch float32 tensor in `[0.0, 1.0]` with shape `(1, 1, hr, hr)`.

    Args:
        roi_rgb: Reference facial crop of shape `(H, W, 3)` in RGB `uint8` format.
        hr_size: High-resolution spatial size expected by FSRST (default 128).

    Returns:
        PyTorch tensor of shape `(1, 1, hr_size, hr_size)`.
    """
    pil_img = Image.fromarray(roi_rgb, mode="RGB")
    rf_resized = pil_img.resize((hr_size, hr_size), resample=Image.BICUBIC)
    # FSRST extracts only the luminance (Y) channel for reference images.
    rf_y = rf_resized.convert("YCbCr").getchannel("Y")
    tensor = _TO_TENSOR(rf_y).unsqueeze(0)
    validate_tensor_shape(tensor, (1, 1, hr_size, hr_size), name="Reference Y tensor")
    return tensor


def preprocess_fsrst_inputs(
    target_roi_rgb: np.ndarray,
    reference_rois_rgb: List[np.ndarray],
    reference_mode: str = "three_ref",
    lr_size: int = 32,
    hr_size: int = 128,
) -> PreprocessedFSRSTInputs:
    """
    Preprocess target and reference facial ROIs into validated FSRST tensors.

    Args:
        target_roi_rgb: Cropped target face in RGB `uint8` format.
        reference_rois_rgb: List of 3 crops (official mode) or 1 crop
            (experimental single-reference mode) in RGB `uint8` format.
        reference_mode: `'three_ref'` or `'single_ref_experimental'`.
        lr_size: Low-resolution input size (default 32).
        hr_size: High-resolution reference/output size (default 128).

    Returns:
        `PreprocessedFSRSTInputs` containing all tensors and metadata.
    """
    validate_reference_count(len(reference_rois_rgb), reference_mode)

    target_h, target_w = target_roi_rgb.shape[:2]
    target_tensor = preprocess_target_roi(target_roi_rgb, lr_size=lr_size)

    ref_tensors: List[torch.Tensor] = []
    ref_sizes: List[Tuple[int, int]] = []
    for ref_roi in reference_rois_rgb:
        rh, rw = ref_roi.shape[:2]
        ref_sizes.append((rw, rh))
        ref_tensors.append(preprocess_reference_roi(ref_roi, hr_size=hr_size))

    mode_label = (
        "Official 3-Reference"
        if reference_mode == "three_ref"
        else "Experimental 1-Reference"
    )
    summary = (
        f"Mode: {mode_label} | "
        f"Target ROI {target_w}x{target_h} -> LR tensor {tuple(target_tensor.shape)} (RGB [0,1]) | "
        f"Refs ({len(ref_tensors)}) -> HR Y-channel tensor {tuple(ref_tensors[0].shape)} (Y [0,1])"
    )

    return PreprocessedFSRSTInputs(
        target_lr_tensor=target_tensor,
        reference_y_tensors=ref_tensors,
        target_roi_size=(target_w, target_h),
        reference_roi_sizes=ref_sizes,
        reference_mode=reference_mode,
        preprocessing_summary=summary,
    )
