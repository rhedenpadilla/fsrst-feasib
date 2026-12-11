"""
Module: inference_service.py

Purpose:
    Executes FSRST super-resolution inference on preprocessed target and
    reference tensors using batch size 1 and `torch.inference_mode()`.

Main responsibilities:
    - Move input tensors to the selected compute device (CPU or CUDA).
    - Run FSRST forward inference with `torch.inference_mode()`.
    - Measure exact wall-clock inference duration.
    - Validate output tensor dimensions against the configured upscale factor.
    - Convert the output tensor into an RGB `uint8` NumPy image.
    - Catch GPU out-of-memory errors cleanly and release temporary tensors.

Important classes and functions:
    - FSRSTInferenceResult: Dataclass storing the enhanced image and diagnostics.
    - run_fsrst_inference: Executes inference and returns `FSRSTInferenceResult`.

Used by:
    - `src/core/pipeline_controller.py`
    - `tests/test_fsrst_adapter.py`

Inputs / Outputs:
    - Input: `LoadedFSRSTModel` and `PreprocessedFSRSTInputs`.
    - Output: `FSRSTInferenceResult` containing the `(128, 128, 3)` RGB image
      and execution metadata.
"""

from dataclasses import dataclass
import time
from typing import Tuple
import numpy as np
from PIL import Image
import torch

from src.core.fsrst.fsrst_adapter import run_fsrst_forward
from src.core.fsrst.model_loader import LoadedFSRSTModel
from src.core.fsrst.preprocessing import PreprocessedFSRSTInputs
from src.utils.exceptions import ModelInferenceError
from src.utils.logging_config import get_logger
from src.utils.validators import validate_tensor_shape

logger = get_logger(__name__)


@dataclass
class FSRSTInferenceResult:
    """
    Result of a single FSRST super-resolution inference run.

    Attributes:
        enhanced_face_rgb: Output RGB `uint8` NumPy array of shape `(hr, hr, 3)`.
        duration_seconds: Actual wall-clock inference time in seconds.
        input_dimensions: `(lr_width, lr_height)` of the model input tensor.
        output_dimensions: `(hr_width, hr_height)` of the model output tensor.
        device_used: String representation of the actual device used (`cpu` or `cuda:0`).
        checkpoint_name: Filename of the loaded checkpoint.
        reference_mode: `'three_ref'` or `'single_ref_experimental'`.
    """

    enhanced_face_rgb: np.ndarray
    duration_seconds: float
    input_dimensions: Tuple[int, int]
    output_dimensions: Tuple[int, int]
    device_used: str
    checkpoint_name: str
    reference_mode: str


def _tensor_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a `(1, 3, H, W)` float32 tensor in `[0, 1]` to a `(H, W, 3)` uint8 array.
    """
    # Clamp to [0, 1], scale to [0, 255], round, and move channels from CHW to HWC.
    clamped = tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0)
    rgb_float = clamped.permute(1, 2, 0).numpy()
    return np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)


def run_fsrst_inference(
    loaded_model: LoadedFSRSTModel,
    inputs: PreprocessedFSRSTInputs,
) -> FSRSTInferenceResult:
    """
    Run FSRST super-resolution inference with batch size 1.

    Args:
        loaded_model: Validated `LoadedFSRSTModel` in `.eval()` mode.
        inputs: Preprocessed target and reference tensors.

    Returns:
        `FSRSTInferenceResult` containing the enhanced facial image and metrics.

    Raises:
        ModelInferenceError: If CUDA runs out of memory or output validation fails.
    """
    device = loaded_model.device
    cfg = loaded_model.config
    expected_hr = cfg.hr_size

    lq_dev = None
    refs_dev = None
    output_tensor = None

    try:
        # Move batch-size-1 tensors onto the selected device.
        lq_dev = inputs.target_lr_tensor.to(device)
        refs_dev = [ref.to(device) for ref in inputs.reference_y_tensors]

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = time.perf_counter()
        # torch.inference_mode() disables autograd for lower memory usage and faster execution.
        with torch.inference_mode():
            output_tensor = run_fsrst_forward(
                model=loaded_model.model,
                target_lr_tensor=lq_dev,
                reference_y_tensors=refs_dev,
                reference_mode=inputs.reference_mode,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start_time

        # Verify output dimensions match `lr * uf`.
        validate_tensor_shape(
            output_tensor,
            (1, 3, expected_hr, expected_hr),
            name="FSRST output tensor",
        )

        enhanced_rgb = _tensor_to_rgb_uint8(output_tensor)

        logger.info(
            "FSRST inference complete on %s in %.3fs (output %dx%d).",
            device,
            elapsed,
            expected_hr,
            expected_hr,
        )

        return FSRSTInferenceResult(
            enhanced_face_rgb=enhanced_rgb,
            duration_seconds=elapsed,
            input_dimensions=(cfg.lr, cfg.lr),
            output_dimensions=(expected_hr, expected_hr),
            device_used=str(device),
            checkpoint_name=loaded_model.checkpoint_path.name,
            reference_mode=inputs.reference_mode,
        )

    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            raise ModelInferenceError(
                "GPU ran out of memory during FSRST inference (MX330 has 2 GB VRAM). "
                "Please switch the processing device to CPU and try again."
            ) from exc
        raise ModelInferenceError(f"FSRST inference failed on {device}: {exc}") from exc

    finally:
        # Release temporary tensors promptly to keep memory usage minimal.
        del lq_dev, refs_dev, output_tensor
        if device.type == "cuda":
            torch.cuda.empty_cache()


@dataclass
class BicubicBaselineResult:
    """
    Result of a non-learned bicubic interpolation baseline (NOT FSRST).

    Attributes:
        baseline_face_rgb: Output RGB `uint8` NumPy array of shape `(hr, hr, 3)`.
        duration_seconds: Wall-clock duration in seconds.
        input_dimensions: `(lr_size, lr_size)` downsampled input size.
        output_dimensions: `(hr_size, hr_size)` upscaled output size.
        label: Explicit disclaimer identifying this as a bicubic baseline.
    """

    baseline_face_rgb: np.ndarray
    duration_seconds: float
    input_dimensions: Tuple[int, int]
    output_dimensions: Tuple[int, int]
    label: str = "Bicubic Interpolation Baseline (NOT FSRST)"


def run_bicubic_baseline(
    target_roi_rgb: np.ndarray,
    lr_size: int = 32,
    hr_size: int = 128,
) -> BicubicBaselineResult:
    """
    Generate a 4x bicubic interpolation baseline from the Target ROI (NOT FSRST).

    Downsamples the Target ROI to `(lr_size, lr_size)` and upscales it back to
    `(hr_size, hr_size)` using `Image.BICUBIC`. Used as a non-learned visual
    baseline when no FSRST checkpoint is available or for comparison.
    """
    start_time = time.perf_counter()
    pil_img = Image.fromarray(target_roi_rgb, mode="RGB")
    lr_img = pil_img.resize((lr_size, lr_size), resample=Image.BICUBIC)
    bicubic_hr = lr_img.resize((hr_size, hr_size), resample=Image.BICUBIC)
    baseline_rgb = np.asarray(bicubic_hr, dtype=np.uint8).copy()
    elapsed = time.perf_counter() - start_time

    return BicubicBaselineResult(
        baseline_face_rgb=baseline_rgb,
        duration_seconds=elapsed,
        input_dimensions=(lr_size, lr_size),
        output_dimensions=(hr_size, hr_size),
    )
