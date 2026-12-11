"""
Module: fsrst_adapter.py

Purpose:
    Provides a clean integration adapter around the original FSRST repository
    (`external/FSRST`) without modifying any of its source files.

Main responsibilities:
    - Safely add `external/FSRST` to `sys.path` so `models.FSRST` can be imported.
    - Parse official FSRST YAML configuration files (such as `configs/sr.yaml`).
    - Instantiate the official `FSRST` PyTorch model with verified parameters.
    - Document and expose both Three-Reference (official) and Single-Reference
      (experimental) forward-pass modes.

Important classes and functions:
    - FSRSTConfig: Dataclass holding model hyperparameters (`nc`, `uf`, `lr`).
    - load_fsrst_config: Reads `nc`, `uf`, `lr` from an FSRST YAML file.
    - create_fsrst_model: Instantiates the official `FSRST` architecture.
    - run_fsrst_forward: Executes the model forward pass for 3-ref or 1-ref mode.

Used by:
    - `src/core/fsrst/model_loader.py`
    - `src/core/fsrst/inference_service.py`
    - `tests/test_fsrst_adapter.py`

Inputs / Outputs:
    - Input: YAML config paths, `FSRSTConfig`, and preprocessed tensors.
    - Output: Official `FSRST` `nn.Module` instance and output SR tensors.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List
import torch
import yaml

from src.utils.exceptions import CheckpointError, ModelInferenceError
from src.utils.logging_config import get_logger
from src.utils.validators import validate_reference_count

logger = get_logger(__name__)

# Resolve the path to the cloned official FSRST repository.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_FSRST_REPO = _PROJECT_ROOT / "external" / "FSRST"


def _ensure_fsrst_on_path(repo_path: Path = _DEFAULT_FSRST_REPO) -> None:
    """
    Add `external/FSRST` to `sys.path` if it is not already present.

    This keeps the original repository untouched while allowing imports such as
    `from models.FSRST import FSRST`.
    """
    repo_str = str(repo_path.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


@dataclass
class FSRSTConfig:
    """
    Configuration parameters for the official FSRST architecture.

    Attributes:
        model_name: Expected to be `'FSRST'`.
        nc: Number of feature channels in FeatureExtractor and FrameReconstruction.
        uf: Upscaling factor (e.g., 4 means 32x32 -> 128x128).
        lr: Low-resolution input spatial dimension (32 or 16).
        config_path: Path to the YAML file this configuration was loaded from.
    """

    model_name: str = "FSRST"
    nc: int = 64
    uf: int = 4
    lr: int = 32
    config_path: str = "external/FSRST/configs/sr.yaml"

    @property
    def hr_size(self) -> int:
        """Expected high-resolution output/reference size (`lr * uf`)."""
        return self.lr * self.uf


def load_fsrst_config(config_path: str | Path) -> FSRSTConfig:
    """
    Read and validate model parameters from an official FSRST YAML config file.

    Args:
        config_path: Path to a YAML file such as `external/FSRST/configs/sr.yaml`.

    Returns:
        Populated `FSRSTConfig` dataclass.

    Raises:
        CheckpointError: If the YAML file is missing, unreadable, or invalid.
    """
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        raise CheckpointError(f"FSRST config file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        raise CheckpointError(f"Failed to parse FSRST config '{path}': {exc}") from exc

    model_name = str(raw_cfg.get("model_name", "FSRST"))
    if model_name != "FSRST":
        raise CheckpointError(
            f"Config '{path}' specifies model_name='{model_name}', "
            f"but this prototype requires 'FSRST'."
        )

    mdl = raw_cfg.get("model", {})
    nc = int(mdl.get("nc", 64))
    uf = int(mdl.get("uf", 4))
    lr = int(mdl.get("lr", 32))

    if lr not in (16, 32):
        raise CheckpointError(
            f"FSRST SpatialTransformerAlign only supports lr=16 or lr=32, got lr={lr}."
        )

    return FSRSTConfig(
        model_name=model_name,
        nc=nc,
        uf=uf,
        lr=lr,
        config_path=str(path),
    )


def create_fsrst_model(
    config: FSRSTConfig,
    repo_path: Path = _DEFAULT_FSRST_REPO,
) -> torch.nn.Module:
    """
    Instantiate the official `FSRST` PyTorch model from `external/FSRST`.

    Args:
        config: `FSRSTConfig` containing `nc`, `uf`, and `lr`.
        repo_path: Path to the cloned `external/FSRST` directory.

    Returns:
        An uninitialized `FSRST` `nn.Module` instance (weights not yet loaded).
    """
    _ensure_fsrst_on_path(repo_path)
    from models.FSRST import FSRST  # Imported directly from external/FSRST

    model = FSRST(nc=config.nc, uf=config.uf, lr=config.lr)
    logger.info(
        "Instantiated official FSRST model (nc=%d, uf=%d, lr=%d).",
        config.nc,
        config.uf,
        config.lr,
    )
    return model


def run_fsrst_forward(
    model: torch.nn.Module,
    target_lr_tensor: torch.Tensor,
    reference_y_tensors: List[torch.Tensor],
    reference_mode: str,
) -> torch.Tensor:
    """
    Execute the official `FSRST.forward(lq, refs)` method for 3-ref or 1-ref mode.

    Compatibility note:
        In `external/FSRST/models/FSRST.py`, `FeatureAggregationExp.forward`
        computes `refs_a.mul(smax.repeat_interleave(rcount, dim=1))`.
        - When `rcount == 3` (`three_ref`), `smax` has 3 channels and
          `repeat_interleave(3)` yields 9 channels, matching `refs_a` (3 * 3 = 9).
        - When `rcount == 1` (`single_ref_experimental`), `smax` has 1 channel and
          `repeat_interleave(1)` yields 1 channel, which broadcasts across
          `refs_a`'s 3 channels in PyTorch. This allows 1-reference experimental
          execution without modifying `FSRST.py`, though it bypasses multi-ref
          weighting.

    Args:
        model: Loaded `FSRST` model in evaluation mode.
        target_lr_tensor: Tensor `(1, 3, lr, lr)` on the target device.
        reference_y_tensors: List of 3 tensors (official) or 1 tensor (experimental)
            on the target device.
        reference_mode: `'three_ref'` or `'single_ref_experimental'`.

    Returns:
        Output super-resolved tensor of shape `(1, 3, hr, hr)` in `[0, 1]`.

    Raises:
        ModelInferenceError: If the reference count does not match the mode.
    """
    try:
        validate_reference_count(len(reference_y_tensors), reference_mode)
    except Exception as exc:
        raise ModelInferenceError(str(exc)) from exc

    return model(target_lr_tensor, reference_y_tensors)
