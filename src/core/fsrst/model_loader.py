"""
Module: model_loader.py

Purpose:
    Loads and validates official FSRST model checkpoints onto the selected
    compute device (CPU or compatible NVIDIA CUDA).

Main responsibilities:
    - Validate that the user-selected checkpoint file exists.
    - Load checkpoint state dictionaries safely onto CPU first.
    - Handle `nn.DataParallel` `'module.'` prefixes used in `external/FSRST`.
    - Strictly verify that checkpoint keys and tensor shapes match `FSRST`.
    - Move the model to the active compute device and set `.eval()` mode.

Important classes and functions:
    - LoadedFSRSTModel: Dataclass holding the ready-to-run model and metadata.
    - load_fsrst_checkpoint: Validates and loads a checkpoint into `FSRST`.

Used by:
    - `src/core/pipeline_controller.py`
    - `tests/test_fsrst_adapter.py`

Inputs / Outputs:
    - Input: Checkpoint path, `FSRSTConfig`, and target `torch.device`.
    - Output: `LoadedFSRSTModel` in `.eval()` mode on the target device.
"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import torch

from src.core.fsrst.fsrst_adapter import FSRSTConfig, create_fsrst_model
from src.utils.exceptions import CheckpointError
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedFSRSTModel:
    """
    Container for a checkpoint-loaded FSRST model ready for inference.

    Attributes:
        model: The `FSRST` PyTorch `nn.Module` in `.eval()` mode.
        config: `FSRSTConfig` used to construct the architecture.
        checkpoint_path: Path to the loaded `.pth`/`.pt` checkpoint file.
        device: `torch.device` where the model parameters currently reside.
        parameter_count: Total number of model parameters.
    """

    model: torch.nn.Module
    config: FSRSTConfig
    checkpoint_path: Path
    device: torch.device
    parameter_count: int


def _extract_state_dict(raw_checkpoint: object) -> Dict[str, torch.Tensor]:
    """
    Extract a flat `state_dict` from various PyTorch checkpoint formats and
    strip `nn.DataParallel` `'module.'` prefixes if present.
    """
    if isinstance(raw_checkpoint, dict):
        # Handle common wrapper keys if the checkpoint isn't a bare state_dict.
        for key in ("state_dict", "model_state_dict", "model", "mdl"):
            if key in raw_checkpoint and isinstance(raw_checkpoint[key], dict):
                raw_checkpoint = raw_checkpoint[key]
                break

    if not isinstance(raw_checkpoint, dict) or not raw_checkpoint:
        raise CheckpointError(
            "Checkpoint file does not contain a valid PyTorch state_dict."
        )

    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in raw_checkpoint.items():
        if not isinstance(value, torch.Tensor):
            raise CheckpointError(
                f"Invalid entry '{key}' in checkpoint: expected Tensor, got {type(value).__name__}."
            )
        # external/FSRST/inference.py wraps FSRST in nn.DataParallel, which adds 'module.'
        clean_key = key[7:] if key.startswith("module.") else key
        cleaned[clean_key] = value

    return cleaned


def load_fsrst_checkpoint(
    checkpoint_path: str | Path,
    config: FSRSTConfig,
    device: torch.device,
) -> LoadedFSRSTModel:
    """
    Initialize the official FSRST model and load weights from a checkpoint file.

    Never generates random weights: if the checkpoint is missing or incompatible,
    this function raises `CheckpointError`.

    Args:
        checkpoint_path: Path to a `.pth` or `.pt` checkpoint file.
        config: `FSRSTConfig` matching the checkpoint architecture.
        device: Target `torch.device` (`'cpu'` or `'cuda:0'`).

    Returns:
        A `LoadedFSRSTModel` in `.eval()` mode on `device`.

    Raises:
        CheckpointError: If the file is missing, unreadable, or incompatible
            with the FSRST model architecture.
    """
    if not checkpoint_path:
        raise CheckpointError("No FSRST checkpoint file was selected.")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise CheckpointError(f"Checkpoint file does not exist: {ckpt_path}")

    # Load onto CPU first to avoid unnecessary GPU memory spikes during validation.
    try:
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        # Fallback for older checkpoints that may contain non-tensor metadata.
        try:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to read checkpoint '{ckpt_path}': {exc}"
            ) from exc

    state_dict = _extract_state_dict(raw_ckpt)
    model = create_fsrst_model(config)

    try:
        # strict=True ensures every layer matches the official FSRST architecture.
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(
            f"Checkpoint '{ckpt_path.name}' is incompatible with FSRST "
            f"(nc={config.nc}, uf={config.uf}, lr={config.lr}): {exc}"
        ) from exc

    try:
        model = model.to(device)
    except Exception as exc:
        raise CheckpointError(
            f"Failed to move FSRST model to device '{device}': {exc}"
        ) from exc

    # Put model in evaluation mode (disables training-specific behaviors).
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())

    logger.info(
        "Loaded FSRST checkpoint '%s' onto %s (%d parameters).",
        ckpt_path.name,
        device,
        param_count,
    )

    return LoadedFSRSTModel(
        model=model,
        config=config,
        checkpoint_path=ckpt_path,
        device=device,
        parameter_count=param_count,
    )
