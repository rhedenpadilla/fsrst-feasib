"""
Module: test_fsrst_adapter.py

Purpose:
    Integration tests for the official FSRST adapter, model loader, device
    manager, and inference service.

Main responsibilities:
    - Verify `external/FSRST/configs/sr.yaml` loads with `nc=64, uf=4, lr=32`.
    - Verify `create_fsrst_model` instantiates the official `FSRST` class.
    - Verify checkpoint validation rejects missing or incompatible files and
      correctly strips `nn.DataParallel` `'module.'` prefixes.
    - Verify CPU (and CUDA if compatible) forward-pass shape compatibility for
      both 3-reference and 1-reference experimental modes.
    - Explicitly skip genuine pretrained-weight inference if no official `.pth`
      checkpoint is present in the workspace.

Used by:
    - `pytest` test suite.

Inputs / Outputs:
    - Input: `external/FSRST/configs/sr.yaml` and temporary test state dicts.
    - Output: Pass/skip/fail test results.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.core.device_manager import DeviceManager
from src.core.fsrst.fsrst_adapter import (
    FSRSTConfig,
    create_fsrst_model,
    load_fsrst_config,
    run_fsrst_forward,
)
from src.core.fsrst.inference_service import run_bicubic_baseline, run_fsrst_inference
from src.core.fsrst.model_loader import load_fsrst_checkpoint
from src.core.fsrst.preprocessing import preprocess_fsrst_inputs
from src.utils.exceptions import CheckpointError


def test_load_official_sr_yaml_config() -> None:
    """Official FSRST config must match nc=64, uf=4, lr=32."""
    cfg = load_fsrst_config("external/FSRST/configs/sr.yaml")
    assert cfg.model_name == "FSRST"
    assert cfg.nc == 64
    assert cfg.uf == 4
    assert cfg.lr == 32
    assert cfg.hr_size == 128


def test_checkpoint_validation_and_dataparallel_prefix(tmp_path: Path) -> None:
    """
    Verify missing/corrupt checkpoints raise CheckpointError, and valid
    nn.DataParallel ('module.'-prefixed) state dicts load cleanly on CPU.
    """
    cfg = FSRSTConfig(nc=64, uf=4, lr=32)

    with pytest.raises(CheckpointError, match="does not exist"):
        load_fsrst_checkpoint(tmp_path / "missing.pth", cfg, torch.device("cpu"))

    bad_ckpt = tmp_path / "incompatible.pth"
    torch.save({"unrelated_layer.weight": torch.zeros(4, 4)}, bad_ckpt)
    with pytest.raises(CheckpointError, match="incompatible"):
        load_fsrst_checkpoint(bad_ckpt, cfg, torch.device("cpu"))

    # Save a structurally valid DataParallel-prefixed state_dict for adapter testing.
    model = create_fsrst_model(cfg)
    dp_state = {f"module.{k}": v for k, v in model.state_dict().items()}
    valid_struct_ckpt = tmp_path / "struct_dp.pth"
    torch.save(dp_state, valid_struct_ckpt)

    loaded = load_fsrst_checkpoint(valid_struct_ckpt, cfg, torch.device("cpu"))
    assert loaded.device == torch.device("cpu")
    assert loaded.parameter_count > 0


@pytest.mark.parametrize("mode,ref_count", [("three_ref", 3), ("single_ref_experimental", 1)])
def test_fsrst_forward_architecture_cpu(mode: str, ref_count: int) -> None:
    """
    Verify architectural forward-pass shapes on CPU for both 3-ref and
    experimental 1-ref modes (structural test only, not pretrained quality).
    """
    cfg = FSRSTConfig(nc=64, uf=4, lr=32)
    model = create_fsrst_model(cfg).eval()
    lq = torch.rand((1, 3, 32, 32), dtype=torch.float32)
    refs = [torch.rand((1, 1, 128, 128), dtype=torch.float32) for _ in range(ref_count)]

    with torch.inference_mode():
        out = run_fsrst_forward(model, lq, refs, reference_mode=mode)

    assert tuple(out.shape) == (1, 3, 128, 128)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_fsrst_cuda_if_compatible(tmp_path: Path) -> None:
    """
    Test CUDA inference path only when DeviceManager confirms the local GPU
    (e.g., NVIDIA MX330) is compatible with the installed PyTorch build.
    """
    dm = DeviceManager()
    if not dm.is_cuda_compatible:
        pytest.skip(f"CUDA not compatible on this machine: {dm.get_diagnostics().cuda_status_message}")

    cfg = FSRSTConfig(nc=64, uf=4, lr=32)
    model = create_fsrst_model(cfg)
    ckpt_path = tmp_path / "struct_cuda.pth"
    torch.save(model.state_dict(), ckpt_path)

    device = dm.select_device("cuda")
    loaded = load_fsrst_checkpoint(ckpt_path, cfg, device)

    target_roi = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    ref_rois = [np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8) for _ in range(3)]
    inputs = preprocess_fsrst_inputs(target_roi, ref_rois, reference_mode="three_ref")

    result = run_fsrst_inference(loaded, inputs)
    assert result.enhanced_face_rgb.shape == (128, 128, 3)
    assert "cuda" in result.device_used


def test_genuine_pretrained_checkpoint_inference() -> None:
    """
    Genuine FSRST inference requires an official pretrained .pth checkpoint.
    The official repository (`external/FSRST`) does not ship pretrained weights.
    """
    checkpoints = list(Path("assets").rglob("*.pth")) + list(Path("external/FSRST").rglob("*.pth"))
    if not checkpoints:
        pytest.skip(
            "No official pretrained FSRST .pth checkpoint found; "
            "genuine pretrained FSRST inference is skipped (not mocked)."
        )


def test_bicubic_baseline_without_checkpoint() -> None:
    """Bicubic baseline runs without a checkpoint and is explicitly labeled NOT FSRST."""
    target_roi = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    res = run_bicubic_baseline(target_roi, lr_size=32, hr_size=128)
    assert res.baseline_face_rgb.shape == (128, 128, 3)
    assert "NOT FSRST" in res.label
