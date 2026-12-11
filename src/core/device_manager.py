"""
Module: device_manager.py

Purpose:
    Inspects available compute hardware (CPU and NVIDIA CUDA GPU), verifies
    PyTorch/CUDA compatibility on the actual system, and collects hardware
    diagnostics for the GUI and reports.

Main responsibilities:
    - Safely probe whether PyTorch detects an NVIDIA CUDA GPU.
    - Check GPU name, compute capability, VRAM, and supported CUDA architectures.
    - Run a small tensor test operation on CUDA before marking it compatible.
    - Provide CPU as the safe default device and fallback.
    - Gather real system diagnostics (CPU, RAM, PyTorch, CUDA, MediaPipe, OpenCV).

Important classes and functions:
    - HardwareDiagnostics: Dataclass holding verified hardware and library info.
    - DeviceManager: Probes devices, validates selection, and reports diagnostics.

Used by:
    - `src/core/fsrst/model_loader.py`
    - `src/core/pipeline_controller.py`
    - `src/ui/main_window.py`

Inputs / Outputs:
    - Input: Requested device string (`'cpu'`, `'cuda'`, or `'auto'`).
    - Output: Validated `torch.device` and `HardwareDiagnostics` summary.
"""

from dataclasses import dataclass
import platform
from typing import List, Optional
import torch

from src.utils.exceptions import DeviceCompatibilityError
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class HardwareDiagnostics:
    """
    Verified hardware and software environment diagnostics.

    All fields are retrieved dynamically from the running environment.
    """

    processor: str
    total_ram_gb: Optional[float]
    available_ram_gb: Optional[float]
    pytorch_version: str
    cuda_available_in_pytorch: bool
    cuda_runtime_version: Optional[str]
    gpu_name: Optional[str]
    gpu_compute_capability: Optional[str]
    gpu_total_memory_mb: Optional[float]
    gpu_free_memory_mb: Optional[float]
    cuda_compatible: bool
    cuda_status_message: str
    mediapipe_version: str
    opencv_version: str
    selected_device: str


class DeviceManager:
    """
    Manages CPU and NVIDIA CUDA device verification and selection.

    Designed around the ASUS VivoBook X515EP (Intel Core i5 + NVIDIA MX330 2GB),
    this class never assumes CUDA works just because a GPU exists. It performs
    a live verification check before allowing CUDA selection.
    """

    def __init__(self, default_device: str = "cpu") -> None:
        """
        Initialize the DeviceManager and probe CUDA compatibility once.

        Args:
            default_device: Safe initial device ('cpu' recommended).
        """
        self._cuda_compatible = False
        self._cuda_status_message = "Not checked yet."
        self._gpu_name: Optional[str] = None
        self._gpu_cc: Optional[str] = None
        self._gpu_total_mb: Optional[float] = None
        self._gpu_free_mb: Optional[float] = None

        self._probe_cuda()

        # Always fall back to CPU if the requested default is not usable.
        if default_device == "cuda" and self._cuda_compatible:
            self._selected_device = "cuda"
        else:
            self._selected_device = "cpu"

    def _probe_cuda(self) -> None:
        """
        Perform the 6-step CUDA compatibility check required before enabling GPU:
        1. Check whether PyTorch detects CUDA.
        2. Identify the NVIDIA GPU.
        3. Check the GPU's compute capability.
        4. Check available GPU memory.
        5. Verify PyTorch's compiled architecture list supports the GPU.
        6. Run a small tensor operation on CUDA to confirm execution works.
        """
        if not torch.cuda.is_available():
            self._cuda_compatible = False
            self._cuda_status_message = (
                "PyTorch does not detect CUDA (running CPU-only or driver unavailable)."
            )
            logger.info("CUDA check: %s", self._cuda_status_message)
            return

        try:
            device_idx = 0
            props = torch.cuda.get_device_properties(device_idx)
            self._gpu_name = props.name
            self._gpu_cc = f"{props.major}.{props.minor}"
            self._gpu_total_mb = round(props.total_memory / (1024.0 * 1024.0), 1)

            # Query current free/total VRAM on the device.
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device_idx)
                self._gpu_free_mb = round(free_bytes / (1024.0 * 1024.0), 1)
            except Exception:
                self._gpu_free_mb = None

            # Check whether this PyTorch build includes the GPU's SM architecture.
            arch_tag = f"sm_{props.major}{props.minor}"
            supported_arches: List[str] = []
            if hasattr(torch.cuda, "get_arch_list"):
                supported_arches = list(torch.cuda.get_arch_list())

            if supported_arches and arch_tag not in supported_arches:
                # Some builds support older GPUs via PTX (compute_XX), so we still
                # run the live test op below rather than guessing.
                logger.warning(
                    "GPU arch %s not explicitly listed in PyTorch arch list %s; "
                    "testing live execution.",
                    arch_tag,
                    supported_arches,
                )

            # Step 6: Run a small test operation on the GPU to confirm it actually works.
            test_a = torch.ones((1, 3, 32, 32), device="cuda:0")
            test_b = torch.ones((1, 3, 32, 32), device="cuda:0")
            test_out = (test_a + test_b).sum().item()
            torch.cuda.synchronize()
            del test_a, test_b, test_out
            torch.cuda.empty_cache()

            self._cuda_compatible = True
            self._cuda_status_message = (
                f"Compatible: {self._gpu_name} (Compute {self._gpu_cc}, "
                f"{self._gpu_total_mb:.0f} MB VRAM)"
            )
            logger.info("CUDA check passed: %s", self._cuda_status_message)

        except Exception as exc:
            self._cuda_compatible = False
            self._cuda_status_message = (
                f"CUDA detected ({self._gpu_name or 'Unknown GPU'}) but test "
                f"operation failed: {exc}"
            )
            logger.warning("CUDA check failed: %s", self._cuda_status_message)

    @property
    def is_cuda_compatible(self) -> bool:
        """Return True only if CUDA was detected and passed the live test operation."""
        return self._cuda_compatible

    @property
    def selected_device_name(self) -> str:
        """Return the currently selected device string ('cpu' or 'cuda')."""
        return self._selected_device

    def select_device(self, requested: str) -> torch.device:
        """
        Validate and set the active compute device.

        Args:
            requested: One of `'cpu'`, `'cuda'`, or `'auto'`.

        Returns:
            A `torch.device` object (`'cpu'` or `'cuda:0'`).

        Raises:
            DeviceCompatibilityError: If `'cuda'` is explicitly requested but
                not compatible on this machine.
        """
        req = requested.strip().lower()
        if req == "auto":
            self._selected_device = "cuda" if self._cuda_compatible else "cpu"
        elif req == "cpu":
            self._selected_device = "cpu"
        elif req == "cuda":
            if not self._cuda_compatible:
                raise DeviceCompatibilityError(
                    f"NVIDIA CUDA cannot be enabled: {self._cuda_status_message}"
                )
            self._selected_device = "cuda"
        else:
            raise DeviceCompatibilityError(f"Unsupported device option: '{requested}'.")

        logger.info("Active compute device set to: %s", self._selected_device)
        return self.get_torch_device()

    def get_torch_device(self) -> torch.device:
        """Return the `torch.device` corresponding to the current selection."""
        if self._selected_device == "cuda" and self._cuda_compatible:
            return torch.device("cuda:0")
        return torch.device("cpu")

    def get_diagnostics(self) -> HardwareDiagnostics:
        """
        Collect real-time hardware and library version diagnostics.

        Returns:
            A `HardwareDiagnostics` dataclass populated from the live environment.
        """
        # Query system RAM using psutil if available.
        total_ram_gb: Optional[float] = None
        available_ram_gb: Optional[float] = None
        try:
            import psutil

            mem = psutil.virtual_memory()
            total_ram_gb = round(mem.total / (1024.0 ** 3), 2)
            available_ram_gb = round(mem.available / (1024.0 ** 3), 2)
        except ImportError:
            pass

        # Refresh free VRAM if CUDA is compatible.
        free_vram = self._gpu_free_mb
        if self._cuda_compatible:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_vram = round(free_bytes / (1024.0 * 1024.0), 1)
            except Exception:
                pass

        # Query MediaPipe and OpenCV versions without failing if not yet imported.
        try:
            import mediapipe as mp

            mp_version = getattr(mp, "__version__", "Installed (version unknown)")
        except Exception as exc:
            mp_version = f"Unavailable ({exc})"

        try:
            import cv2

            cv2_version = getattr(cv2, "__version__", "Installed (version unknown)")
        except Exception as exc:
            cv2_version = f"Unavailable ({exc})"

        processor_info = platform.processor() or platform.machine() or "Unknown CPU"

        return HardwareDiagnostics(
            processor=processor_info,
            total_ram_gb=total_ram_gb,
            available_ram_gb=available_ram_gb,
            pytorch_version=torch.__version__,
            cuda_available_in_pytorch=torch.cuda.is_available(),
            cuda_runtime_version=torch.version.cuda,
            gpu_name=self._gpu_name,
            gpu_compute_capability=self._gpu_cc,
            gpu_total_memory_mb=self._gpu_total_mb,
            gpu_free_memory_mb=free_vram,
            cuda_compatible=self._cuda_compatible,
            cuda_status_message=self._cuda_status_message,
            mediapipe_version=mp_version,
            opencv_version=cv2_version,
            selected_device=self._selected_device,
        )
