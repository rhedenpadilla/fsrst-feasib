"""
Module: pipeline_controller.py

Purpose:
    Coordinates the end-to-end still-image processing workflow between the
    PySide6 GUI and the backend services (Image I/O, ROI management, Device
    management, FSRST, and MediaPipe).

Main responsibilities:
    - Maintain the active session state (loaded still images, ROIs, subject
      confirmation, active device, loaded FSRST model, and latest results).
    - Enforce validation rules (e.g., same-subject confirmation, reference count,
      checkpoint presence, and ROI bounds) before running inference.
    - Avoid loading duplicate copies of the FSRST model in memory.
    - Provide clean methods invoked by GUI buttons and background worker threads.

Important classes and functions:
    - PipelineState: Dataclass holding current inputs, models, and outputs.
    - PipelineController: Main orchestrator class for all backend operations.

Used by:
    - `src/ui/main_window.py`
    - `src/ui/workers.py`
    - `app.py`

Inputs / Outputs:
    - Input: User actions from the GUI (file paths, ROI boxes, parameters).
    - Output: Validated data objects (`LoadedImage`, `FSRSTInferenceResult`,
      `FaceLandmarkResult`, `FacialMaskOutputs`) and diagnostic strings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import yaml

from src.core.device_manager import DeviceManager, HardwareDiagnostics
from src.core.fsrst.fsrst_adapter import FSRSTConfig, load_fsrst_config
from src.core.fsrst.inference_service import (
    BicubicBaselineResult,
    FSRSTInferenceResult,
    run_bicubic_baseline,
    run_fsrst_inference,
)
from src.core.fsrst.model_loader import LoadedFSRSTModel, load_fsrst_checkpoint
from src.core.fsrst.preprocessing import PreprocessedFSRSTInputs, preprocess_fsrst_inputs
from src.core.image_io import LoadedImage, load_image, save_image
from src.core.mediapipe.face_landmarker_service import (
    FaceLandmarkerService,
    FaceLandmarkResult,
)
from src.core.mediapipe.mask_generator import FacialMaskOutputs, generate_facial_masks
from src.core.roi_manager import extract_roi
from src.utils.exceptions import (
    CheckpointError,
    ImageValidationError,
    MediaPipeError,
    ROIValidationError,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ReferenceEntry:
    """Pairs a loaded Reference Image with its optional manual facial ROI."""

    image: LoadedImage
    roi: Optional[Tuple[int, int, int, int]] = None
    crop_rgb: Optional[np.ndarray] = None


@dataclass
class PipelineState:
    """Holds all current session inputs, loaded models, and generated outputs."""

    target_image: Optional[LoadedImage] = None
    target_roi: Optional[Tuple[int, int, int, int]] = None
    target_crop_rgb: Optional[np.ndarray] = None

    references: List[ReferenceEntry] = field(default_factory=list)
    subject_confirmed: bool = False
    reference_mode: str = "three_ref"  # 'three_ref' or 'single_ref_experimental'

    fsrst_config_path: str = "external/FSRST/configs/sr.yaml"
    fsrst_config: Optional[FSRSTConfig] = None
    checkpoint_path: Optional[str] = None
    loaded_fsrst_model: Optional[LoadedFSRSTModel] = None
    preprocessed_inputs: Optional[PreprocessedFSRSTInputs] = None
    fsrst_result: Optional[FSRSTInferenceResult] = None
    bicubic_baseline_result: Optional[BicubicBaselineResult] = None

    mediapipe_model_path: str = "assets/models/face_landmarker.task"
    landmark_result: Optional[FaceLandmarkResult] = None
    mask_outputs: Optional[FacialMaskOutputs] = None

    warnings_and_errors: List[str] = field(default_factory=list)


class PipelineController:
    """
    Central backend controller connecting the PySide6 GUI to all processing modules.
    """

    def __init__(self, settings_path: str | Path = "config/settings.yaml") -> None:
        """
        Initialize controller, load application settings, and probe hardware.

        Args:
            settings_path: Path to `config/settings.yaml`.
        """
        self.settings = self._load_settings(settings_path)
        hw_cfg = self.settings.get("hardware", {})
        self.device_manager = DeviceManager(
            default_device=hw_cfg.get("default_device", "cpu")
        )

        mp_cfg = self.settings.get("mediapipe", {})
        self.landmarker_service = FaceLandmarkerService(
            min_face_detection_confidence=float(
                mp_cfg.get("min_face_detection_confidence", 0.5)
            ),
            min_face_presence_confidence=float(
                mp_cfg.get("min_face_presence_confidence", 0.5)
            ),
        )

        fsrst_cfg = self.settings.get("fsrst", {})
        self.state = PipelineState(
            fsrst_config_path=fsrst_cfg.get(
                "default_config_path", "external/FSRST/configs/sr.yaml"
            ),
            mediapipe_model_path=mp_cfg.get(
                "default_model_asset", "assets/models/face_landmarker.task"
            ),
        )

        # Load the default FSRST config if present.
        if Path(self.state.fsrst_config_path).exists():
            try:
                self.state.fsrst_config = load_fsrst_config(self.state.fsrst_config_path)
            except Exception as exc:
                self.record_message(f"Warning: Could not load default FSRST config: {exc}")

    @staticmethod
    def _load_settings(settings_path: str | Path) -> dict:
        """Load application settings YAML, returning an empty dict if missing."""
        path = Path(settings_path)
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def record_message(self, message: str) -> None:
        """Append a warning or error message to the session diagnostics list."""
        self.state.warnings_and_errors.append(message)

    # ------------------------------------------------------------------
    # Image & ROI Management
    # ------------------------------------------------------------------
    def load_target_image(self, file_path: str | Path) -> LoadedImage:
        """Load and validate a still Target Image, clearing stale target ROIs/results."""
        io_cfg = self.settings.get("image_io", {})
        loaded = load_image(
            file_path,
            min_width=int(io_cfg.get("min_image_width", 32)),
            min_height=int(io_cfg.get("min_image_height", 32)),
            label="Target Image",
        )
        self.state.target_image = loaded
        self.state.target_roi = None
        self.state.target_crop_rgb = None
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        self.state.bicubic_baseline_result = None
        self.state.landmark_result = None
        self.state.mask_outputs = None
        return loaded

    def set_target_roi(self, roi: Tuple[int, int, int, int]) -> np.ndarray:
        """Validate and extract the Target facial ROI crop."""
        if self.state.target_image is None:
            raise ImageValidationError("Load a Target Image before selecting an ROI.")
        io_cfg = self.settings.get("image_io", {})
        crop = extract_roi(
            self.state.target_image.image_rgb,
            roi,
            min_width=int(io_cfg.get("min_roi_width", 16)),
            min_height=int(io_cfg.get("min_roi_height", 16)),
        )
        self.state.target_roi = roi
        self.state.target_crop_rgb = crop
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        self.state.bicubic_baseline_result = None
        return crop

    def clear_target_roi(self) -> None:
        """Clear the current Target ROI selection."""
        self.state.target_roi = None
        self.state.target_crop_rgb = None
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        self.state.bicubic_baseline_result = None

    def set_reference_images(self, file_paths: List[str | Path]) -> List[ReferenceEntry]:
        """Replace the reference image list with newly loaded still images."""
        io_cfg = self.settings.get("image_io", {})
        entries: List[ReferenceEntry] = []
        for idx, path in enumerate(file_paths, start=1):
            loaded = load_image(
                path,
                min_width=int(io_cfg.get("min_image_width", 32)),
                min_height=int(io_cfg.get("min_image_height", 32)),
                label=f"Reference Image {idx}",
            )
            entries.append(ReferenceEntry(image=loaded))
        self.state.references = entries
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        return entries

    def add_reference_images(self, file_paths: List[str | Path]) -> List[ReferenceEntry]:
        """Append additional Reference Images to the current list."""
        io_cfg = self.settings.get("image_io", {})
        start_idx = len(self.state.references) + 1
        for offset, path in enumerate(file_paths):
            loaded = load_image(
                path,
                min_width=int(io_cfg.get("min_image_width", 32)),
                min_height=int(io_cfg.get("min_image_height", 32)),
                label=f"Reference Image {start_idx + offset}",
            )
            self.state.references.append(ReferenceEntry(image=loaded))
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        return self.state.references

    def set_reference_roi(
        self, index: int, roi: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Validate and extract a facial ROI crop for a specific Reference Image."""
        if index < 0 or index >= len(self.state.references):
            raise ROIValidationError(f"Invalid reference index: {index}.")
        entry = self.state.references[index]
        io_cfg = self.settings.get("image_io", {})
        crop = extract_roi(
            entry.image.image_rgb,
            roi,
            min_width=int(io_cfg.get("min_roi_width", 16)),
            min_height=int(io_cfg.get("min_roi_height", 16)),
        )
        entry.roi = roi
        entry.crop_rgb = crop
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        return crop

    def clear_reference_roi(self, index: int) -> None:
        """Clear the ROI selection for a specific Reference Image."""
        if 0 <= index < len(self.state.references):
            self.state.references[index].roi = None
            self.state.references[index].crop_rgb = None
            self.state.preprocessed_inputs = None
            self.state.fsrst_result = None

    def reset_all_inputs(self) -> None:
        """Reset all loaded images, ROIs, confirmation, and downstream results."""
        self.state.target_image = None
        self.state.target_roi = None
        self.state.target_crop_rgb = None
        self.state.references.clear()
        self.state.subject_confirmed = False
        self.state.preprocessed_inputs = None
        self.state.fsrst_result = None
        self.state.bicubic_baseline_result = None
        self.state.landmark_result = None
        self.state.mask_outputs = None

    # ------------------------------------------------------------------
    # Device, Config & Checkpoint Management
    # ------------------------------------------------------------------
    def select_device(self, device_choice: str) -> str:
        """
        Update the active compute device ('cpu', 'cuda', or 'auto').

        If a model is already loaded on a different device, clear the cached
        model reference so it is cleanly moved/reloaded on the next run.
        """
        dev = self.device_manager.select_device(device_choice)
        if (
            self.state.loaded_fsrst_model is not None
            and self.state.loaded_fsrst_model.device != dev
        ):
            self.state.loaded_fsrst_model = self.state.loaded_fsrst_model
            self.state.loaded_fsrst_model.model.to(dev)
            self.state.loaded_fsrst_model.device = dev
        return str(dev)

    def get_hardware_diagnostics(self) -> HardwareDiagnostics:
        """Return live hardware and software diagnostics."""
        return self.device_manager.get_diagnostics()

    def set_fsrst_config(self, config_path: str | Path) -> FSRSTConfig:
        """Load and validate an FSRST YAML configuration file."""
        cfg = load_fsrst_config(config_path)
        self.state.fsrst_config_path = str(config_path)
        self.state.fsrst_config = cfg
        self.state.loaded_fsrst_model = None
        return cfg

    def load_checkpoint(self, checkpoint_path: str | Path) -> LoadedFSRSTModel:
        """Load and validate an FSRST checkpoint onto the currently selected device."""
        if self.state.fsrst_config is None:
            self.state.fsrst_config = load_fsrst_config(self.state.fsrst_config_path)
        device = self.device_manager.get_torch_device()
        loaded = load_fsrst_checkpoint(
            checkpoint_path=checkpoint_path,
            config=self.state.fsrst_config,
            device=device,
        )
        self.state.checkpoint_path = str(checkpoint_path)
        self.state.loaded_fsrst_model = loaded
        return loaded

    def get_fsrst_readiness(self) -> Tuple[bool, str]:
        """
        Check whether all prerequisites for running FSRST inference are satisfied.

        Returns:
            `(is_ready, human_readable_reason)`
        """
        if self.state.target_image is None or self.state.target_crop_rgb is None:
            return False, "Load a Target Image and select its facial ROI in Tab 1."

        needed_refs = 3 if self.state.reference_mode == "three_ref" else 1
        if len(self.state.references) != needed_refs:
            return (
                False,
                f"Selected mode requires exactly {needed_refs} Reference Image(s) "
                f"(currently {len(self.state.references)} loaded).",
            )

        missing_rois = [
            str(i + 1)
            for i, ref in enumerate(self.state.references)
            if ref.crop_rgb is None
        ]
        if missing_rois:
            return (
                False,
                f"Select facial ROI(s) for Reference Image(s): {', '.join(missing_rois)}.",
            )

        if not self.state.subject_confirmed:
            return (
                False,
                "Confirm in Tab 1 that the target and reference images show the same subject.",
            )

        if self.state.loaded_fsrst_model is None:
            return (
                False,
                "Select and load a valid FSRST pretrained checkpoint (.pth) first.",
            )

        return True, "Ready to run FSRST inference."

    # ------------------------------------------------------------------
    # Processing Execution
    # ------------------------------------------------------------------
    def run_fsrst_pipeline(self) -> FSRSTInferenceResult:
        """
        Validate readiness, preprocess ROIs, and execute FSRST inference.

        Designed to be called inside a background `QThread` worker so the GUI
        remains responsive.
        """
        ready, reason = self.get_fsrst_readiness()
        if not ready:
            raise CheckpointError(reason)

        cfg = self.state.loaded_fsrst_model.config
        ref_crops = [
            ref.crop_rgb for ref in self.state.references if ref.crop_rgb is not None
        ]

        preprocessed = preprocess_fsrst_inputs(
            target_roi_rgb=self.state.target_crop_rgb,
            reference_rois_rgb=ref_crops,
            reference_mode=self.state.reference_mode,
            lr_size=cfg.lr,
            hr_size=cfg.hr_size,
        )
        self.state.preprocessed_inputs = preprocessed

        result = run_fsrst_inference(
            loaded_model=self.state.loaded_fsrst_model,
            inputs=preprocessed,
        )
        self.state.fsrst_result = result
        return result

    def run_bicubic_baseline_pipeline(self) -> BicubicBaselineResult:
        """
        Run the non-learned bicubic baseline on the Target ROI (no checkpoint needed).

        Explicitly labeled as a baseline and never as FSRST output.
        """
        if self.state.target_image is None or self.state.target_crop_rgb is None:
            raise ImageValidationError(
                "Load a Target Image and select its facial ROI in Tab 1 first."
            )
        cfg = self.state.fsrst_config
        lr_size = cfg.lr if cfg else 32
        hr_size = cfg.hr_size if cfg else 128

        result = run_bicubic_baseline(
            target_roi_rgb=self.state.target_crop_rgb,
            lr_size=lr_size,
            hr_size=hr_size,
        )
        self.state.bicubic_baseline_result = result
        return result

    def run_mediapipe_detection(
        self,
        model_asset_path: Optional[str | Path] = None,
        use_target_roi: bool = False,
        expansion_px: int = 0,
        feather_radius: int = 15,
        overlay_opacity: float = 0.45,
    ) -> Tuple[FaceLandmarkResult, Optional[FacialMaskOutputs]]:
        """
        Run MediaPipe Face Landmarker on the Target Image (or its ROI) and
        generate facial boundary masks if a face is detected.
        """
        if self.state.target_image is None:
            raise ImageValidationError("Load a Target Image in Tab 1 first.")

        if model_asset_path is not None:
            self.state.mediapipe_model_path = str(model_asset_path)

        roi_to_use = self.state.target_roi if use_target_roi else None
        if use_target_roi and roi_to_use is None:
            raise ROIValidationError(
                "Target ROI mode was selected, but no Target ROI has been drawn yet."
            )

        landmark_res = self.landmarker_service.detect_landmarks(
            target_image_rgb=self.state.target_image.image_rgb,
            model_asset_path=self.state.mediapipe_model_path,
            roi=roi_to_use,
        )
        self.state.landmark_result = landmark_res

        if not landmark_res.face_detected:
            self.state.mask_outputs = None
            return landmark_res, None

        masks = generate_facial_masks(
            target_image_rgb=self.state.target_image.image_rgb,
            landmark_result=landmark_res,
            expansion_px=expansion_px,
            feather_radius=feather_radius,
            overlay_opacity=overlay_opacity,
        )
        self.state.mask_outputs = masks
        return landmark_res, masks

    def update_mask_parameters(
        self,
        expansion_px: int,
        feather_radius: int,
        overlay_opacity: float,
    ) -> FacialMaskOutputs:
        """Re-generate masks from existing landmarks when slider parameters change."""
        if self.state.target_image is None or self.state.landmark_result is None:
            raise MediaPipeError("Run MediaPipe Face Landmarker before adjusting masks.")

        masks = generate_facial_masks(
            target_image_rgb=self.state.target_image.image_rgb,
            landmark_result=self.state.landmark_result,
            expansion_px=expansion_px,
            feather_radius=feather_radius,
            overlay_opacity=overlay_opacity,
        )
        self.state.mask_outputs = masks
        return masks

    def save_output_image(self, image_array: np.ndarray, output_path: str | Path) -> Path:
        """Manually save a user-selected result image to disk."""
        return save_image(image_array, output_path)
