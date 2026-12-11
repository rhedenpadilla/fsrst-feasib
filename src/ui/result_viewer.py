"""
Module: result_viewer.py

Purpose:
    Provides the Tab 4 Results and Diagnostics panel, displaying all visual
    outputs, execution metrics, hardware diagnostics, and manual save controls.

Main responsibilities:
    - Display Original Target Image, Target Crop, Reference Crop(s),
      FSRST-Enhanced Crop, Facial Landmarks, Binary Mask, and Mask Overlay.
    - Show processing durations, input/output dimensions, active compute
      device, checkpoint status, and session errors/warnings.
    - Provide manual "Save..." buttons for each generated output (never
      auto-saving original facial images).

Important classes:
    - ResultViewerWidget: `QWidget` hosting the visual grid, diagnostics table,
      and manual save buttons.

Used by:
    - `src/ui/main_window.py` (Tab 4)

Inputs / Outputs:
    - Input: `PipelineController` state and `HardwareDiagnostics`.
    - Output: Rendered visual previews and user-triggered file save dialogs.
"""

from pathlib import Path
from typing import Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.core.device_manager import HardwareDiagnostics
from src.core.pipeline_controller import PipelineController
from src.ui.image_viewer import ImageViewerWidget


class ResultViewerWidget(QWidget):
    """
    Tab 4 widget displaying all pipeline results, diagnostics, and manual save controls.
    """

    def __init__(self, controller: PipelineController, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._build_ui()

    def _build_ui(self) -> None:
        """Construct the scrollable results grid and diagnostics panel."""
        outer_layout = QVBoxLayout(self)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        main_layout = QVBoxLayout(container)

        # --- Visual Comparison Grid ---
        visuals_group = QGroupBox("Visual Results Comparison (Still Images Only)")
        grid = QGridLayout(visuals_group)

        self.viewer_orig_target = ImageViewerWidget("No Target Image", min_height=150)
        self.viewer_target_crop = ImageViewerWidget("No Target ROI Crop", min_height=150)
        self.viewer_ref_crop_1 = ImageViewerWidget("No Ref 1 Crop", min_height=150)
        self.viewer_ref_crop_2 = ImageViewerWidget("No Ref 2 Crop", min_height=150)
        self.viewer_ref_crop_3 = ImageViewerWidget("No Ref 3 Crop", min_height=150)
        self.viewer_enhanced = ImageViewerWidget("FSRST not run yet", min_height=150)
        self.viewer_bicubic = ImageViewerWidget("Bicubic Baseline not run yet", min_height=150)
        self.viewer_landmarks = ImageViewerWidget("MediaPipe not run yet", min_height=150)
        self.viewer_binary_mask = ImageViewerWidget("No Binary Mask", min_height=150)
        self.viewer_mask_overlay = ImageViewerWidget("No Mask Overlay", min_height=150)

        grid.addWidget(QLabel("1. Original Target Image"), 0, 0)
        grid.addWidget(self.viewer_orig_target, 1, 0)

        grid.addWidget(QLabel("2. Original Target Facial Crop"), 0, 1)
        grid.addWidget(self.viewer_target_crop, 1, 1)

        grid.addWidget(QLabel("3. FSRST-Enhanced Facial Crop"), 0, 2)
        grid.addWidget(self.viewer_enhanced, 1, 2)

        grid.addWidget(QLabel("4. Reference Facial Crop 1"), 2, 0)
        grid.addWidget(self.viewer_ref_crop_1, 3, 0)

        grid.addWidget(QLabel("5. Reference Facial Crop 2"), 2, 1)
        grid.addWidget(self.viewer_ref_crop_2, 3, 1)

        grid.addWidget(QLabel("6. Reference Facial Crop 3"), 2, 2)
        grid.addWidget(self.viewer_ref_crop_3, 3, 2)

        grid.addWidget(QLabel("7. Facial Landmarks & Face Oval"), 4, 0)
        grid.addWidget(self.viewer_landmarks, 5, 0)

        grid.addWidget(QLabel("8. Landmark-Derived Binary Mask"), 4, 1)
        grid.addWidget(self.viewer_binary_mask, 5, 1)

        grid.addWidget(QLabel("9. Facial Mask Overlay"), 4, 2)
        grid.addWidget(self.viewer_mask_overlay, 5, 2)

        grid.addWidget(QLabel("10. Bicubic Baseline (NOT FSRST)"), 6, 0)
        grid.addWidget(self.viewer_bicubic, 7, 0)

        main_layout.addWidget(visuals_group)

        # --- Manual Save Controls ---
        save_group = QGroupBox("Manual Save Results (Original images are never auto-saved)")
        save_layout = QHBoxLayout(save_group)

        self.btn_save_enhanced = QPushButton("Save FSRST Enhanced Face...")
        self.btn_save_bicubic = QPushButton("Save Bicubic Baseline...")
        self.btn_save_landmarks = QPushButton("Save Landmark Visualization...")
        self.btn_save_binary_mask = QPushButton("Save Binary Mask...")
        self.btn_save_feathered_mask = QPushButton("Save Feathered Mask...")
        self.btn_save_overlay = QPushButton("Save Mask Overlay...")

        self.btn_save_enhanced.clicked.connect(
            lambda: self._save_array(
                self.controller.state.fsrst_result.enhanced_face_rgb
                if self.controller.state.fsrst_result
                else None,
                "fsrst_enhanced_face.png",
            )
        )
        self.btn_save_bicubic.clicked.connect(
            lambda: self._save_array(
                self.controller.state.bicubic_baseline_result.baseline_face_rgb
                if self.controller.state.bicubic_baseline_result
                else None,
                "bicubic_baseline_face.png",
            )
        )
        self.btn_save_landmarks.clicked.connect(
            lambda: self._save_array(
                self.controller.state.mask_outputs.landmark_visualization_rgb
                if self.controller.state.mask_outputs
                else None,
                "mediapipe_landmarks.png",
            )
        )
        self.btn_save_binary_mask.clicked.connect(
            lambda: self._save_array(
                self.controller.state.mask_outputs.binary_mask
                if self.controller.state.mask_outputs
                else None,
                "binary_face_mask.png",
            )
        )
        self.btn_save_feathered_mask.clicked.connect(
            lambda: self._save_array(
                self.controller.state.mask_outputs.feathered_mask
                if self.controller.state.mask_outputs
                else None,
                "feathered_face_mask.png",
            )
        )
        self.btn_save_overlay.clicked.connect(
            lambda: self._save_array(
                self.controller.state.mask_outputs.mask_overlay_rgb
                if self.controller.state.mask_outputs
                else None,
                "face_mask_overlay.png",
            )
        )

        for btn in (
            self.btn_save_enhanced,
            self.btn_save_bicubic,
            self.btn_save_landmarks,
            self.btn_save_binary_mask,
            self.btn_save_feathered_mask,
            self.btn_save_overlay,
        ):
            save_layout.addWidget(btn)

        main_layout.addWidget(save_group)

        # --- Diagnostics & Metrics ---
        diag_group = QGroupBox("Processing Metrics & Hardware Diagnostics")
        diag_layout = QVBoxLayout(diag_group)
        self.diagnostics_text = QTextEdit()
        self.diagnostics_text.setReadOnly(True)
        self.diagnostics_text.setMinimumHeight(210)
        diag_layout.addWidget(self.diagnostics_text)
        main_layout.addWidget(diag_group)

        scroll.setWidget(container)
        outer_layout.addWidget(scroll)

    def _save_array(self, array: Optional[np.ndarray], default_name: str) -> None:
        """Open a Save File dialog and manually write the chosen result to disk."""
        if array is None:
            QMessageBox.information(
                self, "Nothing to Save", "This result has not been generated yet."
            )
            return

        default_dir = Path("outputs")
        default_dir.mkdir(parents=True, exist_ok=True)
        dest_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Result Image",
            str(default_dir / default_name),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;BMP Image (*.bmp)",
        )
        if not dest_path:
            return
        try:
            saved = self.controller.save_output_image(array, dest_path)
            QMessageBox.information(
                self, "Saved", f"Image saved successfully to:\n{saved}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", str(exc))

    def refresh(self) -> None:
        """Synchronize all previews, button states, and diagnostic text."""
        st = self.controller.state

        self.viewer_orig_target.set_image(
            st.target_image.image_rgb if st.target_image else None
        )
        self.viewer_target_crop.set_image(st.target_crop_rgb)

        ref_viewers = [
            self.viewer_ref_crop_1,
            self.viewer_ref_crop_2,
            self.viewer_ref_crop_3,
        ]
        for idx, viewer in enumerate(ref_viewers):
            if idx < len(st.references) and st.references[idx].crop_rgb is not None:
                viewer.set_image(st.references[idx].crop_rgb)
            else:
                viewer.clear_image()

        if st.fsrst_result is not None:
            self.viewer_enhanced.set_image(st.fsrst_result.enhanced_face_rgb)
            self.btn_save_enhanced.setEnabled(True)
        else:
            self.viewer_enhanced.clear_image()
            self.btn_save_enhanced.setEnabled(False)

        if st.bicubic_baseline_result is not None:
            self.viewer_bicubic.set_image(st.bicubic_baseline_result.baseline_face_rgb)
            self.btn_save_bicubic.setEnabled(True)
        else:
            self.viewer_bicubic.clear_image()
            self.btn_save_bicubic.setEnabled(False)

        if st.mask_outputs is not None:
            self.viewer_landmarks.set_image(st.mask_outputs.landmark_visualization_rgb)
            self.viewer_binary_mask.set_image(st.mask_outputs.binary_mask)
            self.viewer_mask_overlay.set_image(st.mask_outputs.mask_overlay_rgb)
            self.btn_save_landmarks.setEnabled(True)
            self.btn_save_binary_mask.setEnabled(True)
            self.btn_save_feathered_mask.setEnabled(True)
            self.btn_save_overlay.setEnabled(True)
        else:
            self.viewer_landmarks.clear_image()
            self.viewer_binary_mask.clear_image()
            self.viewer_mask_overlay.clear_image()
            self.btn_save_landmarks.setEnabled(False)
            self.btn_save_binary_mask.setEnabled(False)
            self.btn_save_feathered_mask.setEnabled(False)
            self.btn_save_overlay.setEnabled(False)

        diag: HardwareDiagnostics = self.controller.get_hardware_diagnostics()
        lines = [
            "=== HARDWARE & ENVIRONMENT DIAGNOSTICS ===",
            f"Processor: {diag.processor}",
            f"System RAM: {diag.available_ram_gb} GB free / {diag.total_ram_gb} GB total"
            if diag.total_ram_gb is not None
            else "System RAM: Not detectable",
            f"PyTorch Version: {diag.pytorch_version}",
            f"CUDA Available in PyTorch: {diag.cuda_available_in_pytorch}",
            f"CUDA Runtime Version: {diag.cuda_runtime_version or 'N/A'}",
            f"NVIDIA GPU: {diag.gpu_name or 'None detected'}",
            f"GPU Compute Capability: {diag.gpu_compute_capability or 'N/A'}",
            f"GPU VRAM: {diag.gpu_free_memory_mb} MB free / {diag.gpu_total_memory_mb} MB total"
            if diag.gpu_total_memory_mb is not None
            else "GPU VRAM: N/A",
            f"CUDA Compatibility Status: {diag.cuda_status_message}",
            f"MediaPipe Version: {diag.mediapipe_version}",
            f"OpenCV Version: {diag.opencv_version}",
            f"Selected Processing Device: {diag.selected_device.upper()}",
            "",
            "=== FSRST STATUS ===",
            f"Checkpoint Status: {st.loaded_fsrst_model.checkpoint_path.name if st.loaded_fsrst_model else 'Not loaded (FSRST inference blocked)'}",
            f"Reference Mode: {st.reference_mode}",
        ]
        if st.fsrst_result is not None:
            lines.extend(
                [
                    f"FSRST Inference Duration: {st.fsrst_result.duration_seconds:.3f} s",
                    f"FSRST Input Dimensions: {st.fsrst_result.input_dimensions[0]}x{st.fsrst_result.input_dimensions[1]}",
                    f"FSRST Output Dimensions: {st.fsrst_result.output_dimensions[0]}x{st.fsrst_result.output_dimensions[1]}",
                    f"FSRST Actual Device Used: {st.fsrst_result.device_used}",
                ]
            )
        lines.append("")
        lines.append("=== MEDIAPIPE STATUS ===")
        if st.landmark_result is not None:
            if st.landmark_result.face_detected:
                lines.append(
                    f"Landmarks Detected: {len(st.landmark_result.landmarks_px)} points "
                    f"({len(st.landmark_result.face_oval_polygon_px)} face-oval vertices)"
                )
            else:
                lines.append("MediaPipe Result: No face detected.")
        else:
            lines.append("MediaPipe Result: Not run yet.")

        if st.warnings_and_errors:
            lines.append("")
            lines.append("=== WARNINGS & ERRORS ===")
            for msg in st.warnings_and_errors[-10:]:
                lines.append(f"- {msg}")

        self.diagnostics_text.setPlainText("\n".join(lines))
