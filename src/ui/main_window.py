"""
Module: main_window.py

Purpose:
    Defines the main PySide6 desktop application window (`MainWindow`) with
    five structured tabs for still-image facial enhancement testing.

Main responsibilities:
    - Host Tab 1 (Image Input & ROI Selection), Tab 2 (FSRST Processing),
      Tab 3 (MediaPipe Landmark & Mask Generation), Tab 4 (Results & Diagnostics),
      and Tab 5 (Help & Application Information).
    - Connect GUI controls to `PipelineController` methods.
    - Run heavy backend tasks (checkpoint loading, FSRST inference, MediaPipe
      detection) in background `TaskWorker` QThreads so the UI stays responsive.
    - Keep all tabs synchronized as inputs, ROIs, devices, or results change.

Important classes:
    - MainWindow: `QMainWindow` subclass implementing the complete 5-tab GUI.

Used by:
    - `app.py`

Inputs / Outputs:
    - Input: User file selections, ROI drags, parameter adjustments, and button clicks.
    - Output: Live image previews, diagnostic readouts, and user-saved outputs.
"""

from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.pipeline_controller import PipelineController
from src.ui.help_window import HelpTabWidget
from src.ui.image_viewer import ImageViewerWidget
from src.ui.result_viewer import ResultViewerWidget
from src.ui.roi_selector import ROISelectorWidget
from src.ui.workers import TaskWorker
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

IMAGE_FILE_FILTER = "Still Images (*.jpg *.jpeg *.png *.bmp)"


class MainWindow(QMainWindow):
    """
    Main desktop window for the FSRST + MediaPipe still-image research prototype.
    """

    def __init__(self, controller: PipelineController, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._active_workers: List[TaskWorker] = []

        self.setWindowTitle(
            "FSRST & MediaPipe Facial Enhancement Prototype (Still Images Only)"
        )
        self.resize(1240, 820)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_tab1_inputs()
        self._build_tab2_fsrst()
        self._build_tab3_mediapipe()
        self.result_viewer = ResultViewerWidget(self.controller)
        self.help_tab = HelpTabWidget(self.controller)

        self.tabs.addTab(self.tab1, "1. Image Input & ROI")
        self.tabs.addTab(self.tab2, "2. FSRST Processing")
        self.tabs.addTab(self.tab3, "3. MediaPipe & Masks")
        self.tabs.addTab(self.result_viewer, "4. Results & Diagnostics")
        self.tabs.addTab(self.help_tab, "5. Help & Info")

        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._refresh_all_ui()

    # ==================================================================
    # TAB 1: IMAGE INPUT AND ROI SELECTION
    # ==================================================================
    def _build_tab1_inputs(self) -> None:
        self.tab1 = QWidget()
        layout = QVBoxLayout(self.tab1)

        # Top control bar
        top_bar = QHBoxLayout()
        self.btn_load_target = QPushButton("Load Target Image (Main Camera Sample)...")
        self.btn_load_refs = QPushButton("Load Reference Image(s)...")
        self.btn_add_refs = QPushButton("Add Reference Image(s)...")
        self.btn_reset_all = QPushButton("Reset All")

        self.btn_load_target.clicked.connect(self._on_load_target)
        self.btn_load_refs.clicked.connect(self._on_load_references)
        self.btn_add_refs.clicked.connect(self._on_add_references)
        self.btn_reset_all.clicked.connect(self._on_reset_all)

        top_bar.addWidget(self.btn_load_target)
        top_bar.addWidget(self.btn_load_refs)
        top_bar.addWidget(self.btn_add_refs)
        top_bar.addStretch()
        top_bar.addWidget(self.btn_reset_all)
        layout.addLayout(top_bar)

        # Main splitter: Left = Target Image & ROI, Right = Reference Images & ROI
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Target Panel ---
        target_box = QGroupBox("Target Image (Main Camera Sample) — Drag to Select Facial ROI")
        target_layout = QVBoxLayout(target_box)
        self.target_info_label = QLabel("No Target Image loaded.")
        self.target_info_label.setWordWrap(True)
        self.target_roi_selector = ROISelectorWidget("Load a Target Image, then drag a box around the face")
        self.target_roi_selector.roi_selected.connect(self._on_target_roi_selected)
        self.target_roi_selector.roi_error.connect(
            lambda msg: QMessageBox.warning(self, "Invalid Target ROI", msg)
        )

        target_crop_row = QHBoxLayout()
        self.target_crop_viewer = ImageViewerWidget("Target ROI Crop Preview", min_height=110)
        self.target_roi_label = QLabel("Target ROI: Not selected")
        self.btn_clear_target_roi = QPushButton("Clear Target ROI")
        self.btn_clear_target_roi.clicked.connect(self._on_clear_target_roi)

        target_crop_meta = QVBoxLayout()
        target_crop_meta.addWidget(self.target_roi_label)
        target_crop_meta.addWidget(self.btn_clear_target_roi)
        target_crop_meta.addStretch()
        target_crop_row.addWidget(self.target_crop_viewer, stretch=1)
        target_crop_row.addLayout(target_crop_meta, stretch=1)

        target_layout.addWidget(self.target_info_label)
        target_layout.addWidget(self.target_roi_selector, stretch=3)
        target_layout.addLayout(target_crop_row, stretch=1)

        # --- Reference Panel ---
        ref_box = QGroupBox("Reference Image(s) (Reference Camera Sample) — Drag to Select Facial ROI")
        ref_layout = QVBoxLayout(ref_box)

        ref_select_row = QHBoxLayout()
        ref_select_row.addWidget(QLabel("Active Reference:"))
        self.ref_combo = QComboBox()
        self.ref_combo.currentIndexChanged.connect(self._on_active_ref_changed)
        ref_select_row.addWidget(self.ref_combo, stretch=1)

        self.ref_info_label = QLabel("No Reference Images loaded.")
        self.ref_info_label.setWordWrap(True)
        self.ref_roi_selector = ROISelectorWidget("Load Reference Image(s), then drag a box around the face")
        self.ref_roi_selector.roi_selected.connect(self._on_ref_roi_selected)
        self.ref_roi_selector.roi_error.connect(
            lambda msg: QMessageBox.warning(self, "Invalid Reference ROI", msg)
        )

        ref_crop_row = QHBoxLayout()
        self.ref_crop_viewer = ImageViewerWidget("Active Ref ROI Crop Preview", min_height=110)
        self.ref_roi_label = QLabel("Reference ROI: Not selected")
        self.btn_clear_ref_roi = QPushButton("Clear Ref ROI")
        self.btn_clear_ref_roi.clicked.connect(self._on_clear_ref_roi)

        ref_crop_meta = QVBoxLayout()
        ref_crop_meta.addWidget(self.ref_roi_label)
        ref_crop_meta.addWidget(self.btn_clear_ref_roi)
        ref_crop_meta.addStretch()
        ref_crop_row.addWidget(self.ref_crop_viewer, stretch=1)
        ref_crop_row.addLayout(ref_crop_meta, stretch=1)

        ref_layout.addLayout(ref_select_row)
        ref_layout.addWidget(self.ref_info_label)
        ref_layout.addWidget(self.ref_roi_selector, stretch=3)
        ref_layout.addLayout(ref_crop_row, stretch=1)

        splitter.addWidget(target_box)
        splitter.addWidget(ref_box)
        layout.addWidget(splitter, stretch=1)

        # Subject confirmation checkbox
        self.chk_same_subject = QCheckBox(
            "I confirm that the selected Target Image and Reference Image(s) represent the same subject."
        )
        self.chk_same_subject.stateChanged.connect(self._on_subject_confirm_changed)
        layout.addWidget(self.chk_same_subject)

    # ==================================================================
    # TAB 2: FSRST PROCESSING
    # ==================================================================
    def _build_tab2_fsrst(self) -> None:
        self.tab2 = QWidget()
        outer = QVBoxLayout(self.tab2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)

        # --- Model, Config, Mode & Device Controls ---
        cfg_group = QGroupBox("FSRST Configuration, Checkpoint & Compute Device")
        cfg_grid = QGridLayout(cfg_group)

        # Config YAML
        cfg_grid.addWidget(QLabel("FSRST Config (.yaml):"), 0, 0)
        self.txt_fsrst_config = QLineEdit(self.controller.state.fsrst_config_path)
        self.txt_fsrst_config.setReadOnly(True)
        self.btn_browse_config = QPushButton("Browse Config...")
        self.btn_browse_config.clicked.connect(self._on_browse_fsrst_config)
        cfg_grid.addWidget(self.txt_fsrst_config, 0, 1)
        cfg_grid.addWidget(self.btn_browse_config, 0, 2)

        # Checkpoint
        cfg_grid.addWidget(QLabel("FSRST Checkpoint (.pth):"), 1, 0)
        self.txt_checkpoint = QLineEdit()
        self.txt_checkpoint.setPlaceholderText("Select a pretrained FSRST .pth checkpoint...")
        self.txt_checkpoint.setReadOnly(True)
        self.btn_browse_ckpt = QPushButton("Browse Checkpoint...")
        self.btn_browse_ckpt.clicked.connect(self._on_browse_checkpoint)
        cfg_grid.addWidget(self.txt_checkpoint, 1, 1)
        cfg_grid.addWidget(self.btn_browse_ckpt, 1, 2)

        self.lbl_ckpt_status = QLabel("Checkpoint Status: Not loaded (FSRST inference disabled).")
        self.lbl_ckpt_status.setWordWrap(True)
        cfg_grid.addWidget(self.lbl_ckpt_status, 2, 1, 1, 2)

        # Reference Mode
        cfg_grid.addWidget(QLabel("Reference Mode:"), 3, 0)
        mode_row = QHBoxLayout()
        self.radio_three_ref = QRadioButton("Official Three-Reference Mode (3 refs)")
        self.radio_one_ref = QRadioButton("Single-Reference Mode [EXPERIMENTAL] (1 ref)")
        self.radio_three_ref.setChecked(True)
        self.radio_three_ref.toggled.connect(self._on_ref_mode_changed)
        mode_row.addWidget(self.radio_three_ref)
        mode_row.addWidget(self.radio_one_ref)
        cfg_grid.addLayout(mode_row, 3, 1, 1, 2)

        # Device Selection
        cfg_grid.addWidget(QLabel("Processing Device:"), 4, 0)
        dev_row = QHBoxLayout()
        self.combo_device = QComboBox()
        self.combo_device.addItem("CPU (Safe Default)", "cpu")
        if self.controller.device_manager.is_cuda_compatible:
            self.combo_device.addItem("NVIDIA CUDA (MX330)", "cuda")
        self.combo_device.addItem("Automatic (CUDA if compatible, else CPU)", "auto")
        self.combo_device.currentIndexChanged.connect(self._on_device_changed)
        dev_row.addWidget(self.combo_device)
        cfg_grid.addLayout(dev_row, 4, 1, 1, 2)

        self.lbl_hw_status = QLabel()
        self.lbl_hw_status.setWordWrap(True)
        cfg_grid.addWidget(self.lbl_hw_status, 5, 1, 1, 2)

        layout.addWidget(cfg_group)

        # --- ROI Previews & Preprocessing Info ---
        preview_group = QGroupBox("Selected Facial ROIs & Preprocessing Summary")
        prev_layout = QVBoxLayout(preview_group)
        roi_grid = QGridLayout()
        self.tab2_target_preview = ImageViewerWidget("No Target ROI", min_height=130)
        self.tab2_ref1_preview = ImageViewerWidget("Ref 1 ROI", min_height=130)
        self.tab2_ref2_preview = ImageViewerWidget("Ref 2 ROI", min_height=130)
        self.tab2_ref3_preview = ImageViewerWidget("Ref 3 ROI", min_height=130)
        self.tab2_enhanced_preview = ImageViewerWidget("FSRST Enhanced Output", min_height=130)
        self.tab2_bicubic_preview = ImageViewerWidget("Bicubic Baseline (NOT FSRST)", min_height=130)

        roi_grid.addWidget(QLabel("Target ROI"), 0, 0)
        roi_grid.addWidget(self.tab2_target_preview, 1, 0)
        roi_grid.addWidget(QLabel("Ref 1 ROI"), 0, 1)
        roi_grid.addWidget(self.tab2_ref1_preview, 1, 1)
        roi_grid.addWidget(QLabel("Ref 2 ROI"), 0, 2)
        roi_grid.addWidget(self.tab2_ref2_preview, 1, 2)
        roi_grid.addWidget(QLabel("Ref 3 ROI"), 0, 3)
        roi_grid.addWidget(self.tab2_ref3_preview, 1, 3)
        roi_grid.addWidget(QLabel("FSRST Output (128x128)"), 0, 4)
        roi_grid.addWidget(self.tab2_enhanced_preview, 1, 4)
        roi_grid.addWidget(QLabel("Bicubic Baseline (NOT FSRST)"), 0, 5)
        roi_grid.addWidget(self.tab2_bicubic_preview, 1, 5)

        prev_layout.addLayout(roi_grid)
        self.lbl_preprocess_info = QLabel("Preprocessing: Waiting for valid ROIs.")
        self.lbl_preprocess_info.setWordWrap(True)
        prev_layout.addWidget(self.lbl_preprocess_info)
        layout.addWidget(preview_group)

        # --- Run Controls & Status ---
        run_group = QGroupBox("FSRST Execution")
        run_layout = QVBoxLayout(run_group)
        btn_row = QHBoxLayout()
        self.btn_run_fsrst = QPushButton("Run FSRST Super-Resolution")
        self.btn_run_fsrst.clicked.connect(self._on_run_fsrst)
        self.btn_run_bicubic = QPushButton("Run Bicubic Baseline (4x, No Checkpoint)")
        self.btn_run_bicubic.clicked.connect(self._on_run_bicubic_baseline)
        self.progress_fsrst = QProgressBar()
        self.progress_fsrst.setRange(0, 1)
        btn_row.addWidget(self.btn_run_fsrst)
        btn_row.addWidget(self.btn_run_bicubic)
        btn_row.addWidget(self.progress_fsrst)
        run_layout.addLayout(btn_row)

        self.lbl_fsrst_readiness = QLabel()
        self.lbl_fsrst_readiness.setWordWrap(True)
        self.lbl_fsrst_metrics = QLabel("Duration: - | Input: - | Output: - | Device: -")
        run_layout.addWidget(self.lbl_fsrst_readiness)
        run_layout.addWidget(self.lbl_fsrst_metrics)
        layout.addWidget(run_group)

        scroll.setWidget(container)
        outer.addWidget(scroll)

    # ==================================================================
    # TAB 3: MEDIAPIPE LANDMARK AND MASK GENERATION
    # ==================================================================
    def _build_tab3_mediapipe(self) -> None:
        self.tab3 = QWidget()
        outer = QVBoxLayout(self.tab3)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)

        # --- Model Asset & Run Controls ---
        mp_group = QGroupBox("MediaPipe Face Landmarker Configuration")
        mp_grid = QGridLayout(mp_group)

        mp_grid.addWidget(QLabel("Model Asset (.task):"), 0, 0)
        self.txt_mp_asset = QLineEdit(self.controller.state.mediapipe_model_path)
        self.txt_mp_asset.setReadOnly(True)
        self.btn_browse_mp = QPushButton("Browse face_landmarker.task...")
        self.btn_browse_mp.clicked.connect(self._on_browse_mp_asset)
        mp_grid.addWidget(self.txt_mp_asset, 0, 1)
        mp_grid.addWidget(self.btn_browse_mp, 0, 2)

        self.lbl_mp_status = QLabel()
        self.lbl_mp_status.setWordWrap(True)
        mp_grid.addWidget(self.lbl_mp_status, 1, 1, 1, 2)

        self.chk_mp_use_roi = QCheckBox(
            "Run detection on Target ROI crop (maps landmarks back to full Target Image)"
        )
        mp_grid.addWidget(self.chk_mp_use_roi, 2, 1, 1, 2)

        run_row = QHBoxLayout()
        self.btn_run_mediapipe = QPushButton("Run MediaPipe Face Landmarker")
        self.btn_run_mediapipe.clicked.connect(self._on_run_mediapipe)
        self.progress_mp = QProgressBar()
        self.progress_mp.setRange(0, 1)
        run_row.addWidget(self.btn_run_mediapipe)
        run_row.addWidget(self.progress_mp)
        mp_grid.addLayout(run_row, 3, 0, 1, 3)

        self.lbl_mp_result_msg = QLabel("Status: Load a Target Image in Tab 1 to begin.")
        self.lbl_mp_result_msg.setWordWrap(True)
        mp_grid.addWidget(self.lbl_mp_result_msg, 4, 0, 1, 3)

        layout.addWidget(mp_group)

        # --- Previews ---
        vis_group = QGroupBox("Landmarks, Face-Oval Boundary, Binary Mask & Overlay")
        vis_grid = QGridLayout(vis_group)
        self.tab3_orig_viewer = ImageViewerWidget("Original Target Image", min_height=170)
        self.tab3_landmark_viewer = ImageViewerWidget("Landmarks & Face Oval", min_height=170)
        self.tab3_binary_viewer = ImageViewerWidget("Binary Boundary Mask", min_height=170)
        self.tab3_overlay_viewer = ImageViewerWidget("Mask Overlay", min_height=170)

        vis_grid.addWidget(QLabel("Original Target Image"), 0, 0)
        vis_grid.addWidget(self.tab3_orig_viewer, 1, 0)
        vis_grid.addWidget(QLabel("Facial Landmarks & Face Oval"), 0, 1)
        vis_grid.addWidget(self.tab3_landmark_viewer, 1, 1)
        vis_grid.addWidget(QLabel("Binary Mask (0 / 255)"), 2, 0)
        vis_grid.addWidget(self.tab3_binary_viewer, 3, 0)
        vis_grid.addWidget(QLabel("Mask Overlay on Target"), 2, 1)
        vis_grid.addWidget(self.tab3_overlay_viewer, 3, 1)
        layout.addWidget(vis_group)

        # --- Mask Controls & Save ---
        ctrl_group = QGroupBox("Geometric Mask Adjustments & Manual Save")
        ctrl_grid = QGridLayout(ctrl_group)

        self.slider_expansion = QSlider(Qt.Orientation.Horizontal)
        self.slider_expansion.setRange(-30, 30)
        self.slider_expansion.setValue(0)
        self.lbl_expansion_val = QLabel("0 px")

        self.slider_feather = QSlider(Qt.Orientation.Horizontal)
        self.slider_feather.setRange(0, 51)
        self.slider_feather.setValue(15)
        self.lbl_feather_val = QLabel("15 px")

        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(45)
        self.lbl_opacity_val = QLabel("45%")

        self.slider_expansion.valueChanged.connect(self._on_mask_slider_changed)
        self.slider_feather.valueChanged.connect(self._on_mask_slider_changed)
        self.slider_opacity.valueChanged.connect(self._on_mask_slider_changed)

        ctrl_grid.addWidget(QLabel("Expansion (+) / Erosion (-):"), 0, 0)
        ctrl_grid.addWidget(self.slider_expansion, 0, 1)
        ctrl_grid.addWidget(self.lbl_expansion_val, 0, 2)

        ctrl_grid.addWidget(QLabel("Feathering Radius (Gaussian):"), 1, 0)
        ctrl_grid.addWidget(self.slider_feather, 1, 1)
        ctrl_grid.addWidget(self.lbl_feather_val, 1, 2)

        ctrl_grid.addWidget(QLabel("Overlay Opacity:"), 2, 0)
        ctrl_grid.addWidget(self.slider_opacity, 2, 1)
        ctrl_grid.addWidget(self.lbl_opacity_val, 2, 2)

        save_row = QHBoxLayout()
        self.btn_save_binary_tab3 = QPushButton("Save Binary Mask...")
        self.btn_save_feathered_tab3 = QPushButton("Save Feathered Mask...")
        self.btn_save_overlay_tab3 = QPushButton("Save Mask Overlay...")
        self.btn_save_binary_tab3.clicked.connect(lambda: self._save_mask_from_tab3("binary"))
        self.btn_save_feathered_tab3.clicked.connect(lambda: self._save_mask_from_tab3("feathered"))
        self.btn_save_overlay_tab3.clicked.connect(lambda: self._save_mask_from_tab3("overlay"))
        save_row.addWidget(self.btn_save_binary_tab3)
        save_row.addWidget(self.btn_save_feathered_tab3)
        save_row.addWidget(self.btn_save_overlay_tab3)
        ctrl_grid.addLayout(save_row, 3, 0, 1, 3)

        layout.addWidget(ctrl_group)
        scroll.setWidget(container)
        outer.addWidget(scroll)

    # ==================================================================
    # EVENT HANDLERS — TAB 1
    # ==================================================================
    def _on_load_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Target Image (Main Camera Sample)", "", IMAGE_FILE_FILTER
        )
        if not path:
            return
        try:
            loaded = self.controller.load_target_image(path)
            self.target_roi_selector.set_image(loaded.image_rgb)
            self._refresh_all_ui()
        except Exception as exc:
            self.controller.record_message(f"Target image load error: {exc}")
            QMessageBox.critical(self, "Image Load Error", str(exc))

    def _on_load_references(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Reference Image(s)", "", IMAGE_FILE_FILTER
        )
        if not paths:
            return
        try:
            self.controller.set_reference_images(paths)
            self._sync_ref_combo(select_index=0)
            self._refresh_all_ui()
        except Exception as exc:
            self.controller.record_message(f"Reference image load error: {exc}")
            QMessageBox.critical(self, "Image Load Error", str(exc))

    def _on_add_references(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Reference Image(s)", "", IMAGE_FILE_FILTER
        )
        if not paths:
            return
        try:
            prev_len = len(self.controller.state.references)
            self.controller.add_reference_images(paths)
            self._sync_ref_combo(select_index=prev_len)
            self._refresh_all_ui()
        except Exception as exc:
            self.controller.record_message(f"Add reference error: {exc}")
            QMessageBox.critical(self, "Image Load Error", str(exc))

    def _on_target_roi_selected(self, roi: tuple) -> None:
        try:
            self.controller.set_target_roi(roi)
            self._refresh_all_ui()
        except Exception as exc:
            QMessageBox.warning(self, "ROI Error", str(exc))

    def _on_clear_target_roi(self) -> None:
        self.controller.clear_target_roi()
        self.target_roi_selector.set_roi(None)
        self._refresh_all_ui()

    def _on_active_ref_changed(self, index: int) -> None:
        refs = self.controller.state.references
        if 0 <= index < len(refs):
            entry = refs[index]
            self.ref_roi_selector.set_image(entry.image.image_rgb, entry.roi)
        else:
            self.ref_roi_selector.set_image(None)
        self._refresh_ref_details()

    def _on_ref_roi_selected(self, roi: tuple) -> None:
        idx = self.ref_combo.currentIndex()
        if idx < 0:
            return
        try:
            self.controller.set_reference_roi(idx, roi)
            self._refresh_all_ui()
        except Exception as exc:
            QMessageBox.warning(self, "Reference ROI Error", str(exc))

    def _on_clear_ref_roi(self) -> None:
        idx = self.ref_combo.currentIndex()
        if idx >= 0:
            self.controller.clear_reference_roi(idx)
            self.ref_roi_selector.set_roi(None)
            self._refresh_all_ui()

    def _on_subject_confirm_changed(self, state: int) -> None:
        self.controller.state.subject_confirmed = state == Qt.CheckState.Checked.value
        self._refresh_tab2_ui()

    def _on_reset_all(self) -> None:
        self.controller.reset_all_inputs()
        self.target_roi_selector.set_image(None)
        self.ref_roi_selector.set_image(None)
        self.chk_same_subject.setChecked(False)
        self._sync_ref_combo()
        self._refresh_all_ui()

    # ==================================================================
    # EVENT HANDLERS — TAB 2 (FSRST)
    # ==================================================================
    def _on_browse_fsrst_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select FSRST YAML Config", "external/FSRST/configs", "YAML Files (*.yaml *.yml)"
        )
        if not path:
            return
        try:
            cfg = self.controller.set_fsrst_config(path)
            self.txt_fsrst_config.setText(str(path))
            self.txt_checkpoint.clear()
            QMessageBox.information(
                self,
                "Config Loaded",
                f"Loaded FSRST config (nc={cfg.nc}, uf={cfg.uf}, lr={cfg.lr}).\n"
                "Please load a matching checkpoint.",
            )
            self._refresh_all_ui()
        except Exception as exc:
            QMessageBox.critical(self, "Config Error", str(exc))

    def _on_browse_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select FSRST Checkpoint", "", "PyTorch Checkpoints (*.pth *.pt)"
        )
        if not path:
            return
        self.txt_checkpoint.setText(path)
        self.lbl_ckpt_status.setText("Checkpoint Status: Loading and validating...")
        self.btn_browse_ckpt.setEnabled(False)

        worker = TaskWorker(self.controller.load_checkpoint, path)
        worker.finished_with_result.connect(self._on_checkpoint_loaded)
        worker.failed_with_error.connect(self._on_checkpoint_failed)
        self._start_worker(worker)

    def _on_checkpoint_loaded(self, loaded_model) -> None:
        self.btn_browse_ckpt.setEnabled(True)
        self.lbl_ckpt_status.setText(
            f"Checkpoint Status: Loaded '{loaded_model.checkpoint_path.name}' "
            f"on {loaded_model.device} ({loaded_model.parameter_count:,} params)."
        )
        self._refresh_all_ui()

    def _on_checkpoint_failed(self, err_msg: str) -> None:
        self.btn_browse_ckpt.setEnabled(True)
        self.controller.record_message(f"Checkpoint load failed: {err_msg}")
        self.lbl_ckpt_status.setText(f"Checkpoint Status: Failed — {err_msg}")
        QMessageBox.critical(self, "Checkpoint Validation Error", err_msg)
        self._refresh_all_ui()

    def _on_ref_mode_changed(self) -> None:
        self.controller.state.reference_mode = (
            "three_ref" if self.radio_three_ref.isChecked() else "single_ref_experimental"
        )
        self._refresh_tab2_ui()

    def _on_device_changed(self) -> None:
        choice = self.combo_device.currentData()
        try:
            self.controller.select_device(choice)
        except Exception as exc:
            QMessageBox.warning(self, "Device Error", str(exc))
            self.combo_device.setCurrentIndex(0)
        self._refresh_all_ui()

    def _on_run_bicubic_baseline(self) -> None:
        try:
            self.controller.run_bicubic_baseline_pipeline()
            self._refresh_all_ui()
        except Exception as exc:
            QMessageBox.warning(self, "Bicubic Baseline Error", str(exc))

    def _on_run_fsrst(self) -> None:
        self.btn_run_fsrst.setEnabled(False)
        self.progress_fsrst.setRange(0, 0)  # Indeterminate busy indicator
        self.lbl_fsrst_readiness.setText("Running FSRST inference in background...")

        worker = TaskWorker(self.controller.run_fsrst_pipeline)
        worker.finished_with_result.connect(self._on_fsrst_finished)
        worker.failed_with_error.connect(self._on_fsrst_failed)
        self._start_worker(worker)

    def _on_fsrst_finished(self, result) -> None:
        self.progress_fsrst.setRange(0, 1)
        self.progress_fsrst.setValue(1)
        self._refresh_all_ui()

    def _on_fsrst_failed(self, err_msg: str) -> None:
        self.progress_fsrst.setRange(0, 1)
        self.progress_fsrst.setValue(0)
        self.controller.record_message(f"FSRST inference error: {err_msg}")
        self._refresh_all_ui()

        if "out of memory" in err_msg.lower():
            reply = QMessageBox.question(
                self,
                "GPU Out of Memory",
                f"{err_msg}\n\nWould you like to switch to CPU and retry?",
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.combo_device.setCurrentIndex(0)  # CPU
                self._on_run_fsrst()
        else:
            QMessageBox.critical(self, "FSRST Error", err_msg)

    # ==================================================================
    # EVENT HANDLERS — TAB 3 (MEDIAPIPE)
    # ==================================================================
    def _on_browse_mp_asset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select MediaPipe face_landmarker.task", "assets/models", "MediaPipe Task (*.task)"
        )
        if not path:
            return
        self.controller.state.mediapipe_model_path = path
        self.txt_mp_asset.setText(path)
        self._refresh_tab3_ui()

    def _on_run_mediapipe(self) -> None:
        self.btn_run_mediapipe.setEnabled(False)
        self.progress_mp.setRange(0, 0)
        self.lbl_mp_result_msg.setText("Running MediaPipe Face Landmarker...")

        worker = TaskWorker(
            self.controller.run_mediapipe_detection,
            model_asset_path=self.txt_mp_asset.text(),
            use_target_roi=self.chk_mp_use_roi.isChecked(),
            expansion_px=self.slider_expansion.value(),
            feather_radius=self.slider_feather.value(),
            overlay_opacity=self.slider_opacity.value() / 100.0,
        )
        worker.finished_with_result.connect(self._on_mediapipe_finished)
        worker.failed_with_error.connect(self._on_mediapipe_failed)
        self._start_worker(worker)

    def _on_mediapipe_finished(self, result_tuple) -> None:
        self.progress_mp.setRange(0, 1)
        self.progress_mp.setValue(1)
        self.btn_run_mediapipe.setEnabled(True)
        landmark_res, _ = result_tuple
        if not landmark_res.face_detected:
            self.lbl_mp_result_msg.setText(
                "No face was detected. Try unchecking 'Target ROI' or adjusting your ROI in Tab 1."
            )
            QMessageBox.information(
                self,
                "No Face Detected",
                "MediaPipe Face Landmarker did not detect a face.\n"
                "Please adjust the ROI or use the full Target Image and try again.",
            )
        self._refresh_all_ui()

    def _on_mediapipe_failed(self, err_msg: str) -> None:
        self.progress_mp.setRange(0, 1)
        self.progress_mp.setValue(0)
        self.btn_run_mediapipe.setEnabled(True)
        self.controller.record_message(f"MediaPipe error: {err_msg}")
        self.lbl_mp_result_msg.setText(f"Error: {err_msg}")
        QMessageBox.critical(self, "MediaPipe Error", err_msg)
        self._refresh_all_ui()

    def _on_mask_slider_changed(self) -> None:
        exp_px = self.slider_expansion.value()
        feather = self.slider_feather.value()
        opacity_pct = self.slider_opacity.value()

        self.lbl_expansion_val.setText(f"{exp_px:+d} px")
        self.lbl_feather_val.setText(f"{feather} px")
        self.lbl_opacity_val.setText(f"{opacity_pct}%")

        if self.controller.state.landmark_result and self.controller.state.landmark_result.face_detected:
            self.controller.update_mask_parameters(
                expansion_px=exp_px,
                feather_radius=feather,
                overlay_opacity=opacity_pct / 100.0,
            )
            self._refresh_tab3_ui()

    def _save_mask_from_tab3(self, kind: str) -> None:
        masks = self.controller.state.mask_outputs
        if masks is None:
            return
        mapping = {
            "binary": (masks.binary_mask, "binary_face_mask.png"),
            "feathered": (masks.feathered_mask, "feathered_face_mask.png"),
            "overlay": (masks.mask_overlay_rgb, "face_mask_overlay.png"),
        }
        arr, default_name = mapping[kind]
        Path("outputs").mkdir(parents=True, exist_ok=True)
        dest, _ = QFileDialog.getSaveFileName(
            self, "Save Mask Image", str(Path("outputs") / default_name), "PNG Image (*.png);;BMP Image (*.bmp)"
        )
        if not dest:
            return
        try:
            saved = self.controller.save_output_image(arr, dest)
            QMessageBox.information(self, "Saved", f"Saved mask to:\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", str(exc))

    # ==================================================================
    # UI REFRESH & WORKER HELPERS
    # ==================================================================
    def _start_worker(self, worker: TaskWorker) -> None:
        self._active_workers.append(worker)
        worker.finished.connect(lambda: self._cleanup_worker(worker))
        worker.start()

    def _cleanup_worker(self, worker: TaskWorker) -> None:
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def _sync_ref_combo(self, select_index: int = 0) -> None:
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        for idx, entry in enumerate(self.controller.state.references, start=1):
            self.ref_combo.addItem(f"Reference {idx}: {entry.image.file_name}")
        if self.controller.state.references:
            clamped = max(0, min(select_index, len(self.controller.state.references) - 1))
            self.ref_combo.setCurrentIndex(clamped)
        self.ref_combo.blockSignals(False)
        self._on_active_ref_changed(self.ref_combo.currentIndex())

    def _refresh_ref_details(self) -> None:
        idx = self.ref_combo.currentIndex()
        refs = self.controller.state.references
        if 0 <= idx < len(refs):
            entry = refs[idx]
            self.ref_info_label.setText(
                f"File: {entry.image.file_name} | {entry.image.dimensions_text} | "
                f"{entry.image.file_size_text} ({entry.image.image_format}) | "
                f"Total loaded: {len(refs)}"
            )
            self.ref_crop_viewer.set_image(entry.crop_rgb)
            if entry.roi is not None:
                x, y, w, h = entry.roi
                self.ref_roi_label.setText(f"Reference ROI: x={x}, y={y}, {w}x{h} px")
            else:
                self.ref_roi_label.setText("Reference ROI: Not selected")
        else:
            self.ref_info_label.setText("No Reference Images loaded.")
            self.ref_crop_viewer.clear_image()
            self.ref_roi_label.setText("Reference ROI: Not selected")

    def _refresh_tab1_ui(self) -> None:
        st = self.controller.state
        if st.target_image is not None:
            self.target_info_label.setText(
                f"File: {st.target_image.file_name} | {st.target_image.dimensions_text} | "
                f"{st.target_image.file_size_text} ({st.target_image.image_format})"
            )
        else:
            self.target_info_label.setText("No Target Image loaded.")

        self.target_crop_viewer.set_image(st.target_crop_rgb)
        if st.target_roi is not None:
            x, y, w, h = st.target_roi
            self.target_roi_label.setText(f"Target ROI: x={x}, y={y}, {w}x{h} px")
        else:
            self.target_roi_label.setText("Target ROI: Not selected")

        self._refresh_ref_details()

    def _refresh_tab2_ui(self) -> None:
        st = self.controller.state
        diag = self.controller.get_hardware_diagnostics()
        self.lbl_hw_status.setText(
            f"Active Device: {diag.selected_device.upper()} | "
            f"CUDA Status: {diag.cuda_status_message}"
        )

        self.tab2_target_preview.set_image(st.target_crop_rgb)
        ref_previews = [self.tab2_ref1_preview, self.tab2_ref2_preview, self.tab2_ref3_preview]
        for i, viewer in enumerate(ref_previews):
            if i < len(st.references) and st.references[i].crop_rgb is not None:
                viewer.set_image(st.references[i].crop_rgb)
            else:
                viewer.clear_image()

        if st.fsrst_result is not None:
            res = st.fsrst_result
            self.tab2_enhanced_preview.set_image(res.enhanced_face_rgb)
            self.lbl_fsrst_metrics.setText(
                f"Duration: {res.duration_seconds:.3f} s | "
                f"Input: {res.input_dimensions[0]}x{res.input_dimensions[1]} | "
                f"Output: {res.output_dimensions[0]}x{res.output_dimensions[1]} | "
                f"Device: {res.device_used}"
            )
        else:
            self.tab2_enhanced_preview.clear_image()
            self.lbl_fsrst_metrics.setText("Duration: - | Input: - | Output: - | Device: -")

        if st.bicubic_baseline_result is not None:
            self.tab2_bicubic_preview.set_image(st.bicubic_baseline_result.baseline_face_rgb)
        else:
            self.tab2_bicubic_preview.clear_image()

        self.btn_run_bicubic.setEnabled(st.target_crop_rgb is not None)

        if st.preprocessed_inputs is not None:
            self.lbl_preprocess_info.setText(st.preprocessed_inputs.preprocessing_summary)
        else:
            self.lbl_preprocess_info.setText(
                "Preprocessing: Target ROI -> 32x32 RGB [0,1]; "
                "Reference ROI(s) -> 128x128 Y-channel [0,1]."
            )

        ready, reason = self.controller.get_fsrst_readiness()
        self.btn_run_fsrst.setEnabled(ready)
        self.lbl_fsrst_readiness.setText(
            f"Status: {reason}" if ready else f"FSRST Unavailable: {reason}"
        )

    def _refresh_tab3_ui(self) -> None:
        st = self.controller.state
        asset_path = Path(st.mediapipe_model_path)
        if asset_path.exists() and asset_path.is_file():
            self.lbl_mp_status.setText(f"Model Asset Ready: {asset_path}")
        else:
            self.lbl_mp_status.setText(
                f"Model Asset Missing: '{asset_path}'. Download official 'face_landmarker.task' "
                "or browse to its location."
            )

        self.tab3_orig_viewer.set_image(st.target_image.image_rgb if st.target_image else None)
        if st.mask_outputs is not None:
            self.tab3_landmark_viewer.set_image(st.mask_outputs.landmark_visualization_rgb)
            self.tab3_binary_viewer.set_image(st.mask_outputs.binary_mask)
            self.tab3_overlay_viewer.set_image(st.mask_outputs.mask_overlay_rgb)
            self.lbl_mp_result_msg.setText(
                f"Detected {len(st.landmark_result.landmarks_px)} landmarks and "
                f"{len(st.landmark_result.face_oval_polygon_px)} face-oval boundary points."
            )
            self.btn_save_binary_tab3.setEnabled(True)
            self.btn_save_feathered_tab3.setEnabled(True)
            self.btn_save_overlay_tab3.setEnabled(True)
        else:
            self.tab3_landmark_viewer.clear_image()
            self.tab3_binary_viewer.clear_image()
            self.tab3_overlay_viewer.clear_image()
            self.btn_save_binary_tab3.setEnabled(False)
            self.btn_save_feathered_tab3.setEnabled(False)
            self.btn_save_overlay_tab3.setEnabled(False)

        self.btn_run_mediapipe.setEnabled(st.target_image is not None and asset_path.exists())

    def _refresh_all_ui(self) -> None:
        self._refresh_tab1_ui()
        self._refresh_tab2_ui()
        self._refresh_tab3_ui()
        self.result_viewer.refresh()
        self.help_tab.refresh_hardware_summary()

    def _on_tab_changed(self, index: int) -> None:
        if index == 3:
            self.result_viewer.refresh()
        elif index == 4:
            self.help_tab.refresh_hardware_summary()
