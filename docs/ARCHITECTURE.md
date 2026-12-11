# System Architecture

## 1. Design Principles

- **Separation of Concerns:** The PySide6 GUI (`src/ui/`) never performs PyTorch model loading, tensor math, or OpenCV mask generation directly. All processing is delegated through `PipelineController` (`src/core/pipeline_controller.py`).
- **Still-Image Only:** No camera drivers, webcam streams, or video decoders exist anywhere in the codebase.
- **Unmodified Upstream FSRST:** `external/FSRST/` is isolated behind `src/core/fsrst/fsrst_adapter.py` and `src/core/fsrst/model_loader.py`.
- **Responsive Desktop Execution:** Long-running tasks (checkpoint loading, FSRST inference, MediaPipe detection) run in `TaskWorker` (`QThread`) instances (`src/ui/workers.py`) so the Qt event loop stays responsive.
- **Hardware-Safe Execution:** `DeviceManager` (`src/core/device_manager.py`) defaults to `cpu`, verifies CUDA with a live test tensor operation before enabling `cuda`, and enforces `batch_size = 1`.

## 2. Layered Module Overview

1. **Entry Point (`app.py`):** Configures logging (`src/utils/logging_config.py`), creates `QApplication`, initializes `PipelineController`, and opens `MainWindow`.
2. **Presentation Layer (`src/ui/`):**
   - `main_window.py`: 5-tab workflow (`Image Input & ROI`, `FSRST Processing`, `MediaPipe & Masks`, `Results & Diagnostics`, `Help & Info`).
   - `roi_selector.py`: Interactive mouse-drag ROI canvas with coordinate translation.
   - `image_viewer.py`: Aspect-ratio-preserving NumPy image display.
   - `result_viewer.py`: Tab 4 comparison grid, live hardware diagnostics, and manual save buttons.
   - `help_window.py`: Tab 5 references and built-in Markdown documentation viewer.
   - `workers.py`: Generic `QThread` wrapper (`TaskWorker`).
3. **Orchestration & Core Services (`src/core/`):**
   - `pipeline_controller.py`: Manages `PipelineState`, validates readiness, and coordinates backend calls.
   - `image_io.py` & `roi_manager.py`: Image loading, manual saving, ROI cropping, and ROI-to-original coordinate mapping.
   - `device_manager.py`: CPU/CUDA probing and `HardwareDiagnostics`.
4. **Model Integration (`src/core/fsrst/` & `src/core/mediapipe/`):**
   - `fsrst_adapter.py`, `model_loader.py`, `preprocessing.py`, `inference_service.py`
   - `face_landmarker_service.py`, `mask_generator.py`
5. **Utilities (`src/utils/`):** `exceptions.py`, `validators.py`, `logging_config.py`.
