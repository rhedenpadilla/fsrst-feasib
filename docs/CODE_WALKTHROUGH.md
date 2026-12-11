# Code Walkthrough

This document explains how the Python desktop application works internally, from launching `app.py` to running FSRST and MediaPipe.

## A. Application Startup (`app.py`)

When you run `python app.py`:
1. `setup_logging(...)` initializes console and rotating file logging (`logs/app.log`).
2. `QApplication(sys.argv)` creates the PySide6 desktop event loop.
3. `PipelineController(settings_path="config/settings.yaml")` loads settings, creates `DeviceManager` (which probes CPU/CUDA), creates `FaceLandmarkerService`, and initializes `PipelineState`.
4. `MainWindow(controller=controller)` builds the 5-tab GUI and connects button/slider signals to handler methods.
5. `window.show()` and `app.exec()` display the window and start waiting for user actions.

## B. GUI-to-Backend Communication

| User Action in GUI | UI Handler (`src/ui/main_window.py`) | Backend Function Called |
| :--- | :--- | :--- |
| Click **Load Target Image** | `_on_load_target()` | `PipelineController.load_target_image()` -> `image_io.load_image()` |
| Click **Load Reference Image(s)** | `_on_load_references()` | `PipelineController.set_reference_images()` -> `image_io.load_image()` |
| Drag **ROI** on canvas | `ROISelectorWidget.mouseReleaseEvent()` -> `_on_target_roi_selected()` | `roi_manager.display_rect_to_image_roi()` -> `PipelineController.set_target_roi()` |
| Click **Run FSRST** | `_on_run_fsrst()` (via `TaskWorker`) | `PipelineController.run_fsrst_pipeline()` |
| Click **Run MediaPipe** | `_on_run_mediapipe()` (via `TaskWorker`) | `PipelineController.run_mediapipe_detection()` |
| Click **Save...** | `ResultViewerWidget._save_array()` / `_save_mask_from_tab3()` | `PipelineController.save_output_image()` -> `image_io.save_image()` |

## C. FSRST Execution Flow

1. **Image loading:** `src/core/image_io.py` (`load_image`) reads still files into `uint8` RGB NumPy arrays.
2. **ROI extraction:** `src/core/roi_manager.py` (`extract_roi`) crops the facial region.
3. **Preprocessing & Tensor conversion:** `src/core/fsrst/preprocessing.py` (`preprocess_fsrst_inputs`) resizes Target ROI to `32x32` RGB `(1, 3, 32, 32)` and Reference ROI(s) to `128x128` Y-channel `(1, 1, 128, 128)`.
4. **Model & Checkpoint loading:** `src/core/fsrst/fsrst_adapter.py` (`create_fsrst_model`) instantiates `external/FSRST/models/FSRST.py`; `src/core/fsrst/model_loader.py` (`load_fsrst_checkpoint`) validates weights and strips `module.` prefixes.
5. **Device selection:** `src/core/device_manager.py` (`DeviceManager.get_torch_device`) selects `cpu` or verified `cuda:0`.
6. **Inference & Output:** `src/core/fsrst/inference_service.py` (`run_fsrst_inference`) runs `torch.inference_mode()` with batch size 1 and converts the `(1, 3, 128, 128)` tensor back to a `uint8` RGB image.

## D. MediaPipe Execution Flow

1. **Model loading:** `src/core/mediapipe/face_landmarker_service.py` (`FaceLandmarkerService.validate_model_asset`) reads `assets/models/face_landmarker.task`.
2. **Image preparation & Detection:** Converts RGB array to `mp.Image(SRGB)` and runs `FaceLandmarker.detect(mp_image)` in `RunningMode.IMAGE`.
3. **Coordinate conversion:** Multiplies normalized `[0, 1]` landmarks by input width/height; if run on a cropped ROI, `roi_points_to_original_image()` maps points back to the full Target Image.
4. **Face-oval polygon:** `order_face_oval_indices()` orders `FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL` into a closed loop.
5. **Mask & Feathering:** `src/core/mediapipe/mask_generator.py` (`generate_facial_masks`) uses `cv2.fillPoly`, `cv2.dilate`/`erode`, and `cv2.GaussianBlur` to produce separate `binary_mask`, `feathered_mask`, `mask_overlay_rgb`, and `landmark_visualization_rgb`.

## E. Project Files Reference

| File Path | Main Responsibility | Important Classes / Functions | Called By |
| :--- | :--- | :--- | :--- |
| `app.py` | Application entry point | `main()` | User CLI |
| `src/core/pipeline_controller.py` | Central backend coordinator | `PipelineController`, `PipelineState` | `app.py`, `src/ui/*` |
| `src/core/image_io.py` | Load & save still images | `LoadedImage`, `load_image`, `save_image` | `pipeline_controller.py` |
| `src/core/roi_manager.py` | ROI math & cropping | `display_rect_to_image_roi`, `extract_roi`, `roi_points_to_original_image` | `roi_selector.py`, `pipeline_controller.py`, `face_landmarker_service.py` |
| `src/core/device_manager.py` | CPU/CUDA probing & diagnostics | `DeviceManager`, `HardwareDiagnostics` | `pipeline_controller.py` |
| `src/core/fsrst/fsrst_adapter.py` | Official FSRST wrapper | `FSRSTConfig`, `load_fsrst_config`, `create_fsrst_model`, `run_fsrst_forward` | `model_loader.py`, `inference_service.py` |
| `src/core/fsrst/model_loader.py` | Checkpoint validation | `LoadedFSRSTModel`, `load_fsrst_checkpoint` | `pipeline_controller.py` |
| `src/core/fsrst/preprocessing.py` | Bicubic & YCbCr tensors | `PreprocessedFSRSTInputs`, `preprocess_fsrst_inputs` | `pipeline_controller.py` |
| `src/core/fsrst/inference_service.py` | Batch-1 inference & timing | `FSRSTInferenceResult`, `run_fsrst_inference` | `pipeline_controller.py` |
| `src/core/mediapipe/face_landmarker_service.py` | MediaPipe Tasks detection | `FaceLandmarkerService`, `FaceLandmarkResult`, `order_face_oval_indices` | `pipeline_controller.py` |
| `src/core/mediapipe/mask_generator.py` | OpenCV binary & feathered masks | `FacialMaskOutputs`, `generate_facial_masks` | `pipeline_controller.py` |
| `src/ui/main_window.py` | 5-tab PySide6 window | `MainWindow` | `app.py` |
| `src/ui/workers.py` | Background `QThread` runner | `TaskWorker` | `main_window.py` |
| `src/ui/roi_selector.py` | Interactive ROI canvas | `ROISelectorWidget` | `main_window.py` |
| `src/ui/image_viewer.py` | Scaled image display | `ImageViewerWidget`, `numpy_to_qimage` | `main_window.py`, `result_viewer.py` |
| `src/ui/result_viewer.py` | Tab 4 results & save | `ResultViewerWidget` | `main_window.py` |
| `src/ui/help_window.py` | Tab 5 docs & references | `HelpTabWidget`, `DocumentViewerDialog` | `main_window.py` |
| `src/utils/validators.py` | Input & tensor checks | `validate_image_file`, `validate_roi_bounds`, `validate_tensor_shape` | `image_io.py`, `roi_manager.py`, `preprocessing.py` |
| `src/utils/exceptions.py` | Custom error types | `PrototypeError`, `CheckpointError`, `MediaPipeError` | All modules |
| `src/utils/logging_config.py` | Rotating file/console logs | `setup_logging`, `get_logger` | `app.py`, all modules |

## F. Data Flow Diagram

```mermaid
flowchart LR
    UI["PySide6 GUI (MainWindow)"] -->|File Paths & ROI Boxes| PC["PipelineController"]
    PC --> IO["image_io.py + roi_manager.py"]
    IO -->|Target & Ref Crops| PREP["fsrst/preprocessing.py"]
    PREP -->|Tensors| INF["fsrst/inference_service.py"]
    LOAD["fsrst/model_loader.py"] -->|Loaded Model| INF
    DEV["device_manager.py"] -->|CPU or CUDA| LOAD
    IO -->|Target Image / ROI| MP["mediapipe/face_landmarker_service.py"]
    MP -->|Landmarks & Face Oval| MASK["mediapipe/mask_generator.py"]
    INF -->|Enhanced Face| RV["ResultViewerWidget (Tab 4)"]
    MASK -->|Binary, Feathered & Overlay| RV
```

## G. Important Programming Concepts (With Project Examples)

- **Python Modules & Imports:** Splitting code into focused files (e.g., `from src.core.image_io import load_image`).
- **Classes & Objects:** Dataclasses like `LoadedImage` bundle related data (`image_rgb`, `width`, `height`) cleanly.
- **PySide6 Signals & Slots:** In `main_window.py`, `self.btn_run_fsrst.clicked.connect(self._on_run_fsrst)` links a button click to a Python method.
- **Background Threads (`QThread`):** `TaskWorker` runs `self.controller.run_fsrst_pipeline` off the main UI thread so the window stays responsive.
- **NumPy Image Arrays:** Images are stored as `(Height, Width, 3)` `uint8` arrays in RGB order.
- **PyTorch Tensors:** Deep learning models expect 4D float tensors `(Batch, Channels, Height, Width)` in `[0.0, 1.0]`, created in `preprocess_target_roi()`.
- **Exception Handling:** Custom exceptions (`CheckpointError`, `MediaPipeError`) catch failures cleanly and show clear dialogs instead of crashing.
