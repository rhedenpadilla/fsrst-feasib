# Testing Report

## 1. Actual Test Environment (Verified Live)

- **Laptop:** ASUS VivoBook X515EP
- **Processor:** `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`
- **System RAM:** `15.7 GB` total (`5.54 GB` available during test run)
- **GPU:** `NVIDIA GeForce MX330` (Compute Capability `6.1`, `2047.9 MB` VRAM)
- **PyTorch:** `2.5.1+cu121` (CUDA runtime `12.1`, `cuda_compatible = True`)
- **MediaPipe:** `1.3.0` (`FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL` = 36 connections)
- **OpenCV:** `5.1.0`
- **PySide6:** `6.12.1`
- **Python:** `3.11.1` (Windows 64-bit)

## 2. Automated Test Suite Results (`pytest -v`)

Executed after final code edits using `.\.venv\Scripts\python.exe -m pytest -v`:
- **Total Collected:** 25 tests
- **Passed:** 24
- **Skipped:** 1 (`test_genuine_pretrained_checkpoint_inference`)
- **Failed:** 0
- **Duration:** `16.52s`

### Breakdown by Test Module

| Test File | Tests | Device Used | Result | Notes |
| :--- | :---: | :--- | :--- | :--- |
| `tests/test_image_io.py` | 7 | CPU | 7 PASSED | PNG/JPG/BMP loading, missing/bad extension/tiny image rejection, manual save. |
| `tests/test_roi_selection.py` | 4 | CPU | 4 PASSED | Letterboxed & scaled display-to-image ROI conversion, crop extraction, ROI-to-original point mapping. |
| `tests/test_fsrst_preprocessing.py` | 3 | CPU | 3 PASSED | `(1, 3, 32, 32)` RGB target, `(1, 1, 128, 128)` Y-channel reference, 3-ref vs 1-ref validation. |
| `tests/test_fsrst_adapter.py` | 6 | CPU & MX330 CUDA | 5 PASSED, 1 SKIPPED | Config loading, `DataParallel` prefix stripping, CPU 3-ref & 1-ref structural forward pass, MX330 CUDA inference test. Pretrained inference skipped (no official `.pth` checkpoint in repo). |
| `tests/test_mediapipe_landmarks.py` | 3 | CPU | 3 PASSED | Real face detection on `external/FSRST/sample_data/sr/valid/hr/1.png` using `assets/models/face_landmarker.task`, ROI coordinate mapping, blank no-face handling. |
| `tests/test_mask_generation.py` | 2 | CPU | 2 PASSED | Binary `{0, 255}` mask, dilation/erosion, separate feathered mask, offscreen `MainWindow` 5-tab GUI smoke test. |

## 3. Honest Limitations & Blockers

1. **No Official Pretrained FSRST Checkpoint:** The upstream `varun-jois/FSRST` repository does not ship pretrained `.pth` weights. Genuine pretrained FSRST super-resolution quality could not be evaluated and was **not** mocked or faked (`test_genuine_pretrained_checkpoint_inference` is honestly marked `SKIPPED`).
2. **MX330 VRAM Limit:** The NVIDIA MX330 has 2 GB VRAM. Batch size is strictly locked to `1`, and CPU remains the safe default device.
3. **Geometric vs. Semantic Mask:** MediaPipe Face Landmarker produces a landmark-derived geometric face-oval boundary mask, not semantic skin/hair segmentation.
