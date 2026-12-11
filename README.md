# FSRST & MediaPipe Facial Enhancement Prototype

A still-image desktop research prototype built with **PySide6**, **PyTorch**, **OpenCV**, and **MediaPipe** to test two core components of a dual-camera facial enhancement framework:

1. **Reference-Based Facial Super-Resolution (`FSRST`)** — integrating the official [varun-jois/FSRST](https://github.com/varun-jois/FSRST) (ACCV 2024) implementation without modifying its source files.
2. **Facial Landmark Detection & Boundary Mask Generation (`MediaPipe Face Landmarker`)** — using the official MediaPipe Tasks API (`face_landmarker.task`) and `FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL` with OpenCV.

> **Still-Image Only Scope:** This prototype processes local still images (`.jpg`, `.jpeg`, `.png`, `.bmp`) only. Live webcam/camera capture, video streams, and final Poisson blending are intentionally excluded at this stage. Original facial images are never auto-saved or uploaded.

## Quick Start (Windows 64-bit)

```powershell
# 1. Activate the Python 3.11 virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch the desktop application
python app.py
```

For full setup instructions, see [docs/INSTALLATION.md](docs/INSTALLATION.md) and [docs/USER_MANUAL.md](docs/USER_MANUAL.md).

## Verified Hardware Target

Tested on **ASUS VivoBook X515EP**:
- **CPU:** Intel Core i5 (11th Gen, `Intel64 Family 6 Model 140 Stepping 1`)
- **RAM:** 15.7 GB total
- **GPU:** NVIDIA GeForce MX330 (2048 MB VRAM, Compute Capability `6.1`) — compatible with PyTorch `2.5.1+cu121`
- **Default Device:** `CPU` (safe default; NVIDIA CUDA selectable when compatible)

## Documentation

- [User Manual](docs/USER_MANUAL.md) — Beginner-friendly step-by-step guide
- [Code Walkthrough](docs/CODE_WALKTHROUGH.md) — Internal execution flow and file reference
- [Architecture](docs/ARCHITECTURE.md) — Modular system design
- [FSRST Compatibility Audit](docs/FSRST_COMPATIBILITY_AUDIT.md) — Official repo inspection & 3-ref vs 1-ref findings
- [Installation Guide](docs/INSTALLATION.md) — Environment & dependency setup
- [Testing Report](docs/TESTING_REPORT.md) — Actual executed test results (24 passed, 1 skipped)

## Attribution

- **FSRST:** Jois, V. R., DiLillo, A., & Storer, J. (2024). *Reference-Based Face Super-Resolution Using the Spatial Transformer*. ACCV 2024. Official repository: https://github.com/varun-jois/FSRST (no `LICENSE` file is included in the upstream repository; all upstream files in `external/FSRST/` remain unmodified and attributed to the original authors).
- **MediaPipe:** Google MediaPipe Face Landmarker (`face_landmarker.task`).
