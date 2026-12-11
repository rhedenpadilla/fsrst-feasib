# Installation Guide

This guide explains how to set up the Python environment on **Windows 64-bit** for the FSRST and MediaPipe Facial Enhancement Prototype.

## 1. Selected Python & Package Versions (Compatibility Rationale)

| Component | Selected Version | Rationale |
| :--- | :--- | :--- |
| **Python** | `3.11.1` (64-bit) | Broad wheel support for PyTorch CUDA, MediaPipe, and PySide6 on Windows. |
| **PyTorch / Torchvision** | `2.5.1+cu121` / `0.20.1+cu121` | Supports both CPU execution and NVIDIA GeForce MX330 (Pascal `sm_61`) via CUDA 12.1. |
| **MediaPipe** | `1.3.0` | Provides the official `mediapipe.tasks.python.vision.FaceLandmarker` API and `FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL`. |
| **OpenCV** | `5.1.0.95` | Used for binary polygon filling, dilation/erosion, Gaussian feathering, and overlays. |
| **PySide6** | `6.12.1` | Official Qt for Python desktop GUI framework with `QThread` support. |
| **Pillow / PyYAML / psutil / pytest** | `13.0.0` / `6.0.4` / `7.2.2` / `9.2.0` | Image I/O, YAML config parsing, live RAM diagnostics, and automated testing. |

## 2. Step-by-Step Setup

### Step 1: Open the Project Folder
```powershell
cd C:\Users\rhdnp\Projects\fsrst
```

### Step 2: Create and Activate a Virtual Environment
```powershell
C:\Users\rhdnp\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install PyTorch + Torchvision (CPU & NVIDIA CUDA 12.1)
```powershell
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

### Step 4: Install MediaPipe, OpenCV, PySide6, and Utilities
```powershell
pip install mediapipe==1.3.0 opencv-python==5.1.0.95 PySide6==6.12.1 PyYAML==6.0.4 psutil==7.2.2 pytest==9.2.0
```

### Step 5: Verify the Official MediaPipe Model Asset
The official `face_landmarker.task` asset should be located at:
`assets/models/face_landmarker.task`

If missing, download it from Google's official MediaPipe storage:
```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" -OutFile "assets/models/face_landmarker.task"
```

### Step 6: Obtain an FSRST Pretrained Checkpoint (Optional / External)
The official `varun-jois/FSRST` repository does **not** ship pretrained `.pth` weights. When you train or obtain a compatible FSRST `.pth` checkpoint, browse to it in **Tab 2** of the application.

### Step 7: Verify Installation
```powershell
python -m pytest -v
python app.py
```
