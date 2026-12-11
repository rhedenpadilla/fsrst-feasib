# User Manual — FSRST & MediaPipe Facial Enhancement Prototype

## A. Introduction

This desktop application is a **still-image research prototype** designed to test two processing components of a dual-camera facial enhancement framework:

1. **FSRST (Face Super-Resolution Using the Spatial Transformer):** Takes a low-resolution target facial crop (`32x32` pixels) and one or three high-resolution reference facial crops (`128x128` pixels) of the same person, and produces an enhanced `128x128` facial image.
2. **MediaPipe Face Landmarker:** Detects facial landmarks on the Target Image and builds a **landmark-derived geometric facial boundary mask** (binary mask, optional feathered mask, and visual overlay) using OpenCV.

**Why separate tabs?**
Each tab isolates one stage of the research pipeline so you can inspect inputs, FSRST output, MediaPipe landmarks/masks, and hardware diagnostics independently.

**What this prototype can and cannot do:**
- **Can do:** Load still images (`.jpg`, `.jpeg`, `.png`, `.bmp`), manually crop facial ROIs, run FSRST super-resolution (when a valid `.pth` checkpoint is provided), run MediaPipe Face Landmarker, generate/adjust binary and feathered masks, and manually save results.
- **Cannot do:** Access live webcams or video streams, automatically save or upload facial images, train FSRST models, perform semantic skin segmentation, or perform final Poisson blending/compositing.

---

## B. System Requirements

Tested on **ASUS VivoBook X515EP** (Windows 64-bit):
- **CPU:** Intel Core i5 (11th Gen) — **CPU processing is the safe default**.
- **RAM:** 16 GB (15.7 GB usable).
- **Optional GPU:** NVIDIA GeForce MX330 (2 GB VRAM, Compute Capability 6.1) — supported via CUDA 12.1 when compatible. An RTX 3060 or high-end GPU is **not** required.

---

## C. Installation Instructions

1. Open PowerShell and navigate to the project folder:
   ```powershell
   cd C:\Users\rhdnp\Projects\fsrst
   ```
2. Create a Python 3.11 virtual environment:
   ```powershell
   C:\Users\rhdnp\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
   ```
3. Activate the virtual environment in Windows PowerShell:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements.txt
   ```
5. Verify the official MediaPipe model asset exists at `assets/models/face_landmarker.task` (already included, or download from Google's official MediaPipe storage if missing).
6. Locate a valid pretrained FSRST `.pth` checkpoint (not included in the official FSRST GitHub repository; required only for running Tab 2 FSRST inference).
7. Verify the installation by running tests:
   ```powershell
   python -m pytest -v
   ```

---

## D. How to Launch the Application

1. Activate `.venv` in PowerShell (`.\.venv\Scripts\Activate.ps1`).
2. Run:
   ```powershell
   python app.py
   ```
3. The application has launched successfully when the window titled **"FSRST & MediaPipe Facial Enhancement Prototype (Still Images Only)"** appears with 5 tabs.

---

## E. How to Use the GUI

1. **Load Target Image:** In **Tab 1**, click **Load Target Image (Main Camera Sample)...** and choose a `.jpg`, `.jpeg`, `.png`, or `.bmp` file.
2. **Load Reference Image(s):** Click **Load Reference Image(s)...** (or **Add Reference Image(s)...**) to load 3 reference images for Official Mode (or 1 for Experimental Single-Reference Mode).
3. **Select Target Facial ROI:** Click and drag a rectangle around the face in the left **Target Image** canvas. Check the crop preview below.
4. **Select Reference Facial ROI(s):** Use the **Active Reference** dropdown on the right to switch between Reference 1, 2, and 3, and drag a facial ROI box on each one.
5. **Confirm Subject:** Check **"I confirm that the selected Target Image and Reference Image(s) represent the same subject."**
6. **Choose Reference Mode:** Switch to **Tab 2** and select either **Official Three-Reference Mode (3 refs)** or **Single-Reference Mode [EXPERIMENTAL] (1 ref)**.
7. **Select Processing Device:** Choose **CPU (Safe Default)** or **NVIDIA CUDA (MX330)** (only shown if compatible).
8. **Load FSRST Checkpoint:** Click **Browse Checkpoint...** and select a valid `.pth` file.
9. **Run FSRST:** Click **Run FSRST Super-Resolution** and wait for the progress bar to finish.
10. **View Enhanced Image:** Inspect the `128x128` **FSRST Output** preview and inference duration in Tab 2.
11. **Run MediaPipe:** Switch to **Tab 3**, confirm `assets/models/face_landmarker.task` is ready, and click **Run MediaPipe Face Landmarker**.
12. **Inspect Facial Landmarks:** View the **Facial Landmarks & Face Oval** preview.
13. **Inspect Binary Mask:** View the **Binary Mask (0 / 255)** and **Mask Overlay on Target** previews.
14. **Adjust Mask:** Use the **Expansion/Erosion**, **Feathering Radius**, and **Overlay Opacity** sliders to tune the mask.
15. **Save Selected Results:** Click any **Save...** button in Tab 3 or Tab 4 to manually save outputs to disk.

---

## F. Understanding the Results

- **Original & Reference Facial Crops:** Your manually selected ROIs before resizing.
- **FSRST-Enhanced Facial Crop:** The `128x128` RGB output produced by FSRST from the `32x32` target and `128x128` Y-channel reference(s).
- **Landmark Visualization & Face-Oval Boundary:** All detected MediaPipe landmarks and the 36-edge ordered face-oval polygon mapped onto the Target Image.
- **Binary Mask & Feathered Mask:** The crisp `{0, 255}` geometric boundary mask and its separate Gaussian-feathered version.
- **Processing Time & Dimensions:** Actual wall-clock duration and input/output pixel sizes.

> **Important Scientific Note:** Seeing a sharp output image or a clean boundary mask does **not** by itself prove identity preservation or seamless compositing—those require quantitative evaluation and later blending stages.

---

## G. Troubleshooting

- **Missing FSRST checkpoint:** Tab 2 disables **Run FSRST** and explains why. You can still test Tab 1, Tab 3 (MediaPipe), and Tab 4 independently.
- **Missing MediaPipe model asset:** Download `face_landmarker.task` or click **Browse face_landmarker.task...** in Tab 3.
- **PyTorch not detecting CUDA / MX330 unsupported:** Check Tab 4 diagnostics; use **CPU (Safe Default)** if CUDA is unavailable.
- **GPU out-of-memory error:** Accept the prompt to switch to **CPU** and retry.
- **Slow CPU processing:** Normal on laptop CPUs; wait for the background progress bar to finish.
- **Invalid image format / ROI too small:** Use `.jpg`, `.jpeg`, `.png`, or `.bmp` images and drag an ROI at least `16x16` pixels.
- **No face detected:** Uncheck **"Run detection on Target ROI crop"** in Tab 3 or draw a slightly larger ROI in Tab 1.
- **Incompatible reference count:** Load 3 references for Official Mode or switch to Experimental Single-Reference Mode.

---

## H. Privacy and Data Handling

All processing happens **100% locally** on your computer. The application never uploads images to the cloud and never automatically saves or retains your original facial images. Results are only written to disk when you explicitly click a **Save...** button.
