"""
Module: mask_generator.py

Purpose:
    Generates landmark-derived geometric facial boundary masks and visual
    overlays using OpenCV from MediaPipe Face Landmarker results.

Main responsibilities:
    - Construct a binary facial boundary mask (0/255) from the face-oval polygon.
    - Apply optional morphological expansion (dilation) or erosion.
    - Generate a separate optional feathered mask using Gaussian blur.
    - Render a translucent mask overlay and landmark/boundary visualizations
      on the original Target Image.

Important classes and functions:
    - FacialMaskOutputs: Dataclass holding binary mask, feathered mask,
      overlay image, and landmark visualization image.
    - generate_facial_masks: Main entry point creating all mask outputs.

Used by:
    - `src/core/pipeline_controller.py`
    - `tests/test_mask_generation.py`

Inputs / Outputs:
    - Input: Original Target Image `(H, W, 3)`, `FaceLandmarkResult`, and
      mask adjustment parameters (expansion, feathering, opacity).
    - Output: `FacialMaskOutputs` containing separate binary/feathered masks
      and RGB visualization images.

Note:
    MediaPipe Face Landmarker provides geometric facial landmarks rather than
    semantic skin segmentation. The output is accurately described as a
    landmark-derived geometric facial boundary mask.
"""

from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np

from src.core.mediapipe.face_landmarker_service import FaceLandmarkResult
from src.utils.exceptions import MediaPipeError


@dataclass
class FacialMaskOutputs:
    """
    Container for all generated facial mask and visualization arrays.

    Attributes:
        binary_mask: 2D `uint8` array `(H, W)` with values `0` or `255`.
            Kept strictly separate from `feathered_mask`.
        feathered_mask: 2D `uint8` array `(H, W)` with smooth `[0, 255]` edges
            for later patching experiments.
        mask_overlay_rgb: RGB `uint8` image `(H, W, 3)` showing the mask
            blended over the original Target Image.
        landmark_visualization_rgb: RGB `uint8` image `(H, W, 3)` showing
            detected landmarks and the face-oval boundary.
        expansion_px: Morphological dilation (+) or erosion (-) applied in pixels.
        feather_radius: Gaussian blur radius applied to create `feathered_mask`.
        overlay_opacity: Opacity `[0.0, 1.0]` used for `mask_overlay_rgb`.
    """

    binary_mask: np.ndarray
    feathered_mask: np.ndarray
    mask_overlay_rgb: np.ndarray
    landmark_visualization_rgb: np.ndarray
    expansion_px: int
    feather_radius: int
    overlay_opacity: float


def generate_facial_masks(
    target_image_rgb: np.ndarray,
    landmark_result: FaceLandmarkResult,
    expansion_px: int = 0,
    feather_radius: int = 15,
    overlay_opacity: float = 0.45,
    overlay_color_rgb: Tuple[int, int, int] = (0, 220, 120),
) -> FacialMaskOutputs:
    """
    Generate a binary facial boundary mask, feathered mask, and visualizations.

    Args:
        target_image_rgb: Original Target Image in RGB `uint8` format `(H, W, 3)`.
        landmark_result: Output from `FaceLandmarkerService.detect_landmarks`.
        expansion_px: Positive values dilate (expand) the binary mask; negative
            values erode (shrink) it; 0 leaves it unchanged.
        feather_radius: Radius for Gaussian edge feathering (0 disables blur).
        overlay_opacity: Blending opacity in `[0.0, 1.0]` for the visual overlay.
        overlay_color_rgb: RGB tint color for the overlay highlight.

    Returns:
        `FacialMaskOutputs` with separate binary and feathered masks.

    Raises:
        MediaPipeError: If no face was detected or the polygon is empty.
    """
    if not landmark_result.face_detected or len(landmark_result.face_oval_polygon_px) < 3:
        raise MediaPipeError(
            "Cannot generate a facial mask because no face landmarks were detected."
        )

    img_h, img_w = target_image_rgb.shape[:2]
    polygon = landmark_result.face_oval_polygon_px.reshape((-1, 1, 2))

    # Step 1: Draw a filled binary polygon mask (0 = background, 255 = face oval).
    binary_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(binary_mask, [polygon], 255)

    # Step 2: Apply optional morphological expansion (dilate) or erosion (erode).
    if expansion_px != 0:
        k_size = abs(int(expansion_px)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        if expansion_px > 0:
            binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
        else:
            binary_mask = cv2.erode(binary_mask, kernel, iterations=1)

    # Step 3: Create a separate feathered mask without modifying `binary_mask`.
    if feather_radius > 0:
        blur_k = int(feather_radius) * 2 + 1
        feathered_mask = cv2.GaussianBlur(binary_mask, (blur_k, blur_k), sigmaX=0)
    else:
        feathered_mask = binary_mask.copy()

    # Step 4: Create the translucent mask overlay on top of the Target Image.
    alpha = float(np.clip(overlay_opacity, 0.0, 1.0))
    mask_float = (feathered_mask.astype(np.float32) / 255.0) * alpha
    mask_3ch = np.stack([mask_float, mask_float, mask_float], axis=-1)

    tint = np.zeros_like(target_image_rgb, dtype=np.float32)
    tint[:, :, 0] = float(overlay_color_rgb[0])
    tint[:, :, 1] = float(overlay_color_rgb[1])
    tint[:, :, 2] = float(overlay_color_rgb[2])

    base_float = target_image_rgb.astype(np.float32)
    blended = base_float * (1.0 - mask_3ch) + tint * mask_3ch
    mask_overlay_rgb = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Draw the crisp face-oval contour on the overlay for visual reference.
    cv2.polylines(
        mask_overlay_rgb,
        [polygon],
        isClosed=True,
        color=(255, 255, 0),
        thickness=2,
    )

    # Step 5: Create the landmark visualization image (all points + face-oval loop).
    landmark_vis = target_image_rgb.copy()
    for x, y in landmark_result.landmarks_px:
        cv2.circle(
            landmark_vis,
            (int(round(x)), int(round(y))),
            radius=2,
            color=(0, 200, 255),
            thickness=-1,
        )
    cv2.polylines(
        landmark_vis,
        [polygon],
        isClosed=True,
        color=(0, 255, 120),
        thickness=2,
    )

    return FacialMaskOutputs(
        binary_mask=binary_mask,
        feathered_mask=feathered_mask,
        mask_overlay_rgb=mask_overlay_rgb,
        landmark_visualization_rgb=landmark_vis,
        expansion_px=int(expansion_px),
        feather_radius=int(feather_radius),
        overlay_opacity=alpha,
    )
