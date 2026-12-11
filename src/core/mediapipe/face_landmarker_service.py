"""
Module: face_landmarker_service.py

Purpose:
    Integrates the official MediaPipe Face Landmarker Tasks API to detect
    facial landmarks on still images and extract the ordered face-oval boundary.

Main responsibilities:
    - Validate and load the official `face_landmarker.task` model asset.
    - Run MediaPipe Face Landmarker in `IMAGE` mode on either the full Target
      Image or its manually selected Target ROI crop.
    - Convert normalized landmark coordinates `[0, 1]` into pixel coordinates.
    - Transform ROI landmark coordinates back into the original Target Image
      coordinate system when detection is run on a crop.
    - Extract an ordered face-oval polygon using
      `FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL`.

Important classes and functions:
    - FaceLandmarkResult: Dataclass storing all landmarks and the face-oval polygon.
    - FaceLandmarkerService: Manages model initialization and still-image detection.
    - order_face_oval_indices: Converts unordered edge connections into an
      ordered polygon vertex sequence.

Used by:
    - `src/core/pipeline_controller.py`
    - `tests/test_mediapipe_landmarks.py`

Inputs / Outputs:
    - Input: RGB `uint8` Target Image (and optional Target ROI tuple).
    - Output: `FaceLandmarkResult` with pixel coordinates in the original
      Target Image coordinate space.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.core.roi_manager import extract_roi, roi_points_to_original_image
from src.utils.exceptions import MediaPipeError
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)


@dataclass
class FaceLandmarkResult:
    """
    Container for MediaPipe Face Landmarker detection output.

    All pixel coordinates are in the original Target Image coordinate system.

    Attributes:
        face_detected: True if at least one face was detected.
        landmarks_px: Array of shape `(N, 2)` containing `(x, y)` pixel coords.
        face_oval_polygon_px: Array of shape `(M, 2)` forming an ordered closed
            polygon around the face oval in pixel coordinates.
        image_size: `(width, height)` of the original Target Image.
        used_roi: The `(x, y, w, h)` ROI if detection ran on a crop, else None.
        model_asset_path: Path to the `.task` model file used.
    """

    face_detected: bool
    landmarks_px: np.ndarray
    face_oval_polygon_px: np.ndarray
    image_size: Tuple[int, int]
    used_roi: Optional[Tuple[int, int, int, int]]
    model_asset_path: Path


def order_face_oval_indices(connections: Sequence[object]) -> List[int]:
    """
    Build an ordered sequence of landmark indices around the face-oval loop.

    `FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL` provides a collection of
    `(start, end)` edge connections. Walking those edges in order produces a
    clean, non-self-intersecting polygon suitable for `cv2.fillPoly`.

    Args:
        connections: Sequence of MediaPipe connection objects with `.start` and `.end`.

    Returns:
        Ordered list of landmark indices forming the face-oval boundary.
    """
    if not connections:
        return []

    adjacency: Dict[int, List[int]] = {}
    first_node: Optional[int] = None
    for conn in connections:
        u = int(conn.start)
        v = int(conn.end)
        if first_node is None:
            first_node = u
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)

    if first_node is None:
        return []

    ordered: List[int] = [first_node]
    visited = {first_node}
    current = first_node

    # Walk around the boundary loop until all connected vertices are visited.
    while True:
        neighbors = adjacency.get(current, [])
        next_node = None
        for candidate in neighbors:
            if candidate not in visited:
                next_node = candidate
                break
        if next_node is None:
            break
        ordered.append(next_node)
        visited.add(next_node)
        current = next_node

    return ordered


class FaceLandmarkerService:
    """
    Wrapper around MediaPipe's official `FaceLandmarker` Tasks API (IMAGE mode).
    """

    def __init__(
        self,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
    ) -> None:
        """
        Store detection confidence thresholds.

        Args:
            min_face_detection_confidence: Minimum confidence for face detection.
            min_face_presence_confidence: Minimum confidence for landmark presence.
        """
        self.min_face_detection_confidence = min_face_detection_confidence
        self.min_face_presence_confidence = min_face_presence_confidence

    @staticmethod
    def validate_model_asset(model_asset_path: str | Path) -> Path:
        """
        Verify that the official `face_landmarker.task` file exists on disk.

        Raises:
            MediaPipeError: If the file is missing or empty.
        """
        if not model_asset_path:
            raise MediaPipeError(
                "No MediaPipe model asset selected. Please select 'face_landmarker.task'."
            )
        path = Path(model_asset_path)
        if not path.exists() or not path.is_file():
            raise MediaPipeError(
                f"MediaPipe model asset not found: '{path}'.\n"
                f"Download the official 'face_landmarker.task' from:\n{OFFICIAL_MODEL_URL}"
            )
        if path.stat().st_size == 0:
            raise MediaPipeError(f"MediaPipe model asset file is empty: '{path}'.")
        return path

    def detect_landmarks(
        self,
        target_image_rgb: np.ndarray,
        model_asset_path: str | Path,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> FaceLandmarkResult:
        """
        Detect facial landmarks on a still Target Image (or its selected ROI).

        Args:
            target_image_rgb: Full Target Image in RGB `uint8` format `(H, W, 3)`.
            model_asset_path: Path to the official `face_landmarker.task` asset.
            roi: Optional `(x, y, w, h)` crop. When provided, MediaPipe runs on
                the cropped region and transforms coordinates back to the full
                Target Image coordinate system.

        Returns:
            `FaceLandmarkResult` with pixel coordinates in Target Image space.

        Raises:
            MediaPipeError: If MediaPipe cannot be imported, the model asset is
                missing, or detection fails.
        """
        asset_path = self.validate_model_asset(model_asset_path)

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:
            raise MediaPipeError(
                f"Failed to import MediaPipe Tasks API: {exc}"
            ) from exc

        orig_h, orig_w = target_image_rgb.shape[:2]

        # Run on the ROI crop if supplied, otherwise on the full Target Image.
        if roi is not None:
            input_rgb = extract_roi(target_image_rgb, roi)
        else:
            input_rgb = target_image_rgb

        # Ensure contiguous uint8 RGB buffer for mp.Image.
        input_rgb = np.ascontiguousarray(input_rgb, dtype=np.uint8)
        inp_h, inp_w = input_rgb.shape[:2]

        try:
            # Read model bytes in Python so Windows non-ASCII paths work reliably.
            model_bytes = asset_path.read_bytes()
            base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=self.min_face_detection_confidence,
                min_face_presence_confidence=self.min_face_presence_confidence,
            )

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=input_rgb)
            with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
                detection_result = landmarker.detect(mp_image)
        except Exception as exc:
            raise MediaPipeError(
                f"MediaPipe Face Landmarker execution failed: {exc}"
            ) from exc

        if not detection_result.face_landmarks:
            logger.warning("MediaPipe Face Landmarker found no face in the image.")
            return FaceLandmarkResult(
                face_detected=False,
                landmarks_px=np.empty((0, 2), dtype=np.float32),
                face_oval_polygon_px=np.empty((0, 2), dtype=np.int32),
                image_size=(orig_w, orig_h),
                used_roi=roi,
                model_asset_path=asset_path,
            )

        # Extract the first detected face's normalized landmarks (x, y in [0, 1]).
        raw_landmarks = detection_result.face_landmarks[0]
        points_px = np.array(
            [[lm.x * inp_w, lm.y * inp_h] for lm in raw_landmarks],
            dtype=np.float32,
        )

        # If detection ran on a cropped ROI, map coordinates back to full Target Image.
        if roi is not None:
            points_px = roi_points_to_original_image(
                points_px,
                roi=roi,
                original_image_size=(orig_w, orig_h),
            )
        else:
            points_px[:, 0] = np.clip(points_px[:, 0], 0, orig_w - 1)
            points_px[:, 1] = np.clip(points_px[:, 1], 0, orig_h - 1)

        # Build the ordered face-oval polygon using official FaceLandmarksConnections.
        oval_connections = mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL
        oval_indices = order_face_oval_indices(oval_connections)
        valid_indices = [idx for idx in oval_indices if 0 <= idx < len(points_px)]
        polygon_px = np.round(points_px[valid_indices]).astype(np.int32)

        logger.info(
            "Detected %d facial landmarks and %d face-oval vertices.",
            len(points_px),
            len(polygon_px),
        )

        return FaceLandmarkResult(
            face_detected=True,
            landmarks_px=points_px,
            face_oval_polygon_px=polygon_px,
            image_size=(orig_w, orig_h),
            used_roi=roi,
            model_asset_path=asset_path,
        )
