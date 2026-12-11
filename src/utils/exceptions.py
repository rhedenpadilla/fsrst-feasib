"""
Module: exceptions.py

Purpose:
    Defines custom, beginner-friendly exception classes for the FSRST and
    MediaPipe facial enhancement prototype.

Main responsibilities:
    - Provide specific error types for image loading, ROI validation, device
      compatibility, FSRST checkpoint/inference issues, and MediaPipe failures.
    - Make error messages clear and actionable for both users and developers.

Important classes:
    - PrototypeError: Base exception class for all application errors.
    - ImageValidationError: Raised when an image file is missing, unreadable,
      or in an unsupported format.
    - ROIValidationError: Raised when a selected facial region is invalid or
      too small.
    - DeviceCompatibilityError: Raised when a requested device (such as CUDA)
      is unavailable or incompatible.
    - CheckpointError: Raised when an FSRST checkpoint is missing or invalid.
    - ModelInferenceError: Raised when FSRST inference fails (including OOM).
    - MediaPipeError: Raised when MediaPipe model loading or detection fails.

Used by:
    - All backend modules in `src/core/` and `src/utils/validators.py`.
    - GUI workers and main window to display understandable error messages.

Inputs / Outputs:
    - Receives descriptive error message strings and optional details.
    - Raises structured Python exceptions caught by the GUI or tests.
"""


class PrototypeError(Exception):
    """Base exception for all errors raised by this prototype application."""


class ImageValidationError(PrototypeError):
    """Raised when an input image file fails format, existence, or size checks."""


class ROIValidationError(PrototypeError):
    """Raised when a manually selected Region of Interest (ROI) is invalid."""


class DeviceCompatibilityError(PrototypeError):
    """Raised when the requested compute device (e.g., CUDA) cannot be used."""


class CheckpointError(PrototypeError):
    """Raised when an FSRST checkpoint file is missing, corrupt, or incompatible."""


class ModelInferenceError(PrototypeError):
    """Raised when running FSRST model inference fails (e.g., out of memory)."""


class MediaPipeError(PrototypeError):
    """Raised when MediaPipe Face Landmarker initialization or detection fails."""
