"""Input validation for query and reference images."""

from pathlib import Path

import cv2
import numpy as np

SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


class ImageValidationError(ValueError):
    """Raised when an image path or decoded image is invalid."""


def validate_image_path(path: str | Path) -> Path:
    """Validate an image path and return it as a Path."""
    image_path = Path(path)
    if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise ImageValidationError(
            f"Unsupported image format for {image_path}; supported formats: {supported}"
        )
    if not image_path.is_file():
        raise ImageValidationError(f"Image file does not exist: {image_path}")
    return image_path


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as a BGR uint8 array or raise a clear validation error."""
    image_path = validate_image_path(path)
    try:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ImageValidationError(f"Could not read image {image_path}: {exc}") from exc

    if image is None or image.size == 0:
        raise ImageValidationError(f"Image is unreadable or empty: {image_path}")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ImageValidationError(f"Image did not decode as a color image: {image_path}")
    return image


def decode_image_bytes(data: bytes, filename: str) -> np.ndarray:
    """Decode an uploaded image with the same rules as an image on disk."""
    if Path(filename).suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise ImageValidationError(
            f"Unsupported image format for {filename}; supported formats: {supported}"
        )
    if not data:
        raise ImageValidationError(f"Image is unreadable or empty: {filename}")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ImageValidationError(f"Could not read image {filename}: {exc}") from exc
    if image is None or image.size == 0:
        raise ImageValidationError(f"Image is unreadable or empty: {filename}")
    return image
