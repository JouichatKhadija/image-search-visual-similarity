"""Consistent common preprocessing for query and reference images."""

import cv2
import numpy as np


def _validate_bgr_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Image must be a non-empty three-channel BGR array")
    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")


def preprocess_image(image: np.ndarray, max_dimension: int = 512) -> np.ndarray:
    """Resize a BGR image to fit within max_dimension while preserving aspect ratio."""
    _validate_bgr_image(image)
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int):
        raise TypeError("max_dimension must be an integer")
    if max_dimension < 1:
        raise ValueError("max_dimension must be positive")

    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale == 1.0:
        return image.copy()

    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    return cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )


def prepare_color_image(image: np.ndarray) -> np.ndarray:
    """Convert a preprocessed BGR image to HSV for color feature extraction."""
    _validate_bgr_image(image)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def prepare_shape_image(image: np.ndarray) -> np.ndarray:
    """Convert a preprocessed BGR image to grayscale for shape preparation."""
    _validate_bgr_image(image)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
