"""HSV histogram feature extraction."""

import cv2
import numpy as np

from image_search.preprocessing import prepare_color_image

HISTOGRAM_BINS = (8, 8, 8)
HISTOGRAM_RANGES = (0, 180, 0, 256, 0, 256)


def _validate_hsv_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("HSV image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("HSV image must be a non-empty three-channel array")
    if image.dtype != np.uint8:
        raise ValueError("HSV image must use uint8 pixel values")


def extract_color_features(
    hsv_image: np.ndarray,
    *,
    bins: tuple[int, int, int] = HISTOGRAM_BINS,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a normalized 3D HSV histogram flattened into one feature vector."""
    _validate_hsv_image(hsv_image)
    if (
        not isinstance(bins, tuple)
        or len(bins) != 3
        or any(isinstance(value, bool) or not isinstance(value, int) for value in bins)
        or any(value <= 0 for value in bins)
    ):
        raise ValueError("bins must be a three-item tuple of positive integers")
    if mask is not None:
        if not isinstance(mask, np.ndarray):
            raise TypeError("mask must be a NumPy array")
        if mask.ndim != 2 or mask.shape != hsv_image.shape[:2]:
            raise ValueError("mask must match the HSV image dimensions")
        if mask.dtype != np.uint8:
            raise ValueError("mask must use uint8 pixel values")
        if not np.any(mask):
            raise ValueError("mask must select at least one pixel")

    histogram = cv2.calcHist(
        [hsv_image],
        [0, 1, 2],
        mask,
        list(bins),
        list(HISTOGRAM_RANGES),
    )
    cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram.reshape(-1).astype(np.float32)


def extract_color_features_from_bgr(
    bgr_image: np.ndarray,
    *,
    bins: tuple[int, int, int] = HISTOGRAM_BINS,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a preprocessed BGR image to HSV and extract its histogram."""
    return extract_color_features(
        prepare_color_image(bgr_image),
        bins=bins,
        mask=mask,
    )


extract_color_histogram = extract_color_features
