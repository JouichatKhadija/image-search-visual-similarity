"""Tests for normalized HSV histogram extraction."""

import cv2
import numpy as np
import pytest

from image_search.color_features import (
    HISTOGRAM_BINS,
    extract_color_features,
    extract_color_features_from_bgr,
)


def test_extract_color_features_returns_normalized_flattened_histogram():
    hsv = np.zeros((10, 10, 3), dtype=np.uint8)
    hsv[:, :, 0] = 0
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = 255

    histogram = extract_color_features(hsv)

    assert histogram.shape == (np.prod(HISTOGRAM_BINS),)
    assert histogram.dtype == np.float32
    assert histogram.sum() == pytest.approx(1.0)


def test_extract_color_features_from_bgr_converts_to_hsv():
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255

    histogram = extract_color_features_from_bgr(bgr)

    assert histogram.sum() == pytest.approx(1.0)
    assert histogram.max() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.zeros((10, 10), dtype=np.uint8), "three-channel"),
        (np.zeros((10, 10, 3), dtype=np.float32), "uint8"),
    ],
)
def test_extract_color_features_rejects_invalid_images(image, message):
    with pytest.raises(ValueError, match=message):
        extract_color_features(image)


def test_extract_color_features_rejects_invalid_bins():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="positive integers"):
        extract_color_features(image, bins=(8, 8, 0))
