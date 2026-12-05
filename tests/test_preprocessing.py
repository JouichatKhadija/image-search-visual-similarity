"""Tests for common image preprocessing."""

import numpy as np
import pytest

from image_search.preprocessing import (
    prepare_color_image,
    prepare_shape_image,
    preprocess_image,
)


def test_preprocess_resizes_down_without_distorting_aspect_ratio_or_mutating_input():
    image = np.full((400, 800, 3), 100, dtype=np.uint8)
    original = image.copy()

    processed = preprocess_image(image, max_dimension=256)

    assert processed.shape == (128, 256, 3)
    assert np.array_equal(image, original)


def test_preprocess_does_not_upscale_images():
    image = np.zeros((20, 40, 3), dtype=np.uint8)

    processed = preprocess_image(image, max_dimension=256)

    assert processed.shape == image.shape
    assert processed is not image


def test_prepare_color_and_shape_images_convert_from_bgr():
    red_bgr = np.array([[[0, 0, 255]]], dtype=np.uint8)

    hsv = prepare_color_image(red_bgr)
    grayscale = prepare_shape_image(red_bgr)

    assert hsv.shape == (1, 1, 3)
    assert hsv[0, 0, 0] == 0
    assert grayscale.shape == (1, 1)
    assert grayscale[0, 0] > 0


@pytest.mark.parametrize("max_dimension", [0, -1])
def test_preprocess_rejects_non_positive_maximum_dimension(max_dimension):
    with pytest.raises(ValueError, match="must be positive"):
        preprocess_image(np.zeros((2, 2, 3), dtype=np.uint8), max_dimension)


def test_preprocess_rejects_non_bgr_or_non_uint8_input():
    with pytest.raises(ValueError, match="three-channel BGR"):
        preprocess_image(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        preprocess_image(np.zeros((2, 2, 3), dtype=np.float32))
