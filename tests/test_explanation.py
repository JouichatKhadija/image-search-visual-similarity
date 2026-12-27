"""Tests for the visual explanations of color and shape descriptors."""

import cv2
import numpy as np
import pytest

from image_search.explanation import contour_view, dominant_colors, draw_contour


def _object_image():
    image = np.full((100, 160, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 30), (99, 79), (0, 0, 255), -1)
    return image


def test_dominant_colors_follow_the_retrieval_histogram():
    colors = dominant_colors(_object_image())

    assert len(colors) == 2
    assert colors[0].share == pytest.approx(1 - 3000 / 16000, abs=1e-4)
    assert colors[1].share == pytest.approx(3000 / 16000, abs=1e-4)
    red, green, blue = (int(colors[1].hex[i : i + 2], 16) for i in (1, 3, 5))
    assert red > 200 and green < 60 and blue < 60


def test_dominant_colors_reject_an_invalid_limit():
    with pytest.raises(ValueError, match="limit"):
        dominant_colors(_object_image(), limit=0)


def test_contour_view_locates_the_object():
    view = contour_view(_object_image())

    assert view is not None
    assert (view.width, view.height) == (160, 100)
    assert cv2.boundingRect(np.array(view.points)) == (40, 30, 60, 50)


def test_images_without_a_contour_are_flagged_and_left_unchanged():
    image = np.full((40, 40, 3), 120, dtype=np.uint8)

    assert contour_view(image) is None
    assert np.array_equal(draw_contour(image), image)


def test_drawing_a_contour_does_not_modify_the_source():
    image = _object_image()
    original = image.copy()

    traced = draw_contour(image)

    assert traced.shape == image.shape
    assert not np.array_equal(traced, original)
    assert np.array_equal(image, original)
