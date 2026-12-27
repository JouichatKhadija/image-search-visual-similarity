"""Tests for contour-based Hu feature extraction."""

import cv2
import numpy as np
import pytest

from image_search.shape_features import (
    FOURIER_HARMONIC_COUNT,
    extract_shape_features,
    extract_shape_features_from_bgr,
    extract_shape_fourier_features_from_bgr,
    prepare_shape_mask,
    prepare_shape_mask_from_bgr,
    select_shape_contour_from_bgr,
)


def _rectangle_image(height: int, width: int) -> np.ndarray:
    image = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(image, (width // 4, height // 4), (3 * width // 4, 3 * height // 4), 255, -1)
    return image


def test_prepare_shape_mask_uses_otsu_and_returns_binary_image():
    image = _rectangle_image(80, 120)

    mask = prepare_shape_mask(image)

    assert mask.shape == image.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}


def test_extract_shape_features_returns_finite_seven_value_hu_descriptor():
    descriptor = extract_shape_features(_rectangle_image(80, 120))

    assert descriptor is not None
    assert descriptor.shape == (7,)
    assert descriptor.dtype == np.float32
    assert np.isfinite(descriptor).all()


def test_border_color_mask_isolates_a_contrasting_center_object():
    image = np.full((100, 140, 3), (190, 190, 190), dtype=np.uint8)
    cv2.circle(image, (70, 50), 25, (20, 40, 220), -1)

    mask = prepare_shape_mask_from_bgr(image)
    descriptor = extract_shape_features_from_bgr(image)

    assert mask is not None
    assert mask[50, 70] == 255
    assert mask[5, 5] == 0
    assert descriptor is not None
    assert descriptor.shape == (7,)
    assert np.isfinite(descriptor).all()


def test_color_shape_extraction_returns_none_for_uniform_images():
    image = np.full((40, 60, 3), (100, 100, 100), dtype=np.uint8)

    assert prepare_shape_mask_from_bgr(image) is None
    assert extract_shape_features_from_bgr(image) is None


def test_fourier_descriptor_is_rotation_and_translation_invariant():
    image = np.full((180, 180, 3), (190, 190, 190), dtype=np.uint8)
    polygon = np.array(
        [[45, 50], [105, 38], [132, 85], [106, 132], [55, 119], [35, 83]],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [polygon], (20, 40, 220))
    translated = cv2.warpAffine(
        image,
        np.array([[1, 0, 8], [0, 1, -6]], dtype=np.float32),
        (180, 180),
        borderValue=(190, 190, 190),
    )

    original_descriptor = extract_shape_fourier_features_from_bgr(image)
    translated_descriptor = extract_shape_fourier_features_from_bgr(translated)
    rotated_descriptor = extract_shape_fourier_features_from_bgr(
        cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    )

    assert original_descriptor is not None
    assert original_descriptor.shape == (2 * FOURIER_HARMONIC_COUNT,)
    assert np.isfinite(original_descriptor).all()
    assert np.allclose(original_descriptor, translated_descriptor, atol=0.01)
    assert np.allclose(original_descriptor, rotated_descriptor, atol=0.01)


def test_fourier_descriptor_keeps_harmonics_of_both_signs():
    circle = np.full((200, 200, 3), 230, dtype=np.uint8)
    cv2.circle(circle, (100, 100), 70, (20, 40, 60), -1)
    ellipse = np.full((200, 200, 3), 230, dtype=np.uint8)
    cv2.ellipse(ellipse, (100, 100), (80, 35), 0, 0, 360, (20, 40, 60), -1)

    circle_descriptor = extract_shape_fourier_features_from_bgr(circle)
    ellipse_descriptor = extract_shape_fourier_features_from_bgr(ellipse)

    first_negative = FOURIER_HARMONIC_COUNT
    assert circle_descriptor[first_negative] == pytest.approx(1, abs=0.01)
    assert np.delete(circle_descriptor, first_negative).max() < 0.05
    assert ellipse_descriptor[0] > 0.2
    assert ellipse_descriptor[first_negative] < 0.98


def test_dual_polarity_strategy_ignores_a_circular_background_touching_the_frame():
    size = 200
    object_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(object_mask, (55, 65), (87, 140), 255, -1)
    cv2.rectangle(object_mask, (113, 65), (145, 140), 255, -1)
    cv2.rectangle(object_mask, (87, 90), (113, 108), 255, -1)

    query = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.circle(query, (100, 100), 100, (190, 190, 190), -1)
    query[object_mask > 0] = (20, 20, 20)
    reference = np.full((size, size, 3), (190, 190, 190), dtype=np.uint8)
    reference[object_mask > 0] = (20, 20, 20)

    query_descriptor = extract_shape_fourier_features_from_bgr(
        query,
        contour_strategy="dual_polarity",
    )
    reference_descriptor = extract_shape_fourier_features_from_bgr(
        reference,
        contour_strategy="dual_polarity",
    )

    assert query_descriptor is not None
    assert reference_descriptor is not None
    assert np.allclose(query_descriptor, reference_descriptor, atol=0.02)


def test_fourier_descriptor_returns_none_for_uniform_images():
    image = np.full((40, 60, 3), (100, 100, 100), dtype=np.uint8)

    assert extract_shape_fourier_features_from_bgr(image) is None


def test_extract_shape_features_is_stable_for_scaled_rectangle_shapes():
    first = extract_shape_features(_rectangle_image(80, 120))
    scaled = extract_shape_features(_rectangle_image(160, 240))

    assert first is not None
    assert scaled is not None
    assert np.allclose(first, scaled, atol=0.1)


def test_extract_shape_features_returns_none_when_no_reliable_contour_exists():
    assert extract_shape_features(np.zeros((40, 40), dtype=np.uint8)) is None


def test_shape_feature_extraction_rejects_invalid_grayscale_inputs():
    with pytest.raises(ValueError, match="non-empty grayscale"):
        extract_shape_features(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        prepare_shape_mask(np.zeros((10, 10), dtype=np.float32))


def test_color_shape_extraction_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="three-channel BGR"):
        extract_shape_features_from_bgr(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        prepare_shape_mask_from_bgr(np.zeros((10, 10, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="three-channel BGR"):
        extract_shape_fourier_features_from_bgr(np.zeros((10, 10), dtype=np.uint8))


def test_primary_contour_is_the_largest_reliable_one():
    image = np.full((100, 140, 3), (190, 190, 190), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (25, 25), (20, 40, 220), -1)
    cv2.rectangle(image, (50, 30), (110, 80), (20, 40, 220), -1)

    selected = select_shape_contour_from_bgr(image)

    assert selected is not None
    assert selected.source == "border_lab"
    assert cv2.boundingRect(selected.points) == (50, 30, 61, 51)
    assert selected.area_fraction == pytest.approx(60 * 50 / 14000)


def test_unreliably_small_contours_are_flagged_instead_of_described():
    image = np.full((200, 200, 3), (190, 190, 190), dtype=np.uint8)
    cv2.rectangle(image, (100, 100), (104, 104), (20, 40, 220), -1)

    assert select_shape_contour_from_bgr(image) is None
    assert extract_shape_features_from_bgr(image) is None
    assert extract_shape_fourier_features_from_bgr(image) is None


def test_contour_selection_rejects_unknown_strategies():
    with pytest.raises(ValueError, match="contour strategy"):
        select_shape_contour_from_bgr(
            np.zeros((10, 10, 3), dtype=np.uint8),
            contour_strategy="unknown",
        )
