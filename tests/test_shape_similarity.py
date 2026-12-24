"""Tests for shape descriptor distance calculation."""

import numpy as np
import pytest

from image_search.shape_similarity import (
    estimate_shape_distance_scale,
    shape_distance,
    shape_distances,
)


def test_shape_distance_is_zero_for_identical_descriptors():
    descriptor = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    scale = np.ones(3, dtype=np.float32)

    assert (
        shape_distance(
            descriptor,
            descriptor.copy(),
            feature_scale=scale,
        )
        == 0.0
    )


def test_shape_distances_matches_pairwise_distances():
    query = np.array([1.0, 2.0], dtype=np.float32)
    references = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    scale = np.array([1.0, 2.0], dtype=np.float32)

    vectorized = shape_distances(
        query,
        references,
        feature_scale=scale,
    )
    pairwise = np.array(
        [
            shape_distance(query, reference, feature_scale=scale)
            for reference in references
        ]
    )

    assert vectorized == pytest.approx(pairwise)


def test_shape_distance_standardizes_moments_by_reference_scales():
    query = np.array([0.0, 0.0], dtype=np.float32)
    reference = np.array([3.0, 4.0], dtype=np.float32)
    scale = np.array([3.0, 4.0], dtype=np.float32)

    assert shape_distance(query, reference, feature_scale=scale) == pytest.approx(
        np.sqrt(2.0)
    )


def test_estimate_shape_distance_scale_uses_reference_standard_deviation():
    references = np.array(
        [
            [1.0, 5.0, 3.0],
            [3.0, 5.0, 3.0],
            [5.0, 5.0, 3.0],
        ],
        dtype=np.float32,
    )

    scale = estimate_shape_distance_scale(references)

    assert np.allclose(scale, [np.sqrt(8.0 / 3.0), 1.0, 1.0])


@pytest.mark.parametrize(
    ("query", "reference", "message"),
    [
        (np.array([]), np.array([1.0]), "non-empty vector"),
        (np.array([[1.0]]), np.array([1.0]), "non-empty vector"),
        (np.array([np.nan]), np.array([1.0]), "finite values"),
        (np.array([1.0]), np.array([1.0, 2.0]), "same shape"),
    ],
)
def test_shape_distance_rejects_invalid_or_incompatible_descriptors(
    query,
    reference,
    message,
):
    with pytest.raises(ValueError, match=message):
        shape_distance(query, reference, feature_scale=np.ones(1))


def test_shape_distance_rejects_non_array_descriptors():
    with pytest.raises(TypeError, match="NumPy array"):
        shape_distance([1.0], np.array([1.0]), feature_scale=np.ones(1))


@pytest.mark.parametrize(
    ("references", "exception", "message"),
    [
        (np.array([]), ValueError, "non-empty 2D"),
        (np.array([[np.inf]]), ValueError, "finite values"),
        (np.array([["x"]]), ValueError, "real numeric"),
    ],
)
def test_estimate_shape_distance_scale_rejects_invalid_reference_data(
    references,
    exception,
    message,
):
    with pytest.raises(exception, match=message):
        estimate_shape_distance_scale(references)


def test_shape_distance_rejects_invalid_feature_scales():
    descriptor = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="must match"):
        shape_distance(
            descriptor,
            descriptor,
            feature_scale=np.ones(1),
        )
    with pytest.raises(ValueError, match="must match"):
        shape_distance(
            descriptor,
            descriptor,
            feature_scale=np.array([1.0, 0.0]),
        )
