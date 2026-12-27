"""Tests for color histogram comparison."""

import numpy as np
import pytest

from image_search.color_similarity import (
    HISTOGRAM_METRICS,
    color_distance,
    color_similarity,
    histogram_metric_lower_is_better,
    histogram_metric_score,
    histogram_metric_scores,
)


def test_color_distance_is_zero_for_identical_histograms():
    histogram = np.array([0.25, 0.75], dtype=np.float32)
    assert color_distance(histogram, histogram) == pytest.approx(0.0)
    assert color_similarity(histogram, histogram) == pytest.approx(1.0)


def test_color_distance_is_larger_for_different_histograms():
    red = np.array([1.0, 0.0], dtype=np.float32)
    blue = np.array([0.0, 1.0], dtype=np.float32)
    assert color_distance(red, blue) == pytest.approx(1.0)
    assert color_similarity(red, blue) == pytest.approx(0.0)


def test_color_distance_rejects_incompatible_histograms():
    with pytest.raises(ValueError, match="same shape"):
        color_distance(
            np.ones(2, dtype=np.float32),
            np.ones(3, dtype=np.float32),
        )


def test_color_distance_rejects_invalid_values():
    with pytest.raises(ValueError, match="finite"):
        color_distance(
            np.array([np.nan], dtype=np.float32),
            np.ones(1, dtype=np.float32),
        )


def test_supported_histogram_metrics_have_expected_directions():
    assert set(HISTOGRAM_METRICS) == {
        "bhattacharyya",
        "intersection",
        "correlation",
        "chi_square",
    }
    assert histogram_metric_lower_is_better("bhattacharyya")
    assert histogram_metric_lower_is_better("chi_square")
    assert not histogram_metric_lower_is_better("intersection")
    assert not histogram_metric_lower_is_better("correlation")


def test_histogram_metric_scores_compare_identical_and_different_histograms():
    identical = np.array([0.25, 0.75], dtype=np.float32)
    different = np.array([0.75, 0.25], dtype=np.float32)

    assert histogram_metric_score(
        identical,
        identical,
        metric="intersection",
    ) == pytest.approx(1.0)
    assert histogram_metric_score(
        identical,
        different,
        metric="intersection",
    ) == pytest.approx(0.5)
    assert histogram_metric_score(
        identical,
        identical,
        metric="bhattacharyya",
    ) == pytest.approx(0.0)


def test_histogram_metric_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unsupported"):
        histogram_metric_score(
            np.ones(2, dtype=np.float32),
            np.ones(2, dtype=np.float32),
            metric="unknown",
        )


def test_vectorized_histogram_metrics_match_pairwise_scores():
    query = np.array([0.25, 0.75], dtype=np.float32)
    references = np.array(
        [[0.25, 0.75], [0.75, 0.25]],
        dtype=np.float32,
    )
    for metric in HISTOGRAM_METRICS:
        vectorized = histogram_metric_scores(
            query,
            references,
            metric=metric,
        )
        pairwise = np.array(
            [
                histogram_metric_score(query, reference, metric=metric)
                for reference in references
            ]
        )
        assert vectorized == pytest.approx(pairwise, abs=1e-6)


def test_vectorized_bhattacharyya_matches_opencv_and_is_zero_for_identical_images():
    generator = np.random.default_rng(42)
    histograms = generator.random((20, 512)).astype(np.float32)
    histograms /= histograms.sum(axis=1, keepdims=True)

    distances = histogram_metric_scores(
        histograms[0],
        histograms,
        metric="bhattacharyya",
    )

    assert distances[0] == 0.0
    assert np.allclose(
        distances[1:],
        [color_distance(histograms[0], reference) for reference in histograms[1:]],
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "histogram",
    [
        np.zeros((2, 2), dtype=np.float32),
        np.array([], dtype=np.float32),
        np.array([1j, 0]),
        np.array([np.nan, 1], dtype=np.float32),
        np.array([-1, 2], dtype=np.float32),
    ],
)
def test_color_distance_rejects_unusable_histograms(histogram):
    with pytest.raises(ValueError):
        color_distance(histogram, np.array([0.5, 0.5], dtype=np.float32))
