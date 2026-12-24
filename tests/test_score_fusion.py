"""Tests for equal-weight color and shape score fusion."""

import numpy as np
import pytest

from image_search.score_fusion import fuse_distance_ranks, normalize_distance_ranks


def test_normalize_distance_ranks_preserves_order_and_ties():
    distances = np.array([4.0, 1.0, 1.0, 3.0])

    assert normalize_distance_ranks(distances) == pytest.approx(
        [1.0, 1 / 6, 1 / 6, 2 / 3]
    )


def test_fuse_distance_ranks_gives_both_descriptors_equal_influence():
    scores = fuse_distance_ranks(
        np.array([0.0, 1.0, 2.0]),
        np.array([2.0, 1.0, 0.0]),
    )

    assert scores == pytest.approx([0.5, 0.5, 0.5])


@pytest.mark.parametrize(
    ("color", "shape", "message"),
    [
        (np.array([]), np.array([]), "non-empty"),
        (np.array([0.0]), np.array([0.0, 1.0]), "same images"),
        (np.array([np.nan]), np.array([0.0]), "finite"),
    ],
)
def test_fuse_distance_ranks_rejects_invalid_scores(color, shape, message):
    with pytest.raises(ValueError, match=message):
        fuse_distance_ranks(color, shape)
