"""Tests for local semantic category resolution and ranking."""

import numpy as np
import pytest

from image_search.semantic_features import (
    resolve_semantic_target,
    semantic_cosine_distances,
)


def test_semantic_target_maps_mug_predictions_to_local_cup_category():
    probabilities = np.array([0.05, 0.7, 0.25], dtype=np.float32)
    labels = {
        0: "watch",
        1: "coffee mug",
        2: "oil filter",
    }

    target = resolve_semantic_target(probabilities, labels, {"cup", "watch"})

    assert target.category == "cup"
    assert target.display_name == "tasse"
    assert target.folder_label == "cup"


@pytest.mark.parametrize(
    ("label", "category", "display_name"),
    [
        ("Granny Smith", "apple", "pomme"),
        ("telescope, radio reflector", "telescope", "télescope"),
    ],
)
def test_semantic_target_reports_supported_concept_without_local_images(
    label,
    category,
    display_name,
):
    target = resolve_semantic_target(
        np.array([1.0], dtype=np.float32),
        {0: label},
        {"cup", "watch"},
    )

    assert target.category == category
    assert target.display_name == display_name
    assert target.folder_label is None


def test_semantic_cosine_distances_rank_matching_probability_vectors_first():
    query = np.array([0.8, 0.2], dtype=np.float32)
    references = np.array(
        [
            [0.1, 0.9],
            [0.8, 0.2],
        ],
        dtype=np.float32,
    )

    distances = semantic_cosine_distances(query, references)

    assert distances[1] == pytest.approx(0.0)
    assert distances[0] > distances[1]


def test_semantic_cosine_distances_reject_incompatible_feature_sizes():
    with pytest.raises(ValueError, match="incompatible dimensions"):
        semantic_cosine_distances(
            np.ones(3, dtype=np.float32),
            np.ones((2, 4), dtype=np.float32),
        )
