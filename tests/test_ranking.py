"""Tests for stable score ranking and Top-K selection."""

import pytest

from image_search.ranking import rank_indices, rank_results


def test_rank_indices_sorts_distance_scores_with_stable_ties():
    assert rank_indices([0.4, 0.1, 0.1, 0.9], top_k=3) == [1, 2, 0]


def test_rank_results_sorts_similarity_scores_and_limits_top_k():
    ranked = rank_results(
        ["a", "b", "c"],
        [0.2, 0.9, 0.7],
        top_k=2,
        lower_is_better=False,
    )
    assert [(result.image_id, result.score) for result in ranked] == [
        ("b", 0.9),
        ("c", 0.7),
    ]


def test_rank_results_returns_all_available_items_when_k_is_larger():
    ranked = rank_results(["a", "b"], [2.0, 1.0], top_k=5)
    assert [result.image_id for result in ranked] == ["b", "a"]


@pytest.mark.parametrize(
    ("scores", "top_k", "message"),
    [
        ([float("nan")], 1, "finite"),
        ([1.0], 0, "positive"),
    ],
)
def test_rank_results_rejects_invalid_inputs(scores, top_k, message):
    with pytest.raises(ValueError, match=message):
        rank_results(["a"], scores, top_k=top_k)


def test_rank_results_rejects_mismatched_ids_and_scores():
    with pytest.raises(ValueError, match="same length"):
        rank_results(["a", "b"], [1.0], top_k=1)
