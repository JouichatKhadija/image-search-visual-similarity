"""Tests for ranked-label retrieval metrics."""

import pytest

from image_search.evaluation import evaluate_ranked_labels


def test_evaluate_ranked_labels_calculates_top_k_and_micro_precision():
    metrics = evaluate_ranked_labels(
        ["cat", "dog"],
        [
            ["cat", "dog", "cat", "cat", "dog"],
            ["cat", "dog", "dog", "cat", "cat"],
        ],
        cutoffs=(1, 3),
    )

    assert metrics["top_1_accuracy"] == pytest.approx(0.5)
    assert metrics["precision_at_1"] == pytest.approx(0.5)
    assert metrics["top_3_accuracy"] == pytest.approx(1.0)
    assert metrics["precision_at_3"] == pytest.approx(4 / 6)


@pytest.mark.parametrize(
    ("queries", "rankings", "cutoffs", "message"),
    [
        ([], [], (1,), "At least one query"),
        (["cat"], [], (1,), "Each query"),
        (["cat"], [["cat"]], (0,), "positive integers"),
        (["cat"], [["cat"]], (1, 1), "unique"),
        (["cat"], [["cat"]], (2,), "cannot exceed"),
        (["cat", "dog"], [["cat"], ["dog", "cat"]], (1,), "same number"),
    ],
)
def test_evaluate_ranked_labels_rejects_invalid_inputs(
    queries,
    rankings,
    cutoffs,
    message,
):
    with pytest.raises(ValueError, match=message):
        evaluate_ranked_labels(queries, rankings, cutoffs=cutoffs)
