"""Support for evaluating retrieval relevance and execution time."""

from collections.abc import Sequence


def evaluate_ranked_labels(
    query_labels: Sequence[str],
    ranked_reference_labels: Sequence[Sequence[str]],
    *,
    cutoffs: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Calculate Top-K accuracy and micro Precision@K for ranked class labels.

    An item is relevant when its reference label equals the query label.
    Top-K accuracy is the fraction of queries with at least one relevant result
    in the first K. Precision@K is the total relevant results in the first K,
    divided by ``query_count * K``.
    """
    if len(query_labels) == 0:
        raise ValueError("At least one query label is required")
    if len(query_labels) != len(ranked_reference_labels):
        raise ValueError("Each query must have one ranked reference-label list")
    if not cutoffs or any(
        isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in cutoffs
    ):
        raise ValueError("Cutoffs must be positive integers")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Cutoffs must be unique")

    result_depths = {len(labels) for labels in ranked_reference_labels}
    if len(result_depths) != 1:
        raise ValueError("Each query must have the same number of ranked results")
    result_depth = next(iter(result_depths))
    if any(k > result_depth for k in cutoffs):
        raise ValueError("Cutoffs cannot exceed the number of ranked results")

    metrics: dict[str, float] = {}
    for k in cutoffs:
        hits = [
            [reference_label == query_label for reference_label in references[:k]]
            for query_label, references in zip(
                query_labels,
                ranked_reference_labels,
            )
        ]
        metrics[f"top_{k}_accuracy"] = sum(any(query_hits) for query_hits in hits) / len(
            query_labels
        )
        metrics[f"precision_at_{k}"] = sum(
            sum(query_hits) for query_hits in hits
        ) / (len(query_labels) * k)
    return metrics
