"""Score ordering and Top-K result selection."""

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np


@dataclass(frozen=True)
class RankedResult:
    """One image identifier and its comparison score."""

    image_id: str
    score: float


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    return top_k


def _validate_scores(scores: Sequence[float]) -> list[float]:
    if isinstance(scores, (str, bytes)):
        raise TypeError("scores must be a sequence of numbers")
    try:
        values = [float(score) for score in scores]
    except (TypeError, ValueError) as exc:
        raise TypeError("scores must be a sequence of numbers") from exc

    for value in values:
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("scores must contain only finite values")
    return values


def rank_indices(
    scores: Sequence[float],
    *,
    top_k: int,
    lower_is_better: bool = True,
) -> list[int]:
    """Return stable indices ordered by score, limited to Top-K."""
    top_k = _validate_top_k(top_k)
    values = _validate_scores(scores)
    if not isinstance(lower_is_better, bool):
        raise TypeError("lower_is_better must be a boolean")

    array = np.asarray(values, dtype=np.float64)
    ordered = np.argsort(
        array if lower_is_better else -array,
        kind="stable",
    )
    return ordered[:top_k].tolist()


def rank_scores(
    scores: Sequence[float],
    *,
    top_k: int,
    lower_is_better: bool = True,
) -> list[tuple[int, float]]:
    """Return (index, score) pairs in rank order."""
    values = _validate_scores(scores)
    indices = rank_indices(
        values,
        top_k=top_k,
        lower_is_better=lower_is_better,
    )
    return [(index, values[index]) for index in indices]


def rank_results(
    image_ids: Sequence[str],
    scores: Sequence[float],
    *,
    top_k: int,
    lower_is_better: bool = True,
) -> list[RankedResult]:
    """Return stable ranked image IDs and scores."""
    if isinstance(image_ids, (str, bytes)):
        raise TypeError("image_ids must be a sequence")
    ids = list(image_ids)
    values = _validate_scores(scores)
    if len(ids) != len(values):
        raise ValueError("image_ids and scores must have the same length")

    return [
        RankedResult(image_id=ids[index], score=score)
        for index, score in rank_scores(
            values,
            top_k=top_k,
            lower_is_better=lower_is_better,
        )
    ]


select_top_k = rank_results
