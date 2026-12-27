"""Bhattacharyya distance calculation for normalized color histograms."""

import cv2
import numpy as np

HISTOGRAM_METRICS = (
    "bhattacharyya",
    "intersection",
    "correlation",
    "chi_square",
)
_METRIC_CODES = {
    "bhattacharyya": cv2.HISTCMP_BHATTACHARYYA,
    "intersection": cv2.HISTCMP_INTERSECT,
    "correlation": cv2.HISTCMP_CORREL,
    "chi_square": cv2.HISTCMP_CHISQR,
}


def _validate_histogram(histogram: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(histogram, np.ndarray):
        raise TypeError(f"{name} histogram must be a NumPy array")
    if histogram.ndim != 1 or histogram.size == 0:
        raise ValueError(f"{name} histogram must be a non-empty vector")
    if not np.issubdtype(histogram.dtype, np.number) or np.iscomplexobj(histogram):
        raise ValueError(f"{name} histogram must contain real numeric values")
    if not np.isfinite(histogram).all():
        raise ValueError(f"{name} histogram must contain only finite values")
    if np.any(histogram < 0):
        raise ValueError(f"{name} histogram cannot contain negative values")
    return histogram.astype(np.float32, copy=False)


def color_distance(
    query_histogram: np.ndarray,
    reference_histogram: np.ndarray,
) -> float:
    """Return Bhattacharyya distance; zero means identical histograms."""
    query = _validate_histogram(query_histogram, "Query")
    reference = _validate_histogram(reference_histogram, "Reference")
    if query.shape != reference.shape:
        raise ValueError("Query and reference histograms must have the same shape")
    return float(
        cv2.compareHist(query, reference, cv2.HISTCMP_BHATTACHARYYA)
    )


def histogram_metric_score(
    query_histogram: np.ndarray,
    reference_histogram: np.ndarray,
    *,
    metric: str,
) -> float:
    """Return a score for one supported histogram comparison metric."""
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    normalized_metric = metric.strip().lower()
    if normalized_metric not in _METRIC_CODES:
        supported = ", ".join(HISTOGRAM_METRICS)
        raise ValueError(f"Unsupported histogram metric; choose one of: {supported}")

    query = _validate_histogram(query_histogram, "Query")
    reference = _validate_histogram(reference_histogram, "Reference")
    if query.shape != reference.shape:
        raise ValueError("Query and reference histograms must have the same shape")
    return float(
        cv2.compareHist(query, reference, _METRIC_CODES[normalized_metric])
    )


def histogram_metric_scores(
    query_histogram: np.ndarray,
    reference_histograms: np.ndarray,
    *,
    metric: str,
) -> np.ndarray:
    """Vectorize one histogram metric across a reference descriptor matrix."""
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    normalized_metric = metric.strip().lower()
    if normalized_metric not in _METRIC_CODES:
        supported = ", ".join(HISTOGRAM_METRICS)
        raise ValueError(f"Unsupported histogram metric; choose one of: {supported}")

    query = _validate_histogram(query_histogram, "Query")
    if not isinstance(reference_histograms, np.ndarray):
        raise TypeError("Reference histograms must be a NumPy array")
    if reference_histograms.ndim != 2 or reference_histograms.shape[1] == 0:
        raise ValueError("Reference histograms must be a non-empty 2D array")
    if (
        not np.issubdtype(reference_histograms.dtype, np.number)
        or np.iscomplexobj(reference_histograms)
    ):
        raise ValueError("Reference histograms must contain real numeric values")
    references = reference_histograms.astype(np.float32, copy=False)
    if not np.isfinite(references).all() or np.any(references < 0):
        raise ValueError(
            "Reference histograms must contain only finite non-negative values"
        )
    if query.shape[0] != references.shape[1]:
        raise ValueError(
            "Query and reference histograms must have the same feature shape"
        )

    if normalized_metric == "bhattacharyya":
        # Same definition as OpenCV, in double precision so that identical
        # histograms have a distance of zero despite float32 rounding.
        query_roots = np.sqrt(query.astype(np.float64))
        coefficient = np.sqrt(references.astype(np.float64)) @ query_roots
        mass = np.sqrt(
            query.sum(dtype=np.float64) * references.sum(axis=1, dtype=np.float64)
        )
        similarity = np.divide(
            coefficient,
            mass,
            out=np.zeros_like(coefficient),
            where=mass > 0,
        )
        distance = np.sqrt(np.maximum(0.0, 1.0 - similarity))
        distance[distance < 1e-6] = 0.0
        return distance.astype(np.float32)
    if normalized_metric == "intersection":
        return np.minimum(query, references).sum(axis=1).astype(np.float32)
    if normalized_metric == "correlation":
        query_centered = query - query.mean()
        reference_centered = references - references.mean(axis=1, keepdims=True)
        numerator = np.sum(query_centered * reference_centered, axis=1)
        denominator = np.sqrt(
            np.sum(query_centered * query_centered)
            * np.sum(reference_centered * reference_centered, axis=1)
        )
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        ).astype(np.float32)

    denominator = np.maximum(query, np.finfo(np.float32).eps)
    return np.sum(
        (references - query) * (references - query) / denominator,
        axis=1,
    ).astype(np.float32)


def histogram_metric_lower_is_better(metric: str) -> bool:
    """Return whether a smaller metric score means a closer match."""
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    normalized_metric = metric.strip().lower()
    if normalized_metric not in HISTOGRAM_METRICS:
        supported = ", ".join(HISTOGRAM_METRICS)
        raise ValueError(f"Unsupported histogram metric; choose one of: {supported}")
    return normalized_metric in {"bhattacharyya", "chi_square"}


def color_similarity(
    query_histogram: np.ndarray,
    reference_histogram: np.ndarray,
) -> float:
    """Return a bounded similarity score derived from Bhattacharyya distance."""
    return float(
        np.clip(1.0 - color_distance(query_histogram, reference_histogram), 0.0, 1.0)
    )


compare_color_histograms = color_distance
histogram_distance = color_distance
