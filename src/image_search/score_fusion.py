"""Fusion of independently ranked descriptor distances."""

import numpy as np


def _validate_distances(distances: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(distances, np.ndarray):
        raise TypeError(f"{name} distances must be a NumPy array")
    if distances.ndim != 1 or distances.size == 0:
        raise ValueError(f"{name} distances must be a non-empty vector")
    if (
        not np.issubdtype(distances.dtype, np.number)
        or np.iscomplexobj(distances)
    ):
        raise ValueError(f"{name} distances must contain real numeric values")
    values = distances.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} distances must contain only finite values")
    return values


def normalize_distance_ranks(distances: np.ndarray) -> np.ndarray:
    """Map lower-is-better distances to tie-aware ranks between zero and one."""
    values = _validate_distances(distances, "Descriptor")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    group_starts = np.cumsum(counts) - counts
    average_ranks = group_starts + (counts - 1) / 2
    if values.size == 1:
        return np.zeros(1, dtype=np.float64)
    return average_ranks[inverse] / (values.size - 1)


def fuse_distance_ranks(
    color_distances: np.ndarray,
    shape_distances: np.ndarray,
) -> np.ndarray:
    """Return an equal-weight rank-fusion score; zero is the best possible rank."""
    color = _validate_distances(color_distances, "Color")
    shape = _validate_distances(shape_distances, "Shape")
    if color.shape != shape.shape:
        raise ValueError("Color and shape distances must contain the same images")
    return (
        normalize_distance_ranks(color) + normalize_distance_ranks(shape)
    ) / 2
