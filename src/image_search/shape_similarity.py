"""Distance calculation for shape descriptors."""

import numpy as np


def _validate_descriptor(descriptor: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(descriptor, np.ndarray):
        raise TypeError(f"{name} descriptor must be a NumPy array")
    if descriptor.ndim != 1 or descriptor.size == 0:
        raise ValueError(f"{name} descriptor must be a non-empty vector")
    if not np.issubdtype(descriptor.dtype, np.number) or np.iscomplexobj(descriptor):
        raise ValueError(f"{name} descriptor must contain real numeric values")
    if not np.isfinite(descriptor).all():
        raise ValueError(f"{name} descriptor must contain only finite values")
    return descriptor.astype(np.float64, copy=False)


def estimate_shape_distance_scale(
    reference_descriptors: np.ndarray,
) -> np.ndarray:
    """Estimate per-feature standard deviations from reference descriptors."""
    if not isinstance(reference_descriptors, np.ndarray):
        raise TypeError("Reference descriptors must be a NumPy array")
    if reference_descriptors.ndim != 2 or min(reference_descriptors.shape) == 0:
        raise ValueError("Reference descriptors must be a non-empty 2D array")
    if (
        not np.issubdtype(reference_descriptors.dtype, np.number)
        or np.iscomplexobj(reference_descriptors)
    ):
        raise ValueError("Reference descriptors must contain real numeric values")
    if not np.isfinite(reference_descriptors).all():
        raise ValueError("Reference descriptors must contain only finite values")

    scale = np.std(reference_descriptors.astype(np.float64), axis=0)
    scale[scale == 0] = 1.0
    return scale


def shape_distance(
    query_descriptor: np.ndarray,
    reference_descriptor: np.ndarray,
    *,
    feature_scale: np.ndarray,
) -> float:
    """Return reference-standardized Euclidean descriptor distance.

    ``feature_scale`` must be estimated once from reference descriptors and
    reused for each query/reference comparison. A lower distance is more similar.
    """
    query = _validate_descriptor(query_descriptor, "Query")
    reference = _validate_descriptor(reference_descriptor, "Reference")
    if query.shape != reference.shape:
        raise ValueError(
            "Query and reference descriptors must have the same shape"
        )
    scale = _validate_descriptor(feature_scale, "Feature scale")
    if scale.shape != query.shape or np.any(scale <= 0):
        raise ValueError("Feature scale must match descriptors and be positive")
    return float(np.linalg.norm((query - reference) / scale))


def shape_distances(
    query_descriptor: np.ndarray,
    reference_descriptors: np.ndarray,
    *,
    feature_scale: np.ndarray,
) -> np.ndarray:
    """Vectorize standardized Euclidean distance across reference descriptors."""
    query = _validate_descriptor(query_descriptor, "Query")
    if not isinstance(reference_descriptors, np.ndarray):
        raise TypeError("Reference descriptors must be a NumPy array")
    if reference_descriptors.ndim != 2 or reference_descriptors.shape[1] == 0:
        raise ValueError("Reference descriptors must be a non-empty 2D array")
    if (
        not np.issubdtype(reference_descriptors.dtype, np.number)
        or np.iscomplexobj(reference_descriptors)
    ):
        raise ValueError("Reference descriptors must contain real numeric values")
    references = reference_descriptors.astype(np.float64, copy=False)
    if not np.isfinite(references).all():
        raise ValueError("Reference descriptors must contain only finite values")
    if query.shape[0] != references.shape[1]:
        raise ValueError(
            "Query and reference descriptors must have the same feature shape"
        )
    scale = _validate_descriptor(feature_scale, "Feature scale")
    if scale.shape != query.shape or np.any(scale <= 0):
        raise ValueError("Feature scale must match descriptors and be positive")
    return np.linalg.norm((references - query) / scale, axis=1)
