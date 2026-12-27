"""End-to-end retrieval workflow, independent of any user interface.

Validation, preprocessing, descriptor extraction, comparison, and ranking are
delegated to their own modules. Color and shape are the two retrieval modes of
the project; both compare the query with every usable reference image.

The ``semantic`` and ``semantic_shape`` modes rely on a pretrained neural
network. They are an optional extension outside the project scope and stay
disabled in the interfaces unless ``IMAGE_SEARCH_ENABLE_EXTENSIONS=1`` is set.
"""

import os
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from image_search.color_features import (
    HISTOGRAM_BINS,
    HISTOGRAM_RANGES,
    extract_color_features_from_bgr,
)
from image_search.color_similarity import (
    histogram_metric_lower_is_better,
    histogram_metric_scores,
)
from image_search.data import ImageRecord, load_reference_image
from image_search.feature_cache import FeatureCache
from image_search.preprocessing import preprocess_image
from image_search.ranking import rank_results
from image_search.score_fusion import fuse_distance_ranks
from image_search.semantic_features import (
    MODEL_ID,
    MODEL_REVISION,
    extract_semantic_features_from_bgr,
    load_semantic_labels,
    resolve_semantic_target,
    semantic_cosine_distances,
)
from image_search.shape_features import (
    BORDER_FRACTION,
    FOURIER_HARMONIC_COUNT,
    FOURIER_SAMPLE_COUNT,
    FOURIER_SIMPLIFICATION_FRACTION,
    MAX_FOREGROUND_AREA_FRACTION,
    MIN_FOREGROUND_AREA_FRACTION,
    MORPHOLOGY_ITERATIONS,
    MORPHOLOGY_KERNEL_SIZE,
    SHAPE_DESCRIPTORS,
    extract_shape_features_from_bgr,
    extract_shape_foreground_mask_from_bgr,
    extract_shape_fourier_features_from_bgr,
)
from image_search.shape_similarity import (
    estimate_shape_distance_scale,
    shape_distances,
)

MAX_DIMENSION = 512
PROJECT_MODES = ("color", "shape")
EXTENSION_MODES = ("semantic", "semantic_shape")
RETRIEVAL_MODES = (*PROJECT_MODES, "combined", *EXTENSION_MODES)
EXTENSIONS_VARIABLE = "IMAGE_SEARCH_ENABLE_EXTENSIONS"

COLOR_FEATURE_PARAMETERS = {
    "max_dimension": MAX_DIMENSION,
    "color_space": "HSV",
    "bins": list(HISTOGRAM_BINS),
    "ranges": list(HISTOGRAM_RANGES),
    "normalization": "L1",
    "metric": "bhattacharyya",
}
FOREGROUND_COLOR_FEATURE_PARAMETERS = {
    **COLOR_FEATURE_PARAMETERS,
    "foreground": "shape_contour_mask",
    "contour_selection": "largest_reliable_contour",
}
_CONTOUR_PARAMETERS = {
    "max_dimension": MAX_DIMENSION,
    "foreground": "border_median_lab_otsu_with_grayscale_otsu_fallback",
    "contour_selection": "largest_reliable_contour",
    "border_fraction": BORDER_FRACTION,
    "distance": "lab_l2_clipped_8bit",
    "threshold": "otsu",
    "morphology_shape": "ellipse",
    "morphology_kernel_size": MORPHOLOGY_KERNEL_SIZE,
    "morphology_iterations": MORPHOLOGY_ITERATIONS,
    "min_area_fraction": MIN_FOREGROUND_AREA_FRACTION,
    "max_area_fraction": MAX_FOREGROUND_AREA_FRACTION,
}
SHAPE_FEATURE_PARAMETERS = {
    **_CONTOUR_PARAMETERS,
    "contour_simplification_fraction": FOURIER_SIMPLIFICATION_FRACTION,
    "sample_count": FOURIER_SAMPLE_COUNT,
    "harmonic_count": FOURIER_HARMONIC_COUNT,
    "harmonic_signs": "positive_and_negative",
    "normalization": "non_dc_spectrum_l2",
    "descriptor": "contour_fourier_magnitude",
}
HU_FEATURE_PARAMETERS = {
    **_CONTOUR_PARAMETERS,
    "descriptor": "signed_log_hu_moments",
}
SEMANTIC_FEATURE_PARAMETERS = {
    "model": MODEL_ID,
    "revision": MODEL_REVISION,
    "output": "imagenet_class_probabilities",
    "input_size": 224,
    "resize_shortest_edge": 256,
    "normalization": "rgb_minus_0.5_divide_0.5",
}
_NO_CONTOUR_MESSAGE = "The query image has no usable shape contour"


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked reference image and its score."""

    image_id: str
    path: Path
    filename: str
    score: float


@dataclass(frozen=True)
class RetrievalResponse:
    """Complete retrieval output for one query."""

    mode: str
    execution_seconds: float
    results: list[RetrievalResult]
    query_label: str | None = None
    compared_references: int = 0
    skipped_references: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _References:
    """Reference images with a descriptor, and those without one."""

    records: list[ImageRecord]
    matrix: np.ndarray
    skipped: list[str]


def extensions_enabled() -> bool:
    """Return whether the out-of-scope neural extension may be offered."""
    return os.environ.get(EXTENSIONS_VARIABLE, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def default_worker_count() -> int:
    """Return a moderate thread count that leaves the computer responsive."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def _validate_retrieval_inputs(
    query_image: np.ndarray,
    records: list[ImageRecord],
    mode: str,
    top_k: int,
    shape_descriptor: str,
) -> str:
    if not isinstance(query_image, np.ndarray):
        raise TypeError("query_image must be a NumPy array")
    if query_image.ndim != 3 or query_image.shape[2] != 3 or query_image.size == 0:
        raise ValueError("query_image must be a non-empty three-channel BGR array")
    if query_image.dtype != np.uint8:
        raise ValueError("query_image must use uint8 pixel values")
    if not records:
        raise ValueError("Reference dataset is empty")
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    normalized_mode = mode.strip().lower()
    if normalized_mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of: {', '.join(RETRIEVAL_MODES)}")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if shape_descriptor not in SHAPE_DESCRIPTORS:
        raise ValueError(
            f"shape_descriptor must be one of: {', '.join(SHAPE_DESCRIPTORS)}"
        )
    return normalized_mode


def _shape_features(image: np.ndarray, shape_descriptor: str) -> np.ndarray | None:
    if shape_descriptor == "hu":
        return extract_shape_features_from_bgr(image)
    return extract_shape_fourier_features_from_bgr(image)


def _foreground_color_features(image: np.ndarray) -> np.ndarray:
    """Describe foreground colors, or the full image without a usable contour."""
    return extract_color_features_from_bgr(
        image,
        mask=extract_shape_foreground_mask_from_bgr(image),
    )


def _required_shape_query(image: np.ndarray, shape_descriptor: str) -> np.ndarray:
    descriptor = _shape_features(image, shape_descriptor)
    if descriptor is None:
        raise ValueError(_NO_CONTOUR_MESSAGE)
    return descriptor


def _feature_definition(kind: str, shape_descriptor: str):
    """Return the cache name, parameters, and extraction function of a feature."""
    if kind == "color":
        return "color-hsv", COLOR_FEATURE_PARAMETERS, extract_color_features_from_bgr
    if kind == "foreground_color":
        return (
            "color-foreground-hsv",
            FOREGROUND_COLOR_FEATURE_PARAMETERS,
            _foreground_color_features,
        )
    if kind == "shape":
        return (
            f"shape-{shape_descriptor}",
            HU_FEATURE_PARAMETERS
            if shape_descriptor == "hu"
            else SHAPE_FEATURE_PARAMETERS,
            lambda image: _shape_features(image, shape_descriptor),
        )
    raise ValueError(f"Unknown descriptor kind: {kind}")


def _cached_descriptors(
    records: list[ImageRecord],
    *,
    cache: FeatureCache,
    feature_name: str,
    parameters: dict,
    extract_from_image,
) -> dict[str, np.ndarray]:
    def extract(record: ImageRecord) -> np.ndarray | None:
        image = load_reference_image(record)
        if image is None:
            return None
        return extract_from_image(preprocess_image(image, max_dimension=MAX_DIMENSION))

    return cache.get_or_compute(
        records,
        feature_name=feature_name,
        parameters=parameters,
        extractor=extract,
    )


def reference_descriptors(
    records: list[ImageRecord],
    *,
    kind: str,
    cache: FeatureCache,
    shape_descriptor: str = "fourier",
    category: str | None = None,
) -> dict[str, np.ndarray]:
    """Load or compute descriptors for ``color``, ``foreground_color`` or ``shape``.

    ``category`` gives a subset of the dataset its own cache file so it never
    replaces the descriptors of the full collection.
    """
    feature_name, parameters, extract = _feature_definition(kind, shape_descriptor)
    if category is not None:
        feature_name = f"{feature_name}-{_safe_name(category)}"
        parameters = {**parameters, "category": category}
    return _cached_descriptors(
        records,
        cache=cache,
        feature_name=feature_name,
        parameters=parameters,
        extract_from_image=extract,
    )


def _safe_name(category: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", category).strip("-").lower() or "unknown"


def descriptor_matrix(
    records: list[ImageRecord],
    descriptors: dict[str, np.ndarray],
    *,
    also_in: Collection[str] | None = None,
) -> tuple[list[ImageRecord], np.ndarray]:
    """Stack available descriptors in record order."""
    available = [
        record
        for record in records
        if record.image_id in descriptors
        and (also_in is None or record.image_id in also_in)
    ]
    if not available:
        raise ValueError("No usable reference descriptors were produced")
    return available, np.stack(
        [descriptors[record.image_id] for record in available]
    )


def _references(
    records: list[ImageRecord],
    descriptors: dict[str, np.ndarray],
) -> _References:
    available, matrix = descriptor_matrix(records, descriptors)
    return _References(
        records=available,
        matrix=matrix,
        skipped=[
            record.image_id for record in records if record.image_id not in descriptors
        ],
    )


def _shape_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return shape_distances(
        query,
        matrix,
        feature_scale=estimate_shape_distance_scale(matrix),
    )


def retrieve_images(
    query_image: np.ndarray,
    reference_records: list[ImageRecord],
    *,
    mode: str,
    top_k: int,
    cache_dir: str | Path = ".cache",
    color_metric: str = "bhattacharyya",
    shape_descriptor: str = "fourier",
    cache: FeatureCache | None = None,
    reference_matrix: np.ndarray | None = None,
    available_reference_records: list[ImageRecord] | None = None,
    shape_reference_matrix: np.ndarray | None = None,
) -> RetrievalResponse:
    """Run one complete retrieval workflow and measure its execution time.

    Precomputed matrices may be supplied for batch evaluation; otherwise the
    reference descriptors come from the feature cache.
    """
    started = perf_counter()
    normalized_mode = _validate_retrieval_inputs(
        query_image,
        reference_records,
        mode,
        top_k,
        shape_descriptor,
    )
    lower_is_better = True
    if normalized_mode in {"color", "combined"}:
        metric_lower_is_better = histogram_metric_lower_is_better(color_metric)
        if normalized_mode == "color":
            lower_is_better = metric_lower_is_better

    cache = cache or FeatureCache(cache_dir, max_workers=default_worker_count())
    query = preprocess_image(query_image, max_dimension=MAX_DIMENSION)
    query_label: str | None = None

    def respond(
        references: _References | None,
        scores: np.ndarray | None,
    ) -> RetrievalResponse:
        results: list[RetrievalResult] = []
        if references is not None and scores is not None:
            record_by_id = {record.image_id: record for record in references.records}
            results = [
                RetrievalResult(
                    image_id=result.image_id,
                    path=record_by_id[result.image_id].path,
                    filename=record_by_id[result.image_id].path.name,
                    score=result.score,
                )
                for result in rank_results(
                    list(record_by_id),
                    scores.tolist(),
                    top_k=top_k,
                    lower_is_better=lower_is_better,
                )
            ]
        return RetrievalResponse(
            mode=normalized_mode,
            execution_seconds=perf_counter() - started,
            results=results,
            query_label=query_label,
            compared_references=0 if references is None else len(references.records),
            skipped_references=[] if references is None else references.skipped,
        )

    if normalized_mode == "combined":
        shape_query = _required_shape_query(query, shape_descriptor)
        color_query = _foreground_color_features(query)
        if (
            reference_matrix is not None
            and shape_reference_matrix is not None
            and available_reference_records is not None
        ):
            references = _References(available_reference_records, reference_matrix, [])
            shape_matrix = shape_reference_matrix
        else:
            color = reference_descriptors(
                reference_records,
                kind="foreground_color",
                cache=cache,
            )
            shape = reference_descriptors(
                reference_records,
                kind="shape",
                cache=cache,
                shape_descriptor=shape_descriptor,
            )
            common = {key: value for key, value in color.items() if key in shape}
            references = _references(reference_records, common)
            _, shape_matrix = descriptor_matrix(
                references.records,
                shape,
                also_in=common,
            )
        color_scores = histogram_metric_scores(
            color_query,
            references.matrix,
            metric=color_metric,
        )
        if not metric_lower_is_better:
            color_scores = -color_scores
        return respond(
            references,
            fuse_distance_ranks(color_scores, _shape_scores(shape_query, shape_matrix)),
        )

    if normalized_mode in PROJECT_MODES:
        # Describe the query first: an unusable query must not build the cache.
        query_descriptor = (
            extract_color_features_from_bgr(query)
            if normalized_mode == "color"
            else _required_shape_query(query, shape_descriptor)
        )
        if reference_matrix is not None and available_reference_records is not None:
            references = _References(available_reference_records, reference_matrix, [])
        else:
            references = _references(
                reference_records,
                reference_descriptors(
                    reference_records,
                    kind=normalized_mode,
                    cache=cache,
                    shape_descriptor=shape_descriptor,
                ),
            )
        if normalized_mode == "color":
            scores = histogram_metric_scores(
                query_descriptor,
                references.matrix,
                metric=color_metric,
            )
        else:
            scores = _shape_scores(query_descriptor, references.matrix)
        return respond(references, scores)

    # Optional neural extension: restrict the search to one predicted category.
    if normalized_mode == "semantic_shape":
        shape_query = _required_shape_query(query, shape_descriptor)
    model_cache_dir = Path(cache_dir) / "models"
    semantic_query = extract_semantic_features_from_bgr(
        query,
        model_cache_dir=model_cache_dir,
    )
    target = resolve_semantic_target(
        semantic_query,
        load_semantic_labels(model_cache_dir),
        {record.label for record in reference_records if record.label is not None},
    )
    query_label = target.display_name
    class_records = [
        record
        for record in reference_records
        if target.folder_label is not None and record.label == target.folder_label
    ]
    if not class_records:
        return respond(None, None)

    if normalized_mode == "semantic_shape":
        references = _references(
            class_records,
            reference_descriptors(
                class_records,
                kind="shape",
                cache=cache,
                shape_descriptor=shape_descriptor,
                category=target.folder_label,
            ),
        )
        return respond(references, _shape_scores(shape_query, references.matrix))

    references = _references(
        class_records,
        _cached_descriptors(
            class_records,
            cache=cache,
            feature_name=f"semantic-{_safe_name(target.folder_label)}",
            parameters={
                **SEMANTIC_FEATURE_PARAMETERS,
                "category": target.folder_label,
            },
            extract_from_image=lambda image: extract_semantic_features_from_bgr(
                image,
                model_cache_dir=model_cache_dir,
            ),
        ),
    )
    return respond(
        references,
        semantic_cosine_distances(semantic_query, references.matrix),
    )


run_retrieval = retrieve_images
