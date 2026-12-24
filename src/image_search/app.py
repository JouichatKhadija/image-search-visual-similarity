"""Streamlit interface and end-to-end retrieval workflow."""

import sys
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import cv2
import numpy as np

from image_search.color_features import (
    HISTOGRAM_BINS,
    HISTOGRAM_RANGES,
    extract_color_features_from_bgr,
)
from image_search.color_similarity import (
    histogram_metric_scores,
    histogram_metric_lower_is_better,
)
from image_search.data import (
    ImageRecord,
    load_reference_image,
    load_reference_images,
)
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
    extract_shape_foreground_mask_from_bgr,
    extract_shape_fourier_features_from_bgr,
)
from image_search.shape_similarity import (
    estimate_shape_distance_scale,
    shape_distances,
)
from image_search.validation import ImageValidationError

MAX_DIMENSION = 512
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
}
SHAPE_FEATURE_PARAMETERS = {
    "max_dimension": MAX_DIMENSION,
    "foreground": "dual_polarity_border_lab_otsu_with_grayscale_otsu_fallback",
    "contour_selection": "largest_valid_non_border_contour",
    "border_fraction": BORDER_FRACTION,
    "distance": "lab_l2_clipped_8bit",
    "threshold": "otsu",
    "morphology_shape": "ellipse",
    "morphology_kernel_size": MORPHOLOGY_KERNEL_SIZE,
    "morphology_iterations": MORPHOLOGY_ITERATIONS,
    "min_area_fraction": MIN_FOREGROUND_AREA_FRACTION,
    "max_area_fraction": MAX_FOREGROUND_AREA_FRACTION,
    "contour_simplification_fraction": FOURIER_SIMPLIFICATION_FRACTION,
    "sample_count": FOURIER_SAMPLE_COUNT,
    "harmonic_count": FOURIER_HARMONIC_COUNT,
    "normalization": "non_dc_spectrum_l2",
    "descriptor": "contour_fourier_magnitude",
}
SEMANTIC_FEATURE_PARAMETERS = {
    "model": MODEL_ID,
    "revision": MODEL_REVISION,
    "output": "imagenet_class_probabilities",
    "input_size": 224,
    "resize_shortest_edge": 256,
    "normalization": "rgb_minus_0.5_divide_0.5",
}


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


def _validate_retrieval_inputs(
    query_image: np.ndarray,
    records: list[ImageRecord],
    mode: str,
    top_k: int,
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
    if normalized_mode not in {"color", "shape", "combined", "semantic"}:
        raise ValueError(
            "mode must be 'color', 'shape', 'combined', or 'semantic'"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    return normalized_mode


def _reference_extractor(mode: str):
    def extract(record: ImageRecord) -> np.ndarray | None:
        image = load_reference_image(record)
        if image is None:
            return None
        prepared = preprocess_image(image, max_dimension=MAX_DIMENSION)
        if mode == "color":
            return extract_color_features_from_bgr(prepared)
        if mode == "foreground_color":
            foreground_mask = extract_shape_foreground_mask_from_bgr(prepared)
            if foreground_mask is None:
                return extract_color_features_from_bgr(prepared)
            return extract_color_features_from_bgr(prepared, mask=foreground_mask)
        return extract_shape_fourier_features_from_bgr(prepared)

    return extract


def _semantic_reference_descriptors(
    reference_records: list[ImageRecord],
    *,
    category: str,
    cache_dir: str | Path,
    cache: FeatureCache,
) -> dict[str, np.ndarray]:
    """Cache classifier features separately for each semantic class."""
    cache_root = Path(cache_dir)
    safe_category = re.sub(r"[^A-Za-z0-9._-]+", "-", category).strip("-").lower()
    if not safe_category:
        safe_category = "unknown"

    def extract(record: ImageRecord) -> np.ndarray | None:
        image = load_reference_image(record)
        if image is None:
            return None
        prepared = preprocess_image(image, max_dimension=MAX_DIMENSION)
        return extract_semantic_features_from_bgr(
            prepared,
            model_cache_dir=cache_root / "models",
        )

    return cache.get_or_compute(
        reference_records,
        feature_name=f"semantic-{safe_category}",
        parameters={
            **SEMANTIC_FEATURE_PARAMETERS,
            "category": category,
        },
        extractor=extract,
    )


def _category_shape_reference_descriptors(
    reference_records: list[ImageRecord],
    *,
    category: str,
    cache_dir: str | Path,
    cache: FeatureCache,
) -> dict[str, np.ndarray]:
    """Cache Fourier descriptors for one detected category."""
    safe_category = re.sub(r"[^A-Za-z0-9._-]+", "-", category).strip("-").lower()
    if not safe_category:
        safe_category = "unknown"
    parameters = {
        **SHAPE_FEATURE_PARAMETERS,
        "category": category,
    }
    return cache.get_or_compute(
        reference_records,
        feature_name=f"shape-fourier-{safe_category}",
        parameters=parameters,
        extractor=_reference_extractor("shape"),
    )


def _descriptor_matrix(
    records: list[ImageRecord],
    descriptors: dict[str, np.ndarray],
) -> tuple[list[ImageRecord], np.ndarray]:
    available = [record for record in records if record.image_id in descriptors]
    if not available:
        raise ValueError("No usable reference descriptors were produced")
    return available, np.stack(
        [descriptors[record.image_id] for record in available]
    )


def _reference_descriptors(
    reference_records: list[ImageRecord],
    *,
    mode: str,
    cache_dir: str | Path,
    cache: FeatureCache,
) -> dict[str, np.ndarray]:
    """Build and cache reference descriptors."""
    if mode == "color":
        parameters = COLOR_FEATURE_PARAMETERS
        feature_name = "color-hsv"
    elif mode == "foreground_color":
        parameters = FOREGROUND_COLOR_FEATURE_PARAMETERS
        feature_name = "color-foreground-hsv"
    else:
        parameters = SHAPE_FEATURE_PARAMETERS
        feature_name = "shape-fourier"
    return cache.get_or_compute(
        reference_records,
        feature_name=feature_name,
        parameters=parameters,
        extractor=_reference_extractor(mode),
    )


def _reference_descriptor_data(
    reference_records: list[ImageRecord],
    *,
    mode: str,
    cache_dir: str | Path,
    cache: FeatureCache,
) -> tuple[list[ImageRecord], dict[str, np.ndarray], np.ndarray]:
    """Build reference descriptors and one matrix for batch evaluation."""
    descriptors = _reference_descriptors(
        reference_records,
        mode=mode,
        cache_dir=cache_dir,
        cache=cache,
    )
    available, matrix = _descriptor_matrix(reference_records, descriptors)
    return available, descriptors, matrix


def retrieve_images(
    query_image: np.ndarray,
    reference_records: list[ImageRecord],
    *,
    mode: str,
    top_k: int,
    cache_dir: str | Path = ".cache",
    color_metric: str = "bhattacharyya",
    cache: FeatureCache | None = None,
    reference_matrix: np.ndarray | None = None,
    available_reference_records: list[ImageRecord] | None = None,
    shape_reference_matrix: np.ndarray | None = None,
) -> RetrievalResponse:
    """Run one complete semantic, color, or shape retrieval workflow."""
    started = perf_counter()
    normalized_mode = _validate_retrieval_inputs(
        query_image,
        reference_records,
        mode,
        top_k,
    )
    if normalized_mode in {"color", "combined"}:
        histogram_metric_lower_is_better(color_metric)
    prepared_query = preprocess_image(query_image, max_dimension=MAX_DIMENSION)
    cache = cache or FeatureCache(cache_dir)
    semantic_query: np.ndarray | None = None
    semantic_query_label: str | None = None
    shape_query: np.ndarray | None = None
    if normalized_mode == "combined":
        if (
            reference_matrix is not None
            and shape_reference_matrix is not None
            and available_reference_records is not None
        ):
            color_matrix = reference_matrix
            shape_matrix = shape_reference_matrix
            available_records = available_reference_records
        else:
            color_descriptors = _reference_descriptors(
                reference_records,
                mode="foreground_color",
                cache_dir=cache_dir,
                cache=cache,
            )
            shape_descriptors = _reference_descriptors(
                reference_records,
                mode="shape",
                cache_dir=cache_dir,
                cache=cache,
            )
            available_records = [
                record
                for record in reference_records
                if record.image_id in color_descriptors
                and record.image_id in shape_descriptors
            ]
            if not available_records:
                raise ValueError(
                    "No reference images have both color and shape features"
                )
            color_matrix = np.stack(
                [color_descriptors[record.image_id] for record in available_records]
            )
            shape_matrix = np.stack(
                [shape_descriptors[record.image_id] for record in available_records]
            )
    elif normalized_mode == "semantic" or (
        normalized_mode == "shape" and reference_matrix is None
    ):
        if normalized_mode == "shape":
            shape_query = extract_shape_fourier_features_from_bgr(prepared_query)
            if shape_query is None:
                raise ValueError("The query image has no usable shape contour")
        model_cache_dir = Path(cache_dir) / "models"
        semantic_query = extract_semantic_features_from_bgr(
            prepared_query,
            model_cache_dir=model_cache_dir,
        )
        semantic_labels = load_semantic_labels(model_cache_dir)
        target = resolve_semantic_target(
            semantic_query,
            semantic_labels,
            {
                record.label
                for record in reference_records
                if record.label is not None
            },
        )
        semantic_query_label = target.display_name
        if target.folder_label is None:
            return RetrievalResponse(
                mode=normalized_mode,
                execution_seconds=perf_counter() - started,
                results=[],
                query_label=semantic_query_label,
            )
        class_records = [
            record
            for record in reference_records
            if record.label == target.folder_label
        ]
        if not class_records:
            return RetrievalResponse(
                mode=normalized_mode,
                execution_seconds=perf_counter() - started,
                results=[],
                query_label=semantic_query_label,
            )
        if normalized_mode == "semantic":
            descriptors = _semantic_reference_descriptors(
                class_records,
                category=target.folder_label,
                cache_dir=cache_dir,
                cache=cache,
            )
        else:
            descriptors = _category_shape_reference_descriptors(
                class_records,
                category=target.folder_label,
                cache_dir=cache_dir,
                cache=cache,
            )
        available_records, matrix = _descriptor_matrix(class_records, descriptors)
    elif reference_matrix is not None and available_reference_records is not None:
        matrix = reference_matrix
        available_records = available_reference_records
    else:
        descriptors = _reference_descriptors(
            reference_records,
            mode=normalized_mode,
            cache_dir=cache_dir,
            cache=cache,
        )
        if reference_matrix is None:
            _, matrix = _descriptor_matrix(reference_records, descriptors)
        else:
            matrix = reference_matrix
        available_records = [
            record for record in reference_records if record.image_id in descriptors
        ]

    if not available_records:
        raise ValueError("No usable reference descriptors were produced")

    if normalized_mode == "combined":
        foreground_mask = extract_shape_foreground_mask_from_bgr(prepared_query)
        if foreground_mask is None:
            color_query = extract_color_features_from_bgr(prepared_query)
        else:
            color_query = extract_color_features_from_bgr(
                prepared_query,
                mask=foreground_mask,
            )
        shape_query = extract_shape_fourier_features_from_bgr(prepared_query)
        if shape_query is None:
            raise ValueError("The query image has no usable shape contour")
        color_scores = histogram_metric_scores(
            color_query,
            color_matrix,
            metric=color_metric,
        )
        if not histogram_metric_lower_is_better(color_metric):
            color_scores = -color_scores
        feature_scale = estimate_shape_distance_scale(shape_matrix)
        shape_scores = shape_distances(
            shape_query,
            shape_matrix,
            feature_scale=feature_scale,
        )
        scores = fuse_distance_ranks(color_scores, shape_scores).tolist()
    elif normalized_mode == "semantic":
        if semantic_query is None:
            raise RuntimeError("Semantic query features were not initialized")
        scores = semantic_cosine_distances(semantic_query, matrix).tolist()
    elif normalized_mode == "shape":
        if shape_query is None:
            shape_query = extract_shape_fourier_features_from_bgr(prepared_query)
        if shape_query is None:
            raise ValueError("The query image has no usable shape contour")
        feature_scale = estimate_shape_distance_scale(matrix)
        scores = shape_distances(
            shape_query,
            matrix,
            feature_scale=feature_scale,
        ).tolist()
    elif normalized_mode == "color":
        query_descriptor = extract_color_features_from_bgr(prepared_query)
        scores = histogram_metric_scores(
            query_descriptor,
            matrix,
            metric=color_metric,
        ).tolist()
    ranked = rank_results(
        [record.image_id for record in available_records],
        scores,
        top_k=top_k,
        lower_is_better=(
            histogram_metric_lower_is_better(color_metric)
            if normalized_mode == "color"
            else True
        ),
    )
    record_by_id = {record.image_id: record for record in available_records}
    results = [
        RetrievalResult(
            image_id=result.image_id,
            path=record_by_id[result.image_id].path,
            filename=record_by_id[result.image_id].path.name,
            score=result.score,
        )
        for result in ranked
    ]
    return RetrievalResponse(
        mode=normalized_mode,
        execution_seconds=perf_counter() - started,
        results=results,
        query_label=semantic_query_label,
    )


run_retrieval = retrieve_images


def _load_uploaded_query(uploaded_file: Any) -> np.ndarray:
    """Decode a Streamlit uploaded file as a validated BGR image."""
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageValidationError("The uploaded query image is unreadable or empty")
    return image


def render_app() -> None:
    """Render the interactive Streamlit retrieval interface."""
    import streamlit as st

    st.set_page_config(page_title="Image Search by Visual Similarity", layout="wide")
    st.title("Image Search by Visual Similarity")
    st.caption("Search by recognized object category, color, or shape.")

    reference_directory = st.text_input(
        "Reference dataset directory",
        value="data/reference",
    )
    cache_directory = st.text_input("Feature cache directory", value=".cache")
    uploaded_file = st.file_uploader(
        "Select a query image",
        type=["jpg", "jpeg", "png"],
    )
    mode = st.radio(
        "Retrieval mode",
        ["Recherche similaire", "Color", "Shape"],
        horizontal=True,
    )
    top_k = st.number_input(
        "Number of matches (K)",
        min_value=1,
        value=5,
        step=1,
    )

    if st.button("Search", type="primary"):
        if uploaded_file is None:
            st.error("Select a query image before starting the search.")
            return
        try:
            query_image = _load_uploaded_query(uploaded_file)
            st.image(
                query_image,
                channels="BGR",
                caption="Query image",
                use_container_width=True,
            )
            records = load_reference_images(reference_directory)
            response = retrieve_images(
                query_image,
                records,
                mode={
                    "Recherche similaire": "semantic",
                    "Color": "color",
                    "Shape": "shape",
                }[mode],
                top_k=top_k,
                cache_dir=cache_directory,
            )
        except (
            ImageValidationError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            cv2.error,
        ) as exc:
            st.error(f"Retrieval failed: {exc}")
            return

        st.success(
            f"{response.mode.capitalize()} search completed in "
            f"{response.execution_seconds:.3f} seconds"
        )
        if response.query_label and not response.results:
            st.info(
                f"No reference images for '{response.query_label}' are present "
                "in the local collection."
            )
            return
        columns = st.columns(min(3, len(response.results)))
        for index, result in enumerate(response.results):
            with columns[index % len(columns)]:
                st.image(
                    str(result.path),
                    caption=f"{result.filename} | score {result.score:.4f}",
                    use_container_width=True,
                )


def main() -> None:
    render_app()


if __name__ == "__main__":
    main()
