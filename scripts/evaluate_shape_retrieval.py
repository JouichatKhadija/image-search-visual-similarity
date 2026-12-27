"""Evaluate the shape descriptor on the configured query/reference split."""

import argparse
from time import perf_counter
from pathlib import Path
import sys

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from image_search.data import (  # noqa: E402
    ImageRecord,
    load_query_image,
    load_reference_image,
    load_reference_images,
)
from image_search.evaluation import evaluate_ranked_labels  # noqa: E402
from image_search.feature_cache import FeatureCache  # noqa: E402
from image_search.preprocessing import (  # noqa: E402
    prepare_shape_image,
    preprocess_image,
)
from image_search.shape_features import (  # noqa: E402
    BORDER_FRACTION,
    FOURIER_HARMONIC_COUNT,
    FOURIER_SAMPLE_COUNT,
    FOURIER_SIMPLIFICATION_FRACTION,
    MAX_FOREGROUND_AREA_FRACTION,
    MIN_FOREGROUND_AREA_FRACTION,
    MORPHOLOGY_ITERATIONS,
    MORPHOLOGY_KERNEL_SIZE,
    extract_shape_features_from_bgr,
    extract_shape_fourier_features_from_bgr,
    prepare_shape_mask,
    prepare_shape_mask_from_bgr,
)
from image_search.shape_similarity import (  # noqa: E402
    estimate_shape_distance_scale,
)

CURRENT_HU_PARAMETERS = {
    "max_dimension": 512,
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
    "descriptor": "signed_log_hu",
}
FOURIER_PARAMETERS = {
    **CURRENT_HU_PARAMETERS,
    "contour_simplification_fraction": FOURIER_SIMPLIFICATION_FRACTION,
    "sample_count": FOURIER_SAMPLE_COUNT,
    "harmonic_count": FOURIER_HARMONIC_COUNT,
    "harmonic_signs": "positive_and_negative",
    "normalization": "non_dc_spectrum_l2",
    "descriptor": "contour_fourier_magnitude",
}
EVALUATION_CUTOFFS = (1, 5, 10)


def _extract_hu_reference(record: ImageRecord) -> np.ndarray | None:
    image = load_reference_image(record)
    if image is None:
        return None
    return extract_shape_features_from_bgr(preprocess_image(image))


def _extract_fourier_reference(record: ImageRecord) -> np.ndarray | None:
    image = load_reference_image(record)
    if image is None:
        return None
    return extract_shape_fourier_features_from_bgr(preprocess_image(image))


def _reference_matrix(
    records: list[ImageRecord],
    descriptors: dict[str, np.ndarray],
) -> tuple[list[ImageRecord], np.ndarray, list[str | None], np.ndarray]:
    usable_records = [record for record in records if record.image_id in descriptors]
    feature_matrix = np.stack(
        [descriptors[record.image_id] for record in usable_records]
    ).astype(np.float64)
    labels = [record.label for record in usable_records]
    scale = estimate_shape_distance_scale(feature_matrix)
    return usable_records, feature_matrix, labels, scale


def _ranked_labels(
    query_features: list[np.ndarray | None],
    reference_features: np.ndarray,
    reference_labels: list[str | None],
    feature_scale: np.ndarray | None,
) -> list[list[str]]:
    ranked: list[list[str]] = []
    for query in query_features:
        if query is None:
            ranked.append([""] * EVALUATION_CUTOFFS[-1])
            continue
        differences = reference_features - query
        if feature_scale is not None:
            differences = differences / feature_scale
        distances = np.linalg.norm(differences, axis=1)
        order = np.argsort(distances, kind="stable")[: EVALUATION_CUTOFFS[-1]]
        ranked.append([reference_labels[index] or "" for index in order])
    return ranked


def _report_metrics(
    name: str,
    query_labels: list[str | None],
    ranked_labels: list[list[str]],
) -> None:
    metrics = evaluate_ranked_labels(
        [label or "" for label in query_labels],
        ranked_labels,
        cutoffs=EVALUATION_CUTOFFS,
    )
    print(name)
    for cutoff in EVALUATION_CUTOFFS:
        top_count = round(metrics[f"top_{cutoff}_accuracy"] * len(query_labels))
        precision_hits = round(
            metrics[f"precision_at_{cutoff}"] * len(query_labels) * cutoff
        )
        print(
            f"  Top-{cutoff} accuracy: {top_count}/{len(query_labels)} "
            f"({metrics[f'top_{cutoff}_accuracy']:.2%})"
        )
        print(
            f"  Precision@{cutoff}: {precision_hits}/"
            f"{len(query_labels) * cutoff} "
            f"({metrics[f'precision_at_{cutoff}']:.2%})"
        )


def _contour_diagnostics(records: list[ImageRecord]) -> None:
    areas: list[float] = []
    touches_border: list[bool] = []
    color_masks = 0
    grayscale_fallbacks = 0
    for record in records:
        image = load_query_image(record.path)
        preprocessed = preprocess_image(image)
        mask = prepare_shape_mask_from_bgr(preprocessed)
        if mask is None:
            grayscale_fallbacks += 1
            grayscale = prepare_shape_image(preprocessed)
            mask = prepare_shape_mask(grayscale)
        else:
            color_masks += 1
        height, width = preprocessed.shape[:2]
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) <= 0:
            continue
        x, y, bounding_width, bounding_height = cv2.boundingRect(contour)
        areas.append(cv2.contourArea(contour) / (height * width))
        touches_border.append(
            x == 0
            or y == 0
            or x + bounding_width >= width
            or y + bounding_height >= height
        )

    if not areas:
        print("No usable contours found for diagnostics.")
        return
    area_array = np.asarray(areas)
    print(
        f"Foreground diagnostics ({len(areas)} images): "
        f"{color_masks} used border-LAB masks; "
        f"{grayscale_fallbacks} used grayscale Otsu fallback; "
        f"{np.mean(touches_border):.1%} touch an image border; "
        f"median area fraction {np.median(area_array):.3f}; "
        f"p90 {np.percentile(area_array, 90):.3f}; "
        f"{np.mean(area_array >= 0.8):.1%} cover at least 80% of the image."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references",
        type=Path,
        default=REPOSITORY_ROOT / "data/reference",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=REPOSITORY_ROOT / "data/queries",
    )
    parser.add_argument("--cache", type=Path, default=REPOSITORY_ROOT / ".cache")
    parser.add_argument(
        "--contour-diagnostics",
        action="store_true",
        help="Report mask sources, border contact, and selected contour areas.",
    )
    args = parser.parse_args()

    reference_records = load_reference_images(args.references)
    query_records = load_reference_images(args.queries)
    cache = FeatureCache(args.cache)
    cache_started = perf_counter()
    hu_descriptors = cache.get_or_compute(
        reference_records,
        feature_name="shape_borderlab",
        parameters=CURRENT_HU_PARAMETERS,
        extractor=_extract_hu_reference,
    )
    fourier_descriptors = cache.get_or_compute(
        reference_records,
        feature_name="shape_fourier",
        parameters=FOURIER_PARAMETERS,
        extractor=_extract_fourier_reference,
    )
    cache_seconds = perf_counter() - cache_started
    hu_records, hu_reference_features, hu_reference_labels, hu_scale = (
        _reference_matrix(reference_records, hu_descriptors)
    )
    (
        fourier_records,
        fourier_reference_features,
        fourier_reference_labels,
        fourier_scale,
    ) = _reference_matrix(reference_records, fourier_descriptors)

    hu_query_features: list[np.ndarray | None] = []
    fourier_query_features: list[np.ndarray | None] = []
    query_labels = [record.label for record in query_records]
    for record in query_records:
        image = load_query_image(record.path)
        preprocessed = preprocess_image(image)
        hu_query_features.append(
            extract_shape_features_from_bgr(preprocessed)
        )
        fourier_query_features.append(
            extract_shape_fourier_features_from_bgr(preprocessed)
        )

    hu_rankings = _ranked_labels(
        hu_query_features,
        hu_reference_features,
        hu_reference_labels,
        feature_scale=hu_scale,
    )
    fourier_rankings = _ranked_labels(
        fourier_query_features,
        fourier_reference_features,
        fourier_reference_labels,
        feature_scale=fourier_scale,
    )

    print(
        f"Current Hu descriptors: {len(hu_records)}/{len(reference_records)} "
        f"references; Fourier descriptors: {len(fourier_records)}/"
        f"{len(reference_records)} references and "
        f"{sum(feature is not None for feature in fourier_query_features)}/"
        f"{len(query_records)} queries"
    )
    print(f"Reference-cache build/reuse time: {cache_seconds:.3f}s")
    _report_metrics(
        "Current: border-LAB foreground + standardized Hu distance",
        query_labels,
        hu_rankings,
    )
    _report_metrics(
        "Candidate: border-LAB foreground + standardized Fourier distance",
        query_labels,
        fourier_rankings,
    )
    if args.contour_diagnostics:
        _contour_diagnostics(reference_records + query_records)


if __name__ == "__main__":
    main()
