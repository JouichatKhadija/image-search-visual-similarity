"""Evaluate Color, Shape, and combined retrieval on the local query split."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from image_search.app import (  # noqa: E402
    _reference_descriptor_data,
    retrieve_images,
)
from image_search.color_similarity import HISTOGRAM_METRICS  # noqa: E402
from image_search.data import (  # noqa: E402
    ImageRecord,
    load_query_image,
    load_reference_images,
)
from image_search.evaluation import evaluate_ranked_labels  # noqa: E402
from image_search.feature_cache import FeatureCache  # noqa: E402

EVALUATION_CUTOFFS = (1, 5, 10)


def _ranked_labels(
    response_results: list[Any],
    reference_labels: dict[str, str],
    reference_count: int,
) -> list[str]:
    labels = [reference_labels[result.image_id] for result in response_results]
    labels.extend([""] * (reference_count - len(labels)))
    return labels


def _runtime_summary(runtimes: list[float]) -> dict[str, float]:
    if not runtimes:
        return {"mean_seconds": 0.0, "median_seconds": 0.0, "p95_seconds": 0.0}
    ordered = sorted(runtimes)
    p95_index = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
    return {
        "mean_seconds": statistics.fmean(runtimes),
        "median_seconds": statistics.median(runtimes),
        "p95_seconds": ordered[p95_index],
    }


def evaluate_mode(
    query_records: list[ImageRecord],
    reference_records: list[ImageRecord],
    *,
    mode: str,
    cache_dir: Path,
    color_metric: str = "bhattacharyya",
    cutoffs: tuple[int, ...] = EVALUATION_CUTOFFS,
    cache: FeatureCache | None = None,
    reference_matrix: np.ndarray | None = None,
    available_reference_records: list[ImageRecord] | None = None,
    shape_reference_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate one mode and return relevance, runtime, and missing-data facts."""
    reference_labels = {
        record.image_id: record.label or "" for record in reference_records
    }
    query_labels = [record.label or "" for record in query_records]
    rankings: list[list[str]] = []
    runtimes: list[float] = []
    missing_query_descriptors = 0
    missing_reference_descriptors = (
        len(reference_records) - reference_matrix.shape[0]
        if reference_matrix is not None
        else 0
    )
    ranking_depth = max(cutoffs)

    for query_record in query_records:
        query_image = load_query_image(query_record.path)
        try:
            response = retrieve_images(
                query_image,
                reference_records,
                mode=mode,
                top_k=ranking_depth,
                cache_dir=cache_dir,
                color_metric=color_metric,
                cache=cache,
                reference_matrix=reference_matrix,
                available_reference_records=available_reference_records,
                shape_reference_matrix=shape_reference_matrix,
            )
        except ValueError as exc:
            if mode not in {"shape", "combined"} or "no usable shape contour" not in str(exc):
                raise
            missing_query_descriptors += 1
            rankings.append([""] * ranking_depth)
            continue

        rankings.append(
            _ranked_labels(
                response.results,
                reference_labels,
                ranking_depth,
            )
        )
        runtimes.append(response.execution_seconds)

    metrics = evaluate_ranked_labels(
        query_labels,
        rankings,
        cutoffs=cutoffs,
    )
    return {
        "mode": mode,
        "color_metric": color_metric if mode in {"color", "combined"} else None,
        "query_count": len(query_records),
        "reference_count": len(reference_records),
        "metrics": metrics,
        "runtime": _runtime_summary(runtimes),
        "missing_query_descriptors": missing_query_descriptors,
        "missing_reference_descriptors": missing_reference_descriptors,
    }


def build_report(
    query_records: list[ImageRecord],
    reference_records: list[ImageRecord],
    *,
    cache_dir: Path,
    color_metrics: tuple[str, ...],
) -> dict[str, Any]:
    """Evaluate requested Color metrics, Shape, and equal-weight fusion."""
    cutoffs = tuple(
        cutoff
        for cutoff in EVALUATION_CUTOFFS
        if cutoff <= len(reference_records)
    )
    if not cutoffs:
        raise ValueError("The reference dataset must contain at least one image")

    cache = FeatureCache(cache_dir)
    color_records, color_descriptors, color_matrix = _reference_descriptor_data(
        reference_records,
        mode="color",
        cache_dir=cache_dir,
        cache=cache,
    )
    shape_records, shape_descriptors, shape_matrix = _reference_descriptor_data(
        reference_records,
        mode="shape",
        cache_dir=cache_dir,
        cache=cache,
    )
    combined_records = [
        record
        for record in reference_records
        if record.image_id in color_descriptors
        and record.image_id in shape_descriptors
    ]
    if not combined_records:
        raise ValueError("No reference images have both color and shape features")
    combined_color_matrix = np.stack(
        [color_descriptors[record.image_id] for record in combined_records]
    )
    combined_shape_matrix = np.stack(
        [shape_descriptors[record.image_id] for record in combined_records]
    )
    evaluations = [
        evaluate_mode(
            query_records,
            reference_records,
            mode="color",
            cache_dir=cache_dir,
            color_metric=metric,
            cutoffs=cutoffs,
            cache=cache,
            reference_matrix=color_matrix,
            available_reference_records=color_records,
        )
        for metric in color_metrics
    ]
    evaluations.append(
        evaluate_mode(
            query_records,
            reference_records,
            mode="shape",
            cache_dir=cache_dir,
            cutoffs=cutoffs,
            cache=cache,
            reference_matrix=shape_matrix,
            available_reference_records=shape_records,
        )
    )
    evaluations.append(
        evaluate_mode(
            query_records,
            reference_records,
            mode="combined",
            cache_dir=cache_dir,
            cutoffs=cutoffs,
            cache=cache,
            reference_matrix=combined_color_matrix,
            shape_reference_matrix=combined_shape_matrix,
            available_reference_records=combined_records,
        )
    )
    return {
        "cutoffs": list(cutoffs),
        "evaluations": evaluations,
    }


def _print_report(report: dict[str, Any]) -> None:
    for evaluation in report["evaluations"]:
        name = evaluation["mode"].capitalize()
        if evaluation["color_metric"]:
            name += f" ({evaluation['color_metric']})"
        print(name)
        for cutoff in report["cutoffs"]:
            print(
                f"  Top-{cutoff} accuracy: "
                f"{evaluation['metrics'][f'top_{cutoff}_accuracy']:.2%}"
            )
            print(
                f"  Precision@{cutoff}: "
                f"{evaluation['metrics'][f'precision_at_{cutoff}']:.2%}"
            )
        runtime = evaluation["runtime"]
        print(
            "  Query runtime: "
            f"mean {runtime['mean_seconds']:.3f}s, "
            f"median {runtime['median_seconds']:.3f}s, "
            f"p95 {runtime['p95_seconds']:.3f}s"
        )
        print(
            "  Missing descriptors: "
            f"{evaluation['missing_query_descriptors']} queries, "
            f"{evaluation['missing_reference_descriptors']} references"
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
        "--color-metrics",
        nargs="+",
        choices=HISTOGRAM_METRICS,
        default=list(HISTOGRAM_METRICS),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reference_records = load_reference_images(args.references)
    query_records = load_reference_images(args.queries)
    report = build_report(
        query_records,
        reference_records,
        cache_dir=args.cache,
        color_metrics=tuple(args.color_metrics),
    )
    _print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
