"""Evaluate Color, Shape, and combined retrieval on the local query split."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from image_search.color_similarity import HISTOGRAM_METRICS  # noqa: E402
from image_search.data import (  # noqa: E402
    ImageRecord,
    load_query_image,
    load_reference_images,
)
from image_search.evaluation import evaluate_ranked_labels  # noqa: E402
from image_search.feature_cache import FeatureCache  # noqa: E402
from image_search.retrieval import (  # noqa: E402
    default_worker_count,
    descriptor_matrix,
    reference_descriptors,
    retrieve_images,
)
from image_search.shape_features import SHAPE_DESCRIPTORS  # noqa: E402

EVALUATION_CUTOFFS = (1, 5, 10)
DEFAULT_TIMING_QUERIES = 100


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


def _timing_subset(records: list[ImageRecord], count: int) -> list[ImageRecord]:
    """Pick evenly spaced queries so every part of the split is represented."""
    if count >= len(records):
        return list(records)
    return [records[index * len(records) // count] for index in range(count)]


def _category_summary(
    query_labels: list[str],
    rankings: list[list[str]],
    cutoff: int,
) -> dict[str, float]:
    """Return the Top-K accuracy of each query category."""
    hits: dict[str, list[bool]] = defaultdict(list)
    for label, ranking in zip(query_labels, rankings, strict=True):
        hits[label].append(label in ranking[:cutoff])
    return {label: statistics.fmean(values) for label, values in sorted(hits.items())}


def evaluate_mode(
    query_records: list[ImageRecord],
    reference_records: list[ImageRecord],
    *,
    mode: str,
    cache_dir: Path,
    color_metric: str = "bhattacharyya",
    shape_descriptor: str = "fourier",
    cutoffs: tuple[int, ...] = EVALUATION_CUTOFFS,
    cache: FeatureCache | None = None,
    reference_matrix: np.ndarray | None = None,
    available_reference_records: list[ImageRecord] | None = None,
    shape_reference_matrix: np.ndarray | None = None,
    timing_queries: int = DEFAULT_TIMING_QUERIES,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate one mode and return relevance, runtime, and missing-data facts.

    Relevance uses every query and may run in several threads. Runtime is then
    measured one query at a time on an evenly spaced subset, so parallel work
    never distorts it.
    """
    reference_labels = {
        record.image_id: record.label or "" for record in reference_records
    }
    query_labels = [record.label or "" for record in query_records]
    ranking_depth = max(cutoffs)

    def run(query_record: ImageRecord):
        try:
            return retrieve_images(
                load_query_image(query_record.path),
                reference_records,
                mode=mode,
                top_k=ranking_depth,
                cache_dir=cache_dir,
                color_metric=color_metric,
                shape_descriptor=shape_descriptor,
                cache=cache,
                reference_matrix=reference_matrix,
                available_reference_records=available_reference_records,
                shape_reference_matrix=shape_reference_matrix,
            )
        except ValueError as exc:
            if mode in {"shape", "combined"} and "no usable shape contour" in str(exc):
                return None
            raise

    with ThreadPoolExecutor(max_workers=workers) as executor:
        responses = list(executor.map(run, query_records))
    rankings = [
        [""] * ranking_depth
        if response is None
        else _ranked_labels(response.results, reference_labels, ranking_depth)
        for response in responses
    ]
    timed = [
        response.execution_seconds
        for response in map(run, _timing_subset(query_records, timing_queries))
        if response is not None
    ]

    return {
        "mode": mode,
        "color_metric": color_metric if mode in {"color", "combined"} else None,
        "shape_descriptor": shape_descriptor if mode in {"shape", "combined"} else None,
        "query_count": len(query_records),
        "reference_count": len(reference_records),
        "metrics": evaluate_ranked_labels(query_labels, rankings, cutoffs=cutoffs),
        "runtime": {**_runtime_summary(timed), "timed_queries": len(timed)},
        "missing_query_descriptors": sum(response is None for response in responses),
        "missing_reference_descriptors": (
            len(reference_records) - reference_matrix.shape[0]
            if reference_matrix is not None
            else 0
        ),
        f"category_top_{ranking_depth}_accuracy": _category_summary(
            query_labels,
            rankings,
            ranking_depth,
        ),
    }


def build_report(
    query_records: list[ImageRecord],
    reference_records: list[ImageRecord],
    *,
    cache_dir: Path,
    color_metrics: tuple[str, ...],
    shape_descriptors: tuple[str, ...] = ("fourier",),
    timing_queries: int = DEFAULT_TIMING_QUERIES,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate requested Color metrics, Shape descriptors, and rank fusion.

    Color and Shape are compared with the full reference collection, exactly as
    in the interfaces. The combined baseline uses foreground colors for both
    the query and the references.
    """
    cutoffs = tuple(
        cutoff
        for cutoff in EVALUATION_CUTOFFS
        if cutoff <= len(reference_records)
    )
    if not cutoffs:
        raise ValueError("The reference dataset must contain at least one image")

    cache = FeatureCache(cache_dir, max_workers=workers)
    shared = {
        "cache_dir": cache_dir,
        "cutoffs": cutoffs,
        "cache": cache,
        "timing_queries": timing_queries,
        "workers": workers,
    }
    evaluations = []

    color_records, color_matrix = descriptor_matrix(
        reference_records,
        reference_descriptors(reference_records, kind="color", cache=cache),
    )
    for metric in color_metrics:
        evaluations.append(
            evaluate_mode(
                query_records,
                reference_records,
                mode="color",
                color_metric=metric,
                reference_matrix=color_matrix,
                available_reference_records=color_records,
                **shared,
            )
        )

    shape_by_descriptor = {
        descriptor: reference_descriptors(
            reference_records,
            kind="shape",
            cache=cache,
            shape_descriptor=descriptor,
        )
        for descriptor in shape_descriptors
    }
    for descriptor, features in shape_by_descriptor.items():
        shape_records, shape_matrix = descriptor_matrix(reference_records, features)
        evaluations.append(
            evaluate_mode(
                query_records,
                reference_records,
                mode="shape",
                shape_descriptor=descriptor,
                reference_matrix=shape_matrix,
                available_reference_records=shape_records,
                **shared,
            )
        )

    primary_descriptor = shape_descriptors[0]
    primary_shape = shape_by_descriptor[primary_descriptor]
    foreground = reference_descriptors(
        reference_records,
        kind="foreground_color",
        cache=cache,
    )
    combined_records, combined_color_matrix = descriptor_matrix(
        reference_records,
        foreground,
        also_in=primary_shape,
    )
    _, combined_shape_matrix = descriptor_matrix(combined_records, primary_shape)
    evaluations.append(
        evaluate_mode(
            query_records,
            reference_records,
            mode="combined",
            shape_descriptor=primary_descriptor,
            reference_matrix=combined_color_matrix,
            shape_reference_matrix=combined_shape_matrix,
            available_reference_records=combined_records,
            **shared,
        )
    )
    return {
        "protocol": {
            "relevance": "A result is relevant when its category folder equals "
            "the query category folder.",
            "candidates": "Every reference image with a usable descriptor.",
            "runtime": "Sequential query time after reference descriptors are "
            "cached: preprocessing, extraction, comparison, and ranking.",
        },
        "cutoffs": list(cutoffs),
        "evaluations": evaluations,
    }


def _print_report(report: dict[str, Any]) -> None:
    for evaluation in report["evaluations"]:
        name = evaluation["mode"].capitalize()
        details = [
            value
            for value in (evaluation["color_metric"], evaluation["shape_descriptor"])
            if value
        ]
        name += f" ({' + '.join(details)})"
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
    parser.add_argument(
        "--shape-descriptors",
        nargs="+",
        choices=SHAPE_DESCRIPTORS,
        default=list(SHAPE_DESCRIPTORS),
    )
    parser.add_argument(
        "--timing-queries",
        type=int,
        default=DEFAULT_TIMING_QUERIES,
        help="Number of queries timed sequentially for each method.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_worker_count(),
        help="Threads used for extraction and relevance, never for timing.",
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
        shape_descriptors=tuple(args.shape_descriptors),
        timing_queries=args.timing_queries,
        workers=args.workers,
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
