"""Tests for the combined retrieval evaluation script."""

import cv2
import numpy as np

from image_search.data import ImageRecord
from scripts.evaluate_retrieval import (
    _category_summary,
    _ranked_labels,
    _runtime_summary,
    _timing_subset,
    build_report,
)


def test_ranked_labels_pad_missing_reference_descriptors():
    results = [
        type("Result", (), {"image_id": "one"})(),
        type("Result", (), {"image_id": "two"})(),
    ]
    labels = _ranked_labels(
        results,
        {"one": "cat", "two": "dog"},
        reference_count=4,
    )
    assert labels == ["cat", "dog", "", ""]


def test_runtime_summary_calculates_mean_median_and_p95():
    summary = _runtime_summary([1.0, 2.0, 3.0, 4.0])
    assert summary["mean_seconds"] == 2.5
    assert summary["median_seconds"] == 2.5
    assert summary["p95_seconds"] == 4.0


def test_build_report_evaluates_all_color_metrics_and_shape(tmp_path):
    query_path = tmp_path / "query.png"
    reference_path = tmp_path / "reference.png"
    pixels = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.rectangle(pixels, (30, 30), (70, 70), (0, 0, 0), -1)
    assert cv2.imwrite(str(query_path), pixels)
    assert cv2.imwrite(str(reference_path), pixels)

    query = ImageRecord("query.png", query_path, "objects")
    reference = ImageRecord("reference.png", reference_path, "objects")
    report = build_report(
        [query],
        [reference],
        cache_dir=tmp_path / ".cache",
        color_metrics=("bhattacharyya", "intersection"),
        shape_descriptors=("fourier", "hu"),
    )

    assert [item["mode"] for item in report["evaluations"]] == [
        "color",
        "color",
        "shape",
        "shape",
        "combined",
    ]
    assert [item["shape_descriptor"] for item in report["evaluations"]] == [
        None,
        None,
        "fourier",
        "hu",
        "fourier",
    ]
    assert report["evaluations"][0]["metrics"]["top_1_accuracy"] == 1.0
    assert report["evaluations"][2]["metrics"]["top_1_accuracy"] == 1.0
    assert report["evaluations"][3]["metrics"]["top_1_accuracy"] == 1.0
    assert report["evaluations"][4]["metrics"]["top_1_accuracy"] == 1.0


def test_category_summary_measures_each_query_category():
    summary = _category_summary(
        ["cat", "cat", "dog"],
        [["cat", "dog"], ["dog", "dog"], ["cat", "dog"]],
        cutoff=2,
    )
    assert summary == {"cat": 0.5, "dog": 1.0}


def test_timing_subset_is_evenly_spaced_and_bounded():
    assert _timing_subset(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert _timing_subset([1, 2], 5) == [1, 2]
