"""Tests for image loading and metadata handling."""

import logging

import cv2
import numpy as np
import pytest

from image_search.data import (
    DatasetError,
    EmptyDatasetError,
    load_query_image,
    load_reference_image,
    load_reference_images,
    scan_reference_images,
)
from image_search.validation import ImageValidationError


def _write_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((8, 10, 3), 127, dtype=np.uint8))
    return path


def test_load_reference_images_recurses_sorts_and_preserves_category_labels(
    tmp_path,
    caplog,
):
    root = tmp_path / "references"
    second = _write_image(root / "bikes" / "bike-2.jpg")
    first = _write_image(root / "airplanes" / "plane.png")
    (root / "airplanes" / "notes.txt").write_text("not an image", encoding="utf-8")
    (root / ".gitkeep").write_text("", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        records = load_reference_images(root)

    assert [record.path for record in records] == [first, second]
    assert [record.image_id for record in records] == [
        "airplanes/plane.png",
        "bikes/bike-2.jpg",
    ]
    assert [record.label for record in records] == ["airplanes", "bikes"]
    assert "Skipping unsupported reference file" in caplog.text


def test_reference_image_loader_skips_unreadable_images_with_a_warning(
    tmp_path,
    caplog,
):
    broken_path = tmp_path / "objects" / "broken.jpg"
    broken_path.parent.mkdir()
    broken_path.write_bytes(b"corrupt image")
    record = load_reference_images(tmp_path)[0]

    with caplog.at_level(logging.WARNING):
        image = load_reference_image(record)

    assert image is None
    assert "Skipping unreadable reference image" in caplog.text


def test_query_loader_propagates_clear_validation_errors(tmp_path):
    broken_path = tmp_path / "query.png"
    broken_path.write_bytes(b"corrupt image")

    with pytest.raises(ImageValidationError, match="unreadable or empty"):
        load_query_image(broken_path)


def test_reference_loader_rejects_missing_or_empty_dataset(tmp_path):
    with pytest.raises(DatasetError, match="does not exist"):
        load_reference_images(tmp_path / "missing")
    with pytest.raises(EmptyDatasetError, match="No supported reference images"):
        load_reference_images(tmp_path)


def test_dataset_scan_reports_unsupported_files(tmp_path):
    _write_image(tmp_path / "cups" / "cup.jpg")
    (tmp_path / "cups" / "notes.txt").write_text("not an image", encoding="utf-8")

    scan = scan_reference_images(tmp_path)

    assert [record.image_id for record in scan.records] == ["cups/cup.jpg"]
    assert scan.skipped_files == ["cups/notes.txt"]
