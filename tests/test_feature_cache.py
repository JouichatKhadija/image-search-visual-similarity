"""Tests for reference feature caching."""

import cv2
import numpy as np
import pytest

from image_search.data import ImageRecord, load_reference_image, load_reference_images
from image_search.feature_cache import FeatureCache
from image_search.preprocessing import (
    prepare_color_image,
    preprocess_image,
)
from image_search.shape_features import extract_shape_features_from_bgr


def _record(path, image_id="category/image.jpg"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"image bytes")
    return ImageRecord(image_id=image_id, path=path, label="category")


def test_feature_cache_computes_then_reuses_descriptors(tmp_path):
    record = _record(tmp_path / "references" / "image.jpg")
    cache = FeatureCache(tmp_path / "cache")
    calls = []

    def extractor(item):
        calls.append(item.image_id)
        return np.array([1.0, 2.0], dtype=np.float64)

    first = cache.get_or_compute(
        [record],
        feature_name="color",
        parameters={"bins": (8, 8, 8)},
        extractor=extractor,
    )
    second = cache.get_or_compute(
        [record],
        feature_name="color",
        parameters={"bins": (8, 8, 8)},
        extractor=extractor,
    )

    assert calls == [record.image_id]
    assert np.array_equal(first[record.image_id], np.array([1.0, 2.0]))
    assert np.array_equal(second[record.image_id], first[record.image_id])
    assert second[record.image_id].dtype == np.float32


def test_feature_cache_recomputes_when_dataset_or_settings_change(tmp_path):
    image_path = tmp_path / "references" / "image.jpg"
    record = _record(image_path)
    cache = FeatureCache(tmp_path / "cache")
    calls = []

    def extractor(item):
        calls.append(item.image_id)
        return np.array([image_path.stat().st_size], dtype=np.float32)

    cache.get_or_compute(
        [record],
        feature_name="shape",
        parameters={"version": 1},
        extractor=extractor,
    )
    image_path.write_bytes(b"updated image bytes")
    updated = cache.get_or_compute(
        [record],
        feature_name="shape",
        parameters={"version": 1},
        extractor=extractor,
    )
    changed_settings = cache.get_or_compute(
        [record],
        feature_name="shape",
        parameters={"version": 2},
        extractor=extractor,
    )

    assert len(calls) == 3
    assert updated[record.image_id][0] == image_path.stat().st_size
    assert changed_settings[record.image_id][0] == image_path.stat().st_size


def test_feature_cache_persists_missing_descriptors_as_skipped(tmp_path):
    record = _record(tmp_path / "references" / "image.jpg")
    cache = FeatureCache(tmp_path / "cache")
    calls = []

    def extractor(item):
        calls.append(item.image_id)
        return None

    assert cache.get_or_compute(
        [record],
        feature_name="shape",
        parameters={},
        extractor=extractor,
    ) == {}
    assert cache.get_or_compute(
        [record],
        feature_name="shape",
        parameters={},
        extractor=extractor,
    ) == {}
    assert calls == [record.image_id]


def test_feature_cache_rebuilds_corrupt_cache(tmp_path):
    record = _record(tmp_path / "references" / "image.jpg")
    cache_dir = tmp_path / "cache"
    cache = FeatureCache(cache_dir)
    cache_path = cache_dir / "color.npz"
    cache_dir.mkdir()
    cache_path.write_bytes(b"not an npz")
    calls = []

    def extractor(item):
        calls.append(item.image_id)
        return np.array([3.0], dtype=np.float32)

    result = cache.get_or_compute(
        [record],
        feature_name="color",
        parameters={},
        extractor=extractor,
    )

    assert calls == [record.image_id]
    assert result[record.image_id][0] == 3.0
    assert np.load(cache_path, allow_pickle=False)["descriptors"][0, 0] == 3.0


def test_feature_cache_rejects_incompatible_or_invalid_descriptors(tmp_path):
    first = _record(tmp_path / "references" / "one.jpg", "category/one.jpg")
    second = _record(tmp_path / "references" / "two.jpg", "category/two.jpg")
    cache = FeatureCache(tmp_path / "cache")

    with pytest.raises(ValueError, match="shape mismatch"):
        cache.get_or_compute(
            [first, second],
            feature_name="color",
            parameters={},
            extractor=lambda record: np.ones(2 if record is first else 3),
        )
    with pytest.raises(ValueError, match="non-finite"):
        cache.get_or_compute(
            [first],
            feature_name="shape",
            parameters={},
            extractor=lambda record: np.array([np.nan]),
        )


def test_reference_load_preprocess_and_cache_work_together(tmp_path):
    reference_path = tmp_path / "references" / "airplanes" / "plane.png"
    reference_path.parent.mkdir(parents=True)
    pixels = np.zeros((600, 300, 3), dtype=np.uint8)
    pixels[:, :, 2] = 255
    assert cv2.imwrite(str(reference_path), pixels)
    records = load_reference_images(reference_path.parents[1])
    cache = FeatureCache(tmp_path / "cache")
    calls = []

    def extract_color(record):
        image = load_reference_image(record)
        assert image is not None
        prepared = prepare_color_image(preprocess_image(image))
        calls.append(record.image_id)
        return prepared.mean(axis=(0, 1))

    first = cache.get_or_compute(
        records,
        feature_name="color",
        parameters={"max_dimension": 512, "color_space": "HSV"},
        extractor=extract_color,
    )
    second = cache.get_or_compute(
        records,
        feature_name="color",
        parameters={"max_dimension": 512, "color_space": "HSV"},
        extractor=extract_color,
    )

    assert records[0].label == "airplanes"
    assert first[records[0].image_id].shape == (3,)
    assert np.array_equal(first[records[0].image_id], second[records[0].image_id])
    assert calls == [records[0].image_id]


def test_shape_features_use_common_preprocessing_and_reference_cache(tmp_path):
    reference_path = tmp_path / "references" / "objects" / "rectangle.png"
    reference_path.parent.mkdir(parents=True)
    pixels = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(pixels, (40, 30), (120, 90), (255, 255, 255), -1)
    assert cv2.imwrite(str(reference_path), pixels)

    records = load_reference_images(reference_path.parents[1])
    cache = FeatureCache(tmp_path / "cache")
    calls = []

    def extract_shape(record):
        image = load_reference_image(record)
        assert image is not None
        prepared = preprocess_image(image)
        calls.append(record.image_id)
        return extract_shape_features_from_bgr(prepared)

    parameters = {
        "max_dimension": 512,
        "foreground": "border_median_lab_otsu_with_grayscale_otsu_fallback",
        "border_fraction": 0.05,
        "morphology": "close_3x3_2",
        "descriptor": "signed_log_hu",
    }
    first = cache.get_or_compute(
        records,
        feature_name="shape",
        parameters=parameters,
        extractor=extract_shape,
    )
    second = cache.get_or_compute(
        records,
        feature_name="shape",
        parameters=parameters,
        extractor=extract_shape,
    )

    assert set(first) == {records[0].image_id}
    assert first[records[0].image_id].shape == (7,)
    assert np.array_equal(first[records[0].image_id], second[records[0].image_id])
    assert calls == [records[0].image_id]


def test_parallel_extraction_matches_sequential_extraction(tmp_path):
    records = [
        _record(tmp_path / "references" / f"{index}.jpg", f"{index}.jpg")
        for index in range(20)
    ]

    def extractor(item):
        index = int(item.image_id.split(".")[0])
        return None if index == 7 else np.array([index, index * 2])

    def compute(folder, max_workers):
        return FeatureCache(tmp_path / folder, max_workers=max_workers).get_or_compute(
            records,
            feature_name="color",
            parameters={},
            extractor=extractor,
        )

    sequential = compute("one", 1)
    parallel = compute("four", 4)

    assert list(sequential) == list(parallel)
    assert "7.jpg" not in parallel
    assert all(np.array_equal(sequential[key], parallel[key]) for key in sequential)


def test_feature_cache_rejects_invalid_worker_counts(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        FeatureCache(tmp_path, max_workers=0)
