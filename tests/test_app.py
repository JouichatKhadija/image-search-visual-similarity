"""End-to-end tests for the color and shape retrieval workflows."""

import cv2
import numpy as np
import pytest

import image_search.retrieval as retrieval_module
from image_search.app import retrieve_images
from image_search.data import ImageRecord


def _write_image(path, *, color=None, rectangle=None):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    if color is not None:
        image[:, :] = color
    if rectangle is not None:
        cv2.rectangle(image, rectangle[0], rectangle[1], (0, 0, 0), -1)
    assert cv2.imwrite(str(path), image)


def test_complete_color_retrieval_workflow(tmp_path):
    query_path = tmp_path / "query.png"
    red_path = tmp_path / "red.png"
    blue_path = tmp_path / "blue.png"
    _write_image(query_path, color=(0, 0, 255))
    _write_image(red_path, color=(0, 0, 255))
    _write_image(blue_path, color=(255, 0, 0))

    query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    records = [
        ImageRecord("blue.png", blue_path, None),
        ImageRecord("red.png", red_path, None),
    ]
    response = retrieve_images(
        query,
        records,
        mode="color",
        top_k=2,
        cache_dir=tmp_path / ".cache",
    )

    assert response.mode == "color"
    assert response.execution_seconds >= 0
    assert [result.image_id for result in response.results] == [
        "red.png",
        "blue.png",
    ]


@pytest.mark.parametrize("shape_descriptor", ["fourier", "hu"])
def test_shape_retrieval_compares_every_category_without_the_neural_extension(
    tmp_path,
    monkeypatch,
    shape_descriptor,
):
    query_path = tmp_path / "query.png"
    same_path = tmp_path / "same.png"
    different_path = tmp_path / "different.png"
    _write_image(query_path, rectangle=((30, 30), (70, 60)))
    _write_image(same_path, rectangle=((30, 30), (70, 60)))
    _write_image(different_path, rectangle=((10, 35), (90, 65)))

    def forbidden(*args, **kwargs):
        raise AssertionError("Shape search must not use the neural extension")

    monkeypatch.setattr(
        retrieval_module, "extract_semantic_features_from_bgr", forbidden
    )
    monkeypatch.setattr(retrieval_module, "load_semantic_labels", forbidden)

    response = retrieve_images(
        cv2.imread(str(query_path), cv2.IMREAD_COLOR),
        [
            ImageRecord("different.png", different_path, "cup"),
            ImageRecord("same.png", same_path, "watch"),
        ],
        mode="shape",
        top_k=2,
        shape_descriptor=shape_descriptor,
        cache_dir=tmp_path / ".cache",
    )

    assert response.mode == "shape"
    assert response.query_label is None
    assert response.compared_references == 2
    assert [result.image_id for result in response.results] == [
        "same.png",
        "different.png",
    ]


def test_retrieval_reports_references_without_a_usable_descriptor(tmp_path):
    query_path = tmp_path / "query.png"
    uniform_path = tmp_path / "uniform.png"
    broken_path = tmp_path / "broken.png"
    _write_image(query_path, rectangle=((30, 30), (70, 60)))
    _write_image(uniform_path)
    broken_path.write_bytes(b"not an image")
    query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    records = [
        ImageRecord("broken.png", broken_path, None),
        ImageRecord("query.png", query_path, None),
        ImageRecord("uniform.png", uniform_path, None),
    ]

    shape = retrieve_images(
        query, records, mode="shape", top_k=5, cache_dir=tmp_path / ".cache"
    )
    color = retrieve_images(
        query, records, mode="color", top_k=5, cache_dir=tmp_path / ".cache"
    )

    assert shape.skipped_references == ["broken.png", "uniform.png"]
    assert color.skipped_references == ["broken.png"]
    assert color.compared_references == 2


def test_retrieval_rejects_unknown_shape_descriptor(tmp_path):
    with pytest.raises(ValueError, match="shape_descriptor"):
        retrieve_images(
            np.zeros((10, 10, 3), dtype=np.uint8),
            [ImageRecord("one.png", tmp_path / "one.png", None)],
            mode="shape",
            top_k=1,
            shape_descriptor="unknown",
        )


def test_neural_extension_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv(retrieval_module.EXTENSIONS_VARIABLE, raising=False)
    assert not retrieval_module.extensions_enabled()
    monkeypatch.setenv(retrieval_module.EXTENSIONS_VARIABLE, "1")
    assert retrieval_module.extensions_enabled()


def test_complete_combined_retrieval_ranks_matching_color_and_shape_first(tmp_path):
    query_path = tmp_path / "query.png"
    same_path = tmp_path / "same.png"
    same_color_different_shape_path = tmp_path / "same-color-different-shape.png"
    same_shape_different_color_path = tmp_path / "same-shape-different-color.png"

    query_image = np.full((120, 120, 3), 255, dtype=np.uint8)
    cv2.circle(query_image, (60, 60), 30, (0, 0, 255), -1)
    same_color_different_shape = np.full_like(query_image, 255)
    cv2.rectangle(
        same_color_different_shape,
        (30, 30),
        (90, 90),
        (0, 0, 255),
        -1,
    )
    same_shape_different_color = np.full_like(query_image, 255)
    cv2.circle(same_shape_different_color, (60, 60), 30, (255, 0, 0), -1)

    for path, image in (
        (query_path, query_image),
        (same_path, query_image),
        (same_color_different_shape_path, same_color_different_shape),
        (same_shape_different_color_path, same_shape_different_color),
    ):
        assert cv2.imwrite(str(path), image)

    response = retrieve_images(
        query_image,
        [
            ImageRecord("same-color-different-shape.png", same_color_different_shape_path, None),
            ImageRecord("same-shape-different-color.png", same_shape_different_color_path, None),
            ImageRecord("same.png", same_path, None),
        ],
        mode="combined",
        top_k=3,
        cache_dir=tmp_path / ".cache",
    )

    assert response.mode == "combined"
    assert response.results[0].image_id == "same.png"
    assert 0 <= response.results[0].score <= 1


def test_semantic_retrieval_returns_only_the_detected_local_category(
    tmp_path,
    monkeypatch,
):
    query = np.full((100, 100, 3), (0, 0, 255), dtype=np.uint8)
    cup_path = tmp_path / "cup.png"
    watch_path = tmp_path / "watch.png"
    _write_image(cup_path, color=(0, 0, 255))
    _write_image(watch_path, color=(255, 0, 0))

    def fake_features(image, *, model_cache_dir):
        if image[50, 50, 2] > image[50, 50, 0]:
            return np.array([0.9, 0.1], dtype=np.float32)
        return np.array([0.1, 0.9], dtype=np.float32)

    monkeypatch.setattr(
        retrieval_module,
        "extract_semantic_features_from_bgr",
        fake_features,
    )
    monkeypatch.setattr(
        retrieval_module,
        "load_semantic_labels",
        lambda model_cache_dir: {0: "coffee mug", 1: "watch"},
    )

    response = retrieve_images(
        query,
        [
            ImageRecord("watch.png", watch_path, "watch"),
            ImageRecord("cup.png", cup_path, "cup"),
        ],
        mode="semantic",
        top_k=5,
        cache_dir=tmp_path / ".cache",
    )

    assert response.mode == "semantic"
    assert response.query_label == "cup"
    assert [result.image_id for result in response.results] == ["cup.png"]


def test_semantic_retrieval_does_not_return_other_categories_when_missing(
    tmp_path,
    monkeypatch,
):
    query = np.full((100, 100, 3), 255, dtype=np.uint8)
    cup_path = tmp_path / "cup.png"
    _write_image(cup_path, color=(0, 0, 255))
    monkeypatch.setattr(
        retrieval_module,
        "extract_semantic_features_from_bgr",
        lambda image, *, model_cache_dir: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(
        retrieval_module,
        "load_semantic_labels",
        lambda model_cache_dir: {0: "Granny Smith", 1: "coffee mug"},
    )

    response = retrieve_images(
        query,
        [ImageRecord("cup.png", cup_path, "cup")],
        mode="semantic",
        top_k=5,
        cache_dir=tmp_path / ".cache",
    )

    assert response.query_label == "apple"
    assert response.results == []


def test_semantic_shape_extension_does_not_return_another_category_when_missing(
    tmp_path,
    monkeypatch,
):
    query = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.rectangle(query, (30, 30), (70, 70), (0, 0, 255), -1)
    cup_path = tmp_path / "cup.png"
    _write_image(cup_path, rectangle=((30, 30), (70, 70)))
    monkeypatch.setattr(
        retrieval_module,
        "extract_semantic_features_from_bgr",
        lambda image, *, model_cache_dir: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(
        retrieval_module,
        "load_semantic_labels",
        lambda model_cache_dir: {0: "Granny Smith", 1: "coffee mug"},
    )

    response = retrieve_images(
        query,
        [ImageRecord("cup.png", cup_path, "cup")],
        mode="semantic_shape",
        top_k=5,
        cache_dir=tmp_path / ".cache",
    )

    assert response.query_label == "apple"
    assert response.results == []


def test_color_retrieval_supports_each_experiment_metric(tmp_path):
    query_path = tmp_path / "query.png"
    red_path = tmp_path / "red.png"
    _write_image(query_path, color=(0, 0, 255))
    _write_image(red_path, color=(0, 0, 255))
    query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    record = ImageRecord("red.png", red_path, None)

    for metric in ("bhattacharyya", "intersection", "correlation", "chi_square"):
        response = retrieve_images(
            query,
            [record],
            mode="color",
            top_k=1,
            cache_dir=tmp_path / ".cache",
            color_metric=metric,
        )
        assert response.results[0].image_id == "red.png"


def test_retrieval_rejects_empty_dataset_and_invalid_query(tmp_path):
    query = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="empty"):
        retrieve_images(
            query,
            [],
            mode="color",
            top_k=1,
            cache_dir=tmp_path / ".cache",
        )
    with pytest.raises(ValueError, match="three-channel"):
        retrieve_images(
            np.zeros((10, 10), dtype=np.uint8),
            [ImageRecord("one.png", tmp_path / "one.png", None)],
            mode="color",
            top_k=1,
            cache_dir=tmp_path / ".cache",
        )


def test_retrieval_rejects_unknown_color_metric(tmp_path):
    query = np.zeros((10, 10, 3), dtype=np.uint8)
    record = ImageRecord("one.png", tmp_path / "one.png", None)
    with pytest.raises(ValueError, match="Unsupported"):
        retrieve_images(
            query,
            [record],
            mode="color",
            top_k=1,
            cache_dir=tmp_path / ".cache",
            color_metric="unknown",
        )


def test_retrieval_returns_all_available_results_when_k_is_larger(tmp_path):
    query_path = tmp_path / "query.png"
    reference_path = tmp_path / "reference.png"
    _write_image(query_path, color=(0, 0, 255))
    _write_image(reference_path, color=(0, 0, 255))
    query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    record = ImageRecord("reference.png", reference_path, None)

    response = retrieve_images(
        query,
        [record],
        mode="color",
        top_k=10,
        cache_dir=tmp_path / ".cache",
    )

    assert [result.image_id for result in response.results] == ["reference.png"]


def test_shape_retrieval_rejects_query_without_usable_contour(tmp_path):
    query = np.full((100, 100, 3), 255, dtype=np.uint8)
    reference_path = tmp_path / "reference.png"
    _write_image(reference_path, rectangle=((30, 30), (70, 70)))
    record = ImageRecord("reference.png", reference_path, None)

    with pytest.raises(ValueError, match="no usable shape contour"):
        retrieve_images(
            query,
            [record],
            mode="shape",
            top_k=1,
            cache_dir=tmp_path / ".cache",
        )
