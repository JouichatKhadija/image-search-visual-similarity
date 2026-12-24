"""End-to-end tests for the color and shape retrieval workflows."""

import cv2
import numpy as np
import pytest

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


def test_complete_shape_retrieval_workflow(tmp_path):
    query_path = tmp_path / "query.png"
    same_path = tmp_path / "same.png"
    different_path = tmp_path / "different.png"
    _write_image(query_path, rectangle=((30, 30), (70, 60)))
    _write_image(same_path, rectangle=((30, 30), (70, 60)))
    _write_image(different_path, rectangle=((10, 35), (90, 65)))

    query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    records = [
        ImageRecord("different.png", different_path, None),
        ImageRecord("same.png", same_path, None),
    ]
    response = retrieve_images(
        query,
        records,
        mode="shape",
        top_k=2,
        cache_dir=tmp_path / ".cache",
    )

    assert response.mode == "shape"
    assert [result.image_id for result in response.results] == [
        "same.png",
        "different.png",
    ]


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
