"""Integration tests on the prepared Caltech-101 collection.

They are skipped on a computer where the dataset has not been prepared.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api_server
from image_search.color_features import extract_color_features_from_bgr
from image_search.data import load_query_image, load_reference_images
from image_search.feature_cache import FeatureCache
from image_search.preprocessing import preprocess_image
from image_search.retrieval import (
    MAX_DIMENSION,
    descriptor_matrix,
    reference_descriptors,
    retrieve_images,
)
from image_search.shape_features import extract_shape_fourier_features_from_bgr

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "data" / "reference"
QUERIES = ROOT / "data" / "queries"
CACHE = ROOT / ".cache"

pytestmark = pytest.mark.skipif(
    not (REFERENCES / "sunflower").is_dir() or not (QUERIES / "sunflower").is_dir(),
    reason="the Caltech-101 split has not been prepared",
)


@pytest.fixture(scope="module")
def records():
    return load_reference_images(REFERENCES)


@pytest.fixture(scope="module")
def cache():
    return FeatureCache(CACHE)


def _query(category):
    return sorted((QUERIES / category).glob("*.jpg"))[0]


def _prepared(path):
    return preprocess_image(load_query_image(path), max_dimension=MAX_DIMENSION)


def test_split_has_the_documented_size_and_no_shared_image(records):
    queries = load_reference_images(QUERIES)

    assert len(records) == 8634
    assert len({record.label for record in records}) == 102
    assert len(queries) == 510
    assert len({record.label for record in queries}) == 102
    assert not {record.image_id for record in records} & {
        record.image_id for record in queries
    }


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "color"},
        {"mode": "shape", "shape_descriptor": "fourier"},
        {"mode": "shape", "shape_descriptor": "hu"},
    ],
)
def test_a_reference_image_retrieves_itself_first(records, cache, options):
    record = next(item for item in records if item.label == "starfish")

    response = retrieve_images(
        load_query_image(record.path), records, top_k=10, cache=cache, **options
    )

    assert response.results[0].image_id == record.image_id
    assert response.results[0].score == pytest.approx(0, abs=1e-6)
    scores = [result.score for result in response.results]
    assert scores == sorted(scores)


def test_color_ranking_matches_a_direct_opencv_comparison(records, cache):
    path = _query("sunflower")
    available, matrix = descriptor_matrix(
        records, reference_descriptors(records, kind="color", cache=cache)
    )
    query = extract_color_features_from_bgr(_prepared(path))
    direct = np.array(
        [cv2.compareHist(query, row, cv2.HISTCMP_BHATTACHARYYA) for row in matrix]
    )

    response = retrieve_images(
        load_query_image(path), records, mode="color", top_k=10, cache=cache
    )

    order = np.argsort(direct, kind="stable")[:10]
    assert [result.image_id for result in response.results] == [
        available[index].image_id for index in order
    ]
    assert [result.score for result in response.results] == pytest.approx(
        direct[order], abs=1e-6
    )


def test_fourier_ranking_matches_the_written_formula(records, cache):
    path = _query("starfish")
    available, matrix = descriptor_matrix(
        records, reference_descriptors(records, kind="shape", cache=cache)
    )
    query = extract_shape_fourier_features_from_bgr(_prepared(path)).astype(float)
    references = matrix.astype(float)
    direct = np.sqrt((((query - references) / references.std(axis=0)) ** 2).sum(axis=1))

    response = retrieve_images(
        load_query_image(path), records, mode="shape", top_k=10, cache=cache
    )

    order = np.argsort(direct, kind="stable")[:10]
    assert [result.image_id for result in response.results] == [
        available[index].image_id for index in order
    ]
    assert [result.score for result in response.results] == pytest.approx(direct[order])


@pytest.mark.parametrize(
    ("category", "options"),
    [
        ("sunflower", {"mode": "color"}),
        ("starfish", {"mode": "shape", "shape_descriptor": "fourier"}),
        ("starfish", {"mode": "shape", "shape_descriptor": "hu"}),
    ],
)
def test_api_returns_the_backend_ranking(records, cache, category, options):
    path = _query(category)
    expected = retrieve_images(
        load_query_image(path), records, top_k=6, cache=cache, **options
    )

    response = TestClient(api_server.app).post(
        "/api/search",
        files={"image": (path.name, path.read_bytes())},
        data={"top_k": "6", **options},
    )

    assert [
        (item["image_id"], item["score"]) for item in response.json()["results"]
    ] == [(result.image_id, round(result.score, 6)) for result in expected.results]
