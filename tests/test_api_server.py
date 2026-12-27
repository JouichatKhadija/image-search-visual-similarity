"""Tests for the search API used by the React interface."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api_server
from image_search.feature_cache import FeatureCache


def _image(color=(0, 0, 255), box=((30, 30), (70, 60))):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    if box is not None:
        cv2.rectangle(image, box[0], box[1], color, -1)
    return image


def _png(image):
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    references = tmp_path / "reference"
    queries = tmp_path / "queries"
    for folder, image in {
        "red box": _image(),
        "blue_bar": _image((255, 0, 0), ((10, 40), (90, 55))),
        "blank": _image(box=None),
    }.items():
        (references / folder).mkdir(parents=True)
        (references / folder / "one.png").write_bytes(_png(image))
    (references / "notes.txt").write_text("ignored", encoding="utf-8")
    (queries / "pizza").mkdir(parents=True)
    (queries / "pizza" / "one.jpg").write_bytes(
        cv2.imencode(".jpg", _image())[1].tobytes()
    )
    monkeypatch.setattr(api_server, "REFERENCE_ROOT", references)
    monkeypatch.setattr(api_server, "QUERY_ROOT", queries)
    monkeypatch.setattr(api_server, "CACHE_ROOT", tmp_path / ".cache")
    monkeypatch.setattr(
        api_server, "feature_cache", FeatureCache(tmp_path / ".cache")
    )
    monkeypatch.delenv("IMAGE_SEARCH_ENABLE_EXTENSIONS", raising=False)
    # Without a context manager the background warm-up is not started.
    return TestClient(api_server.app)


def _search(client, content=None, filename="query.png", **form):
    return client.post(
        "/api/search",
        files={"image": (filename, _png(_image()) if content is None else content)},
        data={key: str(value) for key, value in form.items()},
    )


@pytest.mark.parametrize(
    "form",
    [
        {"mode": "color"},
        {"mode": "shape"},
        {"mode": "shape", "shape_descriptor": "hu"},
    ],
)
def test_search_returns_ranked_explained_results(client, form):
    response = _search(client, top_k=2, **form)

    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == form["mode"]
    assert data["query_label"] is None
    assert data["execution_seconds"] >= 0
    assert [item["rank"] for item in data["results"]] == [1, 2]
    first = data["results"][0]
    assert first["image_id"] == "red box/one.png"
    assert first["filename"] == "one.png"
    assert first["category"] == "red box"
    assert first["score"] <= data["results"][1]["score"]
    assert first["explanation"]["contour"]["points"]
    assert first["explanation"]["colors"]
    assert client.get(first["url"]).status_code == 200


def test_shape_search_reports_references_without_a_contour(client):
    data = _search(client, mode="shape", top_k=10).json()

    assert data["compared_references"] == 2
    assert data["skipped_references"] == ["blank/one.png"]


@pytest.mark.parametrize(
    ("content", "filename", "form", "status"),
    [
        (b"junk", "query.jpg", {"mode": "color"}, 400),
        (b"", "query.jpg", {"mode": "color"}, 400),
        (None, "query.gif", {"mode": "color"}, 400),
        (None, "query.png", {"mode": "color", "top_k": 0}, 400),
        (None, "query.png", {"mode": "unknown"}, 400),
        (None, "query.png", {"mode": "shape", "shape_descriptor": "x"}, 400),
        (_png(_image(box=None)), "query.png", {"mode": "shape"}, 422),
    ],
)
def test_search_rejects_invalid_requests_clearly(
    client, content, filename, form, status
):
    response = _search(client, content=content, filename=filename, **form)

    assert response.status_code == status
    assert response.json()["detail"]


def test_neural_modes_are_refused_by_default(client):
    response = _search(client, mode="semantic")

    assert response.status_code == 400
    assert "outside the project scope" in response.json()["detail"]


def test_empty_reference_collection_is_reported(client, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(api_server, "REFERENCE_ROOT", empty)

    assert _search(client, mode="color").status_code == 503
    assert client.get("/api/dataset").status_code == 503


def test_dataset_summary_reports_skipped_files(client):
    data = client.get("/api/dataset").json()

    assert data["image_count"] == 3
    assert data["category_count"] == 3
    assert data["skipped_files"] == ["notes.txt"]
    assert data["extensions_enabled"] is False


def test_samples_are_served_from_the_query_set(client):
    samples = client.get("/api/samples").json()["samples"]

    assert [sample["category"] for sample in samples] == ["pizza"]
    assert client.get(samples[0]["url"]).status_code == 200


def test_images_outside_the_collection_are_not_served(client):
    assert client.get("/api/images/%2e%2e/queries/pizza/one.jpg").status_code == 404
    assert client.get("/api/images/missing.png").status_code == 404


def test_evaluation_report_is_exposed(client, tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    monkeypatch.setattr(api_server, "EVALUATION_REPORT", report)
    assert client.get("/api/evaluation").status_code == 404

    report.write_text(json.dumps({"evaluations": []}), encoding="utf-8")
    assert client.get("/api/evaluation").json() == {"evaluations": []}


def test_warm_up_prepares_every_project_descriptor(client, tmp_path):
    api_server.warm_up_cache()

    assert client.get("/api/status").json() == {"status": "ok", "cache": "ready"}
    assert {path.stem for path in (tmp_path / ".cache").glob("*.npz")} == {
        "color-hsv",
        "shape-fourier",
        "shape-hu",
    }


def test_repeated_searches_return_the_same_ranking(client):
    def ranking():
        results = _search(client, mode="color", top_k=3).json()["results"]
        return [(item["image_id"], item["score"]) for item in results]

    first = ranking()
    assert [score for _, score in first] == sorted(score for _, score in first)
    assert ranking() == first


def test_k_larger_than_the_collection_returns_every_reference(client):
    data = _search(client, mode="color", top_k=50).json()

    assert data["top_k"] == len(data["results"]) == data["compared_references"] == 3


@pytest.mark.parametrize("extension", [".jpg", ".jpeg", ".png", ".JPG"])
def test_supported_formats_are_searchable(client, extension):
    content = cv2.imencode(extension.lower(), _image())[1].tobytes()

    response = _search(client, content, filename=f"query{extension}", mode="color")

    assert response.status_code == 200
    assert response.json()["results"][0]["image_id"] == "red box/one.png"


def test_served_photo_is_the_untouched_reference_file(client, tmp_path):
    result = _search(client, mode="color", top_k=1).json()["results"][0]

    content = client.get(result["url"]).content

    assert content == (tmp_path / "reference" / result["image_id"]).read_bytes()


def test_search_requires_an_image(client):
    assert client.post("/api/search", data={"mode": "color"}).status_code == 422


def test_missing_evaluation_report_is_reported(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "EVALUATION_REPORT", tmp_path / "missing.json")

    assert client.get("/api/evaluation").status_code == 404


def test_unexpected_search_failure_is_reported(client, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("disk error")

    monkeypatch.setattr(api_server, "retrieve_images", fail)

    response = _search(client, mode="color")

    assert response.status_code == 500
    assert "The search failed" in response.json()["detail"]


def test_warm_up_survives_a_missing_collection(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "REFERENCE_ROOT", tmp_path / "missing")
    monkeypatch.setattr(api_server, "warmup_state", {"status": "idle"})

    api_server.warm_up_cache()

    assert client.get("/api/status").json()["cache"] == "unavailable"
