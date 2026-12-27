"""End-to-end tests of the Streamlit interface."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from image_search.data import load_query_image, load_reference_images
from image_search.retrieval import retrieve_images

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "image_search" / "app.py"


def _png(color, box):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    if box is not None:
        cv2.rectangle(image, box[0], box[1], color, -1)
    return cv2.imencode(".png", image)[1].tobytes()


QUERY = _png((0, 0, 255), ((30, 30), (70, 60)))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("IMAGE_SEARCH_ENABLE_EXTENSIONS", raising=False)
    references = tmp_path / "reference" / "objects"
    references.mkdir(parents=True)
    (references / "same.png").write_bytes(QUERY)
    (references / "other.png").write_bytes(_png((255, 0, 0), ((5, 40), (95, 50))))
    (references / "blank.png").write_bytes(_png(None, None))
    (references / "notes.txt").write_text("ignored", encoding="utf-8")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.text_input[0].set_value(str(tmp_path / "reference"))
    app.text_input[1].set_value(str(tmp_path / ".cache"))
    return app.run()


def _text(app):
    return "\n".join(item.value for item in app.markdown)


def test_interface_offers_the_two_project_modes_and_their_comparison(app):
    assert not app.exception
    assert app.radio[0].options == ["Color", "Shape", "Compare both"]


def test_search_without_an_image_shows_an_error(app):
    app.button(key="search-button").click().run()

    assert not app.exception
    assert "Select a query image" in app.error[0].value


@pytest.mark.parametrize(
    ("mode", "result_groups"),
    [("Color", 1), ("Shape", 1), ("Compare both", 2)],
)
def test_search_displays_filenames_scores_and_runtime(app, mode, result_groups):
    app.file_uploader[0].set_value(("query.png", QUERY, "image/png"))
    app.radio[0].set_value(mode)
    app.number_input[0].set_value(1)
    app.button(key="search-button").click().run()

    assert not app.exception
    assert not app.error
    text = _text(app)
    assert text.count("1. same.png") == result_groups
    assert text.count("<b>0.0000</b>") == result_groups
    assert " s**" in text
    assert len(app.subheader) == result_groups


def test_unusable_inputs_are_reported_without_a_crash(app, tmp_path):
    app.file_uploader[0].set_value(("query.png", b"junk", "image/png")).run()
    assert not app.exception
    assert "cannot be read" in app.error[0].value

    app.file_uploader[0].set_value(("blank.png", _png(None, None), "image/png"))
    app.radio[0].set_value("Shape")
    app.button(key="search-button").click().run()
    assert not app.exception
    assert "No reliable contour" in app.error[0].value

    empty = tmp_path / "empty"
    empty.mkdir()
    app.text_input[0].set_value(str(empty))
    app.button(key="search-button").click().run()
    assert not app.exception
    assert "Unusable reference collection" in app.error[0].value


def test_a_dataset_query_can_be_searched_without_uploading(app, tmp_path):
    query = tmp_path / "queries" / "pizza" / "one.png"
    query.parent.mkdir(parents=True)
    query.write_bytes(QUERY)

    app.session_state["sample"] = query
    app.button(key="search-button").click().run()

    assert not app.exception
    assert not app.error
    assert "pizza/one.png" in _text(app)
    assert "1. same.png" in _text(app)


def _photos(app):
    return [image.url for group in app.get("image") for image in group.proto.imgs]


def _search(app, mode, *, top_k=2, descriptor=None):
    app.file_uploader[0].set_value(("query.png", QUERY, "image/png"))
    app.radio[0].set_value(mode)
    app.number_input[0].set_value(top_k)
    if descriptor is not None:
        app.run()
        app.selectbox[0].set_value(descriptor)
    app.button(key="search-button").click().run()
    assert not app.exception
    assert not app.error
    return app


@pytest.mark.parametrize(
    ("label", "mode", "descriptor_label", "descriptor"),
    [
        ("Color", "color", None, "fourier"),
        ("Shape", "shape", "Fourier descriptors", "fourier"),
        ("Shape", "shape", "Hu moments", "hu"),
    ],
)
def test_displayed_ranking_is_the_backend_ranking(
    app, tmp_path, label, mode, descriptor_label, descriptor
):
    query = tmp_path / "query.png"
    query.write_bytes(QUERY)
    expected = retrieve_images(
        load_query_image(query),
        load_reference_images(tmp_path / "reference"),
        mode=mode,
        top_k=2,
        shape_descriptor=descriptor,
        cache_dir=tmp_path / "other-cache",
    )

    text = _text(_search(app, label, descriptor=descriptor_label))

    positions = []
    for rank, result in enumerate(expected.results, start=1):
        score = f"{result.score:.4f}"
        line = f"<span>{rank}. {result.filename}</span><b>{score}</b>"
        assert text.count(line) == 1
        positions.append(text.index(line))
    assert positions == sorted(positions)
    assert f"**{expected.compared_references}** references" in text


def test_evidence_matches_the_selected_method(app):
    color = _text(_search(app, "Color"))
    assert color.count('class="palette"') == 3  # the query and two results
    assert color.count('class="silhouette"') == 1  # the query only

    shape = _text(_search(app, "Shape"))
    assert shape.count('class="palette"') == 1
    assert shape.count('class="silhouette"') == 3


def test_contour_tracing_changes_photos_on_request_only(app):
    _search(app, "Shape")
    original = _photos(app)
    assert len(original) == 3

    app.toggle[0].set_value(True).run()
    assert not app.exception
    traced = _photos(app)
    assert "1. same.png" in _text(app)
    assert not set(original) & set(traced)

    app.toggle[0].set_value(False).run()
    assert _photos(app) == original


def test_skipped_references_and_shared_results_are_reported(app):
    # Color ranks the three references; shape cannot describe the blank one.
    _search(app, "Compare both", top_k=3)

    assert "Images in common between the two methods: 2" in _text(app)
    assert any("1 references skipped" in item.label for item in app.expander)
    assert any("1 unsupported files" in item.label for item in app.expander)
    assert "objects/blank.png" in "\n".join(item.value for item in app.text)


def test_k_larger_than_the_collection_returns_every_reference(app):
    assert _text(_search(app, "Color", top_k=50)).count('<div class="result-line">') == 3


def test_an_example_can_be_removed(app, tmp_path):
    query = tmp_path / "queries" / "pizza" / "one.png"
    query.parent.mkdir(parents=True)
    query.write_bytes(QUERY)
    app.session_state["sample"] = query
    app.run()

    app.button(key="clear-sample").click().run()

    assert not app.exception
    assert "sample" not in app.session_state
    assert len(app.title) == 1
