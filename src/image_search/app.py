"""Streamlit interface for color and shape image retrieval."""

import sys
from html import escape
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import cv2
import numpy as np

from image_search.data import (
    DatasetScan,
    load_query_image,
    load_reference_image,
    scan_reference_images,
)
from image_search.explanation import contour_view, dominant_colors
from image_search.feature_cache import FeatureCache
from image_search.preprocessing import preprocess_image
from image_search.retrieval import (
    MAX_DIMENSION,
    RetrievalResponse,
    RetrievalResult,
    default_worker_count,
    extensions_enabled,
    retrieve_images,
    run_retrieval,
)
from image_search.validation import ImageValidationError, decode_image_bytes

__all__ = [
    "RetrievalResponse",
    "RetrievalResult",
    "main",
    "render_app",
    "retrieve_images",
    "run_retrieval",
]

GALLERY_COLUMNS = 3
SAMPLE_COLUMNS = 4
QUERY_ROOT = PROJECT_ROOT / "data" / "queries"
SAMPLE_CATEGORIES = (
    "sunflower",
    "stop_sign",
    "pizza",
    "accordion",
    "starfish",
    "yin_yang",
    "Motorbikes",
    "strawberry",
)
MODE_OPTIONS = {
    "Color": ("color",),
    "Shape": ("shape",),
    "Compare both": ("color", "shape"),
}
MODE_CAPTIONS = {
    "Color": "Color distribution",
    "Shape": "Contour of the main object",
    "Compare both": "Both methods side by side",
}
EXTENSION_OPTIONS = {
    "Extension: predicted category": ("semantic",),
    "Extension: shape within the category": ("semantic_shape",),
}
DESCRIPTOR_OPTIONS = {
    "Fourier descriptors": "fourier",
    "Hu moments": "hu",
}
MODE_TITLES = {
    "color": "Closest colors",
    "shape": "Closest contours",
    "semantic": "By predicted category",
    "semantic_shape": "By shape within the predicted category",
}
SCORE_NOTES = {
    "color": "Bhattacharyya distance between HSV histograms. 0 = identical.",
    "shape": "Standardized Euclidean distance between contours. 0 = identical.",
    "semantic": "Extension outside the scope: distance between network predictions.",
    "semantic_shape": "Extension outside the scope: contours of a single category.",
}
CONTOUR_MODES = {"shape", "semantic_shape"}
CONTOUR_BGR = (112, 58, 146)
CONTOUR_EDGE_BGR = (255, 255, 255)
RETRIEVAL_ERRORS = (
    ImageValidationError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    cv2.error,
)
STYLE = """
<style>
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1320px; padding-top: 3.2rem; }
[data-testid="stSidebar"] { border-right: 0; }
[data-testid="stSidebarCollapseButton"] button { color: #beb6d0; }
.brand { display: flex; margin-bottom: 1.4rem; align-items: center; gap: 10px; font-size: 1.1rem; font-weight: 650; }
.brand i { width: 20px; height: 20px; border-radius: 50%; background: #b9a7ea; }
.brand i + i { margin-left: -21px; background: none; border: 2.4px solid #dc9dc4; }
.stApp h1 { max-width: 15ch; font-size: clamp(2.3rem, 4.6vw, 3.8rem); font-weight: 620; line-height: 1.02; letter-spacing: -.035em; }
.stApp h3 { padding-bottom: .3rem; font-size: 1.32rem; font-weight: 620; letter-spacing: -.02em; }
.lead { max-width: 58ch; margin-bottom: 1rem; color: #65606f; font-size: 1.1rem; }
.section-title { margin: .7rem 0 .5rem; font-size: 1.15rem; font-weight: 620; }
.stApp strong { white-space: nowrap; }
[class*="st-key-card-"] [data-testid="stMarkdownContainer"], .st-key-query [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stCaptionContainer"] { color: #65606f; opacity: 1; }
[data-testid="stCaptionContainer"] p { opacity: 1; }
.note { color: #65606f; font-size: .92rem; }
.shared { width: fit-content; padding: 6px 13px; background: #efebfb; border-radius: 7px; }

[data-testid="stBaseButton-primary"] { min-height: 52px; }
[data-testid="stBaseButton-primary"] p { color: #fff; font-size: 1.04rem; font-weight: 650; }
[data-testid="stBaseButton-primary"]:hover { background: #a8487f; border-color: #a8487f; }
[data-testid="stMain"] [data-testid="stBaseButton-secondary"]:hover { border-color: #7a2b5c; color: #27252e; }

[data-testid="stFileUploaderDropzone"] { flex-direction: column; align-items: center; gap: 12px; padding: 22px 16px; background: #35313f; border: 1.5px dashed #8f78d2; border-radius: 14px; }
[data-testid="stFileUploaderDropzone"]:hover { background: #3f3a4c; border-color: #b9a7ea; }
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"]::before { content: "Drop an image here"; font-weight: 620; }
[data-testid="stFileUploaderDropzone"] > span > button [data-testid="stMarkdownContainer"] { display: none; }
[data-testid="stFileUploaderDropzone"] > span > button::after { content: "Browse"; margin-left: 8px; }
[data-testid="stFileUploaderDropzone"] > span { width: auto; }

[data-testid="stElementContainer"]:has(> [data-testid="stRadio"]), [data-testid="stRadio"], [data-testid="stRadioGroup"] { width: 100% !important; }
[data-testid="stRadioGroup"] { gap: 8px; }
[data-testid="stRadioGroup"] > div { position: relative; width: 100%; padding: 9px 14px; border: 1.5px solid #4c4659; border-radius: 9px; transition: border-color .2s, background-color .2s; }
[data-testid="stRadioGroup"] > div:hover { border-color: #8f78d2; }
[data-testid="stRadioGroup"] label::after { content: ""; position: absolute; z-index: 1; inset: 0; cursor: pointer; }
[data-testid="stRadioGroup"] label > div > div:first-child { display: none; }
[data-testid="stRadioGroup"] label p { font-weight: 600; }
[data-testid="stRadioCaption"], [data-testid="stRadioCaption"] > div { width: 100%; margin: 0; padding: 0; }
[data-testid="stRadioCaption"] p { color: #beb6d0; font-size: .86rem; line-height: 1.35; }
[data-testid="stRadioGroup"] > div:has(input:checked) { background: #b9a7ea; border-color: #b9a7ea; }
[data-testid="stRadioGroup"] > div:has(input:checked) label p { color: #27252e; }
[data-testid="stRadioGroup"] > div:has(input:checked) [data-testid="stRadioCaption"] :is(div, p) { color: #3f3a4c; opacity: 1; }
[data-testid="stRadioGroup"] > div:has(input:focus-visible) { outline: 2.5px solid #f4f1fb; outline-offset: 2px; }

/* Photographs keep their own colors, proportions, and at most their own size. */
[data-testid="stElementContainer"]:has(> [data-testid="stFullScreenFrame"]), [data-testid="stFullScreenFrame"], [data-testid="stFullScreenFrame"] > div, [data-testid="stImage"], [data-testid="stImageContainer"] { width: 100% !important; }
[data-testid="stImage"] img { width: 100% !important; height: 190px; padding: 10px; object-fit: scale-down; background: #f1eef8; border-radius: 9px; }
.st-key-query [data-testid="stImage"] img { height: 250px; background: #fff; border: 1.5px solid #27252e; }
[class*="st-key-card-"], [class*="st-key-tile-"] { padding: 10px; gap: 10px; background: #fff; border: 1px solid #e4dff0; border-radius: 14px; transition: border-color .2s, box-shadow .3s; }
[class*="st-key-card-"]:hover, [class*="st-key-tile-"]:hover { border-color: #c5bdd8; box-shadow: 0 12px 32px -16px rgb(45 30 70 / .22); }

.palette { display: flex; height: 12px; overflow: hidden; border-radius: 4px; }
.palette i { min-width: 3px; }
.silhouette { display: block; width: 100%; height: 78px; padding: 6px; background: #fff; border: 1px solid #e4dff0; border-radius: 9px; }
.st-key-query .silhouette { height: 130px; }
.silhouette polygon { fill: #f8ecf3; stroke: #7a2b5c; stroke-width: 2; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
.result-line { display: flex; flex-direction: column; margin-top: 10px; }
.result-line span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
.result-line b { font-size: 1.12rem; font-weight: 640; }
.result-category { color: #65606f; font-size: .88rem; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""


def _load_uploaded_query(uploaded_file: Any) -> np.ndarray:
    """Decode a Streamlit uploaded file as a validated BGR image."""
    return decode_image_bytes(uploaded_file.getvalue(), uploaded_file.name)


def _decimal(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _sample_paths() -> list[Path]:
    """Return one repeatable query image for a few recognizable categories."""
    paths = []
    for category in SAMPLE_CATEGORIES:
        paths.extend(sorted((QUERY_ROOT / category).glob("*.jpg"))[:1])
    return paths


def _render_samples(st, title: str) -> None:
    samples = _sample_paths()
    if not samples:
        return
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    for start in range(0, len(samples), SAMPLE_COLUMNS):
        row = samples[start : start + SAMPLE_COLUMNS]
        for column, path in zip(st.columns(SAMPLE_COLUMNS), row):
            category = path.parent.name
            with column, st.container(key=f"tile-{category}"):
                st.image(str(path))
                if st.button(
                    category.replace("_", " "),
                    key=f"sample-{category}",
                    width="stretch",
                ):
                    st.session_state["sample"] = path
                    st.rerun()


def _palette_html(image: np.ndarray) -> str:
    colors = dominant_colors(image)
    segments = "".join(
        f'<i style="flex:{color.share * 100:.2f};background:{color.hex}"></i>'
        for color in colors
    )
    return f'<div class="palette" role="img" aria-label="Dominant colors">{segments}</div>'


def _silhouette_html(image: np.ndarray) -> str:
    """Draw the measured contour apart from the photograph."""
    view = contour_view(image)
    if view is None:
        return '<div class="note">No reliable contour</div>'
    points = " ".join(f"{x},{y}" for x, y in view.points)
    return (
        f'<svg class="silhouette" viewBox="0 0 {view.width} {view.height}" '
        f'role="img" aria-label="Measured contour"><polygon points="{points}"/></svg>'
    )


def _trace_contour(image: np.ndarray) -> np.ndarray:
    """Return a copy with only the contour line added."""
    traced = image.copy()
    view = contour_view(image)
    if view is not None:
        points = [np.array(view.points, dtype=np.int32)]
        width = max(2, round(max(image.shape[:2]) / 120))
        # A light edge keeps the plum line visible on dark photographs.
        cv2.polylines(traced, points, True, CONTOUR_EDGE_BGR, 2 * width + 1, cv2.LINE_AA)
        cv2.polylines(traced, points, True, CONTOUR_BGR, width, cv2.LINE_AA)
    return traced


def _render_photo(st, source: Any, prepared: np.ndarray, *, traced: bool) -> None:
    """Show the original file, or a traced copy when the user asks for it."""
    if traced:
        st.image(_trace_contour(prepared), channels="BGR")
    else:
        st.image(source)


def _render_query(
    st, source: Any, image: np.ndarray, name: str, *, traced: bool
) -> None:
    prepared = preprocess_image(image, max_dimension=MAX_DIMENSION)
    st.markdown('<div class="section-title">Query image</div>', unsafe_allow_html=True)
    _render_photo(st, source, prepared, traced=traced)
    st.markdown(
        f'<div class="note">{escape(name)}</div>'
        '<div class="section-title">Dominant colors</div>'
        f"{_palette_html(prepared)}"
        '<div class="section-title">Measured contour</div>'
        f"{_silhouette_html(prepared)}",
        unsafe_allow_html=True,
    )


def _render_response(
    st,
    response: RetrievalResponse,
    scan: DatasetScan,
    *,
    columns: int,
    traced: bool,
) -> None:
    st.subheader(MODE_TITLES[response.mode])
    st.markdown(
        f"**{len(response.results)}** results among "
        f"**{response.compared_references}** references, in "
        f"**{_decimal(response.execution_seconds, 3)} s**"
    )
    st.caption(SCORE_NOTES[response.mode])
    if response.query_label is not None:
        st.info(f"Predicted category: {response.query_label}")
    if response.skipped_references:
        reason = (
            "no reliable contour or unreadable"
            if response.mode in CONTOUR_MODES
            else "unreadable"
        )
        with st.expander(
            f"{len(response.skipped_references)} references skipped ({reason})"
        ):
            st.text("\n".join(response.skipped_references))
    if not response.results:
        st.info("No image of this category in the local collection.")
        return

    record_by_id = {record.image_id: record for record in scan.records}
    for start in range(0, len(response.results), columns):
        row = response.results[start : start + columns]
        for offset, (column, result) in enumerate(zip(st.columns(columns), row)):
            record = record_by_id[result.image_id]
            rank = start + offset + 1
            with column, st.container(key=f"card-{response.mode}-{rank}"):
                image = load_reference_image(record)
                evidence = ""
                if image is not None:
                    prepared = preprocess_image(image, max_dimension=MAX_DIMENSION)
                    uses_contour = response.mode in CONTOUR_MODES
                    _render_photo(
                        st, str(record.path), prepared, traced=traced and uses_contour
                    )
                    evidence = (
                        _silhouette_html(prepared)
                        if uses_contour
                        else _palette_html(prepared)
                    )
                category = (record.label or "uncategorized").replace("_", " ")
                st.markdown(
                    f"{evidence}"
                    '<div class="result-line">'
                    f"<span>{rank}. {escape(result.filename)}</span>"
                    f"<b>{_decimal(result.score, 4)}</b></div>"
                    f'<div class="result-category">{escape(category)}</div>',
                    unsafe_allow_html=True,
                )


def render_app() -> None:
    """Render the interactive Streamlit retrieval interface."""
    import streamlit as st

    st.set_page_config(
        page_title="Image Search by Visual Similarity",
        layout="wide",
    )
    st.markdown(STYLE, unsafe_allow_html=True)

    @st.cache_resource
    def shared_cache(directory: str) -> FeatureCache:
        return FeatureCache(directory, max_workers=default_worker_count())

    options = dict(MODE_OPTIONS)
    if extensions_enabled():
        options.update(EXTENSION_OPTIONS)

    with st.sidebar:
        st.markdown(
            '<div class="brand"><i></i><i></i>Visual Similarity</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Query image (JPG, JPEG or PNG)",
            type=["jpg", "jpeg", "png"],
        )
        mode_label = st.radio(
            "Search method",
            list(options),
            captions=[MODE_CAPTIONS.get(label, "") for label in options],
        )
        modes = options[mode_label]
        descriptor_label = st.selectbox(
            "Shape descriptor",
            list(DESCRIPTOR_OPTIONS),
            disabled=not CONTOUR_MODES & set(modes),
            help="Both descriptors summarize the same main contour.",
        )
        top_k = st.number_input(
            "Number of results (K)",
            min_value=1,
            value=6,
            step=1,
        )
        traced = st.toggle(
            "Trace the contour on photos",
            disabled=not CONTOUR_MODES & set(modes),
        )
        traced = traced and bool(CONTOUR_MODES & set(modes))
        start_search = st.button(
            "Search",
            key="search-button",
            type="primary",
            width="stretch",
        )
        with st.expander("Folders"):
            reference_directory = st.text_input(
                "Reference collection",
                value=str(PROJECT_ROOT / "data" / "reference"),
            )
            cache_directory = st.text_input(
                "Descriptor cache",
                value=str(PROJECT_ROOT / ".cache"),
            )

    query_image: np.ndarray | None = None
    if uploaded_file is not None:
        st.session_state.pop("sample", None)
    sample: Path | None = st.session_state.get("sample")
    if uploaded_file is not None or sample is not None:
        try:
            if sample is None:
                query_image = _load_uploaded_query(uploaded_file)
                query_name = uploaded_file.name
                query_source = uploaded_file.getvalue()
            else:
                query_image = load_query_image(sample)
                query_name = f"{sample.parent.name}/{sample.name}"
                query_source = str(sample)
        except ImageValidationError:
            st.error(
                "The image cannot be read or its format is not supported. "
                "Choose a valid JPG, JPEG or PNG image."
            )
            return
        query_column, main_column = st.columns([1, 3.4], gap="large")
        with query_column, st.container(key="query"):
            _render_query(st, query_source, query_image, query_name, traced=traced)
            if sample is not None and st.button("Change example", key="clear-sample"):
                st.session_state.pop("sample", None)
                st.rerun()
    else:
        main_column = st.container()

    request = (
        getattr(uploaded_file, "file_id", None),
        sample,
        modes,
        descriptor_label,
        top_k,
        reference_directory,
        cache_directory,
    )
    with main_column:
        if start_search:
            st.session_state.pop("search", None)
            if query_image is None:
                st.error("Select a query image before searching.")
                return
            with st.spinner("Comparing with the reference collection…"):
                try:
                    scan = scan_reference_images(reference_directory)
                except RETRIEVAL_ERRORS:
                    st.error(
                        "Unusable reference collection: this folder is missing "
                        f"or contains no image. Folder: {reference_directory}"
                    )
                    return
                outcomes: list[RetrievalResponse | str] = []
                for mode in modes:
                    try:
                        outcomes.append(
                            retrieve_images(
                                query_image,
                                scan.records,
                                mode=mode,
                                top_k=int(top_k),
                                shape_descriptor=DESCRIPTOR_OPTIONS[descriptor_label],
                                cache_dir=cache_directory,
                                cache=shared_cache(cache_directory),
                            )
                        )
                    except RETRIEVAL_ERRORS as exc:
                        message = str(exc)
                        if "no usable shape contour" in message:
                            message = (
                                "No reliable contour was found in this image. "
                                "Try the color search."
                            )
                        outcomes.append(message)
            st.session_state["search"] = (request, scan, outcomes)

        stored = st.session_state.get("search")
        if stored is None or stored[0] != request:
            if query_image is None:
                st.title("Image Search by Visual Similarity")
                st.markdown(
                    '<div class="lead">Choose a photo in the left panel. Its '
                    "colors or its contour are compared with the whole collection, without "
                    "reading file names or categories.</div>",
                    unsafe_allow_html=True,
                )
                _render_samples(st, "Try an image from the test collection")
            else:
                st.markdown(
                    '<div class="section-title">Image ready. Start the search.</div>',
                    unsafe_allow_html=True,
                )
                _render_samples(st, "Or choose another example")
            return
        _, scan, outcomes = stored
        if scan.skipped_files:
            with st.expander(f"{len(scan.skipped_files)} unsupported files skipped"):
                st.text("\n".join(scan.skipped_files))

        comparing = len(outcomes) == 2
        if comparing and not any(isinstance(outcome, str) for outcome in outcomes):
            first, second = ({item.image_id for item in outcome.results} for outcome in outcomes)
            shared = len(first & second)
            st.markdown(
                '<div class="shared">No image in common: the two methods do not '
                "measure the same thing.</div>"
                if shared == 0
                else f'<div class="shared">Images in common between the two methods: {shared}</div>',
                unsafe_allow_html=True,
            )
        containers = st.columns(2, gap="large") if comparing else [st.container()]
        for container, outcome in zip(containers, outcomes):
            with container:
                if isinstance(outcome, str):
                    st.error(outcome)
                else:
                    _render_response(
                        st,
                        outcome,
                        scan,
                        columns=2 if comparing else GALLERY_COLUMNS,
                        traced=traced,
                    )


def main() -> None:
    render_app()


if __name__ == "__main__":
    main()
