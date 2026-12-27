"""FastAPI backend for the React visual-image-search interface."""

import json
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from image_search.data import (  # noqa: E402
    DatasetError,
    load_reference_image,
    load_reference_images,
    scan_reference_images,
)
from image_search.explanation import contour_view, dominant_colors  # noqa: E402
from image_search.feature_cache import FeatureCache  # noqa: E402
from image_search.preprocessing import preprocess_image  # noqa: E402
from image_search.retrieval import (  # noqa: E402
    EXTENSION_MODES,
    MAX_DIMENSION,
    RETRIEVAL_MODES,
    default_worker_count,
    extensions_enabled,
    reference_descriptors,
    retrieve_images,
)
from image_search.shape_features import SHAPE_DESCRIPTORS  # noqa: E402
from image_search.validation import (  # noqa: E402
    ImageValidationError,
    decode_image_bytes,
)

LOGGER = logging.getLogger(__name__)
REFERENCE_ROOT = Path(
    os.environ.get("IMAGE_SEARCH_REFERENCE_DIR", PROJECT_ROOT / "data" / "reference")
)
QUERY_ROOT = Path(
    os.environ.get("IMAGE_SEARCH_QUERY_DIR", PROJECT_ROOT / "data" / "queries")
)
CACHE_ROOT = PROJECT_ROOT / ".cache"
EVALUATION_REPORT = PROJECT_ROOT / "evaluation-report.json"
WEB_BUILD = PROJECT_ROOT / "web" / "dist"
SKIPPED_PREVIEW_LIMIT = 100
SAMPLE_CATEGORIES = (
    "sunflower",
    "stop_sign",
    "pizza",
    "butterfly",
    "accordion",
    "grand_piano",
    "umbrella",
    "starfish",
    "yin_yang",
    "Motorbikes",
    "watch",
    "strawberry",
)
SCORE_DESCRIPTIONS = {
    "color": "Bhattacharyya distance: 0 = identical histograms.",
    "shape": "Standardized Euclidean distance: 0 = identical contours.",
    "combined": "Balanced rank fusion: lower = more similar.",
    "semantic": "Distance between predictions: lower = more similar.",
    "semantic_shape": "Contour distance within the predicted category.",
}

feature_cache = FeatureCache(CACHE_ROOT, max_workers=default_worker_count())
warmup_state = {"status": "idle"}


def warm_up_cache() -> None:
    """Precompute reference descriptors so the first search is already fast."""
    warmup_state["status"] = "preparing"
    try:
        records = load_reference_images(REFERENCE_ROOT)
        reference_descriptors(records, kind="color", cache=feature_cache)
        for descriptor in SHAPE_DESCRIPTORS:
            reference_descriptors(
                records,
                kind="shape",
                cache=feature_cache,
                shape_descriptor=descriptor,
            )
    except (DatasetError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.warning("Reference descriptors could not be prepared: %s", exc)
        warmup_state["status"] = "unavailable"
    else:
        warmup_state["status"] = "ready"


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=warm_up_cache, daemon=True).start()
    yield


app = FastAPI(title="Image Search by Visual Similarity", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _file_inside(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if resolved_root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return path


def _explain(image) -> dict:
    """Describe the measured colors and contour of one preprocessed image."""
    contour = contour_view(image)
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "colors": [
            {"hex": color.hex, "share": round(color.share, 4)}
            for color in dominant_colors(image)
        ],
        "contour": None
        if contour is None
        else {
            "points": contour.points,
            "source": contour.source,
            "area_fraction": round(contour.area_fraction, 4),
        },
    }


@app.get("/api/status")
def status():
    return {"status": "ok", "cache": warmup_state["status"]}


@app.get("/api/dataset")
def dataset():
    """Report indexed images and safely skipped files."""
    try:
        scan = scan_reference_images(REFERENCE_ROOT)
    except DatasetError as exc:
        raise HTTPException(
            status_code=503,
            detail="The reference collection is empty or missing.",
        ) from exc
    return {
        "image_count": len(scan.records),
        "category_count": len({record.label for record in scan.records}),
        "skipped_count": len(scan.skipped_files),
        "skipped_files": scan.skipped_files[:SKIPPED_PREVIEW_LIMIT],
        "extensions_enabled": extensions_enabled(),
    }


@app.get("/api/samples")
def samples():
    """List a few query images that are absent from the reference collection."""
    items = []
    for category in SAMPLE_CATEGORIES:
        paths = sorted((QUERY_ROOT / category).glob("*.jpg"))
        if paths:
            relative = paths[0].relative_to(QUERY_ROOT).as_posix()
            items.append(
                {
                    "category": category,
                    "filename": paths[0].name,
                    "url": f"/api/queries/{quote(relative)}",
                }
            )
    return {"samples": items}


@app.get("/api/evaluation")
def evaluation():
    """Return the recorded evaluation of both descriptor families."""
    if not EVALUATION_REPORT.is_file():
        raise HTTPException(status_code=404, detail="No recorded evaluation.")
    return json.loads(EVALUATION_REPORT.read_text(encoding="utf-8"))


def _run_search(
    content: bytes,
    filename: str,
    mode: str,
    top_k: int,
    shape_descriptor: str,
) -> dict:
    try:
        pixels = decode_image_bytes(content, filename)
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail="The image cannot be read or its format is not supported. "
            "Choose a valid JPG, JPEG or PNG image.",
        ) from exc

    try:
        records = load_reference_images(REFERENCE_ROOT)
    except DatasetError as exc:
        raise HTTPException(
            status_code=503,
            detail="The reference collection is empty or missing. "
            "Prepare the dataset before searching.",
        ) from exc

    try:
        response = retrieve_images(
            pixels,
            records,
            mode=mode,
            top_k=top_k,
            shape_descriptor=shape_descriptor,
            cache_dir=CACHE_ROOT,
            cache=feature_cache,
        )
    except ValueError as exc:
        detail = str(exc)
        if "no usable shape contour" in detail:
            detail = (
                "No reliable contour was found in this image. "
                "Try the color search or an image with a plainer background."
            )
        raise HTTPException(status_code=422, detail=detail) from exc
    except (OSError, RuntimeError, cv2.error) as exc:
        LOGGER.exception("Search failed")
        raise HTTPException(
            status_code=500,
            detail=f"The search failed: {exc}",
        ) from exc

    record_by_id = {record.image_id: record for record in records}
    results = []
    for rank, result in enumerate(response.results, start=1):
        image = load_reference_image(record_by_id[result.image_id])
        results.append(
            {
                "rank": rank,
                "image_id": result.image_id,
                "filename": result.filename,
                "category": record_by_id[result.image_id].label,
                "score": round(result.score, 6),
                "url": f"/api/images/{quote(result.image_id)}",
                "explanation": None
                if image is None
                else _explain(preprocess_image(image, max_dimension=MAX_DIMENSION)),
            }
        )

    return {
        "mode": response.mode,
        "shape_descriptor": shape_descriptor
        if response.mode != "color"
        else None,
        "score_description": SCORE_DESCRIPTIONS[response.mode],
        "query_label": response.query_label,
        "top_k": len(results),
        "execution_seconds": round(response.execution_seconds, 4),
        "compared_references": response.compared_references,
        "skipped_count": len(response.skipped_references),
        "skipped_references": response.skipped_references[:SKIPPED_PREVIEW_LIMIT],
        "query_filename": filename,
        "query_explanation": _explain(
            preprocess_image(pixels, max_dimension=MAX_DIMENSION)
        ),
        "results": results,
    }


@app.post("/api/search")
async def search(
    image: UploadFile = File(...),
    mode: str = Form("color"),
    top_k: int = Form(5),
    shape_descriptor: str = Form("fourier"),
):
    if mode not in RETRIEVAL_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown mode. Accepted modes: {', '.join(RETRIEVAL_MODES)}.",
        )
    if mode in EXTENSION_MODES and not extensions_enabled():
        raise HTTPException(
            status_code=400,
            detail="This mode is an extension outside the project scope, "
            "disabled by default.",
        )
    if shape_descriptor not in SHAPE_DESCRIPTORS:
        raise HTTPException(status_code=400, detail="Unknown shape descriptor.")
    if top_k < 1:
        raise HTTPException(status_code=400, detail="K must be positive.")

    content = await image.read()
    return await run_in_threadpool(
        _run_search,
        content,
        image.filename or "query.png",
        mode,
        top_k,
        shape_descriptor,
    )


@app.get("/api/images/{relative_path:path}")
def image(relative_path: str):
    return FileResponse(_file_inside(REFERENCE_ROOT, relative_path))


@app.get("/api/queries/{relative_path:path}")
def query_image(relative_path: str):
    return FileResponse(_file_inside(QUERY_ROOT, relative_path))


if WEB_BUILD.is_dir():
    app.mount("/", StaticFiles(directory=WEB_BUILD, html=True), name="web")
