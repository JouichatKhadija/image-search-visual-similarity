"""FastAPI backend for the React visual-image-search interface."""

import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from image_search.app import retrieve_images  # noqa: E402
from image_search.data import load_reference_images  # noqa: E402


app = FastAPI(title="Image Search by Visual Similarity")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
def status():
    return {"status": "ok"}


@app.post("/api/search")
async def search(
    image: UploadFile = File(...),
    mode: str = Form("semantic"),
    top_k: int = Form(5),
):
    if mode not in {"color", "shape", "combined", "semantic"}:
        raise HTTPException(
            status_code=400,
            detail="Mode must be color, shape, combined, or semantic.",
        )
    if top_k < 1:
        raise HTTPException(status_code=400, detail="K must be positive.")

    suffix = Path(image.filename or "query.png").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(status_code=400, detail="Use JPG, JPEG or PNG.")

    content = await image.read()
    pixels = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise HTTPException(status_code=400, detail="The uploaded image is unreadable.")

    reference_root = PROJECT_ROOT / "data" / "reference"
    try:
        records = load_reference_images(reference_root)
        response = retrieve_images(
            pixels,
            records,
            mode=mode,
            top_k=min(top_k, len(records)),
            cache_dir=PROJECT_ROOT / ".cache",
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results = []
    for rank, result in enumerate(response.results, start=1):
        relative = result.path.resolve().relative_to(reference_root.resolve()).as_posix()
        results.append(
            {
                "rank": rank,
                "image_id": result.image_id,
                "filename": result.filename,
                "score": round(result.score, 6),
                "url": f"/api/images/{relative}",
            }
        )

    return {
        "mode": mode,
        "score_description": (
            "Fusion équilibrée des rangs ; score plus faible = images plus similaires."
            if mode == "combined"
            else (
                "Distance de similarité sémantique ; score plus faible = image plus similaire."
                if mode == "semantic"
                else "Distance du descripteur ; score plus faible = image plus similaire."
            )
        ),
        "query_label": response.query_label,
        "top_k": len(results),
        "execution_seconds": round(response.execution_seconds, 4),
        "query_filename": image.filename,
        "results": results,
    }


@app.get("/api/images/{relative_path:path}")
def image(relative_path: str):
    reference_root = (PROJECT_ROOT / "data" / "reference").resolve()
    path = (reference_root / relative_path).resolve()
    if path.parent != reference_root and reference_root not in path.parents:
        raise HTTPException(status_code=404, detail="Image not found.")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path)
