"""Local ImageNet classification features for semantic image retrieval."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

MODEL_ID = "onnx-community/mobilenet_v2_1.0_224"
MODEL_REVISION = "c5903ea5f5bb219f02c85a778af0fedf14f502d8"
MODEL_SHA256 = "a86af476bbfa58ec86cae5f17d3d17d88c3c2b489e8ae2bd7e02421257f14dc2"
LABELS_SHA256 = "03a616e64c6ddd4c5b83a73eb7b486e5709e5cfedeff49e5acb586c19c527736"
MODEL_FILENAME = "mobilenet-v2-onnx-model.onnx"
LABELS_FILENAME = "mobilenet-v2-config.json"
MODEL_INPUT_SIZE = 224
MODEL_RESIZE_SIZE = 256
MODEL_OUTPUT_SIZE = 1001

_MODEL_URL = (
    f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/onnx/model.onnx"
)
_LABELS_URL = (
    f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/config.json"
)
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[Path, cv2.dnn_Net] = {}
_LABELS_CACHE: dict[Path, dict[int, str]] = {}
_VERIFIED_FILES: set[Path] = set()

_CATEGORY_ALIASES = {
    "apple": ("apple", "granny smith", "golden delicious", "red delicious"),
    "binocular": ("binocular", "field glasses", "opera glasses"),
    "cup": ("cup", "mug", "teacup", "tea cup", "coffee pot", "coffeepot"),
    "Leopards": ("leopard", "cheetah", "jaguar", "snow leopard"),
    "telescope": ("telescope", "radio telescope"),
    "wild_cat": (
        "wild cat",
        "domestic cat",
        "egyptian cat",
        "siamese cat",
        "tabby",
        "catamount",
        "lynx",
    ),
}
_CATEGORY_DISPLAY_NAMES = {
    "apple": "pomme",
    "binocular": "jumelles",
    "cup": "tasse",
    "Leopards": "félin (léopard)",
    "telescope": "télescope",
    "wild_cat": "chat",
}


@dataclass(frozen=True)
class SemanticTarget:
    """The best category prediction and its matching local folder, if present."""

    category: str
    display_name: str
    folder_label: str | None


def _normalize_label(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def _contains_phrase(label: str, phrase: str) -> bool:
    normalized_label = f" {_normalize_label(label)} "
    normalized_phrase = f" {_normalize_label(phrase)} "
    return normalized_phrase in normalized_label


def resolve_semantic_target(
    probabilities: np.ndarray,
    model_labels: dict[int, str],
    available_categories: set[str],
) -> SemanticTarget:
    """Map the classifier's likely ImageNet concepts to a local dataset class."""
    if (
        not isinstance(probabilities, np.ndarray)
        or probabilities.ndim != 1
        or probabilities.size == 0
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
    ):
        raise ValueError("Semantic probabilities must be a finite non-negative vector")
    if not model_labels:
        raise ValueError("The semantic model has no class labels")

    category_scores: dict[str, float] = {}
    labels = sorted(
        model_labels.items(),
        key=lambda item: (
            -float(probabilities[item[0]]) if item[0] < probabilities.size else 0.0
        ),
    )
    for index, label in labels:
        if index >= probabilities.size:
            continue
        normalized_label = _normalize_label(label)
        matched_categories = set()
        for category, aliases in _CATEGORY_ALIASES.items():
            if any(_contains_phrase(normalized_label, alias) for alias in aliases):
                matched_categories.add(category)
        for category in available_categories:
            if _contains_phrase(normalized_label, category.replace("_", " ")):
                matched_categories.add(category)
        for category in matched_categories:
            category_scores[category] = (
                category_scores.get(category, 0.0) + float(probabilities[index])
            )

    if category_scores:
        category = max(
            category_scores,
            key=lambda value: (category_scores[value], value.casefold()),
        )
        display_name = _CATEGORY_DISPLAY_NAMES.get(category, category.replace("_", " "))
    else:
        best_index = int(np.argmax(probabilities))
        category = model_labels.get(best_index, "objet inconnu")
        display_name = category.split(",")[0].strip()

    folder_by_normalized_name = {
        _normalize_label(folder.replace("_", " ")): folder
        for folder in available_categories
    }
    folder_label = folder_by_normalized_name.get(
        _normalize_label(category.replace("_", " "))
    )
    return SemanticTarget(
        category=category,
        display_name=display_name,
        folder_label=folder_label,
    )


def semantic_cosine_distances(
    query_features: np.ndarray,
    reference_features: np.ndarray,
) -> np.ndarray:
    """Compare classifier probability vectors; lower cosine distance is better."""
    if not isinstance(query_features, np.ndarray) or query_features.ndim != 1:
        raise ValueError("Query semantic features must be a one-dimensional array")
    if (
        not isinstance(reference_features, np.ndarray)
        or reference_features.ndim != 2
        or reference_features.shape[1] != query_features.size
        or reference_features.shape[0] == 0
    ):
        raise ValueError("Reference semantic features have incompatible dimensions")
    if (
        not np.isfinite(query_features).all()
        or not np.isfinite(reference_features).all()
    ):
        raise ValueError("Semantic features must contain only finite values")

    query_norm = float(np.linalg.norm(query_features))
    reference_norms = np.linalg.norm(reference_features, axis=1)
    if query_norm == 0 or np.any(reference_norms == 0):
        raise ValueError("Semantic feature vectors must have non-zero length")
    similarities = reference_features @ query_features / (reference_norms * query_norm)
    return np.clip(1.0 - similarities, 0.0, 1.0).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_downloaded_file(
    url: str,
    path: Path,
    expected_sha256: str,
) -> None:
    with _MODEL_LOCK:
        if path in _VERIFIED_FILES:
            return
        if path.is_file() and _sha256(path) == expected_sha256:
            _VERIFIED_FILES.add(path)
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with urlopen(url, timeout=60) as response:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix=f".{path.stem}.",
                    suffix=".download",
                    dir=path.parent,
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    shutil.copyfileobj(response, temporary_file)

            actual_sha256 = _sha256(temporary_path)
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"Downloaded model file failed checksum validation: {path.name}"
                )
            os.replace(temporary_path, path)
            _VERIFIED_FILES.add(path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _model_files(model_cache_dir: str | Path) -> tuple[Path, Path]:
    directory = Path(model_cache_dir)
    model_path = directory / MODEL_FILENAME
    labels_path = directory / LABELS_FILENAME
    _ensure_downloaded_file(_MODEL_URL, model_path, MODEL_SHA256)
    _ensure_downloaded_file(_LABELS_URL, labels_path, LABELS_SHA256)
    return model_path, labels_path


def load_semantic_labels(model_cache_dir: str | Path) -> dict[int, str]:
    """Load verified ImageNet labels, downloading the small config if needed."""
    _, labels_path = _model_files(model_cache_dir)
    with _MODEL_LOCK:
        cached_labels = _LABELS_CACHE.get(labels_path)
        if cached_labels is not None:
            return cached_labels.copy()

        configuration = json.loads(labels_path.read_text(encoding="utf-8"))
        raw_labels = configuration.get("id2label")
        if not isinstance(raw_labels, dict):
            raise ValueError("Semantic model configuration has no id2label mapping")
        labels = {int(index): str(label) for index, label in raw_labels.items()}
        if len(labels) != MODEL_OUTPUT_SIZE:
            raise ValueError("Semantic model class-label count is unexpected")
        _LABELS_CACHE[labels_path] = labels
        return labels.copy()


def _load_model(model_path: Path) -> cv2.dnn_Net:
    with _MODEL_LOCK:
        network = _MODEL_CACHE.get(model_path)
        if network is not None:
            return network
        network = cv2.dnn.readNetFromONNX(str(model_path))
        _MODEL_CACHE[model_path] = network
        return network


def _image_blob(bgr_image: np.ndarray) -> np.ndarray:
    if not isinstance(bgr_image, np.ndarray):
        raise TypeError("Image must be a NumPy array")
    if (
        bgr_image.ndim != 3
        or bgr_image.shape[2] != 3
        or bgr_image.size == 0
    ):
        raise ValueError("Image must be a non-empty three-channel BGR array")
    if bgr_image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")

    height, width = bgr_image.shape[:2]
    scale = MODEL_RESIZE_SIZE / min(height, width)
    resized = cv2.resize(
        bgr_image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_LINEAR,
    )
    resized_height, resized_width = resized.shape[:2]
    left = (resized_width - MODEL_INPUT_SIZE) // 2
    top = (resized_height - MODEL_INPUT_SIZE) // 2
    crop = resized[
        top : top + MODEL_INPUT_SIZE,
        left : left + MODEL_INPUT_SIZE,
    ]
    return cv2.dnn.blobFromImage(
        crop,
        scalefactor=1.0 / 127.5,
        size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        mean=(127.5, 127.5, 127.5),
        swapRB=True,
        crop=False,
    )


def extract_semantic_features_from_bgr(
    bgr_image: np.ndarray,
    *,
    model_cache_dir: str | Path = ".cache/models",
) -> np.ndarray:
    """Return local MobileNetV2 ImageNet class probabilities for an image."""
    model_path, _ = _model_files(model_cache_dir)
    network = _load_model(model_path)
    blob = _image_blob(bgr_image)
    with _MODEL_LOCK:
        network.setInput(blob)
        logits = network.forward().reshape(-1).astype(np.float64)

    if logits.shape != (MODEL_OUTPUT_SIZE,) or not np.isfinite(logits).all():
        raise ValueError("Semantic model returned an invalid classification vector")
    probabilities = np.exp(logits - float(np.max(logits)))
    total = float(probabilities.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Semantic model returned invalid class probabilities")
    return (probabilities / total).astype(np.float32)
