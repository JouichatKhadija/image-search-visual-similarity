"""Loading and metadata management for query and reference images."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from image_search.validation import (
    SUPPORTED_IMAGE_SUFFIXES,
    ImageValidationError,
    read_image,
)

LOGGER = logging.getLogger(__name__)


class DatasetError(ValueError):
    """Raised when a reference dataset cannot be used."""


class EmptyDatasetError(DatasetError):
    """Raised when a reference directory contains no supported images."""


@dataclass(frozen=True)
class ImageRecord:
    """Filesystem metadata for an image; image pixels are loaded on demand."""

    image_id: str
    path: Path
    label: str | None


@dataclass(frozen=True)
class DatasetScan:
    """Indexed reference images plus the files that were safely skipped."""

    records: list[ImageRecord]
    skipped_files: list[str]


def scan_reference_images(root: str | Path) -> DatasetScan:
    """Index supported images recursively and report unsupported files.

    Pixels are not retained in memory. Unreadable images are detected when they
    are decoded for descriptor extraction and are reported by the retrieval
    response.
    """
    dataset_root = Path(root)
    if not dataset_root.exists():
        raise DatasetError(f"Reference dataset directory does not exist: {dataset_root}")
    if not dataset_root.is_dir():
        raise DatasetError(f"Reference dataset path is not a directory: {dataset_root}")

    records: list[ImageRecord] = []
    skipped_files: list[str] = []
    paths = sorted(
        (path for path in dataset_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(dataset_root).as_posix().casefold(),
    )
    for path in paths:
        if path.name == ".gitkeep":
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            LOGGER.warning("Skipping unsupported reference file: %s", path)
            skipped_files.append(path.relative_to(dataset_root).as_posix())
            continue

        relative_path = path.relative_to(dataset_root)
        label = relative_path.parent.name if relative_path.parent != Path(".") else None
        records.append(
            ImageRecord(
                image_id=relative_path.as_posix(),
                path=path,
                label=label,
            )
        )

    if not records:
        raise EmptyDatasetError(
            f"No supported reference images found in {dataset_root}"
        )
    return DatasetScan(records=records, skipped_files=skipped_files)


def load_reference_images(root: str | Path) -> list[ImageRecord]:
    """Index supported images recursively without retaining their pixels in memory."""
    return scan_reference_images(root).records


def load_query_image(path: str | Path) -> np.ndarray:
    """Load one query image, raising ImageValidationError for invalid inputs."""
    return read_image(path)


def load_reference_image(record: ImageRecord) -> np.ndarray | None:
    """Load one indexed reference image, logging and skipping unreadable files."""
    try:
        return read_image(record.path)
    except ImageValidationError as exc:
        LOGGER.warning("Skipping unreadable reference image %s: %s", record.image_id, exc)
        return None
