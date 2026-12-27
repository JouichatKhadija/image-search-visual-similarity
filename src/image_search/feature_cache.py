"""Caching and refresh of precomputed reference descriptors."""

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from image_search.data import ImageRecord

LOGGER = logging.getLogger(__name__)
CACHE_SCHEMA_VERSION = 1
_FEATURE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DescriptorExtractor = Callable[[ImageRecord], np.ndarray | None]


class FeatureCache:
    """Persist numeric reference descriptors and reuse them when inputs are unchanged."""

    def __init__(
        self,
        cache_dir: str | Path = ".cache",
        *,
        max_workers: int = 1,
    ) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int):
            raise TypeError("max_workers must be an integer")
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.cache_dir = Path(cache_dir)
        self.max_workers = max_workers
        self._lock = threading.RLock()
        self._memory_cache: dict[
            Path,
            tuple[dict[str, Any], dict[str, np.ndarray]],
        ] = {}

    def get_or_compute(
        self,
        records: Sequence[ImageRecord],
        *,
        feature_name: str,
        parameters: Mapping[str, Any],
        extractor: DescriptorExtractor,
    ) -> dict[str, np.ndarray]:
        """Return descriptors keyed by image ID, computing and caching on a miss.

        Concurrent callers wait for one computation instead of repeating it.
        """
        with self._lock:
            return self._get_or_compute(
                records,
                feature_name=feature_name,
                parameters=parameters,
                extractor=extractor,
            )

    def _extract_all(
        self,
        records: Sequence[ImageRecord],
        extractor: DescriptorExtractor,
    ) -> list[np.ndarray | None]:
        """Extract descriptors in record order, optionally with several threads."""
        if self.max_workers == 1 or len(records) < 2:
            return [extractor(record) for record in records]
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return list(executor.map(extractor, records))

    def _get_or_compute(
        self,
        records: Sequence[ImageRecord],
        *,
        feature_name: str,
        parameters: Mapping[str, Any],
        extractor: DescriptorExtractor,
    ) -> dict[str, np.ndarray]:
        if not _FEATURE_NAME_PATTERN.fullmatch(feature_name):
            raise ValueError(
                "feature_name must contain only letters, numbers, dots, underscores, "
                "or hyphens and start with a letter or number"
            )
        if not records:
            raise ValueError("Cannot build reference descriptors from an empty dataset")

        record_ids = [record.image_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("Reference image IDs must be unique")

        try:
            normalized_parameters = json.loads(
                json.dumps(
                    dict(parameters),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Feature parameters must be finite JSON values") from exc

        expected_metadata = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "feature_name": feature_name,
            "parameters": normalized_parameters,
            "dataset_fingerprint": _dataset_fingerprint(records),
        }
        cache_path = self.cache_dir / f"{feature_name}.npz"
        memory_entry = self._memory_cache.get(cache_path)
        if memory_entry is not None and memory_entry[0] == expected_metadata:
            LOGGER.info("Using in-memory %s reference descriptors", feature_name)
            return {
                image_id: descriptor.copy()
                for image_id, descriptor in memory_entry[1].items()
            }
        cached = self._read(cache_path, expected_metadata, set(record_ids))
        if cached is not None:
            LOGGER.info("Using cached %s reference descriptors", feature_name)
            self._memory_cache[cache_path] = (expected_metadata, cached)
            return cached

        descriptors: dict[str, np.ndarray] = {}
        descriptor_shape: tuple[int, ...] | None = None
        for record, descriptor in zip(
            records,
            self._extract_all(records, extractor),
            strict=True,
        ):
            if descriptor is None:
                LOGGER.warning(
                    "No %s descriptor produced for reference image %s",
                    feature_name,
                    record.image_id,
                )
                continue

            array = np.asarray(descriptor)
            if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
                raise ValueError(
                    f"Descriptor for {record.image_id} must contain real numeric values"
                )
            if array.ndim != 1 or array.size == 0:
                raise ValueError(
                    f"Descriptor for {record.image_id} must be a non-empty vector"
                )
            array = np.asarray(array, dtype=np.float32)
            if not np.isfinite(array).all():
                raise ValueError(
                    f"Descriptor for {record.image_id} contains non-finite values"
                )
            if descriptor_shape is None:
                descriptor_shape = array.shape
            elif array.shape != descriptor_shape:
                raise ValueError(
                    f"Descriptor shape mismatch for {record.image_id}: "
                    f"expected {descriptor_shape}, got {array.shape}"
                )
            descriptors[record.image_id] = array

        if _dataset_fingerprint(records) != expected_metadata["dataset_fingerprint"]:
            raise RuntimeError("Reference dataset changed while descriptors were computed")

        self._write(cache_path, expected_metadata, descriptors)
        self._memory_cache[cache_path] = (expected_metadata, descriptors)
        return descriptors

    def _read(
        self,
        cache_path: Path,
        expected_metadata: dict[str, Any],
        known_ids: set[str],
    ) -> dict[str, np.ndarray] | None:
        if not cache_path.is_file():
            return None

        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                image_ids = archive["image_ids"].astype(str)
                descriptor_matrix = archive["descriptors"]

            if metadata != expected_metadata:
                return None
            if descriptor_matrix.ndim != 2 or len(image_ids) != len(descriptor_matrix):
                raise ValueError("Cached descriptor dimensions are inconsistent")
            if len(image_ids) != len(set(image_ids.tolist())):
                raise ValueError("Cached image IDs are not unique")
            if not set(image_ids.tolist()).issubset(known_ids):
                raise ValueError("Cache contains image IDs absent from the dataset")
            if (
                not np.issubdtype(descriptor_matrix.dtype, np.number)
                or np.iscomplexobj(descriptor_matrix)
            ):
                raise ValueError("Cached descriptors are not numeric")
            if len(image_ids) and descriptor_matrix.shape[1] == 0:
                raise ValueError("Cached descriptors cannot be empty")
            if not np.isfinite(descriptor_matrix).all():
                raise ValueError("Cached descriptors contain non-finite values")

            return {
                image_id: np.asarray(descriptor_matrix[index], dtype=np.float32)
                for index, image_id in enumerate(image_ids.tolist())
            }
        except (
            OSError,
            ValueError,
            KeyError,
            EOFError,
            zipfile.BadZipFile,
            json.JSONDecodeError,
        ) as exc:
            LOGGER.warning("Ignoring invalid feature cache %s: %s", cache_path, exc)
            return None

    def _write(
        self,
        cache_path: Path,
        metadata: dict[str, Any],
        descriptors: Mapping[str, np.ndarray],
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        image_ids = list(descriptors)
        if image_ids:
            descriptor_matrix = np.stack([descriptors[image_id] for image_id in image_ids])
        else:
            descriptor_matrix = np.empty((0, 0), dtype=np.float32)

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{cache_path.stem}.",
                suffix=".npz",
                dir=self.cache_dir,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.savez_compressed(
                    temporary_file,
                    metadata=np.asarray(
                        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
                    ),
                    image_ids=np.asarray(image_ids, dtype=np.str_),
                    descriptors=descriptor_matrix,
                )
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _dataset_fingerprint(records: Sequence[ImageRecord]) -> str:
    """Fingerprint image IDs and file metadata for cache invalidation."""
    manifest: list[dict[str, int | str]] = []
    for record in records:
        try:
            stat = record.path.stat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Reference image disappeared: {record.path}"
            ) from exc
        manifest.append(
            {
                "image_id": record.image_id,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    serialized = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
