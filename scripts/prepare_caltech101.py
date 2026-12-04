"""Create a reproducible query/reference split from Caltech-101 categories."""

import argparse
import hashlib
import logging
import shutil
from pathlib import Path

SUPPORTED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
LOGGER = logging.getLogger(__name__)


def prepare_caltech101_split(
    source_root: str | Path,
    reference_root: str | Path,
    query_root: str | Path,
    *,
    queries_per_category: int = 5,
    seed: int = 42,
) -> tuple[int, int, int]:
    """Copy all supported category images into disjoint reference/query sets."""
    source = Path(source_root).resolve()
    references = Path(reference_root).resolve()
    queries = Path(query_root).resolve()

    if queries_per_category < 1:
        raise ValueError("queries_per_category must be positive")
    if not source.is_dir():
        raise FileNotFoundError(f"Caltech-101 category directory not found: {source}")
    if _paths_overlap(source, references) or _paths_overlap(source, queries):
        raise ValueError("Source and output directories must not overlap")
    if _paths_overlap(references, queries):
        raise ValueError("Reference and query output directories must not overlap")

    categories = sorted(
        (path for path in source.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    if not categories:
        raise ValueError(f"No category directories found in {source}")

    category_files: dict[str, list[Path]] = {}
    query_files: dict[str, set[Path]] = {}
    total_images = 0
    for category in categories:
        supported: list[Path] = []
        for path in category.iterdir():
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                LOGGER.warning("Skipping unsupported dataset file: %s", path)
                continue
            supported.append(path)
        supported.sort(key=lambda path: path.name.casefold())
        if len(supported) <= queries_per_category:
            raise ValueError(
                f"Category {category.name} needs more than "
                f"{queries_per_category} supported images"
            )

        chosen = sorted(
            supported,
            key=lambda path: _selection_key(path, category.name, seed),
        )[:queries_per_category]
        category_files[category.name] = supported
        query_files[category.name] = set(chosen)
        total_images += len(supported)

    _ensure_empty_output(references)
    _ensure_empty_output(queries)

    for category in categories:
        reference_category = references / category.name
        query_category = queries / category.name
        reference_category.mkdir(parents=True, exist_ok=True)
        query_category.mkdir(parents=True, exist_ok=True)
        for source_image in category_files[category.name]:
            destination = (
                query_category
                if source_image in query_files[category.name]
                else reference_category
            ) / source_image.name
            shutil.copy2(source_image, destination)

    query_count = queries_per_category * len(categories)
    return len(categories), total_images - query_count, query_count


def _selection_key(path: Path, category: str, seed: int) -> bytes:
    value = f"{seed}\0{category}\0{path.name}".encode("utf-8")
    return hashlib.sha256(value).digest()


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _ensure_empty_output(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"Dataset output path is not a directory: {path}")
    existing = [child for child in path.iterdir() if child.name != ".gitkeep"] if path.exists() else []
    if existing:
        raise FileExistsError(f"Dataset output directory must be empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=repository_root / "caltech-101" / "101_ObjectCategories",
        help="Path to the extracted 101_ObjectCategories directory",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=repository_root / "data" / "reference",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=repository_root / "data" / "queries",
    )
    parser.add_argument("--queries-per-category", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    categories, reference_count, query_count = prepare_caltech101_split(
        args.source,
        args.references,
        args.queries,
        queries_per_category=args.queries_per_category,
        seed=args.seed,
    )
    print(
        f"Prepared {categories} categories: "
        f"{reference_count} references, {query_count} queries."
    )


if __name__ == "__main__":
    main()
