"""Tests for reproducible Caltech-101 query/reference preparation."""

from pathlib import Path

import pytest

from scripts.prepare_caltech101 import prepare_caltech101_split


def _create_category(root: Path, category: str, count: int) -> list[Path]:
    directory = root / category
    directory.mkdir(parents=True)
    paths = []
    for index in range(count):
        path = directory / f"image-{index}.jpg"
        path.write_bytes(f"{category}-{index}".encode("utf-8"))
        paths.append(path)
    return paths


def test_prepare_split_uses_all_categories_and_keeps_queries_disjoint(tmp_path):
    source = tmp_path / "source"
    _create_category(source, "planes", 5)
    _create_category(source, "cars", 4)
    (source / "cars" / "notes.txt").write_text("skip", encoding="utf-8")

    reference_root = tmp_path / "references"
    query_root = tmp_path / "queries"
    result = prepare_caltech101_split(
        source,
        reference_root,
        query_root,
        queries_per_category=1,
        seed=7,
    )

    reference_ids = {
        path.relative_to(reference_root).as_posix()
        for path in reference_root.rglob("*.jpg")
    }
    query_ids = {
        path.relative_to(query_root).as_posix()
        for path in query_root.rglob("*.jpg")
    }

    assert result == (2, 7, 2)
    assert len(reference_ids) == 7
    assert len(query_ids) == 2
    assert reference_ids.isdisjoint(query_ids)
    assert {path.parent.name for path in query_root.rglob("*.jpg")} == {"planes", "cars"}


def test_prepare_split_is_reproducible_for_a_fixed_seed(tmp_path):
    source = tmp_path / "source"
    _create_category(source, "objects", 8)

    first_queries = tmp_path / "first-queries"
    second_queries = tmp_path / "second-queries"
    prepare_caltech101_split(
        source,
        tmp_path / "first-references",
        first_queries,
        queries_per_category=3,
        seed=11,
    )
    prepare_caltech101_split(
        source,
        tmp_path / "second-references",
        second_queries,
        queries_per_category=3,
        seed=11,
    )

    assert sorted(path.name for path in first_queries.rglob("*.jpg")) == sorted(
        path.name for path in second_queries.rglob("*.jpg")
    )


def test_prepare_split_rejects_nonempty_output_and_small_categories(tmp_path):
    source = tmp_path / "source"
    _create_category(source, "objects", 3)
    references = tmp_path / "references"
    references.mkdir()
    (references / "keep.txt").write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="must be empty"):
        prepare_caltech101_split(
            source,
            references,
            tmp_path / "queries",
            queries_per_category=1,
        )

    with pytest.raises(ValueError, match="needs more than"):
        prepare_caltech101_split(
            source,
            tmp_path / "fresh-references",
            tmp_path / "fresh-queries",
            queries_per_category=3,
        )
