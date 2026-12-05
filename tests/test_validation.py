"""Tests for input validation."""

import cv2
import numpy as np
import pytest

from image_search.validation import (
    ImageValidationError,
    read_image,
    validate_image_path,
)


def _write_image(path):
    assert cv2.imwrite(str(path), np.full((8, 10, 3), 127, dtype=np.uint8))
    return path


def test_validate_image_path_accepts_supported_suffixes_case_insensitively(tmp_path):
    image_path = _write_image(tmp_path / "query.JPEG")

    assert validate_image_path(image_path) == image_path


def test_validate_image_path_rejects_unsupported_and_missing_files(tmp_path):
    unsupported_path = tmp_path / "query.gif"
    unsupported_path.write_bytes(b"not an image")
    missing_path = tmp_path / "missing.png"

    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        validate_image_path(unsupported_path)
    with pytest.raises(ImageValidationError, match="does not exist"):
        validate_image_path(missing_path)


def test_read_image_returns_color_array_and_rejects_unreadable_file(tmp_path):
    image_path = _write_image(tmp_path / "valid.png")
    broken_path = tmp_path / "broken.png"
    broken_path.write_bytes(b"not a decodable image")

    image = read_image(image_path)

    assert image.shape == (8, 10, 3)
    assert image.dtype == np.uint8
    with pytest.raises(ImageValidationError, match="unreadable or empty"):
        read_image(broken_path)
