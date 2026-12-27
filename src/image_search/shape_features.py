"""Contour-based Hu-moment and Fourier shape feature extraction."""

from dataclasses import dataclass

import cv2
import numpy as np

BORDER_FRACTION = 0.05
MIN_FOREGROUND_AREA_FRACTION = 0.002
MAX_FOREGROUND_AREA_FRACTION = 0.95
MORPHOLOGY_KERNEL_SIZE = 3
MORPHOLOGY_ITERATIONS = 2
FOURIER_SAMPLE_COUNT = 128
FOURIER_HARMONIC_COUNT = 16
FOURIER_SIMPLIFICATION_FRACTION = 0.005
SHAPE_DESCRIPTORS = ("fourier", "hu")
CONTOUR_STRATEGIES = ("largest", "dual_polarity")
DEFAULT_CONTOUR_STRATEGY = "largest"


@dataclass(frozen=True)
class ShapeContour:
    """The primary contour chosen for one image and how it was obtained."""

    points: np.ndarray
    source: str
    area_fraction: float


def _validate_grayscale_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Image must be a non-empty grayscale array")
    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")


def _validate_bgr_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Image must be a non-empty three-channel BGR array")
    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")


def prepare_shape_mask(grayscale_image: np.ndarray) -> np.ndarray:
    """Threshold a grayscale image with Otsu's method to produce a binary mask."""
    _validate_grayscale_image(grayscale_image)
    _, mask = cv2.threshold(
        grayscale_image,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    return mask


def prepare_shape_mask_from_bgr(color_image: np.ndarray) -> np.ndarray | None:
    """Segment pixels that differ from the median LAB color at the image border.

    Return ``None`` when the border-color estimate or resulting foreground
    contour is unusable, allowing the extractor to fall back to grayscale Otsu.
    """
    _validate_bgr_image(color_image)
    lab_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2LAB)
    height, width = lab_image.shape[:2]
    border_width = max(1, round(min(height, width) * BORDER_FRACTION))
    border_pixels = np.concatenate(
        (
            lab_image[:border_width].reshape(-1, 3),
            lab_image[-border_width:].reshape(-1, 3),
            lab_image[:, :border_width].reshape(-1, 3),
            lab_image[:, -border_width:].reshape(-1, 3),
        ),
        axis=0,
    )
    background_color = np.median(border_pixels, axis=0).astype(np.float32)
    color_distance = np.linalg.norm(
        lab_image.astype(np.float32) - background_color,
        axis=2,
    )
    distance_image = np.clip(np.round(color_distance), 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(
        distance_image,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    if not np.any(mask):
        return None

    kernel_size = (MORPHOLOGY_KERNEL_SIZE, MORPHOLOGY_KERNEL_SIZE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=MORPHOLOGY_ITERATIONS,
    )
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    image_area = height * width
    if (
        area < MIN_FOREGROUND_AREA_FRACTION * image_area
        or area > MAX_FOREGROUND_AREA_FRACTION * image_area
    ):
        return None
    return mask


def _contour_touches_border(contour: np.ndarray, width: int, height: int) -> bool:
    points = contour[:, 0, :]
    return bool(
        np.any(points[:, 0] <= 0)
        or np.any(points[:, 0] >= width - 1)
        or np.any(points[:, 1] <= 0)
        or np.any(points[:, 1] >= height - 1)
    )


def _select_primary_contour(masks: list[np.ndarray]) -> np.ndarray | None:
    if not masks:
        return None

    height, width = masks[0].shape
    image_area = height * width
    internal_contours = []
    border_contours = []
    for mask in masks:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if (
                area < MIN_FOREGROUND_AREA_FRACTION * image_area
                or area > MAX_FOREGROUND_AREA_FRACTION * image_area
            ):
                continue
            target = (
                border_contours
                if _contour_touches_border(contour, width, height)
                else internal_contours
            )
            target.append(contour)

    candidates = internal_contours or border_contours
    if not candidates:
        return None
    return max(candidates, key=cv2.contourArea)


def _hu_descriptor_from_contour(contour: np.ndarray) -> np.ndarray | None:
    if cv2.contourArea(contour) <= 0:
        return None

    moments = cv2.HuMoments(cv2.moments(contour)).reshape(-1)
    if not np.isfinite(moments).all():
        return None

    descriptor = np.zeros(moments.shape, dtype=np.float64)
    nonzero = moments != 0
    descriptor[nonzero] = (
        -np.sign(moments[nonzero]) * np.log10(np.abs(moments[nonzero]))
    )
    return descriptor.astype(np.float32)


def _descriptor_from_masks(masks: list[np.ndarray]) -> np.ndarray | None:
    contour = _select_primary_contour(masks)
    if contour is None:
        return None
    return _hu_descriptor_from_contour(contour)


def _largest_reliable_contour(mask: np.ndarray) -> np.ndarray | None:
    """Return the largest external contour, or None when its area is unreliable."""
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area_fraction = cv2.contourArea(contour) / mask.size
    if not (
        MIN_FOREGROUND_AREA_FRACTION
        <= area_fraction
        <= MAX_FOREGROUND_AREA_FRACTION
    ):
        return None
    return contour


def select_shape_contour_from_bgr(
    color_image: np.ndarray,
    *,
    contour_strategy: str = DEFAULT_CONTOUR_STRATEGY,
) -> ShapeContour | None:
    """Segment the foreground and select its primary contour.

    ``largest`` keeps the largest external contour of the foreground mask.
    ``dual_polarity`` also examines the inverted mask and prefers contours that
    do not touch the image frame. Both strategies return ``None`` when no
    contour covers a plausible share of the image, so an unreliable image is
    flagged instead of receiving a fabricated descriptor.
    """
    _validate_bgr_image(color_image)
    if contour_strategy not in CONTOUR_STRATEGIES:
        supported = ", ".join(CONTOUR_STRATEGIES)
        raise ValueError(f"Unsupported contour strategy; choose one of: {supported}")

    grayscale_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    if int(grayscale_image.min()) == int(grayscale_image.max()):
        return None

    source = "border_lab"
    mask = prepare_shape_mask_from_bgr(color_image)
    if mask is None:
        source = "grayscale_otsu"
        mask = prepare_shape_mask(grayscale_image)

    if contour_strategy == "dual_polarity":
        contour = _select_primary_contour([mask, cv2.bitwise_not(mask)])
    else:
        contour = _largest_reliable_contour(mask)
    if contour is None:
        return None
    return ShapeContour(
        points=contour,
        source=source,
        area_fraction=float(cv2.contourArea(contour) / mask.size),
    )


def extract_shape_foreground_mask_from_bgr(
    color_image: np.ndarray,
    *,
    contour_strategy: str = DEFAULT_CONTOUR_STRATEGY,
) -> np.ndarray | None:
    """Return a filled mask for the selected foreground contour."""
    selected = select_shape_contour_from_bgr(
        color_image,
        contour_strategy=contour_strategy,
    )
    if selected is None:
        return None
    foreground_mask = np.zeros(color_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(foreground_mask, [selected.points], -1, 255, cv2.FILLED)
    return foreground_mask


def extract_shape_features(grayscale_image: np.ndarray) -> np.ndarray | None:
    """Return signed log-scaled Hu moments for the largest external contour.

    The input is the grayscale output of the common preprocessing pipeline.
    Uniform images and images without a non-degenerate contour return ``None``.
    """
    _validate_grayscale_image(grayscale_image)
    if int(grayscale_image.min()) == int(grayscale_image.max()):
        return None

    mask = prepare_shape_mask(grayscale_image)
    return _descriptor_from_masks([mask, cv2.bitwise_not(mask)])


def extract_shape_features_from_bgr(
    color_image: np.ndarray,
    *,
    contour_strategy: str = DEFAULT_CONTOUR_STRATEGY,
) -> np.ndarray | None:
    """Extract Hu features using border-color foreground segmentation.

    If the border-based mask is unusable, grayscale Otsu thresholding is used as
    a fallback. The color image must already use the shared preprocessing.
    """
    selected = select_shape_contour_from_bgr(
        color_image,
        contour_strategy=contour_strategy,
    )
    if selected is None:
        return None
    return _hu_descriptor_from_contour(selected.points)


def extract_shape_fourier_features_from_bgr(
    color_image: np.ndarray,
    *,
    contour_strategy: str = DEFAULT_CONTOUR_STRATEGY,
) -> np.ndarray | None:
    """Return a normalized contour Fourier descriptor from a preprocessed BGR image.

    The descriptor holds the magnitudes of harmonics 1 to 16, then -1 to -16, of
    a uniformly resampled contour. A complex contour has a different coefficient
    for each sign, and with OpenCV's contour orientation the main outline is
    carried by harmonic -1. Magnitudes remove dependence on contour start point
    and rotation; normalization by the non-DC spectrum removes scale.
    """
    selected = select_shape_contour_from_bgr(
        color_image,
        contour_strategy=contour_strategy,
    )
    if selected is None:
        return None
    contour = selected.points

    perimeter = cv2.arcLength(contour, True)
    if cv2.contourArea(contour) <= 0 or perimeter <= 0:
        return None

    simplified = cv2.approxPolyDP(
        contour,
        FOURIER_SIMPLIFICATION_FRACTION * perimeter,
        True,
    )
    points = simplified[:, 0, :].astype(np.float64)
    if len(points) < 3:
        points = contour[:, 0, :].astype(np.float64)
    if len(points) < 3:
        return None

    closed_points = np.concatenate((points, points[:1]), axis=0)
    segment_lengths = np.linalg.norm(np.diff(closed_points, axis=0), axis=1)
    cumulative_lengths = np.concatenate(
        ([0.0], np.cumsum(segment_lengths)),
    )
    total_length = cumulative_lengths[-1]
    if total_length <= 0:
        return None

    sample_positions = (
        np.arange(FOURIER_SAMPLE_COUNT, dtype=np.float64)
        * total_length
        / FOURIER_SAMPLE_COUNT
    )
    sample_x = np.interp(
        sample_positions,
        cumulative_lengths,
        closed_points[:, 0],
    )
    sample_y = np.interp(
        sample_positions,
        cumulative_lengths,
        closed_points[:, 1],
    )
    spectrum = np.fft.fft(sample_x + 1j * sample_y) / FOURIER_SAMPLE_COUNT
    scale = np.linalg.norm(spectrum[1:])
    if not np.isfinite(scale) or scale <= 1e-12:
        return None

    harmonics = np.arange(1, FOURIER_HARMONIC_COUNT + 1)
    descriptor = np.abs(spectrum[np.concatenate((harmonics, -harmonics))]) / scale
    if not np.isfinite(descriptor).all():
        return None
    return descriptor.astype(np.float32)
