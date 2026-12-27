"""Human-readable views of what the color and shape descriptors measure.

These helpers never influence ranking. They expose the same histogram and
contour used by retrieval so an interface can show why images were matched.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from image_search.color_features import (
    HISTOGRAM_BINS,
    HISTOGRAM_RANGES,
    extract_color_features_from_bgr,
)
from image_search.preprocessing import prepare_color_image
from image_search.shape_features import select_shape_contour_from_bgr

CONTOUR_DISPLAY_TOLERANCE_PIXELS = 1.0


@dataclass(frozen=True)
class ColorShare:
    """One occupied HSV histogram bin shown as a displayable color."""

    hex: str
    share: float


@dataclass(frozen=True)
class ContourView:
    """A simplified primary contour in preprocessed-image coordinates."""

    width: int
    height: int
    points: list[tuple[int, int]]
    source: str
    area_fraction: float


def dominant_colors(bgr_image: np.ndarray, *, limit: int = 6) -> list[ColorShare]:
    """Return the fullest bins of the retrieval histogram, largest first.

    Each color is the average of the pixels counted in that bin and each share
    is the bin's exact normalized histogram value.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    histogram = extract_color_features_from_bgr(bgr_image)
    order = np.argsort(-histogram, kind="stable")[:limit]
    order = order[histogram[order] > 0]

    hsv = prepare_color_image(bgr_image).reshape(-1, 3).astype(np.int64)
    pixel_bins = np.zeros(len(hsv), dtype=np.int64)
    for channel, size in enumerate(HISTOGRAM_BINS):
        upper_bound = HISTOGRAM_RANGES[2 * channel + 1]
        pixel_bins = pixel_bins * size + hsv[:, channel] * size // upper_bound

    pixels = bgr_image.reshape(-1, 3)
    colors: list[ColorShare] = []
    for index in order:
        members = pixels[pixel_bins == index]
        if not len(members):
            continue
        blue, green, red = np.round(members.mean(axis=0)).astype(int)
        colors.append(
            ColorShare(
                hex=f"#{red:02x}{green:02x}{blue:02x}",
                share=float(histogram[index]),
            )
        )
    return colors


def contour_view(bgr_image: np.ndarray) -> ContourView | None:
    """Return the contour used for shape retrieval, or None when it is flagged."""
    selected = select_shape_contour_from_bgr(bgr_image)
    if selected is None:
        return None
    simplified = cv2.approxPolyDP(
        selected.points,
        CONTOUR_DISPLAY_TOLERANCE_PIXELS,
        True,
    )
    height, width = bgr_image.shape[:2]
    return ContourView(
        width=width,
        height=height,
        points=[(int(x), int(y)) for x, y in simplified[:, 0, :]],
        source=selected.source,
        area_fraction=selected.area_fraction,
    )


def draw_contour(
    bgr_image: np.ndarray,
    *,
    color: tuple[int, int, int] = (255, 224, 159),
) -> np.ndarray:
    """Return a copy with the retrieval contour traced over a dimmed background."""
    selected = select_shape_contour_from_bgr(bgr_image)
    if selected is None:
        return bgr_image.copy()
    mask = np.zeros(bgr_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [selected.points], -1, 255, cv2.FILLED)
    traced = np.where(mask[:, :, None] > 0, bgr_image, bgr_image // 3)
    thickness = max(2, round(max(bgr_image.shape[:2]) / 120))
    cv2.drawContours(
        traced,
        [selected.points],
        -1,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return traced
