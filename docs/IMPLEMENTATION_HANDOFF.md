# Implementation Handoff

## Status

The shared image-input pipeline, local Caltech-101 split preparation, shape
descriptor branch, normalized HSV color retrieval, stable Top-K ranking, and
the React/FastAPI workflow are implemented. Color-only and shape-only searches
remain available, and the optional combined search fuses both descriptor
rankings at equal weight.

## Implemented components

- `src/image_search/validation.py` validates supported image paths and decodes
  query images, reporting invalid or unreadable inputs.
- `src/image_search/data.py` indexes reference images recursively, derives
  stable relative IDs and optional folder labels, and skips unreadable reference
  images with a warning.
- `src/image_search/preprocessing.py` applies shared aspect-preserving resizing
  to a maximum dimension of 512 pixels, then prepares HSV or grayscale
  representations.
- `src/image_search/feature_cache.py` stores numeric descriptors under
  `.cache/`, keyed by feature identity, parameters, and a reference-dataset
  fingerprint. Cache writes are atomic.
- `src/image_search/shape_features.py` estimates background color as the median
  LAB color in 5% image-border strips, thresholds color distance with Otsu,
  closes small gaps, and extracts a normalized contour Fourier descriptor
  from the largest external contour. It also retains signed log-scaled Hu
  Moments as a measured baseline. If the color mask is unusable, extraction
  falls back to grayscale Otsu. Uniform images and degenerate contours produce
  no descriptor (`None`).
- `src/image_search/shape_similarity.py` calculates Euclidean distance between
  compatible finite descriptors after scaling each feature component by its
  standard deviation in the reference descriptors. The scale must be fitted
  from references once and reused for all query comparisons; a smaller distance
  means a closer match.
- `src/image_search/score_fusion.py` converts color and shape distances to
  tie-aware percentile ranks and averages them equally, avoiding direct
  comparisons between raw scores with different scales.
- `src/image_search/evaluation.py` calculates label-based Top-K accuracy and
  micro-averaged Precision@K.
- `scripts/evaluate_shape_retrieval.py` compares the current Hu baseline with
  the Fourier descriptor on the fixed local split and reports contour
  diagnostics.
- `scripts/evaluate_retrieval.py` evaluates all supported Color histogram
  metrics, the Shape mode, and combined rank fusion on the same
  query/reference split, reports relevance and query runtime, and optionally
  writes JSON.
- `scripts/prepare_caltech101.py` creates a deterministic, disjoint
  query/reference split, with five queries per category by default.

Query and reference images for the current shape path use the same sequence:
`preprocess_image()` → `extract_shape_fourier_features_from_bgr()`. The
extractor uses the border-LAB mask when valid and otherwise converts to
grayscale for the Otsu fallback. Reference descriptors are cached with
foreground and Fourier parameters in the cache key; missing shape descriptors
are skipped rather than fabricated.

## Color metric selection

The application uses Bhattacharyya distance as the primary Color metric.
Bhattacharyya is a bounded distance for normalized histograms: zero means
identical distributions and a larger value means a less similar distribution.
The evaluation script compares it with histogram intersection, correlation,
and Chi-square on the same query/reference split. It reports the ranking
metrics and runtime for every candidate, so the primary metric can be
reproduced and reviewed without changing the application.

The current implementation keeps Bhattacharyya as the application default
because it directly measures distance between normalized distributions and
has a clear lower-is-better interpretation. The script's `--color-metrics`
option can restrict the experiment to selected candidates.

## Real-dataset evaluation results

The fixed 510-query / 8,634-reference Caltech-101 split was evaluated with
the generated `evaluation-report.json`. No query or reference descriptors were
missing. Relevance means that query and reference folder labels match.

| Method | Top-1 | Top-5 | Top-10 | Precision@5 | Precision@10 | Mean query time |
|---|---:|---:|---:|---:|---:|---:|
| HSV + Bhattacharyya | 19.61% | 32.75% | 40.98% | 13.69% | 11.41% | 0.087s |
| HSV + intersection | 19.41% | 31.76% | 38.43% | 12.51% | 10.76% | 0.060s |
| HSV + correlation | 17.06% | 27.45% | 31.96% | 10.67% | 8.90% | 0.102s |
| HSV + Chi-square | 11.18% | 20.78% | 26.47% | 7.84% | 6.39% | 0.114s |
| Border-LAB + Fourier shape | 11.96% | 21.76% | 27.45% | 8.59% | 7.20% | 0.058s |
| Equal-weight Color + Shape rank fusion | 17.45% | 29.02% | 35.69% | 12.82% | 10.86% | 0.111s |

Bhattacharyya achieved the best Top-K and Precision@K metrics among the four
tested Color metrics, while intersection was within 0.20 percentage points at
Top-1 and was faster on this run. Bhattacharyya is retained as the application
default because it gave the strongest overall relevance and has a direct,
bounded lower-is-better interpretation. Color retrieval outperformed Shape
and equal-weight combined retrieval on this dataset at every reported cutoff.
Fusion demonstrates how both descriptors can be used in a single search, but
it does not improve the measured category relevance over Color alone on this
split. The combined score is a rank-fusion score between 0 and 1, with lower
values meaning a closer combined rank.

The reported runtime is query-only after reference descriptors were cached and
precomputed. It excludes the initial descriptor-cache build. Shape was fastest
on mean query time; combined search costs slightly more than Color because it
calculates both descriptors. These measurements are reproducible with
`uv run python scripts/evaluate_retrieval.py --output evaluation-report.json`.

The local Caltech-101 split contains a `strawberry` class but no orange-fruit
class. This is a dataset limitation, not a feature of the ranker: a query can
only return images present in the reference collection. Add labeled orange
reference images to `data/reference/orange/` before expecting orange examples
in the results. Even with those examples, handcrafted global color and contour
features compare appearance; they do not recognize object identity or
guarantee that every result depicts the same semantic object.

## Dataset preparation and verification

The expected `caltech-101.zip` was not present in the repository root or the
provided dataset directory. An already-extracted source was available outside
the repository, so the documented `--source` option was used instead of
copying or re-extracting the dataset:

```powershell
uv run python scripts\prepare_caltech101.py --source "<path-to-extracted-data>\101_ObjectCategories"
```

The command prepared 102 categories, 8,634 references, and 510 queries. The
query set has five images per category. Verification found no overlap, no
missing or extra image IDs, and no unreadable generated images. The source
contains one unsupported non-image file,
`BACKGROUND_Google\tmp`; the preparation script reported and skipped it.

For a future local archive, follow [DATASET_HANDOFF.md](./DATASET_HANDOFF.md):
extract `caltech-101.zip` to `caltech-101/` and run the script with its default
source path. If an extracted dataset is elsewhere, pass the path to the
directory that directly contains the category folders. The archive, extracted
source, generated split, and feature cache are excluded from Git.

## Shape retrieval audit and evaluation

The requirements PDF does **not** specify a 95% accuracy target or any other
numeric accuracy threshold. Section 2.5 requires both modes to work end to end,
rank Top-K results correctly, handle invalid inputs, and be evaluated with the
same query set and documented protocol. Section 4.2 explicitly notes that shape
retrieval depends on foreground extraction and contour quality and can be
limited by complex backgrounds and occlusion.

The original grayscale-Otsu/largest-contour pipeline scored 5.88% Top-1 with
raw Euclidean distance and 6.67% with reference-standardized distance on the
unchanged 510-query / 8,634-reference split. Diagnostics supported the
foreground-mismatch hypothesis: across all 9,144 images, 84.9% of selected
contours touched an image border; median area was 48.9% of the image, p90 was
99.2%, and 32.6% covered at least 80% of the image.

There was also a measurable metric issue. In the baseline signed-log Hu
descriptors, component standard deviations ranged from 0.219 for the first
moment to 26.685 for the fifth. Raw Euclidean distance therefore gives
high-variance components much greater influence. Scaling each component by
its standard deviation measured over the reference descriptors improves every
reported metric, although only modestly. The scale is unsupervised, uses
reference descriptors only, and is shared for all queries.

The implemented correction estimates the background as the median LAB color
in 5% border strips, applies Otsu thresholding to each pixel's distance from
that color (LAB Euclidean distance clipped to 8-bit), closes small mask gaps
with a 3x3 elliptical kernel for two iterations, and uses the largest external
contour. Masks with no usable contour or an area outside 0.2%-95% of the image
fall back to the existing grayscale-Otsu extractor. This takes advantage of
color contrast when the background is reasonably consistent, without treating
every border-touching contour as background.

The final focused descriptor experiment resamples the selected contour at 128
equal arc-length positions, simplifies contour noise using 0.5% of its
perimeter, and uses the magnitudes of harmonics 1-16. The non-DC spectrum's
L2 norm normalizes scale; magnitude features are invariant to contour starting
point and in-plane rotation.

| Metric | Otsu Hu, raw | Otsu Hu, standardized | Border-LAB Hu, standardized | Border-LAB Fourier, standardized |
|---|---:|---:|---:|---:|
| Top-1 accuracy | 30/510 (5.88%) | 34/510 (6.67%) | 50/510 (9.80%) | **61/510 (11.96%)** |
| Top-5 accuracy | 73/510 (14.31%) | 84/510 (16.47%) | 99/510 (19.41%) | **111/510 (21.76%)** |
| Precision@5 | 110/2,550 (4.31%) | 125/2,550 (4.90%) | 158/2,550 (6.20%) | **219/2,550 (8.59%)** |
| Top-10 accuracy | 105/510 (20.59%) | 112/510 (21.96%) | 130/510 (25.49%) | **140/510 (27.45%)** |
| Precision@10 | 197/5,100 (3.86%) | 211/5,100 (4.14%) | 261/5,100 (5.12%) | **367/5,100 (7.20%)** |

Across the new masks, 8,915 of 9,144 images used border-LAB segmentation and
229 used grayscale Otsu fallback. The selected contours touched an image
border in 62.9% of images; median area was 35.0%, p90 was 69.6%, and 4.7%
covered at least 80% of the image. Thus the mask is less often image-wide, and
the accuracy metrics improve, but border contact remains common.

Relevance means that query and reference folder labels match. Top-K accuracy is
the fraction of all 510 queries with at least one same-label item among the
first K. Precision@K is the total same-label results in those K positions
divided by `510 * K`; queries with missing descriptors count as having no
relevant results. No query or reference descriptors were missing in this run.
Reference IDs were not included in the query split.

The Fourier descriptor improves every reported metric over the current
border-LAB Hu method on the same split. An equal-block Hu/Fourier distance
fusion was also tried but scored lower than Fourier alone (11.18% Top-1,
20.78% Top-5), so it was not adopted. The foreground remains a classical
color-contrast heuristic, not semantic segmentation: objects that blend into
the border/background, have multiple disconnected parts, or share background
colors may still be segmented incorrectly. Simply rejecting border-touching
contours was previously worse (5.29% Top-1 and 12.16% Top-5); improvement comes
from foreground estimation and a more suitable contour descriptor, not
border filtering.

To reproduce the comparison and diagnostics after preparing the split:

```powershell
uv run python scripts/evaluate_shape_retrieval.py --contour-diagnostics
```

The new method is a measured improvement, not a claim that shape retrieval is
solved. No 95% target is specified by the requirements. Further work should
inspect representative failure cases and evaluate any next classical
segmentation change on the same split, with parameters documented and without
using category labels to extract shapes.

## Files changed or added

- Updated `.gitignore`, `pyproject.toml`, and `README.md` for local dataset
  exclusions, test discovery, current implementation status, and setup.
- Integrated shared validation, data loading, preprocessing, and feature-cache
  modules and their tests.
- Added the dataset preparation script, dataset handoff, and split tests.
- Implemented border-LAB foreground extraction with grayscale Otsu fallback,
  normalized Fourier contour descriptors, reference-standardized distance,
  and focused segmentation, invariance, and cache tests.
- Implemented reusable label-based Top-K evaluation and a shape comparison
  script, including optional foreground-contour diagnostics.
- Added this implementation handoff.
- The project requirements PDF was not changed.

## Environment and test results

Python 3.13, OpenCV, NumPy, and pytest are available in the project environment.
Install dependencies from the repository root with:

```powershell
uv sync --all-groups
```

The full current suite was run with:

```powershell
uv run pytest
```

Result: **82 passed**.

## Local dataset execution

The repository intentionally excludes the Caltech-101 archive, extracted
source, generated query/reference split, and feature cache. The generated
`evaluation-report.json` is included for the completed real-dataset run.
To reproduce it, prepare the local split using `docs/DATASET_HANDOFF.md`, then
run the command above. The final academic report should include representative
failure cases and the known limitations described above.
