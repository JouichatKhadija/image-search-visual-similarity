# Image Search by Visual Similarity

An academic Computer Vision project to develop and evaluate a local content-based
image retrieval (CBIR) application. The intended system searches a reference
collection using visual descriptors and a local object-category classifier.

> **Project status:** Shared loading, preprocessing, descriptor caching, color
> and shape retrieval, semantic category filtering, and Top-K selection are
> implemented. The React interface uses a local FastAPI backend.

## Objectives

- Develop explainable, classical color and shape retrieval, separately and
  together.
- Offer local semantic category retrieval for queries such as cups, cats, and
  other ImageNet classes.
- Apply consistent preprocessing to query and reference images.
- Precompute and reuse reference descriptors.
- Rank matches and present Top-K results with filenames and scores.
- Evaluate retrieval relevance and execution time, and document each method's
  strengths and limitations.

## Retrieval modes and features

- **Color search:** convert images to HSV, calculate a normalized 8 x 8 x 8
  histogram, and compare it with Bhattacharyya distance.
- **Shape search:** estimate foreground from border-color contrast in LAB,
  fall back to grayscale Otsu when the mask is unusable, and describe the
  selected contour with a normalized Fourier descriptor. In the interactive
  app, first restrict candidates to the locally recognized category, then rank
  that category by shape distance. Signed log-scaled Hu Moments remain
  implemented as a measured baseline.
- **Combined descriptor evaluation (backend only):** calculate color histograms only over the selected
  foreground contour when available, then rank references independently by
  foreground-color distance and shape distance. Convert both rankings to
  tie-aware percentiles and average them equally. If no usable contour is
  available, use the full-image color histogram. The resulting score is
  between 0 and 1; lower is better.
- **Recherche similaire:** run a local MobileNetV2 ImageNet classifier, identify the
  most likely category, and rank only images from the matching local dataset
  folder. If that category is absent, return no results rather than unrelated
  images. The 14 MB ONNX model and label file are downloaded once into
  `.cache/models/` from the pinned
  [onnx-community model revision](https://huggingface.co/onnx-community/mobilenet_v2_1.0_224/tree/c5903ea5f5bb219f02c85a778af0fedf14f502d8);
  query images are never sent to the model host.
- **Shared workflow:** load and validate images, preprocess consistently, cache
  reference descriptors, compare and rank results, and display a result gallery
  with scores and query runtime.

Color retrieval uses a normalized HSV histogram and Bhattacharyya distance.
Shape retrieval uses border-LAB foreground segmentation with grayscale Otsu
fallback and a normalized contour Fourier descriptor. Results and known
limitations are recorded in
[docs/IMPLEMENTATION_HANDOFF.md](./docs/IMPLEMENTATION_HANDOFF.md).

Color-only search remains available as a full-dataset baseline. Shape search
uses the local classifier to avoid ranking unrelated categories, then compares
Fourier contours inside the selected category. The standalone shape evaluation
script still measures unfiltered contour descriptors across the full dataset.
The combined descriptor mode remains available for backend evaluation but is
no longer offered in the user interface.
Recherche similaire uses a pretrained ImageNet classifier, but can retrieve
only categories represented in the local reference collection. This Caltech-101
split has `cup`, `wild_cat`, `Leopards`, and `strawberry` folders, but no
`apple` or `telescope` folder. Add reference images under a matching category
folder to search those objects.

## Implemented shared pipeline

- `load_reference_images()` recursively indexes JPG, JPEG, and PNG files and
  returns stable relative IDs and optional category labels. It does not keep
  image pixels in memory, so a large reference set can be processed one image
  at a time.
- `load_reference_image()` decodes a reference on demand and logs unreadable
  files before skipping them. `load_query_image()` raises a clear validation
  error for an invalid query. Empty or missing reference directories raise a
  `DatasetError`.
- `preprocess_image()` preserves aspect ratio and downsizes images to a
  maximum dimension of 512 pixels without upscaling. `prepare_color_image()`
  and `prepare_shape_image()` convert the preprocessed BGR image to HSV and
  grayscale respectively. Pass query and reference images through the same
  functions and settings.
- `FeatureCache.get_or_compute()` stores numeric descriptor vectors in
  `.cache/<feature_name>.npz`. It reuses them only when the image IDs, file
  sizes, modification times, feature name, and extraction parameters match.
  Cache writes are atomic; returning `None` from an extractor marks a missing
  descriptor (for example, an image with no usable shape).

## Technologies

- Python 3.13
- OpenCV (`opencv-python`)
- NumPy
- FastAPI and Uvicorn
- React and Vite
- pytest
- uv for Python environment and dependency management
- Matplotlib (optional, for evaluation plots)

## Project architecture

```text
image-search-visual-similarity/
├── data/
│   ├── queries/                   # Local repeatable query images (not included)
│   └── reference/                 # Local reference collection (not included)
├── scripts/
│   ├── evaluate_retrieval.py       # Color, Shape and combined evaluation
│   ├── evaluate_shape_retrieval.py # Reproducible shape comparison
│   └── prepare_caltech101.py       # Reproducible local dataset split
├── docs/
│   ├── DATASET_HANDOFF.md
│   ├── IMPLEMENTATION_HANDOFF.md
│   └── Image_Search_by_Visual_Similarity.pdf
├── src/
│   └── image_search/
│       ├── __init__.py
│       ├── app.py                 # Streamlit and retrieval workflows
│       ├── color_features.py      # Normalized HSV histogram extraction
│       ├── color_similarity.py    # Bhattacharyya color comparison
│       ├── data.py                # Query/reference indexing and loading
│       ├── evaluation.py          # Class-label Top-K and precision metrics
│       ├── feature_cache.py       # Reference descriptor cache
│       ├── preprocessing.py       # Shared image preparation
│       ├── ranking.py             # Stable sorting and Top-K selection
│       ├── score_fusion.py        # Equal-weight combined color/shape ranking
│       ├── shape_features.py      # Foreground, Hu and Fourier descriptors
│       ├── shape_similarity.py    # Reference-standardized shape distance
│       └── validation.py          # Input validation
├── web/                       # React/Vite user interface
├── src/api_server.py          # FastAPI search and image endpoints
├── tests/
│   ├── test_app.py
│   ├── test_color_features.py
│   ├── test_color_similarity.py
│   ├── test_data.py
│   ├── test_evaluate_retrieval.py
│   ├── test_evaluation.py
│   ├── test_feature_cache.py
│   ├── test_prepare_caltech101.py
│   ├── test_preprocessing.py
│   ├── test_ranking.py
│   ├── test_score_fusion.py
│   ├── test_shape_features.py
│   ├── test_shape_similarity.py
│   └── test_validation.py
├── .gitignore
├── demo.mjs
├── pyproject.toml
├── README.md
└── uv.lock
```

`validation.py` and `data.py` separate input checks from dataset/image loading.
`preprocessing.py` provides shared resizing and color-space preparation.
`shape_features.py` estimates foreground by contrasting pixels with the median
border color in LAB, then falls back to grayscale Otsu thresholding when that
mask is unusable. The current shape evaluation uses a normalized contour
Fourier descriptor; Hu moments remain available as a measured baseline.
`shape_similarity.py` compares descriptors. `color_features.py` and
`color_similarity.py` provide normalized HSV histograms and Bhattacharyya
distance. `ranking.py` orders scores and limits results to K.
`score_fusion.py` combines color and shape using equal-weight, tie-aware rank
percentiles so their raw score scales do not affect the balance.
`evaluation.py` provides class-label Top-K and precision metrics, and
`feature_cache.py` supports reusable reference descriptors.

## Prerequisites

- Git
- uv
- A Python 3.13 interpreter (uv can install it if needed)

## Setup

### 1. Clone the GitHub repository

```powershell
git clone https://github.com/JouichatKhadija/image-search-visual-similarity.git
cd image-search-visual-similarity
```

### 2. Install Python 3.13 if needed and create the virtual environment

```powershell
uv python install 3.13
uv venv --python 3.13
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install project dependencies

From the repository root, install the runtime dependencies and development
dependencies (including pytest):

```powershell
uv sync --all-groups
```

To include the optional Matplotlib plotting dependency as well:

```powershell
uv sync --all-groups --extra plots
```

The project is configured as an application scaffold rather than an installable
Python package; run commands from the repository root with `uv run`.

## Local dataset configuration

Caltech-101 is prepared locally as specified in
[docs/DATASET_HANDOFF.md](./docs/DATASET_HANDOFF.md). The reference/query
directories and extracted dataset are excluded from Git. The preparation
script uses a deterministic split; consult the handoff document for exact
counts, command options, and safe rerun instructions. With the archive extracted
to the repository root, run:

```powershell
uv run python scripts/prepare_caltech101.py
```

If the extracted category directory is elsewhere, provide its path with
`--source`. The output directories must be empty except for `.gitkeep`. No
dataset files are included in Git.
The extracted Caltech-101 dataset is kept in `caltech-101/`; its
`101_ObjectCategories/` folder contains 102 image folders (including
`BACKGROUND_Google`) and 9,144 JPGs. The separate `Annotations/` data is kept
with the source and is not loaded as reference imagery.

For teammates or coding agents who need to prepare the local data from the ZIP,
follow the [dataset handoff guide](./docs/DATASET_HANDOFF.md).

From the repository root, prepare the local query/reference split with:

```powershell
uv run python scripts/prepare_caltech101.py
```

By default, the script selects five deterministic query images from every
category folder (seed 42) and puts all remaining images in the reference set.
This yields 510 queries and 8,634 references; every source image is copied to
exactly one set. Category names are discovered from the folders, not
hard-coded. Use `--queries-per-category` or `--seed` to change the split; the
output directories must be empty except for `.gitkeep` files.

The loader recursively scans `data/reference/`, so the extracted images can
also be arranged manually as `data/reference/<category>/<image>`. Category
labels are available for evaluation. Local dataset files are excluded from
Git.

Agree on the dataset and retrieval parameters as a team, then document the
dataset source, split, and settings used for experiments.

## Running the application

### React interface

Start the FastAPI backend:

```powershell
uv run uvicorn api_server:app --app-dir src --host 127.0.0.1 --port 8000
```

Start the React interface in a second terminal:

```powershell
cd web
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

### Previous Streamlit entry point

Run the Streamlit application with:

```powershell
uv run streamlit run src/image_search/app.py
```

Select a query JPG/JPEG/PNG, choose Recherche similaire, Color, or Shape,
set K, and search the configured reference directory. The interface displays
the detected category, filenames, scores, ranked images, and query execution
time.

The React interface defaults to **Recherche similaire**. Its first use downloads the
pretrained model and class labels into `.cache/models/`; subsequent queries run
locally. A result list is restricted to the detected category's reference
folder. If that category is missing, the interface explains that more local
reference images are needed instead of showing unrelated classes.

To reproduce the shape-only descriptor comparison on the prepared local split:

```powershell
uv run python scripts/evaluate_shape_retrieval.py --contour-diagnostics
```

This compares the current border-LAB foreground pipeline using Hu moments
against the normalized Fourier contour descriptor. It requires the local
reference and query split and does not change it.

To compare all supported Color histogram metrics and evaluate both retrieval
modes on the same prepared split:

```powershell
uv run python scripts/evaluate_retrieval.py --output evaluation-report.json
```

The script compares Bhattacharyya, intersection, correlation, and Chi-square,
then evaluates the unfiltered Shape descriptor baseline and combined rank
fusion. It reports Top-K accuracy, Precision@K,
mean/median/p95 query runtime, and missing descriptors. The JSON report is
written only when `--output` is provided.

The completed Caltech-101 run is recorded in
`evaluation-report.json`; the detailed metric table and interpretation are in
[docs/IMPLEMENTATION_HANDOFF.md](./docs/IMPLEMENTATION_HANDOFF.md).

## Running automated tests

Run the automated tests from the repository root with:

```powershell
uv run pytest
```

Tests cover validation, data indexing/loading, preprocessing, feature-cache
reuse and refresh, color extraction/comparison, stable ranking, shape
feature/distance modules, metric experiments, evaluation-report helpers, and
complete color/shape retrieval workflows.

## Contributors

- Khadija Jouichat
- Nisrine Amroug
- Lina Moussaoui
