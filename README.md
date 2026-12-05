# Image Search by Visual Similarity

An academic Computer Vision project to develop and evaluate a local content-based
image retrieval (CBIR) application. The intended system searches a reference
collection by visual descriptors, rather than filenames or text labels.

> **Project status:** Shared image loading, validation, preprocessing, descriptor
> caching, and the shape descriptor branch are implemented. Color retrieval,
> ranking, the Streamlit application, and complete relevance evaluation are
> still planned; the application command is not yet runnable as a retrieval
> system.

## Objectives

- Develop two explainable, classical visual retrieval modes.
- Apply consistent preprocessing to query and reference images.
- Precompute and reuse reference descriptors.
- Rank matches and present Top-K results with filenames and scores.
- Evaluate retrieval relevance and execution time, and document each method's
  strengths and limitations.

## Planned retrieval modes and features

- **Color search:** convert images to HSV and compare normalized color
  histograms. Histogram parameters and the primary comparison metric remain to
  be selected and documented by the team.
- **Shape search:** estimate foreground from border-color contrast in LAB,
  fall back to grayscale Otsu when the mask is unusable, and describe the
  selected contour with a normalized Fourier descriptor. Signed log-scaled Hu
  Moments remain implemented as a measured baseline.
- **Shared workflow:** load and validate images, preprocess consistently, cache
  reference descriptors, compare and rank results, and display a result gallery
  with scores and query runtime.

Color retrieval, ranking, and the interface remain planned. Shape retrieval
has an exploratory label-based evaluation; results and known limitations are
recorded in [docs/IMPLEMENTATION_HANDOFF.md](./docs/IMPLEMENTATION_HANDOFF.md).
Color and shape extraction, similarity, ranking, evaluation, and the interface
remain planned work. The shared input, preprocessing, and descriptor-cache
modules are implemented; no dataset or retrieval parameters are bundled.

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
- Streamlit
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
│   ├── evaluate_shape_retrieval.py # Reproducible shape evaluation
│   └── prepare_caltech101.py       # Reproducible local dataset split
│   └── prepare_caltech101.py      # Reproducible local dataset split
├── docs/
│   ├── DATASET_HANDOFF.md
│   ├── IMPLEMENTATION_HANDOFF.md
│   └── Image_Search_by_Visual_Similarity.pdf
├── src/
│   └── image_search/
│       ├── __init__.py
│       ├── app.py                 # Planned Streamlit interface
│       ├── color_features.py      # Planned HSV histogram extraction
│       ├── color_similarity.py    # Planned color descriptor comparison
│       ├── data.py                # Query/reference indexing and loading
│       ├── evaluation.py          # Class-label Top-K and precision metrics
│       ├── feature_cache.py       # Reference descriptor cache
│       ├── preprocessing.py       # Shared image preparation
│       ├── ranking.py             # Planned sorting and Top-K selection
│       ├── shape_features.py      # Foreground, Hu and Fourier descriptors
│       ├── shape_similarity.py    # Reference-standardized shape distance
│       ├── data.py                # Reference indexing and image loading
│       ├── evaluation.py          # Planned retrieval evaluation support
│       ├── feature_cache.py       # Reference descriptor cache
│       ├── preprocessing.py       # Shared image preparation
│       ├── ranking.py             # Planned sorting and Top-K selection
│       ├── shape_features.py      # Planned contour and Hu descriptor
│       ├── shape_similarity.py    # Planned shape descriptor comparison
│       └── validation.py          # Input validation
├── tests/
│   ├── test_color_features.py
│   ├── test_color_similarity.py
│   ├── test_data.py
│   ├── test_evaluation.py
│   ├── test_feature_cache.py
│   ├── test_prepare_caltech101.py
│   ├── test_preprocessing.py
│   ├── test_ranking.py
│   ├── test_shape_features.py
│   ├── test_shape_similarity.py
│   └── test_validation.py
├── .gitignore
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
`shape_similarity.py` compares descriptors. The color
branch, ranking, and interface remain separate future work. `evaluation.py`
provides class-label Top-K and precision metrics, and `feature_cache.py`
supports reusable reference descriptors.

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

The planned Streamlit command is:

```powershell
uv run streamlit run src/image_search/app.py
```

The entry point is currently a placeholder, so the application is **not yet
runnable as a retrieval system**. This command is provided for use after the
Streamlit interface and retrieval workflow have been implemented.

To reproduce the shape-only descriptor comparison on the prepared local split:

```powershell
uv run python scripts/evaluate_shape_retrieval.py --contour-diagnostics
```

This compares the current border-LAB foreground pipeline using Hu moments
against the normalized Fourier contour descriptor. It requires the local
reference and query split and does not change it.

## Running automated tests

Run tests from the repository root with:
Run the automated tests from the repository root with:

```powershell
uv run pytest
```

Tests cover image validation/loading, preprocessing, feature caching, dataset
split preparation, evaluation metrics, and shape feature/distance modules.
Color retrieval, ranking, application integration, and complete end-to-end
workflow tests remain to be implemented.
The tests cover validation, data indexing and loading, preprocessing, and
feature-cache reuse and refresh. Other retrieval modules will receive tests as
they are implemented.

## Contributors

- Khadija Jouichat
- Nisrine Amroug
- Lina Moussaoui
