# Image Search by Visual Similarity

An academic Computer Vision project to develop and evaluate a local content-based
image retrieval (CBIR) application. The intended system searches a reference
collection by visual descriptors, rather than filenames or text labels.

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
- **Shape search:** prepare grayscale/foreground information, detect contours,
  and describe a selected contour using Hu Moments. The contour procedure,
  selection rule, and descriptor distance remain to be selected and documented.
- **Shared workflow:** load and validate images, preprocess consistently, cache
  reference descriptors, compare and rank results, and display a result gallery
  with scores and query runtime.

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
│   └── prepare_caltech101.py      # Reproducible local dataset split
├── docs/
│   └── Image_Search_by_Visual_Similarity.pdf
├── src/
│   └── image_search/
│       ├── __init__.py
│       ├── app.py                 # Planned Streamlit interface
│       ├── color_features.py      # Planned HSV histogram extraction
│       ├── color_similarity.py    # Planned color descriptor comparison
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
`preprocessing.py` provides the shared preparation boundary. Color and shape
feature extraction and comparison remain separate, independently testable
branches. `feature_cache.py` handles reuse and refresh of reference descriptors;
`ranking.py` handles score ordering and Top-K selection. `app.py` is the planned
presentation layer, and `evaluation.py` supports the specified evaluation.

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

## Running automated tests

Run the automated tests from the repository root with:

```powershell
uv run pytest
```

The tests cover validation, data indexing and loading, preprocessing, and
feature-cache reuse and refresh. Other retrieval modules will receive tests as
they are implemented.

## Contributors

- Khadija Jouichat
- Nisrine Amroug
- Lina Moussaoui
