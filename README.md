# Image Search by Visual Similarity

An academic Computer Vision project to develop and evaluate a local content-based
image retrieval (CBIR) application. The system searches a reference collection
using handcrafted color and shape descriptors.

> **Project status:** Both retrieval modes work end to end on Caltech-101, in a
> Streamlit interface and in a React interface backed by a local FastAPI
> server. Each requirement is linked to its code and tests in
> [docs/REQUIREMENTS_TRACEABILITY.md](./docs/REQUIREMENTS_TRACEABILITY.md).

## Objectives

- Develop explainable, classical color and shape retrieval as separate modes.
- Apply consistent preprocessing to query and reference images.
- Precompute and reuse reference descriptors.
- Rank matches and present Top-K results with filenames and scores.
- Evaluate retrieval relevance and execution time, and document each method's
  strengths and limitations.

## Retrieval modes and features

- **Color search:** convert images to HSV, calculate a normalized 8 x 8 x 8
  histogram, and compare it with Bhattacharyya distance.
- **Shape search:** estimate foreground from border-color contrast in LAB,
  fall back to grayscale Otsu when the mask is unusable, and select the largest
  external contour. Describe it with Hu moments or with a normalized Fourier
  descriptor (the default, because it scored higher), then compare descriptors
  with a standardized Euclidean distance. Images without a reliable contour are
  flagged and skipped.
- **Comparison:** run both modes on the same query and show the two rankings
  side by side. Scores of the two modes are never mixed.
- **Visual explanations:** show the dominant histogram colors and trace the
  measured contour on the query and on each result.
- **Combined descriptor evaluation (backend only):** average the tie-aware rank
  percentiles of foreground color and shape. It is an experiment, not a mode of
  the interfaces.
- **Neural extension (disabled by default):** a pretrained MobileNetV2
  classifier can restrict a search to one predicted category. Deep learning and
  object recognition are outside the project scope, so neither Color nor Shape
  uses it. Set `IMAGE_SEARCH_ENABLE_EXTENSIONS=1` before starting an interface
  to display it. Its first use downloads a 14 MB model into `.cache/models/`;
  query images are never sent to the model host.
- **Shared workflow:** load and validate images, preprocess consistently, cache
  reference descriptors, compare and rank results, and display a result gallery
  with scores and query runtime.

Results and known limitations are recorded in
[docs/IMPLEMENTATION_HANDOFF.md](./docs/IMPLEMENTATION_HANDOFF.md).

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
│   ├── plot_evaluation.py          # Evaluation figures
│   ├── evaluate_shape_retrieval.py # Reproducible shape comparison
│   └── prepare_caltech101.py       # Reproducible local dataset split
├── docs/
│   ├── DATASET_HANDOFF.md
│   ├── IMPLEMENTATION_HANDOFF.md
│   ├── REQUIREMENTS_TRACEABILITY.md
│   ├── figures/                   # Generated evaluation figures
│   └── Image_Search_by_Visual_Similarity.pdf
├── src/
│   └── image_search/
│       ├── __init__.py
│       ├── app.py                 # Streamlit interface
│       ├── color_features.py      # Normalized HSV histogram extraction
│       ├── color_similarity.py    # Bhattacharyya color comparison
│       ├── data.py                # Query/reference indexing and loading
│       ├── explanation.py         # Visible colors and contour of an image
│       ├── evaluation.py          # Class-label Top-K and precision metrics
│       ├── feature_cache.py       # Reference descriptor cache
│       ├── preprocessing.py       # Shared image preparation
│       ├── ranking.py             # Stable sorting and Top-K selection
│       ├── retrieval.py           # End-to-end retrieval workflow
│       ├── semantic_features.py   # Optional extension, disabled by default
│       ├── score_fusion.py        # Equal-weight combined color/shape ranking
│       ├── shape_features.py      # Foreground, Hu and Fourier descriptors
│       ├── shape_similarity.py    # Reference-standardized shape distance
│       └── validation.py          # Input validation
├── web/                       # React/Vite user interface
├── src/api_server.py          # FastAPI search and image endpoints
├── tests/
│   ├── browser/               # React and Streamlit tests in a real browser
│   ├── test_api_server.py
│   ├── test_app.py
│   ├── test_color_features.py
│   ├── test_color_similarity.py
│   ├── test_data.py
│   ├── test_evaluate_retrieval.py
│   ├── test_evaluation.py
│   ├── test_explanation.py
│   ├── test_feature_cache.py
│   ├── test_prepare_caltech101.py
│   ├── test_preprocessing.py
│   ├── test_ranking.py
│   ├── test_real_dataset.py
│   ├── test_score_fusion.py
│   ├── test_semantic_features.py
│   ├── test_shape_features.py
│   ├── test_shape_similarity.py
│   ├── test_streamlit_interface.py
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
mask is unusable. Hu moments and the normalized contour Fourier descriptor are
both selectable and both evaluated.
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

Both interfaces offer Color, Shape, and side-by-side comparison, a choice of K,
and a ranked gallery with filenames, scores, and query execution time.

### Streamlit interface

```powershell
uv run streamlit run src/image_search/app.py
```

### React interface

Build the interface once, then start the server:

```powershell
cd web
npm install
npm run build
cd ..
uv run uvicorn api_server:app --app-dir src --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. For interface development, keep the server
running, start `npm run dev` in `web/`, and open `http://127.0.0.1:5173`.

Reference descriptors are computed on the first run and reused from `.cache/`
afterwards. The FastAPI server prepares them at startup. To use another
collection, set `IMAGE_SEARCH_REFERENCE_DIR` before starting the server, or edit
the folder field in Streamlit.

To reproduce the shape-only descriptor comparison on the prepared local split:

```powershell
uv run python scripts/evaluate_shape_retrieval.py --contour-diagnostics
```

This compares Hu moments with the normalized Fourier contour descriptor on the
same foreground contours. It requires the local reference and query split and
does not change it.

To compare all supported Color histogram metrics and evaluate both retrieval
modes on the same prepared split:

```powershell
uv run python scripts/evaluate_retrieval.py --output evaluation-report.json
```

The script compares Bhattacharyya, intersection, correlation, and Chi-square,
then evaluates both Shape descriptors and combined rank fusion. It reports
Top-K accuracy, Precision@K, per-category accuracy, missing descriptors, and
mean/median/p95 query runtime. Relevance uses all queries; runtime is measured
sequentially on 100 evenly spaced queries (`--timing-queries`). The JSON report
is written only when `--output` is provided.

To regenerate the figures in `docs/figures/`:

```powershell
uv sync --all-groups --extra plots
uv run python scripts/plot_evaluation.py
```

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
feature/distance modules, metric experiments, evaluation-report helpers, the
search API, the Streamlit interface, and complete color/shape retrieval
workflows. `tests/test_real_dataset.py` runs on the prepared Caltech-101 split
and is skipped when the dataset is absent.

The browser tests drive React and Streamlit in Microsoft Edge and compare what
is displayed with the API response. They need the prepared dataset and the
built React interface, and start their own servers:

```powershell
npm install
node --test tests/browser/interfaces.test.mjs
```

## Contributors

- Khadija Jouichat
- Nisrine Amroug
- Lina Moussaoui
