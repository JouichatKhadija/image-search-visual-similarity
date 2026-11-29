# Image Search by Visual Similarity

An academic Computer Vision project to develop and evaluate a local content-based
image retrieval (CBIR) application. The intended system searches a reference
collection by visual descriptors, rather than filenames or text labels.

> **Project status:** This repository currently contains the initial project
> scaffold and documentation only. Retrieval algorithms, the Streamlit
> application, evaluation workflows, and automated tests have not yet been
> implemented. The commands below document the planned workflow; the application
> run command will work after its entry point is implemented.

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

These are planned capabilities, not implemented behavior. No dataset or
experimental parameter values are included in this scaffold.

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
├── docs/
│   └── Image_Search_by_Visual_Similarity.pdf
├── src/
│   └── image_search/
│       ├── __init__.py
│       ├── app.py                 # Planned Streamlit interface
│       ├── color_features.py      # Planned HSV histogram extraction
│       ├── color_similarity.py    # Planned color descriptor comparison
│       ├── data.py                # Planned query/reference loading
│       ├── evaluation.py          # Planned retrieval evaluation support
│       ├── feature_cache.py       # Planned reference descriptor cache
│       ├── preprocessing.py       # Planned shared image preparation
│       ├── ranking.py             # Planned sorting and Top-K selection
│       ├── shape_features.py      # Planned contour and Hu descriptor
│       ├── shape_similarity.py    # Planned shape descriptor comparison
│       └── validation.py          # Planned input validation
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

Place the team-approved local reference collection under `data/reference/` and,
when preparing a repeatable evaluation query set, place those images under
`data/queries/`. The directories are present but intentionally contain no
dataset. Supported image formats and unreadable-file handling will be enforced
by the loader when implemented. Local dataset files are excluded from Git.

The team must select and document the dataset and agree on the retrieval
parameters before experiments; this scaffold does not prescribe either.

## Running the application

The planned Streamlit command is:

```powershell
uv run streamlit run src/image_search/app.py
```

The entry point is currently a placeholder, so the application is **not yet
runnable as a retrieval system**. This command is provided for use after the
Streamlit interface and retrieval workflow have been implemented.

## Running automated tests

After tests are implemented, run them from the repository root with:

```powershell
uv run pytest
```

The test files in the initial scaffold are placeholders; there are currently no
automated test cases to execute.

## Contributors

- Nisrine Amroug
- Khadija Jouichat
- Lina Moussaoui
