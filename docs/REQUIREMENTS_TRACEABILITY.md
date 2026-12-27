# Requirements Traceability

Each requirement of
[Image_Search_by_Visual_Similarity.pdf](./Image_Search_by_Visual_Similarity.pdf)
is linked to the code that implements it and to its automated check.

## Functional requirements

| ID | Implementation | Verification |
|---|---|---|
| FR-01 Load a query image | `validation.py`: `read_image`, `decode_image_bytes`. The interfaces preview the image and display a clear error otherwise. | `test_validation.py`, `test_api_server.py`, `test_streamlit_interface.py` |
| FR-02 Load reference images | `data.py`: `scan_reference_images`. Unsupported files, and references without a descriptor, are skipped and listed in the interfaces. | `test_data.py`, `test_app.py`, `test_api_server.py` |
| FR-03 Consistent preprocessing | `preprocessing.py`, called with the same settings for queries and references in `retrieval.py`. | `test_preprocessing.py`, `test_feature_cache.py` |
| FR-04 Color features | `color_features.py`: HSV, 8 x 8 x 8 bins, L1 normalization. | `test_color_features.py` |
| FR-05 Shape features | `shape_features.py`: primary contour, Hu moments and Fourier descriptor. Unreliable contours return no descriptor. | `test_shape_features.py` |
| FR-06 Descriptor similarity | `color_similarity.py`: Bhattacharyya. `shape_similarity.py`: standardized Euclidean distance. | `test_color_similarity.py`, `test_shape_similarity.py` |
| FR-07 Ranking | `ranking.py`: stable sort, explicit score direction, Top-K. | `test_ranking.py`, `test_app.py` |
| FR-08 Display and compare | `app.py` and `web/`: images, filenames, scores, active mode, side-by-side comparison. | `test_streamlit_interface.py`, `test_api_server.py` |
| FR-09 Exceptional cases | Empty dataset, invalid input, missing contour, and corrupt cache are handled with a message. | `test_api_server.py`, `test_streamlit_interface.py`, `test_feature_cache.py` |

## Non-functional requirements

| Category | Implementation |
|---|---|
| Usability | One screen: choose an image, a mode, and K, then read the ranked gallery. |
| Performance | `feature_cache.py` precomputes and reuses descriptors. Every response includes its execution time. |
| Reliability | Inputs are validated, unreadable references are skipped, and missing contours are flagged. |
| Reproducibility | `README.md`, `DATASET_HANDOFF.md`, `uv.lock`, a fixed split seed, and the recorded parameters. |
| Maintainability | Loading, preprocessing, extraction, similarity, ranking, workflow, and presentation are separate modules. |
| Explainability | Classical descriptors only. The interfaces show the measured colors and contour and explain each score. |

## Scope and architecture

| Specification | Implementation |
|---|---|
| 1.4 No deep learning or object recognition | Color and Shape never call a neural network; a test enforces this for Shape. The optional classifier extension is disabled by default. |
| 1.4 Exhaustive comparison | Both modes compare the query with every usable reference. |
| 3.1 Feature cache | Reused until image files or parameters change. |
| 3.4 Separate modes | Color and Shape scores are never mixed in the interfaces. |
| 4 Technologies | Python, OpenCV, NumPy, Streamlit, Matplotlib (figures), and pytest. React and FastAPI provide an additional interface. |
| 4.1 Metric selected after an experiment | Four histogram metrics compared; Bhattacharyya selected. |
| 4.2 Hu moments, flagged contours | Hu moments are selectable and evaluated. Images without a reliable contour are flagged. |

## Success criteria (2.5)

| Criterion | Evidence |
|---|---|
| Both modes work end to end on the agreed dataset | 8,634 Caltech-101 references searched from both interfaces |
| Correctly ranked Top-K results | `test_ranking.py`, `test_app.py`, `test_api_server.py` |
| Invalid inputs handled | FR-01 and FR-09 above |
| Same query set and documented protocol | 510 queries, `evaluation-report.json`, [IMPLEMENTATION_HANDOFF.md](./IMPLEMENTATION_HANDOFF.md) |
