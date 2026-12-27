"""Create evaluation figures from the recorded report and the local dataset.

Requires the optional ``plots`` dependencies:

    uv sync --all-groups --extra plots
    uv run python scripts/plot_evaluation.py
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from image_search.data import (  # noqa: E402
    load_query_image,
    load_reference_images,
)
from image_search.feature_cache import FeatureCache  # noqa: E402
from image_search.retrieval import (  # noqa: E402
    default_worker_count,
    retrieve_images,
)

FAMILY_COLORS = {"color": "#8f78d2", "shape": "#7a2b5c"}
FAMILY_NAMES = {"color": "Color", "shape": "Shape"}
METHOD_NAMES = {
    "bhattacharyya": "Bhattacharyya",
    "intersection": "Intersection",
    "correlation": "Correlation",
    "chi_square": "Chi-square",
    "fourier": "Fourier contour",
    "hu": "Hu moments",
}
INK, MUTED, RULE = "#27252e", "#65606f", "#e4dff0"
RELEVANT, IRRELEVANT = "#008a17", "#b3261e"
CATEGORIES_PER_SIDE = 8
EXAMPLE_RESULTS = 5


def _style_axis(axis) -> None:
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.spines["left"].set_color(RULE)
    axis.tick_params(length=0, colors=MUTED)


def _family_legend(figure, marker: str) -> None:
    handles = [
        plt.Line2D([], [], marker=marker, linestyle="", color=color, markersize=8)
        for color in FAMILY_COLORS.values()
    ]
    figure.legend(
        handles,
        FAMILY_NAMES.values(),
        loc="upper right",
        ncols=2,
        frameon=False,
        labelcolor=INK,
    )


def plot_methods(report: dict, output: Path) -> None:
    """Compare the Top-K accuracy of every separate color and shape method."""
    rows = [item for item in report["evaluations"] if item["mode"] in FAMILY_COLORS]
    rows.reverse()
    names = [METHOD_NAMES[row["color_metric"] or row["shape_descriptor"]] for row in rows]
    cutoffs = report["cutoffs"]
    limit = max(
        row["metrics"][f"top_{cutoff}_accuracy"] for row in rows for cutoff in cutoffs
    )
    figure, axes = plt.subplots(1, len(cutoffs), figsize=(11, 3.8), sharey=True)
    for axis, cutoff in zip(axes, cutoffs, strict=True):
        values = [row["metrics"][f"top_{cutoff}_accuracy"] * 100 for row in rows]
        axis.barh(
            names,
            values,
            height=0.55,
            color=[FAMILY_COLORS[row["mode"]] for row in rows],
        )
        for index, value in enumerate(values):
            axis.text(value + 0.8, index, f"{value:.1f}%", va="center", color=INK)
        axis.set_xlim(0, limit * 100 * 1.22)
        axis.set_xticks([])
        axis.set_title(f"Top-{cutoff} accuracy", loc="left", color=INK, fontsize=11)
        _style_axis(axis)
    figure.suptitle(
        f"Retrieval accuracy on {rows[0]['query_count']} queries "
        f"and {rows[0]['reference_count']:,} references",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=13,
    )
    _family_legend(figure, "s")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_categories(report: dict, output: Path) -> None:
    """Show the categories where each descriptor family helps the most."""

    def summary(mode: str, method: str) -> dict[str, float]:
        for item in report["evaluations"]:
            if item["mode"] == mode and method in (
                item["color_metric"],
                item["shape_descriptor"],
            ):
                return item["category_top_10_accuracy"]
        raise ValueError(f"The report has no {mode} evaluation with {method}")

    color, shape = summary("color", "bhattacharyya"), summary("shape", "fourier")
    ordered = sorted(color, key=lambda name: (color[name] - shape[name], name))
    selected = ordered[:CATEGORIES_PER_SIDE] + ordered[-CATEGORIES_PER_SIDE:]

    figure, axis = plt.subplots(figsize=(9, 6.4))
    for index, name in enumerate(selected):
        axis.plot(
            [color[name] * 100, shape[name] * 100],
            [index, index],
            color=RULE,
            linewidth=2,
            zorder=1,
        )
    for family, values in (("color", color), ("shape", shape)):
        axis.scatter(
            [values[name] * 100 for name in selected],
            range(len(selected)),
            s=70,
            color=FAMILY_COLORS[family],
            edgecolor="white",
            linewidth=1.5,
            zorder=2,
        )
    axis.axhline(CATEGORIES_PER_SIDE - 0.5, color=MUTED, linewidth=0.8)
    axis.set_yticks(range(len(selected)), [name.replace("_", " ") for name in selected])
    axis.set_xticks(range(0, 101, 20), [f"{value}%" for value in range(0, 101, 20)])
    axis.set_xlabel("Queries with a relevant result in the Top-10", color=MUTED)
    axis.grid(axis="x", color=RULE, linewidth=0.6)
    axis.set_axisbelow(True)
    _style_axis(axis)
    axis.set_title(
        "Shape helps most in the lower half, color in the upper half\n"
        "(few queries per category: read as examples, not precise rates)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    _family_legend(figure, "o")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_examples(references: Path, queries: Path, cache: Path, output: Path) -> None:
    """Show one success of each mode and one failure of both.

    Queries are visited in a fixed, evenly spread order and the first example of
    each situation is kept, so the figure is reproducible and not hand-picked.
    """
    reference_records = load_reference_images(references)
    query_records = [
        record
        for record in load_reference_images(queries)
        if record.label != "BACKGROUND_Google"
    ]
    labels = {record.image_id: record.label for record in reference_records}
    feature_cache = FeatureCache(cache, max_workers=default_worker_count())
    wanted = {
        (True, False): "Color finds the category, shape does not",
        (False, True): "Shape finds the category, color does not",
        (False, False): "Neither mode finds the category",
    }
    found = {}
    step = 37
    for position in range(len(query_records)):
        record = query_records[position * step % len(query_records)]
        image = load_query_image(record.path)
        try:
            responses = [
                retrieve_images(
                    image,
                    reference_records,
                    mode=mode,
                    top_k=EXAMPLE_RESULTS,
                    cache=feature_cache,
                )
                for mode in FAMILY_COLORS
            ]
        except ValueError:
            continue
        hits = tuple(
            any(labels[item.image_id] == record.label for item in response.results)
            for response in responses
        )
        if hits in wanted and hits not in found:
            found[hits] = (record, image, responses)
        if len(found) == len(wanted):
            break

    cases = [(wanted[key], *found[key]) for key in wanted if key in found]
    figure, axes = plt.subplots(
        2 * len(cases),
        EXAMPLE_RESULTS + 1,
        figsize=(11, 3.7 * len(cases)),
        squeeze=False,
    )
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[:].set_visible(False)
    for case, (title, record, image, responses) in enumerate(cases):
        for offset, response in enumerate(responses):
            row = axes[2 * case + offset]
            if offset == 0:
                row[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                row[0].set_title(
                    f"{title}\nQuery: {record.label.replace('_', ' ')}",
                    loc="left",
                    fontsize=10,
                    color=INK,
                )
            row[1].set_ylabel(FAMILY_NAMES[response.mode], color=INK, fontsize=10)
            for axis, result in zip(row[1:], response.results, strict=False):
                relevant = labels[result.image_id] == record.label
                axis.imshow(
                    cv2.cvtColor(load_query_image(result.path), cv2.COLOR_BGR2RGB)
                )
                axis.set_xlabel(
                    f"{'✓' if relevant else '✗'} "
                    f"{labels[result.image_id].replace('_', ' ')}\n{result.score:.3f}",
                    color=RELEVANT if relevant else IRRELEVANT,
                    fontsize=8,
                )
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=REPOSITORY_ROOT / "evaluation-report.json"
    )
    parser.add_argument(
        "--references", type=Path, default=REPOSITORY_ROOT / "data/reference"
    )
    parser.add_argument("--queries", type=Path, default=REPOSITORY_ROOT / "data/queries")
    parser.add_argument("--cache", type=Path, default=REPOSITORY_ROOT / ".cache")
    parser.add_argument(
        "--output", type=Path, default=REPOSITORY_ROOT / "docs" / "figures"
    )
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plot_methods(report, args.output / "method-comparison.png")
    plot_categories(report, args.output / "category-comparison.png")
    plot_examples(
        args.references,
        args.queries,
        args.cache,
        args.output / "retrieval-examples.png",
    )
    print(f"Figures written to {args.output}")


if __name__ == "__main__":
    main()
