# Caltech-101 Dataset Handoff

Use this guide when another teammate or coding agent needs to prepare the local
dataset. The image files are intentionally not stored in Git.

## Give the dataset to the agent

Attach the Caltech-101 ZIP to the agent's task, or place it in the repository
root as `caltech-101.zip`. Ask the agent to read this guide before changing
files.

Suggested task prompt:

> I attached the Caltech-101 ZIP. Read `docs/DATASET_HANDOFF.md`, extract the
> archive into the repository as described, run the dataset preparation
> command, and verify the resulting image counts and tests. Do not commit the
> dataset, archive, generated cache, or other local image files.

## Extract and prepare the split

Run these commands from the repository root in PowerShell:

```powershell
Expand-Archive -LiteralPath .\caltech-101.zip -DestinationPath .\caltech-101
Test-Path .\caltech-101\101_ObjectCategories
uv run python scripts\prepare_caltech101.py
```

The `Test-Path` command should return `True`. If the archive extracted the
category folders into a different location, pass the directory that directly
contains those folders:

```powershell
uv run python scripts\prepare_caltech101.py --source .\path\to\101_ObjectCategories
```

The script discovers category folders; it does not have category names
hard-coded. It uses seed 42 to select five query images per category and copies
every other supported image into the reference collection. The current
Caltech-101 archive produces 102 category folders, 510 queries, and 8,634
references. Each image appears in exactly one set. The separate `Annotations`
folder remains with the extracted source and is not copied into either image
set.

The script expects `data\reference` and `data\queries` to be empty except for
`.gitkeep`. Do not rerun it over an existing split; to prepare a fresh split,
use empty output directories.

## Verify and keep data local

Run the test suite:

```powershell
uv run pytest
```

`caltech-101/`, Caltech-101 ZIP files, `data/reference/`, `data/queries/`, and
feature caches are excluded from Git. Keep these local; commit only source,
tests, and documentation. Report any unreadable image or unexpected count
instead of silently changing the split.
