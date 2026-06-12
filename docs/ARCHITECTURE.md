# Architecture

## System model

Narva P3 is an offline, stage-driven research pipeline with a thin CLI control plane.

The central architectural idea is simple:

- `src/narva_p3/cli.py` is the command router.
- package modules perform one transformation each.
- artifacts on disk are the interface between stages.
- tests verify each stage in isolation.

There is no scheduler, daemon, API server, database, or workflow engine in the current implementation.

## Main packages

### `src/narva_p3/data/`

Purpose:

- load and validate dataset manifests,
- build an index from raw HiRISE files,
- normalize rows into a processed manifest,
- split and export model-ready images,
- fetch official HiRISE stereo metadata and observation products.

Key modules:

- `ingest.py`
- `preprocess.py`
- `prepare.py`
- `hirise_stereo.py`
- `hirise_products.py`

### `src/narva_p3/stereo/`

Purpose:

- select stereo pairs,
- prepare official image overlaps,
- run baseline disparity,
- convert disparity to relative depth,
- hold the future rectification seam.

Key modules:

- `select.py`
- `prepare.py`
- `disparity.py`
- `depth.py`
- `rectify.py`

### `src/narva_p3/terrain/`

Purpose:

- derive terrain-friendly products from disparity and metadata.

Key module:

- `lite.py`

### `src/narva_p3/planning/`

Purpose:

- plan grid paths over generated terrain cost maps.

Key module:

- `astar.py`

### `src/narva_p3/viz/`

Purpose:

- build viewer-ready render data,
- render a pseudo-3D terrain scene,
- overlay paths and allow interactive point selection.

Key module:

- `terrain_viewer.py`

### `src/narva_p3/agents/`

Purpose:

- placeholder namespace for future agent simulation work.

Current state:

- no implemented runtime logic yet.

## CLI as control plane

All implemented flows are reached through `narva`, defined in `pyproject.toml`:

```toml
[project.scripts]
narva = "narva_p3.cli:main"
```

The CLI is responsible for:

- parsing arguments,
- choosing default file locations,
- calling the correct function,
- printing a concise run summary,
- returning shell-friendly exit codes.

The CLI is not responsible for:

- deep orchestration across multiple stages,
- dependency scheduling,
- long-lived state management.

That separation is deliberate. It keeps stage logic testable and reusable.

## Control-flow pattern

Most commands follow the same structure:

```python
def cmd_stage(...):
    summary = stage_function(...)
    print("stage complete")
    print(summary_fields)
    return 0
```

And most stage functions follow this pattern:

```python
def stage_function(input_paths..., output_paths..., options...):
    validate_inputs()
    create_output_dirs()
    load_inputs()
    transform_data()
    write_primary_artifacts()
    write_summary_artifacts()
    return summary_dict
```

## Data plane

The project passes information forward using files with stable roles.

### CSV

Used for:

- dataset indices,
- processed manifests,
- split manifests,
- stereo candidate lists,
- stage summaries that are naturally row-oriented.

Why CSV here:

- easy to inspect,
- easy to diff,
- simple to load with `csv.DictReader`,
- adequate for tabular metadata in a research pipeline.

### JSON

Used for:

- stage summaries,
- per-pair preparation metadata,
- path outputs,
- manifest configuration.

Why JSON here:

- nested metadata is common,
- path values and aggregate stats fit naturally,
- easy to consume from notebooks and scripts.

### NumPy `.npy`

Used for dense arrays:

- disparity,
- depth,
- slope,
- cost,
- planned path point arrays.

Why `.npy` here:

- fast write/read,
- no schema friction,
- preserves numeric dtype and shape.

### PNG

Used for:

- prepared grayscale stereo inputs,
- masks,
- human-readable previews of disparity, depth, slope, cost, and path overlays.

## Architectural principles

### 1. Stages are loosely coupled by artifacts

This reduces hidden state and makes notebook inspection straightforward.

### 2. Each stage narrows uncertainty

Examples:

- ingestion turns raw labels into a validated index,
- preprocessing removes or flags missing images,
- preparation turns source images into a normalized split layout,
- stereo preparation reduces raw geospatial products to shared overlap crops,
- terrain-lite reduces disparity into navigation-friendly layers.

### 3. Prefer simple baselines before physically exact models

The code intentionally ships with:

- proxy stereo pair generation,
- pass-through rectification,
- relative depth rather than calibrated metric depth,
- terrain-lite rather than full DEM/mesh reconstruction.

This is a research velocity choice.

### 4. Human inspectability is first-class

Nearly every dense artifact has a preview image or summary JSON.

### 5. Validation is local to each stage

Examples:

- manifest required fields are checked during ingestion,
- required CSV columns are checked during preprocessing,
- source images are checked before export,
- CRS and raster resolution are checked during stereo overlap preparation,
- terrain summary and bounds are checked before planning.

## End-to-end execution graph

```mermaid
flowchart LR
    CLI[CLI entrypoint] --> DATA[data package]
    CLI --> STEREO[stereo package]
    CLI --> TERRAIN[terrain package]
    CLI --> PLAN[planning package]
    CLI --> VIZ[viz package]

    DATA --> CSV1[manifests and indices]
    STEREO --> NPY1[disparity arrays]
    STEREO --> PNG1[prepared stereo PNGs]
    TERRAIN --> NPY2[depth slope cost arrays]
    TERRAIN --> PNG2[mask and previews]
    PLAN --> JSON1[path JSON]
    PLAN --> PNG3[path preview]
    VIZ --> SCREEN[interactive viewer]
```

## Dependency map by concern

### Core Python stdlib

- `argparse`
- `csv`
- `json`
- `heapq`
- `pathlib`
- `random`
- `shutil`
- `subprocess`
- `urllib.request`

### Numeric and image stack

- `numpy`
- `opencv-python`
- `scipy` is declared but not heavily used in current modules

### Geospatial stack

- `rasterio`
- `pyproj` is declared for future geospatial work more than current direct usage

### Viewer/render stack

- `pygame`
- `moderngl`
- `numba`

### Utilities

- `tqdm`

## Runtime branches

There are two practical branches in the current codebase.

### Branch A: dataset curation branch

Goal:

- build a cleaned and split image dataset.

Primary commands:

- `narva ingest-hirise`
- `narva preprocess-hirise`
- `narva prepare-hirise`

### Branch B: stereo to terrain to planning branch

Goal:

- build terrain and route-planning outputs from stereo inputs.

Primary commands:

- `narva stereo-select-proxy` or `narva stereo-select-official`
- `narva stereo-prepare-official`
- `narva stereo-baseline`
- `narva terrain-lite`
- `narva plan-astar`
- `narva view-terrain`

## What the architecture is not yet

The repository plan mentions DEMs, meshes, multiple planners, and nextbot-like agents. Those are roadmap items, not current core runtime behavior.

Important implications:

- `stereo/rectify.py` is a placeholder pass-through.
- `stereo/depth.py` returns relative inverse disparity, not physical depth.
- `terrain/lite.py` produces a simple navigation surface, not a geodetically rigorous terrain model.
- `planning/astar.py` is the only implemented planner.
- `agents/` exists only as a reserved package.

## Practical design summary

The implemented architecture is best described as:

- batch-oriented,
- artifact-centric,
- testable at module boundaries,
- optimized for iteration and inspection,
- intentionally minimal in orchestration complexity.
