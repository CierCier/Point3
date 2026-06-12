# Narva P3 Process Documentation

This directory documents the actual implemented process in `narva_p3`.

The project is an offline, file-based planetary terrain pipeline that turns HiRISE imagery and metadata into:

- indexed datasets,
- processed manifests,
- prepared train/val/test image exports,
- stereo pair candidate lists,
- disparity maps,
- relative depth and terrain-cost products,
- A* path plans,
- interactive terrain visualizations.

The implementation is centered on a CLI entrypoint in `src/narva_p3/cli.py`. Every major stage is invoked as a subcommand, writes artifacts to disk, and passes control to the next stage through files rather than in-memory orchestration.

## What this documentation covers

- the architectural principles of the repository,
- the end-to-end pipeline and all major branches,
- the behavior of every core module,
- the file contracts between stages,
- algorithm choices and their current limitations,
- command-line and script workflows,
- testing and CI behavior,
- extension points and known gaps.

## Documentation map

- `docs/ARCHITECTURE.md`: system structure, control flow, principles, package responsibilities.
- `docs/DATA_WORKFLOW.md`: manifest handling, ingestion, preprocessing, dataset preparation, stereo metadata acquisition.
- `docs/STEREO_TERRAIN_PIPELINE.md`: official-pair preparation, disparity generation, relative depth, slope, cost-map generation.
- `docs/PLANNING_AND_VIEWER.md`: traversability model, A* planner, bridge logic, preview rendering, interactive viewer workflow.
- `docs/OPERATIONS_AND_ARTIFACTS.md`: commands, scripts, notebooks, artifact layout, CI, operational runbooks.

## Core principle

Narva P3 is not currently a monolithic real-time application. It is a staged research pipeline where each stage:

1. validates its inputs,
2. transforms them into a narrower, more useful representation,
3. writes durable artifacts,
4. emits summary metadata for the next stage and for inspection.

That principle shows up everywhere in the codebase:

- CSV manifests are used to move tabular metadata between stages.
- JSON summaries are used to describe outputs and carry absolute paths.
- `.npy` files are used for dense numeric arrays.
- `.png` files are used for human-inspectable previews and masks.

## High-level flows

### Dataset preparation flow

```mermaid
flowchart TD
    A[data/manifest.json] --> B[narva ingest-hirise]
    B --> C[data/interim/hirise_index.csv]
    C --> D[narva preprocess-hirise]
    D --> E[data/processed/hirise_manifest.csv]
    E --> F[narva prepare-hirise]
    F --> G[data/processed/ready/*.csv]
    F --> H[data/processed/ready/images/...]
    E --> I[narva stereo-select-proxy]
    I --> J[data/interim/hirise_stereo_candidates.csv]
```

### Official stereo to planning flow

```mermaid
flowchart TD
    A[data/external/hirise/Stereo_Pair_List.csv] --> B[narva stereo-select-official]
    C[data/raw/hirise-official/*.JP2, *.LBL] --> B
    B --> D[data/interim/hirise_official_stereo_candidates.csv]
    D --> E[narva stereo-prepare-official]
    E --> F[data/interim/hirise_official_prepared/pairs.csv]
    F --> G[narva stereo-baseline]
    G --> H[disparity .npy + preview .png]
    H --> I[narva terrain-lite]
    I --> J[depth, slope, cost, mask, summary]
    J --> K[narva plan-astar]
    K --> L[path artifacts]
    J --> M[narva view-terrain]
    L --> M
```

## Current implementation status

The docs describe what is implemented now, not only what is planned.

Implemented now:

- HiRISE dataset manifest ingestion.
- Processed manifest creation.
- Deterministic class-stratified dataset split/export.
- Proxy stereo candidate generation from augmentation naming.
- Official HiRISE stereo catalog registration and candidate generation.
- Official image overlap extraction and preparation.
- Baseline SGBM disparity estimation.
- Relative depth conversion.
- Terrain-lite slope and cost-map generation.
- A* planning with optional gap bridging.
- Interactive terrain viewer with path selection mode.

Planned or partially stubbed:

- true camera-model-based stereo rectification,
- metric depth reconstruction,
- DEM/mesh/point-cloud outputs,
- additional planners beyond A*,
- nextbot-style agent simulation,
- Moon/LROC ingestion flow.

## Reading order

If you want the whole picture quickly:

1. `docs/ARCHITECTURE.md`
2. `docs/DATA_WORKFLOW.md`
3. `docs/STEREO_TERRAIN_PIPELINE.md`
4. `docs/PLANNING_AND_VIEWER.md`
5. `docs/OPERATIONS_AND_ARTIFACTS.md`
