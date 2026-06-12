# Narva P3

**Stereo Image Maps → 3D Terrain Maps → Pathfinding**

A modular offline pipeline for planetary terrain analysis and path planning from stereo satellite imagery. Targets Mars (HiRISE) and Moon (LROC) datasets.

## Pipeline Overview

```
Raw HiRISE JP2/LBL → Ingestion → Preprocessing → Stereo Disparity (SGBM)
  → Relative Depth & Slope → Cost Map → A* Pathfinding → 3D Visualization
```

The system uses an **artifact-centric** architecture where stages are loosely coupled by durable files on disk (CSV, JSON, `.npy`, PNG). Each phase is independently testable and inspectable.

## Features

- **Dataset Curation** — Ingest, preprocess, and split HiRISE products into train/val/test manifests
- **Stereo Reconstruction** — SGBM disparity estimation on proxy and official HiRISE stereo pairs
- **Terrain Analysis** — Relative depth, slope, traversability cost maps
- **Path Planning** — A* grid search with bridge-aware gap traversal and cost penalties
- **3D Viewer** — Interactive Pygame-based terrain visualization with path overlay
- **CLI** — All stages accessible via `narva <command>` commands

## Quick Start

```bash
uv sync
narva status
pytest
```

## Commands

| Command | Description |
|---------|-------------|
| `narva status` | Show project status |
| `narva ingest-hirise --dataset <id>` | Build CSV index from HiRISE labels |
| `narva preprocess-hirise` | Clean manifest + summary stats |
| `narva prepare-hirise` | Train/val/test splits + export |
| `narva stereo-select-proxy` | Build proxy pair candidates |
| `narva stereo-select-official` | HiRISE official stereo candidates |
| `narva stereo-prepare-official` | Crop shared overlap for official pairs |
| `narva stereo-baseline` | Run SGBM disparity |
| `narva stereo-depth-preview` | Convert disparity to relative depth |
| `narva terrain-lite` | Depth, slope, mask, cost map |
| `narva plan-astar` | A* path over terrain cost map |
| `narva view-terrain` | 3D terrain viewer |

## Project Layout

```
src/narva_p3/
  data/       — Ingestion, preprocessing, dataset splitting
  stereo/     — Disparity, depth, rectification, pair selection
  terrain/    — Slope, cost maps, traversability
  planning/   — A* pathfinding
  agents/     — Agent simulation (nextbot-style)
  viz/        — 3D terrain viewer
notebooks/    — Jupyter exploration notebooks
scripts/      — Utility scripts (fetching, orchestration)
tests/        — pytest suite
```

## Dataset Requirements

- Place raw HiRISE products under `data/raw/` (gitignored)
- Register datasets in `data/manifest.json`
- See [NASA HiRISE Dataset](https://doi.org/10.5281/zenodo.2538136)

## License

MIT
