# Operations And Artifacts

## 1. Environment and bootstrap

Project metadata is in `pyproject.toml`.

Key points:

- package name: `narva-p3`
- Python: `>=3.11`
- CLI script: `narva`
- test runner: `pytest`
- linter: `ruff`

Bootstrap script:

- `scripts/bootstrap.sh`

It performs:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
narva status
pytest
```

## 2. CLI command catalog

### `narva status`

Purpose:

- print repo root and manifest presence.

### `narva ingest-check`

Purpose:

- verify that `data/manifest.json` exists and is parseable.

### `narva ingest-hirise`

Purpose:

- build raw HiRISE index CSV.

Default output:

- `data/interim/hirise_index.csv`

### `narva preprocess-hirise`

Purpose:

- convert the ingestion index into a normalized processed manifest.

Defaults:

- output manifest: `data/processed/hirise_manifest.csv`
- summary: `data/processed/hirise_manifest_summary.json`

### `narva prepare-hirise`

Purpose:

- split processed samples and export prepared images.

Defaults:

- output root: `data/processed/ready`
- `image_size=227`
- ratios `0.8 / 0.1 / 0.1`
- `seed=42`

### `narva stereo-select-proxy`

Purpose:

- create proxy stereo candidate pairs from sample naming.

Default output:

- `data/interim/hirise_stereo_candidates.csv`

### `narva stereo-select-official`

Purpose:

- create official HiRISE stereo candidate rows from catalog metadata.

Defaults:

- dataset `hirise_map_proj_v3`
- output `data/interim/hirise_official_stereo_candidates.csv`
- observation root `data/raw/hirise-official`
- image suffix `_RED.JP2`
- label suffix `_RED.LBL`

### `narva stereo-prepare-official`

Purpose:

- crop shared overlap and emit prepared PNG stereo inputs.

Defaults:

- input pairs `data/interim/hirise_official_stereo_candidates.csv`
- output root `data/interim/hirise_official_prepared`
- `target_size=2048`

### `narva stereo-baseline`

Purpose:

- run baseline SGBM and write disparity products.

Defaults:

- input pairs `data/interim/hirise_stereo_candidates.csv`
- output root `data/interim/stereo_baseline`

### `narva stereo-depth-preview`

Purpose:

- convert one disparity `.npy` into one relative-depth `.npy`.

### `narva terrain-lite`

Purpose:

- convert disparity into lightweight terrain products.

Required:

- `--disparity-npy`
- `--output-root`

Optional:

- `--pair-metadata-json`
- `--pixel-size-m`
- `--invalid-cost`

### `narva plan-astar`

Purpose:

- compute a path over terrain-lite outputs.

Required:

- `--terrain-summary-json`
- `--output-root`
- start and goal row/col values

Optional:

- `--no-snap-to-valid`

### `narva view-terrain`

Purpose:

- open the interactive viewer.

Inputs:

- terrain summary JSON
- optional path JSON

Options:

- `--width`
- `--height`
- `--sample-step`
- `--height-scale`

## 3. End-to-end runbooks

### A. Dataset preparation runbook

```bash
narva ingest-hirise --dataset hirise_map_proj_v3
narva preprocess-hirise
narva prepare-hirise
```

Expected key outputs:

- `data/interim/hirise_index.csv`
- `data/processed/hirise_manifest.csv`
- `data/processed/ready/train.csv`
- `data/processed/ready/val.csv`
- `data/processed/ready/test.csv`

### B. Proxy stereo smoke-test runbook

```bash
narva stereo-select-proxy
narva stereo-baseline --limit 50 --output-root data/interim/stereo_baseline_smoke
```

### C. Official stereo to terrain runbook

```bash
uv run python scripts/fetch_hirise_stereo_pairs.py
uv run python scripts/update_hirise_manifest.py
uv run narva stereo-select-official
uv run python scripts/fetch_hirise_observations.py --limit-pairs 1 --product-suffix _RED.JP2 --product-suffix _RED.LBL
uv run narva stereo-prepare-official --limit 1 --target-size 2048
uv run narva stereo-baseline --pairs data/interim/hirise_official_prepared/pairs.csv --output-root data/interim/stereo_official_baseline_v1
```

### D. Terrain to planning runbook

```bash
uv run narva terrain-lite \
  --disparity-npy data/interim/stereo_official_baseline_v1/disparity/<pair>.npy \
  --pair-metadata-json data/interim/hirise_official_prepared/metadata/<pair>.json \
  --output-root data/interim/terrain_lite/<pair>

uv run narva plan-astar \
  --terrain-summary-json data/interim/terrain_lite/<pair>/summary.json \
  --output-root data/interim/plans/<pair> \
  --start-row 100 --start-col 100 \
  --goal-row 700 --goal-col 700

uv run narva view-terrain \
  --terrain-summary-json data/interim/terrain_lite/<pair>/summary.json \
  --path-json data/interim/plans/<pair>/path.json
```

## 4. Script-level orchestration

### `scripts/fetch_hirise_stereo_pairs.py`

Role:

- fetch stereo catalog.

### `scripts/update_hirise_manifest.py`

Role:

- register stereo catalog in manifest.

### `scripts/fetch_hirise_observations.py`

Role:

- download selected official observation products.

### `scripts/preprocess_official_terrain.py`

Role:

- shell-style Python orchestrator for a frictionless official-pair terrain preprocessing pass.

This script performs:

1. `stereo-select-official`
2. `stereo-prepare-official`
3. `stereo-baseline`
4. `terrain-lite` once per successful pair

Operational detail:

- it uses `subprocess.run(...)`,
- it assumes `PYTHONPATH=src` for the terrain-lite subprocess calls,
- it gathers pair metadata from the prepared pairs CSV,
- it reports successful terrain summaries at the end.

## 5. Artifact inventory by stage

### Manifest and indexing

```text
data/manifest.json
data/interim/hirise_index.csv
data/processed/hirise_manifest.csv
data/processed/hirise_manifest_summary.json
```

### Prepared dataset exports

```text
data/processed/ready/
  train.csv
  val.csv
  test.csv
  summary.json
  images/
```

### Stereo metadata and candidates

```text
data/external/hirise/Stereo_Pair_List.csv
data/interim/hirise_stereo_candidates.csv
data/interim/hirise_official_stereo_candidates.csv
data/raw/hirise-official/*.JP2
data/raw/hirise-official/*.LBL
```

### Prepared official stereo products

```text
data/interim/hirise_official_prepared/
  left/
  texture/
  right/
  mask/
  metadata/
  pairs.csv
  summary.json
```

### Stereo baseline outputs

```text
data/interim/stereo_baseline/
data/interim/stereo_official_baseline_v1/
  disparity/
  preview/
  summary.csv
  summary.json
```

### Terrain outputs

```text
<terrain_root>/
  depth.npy
  slope.npy
  cost.npy
  valid_mask.png
  depth_preview.png
  slope_preview.png
  cost_preview.png
  summary.json
```

### Planning outputs

```text
<plan_root>/
  path.npy
  path.json
  path_preview.png
  summary.json
```

## 6. Notebooks

Documented in `notebooks/README.md`.

Current notebook roles:

- `01_hirise_dataset_overview.ipynb`: dataset exploration.
- `02_hirise_split_quality.ipynb`: split quality checks.
- `03_pipeline_smoke_tests.ipynb`: artifact validation checks.
- `04_stereo_baseline_eval.ipynb`: inspect stereo candidates and disparity behavior.

The notebooks are consumers of pipeline artifacts, not primary pipeline stages.

## 7. Testing

The test suite is organized by module responsibility.

Coverage areas include:

- ingestion output shape and missing-image accounting,
- preprocessing filtering and class normalization,
- deterministic splitting,
- proxy and official stereo candidate generation,
- official overlap preparation,
- disparity and depth output behavior,
- terrain-lite artifact generation,
- A* path generation and bridge logic,
- viewer data preparation utilities,
- CLI return-code smoke tests,
- stereo catalog and observation download helpers.

Practical reading of the tests:

- they encode the intended file contracts,
- they show expected success paths,
- they show important edge cases like missing overlap and snap-distance rejection.

## 8. CI

GitHub Actions workflow:

- `.github/workflows/ci.yml`

Behavior:

1. checkout repo,
2. install Python 3.11,
3. install project with dev extras,
4. run `ruff check .`,
5. run `pytest`.

Meaning:

- style and test correctness are enforced for pushes and pull requests,
- the pipeline is expected to remain importable and testable in a clean environment.

## 9. Operational limitations and caveats

### Current scientific limitations

- proxy stereo pairs are not physically valid stereo observations,
- official stereo still lacks full camera-model rectification,
- relative depth is not metric depth,
- traversability cost is mainly slope-derived.

### Current software limitations

- no workflow manager,
- no caching policy beyond artifacts already written,
- no resumable job metadata beyond existing outputs,
- no database for cataloging runs,
- no agent simulation runtime.

### What is still robust despite those limits

- file interfaces between stages,
- validation of major inputs,
- deterministic split behavior,
- reproducible per-stage outputs,
- test-covered planner and terrain core.

## 10. Extension points

Natural future insertion points:

- `stereo/rectify.py` for true rectification,
- `stereo/disparity.py` for additional matchers or post-filters,
- `terrain/lite.py` for roughness and obstacle channels,
- `planning/` for Dijkstra, Theta*, D* Lite, or hybrid planners,
- `agents/` for motion policies and pursuit/evade loops,
- additional dataset records in `data/manifest.json` for Moon or other sources.

## Final operational summary

The project runs as a reproducible CLI-centered research pipeline. Every command writes the next command's inputs, and every important stage leaves behind both machine-consumable artifacts and human-readable summaries.
