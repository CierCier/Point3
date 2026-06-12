# Notebooks

## Purpose
- `01_hirise_dataset_overview.ipynb`: dataset-level exploration from `data/processed/hirise_manifest.csv`.
- `02_hirise_split_quality.ipynb`: split balance and overlap checks from `data/processed/ready/*.csv`.
- `03_pipeline_smoke_tests.ipynb`: notebook-run smoke tests for prepared/split/stereo artifacts.
- `04_stereo_baseline_eval.ipynb`: inspect proxy pair candidates and baseline disparity outputs.

## Recommended order
1. `narva ingest-hirise --dataset hirise_map_proj_v3`
2. `narva preprocess-hirise`
3. `narva prepare-hirise`
4. `narva stereo-select-proxy`
5. `narva stereo-baseline --limit 50 --output-root data/interim/stereo_baseline_smoke`
6. Open the notebooks in numeric order.

## Official stereo V1 order
1. `uv run python scripts/fetch_hirise_stereo_pairs.py`
2. `uv run python scripts/update_hirise_manifest.py`
3. `uv run narva stereo-select-official`
4. `uv run python scripts/fetch_hirise_observations.py --limit-pairs 1 --product-suffix _RED.JP2 --product-suffix _RED.LBL`
5. `uv run narva stereo-prepare-official --limit 1 --target-size 2048`
6. `uv run narva stereo-baseline --pairs data/interim/hirise_official_prepared/pairs.csv --output-root data/interim/stereo_official_baseline_v1`

## Launch
```bash
source .venv/bin/activate
jupyter lab
```

## Notes
- Open notebooks from the repo root so relative paths resolve.
- If `data/processed/ready/` is missing, run `narva prepare-hirise` first.
- Baseline stereo currently uses proxy pairs from augmentations for pipeline validation.
