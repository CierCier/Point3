# Data Workflow

## Overview

The data layer converts raw dataset references and downloaded products into structured, validated artifacts that later stages can trust.

The workflow has five major responsibilities:

1. manifest registration,
2. raw HiRISE index construction,
3. processed manifest generation,
4. train/val/test export preparation,
5. official HiRISE stereo metadata and product acquisition.

## 1. Manifest contract

Primary file:

- `data/manifest.json`

Current dataset entry example:

```json
{
  "id": "hirise_map_proj_v3",
  "body": "mars",
  "source": "https://doi.org/10.5281/zenodo.2538136",
  "local_root": "data/raw/hirise-map-proj-v3",
  "images_dir": "data/raw/hirise-map-proj-v3/map-proj-v3",
  "labels_file": "data/raw/hirise-map-proj-v3/labels-map-proj-v3.txt",
  "landmarks_file": "data/raw/hirise-map-proj-v3/landmarks_map-proj-v3_classmap.csv",
  "metadata": "data/raw/hirise-map-proj-v3/README.txt",
  "stereo": {
    "provider": "hirise_official",
    "pair_catalog_file": "data/external/hirise/Stereo_Pair_List.csv"
  }
}
```

### Required ingestion fields

`src/narva_p3/data/ingest.py` requires:

- `id`
- `images_dir`
- `labels_file`
- `landmarks_file`
- `metadata`

If any required field is absent or empty, ingestion fails.

### Path resolution principle

Paths may be absolute or relative.

Resolution logic:

```python
def _resolve_path(repo_root, value):
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path
```

The effective `repo_root` is derived from `manifest_path.parent.parent`, which assumes the manifest lives under `data/`.

## 2. Ingestion: `narva ingest-hirise`

Source module:

- `src/narva_p3/data/ingest.py`

Purpose:

- turn raw label text and class-map CSV into a machine-readable CSV index.

### Inputs

- `data/manifest.json`
- dataset ID such as `hirise_map_proj_v3`
- label file containing lines like `filename class_id`
- class map CSV containing `class_id,class_name`
- image directory

### Output

- default: `data/interim/hirise_index.csv`

### Output columns

- `dataset_id`
- `body`
- `filename`
- `class_id`
- `class_name`
- `image_path`
- `image_exists`

### Logic

1. load manifest JSON,
2. find dataset entry by `id`,
3. resolve dataset paths,
4. verify paths exist,
5. load class map,
6. iterate label file line by line,
7. compute full image path,
8. record whether the image exists,
9. write one CSV row per label entry.

### Pseudocode

```python
manifest = load_manifest(manifest_path)
dataset = get_dataset(manifest, dataset_id)
paths = resolve_required_paths(dataset, repo_root)
class_map = load_class_map(paths["landmarks_file"])

for filename, class_id in labels_file:
    image_path = images_dir / filename
    writer.writerow([
        dataset_id,
        body,
        filename,
        class_id,
        class_map.get(class_id, "unknown"),
        image_path,
        int(image_path.is_file()),
    ])
```

### Operational meaning

This stage does not clean data. It indexes what the raw label file claims exists and records mismatches.

## 3. Preprocessing: `narva preprocess-hirise`

Source module:

- `src/narva_p3/data/preprocess.py`

Purpose:

- normalize the ingestion index into a cleaner manifest for downstream data work.

### Inputs

- `data/interim/hirise_index.csv`

### Outputs

- default manifest: `data/processed/hirise_manifest.csv`
- default summary: `data/processed/hirise_manifest_summary.json`

### Required input columns

- `dataset_id`
- `body`
- `filename`
- `class_id`
- `class_name`
- `image_path`
- `image_exists`

### Output columns

- `sample_id`
- `dataset_id`
- `body`
- `image_path`
- `class_id`
- `class_name`

### Transformations

#### Class-name normalization

`dark dune` becomes `dark_dune` using:

```python
def _normalize_class_name(name):
    return "_".join(name.strip().lower().split())
```

#### Sample ID derivation

`sample_id` is the image file stem:

```python
sample_id = Path(row["image_path"]).stem
```

#### Missing-image filtering

By default, rows with `image_exists == 0` are dropped.

The CLI flag `--keep-missing` flips that behavior.

### Summary JSON fields

- `source_index`
- `output_manifest`
- `total_rows`
- `kept_rows`
- `dropped_missing`
- `drop_missing`
- `class_distribution`

### Pseudocode

```python
for row in csv_rows:
    if drop_missing and not image_exists(row):
        dropped_missing += 1
        continue

    class_name = normalize(row["class_name"])
    sample_id = stem(row["image_path"])
    write_processed_row(sample_id, class_name, ...)
    class_distribution[class_name] += 1
```

## 4. Dataset preparation: `narva prepare-hirise`

Source module:

- `src/narva_p3/data/prepare.py`

Purpose:

- create deterministic class-stratified splits and export prepared images.

### Inputs

- processed manifest CSV

### Outputs

- `data/processed/ready/train.csv`
- `data/processed/ready/val.csv`
- `data/processed/ready/test.csv`
- `data/processed/ready/summary.json`
- `data/processed/ready/images/<split>/<class>/<sample>.jpg`

### Split algorithm

The split is performed independently per class.

Algorithm:

1. group rows by `class_name`,
2. shuffle each class group with a deterministic `random.Random(seed)`,
3. compute train/val/test counts by ratio,
4. force at least one test sample when a class has at least 3 items and the rounded test size would be zero,
5. concatenate class-local partitions into global split lists.

### Pseudocode

```python
grouped = rows_by_class(rows)
for class_rows in grouped.values():
    rng.shuffle(class_rows)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n >= 3 and n_test == 0:
        n_test = 1
        adjust_train_or_val_downward()
    splits["train"] += class_rows[:n_train]
    splits["val"] += class_rows[n_train:n_train + n_val]
    splits["test"] += class_rows[n_train + n_val:]
```

### Image export behavior

Each row is exported to:

```text
data/processed/ready/images/<split>/<class_name>/<sample_id>.jpg
```

Two modes exist.

#### Copy-only mode

If `--copy-only` is set:

- image bytes are copied with `shutil.copy2`.

#### Resize/re-encode mode

Default behavior:

- image is loaded via OpenCV,
- optionally resized to `image_size x image_size`,
- saved as JPG.

### Prepared split manifest columns

- `sample_id`
- `dataset_id`
- `body`
- `class_id`
- `class_name`
- `split`
- `source_image_path`
- `prepared_image_path`

### Important behavior

This stage fails fast if any `image_path` listed in the processed manifest is missing.

That is why preprocessing exists first: it can remove missing images before preparation.

## 5. Proxy stereo candidate generation: `narva stereo-select-proxy`

Source module:

- `src/narva_p3/stereo/select.py`

Purpose:

- synthesize pseudo-stereo pairs from augmentation naming conventions.

### Why proxy pairs exist

The dataset-preparation branch can be exercised before real calibrated stereo is ready. Proxy pairs give the stereo baseline stage something to run on.

### Variant parsing

Known suffixes:

- `-r90`
- `-r180`
- `-r270`
- `-fh`
- `-fv`
- `-brt`

If no suffix matches, the variant is `orig`.

### Pair priority

Pairs are chosen in this order:

1. `orig` + `r90`
2. `orig` + `r180`
3. `orig` + `fh`
4. `orig` + `fv`
5. `orig` + `brt`
6. `r90` + `r270`

### Output columns

- `pair_id`
- `group_key`
- `left_sample_id`
- `right_sample_id`
- `left_variant`
- `right_variant`
- `left_image_path`
- `right_image_path`
- `class_name`
- `proxy_pair`

### Principle

This is not physically meaningful stereo. It is a smoke-test mechanism for downstream pipeline stages.

## 6. Official stereo metadata: `scripts/fetch_hirise_stereo_pairs.py`

Source module:

- `src/narva_p3/data/hirise_stereo.py`

Purpose:

- download the official HiRISE stereo pair catalog.

### Default source

- `https://uahirise.org/stereo/Stereo_Pair_List.csv`

### Required catalog fields

- `LEFT_OBSERVATION_ID`
- `RIGHT_OBSERVATION_ID`
- `STEREO_CONVERGENCE_ANGLE`
- `LATITUDE`
- `LONGITUDE`

### Output

- `data/external/hirise/Stereo_Pair_List.csv`

The file is preserved in CSV form and later referenced from the project manifest.

## 7. Manifest stereo registration: `scripts/update_hirise_manifest.py`

Purpose:

- embed official stereo-catalog configuration into the dataset record.

### Added manifest structure

```json
"stereo": {
  "provider": "hirise_official",
  "pair_catalog_url": "https://uahirise.org/stereo/Stereo_Pair_List.csv",
  "pair_catalog_file": "data/external/hirise/Stereo_Pair_List.csv",
  "left_observation_id_field": "LEFT_OBSERVATION_ID",
  "right_observation_id_field": "RIGHT_OBSERVATION_ID",
  "stereo_convergence_angle_field": "STEREO_CONVERGENCE_ANGLE",
  "latitude_field": "LATITUDE",
  "longitude_field": "LONGITUDE"
}
```

This allows later stages to stay dataset-config-driven rather than hardcoding field names everywhere.

## 8. Official stereo candidate generation: `narva stereo-select-official`

Source module:

- `src/narva_p3/stereo/select.py`

Purpose:

- turn the official stereo catalog into a local candidate list and attach discovered local product paths.

### Inputs

- `data/manifest.json`
- stereo catalog referenced by manifest
- optional observation root, default `data/raw/hirise-official`

### Output

- default: `data/interim/hirise_official_stereo_candidates.csv`

### Output columns

- `pair_id`
- `dataset_id`
- `left_observation_id`
- `right_observation_id`
- `stereo_convergence_angle`
- `latitude`
- `longitude`
- `left_image_path`
- `right_image_path`
- `left_label_path`
- `right_label_path`
- `left_image_exists`
- `right_image_exists`
- `left_label_exists`
- `right_label_exists`
- `official_pair`

### How local file discovery works

For each observation ID, the code looks for:

- `<OBS>_RED.JP2`
- `<OBS>_RED.LBL`

under the configured observation root.

It records both the resolved path string and a boolean-as-int existence flag.

### Operational role

This stage bridges remote stereo metadata and locally fetched observation products.

## 9. Official observation product fetching: `scripts/fetch_hirise_observations.py`

Source module:

- `src/narva_p3/data/hirise_products.py`

Purpose:

- download actual HiRISE observation products for selected stereo candidates.

### Product URL construction

HiRISE products are organized by phase and orbit block.

Example pseudocode:

```python
phase, orbit_block, observation_dir = orbit_block_range(observation_id)
relative = f"{phase}/{orbit_block}/{observation_dir}/{observation_id}{suffix}"
url = urljoin(base_url, relative)
```

### Example

`ESP_048808_1000_RED.JP2` maps to:

```text
ESP/ORB_048800_048899/ESP_048808_1000/ESP_048808_1000_RED.JP2
```

### Fetch behavior

1. read selected stereo pairs,
2. extract unique left/right observation IDs,
3. optionally limit by number of pair rows,
4. download each requested product suffix,
5. skip existing files unless disabled.

### Default suffixes

- `_RED.JP2`
- `_RED.LBL`

### Summary fields

- `pairs_considered`
- `observations_selected`
- `downloaded_files`
- `skipped_files`
- `product_suffixes`

## Data-workflow summary

The data workflow establishes the repository's fundamental contract:

- manifests describe datasets,
- indices describe raw label-level inventory,
- processed manifests describe usable samples,
- split manifests describe training-ready exports,
- stereo candidate CSVs describe pair-level work units,
- summaries describe what downstream stages should consume next.
