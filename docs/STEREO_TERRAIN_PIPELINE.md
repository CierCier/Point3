# Stereo And Terrain Pipeline

## Overview

This part of the system turns stereo-compatible image pairs into navigation-oriented terrain products.

It has four implemented stages:

1. official stereo overlap preparation,
2. baseline disparity estimation,
3. disparity-to-relative-depth conversion,
4. terrain-lite derivative generation.

## 1. Rectification status

Module:

- `src/narva_p3/stereo/rectify.py`

Current behavior:

```python
def rectify_pair(left_path, right_path):
    return left_path, right_path
```

Meaning:

- true stereo rectification is not implemented yet,
- proxy pairs and prepared official overlaps are passed through as-is,
- downstream disparity therefore operates on the currently prepared image geometry.

This is an explicit seam for future calibrated stereo work.

## 2. Official stereo preparation: `narva stereo-prepare-official`

Source module:

- `src/narva_p3/stereo/prepare.py`

Purpose:

- convert official local HiRISE products into aligned, cropped, bounded PNG inputs suitable for baseline stereo.

### Inputs

- official stereo candidates CSV,
- local left/right JP2 imagery,
- optional left/right label paths already recorded in the candidate CSV.

### Output directory layout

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

### What the stage does

For each pair:

1. load left and right rasters with `rasterio`,
2. verify CRS matches,
3. verify raster resolution matches,
4. compute geographic overlap bounds,
5. map overlap bounds to windows in both images,
6. optionally downscale to `target_size`,
7. crop further to valid pixel overlap,
8. contrast-stretch imagery into 8-bit grayscale,
9. write prepared left/right/mask outputs,
10. write per-pair metadata JSON,
11. append a row into prepared `pairs.csv`.

## 2.1 Overlap computation

Overlap uses bounding-box intersection in raster coordinates.

```python
bounds = (
    max(left.bounds.left, right.bounds.left),
    max(left.bounds.bottom, right.bounds.bottom),
    min(left.bounds.right, right.bounds.right),
    min(left.bounds.top, right.bounds.top),
)
```

If the intersection is empty, the pair is skipped with status `no_overlap`.

## 2.2 Resolution and CRS checks

Before reading overlap windows:

- `left_ds.crs` must equal `right_ds.crs`,
- pixel resolutions must match within `1e-6`.

These checks are important because overlap windows only make sense if both rasters share the same spatial frame.

## 2.3 Target-size bounding

The stage preserves aspect ratio.

Rule:

- if the longest side is already `<= target_size`, keep original overlap size,
- otherwise scale both dimensions by a common factor so the long side becomes `target_size`.

## 2.4 Valid-overlap crop

After resampling, the code computes a validity mask:

```python
mask = (left > 0) & (right > 0)
```

It then crops to the bounding box of all valid pixels.

This produces:

- `cropped_left`
- `cropped_right`
- `cropped_mask`
- crop extents

If there are no overlapping valid pixels, the pair is skipped with `no_valid_overlap`.

## 2.5 8-bit stretch

Prepared stereo images are not written using original raster bit depth. They are contrast-stretched to `uint8`.

Algorithm:

1. keep only values `> 0`,
2. compute 2nd and 98th percentiles,
3. normalize into `[0, 1]`,
4. scale to `[0, 255]`.

Pseudocode:

```python
valid = image > 0
low, high = percentile(values, [2, 98])
normalized = clip((image - low) / (high - low), 0, 1)
u8 = (normalized * 255).astype(uint8)
```

### Why there are both `left/` and `texture/`

- `left/` stores the masked left stereo input.
- `texture/` stores an unmasked texture crop derived from the left image.

The viewer later uses the texture-oriented output for rendering while the disparity stage uses the masked stereo pair.

## 2.6 Prepared pair metadata

Each pair gets a metadata JSON containing:

- source image and label paths,
- overlap bounds,
- source window extents,
- prepared output paths,
- prepared width and height,
- raster CRS,
- pixel size in meters,
- valid fraction.

This metadata is later consumed by `terrain-lite` and `view-terrain`.

## 2.7 Prepared `pairs.csv`

This file becomes the preferred stereo-baseline input for official pairs.

Important fields include:

- `prepared_left_path`
- `prepared_left_texture_path`
- `prepared_right_path`
- `prepared_mask_path`
- `pair_metadata_json`
- `prep_status`

## 3. Baseline disparity: `narva stereo-baseline`

Source module:

- `src/narva_p3/stereo/disparity.py`

Purpose:

- compute a baseline disparity field using OpenCV StereoSGBM.

### Pair image resolution logic

The stage first tries to use prepared official outputs:

- `prepared_left_path`
- `prepared_right_path`

If those do not exist in the row, it falls back to:

- `left_image_path`
- `right_image_path`

This lets the same code handle both proxy stereo rows and prepared official rows.

### SGBM parameters

Current matcher configuration:

```python
cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64,
    blockSize=7,
    P1=8 * 7 * 7,
    P2=32 * 7 * 7,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    disp12MaxDiff=1,
)
```

### Output disparity scaling

OpenCV returns fixed-point disparity scaled by 16.

The code converts it to float disparity units using:

```python
disp = matcher.compute(left, right).astype(np.float32) / 16.0
```

### Valid disparity definition

Disparity is considered valid when:

```python
disp > 0.0
```

### Per-pair outputs

- `disparity/<pair_id>.npy`
- `preview/<pair_id>.png`

### Aggregate outputs

- `summary.csv`
- `summary.json`

### Summary CSV columns

- `pair_id`
- `class_name`
- `left_image_path`
- `right_image_path`
- `disparity_npy`
- `preview_png`
- `valid_coverage`
- `invalid_ratio`
- `disp_min`
- `disp_max`
- `disp_mean`

### Preview generation

The preview normalizes only valid disparity values to grayscale for human inspection.

## 4. Relative depth conversion

Source module:

- `src/narva_p3/stereo/depth.py`

Function:

```python
def disparity_to_relative_depth(disparity, epsilon=1e-6):
    depth = np.zeros_like(disparity, dtype=np.float32)
    valid = disparity > 0.0
    depth[valid] = 1.0 / (disparity[valid] + epsilon)
    return depth
```

### Important principle

This is relative inverse disparity, not metric depth.

Why:

- true camera baseline and focal calibration are not used yet,
- proxy pairs are not physical stereo,
- official prepared pairs are overlap crops, not full calibrated rectified camera geometry.

So the depth output is useful for shape and traversability heuristics, not for physically reliable distance estimation.

## 5. Terrain-lite generation: `narva terrain-lite`

Source module:

- `src/narva_p3/terrain/lite.py`

Purpose:

- derive lightweight navigation products from disparity and optional pair metadata.

### Inputs

- disparity `.npy`
- output root
- optional pair metadata JSON
- optional `pixel_size_m`
- optional `invalid_cost`

### Outputs

- `depth.npy`
- `slope.npy`
- `cost.npy`
- `valid_mask.png`
- `depth_preview.png`
- `slope_preview.png`
- `cost_preview.png`
- `summary.json`

## 5.1 Pixel size selection

The code prefers pixel size from pair metadata when available:

```python
value = metadata["raster"].get("pixel_size_m", default)
```

Otherwise it uses the CLI argument default.

## 5.2 Valid mask

Initial valid mask:

```python
valid_mask = disparity > 0.0
```

This intentionally matches the disparity validity rule.

## 5.3 Slope calculation

The code computes depth gradients in physical pixel units:

```python
grad_y, grad_x = np.gradient(depth, pixel_size)
slope = np.sqrt((grad_x ** 2) + (grad_y ** 2))
```

Then it zeroes slope outside valid regions.

### Interpretation

This is a simple gradient magnitude of relative depth, not a geologically rigorous slope in degrees.

## 5.4 Cost-map calculation

Invalid cells start with a uniform penalty:

```python
cost = np.full(depth.shape, invalid_cost, dtype=np.float32)
```

Valid cells are normalized by the observed slope range:

```python
normalized[valid] = (slope[valid] - smin) / max(smax - smin, 1e-6)
cost[valid] = normalized[valid]
```

### Meaning

- lower normalized slope means cheaper terrain,
- steeper terrain means higher cost,
- invalid areas stay at `invalid_cost` until planning decides whether bridging is allowed.

## 5.5 Morphological closing on the mask

After cost construction, the code performs mask closing:

```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
valid_mask_closed = cv2.morphologyEx(valid_mask_u8, cv2.MORPH_CLOSE, kernel)
```

Purpose:

- fill small holes,
- improve connectivity for downstream planning,
- smooth out tiny invalid gaps that are likely artifacts.

This closed mask is what gets written to `valid_mask.png` and used in summary statistics.

## 5.6 Preview generation

Preview images are generated by min-max normalization over finite valid values.

Different preview masks are used:

- depth preview uses valid-mask filtering,
- slope preview uses valid-mask filtering,
- cost preview visualizes the full array.

## 5.7 Summary JSON

Important fields:

- `pixel_size_m`
- `valid_coverage`
- `mean_depth`
- `mean_slope`
- `invalid_cost`
- all output paths

## End-to-end pseudocode

```python
pair_rows = load_pairs_csv()
for pair in pair_rows:
    prepared = prepare_overlap(pair)
    disparity = run_sgbm(prepared.left, prepared.right)
    depth = inverse_disparity(disparity)
    slope = gradient_magnitude(depth, pixel_size)
    cost = normalize_valid_slope_and_fill_invalid(slope)
    write_arrays_and_previews(disparity, depth, slope, cost)
```

## Practical limitations

- no calibrated rectification,
- no confidence map,
- no left-right consistency post-filtering beyond SGBM internal settings,
- no metric depth recovery,
- no DEM/mesh export in current terrain stage,
- simple slope-only traversability model.

Those limitations are important when interpreting outputs: the current pipeline is a functional baseline for experimentation and routing, not a final photogrammetry-grade reconstruction stack.
