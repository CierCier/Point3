from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds


def _load_pairs(pairs_csv: Path) -> list[dict[str, str]]:
    if not pairs_csv.exists():
        raise ValueError(f"pairs file not found: {pairs_csv}")
    with pairs_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _path_from_row(row: dict[str, str], key: str) -> Path | None:
    value = row.get(key, "").strip()
    return Path(value) if value else None


def _intersection_bounds(
    left_ds: rasterio.io.DatasetReader,
    right_ds: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float] | None:
    if left_ds.crs != right_ds.crs:
        raise ValueError(f"CRS mismatch: {left_ds.crs} != {right_ds.crs}")

    left_res = tuple(abs(v) for v in left_ds.res)
    right_res = tuple(abs(v) for v in right_ds.res)
    if max(abs(a - b) for a, b in zip(left_res, right_res)) > 1e-6:
        raise ValueError(f"resolution mismatch: {left_res} != {right_res}")

    bounds = (
        max(left_ds.bounds.left, right_ds.bounds.left),
        max(left_ds.bounds.bottom, right_ds.bounds.bottom),
        min(left_ds.bounds.right, right_ds.bounds.right),
        min(left_ds.bounds.top, right_ds.bounds.top),
    )
    left, bottom, right, top = bounds
    if left >= right or bottom >= top:
        return None
    return bounds


def _rounded_window(window: Window) -> Window:
    return window.round_offsets().round_lengths()


def _target_shape(height: int, width: int, target_size: int) -> tuple[int, int]:
    if target_size <= 0:
        return height, width
    long_side = max(height, width)
    if long_side <= target_size:
        return height, width

    scale = target_size / float(long_side)
    out_height = max(1, int(round(height * scale)))
    out_width = max(1, int(round(width * scale)))
    return out_height, out_width


def _stretch_to_uint8(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    valid = image > 0
    if not np.any(valid):
        return np.zeros(image.shape, dtype=np.uint8)

    values = image[valid]
    low, high = np.percentile(values, [2.0, 98.0])
    if high <= low:
        high = low + 1.0
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0)
    return (normalized * 255.0).astype(np.uint8)


def _crop_to_valid_overlap(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
    mask = (left > 0) & (right > 0)
    if not np.any(mask):
        return None

    rows, cols = np.where(mask)
    row_min = int(rows.min())
    row_max = int(rows.max()) + 1
    col_min = int(cols.min())
    col_max = int(cols.max()) + 1

    cropped_mask = mask[row_min:row_max, col_min:col_max]
    cropped_left = np.where(cropped_mask, left[row_min:row_max, col_min:col_max], 0)
    cropped_right = np.where(cropped_mask, right[row_min:row_max, col_min:col_max], 0)
    return cropped_left, cropped_right, cropped_mask, (row_min, row_max, col_min, col_max)


def prepare_official_stereo_pairs(
    pairs_csv: Path,
    output_root: Path,
    target_size: int = 2048,
    limit: int | None = None,
) -> dict[str, object]:
    pairs_csv = pairs_csv.resolve()
    output_root = output_root.resolve()
    pairs = _load_pairs(pairs_csv)
    if limit is not None and limit > 0:
        pairs = pairs[:limit]

    left_dir = output_root / "left"
    texture_dir = output_root / "texture"
    right_dir = output_root / "right"
    mask_dir = output_root / "mask"
    metadata_dir = output_root / "metadata"
    for path in (left_dir, texture_dir, right_dir, mask_dir, metadata_dir):
        path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    prepared_pairs = 0
    skipped_missing_source = 0
    skipped_no_overlap = 0

    for pair in pairs:
        pair_id = pair["pair_id"]
        left_source = _path_from_row(pair, "left_image_path")
        right_source = _path_from_row(pair, "right_image_path")
        left_label = _path_from_row(pair, "left_label_path")
        right_label = _path_from_row(pair, "right_label_path")

        base_row: dict[str, object] = {
            "pair_id": pair_id,
            "dataset_id": pair.get("dataset_id", ""),
            "left_observation_id": pair.get("left_observation_id", ""),
            "right_observation_id": pair.get("right_observation_id", ""),
            "stereo_convergence_angle": pair.get("stereo_convergence_angle", ""),
            "latitude": pair.get("latitude", ""),
            "longitude": pair.get("longitude", ""),
            "left_source_jp2": str(left_source.resolve()) if left_source else "",
            "right_source_jp2": str(right_source.resolve()) if right_source else "",
            "left_source_lbl": str(left_label.resolve())
            if left_label and left_label.exists()
            else "",
            "right_source_lbl": str(right_label.resolve())
            if right_label and right_label.exists()
            else "",
            "prepared_left_path": "",
            "prepared_left_texture_path": "",
            "prepared_right_path": "",
            "prepared_mask_path": "",
            "pair_metadata_json": "",
            "pixel_size_m": "",
            "crs": "",
            "overlap_left": "",
            "overlap_bottom": "",
            "overlap_right": "",
            "overlap_top": "",
            "prepared_width": 0,
            "prepared_height": 0,
            "prep_status": "pending",
        }

        if (
            left_source is None
            or right_source is None
            or not left_source.exists()
            or not right_source.exists()
        ):
            base_row["prep_status"] = "missing_source"
            rows.append(base_row)
            skipped_missing_source += 1
            continue

        with rasterio.open(left_source) as left_ds, rasterio.open(right_source) as right_ds:
            bounds = _intersection_bounds(left_ds, right_ds)
            if bounds is None:
                base_row["prep_status"] = "no_overlap"
                rows.append(base_row)
                skipped_no_overlap += 1
                continue

            left_window = _rounded_window(from_bounds(*bounds, transform=left_ds.transform))
            right_window = _rounded_window(from_bounds(*bounds, transform=right_ds.transform))

            source_height = int(min(left_window.height, right_window.height))
            source_width = int(min(left_window.width, right_window.width))
            out_height, out_width = _target_shape(source_height, source_width, target_size)

            left_image = left_ds.read(
                1,
                window=left_window,
                out_shape=(out_height, out_width),
                resampling=Resampling.bilinear,
            )
            right_image = right_ds.read(
                1,
                window=right_window,
                out_shape=(out_height, out_width),
                resampling=Resampling.bilinear,
            )

            cropped = _crop_to_valid_overlap(left_image, right_image)
            if cropped is None:
                base_row["prep_status"] = "no_valid_overlap"
                rows.append(base_row)
                skipped_no_overlap += 1
                continue

            cropped_left, cropped_right, cropped_mask, crop_box = cropped
            row_min, row_max, col_min, col_max = crop_box
            cropped_left_texture = left_image[row_min:row_max, col_min:col_max]
            left_u8 = _stretch_to_uint8(cropped_left)
            left_texture_u8 = _stretch_to_uint8(cropped_left_texture)
            right_u8 = _stretch_to_uint8(cropped_right)
            mask_u8 = (cropped_mask.astype(np.uint8)) * 255

            prepared_left = left_dir / f"{pair_id}.png"
            prepared_left_texture = texture_dir / f"{pair_id}.png"
            prepared_right = right_dir / f"{pair_id}.png"
            prepared_mask = mask_dir / f"{pair_id}.png"
            metadata_path = metadata_dir / f"{pair_id}.json"

            cv2.imwrite(str(prepared_left), left_u8)
            cv2.imwrite(str(prepared_left_texture), left_texture_u8)
            cv2.imwrite(str(prepared_right), right_u8)
            cv2.imwrite(str(prepared_mask), mask_u8)

            metadata = {
                "pair_id": pair_id,
                "target_size": target_size,
                "source": {
                    "left_image_path": str(left_source.resolve()),
                    "right_image_path": str(right_source.resolve()),
                    "left_label_path": str(left_label.resolve())
                    if left_label and left_label.exists()
                    else "",
                    "right_label_path": str(right_label.resolve())
                    if right_label and right_label.exists()
                    else "",
                },
                "overlap_bounds": {
                    "left": bounds[0],
                    "bottom": bounds[1],
                    "right": bounds[2],
                    "top": bounds[3],
                },
                "source_windows": {
                    "left": {
                        "col_off": float(left_window.col_off),
                        "row_off": float(left_window.row_off),
                        "width": float(left_window.width),
                        "height": float(left_window.height),
                    },
                    "right": {
                        "col_off": float(right_window.col_off),
                        "row_off": float(right_window.row_off),
                        "width": float(right_window.width),
                        "height": float(right_window.height),
                    },
                },
                "output": {
                    "prepared_left_path": str(prepared_left.resolve()),
                    "prepared_left_texture_path": str(prepared_left_texture.resolve()),
                    "prepared_right_path": str(prepared_right.resolve()),
                    "prepared_mask_path": str(prepared_mask.resolve()),
                    "prepared_width": int(left_u8.shape[1]),
                    "prepared_height": int(left_u8.shape[0]),
                },
                "raster": {
                    "crs": str(left_ds.crs),
                    "pixel_size_m": float(abs(left_ds.res[0])),
                    "source_shape": [source_height, source_width],
                    "prepared_shape": [int(left_u8.shape[0]), int(left_u8.shape[1])],
                },
                "valid_fraction": float(np.mean(cropped_mask)),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            base_row.update(
                {
                    "prepared_left_path": str(prepared_left.resolve()),
                    "prepared_left_texture_path": str(prepared_left_texture.resolve()),
                    "prepared_right_path": str(prepared_right.resolve()),
                    "prepared_mask_path": str(prepared_mask.resolve()),
                    "pair_metadata_json": str(metadata_path.resolve()),
                    "pixel_size_m": float(abs(left_ds.res[0])),
                    "crs": str(left_ds.crs),
                    "overlap_left": bounds[0],
                    "overlap_bottom": bounds[1],
                    "overlap_right": bounds[2],
                    "overlap_top": bounds[3],
                    "prepared_width": int(left_u8.shape[1]),
                    "prepared_height": int(left_u8.shape[0]),
                    "prep_status": "ok",
                }
            )
            rows.append(base_row)
            prepared_pairs += 1

    pairs_out = output_root / "pairs.csv"
    with pairs_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "dataset_id",
                "left_observation_id",
                "right_observation_id",
                "stereo_convergence_angle",
                "latitude",
                "longitude",
                "left_source_jp2",
                "right_source_jp2",
                "left_source_lbl",
                "right_source_lbl",
                "prepared_left_path",
                "prepared_left_texture_path",
                "prepared_right_path",
                "prepared_mask_path",
                "pair_metadata_json",
                "pixel_size_m",
                "crs",
                "overlap_left",
                "overlap_bottom",
                "overlap_right",
                "overlap_top",
                "prepared_width",
                "prepared_height",
                "prep_status",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "source_pairs_csv": str(pairs_csv),
        "output_root": str(output_root),
        "output_pairs_csv": str(pairs_out),
        "pairs_total": len(rows),
        "pairs_prepared": prepared_pairs,
        "pairs_skipped_missing_source": skipped_missing_source,
        "pairs_skipped_no_overlap": skipped_no_overlap,
        "target_size": target_size,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
