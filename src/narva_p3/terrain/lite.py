from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from narva_p3.stereo.depth import disparity_to_relative_depth


def _preview_image(array: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = array.astype(np.float32)
    if mask is None:
        mask = np.isfinite(values)
    else:
        mask = mask & np.isfinite(values)

    if not np.any(mask):
        return np.zeros(values.shape, dtype=np.uint8)

    valid = values[mask]
    low = float(np.min(valid))
    high = float(np.max(valid))
    if high <= low:
        high = low + 1.0
    norm = np.zeros(values.shape, dtype=np.float32)
    norm[mask] = np.clip((values[mask] - low) / (high - low), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def _pixel_size_from_metadata(pair_metadata_json: Path | None, default: float) -> float:
    if pair_metadata_json is None or not pair_metadata_json.exists():
        return default
    data = json.loads(pair_metadata_json.read_text(encoding="utf-8"))
    raster = data.get("raster", {})
    value = raster.get("pixel_size_m", default)
    return float(value)


def build_terrain_lite(
    disparity_npy: Path,
    output_root: Path,
    pair_metadata_json: Path | None = None,
    pixel_size_m: float = 1.0,
    invalid_cost: float = 1.0,
) -> dict[str, object]:
    disparity_npy = disparity_npy.resolve()
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    disparity = np.load(disparity_npy)
    pixel_size = _pixel_size_from_metadata(pair_metadata_json, pixel_size_m)

    valid_mask = disparity > 0.0
    depth = disparity_to_relative_depth(disparity)

    grad_y, grad_x = np.gradient(depth, pixel_size)
    slope = np.sqrt((grad_x**2) + (grad_y**2)).astype(np.float32)
    slope[~valid_mask] = 0.0

    cost = np.full(depth.shape, invalid_cost, dtype=np.float32)
    if np.any(valid_mask):
        valid_slopes = slope[valid_mask]
        smin = float(np.min(valid_slopes))
        smax = float(np.max(valid_slopes))
        denom = max(smax - smin, 1e-6)
        normalized = np.zeros(depth.shape, dtype=np.float32)
        normalized[valid_mask] = (slope[valid_mask] - smin) / denom
        cost[valid_mask] = normalized[valid_mask]

    # Fill small holes in the mask to ensure better connectivity for pathfinding
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    valid_mask_closed = cv2.morphologyEx(valid_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    
    valid_mask_u8 = (valid_mask_closed.astype(np.uint8)) * 255
    depth_preview = _preview_image(depth, valid_mask_closed)
    slope_preview = _preview_image(slope, valid_mask_closed)
    cost_preview = _preview_image(cost, np.ones(cost.shape, dtype=bool))

    depth_npy = output_root / "depth.npy"
    slope_npy = output_root / "slope.npy"
    cost_npy = output_root / "cost.npy"
    mask_png = output_root / "valid_mask.png"
    depth_png = output_root / "depth_preview.png"
    slope_png = output_root / "slope_preview.png"
    cost_png = output_root / "cost_preview.png"

    np.save(depth_npy, depth)
    np.save(slope_npy, slope)
    np.save(cost_npy, cost)
    cv2.imwrite(str(mask_png), valid_mask_u8)
    cv2.imwrite(str(depth_png), depth_preview)
    cv2.imwrite(str(slope_png), slope_preview)
    cv2.imwrite(str(cost_png), cost_preview)

    summary = {
        "disparity_npy": str(disparity_npy),
        "output_root": str(output_root),
        "pair_metadata_json": str(pair_metadata_json.resolve()) if pair_metadata_json else "",
        "pixel_size_m": pixel_size,
        "valid_coverage": float(np.mean(valid_mask_closed)),
        "mean_depth": float(np.mean(depth[valid_mask_closed])) if np.any(valid_mask_closed) else 0.0,
        "mean_slope": float(np.mean(slope[valid_mask_closed])) if np.any(valid_mask_closed) else 0.0,
        "invalid_cost": invalid_cost,
        "depth_npy": str(depth_npy),
        "slope_npy": str(slope_npy),
        "cost_npy": str(cost_npy),
        "valid_mask_png": str(mask_png),
        "depth_preview_png": str(depth_png),
        "slope_preview_png": str(slope_png),
        "cost_preview_png": str(cost_png),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
