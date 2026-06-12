from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


def _load_pairs(pairs_csv: Path) -> list[dict[str, str]]:
    if not pairs_csv.exists():
        raise ValueError(f"pairs file not found: {pairs_csv}")
    with pairs_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pair_image_paths(pair: dict[str, str]) -> tuple[Path, Path] | None:
    prep_status = pair.get("prep_status", "").strip()
    if prep_status and prep_status != "ok":
        return None

    left_value = (
        pair.get("prepared_left_path", "").strip() or pair.get("left_image_path", "").strip()
    )
    right_value = (
        pair.get("prepared_right_path", "").strip() or pair.get("right_image_path", "").strip()
    )
    if not left_value or not right_value:
        return None
    return Path(left_value), Path(right_value)


def _compute_disparity(left_path: Path, right_path: Path) -> np.ndarray:
    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None:
        raise ValueError(f"unable to read left image: {left_path}")
    if right is None:
        raise ValueError(f"unable to read right image: {right_path}")
    if left.shape != right.shape:
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)

    matcher = cv2.StereoSGBM_create(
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
    disp_raw = matcher.compute(left, right).astype(np.float32)
    return disp_raw / 16.0


def _disparity_stats(disp: np.ndarray) -> dict[str, float]:
    valid = disp > 0.0
    coverage = float(np.mean(valid))
    invalid = 1.0 - coverage
    if not np.any(valid):
        return {
            "valid_coverage": coverage,
            "invalid_ratio": invalid,
            "disp_min": 0.0,
            "disp_max": 0.0,
            "disp_mean": 0.0,
        }

    v = disp[valid]
    return {
        "valid_coverage": coverage,
        "invalid_ratio": invalid,
        "disp_min": float(np.min(v)),
        "disp_max": float(np.max(v)),
        "disp_mean": float(np.mean(v)),
    }


def _write_preview(disp: np.ndarray, preview_path: Path) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    valid = disp > 0.0
    if np.any(valid):
        v = disp[valid]
        dmin = float(np.min(v))
        dmax = float(np.max(v))
        denom = max(dmax - dmin, 1e-6)
        norm = np.clip((disp - dmin) / denom, 0.0, 1.0)
    else:
        norm = np.zeros_like(disp, dtype=np.float32)
    img = (norm * 255.0).astype(np.uint8)
    cv2.imwrite(str(preview_path), img)


def run_stereo_baseline(
    pairs_csv: Path,
    output_root: Path,
    limit: int | None = None,
) -> dict[str, object]:
    pairs_csv = pairs_csv.resolve()
    output_root = output_root.resolve()
    pairs = _load_pairs(pairs_csv)
    if limit is not None and limit > 0:
        pairs = pairs[:limit]

    disp_dir = output_root / "disparity"
    preview_dir = output_root / "preview"
    output_root.mkdir(parents=True, exist_ok=True)
    disp_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    valid_coverages: list[float] = []
    invalid_ratios: list[float] = []
    skipped_pairs = 0
    for pair in pairs:
        pair_id = pair["pair_id"]
        paths = _pair_image_paths(pair)
        if paths is None:
            skipped_pairs += 1
            continue

        left, right = paths
        if not left.exists() or not right.exists():
            skipped_pairs += 1
            continue
        disp = _compute_disparity(left, right)
        stats = _disparity_stats(disp)

        npy_path = disp_dir / f"{pair_id}.npy"
        preview_path = preview_dir / f"{pair_id}.png"
        np.save(npy_path, disp)
        _write_preview(disp, preview_path)

        row = {
            "pair_id": pair_id,
            "class_name": pair.get("class_name", ""),
            "left_image_path": str(left),
            "right_image_path": str(right),
            "disparity_npy": str(npy_path.resolve()),
            "preview_png": str(preview_path.resolve()),
            **stats,
        }
        rows.append(row)
        valid_coverages.append(stats["valid_coverage"])
        invalid_ratios.append(stats["invalid_ratio"])

    summary_csv = output_root / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "class_name",
                "left_image_path",
                "right_image_path",
                "disparity_npy",
                "preview_png",
                "valid_coverage",
                "invalid_ratio",
                "disp_min",
                "disp_max",
                "disp_mean",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    aggregate = {
        "pairs_processed": len(rows),
        "pairs_skipped": skipped_pairs,
        "source_pairs_csv": str(pairs_csv),
        "output_root": str(output_root),
        "mean_valid_coverage": float(np.mean(valid_coverages)) if valid_coverages else 0.0,
        "mean_invalid_ratio": float(np.mean(invalid_ratios)) if invalid_ratios else 0.0,
    }
    (output_root / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate
