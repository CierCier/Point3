from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest

from narva_p3.planning.astar import plan_astar_on_terrain


def test_plan_astar_on_terrain_writes_path_outputs(tmp_path: Path) -> None:
    output_root = tmp_path / "terrain"
    output_root.mkdir(parents=True, exist_ok=True)

    cost = np.array(
        [
            [1.0, 0.1, 0.2, 0.3],
            [1.0, 0.1, 0.1, 0.2],
            [1.0, 1.0, 0.1, 0.2],
            [1.0, 1.0, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    cost_path = output_root / "cost.npy"
    np.save(cost_path, cost)

    valid_mask = np.array(
        [
            [0, 255, 255, 255],
            [0, 255, 255, 255],
            [0, 0, 255, 255],
            [0, 0, 255, 255],
        ],
        dtype=np.uint8,
    )
    mask_path = output_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), valid_mask)

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "cost_npy": str(cost_path),
                "valid_mask_png": str(mask_path),
            }
        ),
        encoding="utf-8",
    )

    plan_root = tmp_path / "plan"
    summary = plan_astar_on_terrain(
        terrain_summary_json=summary_path,
        output_root=plan_root,
        start=(0, 0),
        goal=(3, 3),
        snap_to_valid=True,
    )

    assert cast(int, summary["path_points"]) > 0
    assert Path(str(summary["path_npy"])).exists()
    assert Path(str(summary["path_preview_png"])).exists()
    assert summary["resolved_start"] == [0, 0]
    assert summary["resolved_goal"] == [3, 3]


def test_plan_astar_bridges_small_disconnected_regions(tmp_path: Path) -> None:
    output_root = tmp_path / "terrain"
    output_root.mkdir(parents=True, exist_ok=True)

    cost = np.zeros((5, 5), dtype=np.float32)
    cost_path = output_root / "cost.npy"
    np.save(cost_path, cost)

    valid_mask = np.array(
        [
            [255, 255, 0, 0, 0],
            [255, 255, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 255, 255],
            [0, 0, 0, 255, 255],
        ],
        dtype=np.uint8,
    )
    mask_path = output_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), valid_mask)

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps({"cost_npy": str(cost_path), "valid_mask_png": str(mask_path)}),
        encoding="utf-8",
    )

    plan_root = tmp_path / "plan"
    summary = plan_astar_on_terrain(
        terrain_summary_json=summary_path,
        output_root=plan_root,
        start=(0, 0),
        goal=(4, 4),
        snap_to_valid=True,
        bridge_gap_distance=2.0,
    )

    assert cast(int, summary["path_points"]) > 0
    assert summary["resolved_start"] == [0, 0]
    assert summary["resolved_goal"] == [4, 4]
    assert summary["bridge_gap_distance"] == 2.0


def test_plan_astar_rejects_snap_beyond_max_distance(tmp_path: Path) -> None:
    output_root = tmp_path / "terrain"
    output_root.mkdir(parents=True, exist_ok=True)

    cost = np.zeros((6, 6), dtype=np.float32)
    cost_path = output_root / "cost.npy"
    np.save(cost_path, cost)

    valid_mask = np.zeros((6, 6), dtype=np.uint8)
    valid_mask[5, 5] = 255
    mask_path = output_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), valid_mask)

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps({"cost_npy": str(cost_path), "valid_mask_png": str(mask_path)}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="within 2.0 cells"):
        plan_astar_on_terrain(
            terrain_summary_json=summary_path,
            output_root=tmp_path / "plan",
            start=(0, 0),
            goal=(5, 5),
            snap_to_valid=True,
            max_snap_distance=2.0,
            bridge_gap_distance=2.0,
        )


def test_plan_astar_rejects_regions_beyond_bridge_distance(tmp_path: Path) -> None:
    output_root = tmp_path / "terrain"
    output_root.mkdir(parents=True, exist_ok=True)

    cost = np.zeros((40, 40), dtype=np.float32)
    cost_path = output_root / "cost.npy"
    np.save(cost_path, cost)

    valid_mask = np.zeros((40, 40), dtype=np.uint8)
    valid_mask[1:3, 1:3] = 255
    valid_mask[35:37, 35:37] = 255
    mask_path = output_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), valid_mask)

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps({"cost_npy": str(cost_path), "valid_mask_png": str(mask_path)}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no path found"):
        plan_astar_on_terrain(
            terrain_summary_json=summary_path,
            output_root=tmp_path / "plan_far",
            start=(1, 1),
            goal=(36, 36),
            snap_to_valid=True,
            bridge_gap_distance=4.0,
        )
