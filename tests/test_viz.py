from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from narva_p3.viz.terrain_viewer import (
    _compute_path_mask,
    _full_to_grid_point,
    _grid_to_full_point,
    _nearest_valid_cell,
    load_terrain_render_data,
)


def test_load_terrain_render_data_returns_height_texture_and_cost(tmp_path: Path) -> None:
    terrain_root = tmp_path / "terrain"
    terrain_root.mkdir(parents=True, exist_ok=True)

    depth = np.array(
        [
            [0.0, 0.2, 0.4, 0.0],
            [0.0, 0.3, 0.5, 0.0],
            [0.0, 0.1, 0.6, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    cost = np.array(
        [
            [1.0, 0.1, 0.2, 1.0],
            [1.0, 0.2, 0.3, 1.0],
            [1.0, 0.3, 0.4, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    depth_path = terrain_root / "depth.npy"
    cost_path = terrain_root / "cost.npy"
    np.save(depth_path, depth)
    np.save(cost_path, cost)

    texture = np.array(
        [
            [20, 50, 80, 10],
            [30, 60, 90, 10],
            [40, 70, 100, 10],
            [10, 10, 10, 10],
        ],
        dtype=np.uint8,
    )
    texture_path = terrain_root / "prepared_left.png"
    assert cv2.imwrite(str(texture_path), texture)

    pair_metadata_path = terrain_root / "pair.json"
    pair_metadata_path.write_text(
        json.dumps({"output": {"prepared_left_path": str(texture_path)}}),
        encoding="utf-8",
    )

    mask = np.array(
        [
            [0, 255, 255, 0],
            [0, 255, 255, 0],
            [0, 255, 255, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    mask_path = terrain_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), mask)

    summary_path = terrain_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "depth_npy": str(depth_path),
                "cost_npy": str(cost_path),
                "valid_mask_png": str(mask_path),
                "pair_metadata_json": str(pair_metadata_path),
            }
        ),
        encoding="utf-8",
    )

    mesh = load_terrain_render_data(summary_path, sample_step=1, height_scale=10.0)

    height_map = mesh["height_map"]
    texture_rgb = mesh["texture_rgb"]
    cost_map = mesh["cost_map"]
    height_shape = mesh["height_shape"]
    full_shape = mesh["full_shape"]
    texture_shape = mesh["texture_shape"]
    valid_mask_small = mesh["valid_mask_small"]

    assert isinstance(height_map, np.ndarray)
    assert isinstance(texture_rgb, np.ndarray)
    assert isinstance(cost_map, np.ndarray)
    assert isinstance(height_shape, tuple)
    assert isinstance(full_shape, tuple)
    assert isinstance(texture_shape, tuple)
    assert isinstance(valid_mask_small, np.ndarray)
    assert height_map.shape == (32, 32)
    assert texture_rgb.shape == (128, 128, 3)
    assert cost_map.shape == (128, 128)
    assert valid_mask_small.shape == (32, 32)
    assert height_shape == (32, 32)
    assert full_shape == (4, 4)
    assert texture_shape == (128, 128)


def test_nearest_valid_cell_rejects_far_invalid_pick() -> None:
    valid_mask = np.zeros((8, 8), dtype=bool)
    valid_mask[6, 6] = True

    assert _nearest_valid_cell((0, 0), valid_mask, max_distance=2.0) is None
    assert _nearest_valid_cell((5, 5), valid_mask, max_distance=2.0) == (6, 6)


def test_compute_path_mask_marks_single_grid_cell_for_single_point() -> None:
    mask = _compute_path_mask([[7, 7]], full_h=16, full_w=16, grid_h=4, grid_w=4)

    assert int(np.count_nonzero(mask)) == 1
    point = _full_to_grid_point((7, 7), 16, 16, 4, 4)
    assert mask[point] == 255


def test_grid_point_mapping_round_trips_edges() -> None:
    full_point = (15, 10)
    grid_point = _full_to_grid_point(full_point, 16, 11, 4, 3)

    assert grid_point == (3, 2)
    assert _grid_to_full_point(grid_point, 16, 11, 4, 3) == full_point
