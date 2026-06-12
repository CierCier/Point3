from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from narva_p3.terrain.lite import build_terrain_lite


def test_build_terrain_lite_writes_expected_outputs(tmp_path: Path) -> None:
    disparity = np.array([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]], dtype=np.float32)
    disparity_path = tmp_path / "disp.npy"
    np.save(disparity_path, disparity)

    metadata_path = tmp_path / "pair.json"
    metadata_path.write_text(json.dumps({"raster": {"pixel_size_m": 0.5}}), encoding="utf-8")

    output_root = tmp_path / "terrain"
    summary = build_terrain_lite(disparity_path, output_root, metadata_path)

    assert summary["pixel_size_m"] == 0.5
    assert Path(summary["depth_npy"]).exists()
    assert Path(summary["slope_npy"]).exists()
    assert Path(summary["cost_npy"]).exists()

    cost = np.load(summary["cost_npy"])
    assert cost.shape == disparity.shape
    assert float(cost[0, 0]) == 1.0

    mask = cv2.imread(summary["valid_mask_png"], cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    assert int(mask[0, 0]) == 0
    assert int(mask[0, 1]) == 255
