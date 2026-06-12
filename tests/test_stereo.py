from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin

from narva_p3.stereo.depth import disparity_to_relative_depth
from narva_p3.stereo.disparity import run_stereo_baseline
from narva_p3.stereo.prepare import prepare_official_stereo_pairs
from narva_p3.stereo.select import (
    build_official_hirise_stereo_candidates,
    build_proxy_stereo_candidates,
)


def _write_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "dataset_id", "body", "image_path", "class_id", "class_name"])
        writer.writerow(["A-0001", "hirise", "mars", "/tmp/A-0001.jpg", 0, "other"])
        writer.writerow(["A-0001-r90", "hirise", "mars", "/tmp/A-0001-r90.jpg", 0, "other"])
        writer.writerow(["B-0001", "hirise", "mars", "/tmp/B-0001.jpg", 1, "crater"])
        writer.writerow(["B-0001-fh", "hirise", "mars", "/tmp/B-0001-fh.jpg", 1, "crater"])


def test_build_proxy_stereo_candidates_writes_pairs(tmp_path: Path) -> None:
    manifest = tmp_path / "hirise_manifest.csv"
    output = tmp_path / "pairs.csv"
    _write_manifest(manifest)

    summary = build_proxy_stereo_candidates(manifest, output)
    assert summary["rows_in_manifest"] == 4
    assert summary["candidates"] == 2

    with output.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["proxy_pair"] == "1"
    assert rows[0]["left_image_path"].endswith(".jpg")
    assert rows[0]["right_image_path"].endswith(".jpg")


def test_build_official_hirise_stereo_candidates_writes_real_pairs(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    stereo_catalog = tmp_path / "data" / "external" / "hirise" / "Stereo_Pair_List.csv"
    stereo_catalog.parent.mkdir(parents=True, exist_ok=True)
    stereo_catalog.write_text(
        "LEFT_OBSERVATION_ID,RIGHT_OBSERVATION_ID,STEREO_CONVERGENCE_ANGLE,LATITUDE,LONGITUDE\n"
        "ESP_000001_0000,ESP_000002_0000,15.5,-1.2,23.4\n",
        encoding="utf-8",
    )

    manifest_path.write_text(
        (
            '{"datasets": ['
            '{"id": "hirise_map_proj_v3", '
            '"stereo": {'
            '"pair_catalog_file": "data/external/hirise/Stereo_Pair_List.csv", '
            '"left_observation_id_field": "LEFT_OBSERVATION_ID", '
            '"right_observation_id_field": "RIGHT_OBSERVATION_ID", '
            '"stereo_convergence_angle_field": "STEREO_CONVERGENCE_ANGLE", '
            '"latitude_field": "LATITUDE", '
            '"longitude_field": "LONGITUDE"'
            "}}]}"
        ),
        encoding="utf-8",
    )

    observations_root = tmp_path / "data" / "raw" / "hirise-official"
    observations_root.mkdir(parents=True, exist_ok=True)
    (observations_root / "ESP_000001_0000_RED.JP2").write_text("left", encoding="utf-8")
    (observations_root / "ESP_000002_0000_RED.JP2").write_text("right", encoding="utf-8")
    (observations_root / "ESP_000001_0000_RED.LBL").write_text("left lbl", encoding="utf-8")
    (observations_root / "ESP_000002_0000_RED.LBL").write_text("right lbl", encoding="utf-8")

    output = tmp_path / "pairs.csv"
    summary = build_official_hirise_stereo_candidates(
        manifest_path=manifest_path,
        dataset_id="hirise_map_proj_v3",
        output_path=output,
        observations_root=observations_root,
    )

    assert summary["candidates"] == 1
    assert summary["pairs_with_local_images"] == 1

    with output.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["left_observation_id"] == "ESP_000001_0000"
    assert rows[0]["right_observation_id"] == "ESP_000002_0000"
    assert rows[0]["official_pair"] == "1"
    assert rows[0]["left_image_exists"] == "1"
    assert rows[0]["right_image_exists"] == "1"
    assert rows[0]["left_label_exists"] == "1"
    assert rows[0]["right_label_exists"] == "1"


def test_prepare_official_stereo_pairs_writes_prepared_artifacts(tmp_path: Path) -> None:
    left_path = tmp_path / "ESP_000001_0000_RED.tif"
    right_path = tmp_path / "ESP_000002_0000_RED.tif"

    left_data = np.arange(64, dtype=np.uint16).reshape(8, 8) + 100
    right_data = np.arange(64, dtype=np.uint16).reshape(8, 8) + 120

    profile = {
        "driver": "GTiff",
        "height": 8,
        "width": 8,
        "count": 1,
        "dtype": "uint16",
        "crs": "EPSG:4326",
        "transform": from_origin(0, 8, 1, 1),
    }
    with rasterio.open(left_path, "w", **profile) as ds:
        ds.write(left_data, 1)

    profile["transform"] = from_origin(2, 8, 1, 1)
    with rasterio.open(right_path, "w", **profile) as ds:
        ds.write(right_data, 1)

    pairs_csv = tmp_path / "official_pairs.csv"
    with pairs_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pair_id",
                "dataset_id",
                "left_observation_id",
                "right_observation_id",
                "stereo_convergence_angle",
                "latitude",
                "longitude",
                "left_image_path",
                "right_image_path",
                "left_label_path",
                "right_label_path",
                "left_image_exists",
                "right_image_exists",
                "left_label_exists",
                "right_label_exists",
                "official_pair",
            ]
        )
        writer.writerow(
            [
                "demo_pair",
                "hirise_map_proj_v3",
                "ESP_000001_0000",
                "ESP_000002_0000",
                "15.5",
                "-1.2",
                "23.4",
                str(left_path),
                str(right_path),
                "",
                "",
                1,
                1,
                0,
                0,
                1,
            ]
        )

    output_root = tmp_path / "prepared"
    summary = prepare_official_stereo_pairs(pairs_csv, output_root, target_size=4)

    assert summary["pairs_prepared"] == 1

    with (output_root / "pairs.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["prep_status"] == "ok"
    prepared_left = Path(rows[0]["prepared_left_path"])
    prepared_left_texture = Path(rows[0]["prepared_left_texture_path"])
    prepared_right = Path(rows[0]["prepared_right_path"])
    prepared_mask = Path(rows[0]["prepared_mask_path"])
    assert prepared_left.exists()
    assert prepared_left_texture.exists()
    assert prepared_right.exists()
    assert prepared_mask.exists()

    left_img = cv2.imread(str(prepared_left), cv2.IMREAD_GRAYSCALE)
    left_texture_img = cv2.imread(str(prepared_left_texture), cv2.IMREAD_GRAYSCALE)
    mask_img = cv2.imread(str(prepared_mask), cv2.IMREAD_GRAYSCALE)
    assert left_img is not None
    assert left_texture_img is not None
    assert mask_img is not None
    assert max(left_img.shape) <= 4
    assert max(left_texture_img.shape) <= 4
    assert int(mask_img.max()) == 255


def test_disparity_to_relative_depth_basic() -> None:
    disp = np.array([[0.0, 2.0], [4.0, -1.0]], dtype=np.float32)
    depth = disparity_to_relative_depth(disp)
    assert depth.shape == disp.shape
    assert float(depth[0, 0]) == 0.0
    assert float(depth[0, 1]) > 0.0
    assert float(depth[1, 0]) > 0.0


def test_run_stereo_baseline_writes_absolute_artifact_paths(tmp_path: Path) -> None:
    left = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    right = np.roll(left, 4, axis=1)

    left_path = tmp_path / "left.png"
    right_path = tmp_path / "right.png"
    assert cv2.imwrite(str(left_path), left)
    assert cv2.imwrite(str(right_path), right)

    pairs_csv = tmp_path / "pairs.csv"
    with pairs_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pair_id",
                "group_key",
                "left_sample_id",
                "right_sample_id",
                "left_variant",
                "right_variant",
                "left_image_path",
                "right_image_path",
                "class_name",
                "proxy_pair",
            ]
        )
        writer.writerow(
            [
                "demo_pair",
                "demo_group",
                "left",
                "right",
                "orig",
                "r90",
                str(left_path),
                str(right_path),
                "other",
                1,
            ]
        )

    output_root = tmp_path / "stereo_output"
    run_stereo_baseline(pairs_csv, output_root)

    with (output_root / "summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert Path(rows[0]["disparity_npy"]).is_absolute()
    assert Path(rows[0]["preview_png"]).is_absolute()
