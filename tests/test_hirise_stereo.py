from __future__ import annotations

import json
from pathlib import Path

from narva_p3.data.hirise_stereo import (
    fetch_hirise_stereo_pair_catalog,
    update_manifest_with_hirise_stereo_catalog,
)


def test_fetch_hirise_stereo_pair_catalog_writes_csv(tmp_path: Path) -> None:
    source = tmp_path / "Stereo_Pair_List.csv"
    source.write_text(
        "LEFT_OBSERVATION_ID,RIGHT_OBSERVATION_ID,STEREO_CONVERGENCE_ANGLE,LATITUDE,LONGITUDE\n"
        "ESP_000001_0000,ESP_000002_0000,15.5,-1.2,23.4\n",
        encoding="utf-8",
    )

    output = tmp_path / "out" / "pairs.csv"
    summary = fetch_hirise_stereo_pair_catalog(output, source.as_uri())

    assert summary["rows"] == 1
    assert output.exists()
    text = output.read_text(encoding="utf-8")
    assert "LEFT_OBSERVATION_ID" in text
    assert "ESP_000001_0000" in text


def test_update_manifest_with_hirise_stereo_catalog_updates_dataset(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "id": "hirise_map_proj_v3",
                        "body": "mars",
                        "images_dir": "data/raw/demo/map-proj-v3",
                        "labels_file": "data/raw/demo/labels.txt",
                        "landmarks_file": "data/raw/demo/classmap.csv",
                        "metadata": "data/raw/demo/README.txt",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    stereo_catalog = tmp_path / "data" / "external" / "hirise" / "Stereo_Pair_List.csv"
    stereo_catalog.parent.mkdir(parents=True, exist_ok=True)
    stereo_catalog.write_text("header\nvalue\n", encoding="utf-8")

    summary = update_manifest_with_hirise_stereo_catalog(
        manifest_path=manifest_path,
        dataset_id="hirise_map_proj_v3",
        stereo_catalog_path=stereo_catalog,
    )

    assert summary["dataset_id"] == "hirise_map_proj_v3"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stereo = manifest["datasets"][0]["stereo"]
    assert stereo["provider"] == "hirise_official"
    assert stereo["pair_catalog_file"] == "data/external/hirise/Stereo_Pair_List.csv"
    assert stereo["left_observation_id_field"] == "LEFT_OBSERVATION_ID"
