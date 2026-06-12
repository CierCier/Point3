from __future__ import annotations

import csv
import json
from pathlib import Path

from narva_p3.data.preprocess import preprocess_hirise_index


def test_preprocess_hirise_index_filters_missing(tmp_path: Path) -> None:
    index_path = tmp_path / "hirise_index.csv"
    index_path.write_text(
        "\n".join(
            [
                "dataset_id,body,filename,class_id,class_name,image_path,image_exists",
                "hirise_map_proj_v3,mars,img1.jpg,1,crater,/tmp/img1.jpg,1",
                "hirise_map_proj_v3,mars,img2.jpg,2,dark dune,/tmp/img2.jpg,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    output_manifest = tmp_path / "processed" / "hirise_manifest.csv"
    output_summary = tmp_path / "processed" / "hirise_manifest_summary.json"
    summary = preprocess_hirise_index(
        index_path=index_path,
        output_manifest_path=output_manifest,
        output_summary_path=output_summary,
        drop_missing=True,
    )

    assert summary["total_rows"] == 2
    assert summary["kept_rows"] == 1
    assert summary["dropped_missing"] == 1
    assert output_manifest.exists()
    assert output_summary.exists()

    with output_manifest.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "img1"
    assert rows[0]["class_name"] == "crater"

    parsed = json.loads(output_summary.read_text(encoding="utf-8"))
    assert parsed["class_distribution"] == {"crater": 1}


def test_preprocess_hirise_index_keeps_missing_when_requested(tmp_path: Path) -> None:
    index_path = tmp_path / "hirise_index.csv"
    index_path.write_text(
        "\n".join(
            [
                "dataset_id,body,filename,class_id,class_name,image_path,image_exists",
                "hirise_map_proj_v3,mars,img1.jpg,1,crater,/tmp/img1.jpg,1",
                "hirise_map_proj_v3,mars,img2.jpg,2,dark dune,/tmp/img2.jpg,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    output_manifest = tmp_path / "processed" / "hirise_manifest.csv"
    output_summary = tmp_path / "processed" / "hirise_manifest_summary.json"
    summary = preprocess_hirise_index(
        index_path=index_path,
        output_manifest_path=output_manifest,
        output_summary_path=output_summary,
        drop_missing=False,
    )

    assert summary["kept_rows"] == 2
    parsed = json.loads(output_summary.read_text(encoding="utf-8"))
    assert parsed["class_distribution"] == {"crater": 1, "dark_dune": 1}
