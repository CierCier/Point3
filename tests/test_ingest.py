from __future__ import annotations

import csv
import json
from pathlib import Path

from narva_p3.data.ingest import build_hirise_index


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_build_hirise_index_writes_expected_rows(tmp_path: Path) -> None:
    repo = tmp_path
    _write(repo / "data/raw/demo/map-proj-v3/img1.jpg", "x")
    _write(repo / "data/raw/demo/map-proj-v3/img2.jpg", "x")
    _write(repo / "data/raw/demo/labels.txt", "img1.jpg 1\nimg3.jpg 2\n")
    _write(repo / "data/raw/demo/classmap.csv", "1,crater\n2,dark dune\n")
    _write(repo / "data/raw/demo/README.txt", "demo")

    manifest = {
        "datasets": [
            {
                "id": "hirise_demo",
                "body": "mars",
                "images_dir": "data/raw/demo/map-proj-v3",
                "labels_file": "data/raw/demo/labels.txt",
                "landmarks_file": "data/raw/demo/classmap.csv",
                "metadata": "data/raw/demo/README.txt",
            }
        ]
    }
    manifest_path = repo / "data/manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_csv = repo / "data/interim/hirise_index.csv"
    summary = build_hirise_index(
        manifest_path=manifest_path,
        dataset_id="hirise_demo",
        output_path=out_csv,
    )

    assert summary == {"rows": 2, "missing_images": 1}
    assert out_csv.exists()

    with out_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["filename"] == "img1.jpg"
    assert rows[0]["class_name"] == "crater"
    assert rows[0]["image_exists"] == "1"
    assert rows[1]["filename"] == "img3.jpg"
    assert rows[1]["class_name"] == "dark dune"
    assert rows[1]["image_exists"] == "0"
