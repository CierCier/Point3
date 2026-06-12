from __future__ import annotations

import csv
from pathlib import Path

from narva_p3.data.hirise_products import (
    fetch_hirise_observation_products,
    hirise_rdr_product_url,
)


def test_hirise_rdr_product_url_builds_expected_path() -> None:
    url = hirise_rdr_product_url(
        "ESP_048808_1000", "_RED.JP2", base_url="https://example.com/PDS/RDR/"
    )
    assert url == (
        "https://example.com/PDS/RDR/ESP/ORB_048800_048899/ESP_048808_1000/ESP_048808_1000_RED.JP2"
    )


def test_fetch_hirise_observation_products_downloads_selected_files(tmp_path: Path) -> None:
    candidates = tmp_path / "pairs.csv"
    with candidates.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["left_observation_id", "right_observation_id"])
        writer.writerow(["ESP_000001_0000", "ESP_000002_0000"])

    source_root = tmp_path / "source"
    left_dir = source_root / "ESP" / "ORB_000000_000099" / "ESP_000001_0000"
    right_dir = source_root / "ESP" / "ORB_000000_000099" / "ESP_000002_0000"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    (left_dir / "ESP_000001_0000_RED.JP2").write_text("left", encoding="utf-8")
    (left_dir / "ESP_000001_0000_RED.LBL").write_text("left lbl", encoding="utf-8")
    (right_dir / "ESP_000002_0000_RED.JP2").write_text("right", encoding="utf-8")
    (right_dir / "ESP_000002_0000_RED.LBL").write_text("right lbl", encoding="utf-8")

    output_root = tmp_path / "out"
    summary = fetch_hirise_observation_products(
        candidates_csv=candidates,
        output_root=output_root,
        base_url=source_root.resolve().as_uri() + "/",
    )

    assert summary["pairs_considered"] == 1
    assert summary["observations_selected"] == 2
    assert summary["downloaded_files"] == 4
    assert (output_root / "ESP_000001_0000_RED.JP2").read_text(encoding="utf-8") == "left"
    assert (output_root / "ESP_000002_0000_RED.LBL").read_text(encoding="utf-8") == "right lbl"
