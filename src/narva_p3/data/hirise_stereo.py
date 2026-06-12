from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.request import urlopen

from tqdm import tqdm


DEFAULT_HIRISE_STEREO_PAIR_URL = "https://uahirise.org/stereo/Stereo_Pair_List.csv"
REQUIRED_STEREO_PAIR_FIELDS = (
    "LEFT_OBSERVATION_ID",
    "RIGHT_OBSERVATION_ID",
    "STEREO_CONVERGENCE_ANGLE",
    "LATITUDE",
    "LONGITUDE",
)


def fetch_hirise_stereo_pair_catalog(
    output_path: Path,
    source_url: str = DEFAULT_HIRISE_STEREO_PAIR_URL,
) -> dict[str, object]:
    with urlopen(source_url) as response:
        total_size = int(response.info().get("Content-Length", 0))
        chunk_size = 1024 * 64
        chunks = []
        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc=f"fetching {output_path.name}",
        ) as pbar:
            while chunk := response.read(chunk_size):
                chunks.append(chunk)
                pbar.update(len(chunk))
        raw_text = b"".join(chunks).decode("utf-8-sig")

    rows = list(csv.DictReader(raw_text.splitlines()))
    if not rows:
        raise ValueError(f"no stereo pairs found in source: {source_url}")

    fieldnames = tuple(rows[0].keys())
    missing = [name for name in REQUIRED_STEREO_PAIR_FIELDS if name not in fieldnames]
    if missing:
        raise ValueError(f"stereo pair catalog missing required fields: {', '.join(missing)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "source_url": source_url,
        "output_path": str(output_path.resolve()),
        "rows": len(rows),
        "fieldnames": list(fieldnames),
    }


def update_manifest_with_hirise_stereo_catalog(
    manifest_path: Path,
    dataset_id: str,
    stereo_catalog_path: Path,
    source_url: str = DEFAULT_HIRISE_STEREO_PAIR_URL,
) -> dict[str, object]:
    if not manifest_path.exists():
        raise ValueError(f"manifest not found: {manifest_path}")
    if not stereo_catalog_path.exists():
        raise ValueError(f"stereo catalog not found: {stereo_catalog_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets = manifest.get("datasets", [])
    repo_root = manifest_path.resolve().parent.parent

    stereo_catalog_value: str
    try:
        stereo_catalog_value = str(stereo_catalog_path.resolve().relative_to(repo_root))
    except ValueError:
        stereo_catalog_value = str(stereo_catalog_path.resolve())

    for dataset in datasets:
        if dataset.get("id") != dataset_id:
            continue

        dataset["stereo"] = {
            "provider": "hirise_official",
            "pair_catalog_url": source_url,
            "pair_catalog_file": stereo_catalog_value,
            "left_observation_id_field": "LEFT_OBSERVATION_ID",
            "right_observation_id_field": "RIGHT_OBSERVATION_ID",
            "stereo_convergence_angle_field": "STEREO_CONVERGENCE_ANGLE",
            "latitude_field": "LATITUDE",
            "longitude_field": "LONGITUDE",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "dataset_id": dataset_id,
            "manifest_path": str(manifest_path.resolve()),
            "pair_catalog_file": stereo_catalog_value,
            "pair_catalog_url": source_url,
        }

    raise ValueError(f"dataset id not found in manifest: {dataset_id}")
