from __future__ import annotations

import csv
import json
from pathlib import Path


REQUIRED_HIRISE_FIELDS = (
    "id",
    "images_dir",
    "labels_file",
    "landmarks_file",
    "metadata",
)


def load_manifest(manifest_path: Path) -> dict:
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_dataset(manifest: dict, dataset_id: str) -> dict:
    for dataset in manifest.get("datasets", []):
        if dataset.get("id") == dataset_id:
            return dataset
    raise ValueError(f"dataset id not found in manifest: {dataset_id}")


def _resolve_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path


def resolve_required_paths(dataset: dict, repo_root: Path) -> dict[str, Path]:
    missing_fields = [name for name in REQUIRED_HIRISE_FIELDS if not dataset.get(name)]
    if missing_fields:
        raise ValueError(f"dataset is missing required fields: {', '.join(missing_fields)}")

    resolved: dict[str, Path] = {}
    for field in ("images_dir", "labels_file", "landmarks_file", "metadata"):
        resolved[field] = _resolve_path(repo_root, dataset[field])

    missing_paths = [str(path) for path in resolved.values() if not path.exists()]
    if missing_paths:
        raise ValueError(f"required dataset paths do not exist: {', '.join(missing_paths)}")

    if not resolved["images_dir"].is_dir():
        raise ValueError(f"images_dir is not a directory: {resolved['images_dir']}")
    return resolved


def load_class_map(class_map_file: Path) -> dict[int, str]:
    class_map: dict[int, str] = {}
    with class_map_file.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 2:
                continue
            class_id = int(row[0].strip())
            class_name = row[1].strip()
            class_map[class_id] = class_name
    return class_map


def build_hirise_index(manifest_path: Path, dataset_id: str, output_path: Path) -> dict[str, int]:
    repo_root = manifest_path.resolve().parent.parent
    manifest = load_manifest(manifest_path)
    dataset = get_dataset(manifest, dataset_id)
    paths = resolve_required_paths(dataset, repo_root=repo_root)
    class_map = load_class_map(paths["landmarks_file"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    missing_images = 0

    with (
        paths["labels_file"].open("r", encoding="utf-8") as labels_f,
        output_path.open("w", encoding="utf-8", newline="") as out_f,
    ):
        writer = csv.writer(out_f)
        writer.writerow(
            [
                "dataset_id",
                "body",
                "filename",
                "class_id",
                "class_name",
                "image_path",
                "image_exists",
            ]
        )
        for line_number, raw_line in enumerate(labels_f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"invalid labels format at line {line_number} in {paths['labels_file']}"
                )

            filename = parts[0]
            class_id = int(parts[1])
            image_path = paths["images_dir"] / filename
            image_exists = image_path.is_file()
            if not image_exists:
                missing_images += 1

            writer.writerow(
                [
                    dataset["id"],
                    dataset.get("body", ""),
                    filename,
                    class_id,
                    class_map.get(class_id, "unknown"),
                    str(image_path),
                    int(image_exists),
                ]
            )
            total_rows += 1

    return {
        "rows": total_rows,
        "missing_images": missing_images,
    }
