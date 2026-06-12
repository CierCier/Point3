from __future__ import annotations

import csv
import json
from pathlib import Path


REQUIRED_INDEX_COLUMNS = (
    "dataset_id",
    "body",
    "filename",
    "class_id",
    "class_name",
    "image_path",
    "image_exists",
)


def _normalize_class_name(name: str) -> str:
    return "_".join(name.strip().lower().split())


def preprocess_hirise_index(
    index_path: Path,
    output_manifest_path: Path,
    output_summary_path: Path,
    drop_missing: bool = True,
) -> dict[str, object]:
    if not index_path.exists():
        raise ValueError(f"index file not found: {index_path}")

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    kept_rows = 0
    dropped_missing = 0
    class_distribution: dict[str, int] = {}

    with index_path.open("r", encoding="utf-8") as in_f:
        reader = csv.DictReader(in_f)
        fieldnames = reader.fieldnames or []
        missing_columns = [name for name in REQUIRED_INDEX_COLUMNS if name not in fieldnames]
        if missing_columns:
            raise ValueError(f"index missing required columns: {', '.join(missing_columns)}")

        with output_manifest_path.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(
                [
                    "sample_id",
                    "dataset_id",
                    "body",
                    "image_path",
                    "class_id",
                    "class_name",
                ]
            )

            for row in reader:
                total_rows += 1
                image_exists = str(row["image_exists"]).strip() in {"1", "true", "True"}
                if drop_missing and not image_exists:
                    dropped_missing += 1
                    continue

                class_name = _normalize_class_name(row["class_name"])
                image_path = Path(row["image_path"])
                sample_id = image_path.stem

                writer.writerow(
                    [
                        sample_id,
                        row["dataset_id"],
                        row["body"],
                        row["image_path"],
                        int(row["class_id"]),
                        class_name,
                    ]
                )
                kept_rows += 1
                class_distribution[class_name] = class_distribution.get(class_name, 0) + 1

    summary: dict[str, object] = {
        "source_index": str(index_path),
        "output_manifest": str(output_manifest_path),
        "total_rows": total_rows,
        "kept_rows": kept_rows,
        "dropped_missing": dropped_missing,
        "drop_missing": drop_missing,
        "class_distribution": class_distribution,
    }
    output_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
