from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


REQUIRED_MANIFEST_COLUMNS = (
    "sample_id",
    "dataset_id",
    "body",
    "image_path",
    "class_id",
    "class_name",
)


def load_processed_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise ValueError(f"processed manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        if not rows:
            return []
        fields = rows[0].keys()
        missing = [name for name in REQUIRED_MANIFEST_COLUMNS if name not in fields]
        if missing:
            raise ValueError(f"processed manifest missing required columns: {', '.join(missing)}")
    return rows


def stratified_split(
    rows: list[dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["class_name"]].append(row)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for class_rows in grouped.values():
        rng.shuffle(class_rows)
        n = len(class_rows)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        # Ensure at least one test sample when a class has >= 3 items.
        if n >= 3 and n_test == 0:
            n_test = 1
            if n_train > n_val:
                n_train -= 1
            else:
                n_val = max(0, n_val - 1)

        splits["train"].extend(class_rows[:n_train])
        splits["val"].extend(class_rows[n_train : n_train + n_val])
        splits["test"].extend(class_rows[n_train + n_val : n_train + n_val + n_test])

    return splits


def _export_image(src: Path, dst: Path, image_size: int, copy_only: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_only:
        shutil.copy2(src, dst)
        return

    # Lazy import to avoid requiring OpenCV for pure split tests.
    import cv2

    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to read image: {src}")

    if image_size > 0:
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    ok = cv2.imwrite(str(dst), image)
    if not ok:
        raise ValueError(f"unable to write image: {dst}")


def prepare_hirise_dataset(
    manifest_path: Path,
    output_root: Path,
    image_size: int = 227,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    limit: int | None = None,
    copy_only: bool = False,
) -> dict[str, object]:
    rows = load_processed_manifest(manifest_path)
    if limit is not None and limit > 0:
        rows = rows[:limit]

    for row in rows:
        if not Path(row["image_path"]).is_file():
            raise ValueError(f"missing source image in manifest: {row['image_path']}")

    splits = stratified_split(rows, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    output_root.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    split_class_counts: dict[str, dict[str, int]] = {}
    exported_images = 0

    for split, split_rows in splits.items():
        split_counts[split] = len(split_rows)
        split_class_counts[split] = {}
        manifest_out = output_root / f"{split}.csv"
        with manifest_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "sample_id",
                    "dataset_id",
                    "body",
                    "class_id",
                    "class_name",
                    "split",
                    "source_image_path",
                    "prepared_image_path",
                ]
            )

            for row in split_rows:
                sample_id = row["sample_id"]
                class_name = row["class_name"]
                source_path = Path(row["image_path"])
                prepared_path = output_root / "images" / split / class_name / f"{sample_id}.jpg"

                _export_image(source_path, prepared_path, image_size=image_size, copy_only=copy_only)
                exported_images += 1

                writer.writerow(
                    [
                        sample_id,
                        row["dataset_id"],
                        row["body"],
                        int(row["class_id"]),
                        class_name,
                        split,
                        str(source_path),
                        str(prepared_path),
                    ]
                )
                split_class_counts[split][class_name] = split_class_counts[split].get(class_name, 0) + 1

    summary: dict[str, object] = {
        "source_manifest": str(manifest_path),
        "output_root": str(output_root),
        "total_rows": len(rows),
        "exported_images": exported_images,
        "image_size": image_size,
        "copy_only": copy_only,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "seed": seed,
        "limit": limit,
        "split_counts": split_counts,
        "split_class_counts": split_class_counts,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
