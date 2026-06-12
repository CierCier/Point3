from __future__ import annotations

import csv
import json
from pathlib import Path


AUGMENTATION_SUFFIXES = ("-r90", "-r180", "-r270", "-fh", "-fv", "-brt")
PAIR_PRIORITY = (
    ("orig", "r90"),
    ("orig", "r180"),
    ("orig", "fh"),
    ("orig", "fv"),
    ("orig", "brt"),
    ("r90", "r270"),
)


def _split_variant(stem: str) -> tuple[str, str]:
    for suffix in AUGMENTATION_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)], suffix[1:]
    return stem, "orig"


def _read_rows(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise ValueError(f"manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _resolve_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path


def _load_stereo_catalog_from_manifest(
    manifest_path: Path,
    dataset_id: str,
) -> tuple[dict[str, object], Path]:
    repo_root = manifest_path.resolve().parent.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for dataset in manifest.get("datasets", []):
        if dataset.get("id") != dataset_id:
            continue
        stereo = dataset.get("stereo")
        if not isinstance(stereo, dict):
            raise ValueError(f"dataset missing stereo configuration: {dataset_id}")
        catalog_file = stereo.get("pair_catalog_file")
        if not isinstance(catalog_file, str) or not catalog_file:
            raise ValueError(f"dataset missing stereo pair catalog file: {dataset_id}")
        return stereo, _resolve_path(repo_root, catalog_file)
    raise ValueError(f"dataset id not found in manifest: {dataset_id}")


def _observation_product_path(
    observations_root: Path | None,
    observation_id: str,
    product_suffix: str,
) -> tuple[str, int]:
    if observations_root is None:
        return "", 0

    path = observations_root / f"{observation_id}{product_suffix}"
    return str(path.resolve()), int(path.is_file())


def build_proxy_stereo_candidates(
    manifest_path: Path,
    output_path: Path,
    limit: int | None = None,
) -> dict[str, int]:
    rows = _read_rows(manifest_path)
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        sample_id = row["sample_id"]
        group_key, variant = _split_variant(sample_id)
        if group_key not in groups:
            groups[group_key] = {}
        groups[group_key][variant] = row

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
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

        for group_key in sorted(groups.keys()):
            variants = groups[group_key]
            selected: tuple[str, str] | None = None
            for left_variant, right_variant in PAIR_PRIORITY:
                if left_variant in variants and right_variant in variants:
                    selected = (left_variant, right_variant)
                    break
            if selected is None:
                continue

            left_variant, right_variant = selected
            left = variants[left_variant]
            right = variants[right_variant]

            writer.writerow(
                [
                    f"{group_key}__{left_variant}__{right_variant}",
                    group_key,
                    left["sample_id"],
                    right["sample_id"],
                    left_variant,
                    right_variant,
                    left["image_path"],
                    right["image_path"],
                    left["class_name"],
                    1,
                ]
            )
            written += 1
            if limit is not None and written >= limit:
                break

    return {"rows_in_manifest": len(rows), "candidates": written}


def build_official_hirise_stereo_candidates(
    manifest_path: Path,
    dataset_id: str,
    output_path: Path,
    limit: int | None = None,
    observations_root: Path | None = None,
    image_product_suffix: str = "_RED.JP2",
    label_product_suffix: str = "_RED.LBL",
) -> dict[str, object]:
    stereo, catalog_path = _load_stereo_catalog_from_manifest(manifest_path, dataset_id)
    if not catalog_path.exists():
        raise ValueError(f"stereo pair catalog not found: {catalog_path}")

    with catalog_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    left_field = str(stereo["left_observation_id_field"])
    right_field = str(stereo["right_observation_id_field"])
    angle_field = str(stereo["stereo_convergence_angle_field"])
    latitude_field = str(stereo["latitude_field"])
    longitude_field = str(stereo["longitude_field"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    local_image_pairs = 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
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

        for row in rows:
            left_observation_id = row[left_field].strip()
            right_observation_id = row[right_field].strip()
            if not left_observation_id or not right_observation_id:
                continue

            left_image_path, left_exists = _observation_product_path(
                observations_root,
                left_observation_id,
                image_product_suffix,
            )
            right_image_path, right_exists = _observation_product_path(
                observations_root,
                right_observation_id,
                image_product_suffix,
            )
            left_label_path, left_label_exists = _observation_product_path(
                observations_root,
                left_observation_id,
                label_product_suffix,
            )
            right_label_path, right_label_exists = _observation_product_path(
                observations_root,
                right_observation_id,
                label_product_suffix,
            )

            writer.writerow(
                [
                    f"{left_observation_id}__{right_observation_id}",
                    dataset_id,
                    left_observation_id,
                    right_observation_id,
                    row.get(angle_field, ""),
                    row.get(latitude_field, ""),
                    row.get(longitude_field, ""),
                    left_image_path,
                    right_image_path,
                    left_label_path,
                    right_label_path,
                    left_exists,
                    right_exists,
                    left_label_exists,
                    right_label_exists,
                    1,
                ]
            )
            written += 1
            if left_exists and right_exists:
                local_image_pairs += 1
            if limit is not None and written >= limit:
                break

    return {
        "dataset_id": dataset_id,
        "source_catalog": str(catalog_path.resolve()),
        "candidates": written,
        "pairs_with_local_images": local_image_pairs,
        "observations_root": str(observations_root.resolve()) if observations_root else "",
        "image_product_suffix": image_product_suffix,
        "label_product_suffix": label_product_suffix,
    }
