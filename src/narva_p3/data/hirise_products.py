from __future__ import annotations

import csv
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

from tqdm import tqdm


DEFAULT_HIRISE_RDR_DOWNLOAD_ROOT = "https://hirise-pds.lpl.arizona.edu/download/PDS/RDR/"


def orbit_block_range(observation_id: str) -> tuple[str, str, str]:
    parts = observation_id.split("_")
    if len(parts) != 3:
        raise ValueError(f"invalid HiRISE observation id: {observation_id}")

    phase = parts[0]
    orbit_str = parts[1]
    if len(orbit_str) != 6 or not orbit_str.isdigit():
        raise ValueError(f"invalid HiRISE orbit number in observation id: {observation_id}")

    orbit = int(orbit_str)
    block_start = (orbit // 100) * 100
    block_end = block_start + 99
    return phase, f"ORB_{block_start:06d}_{block_end:06d}", observation_id


def hirise_rdr_product_url(
    observation_id: str,
    product_suffix: str,
    base_url: str = DEFAULT_HIRISE_RDR_DOWNLOAD_ROOT,
) -> str:
    phase, orbit_block, observation_dir = orbit_block_range(observation_id)
    filename = f"{observation_id}{product_suffix}"
    relative = f"{phase}/{orbit_block}/{observation_dir}/{filename}"
    return urljoin(base_url, relative)


def _download_file(url: str, output_path: Path, desc: str | None = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url) as response:
        total_size = int(response.info().get("Content-Length", 0))
        chunk_size = 1024 * 64  # 64KB chunks
        with (
            output_path.open("wb") as f,
            tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=desc or output_path.name,
                leave=False,
            ) as pbar,
        ):
            while chunk := response.read(chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))


def _candidate_observation_ids(candidates_csv: Path) -> list[str]:
    if not candidates_csv.exists():
        raise ValueError(f"candidates csv not found: {candidates_csv}")

    with candidates_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    observation_ids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in ("left_observation_id", "right_observation_id"):
            observation_id = row.get(key, "").strip()
            if observation_id and observation_id not in seen:
                seen.add(observation_id)
                observation_ids.append(observation_id)
    return observation_ids


def fetch_hirise_observation_products(
    candidates_csv: Path,
    output_root: Path,
    product_suffixes: list[str] | tuple[str, ...] = ("_RED.JP2", "_RED.LBL"),
    limit_pairs: int | None = None,
    skip_existing: bool = True,
    base_url: str = DEFAULT_HIRISE_RDR_DOWNLOAD_ROOT,
) -> dict[str, object]:
    if limit_pairs is not None and limit_pairs <= 0:
        limit_pairs = None

    with candidates_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit_pairs is not None:
        rows = rows[:limit_pairs]

    trimmed_csv = output_root / "_tmp_selected_pairs.csv"
    trimmed_csv.parent.mkdir(parents=True, exist_ok=True)
    with trimmed_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    observation_ids = _candidate_observation_ids(trimmed_csv)
    trimmed_csv.unlink(missing_ok=True)

    downloaded_files = 0
    skipped_files = 0
    
    total_expected = len(observation_ids) * len(product_suffixes)
    with tqdm(total=total_expected, desc="fetching hirise products") as pbar:
        for observation_id in observation_ids:
            for suffix in product_suffixes:
                target_path = output_root / f"{observation_id}{suffix}"
                if skip_existing and target_path.exists():
                    skipped_files += 1
                    pbar.update(1)
                    continue
                url = hirise_rdr_product_url(observation_id, suffix, base_url=base_url)
                _download_file(url, target_path, desc=f"downloading {observation_id}{suffix}")
                downloaded_files += 1
                pbar.update(1)

    return {
        "candidates_csv": str(candidates_csv.resolve()),
        "output_root": str(output_root.resolve()),
        "pairs_considered": len(rows),
        "observations_selected": len(observation_ids),
        "downloaded_files": downloaded_files,
        "skipped_files": skipped_files,
        "product_suffixes": list(product_suffixes),
    }
