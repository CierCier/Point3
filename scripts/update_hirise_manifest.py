#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from narva_p3.data.hirise_stereo import (
    DEFAULT_HIRISE_STEREO_PAIR_URL,
    update_manifest_with_hirise_stereo_catalog,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Register an official HiRISE stereo pair catalog in data/manifest.json."
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--dataset-id", default="hirise_map_proj_v3")
    parser.add_argument(
        "--stereo-catalog",
        type=Path,
        default=Path("data/external/hirise/Stereo_Pair_List.csv"),
    )
    parser.add_argument(
        "--source-url",
        default=DEFAULT_HIRISE_STEREO_PAIR_URL,
    )
    args = parser.parse_args()

    summary = update_manifest_with_hirise_stereo_catalog(
        manifest_path=args.manifest,
        dataset_id=args.dataset_id,
        stereo_catalog_path=args.stereo_catalog,
        source_url=args.source_url,
    )
    print("manifest updated with hirise stereo catalog")
    print(f"- dataset_id: {summary['dataset_id']}")
    print(f"- manifest_path: {summary['manifest_path']}")
    print(f"- pair_catalog_file: {summary['pair_catalog_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
