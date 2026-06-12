#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from narva_p3.data.hirise_stereo import (
    DEFAULT_HIRISE_STEREO_PAIR_URL,
    fetch_hirise_stereo_pair_catalog,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch the official HiRISE stereo pair catalog.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/hirise/Stereo_Pair_List.csv"),
    )
    parser.add_argument(
        "--source-url",
        default=DEFAULT_HIRISE_STEREO_PAIR_URL,
    )
    args = parser.parse_args()

    summary = fetch_hirise_stereo_pair_catalog(
        output_path=args.output,
        source_url=args.source_url,
    )
    print("hirise stereo pair catalog fetched")
    print(f"- source_url: {summary['source_url']}")
    print(f"- output_path: {summary['output_path']}")
    print(f"- rows: {summary['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
