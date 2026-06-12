#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from narva_p3.data.hirise_products import fetch_hirise_observation_products


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download official HiRISE observation products for selected stereo pairs."
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("data/interim/hirise_official_stereo_candidates.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/raw/hirise-official"),
    )
    parser.add_argument(
        "--product-suffix",
        action="append",
        dest="product_suffixes",
        default=None,
        help="Product suffix to fetch, e.g. _RED.JP2 or _RED.LBL. Repeatable.",
    )
    parser.add_argument("--limit-pairs", type=int, default=None)
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()

    product_suffixes = tuple(args.product_suffixes or ["_RED.JP2", "_RED.LBL"])
    summary = fetch_hirise_observation_products(
        candidates_csv=args.candidates,
        output_root=args.output_root,
        product_suffixes=product_suffixes,
        limit_pairs=args.limit_pairs,
        skip_existing=not args.no_skip_existing,
    )
    print("hirise observation products fetched")
    print(f"- candidates_csv: {summary['candidates_csv']}")
    print(f"- output_root: {summary['output_root']}")
    print(f"- pairs_considered: {summary['pairs_considered']}")
    print(f"- observations_selected: {summary['observations_selected']}")
    print(f"- downloaded_files: {summary['downloaded_files']}")
    print(f"- skipped_files: {summary['skipped_files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
