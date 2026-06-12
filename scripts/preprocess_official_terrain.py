#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tqdm import tqdm

def run_command(cmd: list[str], description: str) -> None:
    print(f"--- {description} ---")
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"Error: {description} failed with exit code {result.returncode}")
        sys.exit(result.returncode)

def main() -> int:
    parser = argparse.ArgumentParser(description="Full frictionless HiRISE stereo to terrain preprocessing.")
    parser.add_argument("--limit", type=int, default=4, help="Limit number of pairs to process.")
    parser.add_argument("--output-root", type=Path, default=Path("data/interim/terrain_lite"), help="Output root for terrain data.")
    args = parser.parse_args()

    python_exe = sys.executable
    env = {"PYTHONPATH": "src"}
    
    # Paths
    candidates_csv = Path("data/interim/hirise_official_stereo_candidates.csv")
    prepared_root = Path("data/interim/hirise_official_prepared")
    baseline_root = Path("data/interim/stereo_official_baseline_v1")
    terrain_root = args.output_root
    
    # 1. Select official pairs (that have local images)
    run_command([
        python_exe, "-m", "narva_p3.cli", "stereo-select-official",
        "--limit", str(args.limit),
        "--output", str(candidates_csv)
    ], "Selecting official stereo candidates")

    # 2. Prepare official pairs (crop and convert to PNG)
    run_command([
        python_exe, "-m", "narva_p3.cli", "stereo-prepare-official",
        "--pairs", str(candidates_csv),
        "--output-root", str(prepared_root)
    ], "Preparing official stereo pairs (cropping)")

    # 3. Run stereo baseline (disparity estimation)
    # The prepare script produces its own CSV which points to the prepared PNGs
    prepared_pairs_csv = prepared_root / "pairs.csv"
    run_command([
        python_exe, "-m", "narva_p3.cli", "stereo-baseline",
        "--pairs", str(prepared_pairs_csv),
        "--output-root", str(baseline_root)
    ], "Computing stereo disparities")

    # 4. Run terrain lite for each disparity
    print("--- Generating terrain lite cost maps ---")
    baseline_summary_csv = baseline_root / "summary.csv"
    if not baseline_summary_csv.exists():
        print(f"Error: baseline summary not found: {baseline_summary_csv}")
        return 1
        
    terrain_root.mkdir(parents=True, exist_ok=True)
    
    with baseline_summary_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    # We also need the metadata for each pair from the prepare step
    with prepared_pairs_csv.open("r", encoding="utf-8") as f:
        prep_rows = {row["pair_id"]: row for row in csv.DictReader(f)}

    processed_summaries = []
    for row in tqdm(rows, desc="terrain-lite"):
        pair_id = row["pair_id"]
        pair_terrain_dir = terrain_root / pair_id
        disparity_npy = Path(row["disparity_npy"])
        
        # Get metadata JSON path from prep rows
        pair_metadata_json = prep_rows.get(pair_id, {}).get("pair_metadata_json")
        
        cmd = [
            python_exe, "-m", "narva_p3.cli", "terrain-lite",
            "--disparity-npy", str(disparity_npy),
            "--output-root", str(pair_terrain_dir)
        ]
        if pair_metadata_json:
             cmd.extend(["--pair-metadata-json", pair_metadata_json])
             
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            print(f"Warning: terrain-lite failed for {pair_id}: {result.stderr}")
        else:
            processed_summaries.append(pair_terrain_dir / "summary.json")

    print("\n--- Preprocessing complete! ---")
    if processed_summaries:
        print(f"Processed {len(processed_summaries)} pairs.")
        print("\nYou can now view them with:")
        for summary in processed_summaries:
            print(f"  narva view-terrain --terrain-summary-json {summary}")
    else:
        print("No pairs were successfully processed.")

    return 0

if __name__ == "__main__":
    sys.exit(main())
