from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from narva_p3.data.ingest import build_hirise_index
from narva_p3.data.prepare import prepare_hirise_dataset
from narva_p3.data.preprocess import preprocess_hirise_index
from narva_p3.planning.astar import plan_astar_on_terrain
from narva_p3.stereo.depth import disparity_to_relative_depth
from narva_p3.stereo.disparity import run_stereo_baseline
from narva_p3.stereo.prepare import prepare_official_stereo_pairs
from narva_p3.stereo.select import (
    build_official_hirise_stereo_candidates,
    build_proxy_stereo_candidates,
)
from narva_p3.terrain.lite import build_terrain_lite
from narva_p3.viz.terrain_viewer import run_terrain_viewer


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "manifest.json"


def cmd_status() -> int:
    print("narva_p3 bootstrap status")
    print(f"- root: {ROOT}")
    print(f"- manifest: {'present' if MANIFEST.exists() else 'missing'}")
    return 0


def cmd_ingest_check() -> int:
    if not MANIFEST.exists():
        print(f"manifest missing: {MANIFEST}")
        return 1

    with MANIFEST.open("r", encoding="utf-8") as f:
        data = json.load(f)

    datasets = data.get("datasets", [])
    print(f"manifest OK: {len(datasets)} dataset entries")
    return 0


def cmd_ingest_hirise(dataset_id: str, manifest_path: Path, output_path: Path) -> int:
    summary = build_hirise_index(
        manifest_path=manifest_path,
        dataset_id=dataset_id,
        output_path=output_path,
    )
    print("ingestion complete")
    print(f"- dataset: {dataset_id}")
    print(f"- manifest: {manifest_path}")
    print(f"- output: {output_path}")
    print(f"- rows: {summary['rows']}")
    print(f"- missing_images: {summary['missing_images']}")
    return 0


def cmd_preprocess_hirise(
    index_path: Path,
    output_path: Path,
    summary_path: Path,
    keep_missing: bool,
) -> int:
    summary = preprocess_hirise_index(
        index_path=index_path,
        output_manifest_path=output_path,
        output_summary_path=summary_path,
        drop_missing=not keep_missing,
    )
    print("preprocess complete")
    print(f"- index: {index_path}")
    print(f"- output_manifest: {output_path}")
    print(f"- output_summary: {summary_path}")
    print(f"- total_rows: {summary['total_rows']}")
    print(f"- kept_rows: {summary['kept_rows']}")
    print(f"- dropped_missing: {summary['dropped_missing']}")
    return 0


def cmd_prepare_hirise(
    manifest_path: Path,
    output_root: Path,
    image_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    limit: int | None,
    copy_only: bool,
) -> int:
    summary = prepare_hirise_dataset(
        manifest_path=manifest_path,
        output_root=output_root,
        image_size=image_size,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        limit=limit,
        copy_only=copy_only,
    )
    print("prepare complete")
    print(f"- source_manifest: {manifest_path}")
    print(f"- output_root: {output_root}")
    print(f"- total_rows: {summary['total_rows']}")
    print(f"- exported_images: {summary['exported_images']}")
    print(f"- split_counts: {summary['split_counts']}")
    return 0


def cmd_stereo_select_proxy(manifest_path: Path, output_path: Path, limit: int | None) -> int:
    summary = build_proxy_stereo_candidates(
        manifest_path=manifest_path,
        output_path=output_path,
        limit=limit,
    )
    print("stereo proxy selection complete")
    print(f"- manifest: {manifest_path}")
    print(f"- output: {output_path}")
    print(f"- rows_in_manifest: {summary['rows_in_manifest']}")
    print(f"- candidates: {summary['candidates']}")
    return 0


def cmd_stereo_select_official(
    manifest_path: Path,
    dataset_id: str,
    output_path: Path,
    limit: int | None,
    observations_root: Path | None,
    image_product_suffix: str,
    label_product_suffix: str,
) -> int:
    summary = build_official_hirise_stereo_candidates(
        manifest_path=manifest_path,
        dataset_id=dataset_id,
        output_path=output_path,
        limit=limit,
        observations_root=observations_root,
        image_product_suffix=image_product_suffix,
        label_product_suffix=label_product_suffix,
    )
    print("official stereo selection complete")
    print(f"- dataset: {dataset_id}")
    print(f"- manifest: {manifest_path}")
    print(f"- output: {output_path}")
    print(f"- candidates: {summary['candidates']}")
    print(f"- pairs_with_local_images: {summary['pairs_with_local_images']}")
    return 0


def cmd_stereo_baseline(pairs_csv: Path, output_root: Path, limit: int | None) -> int:
    summary = run_stereo_baseline(
        pairs_csv=pairs_csv,
        output_root=output_root,
        limit=limit,
    )
    print("stereo baseline complete")
    print(f"- pairs_csv: {pairs_csv}")
    print(f"- output_root: {output_root}")
    print(f"- pairs_processed: {summary['pairs_processed']}")
    print(f"- mean_valid_coverage: {summary['mean_valid_coverage']:.4f}")
    return 0


def cmd_stereo_prepare_official(
    pairs_csv: Path,
    output_root: Path,
    target_size: int,
    limit: int | None,
) -> int:
    summary = prepare_official_stereo_pairs(
        pairs_csv=pairs_csv,
        output_root=output_root,
        target_size=target_size,
        limit=limit,
    )
    print("official stereo preparation complete")
    print(f"- pairs_csv: {pairs_csv}")
    print(f"- output_root: {output_root}")
    print(f"- output_pairs_csv: {summary['output_pairs_csv']}")
    print(f"- pairs_prepared: {summary['pairs_prepared']}")
    return 0


def cmd_stereo_depth_preview(disparity_npy: Path, output_npy: Path) -> int:
    import numpy as np

    disp = np.load(disparity_npy)
    depth = disparity_to_relative_depth(disp)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, depth)
    print("depth preview complete")
    print(f"- disparity_npy: {disparity_npy}")
    print(f"- output_npy: {output_npy}")
    return 0


def cmd_terrain_lite(
    disparity_npy: Path,
    output_root: Path,
    pair_metadata_json: Path | None,
    pixel_size_m: float,
    invalid_cost: float,
) -> int:
    summary = build_terrain_lite(
        disparity_npy=disparity_npy,
        output_root=output_root,
        pair_metadata_json=pair_metadata_json,
        pixel_size_m=pixel_size_m,
        invalid_cost=invalid_cost,
    )
    print("terrain-lite complete")
    print(f"- disparity_npy: {disparity_npy}")
    print(f"- output_root: {output_root}")
    print(f"- valid_coverage: {summary['valid_coverage']:.4f}")
    print(f"- mean_slope: {summary['mean_slope']:.4f}")
    return 0


def cmd_plan_astar(
    terrain_summary_json: Path,
    output_root: Path,
    start_row: int,
    start_col: int,
    goal_row: int,
    goal_col: int,
    snap_to_valid: bool,
) -> int:
    summary = plan_astar_on_terrain(
        terrain_summary_json=terrain_summary_json,
        output_root=output_root,
        start=(start_row, start_col),
        goal=(goal_row, goal_col),
        snap_to_valid=snap_to_valid,
    )
    resolved_start = cast(list[int], summary["resolved_start"])
    resolved_goal = cast(list[int], summary["resolved_goal"])
    print("plan-astar complete")
    print(f"- terrain_summary_json: {terrain_summary_json}")
    print(f"- output_root: {output_root}")
    print(f"- resolved_start: ({resolved_start[0]}, {resolved_start[1]})")
    print(f"- resolved_goal: ({resolved_goal[0]}, {resolved_goal[1]})")
    print(f"- path_points: {summary['path_points']}")
    print(f"- path_cost: {summary['path_cost']:.4f}")
    return 0


def cmd_view_terrain(
    terrain_summary_json: Path,
    path_json: Path | None,
    width: int,
    height: int,
    sample_step: int,
    height_scale: float,
) -> int:
    run_terrain_viewer(
        terrain_summary_json=terrain_summary_json,
        path_json=path_json,
        width=width,
        height=height,
        sample_step=sample_step,
        height_scale=height_scale,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="narva")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("ingest-check")
    ingest = sub.add_parser("ingest-hirise")
    ingest.add_argument("--dataset", required=True)
    ingest.add_argument("--manifest", type=Path, default=MANIFEST)
    ingest.add_argument(
        "--output", type=Path, default=ROOT / "data" / "interim" / "hirise_index.csv"
    )
    preprocess = sub.add_parser("preprocess-hirise")
    preprocess.add_argument(
        "--index", type=Path, default=ROOT / "data" / "interim" / "hirise_index.csv"
    )
    preprocess.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "hirise_manifest.csv",
    )
    preprocess.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "data" / "processed" / "hirise_manifest_summary.json",
    )
    preprocess.add_argument("--keep-missing", action="store_true")
    prepare = sub.add_parser("prepare-hirise")
    prepare.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "processed" / "hirise_manifest.csv",
    )
    prepare.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data" / "processed" / "ready",
    )
    prepare.add_argument("--image-size", type=int, default=227)
    prepare.add_argument("--train-ratio", type=float, default=0.8)
    prepare.add_argument("--val-ratio", type=float, default=0.1)
    prepare.add_argument("--test-ratio", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--limit", type=int, default=None)
    prepare.add_argument("--copy-only", action="store_true")
    stereo_select = sub.add_parser("stereo-select-proxy")
    stereo_select.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "processed" / "hirise_manifest.csv",
    )
    stereo_select.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "interim" / "hirise_stereo_candidates.csv",
    )
    stereo_select.add_argument("--limit", type=int, default=None)
    stereo_select_official = sub.add_parser("stereo-select-official")
    stereo_select_official.add_argument("--manifest", type=Path, default=MANIFEST)
    stereo_select_official.add_argument("--dataset", default="hirise_map_proj_v3")
    stereo_select_official.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "interim" / "hirise_official_stereo_candidates.csv",
    )
    stereo_select_official.add_argument("--limit", type=int, default=None)
    stereo_select_official.add_argument(
        "--observations-root",
        type=Path,
        default=ROOT / "data" / "raw" / "hirise-official",
    )
    stereo_select_official.add_argument("--image-product-suffix", default="_RED.JP2")
    stereo_select_official.add_argument("--label-product-suffix", default="_RED.LBL")
    stereo_prepare_official = sub.add_parser("stereo-prepare-official")
    stereo_prepare_official.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "data" / "interim" / "hirise_official_stereo_candidates.csv",
    )
    stereo_prepare_official.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data" / "interim" / "hirise_official_prepared",
    )
    stereo_prepare_official.add_argument("--target-size", type=int, default=2048)
    stereo_prepare_official.add_argument("--limit", type=int, default=None)
    stereo_baseline = sub.add_parser("stereo-baseline")
    stereo_baseline.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "data" / "interim" / "hirise_stereo_candidates.csv",
    )
    stereo_baseline.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data" / "interim" / "stereo_baseline",
    )
    stereo_baseline.add_argument("--limit", type=int, default=None)
    depth_preview = sub.add_parser("stereo-depth-preview")
    depth_preview.add_argument("--disparity-npy", type=Path, required=True)
    depth_preview.add_argument("--output-npy", type=Path, required=True)
    terrain_lite = sub.add_parser("terrain-lite")
    terrain_lite.add_argument("--disparity-npy", type=Path, required=True)
    terrain_lite.add_argument("--output-root", type=Path, required=True)
    terrain_lite.add_argument("--pair-metadata-json", type=Path, default=None)
    terrain_lite.add_argument("--pixel-size-m", type=float, default=1.0)
    terrain_lite.add_argument("--invalid-cost", type=float, default=1.0)
    plan_astar = sub.add_parser("plan-astar")
    plan_astar.add_argument("--terrain-summary-json", type=Path, required=True)
    plan_astar.add_argument("--output-root", type=Path, required=True)
    plan_astar.add_argument("--start-row", type=int, required=True)
    plan_astar.add_argument("--start-col", type=int, required=True)
    plan_astar.add_argument("--goal-row", type=int, required=True)
    plan_astar.add_argument("--goal-col", type=int, required=True)
    plan_astar.add_argument("--no-snap-to-valid", action="store_true")
    view_terrain = sub.add_parser("view-terrain")
    view_terrain.add_argument("--terrain-summary-json", type=Path, required=True)
    view_terrain.add_argument("--path-json", type=Path, default=None)
    view_terrain.add_argument("--width", type=int, default=1280)
    view_terrain.add_argument("--height", type=int, default=720)
    view_terrain.add_argument("--sample-step", type=int, default=4)
    view_terrain.add_argument("--height-scale", type=float, default=10.0)
    args = parser.parse_args()

    if args.command == "status":
        return cmd_status()
    if args.command == "ingest-check":
        return cmd_ingest_check()
    if args.command == "ingest-hirise":
        return cmd_ingest_hirise(
            dataset_id=args.dataset,
            manifest_path=args.manifest,
            output_path=args.output,
        )
    if args.command == "preprocess-hirise":
        return cmd_preprocess_hirise(
            index_path=args.index,
            output_path=args.output,
            summary_path=args.summary,
            keep_missing=args.keep_missing,
        )
    if args.command == "prepare-hirise":
        return cmd_prepare_hirise(
            manifest_path=args.manifest,
            output_root=args.output_root,
            image_size=args.image_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            limit=args.limit,
            copy_only=args.copy_only,
        )
    if args.command == "stereo-select-proxy":
        return cmd_stereo_select_proxy(
            manifest_path=args.manifest,
            output_path=args.output,
            limit=args.limit,
        )
    if args.command == "stereo-baseline":
        return cmd_stereo_baseline(
            pairs_csv=args.pairs,
            output_root=args.output_root,
            limit=args.limit,
        )
    if args.command == "stereo-prepare-official":
        return cmd_stereo_prepare_official(
            pairs_csv=args.pairs,
            output_root=args.output_root,
            target_size=args.target_size,
            limit=args.limit,
        )
    if args.command == "stereo-select-official":
        return cmd_stereo_select_official(
            manifest_path=args.manifest,
            dataset_id=args.dataset,
            output_path=args.output,
            limit=args.limit,
            observations_root=args.observations_root,
            image_product_suffix=args.image_product_suffix,
            label_product_suffix=args.label_product_suffix,
        )
    if args.command == "stereo-depth-preview":
        return cmd_stereo_depth_preview(
            disparity_npy=args.disparity_npy,
            output_npy=args.output_npy,
        )
    if args.command == "terrain-lite":
        return cmd_terrain_lite(
            disparity_npy=args.disparity_npy,
            output_root=args.output_root,
            pair_metadata_json=args.pair_metadata_json,
            pixel_size_m=args.pixel_size_m,
            invalid_cost=args.invalid_cost,
        )
    if args.command == "plan-astar":
        return cmd_plan_astar(
            terrain_summary_json=args.terrain_summary_json,
            output_root=args.output_root,
            start_row=args.start_row,
            start_col=args.start_col,
            goal_row=args.goal_row,
            goal_col=args.goal_col,
            snap_to_valid=not args.no_snap_to_valid,
        )
    if args.command == "view-terrain":
        return cmd_view_terrain(
            terrain_summary_json=args.terrain_summary_json,
            path_json=args.path_json,
            width=args.width,
            height=args.height,
            sample_step=args.sample_step,
            height_scale=args.height_scale,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
