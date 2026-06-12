from pathlib import Path

import numpy as np

from narva_p3 import cli


def test_status_returns_success() -> None:
    assert cli.cmd_status() == 0


def test_ingest_check_returns_success() -> None:
    assert cli.cmd_ingest_check() == 0


def test_terrain_lite_returns_success(tmp_path: Path) -> None:
    disparity_path = tmp_path / "disp.npy"
    np.save(disparity_path, np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32))

    output_root = tmp_path / "terrain"
    result = cli.cmd_terrain_lite(
        disparity_npy=disparity_path,
        output_root=output_root,
        pair_metadata_json=None,
        pixel_size_m=1.0,
        invalid_cost=1.0,
    )

    assert result == 0
    assert (output_root / "summary.json").exists()


def test_plan_astar_returns_success(tmp_path: Path) -> None:
    terrain_root = tmp_path / "terrain"
    terrain_root.mkdir(parents=True, exist_ok=True)

    cost_path = terrain_root / "cost.npy"
    np.save(cost_path, np.array([[0.0, 0.2], [0.3, 0.0]], dtype=np.float32))

    import cv2

    mask_path = terrain_root / "valid_mask.png"
    assert cv2.imwrite(str(mask_path), np.array([[255, 255], [255, 255]], dtype=np.uint8))

    summary_path = terrain_root / "summary.json"
    summary_path.write_text(
        '{"cost_npy": "%s", "valid_mask_png": "%s"}' % (cost_path, mask_path),
        encoding="utf-8",
    )

    output_root = tmp_path / "plan"
    result = cli.cmd_plan_astar(
        terrain_summary_json=summary_path,
        output_root=output_root,
        start_row=0,
        start_col=0,
        goal_row=1,
        goal_col=1,
        snap_to_valid=True,
    )

    assert result == 0
    assert (output_root / "summary.json").exists()


def test_view_terrain_returns_success_with_stub(monkeypatch, tmp_path: Path) -> None:
    called: dict[str, object] = {}

    def fake_run(**kwargs: object) -> None:
        called.update(kwargs)

    monkeypatch.setattr(cli, "run_terrain_viewer", fake_run)

    terrain_summary = tmp_path / "summary.json"
    terrain_summary.write_text("{}", encoding="utf-8")

    result = cli.cmd_view_terrain(
        terrain_summary_json=terrain_summary,
        width=800,
        height=600,
        sample_step=2,
        height_scale=100.0,
    )

    assert result == 0
    assert called["terrain_summary_json"] == terrain_summary
