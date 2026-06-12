from __future__ import annotations

from narva_p3.data.prepare import stratified_split


def _row(sample_id: str, class_name: str) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "dataset_id": "hirise_map_proj_v3",
        "body": "mars",
        "image_path": f"/tmp/{sample_id}.jpg",
        "class_id": "0",
        "class_name": class_name,
    }


def test_stratified_split_deterministic() -> None:
    rows = []
    for i in range(10):
        rows.append(_row(f"a_{i}", "crater"))
    for i in range(10):
        rows.append(_row(f"b_{i}", "dark_dune"))

    s1 = stratified_split(rows, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    s2 = stratified_split(rows, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    assert [r["sample_id"] for r in s1["train"]] == [r["sample_id"] for r in s2["train"]]
    assert [r["sample_id"] for r in s1["val"]] == [r["sample_id"] for r in s2["val"]]
    assert [r["sample_id"] for r in s1["test"]] == [r["sample_id"] for r in s2["test"]]


def test_stratified_split_counts() -> None:
    rows = []
    for i in range(100):
        rows.append(_row(f"x_{i}", "crater"))

    splits = stratified_split(rows, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=7)
    assert len(splits["train"]) == 80
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10
