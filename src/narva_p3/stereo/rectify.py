from __future__ import annotations

from pathlib import Path


def rectify_pair(left_path: Path, right_path: Path) -> tuple[Path, Path]:
    """Placeholder for stereo rectification stage.

    HiRISE map-proj-v3 data currently uses proxy pairs, so we keep this as a
    pass-through until camera geometry-driven rectification is implemented.
    """
    return left_path, right_path
