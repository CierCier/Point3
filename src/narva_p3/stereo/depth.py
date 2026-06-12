from __future__ import annotations

import numpy as np


def disparity_to_relative_depth(disparity: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Convert disparity to relative depth for baseline visualization.

    This is not metric depth because baseline/focal calibration is unavailable
    in the current proxy-pair setup.
    """
    depth = np.zeros_like(disparity, dtype=np.float32)
    valid = disparity > 0.0
    depth[valid] = 1.0 / (disparity[valid] + epsilon)
    return depth
