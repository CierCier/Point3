from __future__ import annotations

import heapq
import json
from pathlib import Path

import cv2
import numpy as np


GridPoint = tuple[int, int]
DEFAULT_BRIDGE_GAP_DISTANCE = 16.0
DEFAULT_BRIDGE_COST = 6.0


def _load_terrain_summary(summary_path: Path) -> dict[str, object]:
    if not summary_path.exists():
        raise ValueError(f"terrain summary not found: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_traversable_mask(
    valid_mask: np.ndarray,
    bridge_gap_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    if bridge_gap_distance <= 0.0:
        zeros = np.zeros(valid_mask.shape, dtype=np.float32)
        return valid_mask.copy(), zeros

    invalid_mask = (~valid_mask).astype(np.uint8)
    gap_distance = cv2.distanceTransform(invalid_mask, cv2.DIST_L2, 5)
    traversable = valid_mask | (gap_distance <= bridge_gap_distance)
    return traversable, gap_distance.astype(np.float32)


def _nearest_traversable(
    point: GridPoint,
    traversable_mask: np.ndarray,
    max_distance: float | None = None,
) -> GridPoint:
    if traversable_mask[point]:
        return point

    rows, cols = np.where(traversable_mask)
    if len(rows) == 0:
        raise ValueError("terrain contains no traversable cells")

    distances = (rows - point[0]) ** 2 + (cols - point[1]) ** 2
    idx = int(np.argmin(distances))
    if max_distance is not None and float(distances[idx]) > float(max_distance * max_distance):
        raise ValueError(
            f"point {point} is not traversable and no traversable cell exists within {max_distance:.1f} cells"
        )
    return int(rows[idx]), int(cols[idx])


def _cell_cost(
    point: GridPoint,
    cost: np.ndarray,
    valid_mask: np.ndarray,
    gap_distance: np.ndarray,
    bridge_gap_distance: float,
    bridge_cost: float,
) -> float:
    base_cost = float(cost[point])
    if valid_mask[point] or bridge_gap_distance <= 0.0:
        return base_cost

    gap_ratio = float(gap_distance[point]) / max(bridge_gap_distance, 1e-6)
    return base_cost + bridge_cost * (0.5 + (gap_ratio * gap_ratio))


def _neighbors(point: GridPoint, shape: tuple[int, int]) -> list[tuple[GridPoint, float]]:
    row, col = point
    height, width = shape
    result: list[tuple[GridPoint, float]] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = row + dr
            nc = col + dc
            if 0 <= nr < height and 0 <= nc < width:
                step = 1.41421356237 if dr != 0 and dc != 0 else 1.0
                result.append(((nr, nc), step))
    return result


def _heuristic(a: GridPoint, b: GridPoint) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _reconstruct_path(came_from: dict[GridPoint, GridPoint], current: GridPoint) -> list[GridPoint]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _render_path_preview(
    cost: np.ndarray,
    valid_mask: np.ndarray,
    path: list[GridPoint],
    start: GridPoint,
    goal: GridPoint,
) -> np.ndarray:
    cost_u8 = np.clip(cost, 0.0, 1.0)
    base = (cost_u8 * 255.0).astype(np.uint8)
    preview = cv2.applyColorMap(base, cv2.COLORMAP_CIVIDIS)
    preview[~valid_mask] = (0, 0, 0)

    for point in path:
        preview[point[0], point[1]] = (0, 255, 255)

    cv2.circle(preview, (start[1], start[0]), 4, (0, 255, 0), -1)
    cv2.circle(preview, (goal[1], goal[0]), 4, (0, 0, 255), -1)
    return preview


def plan_astar_on_terrain(
    terrain_summary_json: Path,
    output_root: Path,
    start: GridPoint,
    goal: GridPoint,
    snap_to_valid: bool = True,
    max_snap_distance: float | None = None,
    bridge_gap_distance: float = DEFAULT_BRIDGE_GAP_DISTANCE,
    bridge_cost: float = DEFAULT_BRIDGE_COST,
) -> dict[str, object]:
    terrain_summary_json = terrain_summary_json.resolve()
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    terrain = _load_terrain_summary(terrain_summary_json)
    cost = np.load(Path(str(terrain["cost_npy"])))
    valid_mask = cv2.imread(str(terrain["valid_mask_png"]), cv2.IMREAD_GRAYSCALE)
    if valid_mask is None:
        raise ValueError(f"unable to read valid mask: {terrain['valid_mask_png']}")
    valid = valid_mask > 0
    traversable, gap_distance = build_traversable_mask(valid, bridge_gap_distance)

    height, width = cost.shape
    for name, point in (("start", start), ("goal", goal)):
        if not (0 <= point[0] < height and 0 <= point[1] < width):
            raise ValueError(f"{name} point out of bounds: {point}")

    resolved_start = (
        _nearest_traversable(start, traversable, max_snap_distance) if snap_to_valid else start
    )
    resolved_goal = (
        _nearest_traversable(goal, traversable, max_snap_distance) if snap_to_valid else goal
    )

    if not traversable[resolved_start] or not traversable[resolved_goal]:
        raise ValueError("start/goal are not traversable")

    open_heap: list[tuple[float, GridPoint]] = []
    heapq.heappush(open_heap, (0.0, resolved_start))
    came_from: dict[GridPoint, GridPoint] = {}
    g_score: dict[GridPoint, float] = {resolved_start: 0.0}
    visited_nodes = 0

    while open_heap:
        _, current = heapq.heappop(open_heap)
        visited_nodes += 1
        if current == resolved_goal:
            path = _reconstruct_path(came_from, current)
            path_array = np.asarray(path, dtype=np.int32)
            path_length = float(sum(_heuristic(path[i], path[i + 1]) for i in range(len(path) - 1)))
            path_cost = float(g_score[current])

            path_npy = output_root / "path.npy"
            path_json = output_root / "path.json"
            preview_png = output_root / "path_preview.png"
            np.save(path_npy, path_array)
            path_json.write_text(
                json.dumps(
                    {
                        "points": [[int(r), int(c)] for r, c in path],
                        "start": [int(resolved_start[0]), int(resolved_start[1])],
                        "goal": [int(resolved_goal[0]), int(resolved_goal[1])],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            cv2.imwrite(
                str(preview_png),
                _render_path_preview(cost, valid, path, resolved_start, resolved_goal),
            )

            summary = {
                "terrain_summary_json": str(terrain_summary_json),
                "output_root": str(output_root),
                "start": [int(start[0]), int(start[1])],
                "goal": [int(goal[0]), int(goal[1])],
                "resolved_start": [int(resolved_start[0]), int(resolved_start[1])],
                "resolved_goal": [int(resolved_goal[0]), int(resolved_goal[1])],
                "bridge_gap_distance": float(bridge_gap_distance),
                "bridge_cost": float(bridge_cost),
                "visited_nodes": visited_nodes,
                "path_points": int(len(path)),
                "path_length": path_length,
                "path_cost": path_cost,
                "path_npy": str(path_npy),
                "path_json": str(path_json),
                "path_preview_png": str(preview_png),
            }
            (output_root / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            return summary

        current_g = g_score[current]
        for neighbor, step in _neighbors(current, cost.shape):
            if not traversable[neighbor]:
                continue
            neighbor_cost = _cell_cost(
                neighbor,
                cost,
                valid,
                gap_distance,
                bridge_gap_distance,
                bridge_cost,
            )
            tentative_g = current_g + step * (1.0 + neighbor_cost)
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + _heuristic(neighbor, resolved_goal)
                heapq.heappush(open_heap, (f_score, neighbor))

    raise ValueError("no path found between start and goal")
