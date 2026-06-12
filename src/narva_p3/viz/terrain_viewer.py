from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import cv2
import moderngl
import numpy as np
import pygame
from numba import njit, prange


PREVIEW_SNAP_RADIUS = 8


def _load_summary(terrain_summary_json: Path) -> dict[str, object]:
    terrain_summary_json = terrain_summary_json.resolve()
    if not terrain_summary_json.exists():
        raise ValueError(f"terrain summary not found: {terrain_summary_json}")
    return json.loads(terrain_summary_json.read_text(encoding="utf-8"))


def _load_texture_path(summary: dict[str, object]) -> Path:
    pair_metadata_json = str(summary.get("pair_metadata_json", "")).strip()
    if not pair_metadata_json:
        raise ValueError("terrain summary missing pair_metadata_json for texture lookup")

    metadata = json.loads(Path(pair_metadata_json).read_text(encoding="utf-8"))
    output = metadata.get("output", {})
    texture_path = str(output.get("prepared_left_texture_path", "")).strip()
    if texture_path:
        return Path(texture_path)

    prepared_left_path = str(output.get("prepared_left_path", "")).strip()
    if not prepared_left_path:
        raise ValueError("pair metadata missing prepared_left_path")
    return Path(prepared_left_path)


def _continuous_height_map(depth: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    valid = valid_mask > 0
    if not np.any(valid):
        return np.zeros(depth.shape, dtype=np.float32)

    values = depth[valid].astype(np.float32)
    low = float(np.min(values))
    high = float(np.max(values))
    if high <= low:
        high = low + 1.0

    norm = np.zeros(depth.shape, dtype=np.float32)
    norm[valid] = np.clip((depth[valid] - low) / (high - low), 0.0, 1.0)

    mask_f = valid.astype(np.float32)
    blurred_mask = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=12.0, sigmaY=12.0)
    blurred_norm = cv2.GaussianBlur(norm, (0, 0), sigmaX=12.0, sigmaY=12.0)

    filled = np.where(blurred_mask > 0.01, blurred_norm / (blurred_mask + 1e-6), 0.0)
    terrain = np.where(valid, norm, filled)
    terrain = cv2.GaussianBlur(terrain, (0, 0), sigmaX=1.5, sigmaY=1.5)
    return terrain.astype(np.float32)


def _full_to_grid_point(
    point: tuple[int, int],
    full_h: int,
    full_w: int,
    grid_h: int,
    grid_w: int,
) -> tuple[int, int]:
    row = int(round(point[0] * max(grid_h - 1, 0) / max(full_h - 1, 1)))
    col = int(round(point[1] * max(grid_w - 1, 0) / max(full_w - 1, 1)))
    return int(np.clip(row, 0, grid_h - 1)), int(np.clip(col, 0, grid_w - 1))


def _grid_to_full_point(
    point: tuple[int, int],
    full_h: int,
    full_w: int,
    grid_h: int,
    grid_w: int,
) -> tuple[int, int]:
    row = int(round(point[0] * max(full_h - 1, 0) / max(grid_h - 1, 1)))
    col = int(round(point[1] * max(full_w - 1, 0) / max(grid_w - 1, 1)))
    return int(np.clip(row, 0, full_h - 1)), int(np.clip(col, 0, full_w - 1))


def _nearest_valid_cell(
    point: tuple[int, int],
    valid_mask: np.ndarray,
    max_distance: float,
) -> tuple[int, int] | None:
    row, col = point
    if not (0 <= row < valid_mask.shape[0] and 0 <= col < valid_mask.shape[1]):
        return None
    if valid_mask[row, col]:
        return point

    rows, cols = np.where(valid_mask)
    if len(rows) == 0:
        return None

    distances = (rows - row) ** 2 + (cols - col) ** 2
    idx = int(np.argmin(distances))
    if float(distances[idx]) > float(max_distance * max_distance):
        return None
    return int(rows[idx]), int(cols[idx])


@njit(fastmath=True)
def _is_path_nearby(path_mask: np.ndarray, row: int, col: int) -> bool:
    h, w = path_mask.shape
    for dr in range(0, 2):
        for dc in range(0, 2):
            nr, nc = row + dr, col + dc
            if 0 <= nr < h and 0 <= nc < w:
                if path_mask[nr, nc] > 0:
                    return True
    return False


@njit(fastmath=True)
def _pick_terrain(
    mouse_x: int,
    mouse_y: int,
    width: int,
    height: int,
    height_map: np.ndarray,
    cam_x: float,
    cam_y: float,
    cam_height: float,
    yaw: float,
    horizon: float,
    fov: float,
    render_distance: float,
) -> tuple[int, int] | None:
    sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
    right_x, right_y = -sin_yaw, cos_yaw
    tan_fov_half = np.tan(fov * 0.5)
    map_h, map_w = height_map.shape

    screen_t = ((mouse_x / max(width - 1, 1)) * 2.0) - 1.0
    lateral_base = screen_t * tan_fov_half

    steps = int(render_distance * 2.0)
    for d in np.linspace(1.0, render_distance, steps):
        scale = 240.0 / d
        mx = cam_x + (cos_yaw * d) + (right_x * lateral_base * d)
        my = cam_y + (sin_yaw * d) + (right_y * lateral_base * d)

        if mx < 0 or mx >= map_w - 1 or my < 0 or my >= map_h - 1:
            continue

        x0, y0 = int(mx), int(my)
        fx, fy = mx - x0, my - y0
        h00, h10 = height_map[y0, x0], height_map[y0, x0 + 1]
        h01, h11 = height_map[y0 + 1, x0], height_map[y0 + 1, x0 + 1]
        terrain_h = (1.0 - fy) * ((1.0 - fx) * h00 + fx * h10) + fy * ((1.0 - fx) * h01 + fx * h11)

        sy = horizon - ((terrain_h - cam_height) * scale)
        if mouse_y >= horizon:
            if sy <= mouse_y:
                return (int(my), int(mx))
        else:
            if sy >= mouse_y:
                return (int(my), int(mx))

    return None


def _compute_path_mask(
    path_points: list[list[int]],
    full_h: int,
    full_w: int,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
    if not path_points:
        return mask

    grid_points = [
        _full_to_grid_point((int(r), int(c)), full_h, full_w, grid_h, grid_w)
        for r, c in path_points
    ]
    pts = np.array([[col, row] for row, col in grid_points], dtype=np.int32)
    for row, col in grid_points:
        mask[row, col] = 255
    if len(pts) >= 2:
        cv2.polylines(mask, [pts], False, 255, thickness=1)
    return mask


def load_terrain_render_data(
    terrain_summary_json: Path,
    path_json: Path | None = None,
    sample_step: int = 4,
    height_scale: float = 10.0,
) -> dict[str, object]:
    from narva_p3.planning.astar import DEFAULT_BRIDGE_GAP_DISTANCE, build_traversable_mask

    summary = _load_summary(terrain_summary_json)
    depth = np.load(Path(str(summary["depth_npy"]))).astype(np.float32)
    cost = np.load(Path(str(summary["cost_npy"]))).astype(np.float32)
    valid_mask = cv2.imread(str(summary["valid_mask_png"]), cv2.IMREAD_GRAYSCALE)
    if valid_mask is None:
        raise ValueError(f"unable to read valid mask: {summary['valid_mask_png']}")

    texture_path = _load_texture_path(summary)
    texture = cv2.imread(str(texture_path), cv2.IMREAD_GRAYSCALE)
    if texture is None:
        raise ValueError(f"unable to read terrain texture: {texture_path}")
    if texture.shape != depth.shape:
        texture = cv2.resize(
            texture, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    if sample_step <= 0:
        sample_step = 1

    height_map = _continuous_height_map(depth, valid_mask)
    full_h, full_w = depth.shape
    grid_h, grid_w = max(32, full_h // sample_step), max(32, full_w // sample_step)
    texture_h, texture_w = grid_h * 4, grid_w * 4

    height_small = cv2.resize(height_map, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    texture_small = cv2.resize(texture, (texture_w, texture_h), interpolation=cv2.INTER_AREA)
    cost_small = cv2.resize(cost, (texture_w, texture_h), interpolation=cv2.INTER_LINEAR)
    traversable_mask, _ = build_traversable_mask(valid_mask > 0, DEFAULT_BRIDGE_GAP_DISTANCE)
    traversable_mask_u8 = traversable_mask.astype(np.uint8) * 255
    valid_small = (
        cv2.resize(traversable_mask_u8, (grid_w, grid_h), interpolation=cv2.INTER_AREA) > 0
    )

    if np.max(height_small) > 0:
        height_small = (height_small / float(np.max(height_small))) * float(height_scale)

    points: list[list[int]] = []
    if path_json and path_json.exists():
        path_data = json.loads(path_json.read_text(encoding="utf-8"))
        points = path_data.get("points", [])

    path_mask = _compute_path_mask(points, full_h, full_w, grid_h, grid_w)
    texture_rgb = np.repeat(texture_small[:, :, None], 3, axis=2).astype(np.uint8)

    return {
        "height_map": height_small.astype(np.float32),
        "texture_rgb": texture_rgb,
        "cost_map": np.clip(cost_small, 0.0, 1.0).astype(np.float32),
        "path_mask": path_mask,
        "valid_mask_small": valid_small,
        "height_shape": (grid_h, grid_w),
        "full_shape": (full_h, full_w),
        "texture_shape": (texture_h, texture_w),
    }


@njit(parallel=True, fastmath=True)
def _render_voxel_space_numba(
    frame: np.ndarray,
    mask: np.ndarray,
    height_map: np.ndarray,
    texture: np.ndarray,
    cam_x: float,
    cam_y: float,
    cam_height: float,
    yaw: float,
    horizon: float,
    render_distance: float,
    fov: float,
    depth_steps_count: int,
    path_mask: np.ndarray | None = None,
):
    height, width, _ = frame.shape
    sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
    right_x, right_y = -sin_yaw, cos_yaw
    tan_fov_half = np.tan(fov * 0.5)
    map_h, map_w = height_map.shape
    tex_h, tex_w = texture.shape[0], texture.shape[1]
    scale_x, scale_y = tex_w / map_w, tex_h / map_h

    depth_steps = np.linspace(1.0, render_distance, depth_steps_count)

    for i in prange(width // 2):
        sx = i * 2
        screen_t = ((sx / max(width - 1, 1)) * 2.0) - 1.0
        lateral_base = screen_t * tan_fov_half
        last_sy = -1

        for distance in depth_steps:
            scale = 240.0 / distance
            mx = cam_x + (cos_yaw * distance) + (right_x * lateral_base * distance)
            my = cam_y + (sin_yaw * distance) + (right_y * lateral_base * distance)

            if mx < 0 or mx >= map_w - 1 or my < 0 or my >= map_h - 1:
                last_sy = -1
                continue

            x0, y0 = int(mx), int(my)
            fx, fy = mx - x0, my - y0
            h00, h10 = height_map[y0, x0], height_map[y0, x0 + 1]
            h01, h11 = height_map[y0 + 1, x0], height_map[y0 + 1, x0 + 1]
            terrain_h = (1.0 - fy) * ((1.0 - fx) * h00 + fx * h10) + fy * (
                (1.0 - fx) * h01 + fx * h11
            )

            screen_y = int(horizon - ((terrain_h - cam_height) * scale))
            y_start = screen_y
            y_end = screen_y + 1
            if last_sy != -1:
                if screen_y < last_sy:
                    y_start, y_end = screen_y, last_sy + 1
                else:
                    y_start, y_end = last_sy, screen_y + 1
            last_sy = screen_y

            if y_start < 0:
                y_start = 0
            if y_end > height:
                y_end = height
            if y_start >= y_end:
                continue

            tx = (mx + 0.5) * scale_x - 0.5
            ty = (my + 0.5) * scale_y - 0.5
            tx0, ty0 = int(tx), int(ty)
            tfx, tfy = tx - tx0, ty - ty0
            tx1, ty1 = min(tx0 + 1, tex_w - 1), min(ty0 + 1, tex_h - 1)

            c00, c10 = texture[ty0, tx0], texture[ty0, tx1]
            c01, c11 = texture[ty1, tx0], texture[ty1, tx1]

            r_f = (1.0 - tfy) * ((1.0 - tfx) * c00[0] + tfx * c10[0]) + tfy * (
                (1.0 - tfx) * c01[0] + tfx * c11[0]
            )
            g_f = (1.0 - tfy) * ((1.0 - tfx) * c00[1] + tfx * c10[1]) + tfy * (
                (1.0 - tfx) * c01[1] + tfx * c11[1]
            )
            b_f = (1.0 - tfy) * ((1.0 - tfx) * c00[2] + tfx * c10[2]) + tfy * (
                (1.0 - tfx) * c01[2] + tfx * c11[2]
            )

            shade_val = 1.05 - (distance / (render_distance * 1.25))
            if shade_val < 0.35:
                shade_val = 0.35
            if shade_val > 1.0:
                shade_val = 1.0
            shade = shade_val
            red, grn, blu = np.uint8(r_f * shade), np.uint8(g_f * shade), np.uint8(b_f * shade)

            if path_mask is not None:
                if _is_path_nearby(path_mask, y0, x0):
                    red, grn, blu = np.uint8(20), np.uint8(255), np.uint8(255)

            for sy in range(y_start, y_end):
                if mask[sy, sx] == 0:
                    frame[sy, sx, 0], frame[sy, sx, 1], frame[sy, sx, 2] = red, grn, blu
                    frame[sy, sx + 1, 0], frame[sy, sx + 1, 1], frame[sy, sx + 1, 2] = red, grn, blu
                    mask[sy, sx], mask[sy, sx + 1] = 1, 1


def run_terrain_viewer(
    terrain_summary_json: Path,
    path_json: Path | None = None,
    width: int = 1280,
    height: int = 720,
    sample_step: int = 4,
    height_scale: float = 10.0,
) -> None:
    from narva_p3.planning.astar import plan_astar_on_terrain

    data = load_terrain_render_data(terrain_summary_json, path_json, sample_step, height_scale)
    height_map: np.ndarray = cast(np.ndarray, data["height_map"])
    texture_rgb: np.ndarray = cast(np.ndarray, data["texture_rgb"])
    cost_map: np.ndarray = cast(np.ndarray, data["cost_map"])
    path_mask: np.ndarray = cast(np.ndarray, data["path_mask"])
    valid_mask_small: np.ndarray = cast(np.ndarray, data["valid_mask_small"])
    map_h, map_w = cast(tuple[int, int], data["height_shape"])
    full_h, full_w = cast(tuple[int, int], data["full_shape"])
    full_snap_distance = PREVIEW_SNAP_RADIUS * max(
        max(full_h - 1, 1) / max(map_h - 1, 1),
        max(full_w - 1, 1) / max(map_w - 1, 1),
    )

    pygame.init()
    pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption("narva terrain viewer (Interactive Pathfinding)")
    ctx = moderngl.create_context()
    clock = pygame.time.Clock()

    quad_buffer = ctx.buffer(
        data=np.array([-1, 1, 0, 0, -1, -1, 0, 1, 1, 1, 1, 0, 1, -1, 1, 1], dtype="f4")
    )
    prog = ctx.program(
        vertex_shader="#version 330\nin vec2 in_vert;in vec2 in_uv;out vec2 v_uv;void main(){v_uv=in_uv;gl_Position=vec4(in_vert,0,1);}",
        fragment_shader="#version 330\nuniform sampler2D Texture;in vec2 v_uv;out vec4 f_color;void main(){f_color=texture(Texture,v_uv);}",
    )
    vao = ctx.vertex_array(prog, [(quad_buffer, "2f 2f", "in_vert", "in_uv")])
    texture = ctx.texture((width, height), 3)
    cost_rgb = cv2.cvtColor(
        cv2.applyColorMap((cost_map * 255).astype(np.uint8), cv2.COLORMAP_CIVIDIS),
        cv2.COLOR_BGR2RGB,
    )

    target_x, target_y, orbit_radius, orbit_angle, orbit_height, horizon = (
        map_w * 0.5,
        map_h * 0.5,
        max(map_w, map_h) * 0.7,
        -1.57,
        40.0,
        height * 0.45,
    )
    auto_orbit_speed, auto_orbit_active, show_cost = 0.15, True, False
    render_distance, fov = max(map_w, map_h) * 1.5, np.deg2rad(65.0)
    mask = np.zeros((height, width), dtype=np.uint8)
    selection_mode, p_start, p_goal = False, None, None

    running = True
    while running:
        dt = clock.tick(120) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_TAB:
                    show_cost = not show_cost
                if event.key == pygame.K_r:
                    auto_orbit_active = True
                if event.key == pygame.K_p:
                    selection_mode = not selection_mode
                    p_start = p_goal = None
                    print(
                        ">>> Path Selection Mode: " + ("ENABLED" if selection_mode else "CANCELED")
                    )

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and selection_mode:
                mx, my = pygame.mouse.get_pos()
                cur_cam_x, cur_cam_y = (
                    target_x - orbit_radius * np.cos(orbit_angle),
                    target_y - orbit_radius * np.sin(orbit_angle),
                )
                pick = _pick_terrain(
                    mx,
                    my,
                    width,
                    height,
                    height_map,
                    cur_cam_x,
                    cur_cam_y,
                    orbit_height,
                    orbit_angle,
                    horizon,
                    fov,
                    render_distance,
                )
                if pick:
                    snapped_pick = _nearest_valid_cell(pick, valid_mask_small, PREVIEW_SNAP_RADIUS)
                    if snapped_pick is None:
                        print(
                            f"Selection rejected: no traversable terrain within {PREVIEW_SNAP_RADIUS} preview cells"
                        )
                        continue
                    fr, fc = _grid_to_full_point(snapped_pick, full_h, full_w, map_h, map_w)
                    if p_start is None:
                        p_start = (fr, fc)
                        print(f"Set START: {p_start}")
                    elif p_goal is None:
                        p_goal = (fr, fc)
                        print(f"Set GOAL: {p_goal}. Calculating...")
                        try:
                            plan_dir = (
                                terrain_summary_json.parent
                                / "plans"
                                / f"int_{p_start[0]}_{p_start[1]}_{p_goal[0]}_{p_goal[1]}"
                            )
                            summary = plan_astar_on_terrain(
                                terrain_summary_json,
                                plan_dir,
                                p_start,
                                p_goal,
                                True,
                                max_snap_distance=full_snap_distance,
                            )
                            pts = json.loads(
                                Path(str(summary["path_json"])).read_text(encoding="utf-8")
                            ).get("points", [])
                            path_mask = _compute_path_mask(pts, full_h, full_w, map_h, map_w)
                            print(f"Path Found: {len(pts)} points")
                        except Exception as e:
                            print(f"Planning Failed: {e}")
                        selection_mode = False
            if event.type == pygame.MOUSEWHEEL:
                orbit_radius = max(2.0, orbit_radius * (1.0 - event.y * 0.1))
                auto_orbit_active = False

        mb, m_rel, k = pygame.mouse.get_pressed(), pygame.mouse.get_rel(), pygame.key.get_pressed()
        if mb[1] or (mb[0] and (k[pygame.K_LALT] or k[pygame.K_RALT]) and not selection_mode):
            auto_orbit_active = False
            if k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]:
                s = 0.5 * (orbit_radius / 400.0)
                target_x += (m_rel[0] * np.sin(orbit_angle) - m_rel[1] * np.cos(orbit_angle)) * s
                target_y += (-m_rel[0] * np.cos(orbit_angle) - m_rel[1] * np.sin(orbit_angle)) * s
            else:
                orbit_angle += m_rel[0] * 0.005
                orbit_height, horizon = (
                    max(1.0, orbit_height + m_rel[1] * 0.5),
                    np.clip(horizon - m_rel[1] * 1.5, height * 0.1, height * 0.9),
                )

        if auto_orbit_active:
            orbit_angle += auto_orbit_speed * dt
        target_x, target_y = (
            np.clip(target_x, -map_w * 0.5, map_w * 1.5),
            np.clip(target_y, -map_h * 0.5, map_h * 1.5),
        )
        cx, cy = (
            target_x - orbit_radius * np.cos(orbit_angle),
            target_y - orbit_radius * np.sin(orbit_angle),
        )

        sky_t, sky_b = (
            np.array([18, 24, 36], dtype=np.uint8),
            np.array([70, 92, 120], dtype=np.uint8),
        )
        grad = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        frame = np.ascontiguousarray(
            np.repeat(
                ((1.0 - grad) * sky_t + grad * sky_b).astype(np.uint8)[:, None, :], width, axis=1
            )
        )
        mask.fill(0)
        active_texture: np.ndarray = cost_rgb if show_cost else texture_rgb
        _render_voxel_space_numba(
            frame,
            mask,
            height_map,
            active_texture,
            cx,
            cy,
            orbit_height,
            orbit_angle,
            horizon,
            render_distance,
            fov,
            int(render_distance * 1.5),
            path_mask,
        )
        texture.write(frame.tobytes())
        ctx.clear()
        texture.use(0)
        vao.render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()
    pygame.quit()
